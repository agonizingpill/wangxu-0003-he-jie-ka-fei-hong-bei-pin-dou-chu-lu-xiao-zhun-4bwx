"""Date-grouped calibration for the one-minute checkpoint overdevelopment warning.

Mirrors the sealed-curve classifier's discipline: same blend and drum, prior roast days only,
GroupKFold by roast day, and no warning unless the existing calibration line is passed.
"""
from collections import defaultdict
import hashlib
import json

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from core.errors import DomainError
from domain.contracts import CupClass
from domain.live_features import LIVE_FEATURE_NAMES, LiveFeatures

MIN_SAMPLE_DAYS = 3
MIN_VALIDATION = 0.70
RANDOM_SEED = 89


def model():
    return RandomForestClassifier(
        n_estimators=72,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=1,
    )


def evaluate_checkpoint(archive: list[dict], live: LiveFeatures):
    """Return overdevelopment probability with calibration evidence, or raise when unfit."""
    daily_labels = defaultdict(set)
    for row in archive:
        daily_labels[row["roast_day"]].add(row["cup_class"])
    required = {classification.value for classification in CupClass}
    complete_days = {day for day, labels in daily_labels.items() if labels == required}
    usable = [row for row in archive if row["roast_day"] in complete_days]
    if len(complete_days) < MIN_SAMPLE_DAYS or len(usable) < MIN_SAMPLE_DAYS * 6:
        raise DomainError(409, "Need three prior roast days with all three cup classes and at least 18 references")

    vectors = [live_row_from_archive(row).row() for row in usable]
    labels = [row["cup_class"] for row in usable]
    groups = [row["roast_day"].isoformat() for row in usable]
    cv = GroupKFold(n_splits=MIN_SAMPLE_DAYS)
    folds = []
    for train, test in cv.split(vectors, labels, groups):
        fitted = model().fit([vectors[i] for i in train], [labels[i] for i in train])
        predictions = fitted.predict([vectors[i] for i in test])
        folds.append({
            "test_days": sorted({groups[i] for i in test}),
            "balanced_accuracy": round(float(balanced_accuracy_score([labels[i] for i in test], predictions)), 5),
        })

    quality = sum(fold["balanced_accuracy"] for fold in folds) / len(folds)
    fitted = model().fit(vectors, labels)
    probabilities = {str(label): round(float(weight), 5)
                     for label, weight in zip(fitted.classes_, fitted.predict_proba([live.row()])[0])}
    fingerprint = hashlib.sha256(json.dumps(
        [(row["reference_code"], day, values, label)
         for row, day, values, label in zip(usable, groups, vectors, labels)],
        separators=(",", ":"),
    ).encode()).hexdigest()
    return {
        "over_probability": probabilities[CupClass.OVER.value],
        "probabilities": probabilities,
        "balanced_accuracy": round(quality, 5),
        "meets_validation_threshold": quality >= MIN_VALIDATION,
        "evidence": {
            "model": "checkpoint balanced random forest",
            "random_seed": RANDOM_SEED,
            "reference_count": len(usable),
            "roast_days": sorted(day.isoformat() for day in complete_days),
            "reference_sha256": fingerprint,
            "validation": folds,
            "probabilities": probabilities,
            "feature_values": live.describe(),
            "feature_importance": {key: round(float(value), 5)
                                   for key, value in zip(LIVE_FEATURE_NAMES, fitted.feature_importances_)},
            "meets_validation_threshold": quality >= MIN_VALIDATION,
        },
    }


def live_row_from_archive(row: dict) -> LiveFeatures:
    return LiveFeatures(**{key: row[key] for key in LIVE_FEATURE_NAMES})
