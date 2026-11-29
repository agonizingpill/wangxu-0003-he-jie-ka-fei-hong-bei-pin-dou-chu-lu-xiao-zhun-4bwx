-- In-roast early warning: raw reference curves, segmented probe intake and warning ledger.
-- Historical references keep their full-curve feature columns and additionally retain the raw
-- probe points so the one-minute checkpoint model can train on truncated curves.
ALTER TABLE calibration_roasts
    ADD COLUMN IF NOT EXISTS first_crack_seconds smallint,
    ADD COLUMN IF NOT EXISTS points jsonb;
ALTER TABLE calibration_roasts
    ADD CONSTRAINT calibration_roasts_live_curve_complete
    CHECK (
        (first_crack_seconds IS NULL AND points IS NULL)
        OR (first_crack_seconds IS NOT NULL AND points IS NOT NULL
            AND jsonb_typeof(points) = 'array' AND jsonb_array_length(points) >= 5)
    );
-- Probes arrive out of order as numbered segments. (batch_code, segment_no) is the natural
-- idempotency key: retries and back-fills never duplicate a segment.
CREATE TABLE roast_probe_segments (
    segment_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_code text NOT NULL REFERENCES roast_batches(code),
    segment_no smallint NOT NULL CHECK (segment_no BETWEEN 1 AND 200),
    probe_file text NOT NULL,
    points jsonb NOT NULL
        CHECK (jsonb_typeof(points) = 'array' AND jsonb_array_length(points) BETWEEN 1 AND 40),
    received_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (batch_code, segment_no)
);
CREATE INDEX roast_probe_segments_batch ON roast_probe_segments(batch_code, segment_no);

-- One warning ledger row per roast. State moves collecting -> issued|withheld|unavailable -> voided.
-- Only issued rows ever left the roastery; no roast can produce more than one warning.
CREATE TABLE roast_warnings (
    batch_code text PRIMARY KEY REFERENCES roast_batches(code),
    first_crack_seconds integer,
    state text NOT NULL
        CHECK (state IN ('collecting', 'issued', 'withheld', 'unavailable', 'voided')),
    checkpoint_seconds integer,
    over_probability double precision CHECK (over_probability IS NULL OR over_probability BETWEEN 0 AND 1),
    probabilities jsonb,
    balanced_accuracy double precision
        CHECK (balanced_accuracy IS NULL OR balanced_accuracy BETWEEN 0 AND 1),
    evidence jsonb,
    decided_at timestamptz,
    sealed_at timestamptz NOT NULL DEFAULT now(),
    CHECK (
        (state = 'collecting' AND checkpoint_seconds IS NULL AND over_probability IS NULL
            AND probabilities IS NULL AND balanced_accuracy IS NULL AND evidence IS NULL
            AND decided_at IS NULL)
        OR (state = 'unavailable' AND checkpoint_seconds IS NOT NULL AND evidence IS NOT NULL
            AND decided_at IS NOT NULL AND over_probability IS NULL AND probabilities IS NULL
            AND balanced_accuracy IS NULL)
        OR (state IN ('issued', 'withheld') AND first_crack_seconds IS NOT NULL
            AND checkpoint_seconds IS NOT NULL AND over_probability IS NOT NULL
            AND probabilities IS NOT NULL AND balanced_accuracy IS NOT NULL
            AND evidence IS NOT NULL AND decided_at IS NOT NULL)
        OR (state = 'voided')
    )
);
