-- What the provider charged for a job that ended without a result, in USD.
ALTER TABLE air_video_jobs ADD COLUMN IF NOT EXISTS provider_cost text NOT NULL DEFAULT '',
    ADD COLUMN provider_cost_reason text NOT NULL DEFAULT '';
