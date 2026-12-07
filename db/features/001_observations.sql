-- Point-in-time observations for the feature store DB (own DSN). Corrections are new rows
-- (later loaded_at); readers pick the latest loaded_at <= as_of.
CREATE SCHEMA IF NOT EXISTS features;

CREATE TABLE IF NOT EXISTS features.observations (
  dataset   text             NOT NULL,
  series_id text             NOT NULL,
  ds        timestamptz      NOT NULL,
  y         double precision NOT NULL,
  loaded_at timestamptz      NOT NULL DEFAULT now(),
  PRIMARY KEY (dataset, series_id, ds, loaded_at)
);

DO $$ DECLARE r text; BEGIN
  FOREACH r IN ARRAY ARRAY['feature_reader', 'feature_loader'] LOOP
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
      EXECUTE format('CREATE ROLE %I LOGIN', r);
    END IF;
  END LOOP;
END $$;

GRANT USAGE ON SCHEMA features TO feature_reader, feature_loader;
GRANT SELECT ON features.observations TO feature_reader, feature_loader;
GRANT INSERT ON features.observations TO feature_loader;
