-- Feast-facing tables on the feature-store database. Append-only: a correction is a new row
-- with a later event_timestamp (when the value became known), never an UPDATE. Feast's
-- point-in-time join then picks the latest row with event_timestamp <= the entity timestamp.
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS online;

CREATE TABLE IF NOT EXISTS features.target_values (
  entity_id       text             NOT NULL,
  target_ts       text             NOT NULL,  -- ISO-8601 UTC period start (join key)
  y               double precision NOT NULL,
  event_timestamp timestamptz      NOT NULL,  -- when the value became known
  created         timestamptz      NOT NULL DEFAULT now(),
  PRIMARY KEY (entity_id, target_ts, event_timestamp)
);

CREATE TABLE IF NOT EXISTS features.entity_static (
  entity_id       text        NOT NULL,
  attributes      jsonb       NOT NULL DEFAULT '{}',
  event_timestamp timestamptz NOT NULL,
  created         timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (entity_id, event_timestamp)
);

DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'feast') THEN
    CREATE ROLE feast LOGIN;
  END IF;
  -- The SQL registry creates its own tables on first apply.
  EXECUTE format('GRANT CREATE ON DATABASE %I TO feast', current_database());
END $$;

GRANT CREATE, USAGE ON SCHEMA public TO feast;
-- CREATE: get_historical_features uploads the entity frame as a temp-named table in the
-- offline store's schema.
GRANT USAGE, CREATE ON SCHEMA features TO feast;
GRANT ALL ON SCHEMA online TO feast;
GRANT ALL ON features.target_values, features.entity_static TO feast;

GRANT SELECT ON features.target_values, features.entity_static TO feature_reader, feature_loader;
GRANT INSERT ON features.target_values, features.entity_static TO feature_loader;
