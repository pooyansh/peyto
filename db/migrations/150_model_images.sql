-- Catalog of model images (I-23): one row per built image, pinned by registry digest. A plugin
-- that is not installed in the platform image lives here: its name, version, capabilities and
-- params schema come from the image's own `describe`, recorded by the build CLI through the API.
-- Workers and readers only SELECT; the API inserts rows and may retire them (retired_at), nothing
-- else is updatable, and nothing is ever deleted.
CREATE TABLE IF NOT EXISTS core.model_images (
  ref                text PRIMARY KEY
                     -- first component is a registry host (dotted, localhost or host:port), never
                     -- a bare Docker Hub namespace
                     CHECK (ref ~ ('^((localhost|[a-z0-9-]+(\.[a-z0-9-]+)+)(:[0-9]+)?|[a-z0-9.-]+:[0-9]+)'
                                   || '/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$')),
  repository         text NOT NULL,
  lock_hash          text NOT NULL,
  plugin             text NOT NULL,
  plugin_version     text NOT NULL,
  capabilities       jsonb NOT NULL,
  params_schema      jsonb NOT NULL,
  retrain_strategies text[] NOT NULL DEFAULT '{full}',
  contract           text NOT NULL,
  python             text NOT NULL,
  peyto_version      text NOT NULL,
  conformance        text NOT NULL CHECK (conformance IN ('passed','failed')),
  requirements       text[] NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now(),
  created_by         text NOT NULL,
  retired_at         timestamptz
);
ALTER TABLE core.model_images OWNER TO queue_owner;
CREATE INDEX IF NOT EXISTS model_images_plugin ON core.model_images (plugin, created_at DESC)
  WHERE retired_at IS NULL;
GRANT SELECT ON core.model_images
  TO api_role, exp_role, inf_role, monitor_role, serve_role, console_role;
GRANT INSERT, UPDATE (retired_at) ON core.model_images TO api_role;
