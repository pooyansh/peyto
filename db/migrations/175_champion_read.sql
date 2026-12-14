-- The champion is the latest DONE row of core.promotions (the MLflow alias is only a mirror, and
-- MLflow is writable by more principals than the promotion API). Serve and the workers read it.
GRANT USAGE ON SCHEMA core TO serve_role, inf_role, exp_role;
GRANT SELECT ON core.promotions TO serve_role, inf_role, exp_role;
