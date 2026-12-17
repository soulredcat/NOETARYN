-- PostgreSQL catalog v2 (forward-only; no destructive DDL).
-- Moves the cross-record invariants that v1 left to the application into the
-- database, so every client (and every future language binding) gets them:
--   * append-only immutable records: UPDATE, DELETE and TRUNCATE are rejected
--     (SQLSTATE NTA01);
--   * acyclic manifest lineage, checked under an advisory transaction lock
--     (SQLSTATE NTL01);
--   * append-only rights decisions with derived current status;
--   * an append-only publication audit log.
-- Apply only through the NOETARYN migrator, which pins this file's SHA-256.
BEGIN;

CREATE FUNCTION noetaryn.reject_mutation() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION 'noetaryn.%: % is not allowed; catalog records are append-only', TG_TABLE_NAME, TG_OP
    USING ERRCODE = 'NTA01';
END
$$;

CREATE TRIGGER schema_migration_append_only BEFORE UPDATE OR DELETE ON noetaryn.schema_migration
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER schema_migration_no_truncate BEFORE TRUNCATE ON noetaryn.schema_migration
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER object_append_only BEFORE UPDATE OR DELETE ON noetaryn.object
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER object_no_truncate BEFORE TRUNCATE ON noetaryn.object
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER representation_append_only BEFORE UPDATE OR DELETE ON noetaryn.representation
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER representation_no_truncate BEFORE TRUNCATE ON noetaryn.representation
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER manifest_append_only BEFORE UPDATE OR DELETE ON noetaryn.manifest
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER manifest_no_truncate BEFORE TRUNCATE ON noetaryn.manifest
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER manifest_object_append_only BEFORE UPDATE OR DELETE ON noetaryn.manifest_object
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER manifest_object_no_truncate BEFORE TRUNCATE ON noetaryn.manifest_object
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER manifest_parent_append_only BEFORE UPDATE OR DELETE ON noetaryn.manifest_parent
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER manifest_parent_no_truncate BEFORE TRUNCATE ON noetaryn.manifest_parent
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER provenance_append_only BEFORE UPDATE OR DELETE ON noetaryn.provenance
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER provenance_no_truncate BEFORE TRUNCATE ON noetaryn.provenance
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

-- Lineage must stay a DAG. Content addressing already makes honest cycles
-- impossible; this guards against hand-written rows. The advisory lock
-- serializes lineage inserts so two concurrent transactions cannot each add
-- half of a cycle. Depth is bounded by the number of lineage generations.
CREATE FUNCTION noetaryn.reject_lineage_cycle() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_advisory_xact_lock(5642841052563820101);
  IF EXISTS (
    WITH RECURSIVE ancestor(sha256) AS (
      SELECT NEW.parent_sha256
      UNION
      SELECT mp.parent_sha256
      FROM noetaryn.manifest_parent mp
      JOIN ancestor a ON mp.child_sha256 = a.sha256
    )
    SELECT 1 FROM ancestor WHERE sha256 = NEW.child_sha256
  ) THEN
    RAISE EXCEPTION 'noetaryn.manifest_parent: % -> % would create a lineage cycle',
      NEW.child_sha256, NEW.parent_sha256 USING ERRCODE = 'NTL01';
  END IF;
  RETURN NEW;
END
$$;

CREATE TRIGGER manifest_parent_acyclic BEFORE INSERT ON noetaryn.manifest_parent
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_lineage_cycle();

-- Rights are decided by appending decisions; history is never rewritten.
CREATE TABLE noetaryn.rights_decision (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  provenance_id bigint NOT NULL REFERENCES noetaryn.provenance(id),
  decided_at timestamptz NOT NULL DEFAULT now(),
  rights_status text NOT NULL CHECK (rights_status IN ('quarantine','approved','rejected','withdrawn')),
  rights_evidence text NOT NULL CHECK (length(rights_evidence) > 0),
  reviewer text NOT NULL CHECK (length(reviewer) > 0)
);
CREATE INDEX rights_decision_latest ON noetaryn.rights_decision (provenance_id, id DESC);
CREATE TRIGGER rights_decision_append_only BEFORE UPDATE OR DELETE ON noetaryn.rights_decision
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER rights_decision_no_truncate BEFORE TRUNCATE ON noetaryn.rights_decision
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

-- Current rights status of each provenance record: its latest decision, or
-- the status it was recorded with. Filtering by object uses provenance_object
-- and rights_decision_latest, so lookups stay O(records of that object).
CREATE VIEW noetaryn.provenance_rights AS
SELECT p.id AS provenance_id,
       p.object_sha256,
       p.source_id,
       COALESCE(d.rights_status, p.rights_status) AS rights_status,
       COALESCE(d.decided_at, p.acquired_at) AS status_since
FROM noetaryn.provenance p
LEFT JOIN LATERAL (
  SELECT rd.rights_status, rd.decided_at
  FROM noetaryn.rights_decision rd
  WHERE rd.provenance_id = p.id
  ORDER BY rd.id DESC
  LIMIT 1
) d ON true;

-- Training admission: at least one provenance record and all of them approved.
CREATE FUNCTION noetaryn.object_admitted(sha text) RETURNS boolean
LANGUAGE sql STABLE AS $$
  SELECT EXISTS (SELECT 1 FROM noetaryn.provenance_rights r WHERE r.object_sha256 = sha AND r.rights_status = 'approved')
     AND NOT EXISTS (SELECT 1 FROM noetaryn.provenance_rights r WHERE r.object_sha256 = sha AND r.rights_status <> 'approved')
$$;

-- One audit row per published manifest, written in the publishing transaction.
CREATE TABLE noetaryn.publication_event (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  manifest_sha256 text NOT NULL UNIQUE REFERENCES noetaryn.manifest(sha256),
  published_at timestamptz NOT NULL DEFAULT now(),
  published_by text NOT NULL DEFAULT current_user,
  object_count bigint NOT NULL CHECK (object_count > 0),
  parent_count integer NOT NULL CHECK (parent_count >= 0),
  application text NOT NULL
);
CREATE TRIGGER publication_event_append_only BEFORE UPDATE OR DELETE ON noetaryn.publication_event
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER publication_event_no_truncate BEFORE TRUNCATE ON noetaryn.publication_event
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

INSERT INTO noetaryn.schema_migration(version) VALUES (2);
COMMIT;
