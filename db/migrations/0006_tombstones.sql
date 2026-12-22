-- SPDX-License-Identifier: Apache-2.0
-- Tombstones for legal deletion (forward-only; no destructive DDL).
-- A tombstone records that every stored copy of an object must be erased and
-- must never return. It rests on a withdrawn rights record of that object, and
-- no source of the object may remain approved, in quarantine or undecided
-- (SQLSTATE NTT01). Object, manifest, provenance and rights history stay; only
-- the bytes go, which may restrict reproducibility of what referenced them.
-- New provenance, representations and manifest entries of a tombstoned object
-- are refused, and so is any rights decision other than withdrawn or rejected
-- (SQLSTATE NTT02), so the object cannot be ingested or admitted again.
BEGIN;

CREATE TABLE noetaryn.tombstone (
  sha256 text PRIMARY KEY REFERENCES noetaryn.object(sha256),
  provenance_id bigint NOT NULL REFERENCES noetaryn.provenance(id),
  decided_at timestamptz NOT NULL DEFAULT now(),
  decided_by text NOT NULL CHECK (length(btrim(decided_by)) > 0),
  reason text NOT NULL CHECK (length(btrim(reason)) > 0)
);
CREATE TRIGGER tombstone_append_only BEFORE UPDATE OR DELETE ON noetaryn.tombstone
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER tombstone_no_truncate BEFORE TRUNCATE ON noetaryn.tombstone
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE FUNCTION noetaryn.check_tombstone() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NOT EXISTS (
       SELECT 1 FROM noetaryn.provenance_rights r
       WHERE r.provenance_id = NEW.provenance_id AND r.object_sha256 = NEW.sha256 AND r.rights_status = 'withdrawn')
     OR EXISTS (
       SELECT 1 FROM noetaryn.provenance_rights r
       WHERE r.object_sha256 = NEW.sha256 AND r.rights_status NOT IN ('withdrawn', 'rejected')) THEN
    RAISE EXCEPTION 'noetaryn.tombstone: object % needs a withdrawn rights record and no source that is still approved or pending', NEW.sha256
      USING ERRCODE = 'NTT01';
  END IF;
  RETURN NEW;
END
$$;
CREATE TRIGGER tombstone_rests_on_withdrawal BEFORE INSERT ON noetaryn.tombstone
  FOR EACH ROW EXECUTE FUNCTION noetaryn.check_tombstone();

-- One check per statement over its inserted rows (a manifest inserts up to
-- 65,536 entries at once). TG_ARGV[0] names the object column.
CREATE FUNCTION noetaryn.reject_tombstoned() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  sha text;
BEGIN
  EXECUTE format('SELECT a.%1$I FROM added a JOIN noetaryn.tombstone t ON t.sha256 = a.%1$I LIMIT 1', TG_ARGV[0]) INTO sha;
  IF sha IS NOT NULL THEN
    RAISE EXCEPTION 'noetaryn.%: object % is tombstoned by a legal deletion', TG_TABLE_NAME, sha
      USING ERRCODE = 'NTT02';
  END IF;
  RETURN NULL;
END
$$;
CREATE TRIGGER provenance_not_tombstoned AFTER INSERT ON noetaryn.provenance
  REFERENCING NEW TABLE AS added FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_tombstoned('object_sha256');
CREATE TRIGGER representation_not_tombstoned AFTER INSERT ON noetaryn.representation
  REFERENCING NEW TABLE AS added FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_tombstoned('logical_sha256');
CREATE TRIGGER manifest_object_not_tombstoned AFTER INSERT ON noetaryn.manifest_object
  REFERENCING NEW TABLE AS added FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_tombstoned('object_sha256');

CREATE FUNCTION noetaryn.reject_tombstoned_admission() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.rights_status NOT IN ('withdrawn', 'rejected') AND EXISTS (
       SELECT 1 FROM noetaryn.provenance p JOIN noetaryn.tombstone t ON t.sha256 = p.object_sha256
       WHERE p.id = NEW.provenance_id) THEN
    RAISE EXCEPTION 'noetaryn.rights_decision: provenance % belongs to an object tombstoned by a legal deletion', NEW.provenance_id
      USING ERRCODE = 'NTT02';
  END IF;
  RETURN NEW;
END
$$;
CREATE TRIGGER rights_decision_not_tombstoned BEFORE INSERT ON noetaryn.rights_decision
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_tombstoned_admission();

-- Training admission also excludes tombstoned objects explicitly.
CREATE OR REPLACE FUNCTION noetaryn.object_admitted(sha text) RETURNS boolean
LANGUAGE sql STABLE AS $$
  SELECT EXISTS (SELECT 1 FROM noetaryn.provenance_rights r WHERE r.object_sha256 = sha AND r.rights_status = 'approved')
     AND NOT EXISTS (SELECT 1 FROM noetaryn.provenance_rights r WHERE r.object_sha256 = sha AND r.rights_status <> 'approved')
     AND NOT EXISTS (SELECT 1 FROM noetaryn.tombstone t WHERE t.sha256 = sha)
$$;

INSERT INTO noetaryn.schema_migration(version) VALUES (6);
COMMIT;
