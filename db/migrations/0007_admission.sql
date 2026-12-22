-- SPDX-License-Identifier: Apache-2.0
-- Memory admission (forward-only; ADR-038, docs/architecture/ADMISSION.md).
-- From this version on, every newly registered semantic claim carries the
-- decision of the knowledge admission engine under a pinned policy, written
-- in the same transaction. Rejected claims are never registered. A claim
-- quarantined for conflicting with active claims of its scope (an object of
-- the same numeric form with other numbers) is registered only as disputed,
-- and the conflicting claims are recorded (SQLSTATE NTA01). The object's
-- numeric form is kept so later claims are compared without reading
-- records. A claim without a decision cannot commit (SQLSTATE NTA02).
-- Claims registered before this version keep their recorded review.
BEGIN;

CREATE TABLE noetaryn.semantic_admission (
  claim_sha256 text PRIMARY KEY REFERENCES noetaryn.semantic_claim(manifest_sha256),
  policy_sha256 text NOT NULL CHECK (policy_sha256 ~ '^[0-9a-f]{64}$'),
  verdict text NOT NULL CHECK (verdict IN ('approved', 'quarantined')),
  conflicts text[] NOT NULL,
  object_masked text CHECK (object_masked ~ '^[0-9a-f]{16}$'),
  object_values text CHECK (object_values ~ '^[0-9a-f]{16}$'),
  decided_at timestamptz NOT NULL DEFAULT now(),
  CHECK ((object_masked IS NULL) = (object_values IS NULL)),
  CHECK ((verdict = 'approved') = (cardinality(conflicts) = 0)),
  CHECK (NOT (claim_sha256 = ANY (conflicts)))
);
CREATE TRIGGER semantic_admission_append_only BEFORE UPDATE OR DELETE ON noetaryn.semantic_admission
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER semantic_admission_no_truncate BEFORE TRUNCATE ON noetaryn.semantic_admission
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE FUNCTION noetaryn.check_semantic_admission() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.verdict = 'quarantined' AND NOT EXISTS (
       SELECT 1 FROM noetaryn.semantic_claim c
       WHERE c.manifest_sha256 = NEW.claim_sha256 AND c.review_status = 'disputed') THEN
    RAISE EXCEPTION 'noetaryn.semantic_admission: quarantined claim % must be registered as disputed', NEW.claim_sha256
      USING ERRCODE = 'NTA01';
  END IF;
  IF EXISTS (
       SELECT 1 FROM unnest(NEW.conflicts) AS k(sha)
       WHERE NOT EXISTS (SELECT 1 FROM noetaryn.semantic_claim c WHERE c.manifest_sha256 = k.sha)) THEN
    RAISE EXCEPTION 'noetaryn.semantic_admission: a conflict of claim % is not a registered claim', NEW.claim_sha256
      USING ERRCODE = 'NTA01';
  END IF;
  RETURN NEW;
END
$$;
CREATE TRIGGER semantic_admission_checked BEFORE INSERT ON noetaryn.semantic_admission
  FOR EACH ROW EXECUTE FUNCTION noetaryn.check_semantic_admission();

CREATE FUNCTION noetaryn.require_semantic_admission() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM noetaryn.semantic_admission a WHERE a.claim_sha256 = NEW.manifest_sha256) THEN
    RAISE EXCEPTION 'noetaryn.semantic_claim: claim % has no admission decision', NEW.manifest_sha256
      USING ERRCODE = 'NTA02';
  END IF;
  RETURN NULL;
END
$$;
CREATE CONSTRAINT TRIGGER semantic_claim_admitted AFTER INSERT ON noetaryn.semantic_claim
  DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION noetaryn.require_semantic_admission();

INSERT INTO noetaryn.schema_migration(version) VALUES (7);
COMMIT;
