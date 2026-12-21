-- SPDX-License-Identifier: Apache-2.0
-- Reviewed task procedures with immutable source and revision lineage.
-- A recorded instruction confers no permission to execute or train on it.
BEGIN;
ALTER TABLE noetaryn.manifest DROP CONSTRAINT manifest_kind_check;
ALTER TABLE noetaryn.manifest ADD CONSTRAINT manifest_kind_check
  CHECK (kind IN ('dataset','tokenizer','tokens','checkpoint','experiment','evaluation','episode','semantic','procedure'));

CREATE TABLE noetaryn.procedure_record (
  manifest_sha256 text PRIMARY KEY REFERENCES noetaryn.manifest(sha256),
  record_sha256 text NOT NULL UNIQUE REFERENCES noetaryn.object(sha256),
  task_sha256 text NOT NULL CHECK (task_sha256 ~ '^[0-9a-f]{64}$'),
  scope_sha256 text NOT NULL CHECK (scope_sha256 ~ '^[0-9a-f]{64}$'),
  step_count integer NOT NULL CHECK (step_count BETWEEN 1 AND 64),
  observed_at timestamptz NOT NULL,
  source_count integer NOT NULL CHECK (source_count BETWEEN 1 AND 32),
  supersedes text UNIQUE CHECK (supersedes <> manifest_sha256),
  review_status text NOT NULL CHECK (review_status IN ('supported','uncertain','disputed')),
  reviewer text NOT NULL CHECK (length(btrim(reviewer)) > 0),
  review_evidence text NOT NULL CHECK (length(btrim(review_evidence)) > 0),
  approved_at timestamptz NOT NULL DEFAULT now(),
  retain_until timestamptz NOT NULL CHECK (retain_until > approved_at),
  CHECK (observed_at <= approved_at),
  UNIQUE (manifest_sha256, scope_sha256),
  FOREIGN KEY (supersedes, scope_sha256) REFERENCES noetaryn.procedure_record(manifest_sha256, scope_sha256),
  FOREIGN KEY (manifest_sha256, supersedes) REFERENCES noetaryn.manifest_parent(child_sha256, parent_sha256)
);
CREATE INDEX procedure_task ON noetaryn.procedure_record(task_sha256, manifest_sha256);
CREATE TRIGGER procedure_record_append_only BEFORE UPDATE OR DELETE ON noetaryn.procedure_record
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER procedure_record_no_truncate BEFORE TRUNCATE ON noetaryn.procedure_record
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE TABLE noetaryn.procedure_source (
  procedure_sha256 text NOT NULL REFERENCES noetaryn.procedure_record(manifest_sha256),
  source_manifest_sha256 text NOT NULL REFERENCES noetaryn.manifest(sha256),
  source_object_sha256 text NOT NULL REFERENCES noetaryn.object(sha256),
  PRIMARY KEY (procedure_sha256, source_manifest_sha256, source_object_sha256),
  FOREIGN KEY (procedure_sha256, source_manifest_sha256) REFERENCES noetaryn.manifest_parent(child_sha256, parent_sha256)
);
CREATE TRIGGER procedure_source_append_only BEFORE UPDATE OR DELETE ON noetaryn.procedure_source
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER procedure_source_no_truncate BEFORE TRUNCATE ON noetaryn.procedure_source
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE TABLE noetaryn.procedure_revocation (
  manifest_sha256 text PRIMARY KEY REFERENCES noetaryn.procedure_record(manifest_sha256),
  revoked_at timestamptz NOT NULL DEFAULT now(),
  reviewer text NOT NULL CHECK (length(btrim(reviewer)) > 0),
  evidence text NOT NULL CHECK (length(btrim(evidence)) > 0)
);
CREATE TRIGGER procedure_revocation_append_only BEFORE UPDATE OR DELETE ON noetaryn.procedure_revocation
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER procedure_revocation_no_truncate BEFORE TRUNCATE ON noetaryn.procedure_revocation
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE VIEW noetaryn.procedure_access AS
SELECT p.*, r.revoked_at, newer.manifest_sha256 AS superseded_by,
       (p.retain_until > statement_timestamp() AND r.revoked_at IS NULL) AS retained
FROM noetaryn.procedure_record p
LEFT JOIN noetaryn.procedure_revocation r ON r.manifest_sha256 = p.manifest_sha256
LEFT JOIN noetaryn.procedure_record newer ON newer.supersedes = p.manifest_sha256;

INSERT INTO noetaryn.schema_migration(version) VALUES (5);
COMMIT;
