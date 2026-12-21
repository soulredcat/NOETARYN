-- SPDX-License-Identifier: Apache-2.0
-- Reviewed semantic statements with immutable source and revision lineage.
-- Admission to memory confers no training rights or factual verification.
BEGIN;
ALTER TABLE noetaryn.manifest DROP CONSTRAINT manifest_kind_check;
ALTER TABLE noetaryn.manifest ADD CONSTRAINT manifest_kind_check
  CHECK (kind IN ('dataset','tokenizer','tokens','checkpoint','experiment','evaluation','episode','semantic'));

CREATE TABLE noetaryn.semantic_claim (
  manifest_sha256 text PRIMARY KEY REFERENCES noetaryn.manifest(sha256),
  record_sha256 text NOT NULL UNIQUE REFERENCES noetaryn.object(sha256),
  subject_sha256 text NOT NULL CHECK (subject_sha256 ~ '^[0-9a-f]{64}$'),
  relation_sha256 text NOT NULL CHECK (relation_sha256 ~ '^[0-9a-f]{64}$'),
  object_sha256 text NOT NULL CHECK (object_sha256 ~ '^[0-9a-f]{64}$'),
  scope_sha256 text NOT NULL CHECK (scope_sha256 ~ '^[0-9a-f]{64}$'),
  observed_at timestamptz NOT NULL,
  valid_from_unix_ms bigint CHECK (valid_from_unix_ms BETWEEN 0 AND 9007199254740991),
  valid_until_unix_ms bigint CHECK (valid_until_unix_ms BETWEEN 0 AND 9007199254740991),
  source_count integer NOT NULL CHECK (source_count BETWEEN 1 AND 32),
  supersedes text UNIQUE CHECK (supersedes <> manifest_sha256),
  review_status text NOT NULL CHECK (review_status IN ('supported','uncertain','disputed')),
  reviewer text NOT NULL CHECK (length(btrim(reviewer)) > 0),
  review_evidence text NOT NULL CHECK (length(btrim(review_evidence)) > 0),
  approved_at timestamptz NOT NULL DEFAULT now(),
  retain_until timestamptz NOT NULL CHECK (retain_until > approved_at),
  CHECK (observed_at <= approved_at),
  CHECK (valid_from_unix_ms < valid_until_unix_ms),
  UNIQUE (manifest_sha256, scope_sha256),
  FOREIGN KEY (supersedes, scope_sha256) REFERENCES noetaryn.semantic_claim(manifest_sha256, scope_sha256),
  FOREIGN KEY (manifest_sha256, supersedes) REFERENCES noetaryn.manifest_parent(child_sha256, parent_sha256)
);
CREATE INDEX semantic_subject ON noetaryn.semantic_claim(subject_sha256, manifest_sha256);
CREATE INDEX semantic_object ON noetaryn.semantic_claim(object_sha256, manifest_sha256);
CREATE TRIGGER semantic_claim_append_only BEFORE UPDATE OR DELETE ON noetaryn.semantic_claim
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER semantic_claim_no_truncate BEFORE TRUNCATE ON noetaryn.semantic_claim
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE TABLE noetaryn.semantic_source (
  claim_sha256 text NOT NULL REFERENCES noetaryn.semantic_claim(manifest_sha256),
  source_manifest_sha256 text NOT NULL REFERENCES noetaryn.manifest(sha256),
  source_object_sha256 text NOT NULL REFERENCES noetaryn.object(sha256),
  PRIMARY KEY (claim_sha256, source_manifest_sha256, source_object_sha256),
  FOREIGN KEY (claim_sha256, source_manifest_sha256) REFERENCES noetaryn.manifest_parent(child_sha256, parent_sha256)
);
CREATE TRIGGER semantic_source_append_only BEFORE UPDATE OR DELETE ON noetaryn.semantic_source
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER semantic_source_no_truncate BEFORE TRUNCATE ON noetaryn.semantic_source
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE TABLE noetaryn.semantic_revocation (
  manifest_sha256 text PRIMARY KEY REFERENCES noetaryn.semantic_claim(manifest_sha256),
  revoked_at timestamptz NOT NULL DEFAULT now(),
  reviewer text NOT NULL CHECK (length(btrim(reviewer)) > 0),
  evidence text NOT NULL CHECK (length(btrim(evidence)) > 0)
);
CREATE TRIGGER semantic_revocation_append_only BEFORE UPDATE OR DELETE ON noetaryn.semantic_revocation
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER semantic_revocation_no_truncate BEFORE TRUNCATE ON noetaryn.semantic_revocation
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

-- This view expresses the claim's own retention decision. The operator
-- also checks the current rights and access of every named source.
CREATE VIEW noetaryn.semantic_claim_access AS
SELECT c.*, r.revoked_at, newer.manifest_sha256 AS superseded_by,
       (c.retain_until > statement_timestamp() AND r.revoked_at IS NULL) AS retained
FROM noetaryn.semantic_claim c
LEFT JOIN noetaryn.semantic_revocation r ON r.manifest_sha256 = c.manifest_sha256
LEFT JOIN noetaryn.semantic_claim newer ON newer.supersedes = c.manifest_sha256;

INSERT INTO noetaryn.schema_migration(version) VALUES (4);
COMMIT;
