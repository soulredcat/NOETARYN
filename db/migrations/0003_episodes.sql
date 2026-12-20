-- SPDX-License-Identifier: Apache-2.0
-- Durable, owner-approved episodic records. An episode grants memory access
-- for a bounded interval, independently of rights to train on its contents.
BEGIN;
ALTER TABLE noetaryn.manifest DROP CONSTRAINT manifest_kind_check;
ALTER TABLE noetaryn.manifest ADD CONSTRAINT manifest_kind_check
  CHECK (kind IN ('dataset','tokenizer','tokens','checkpoint','experiment','evaluation','episode'));

CREATE TABLE noetaryn.episode (
  manifest_sha256 text PRIMARY KEY REFERENCES noetaryn.manifest(sha256),
  record_sha256 text NOT NULL UNIQUE REFERENCES noetaryn.object(sha256),
  checkpoint_manifest_sha256 text NOT NULL REFERENCES noetaryn.manifest(sha256),
  checkpoint_sha256 text NOT NULL REFERENCES noetaryn.object(sha256),
  created_at timestamptz NOT NULL,
  last_turn_at timestamptz NOT NULL CHECK (last_turn_at >= created_at),
  approved_at timestamptz NOT NULL DEFAULT now(),
  retain_until timestamptz NOT NULL CHECK (retain_until > approved_at),
  reviewer text NOT NULL CHECK (length(btrim(reviewer)) > 0),
  approval_evidence text NOT NULL CHECK (length(btrim(approval_evidence)) > 0),
  CHECK (last_turn_at <= approved_at)
);
CREATE INDEX episode_retention ON noetaryn.episode(retain_until);
CREATE TRIGGER episode_append_only BEFORE UPDATE OR DELETE ON noetaryn.episode
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER episode_no_truncate BEFORE TRUNCATE ON noetaryn.episode
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE TABLE noetaryn.episode_revocation (
  manifest_sha256 text PRIMARY KEY REFERENCES noetaryn.episode(manifest_sha256),
  revoked_at timestamptz NOT NULL DEFAULT now(),
  reviewer text NOT NULL CHECK (length(btrim(reviewer)) > 0),
  evidence text NOT NULL CHECK (length(btrim(evidence)) > 0)
);
CREATE TRIGGER episode_revocation_append_only BEFORE UPDATE OR DELETE ON noetaryn.episode_revocation
  FOR EACH ROW EXECUTE FUNCTION noetaryn.reject_mutation();
CREATE TRIGGER episode_revocation_no_truncate BEFORE TRUNCATE ON noetaryn.episode_revocation
  FOR EACH STATEMENT EXECUTE FUNCTION noetaryn.reject_mutation();

CREATE VIEW noetaryn.episode_access AS
SELECT e.*, r.revoked_at,
       (e.retain_until > statement_timestamp() AND r.revoked_at IS NULL) AS active
FROM noetaryn.episode e
LEFT JOIN noetaryn.episode_revocation r ON r.manifest_sha256 = e.manifest_sha256;

INSERT INTO noetaryn.schema_migration(version) VALUES (3);
COMMIT;
