-- PostgreSQL v1 initial catalog; apply only to a dedicated approved database.
-- Validate on a real PostgreSQL test instance before deployment. No credentials or destructive DDL.
BEGIN;
CREATE SCHEMA noetaryn;
CREATE TABLE noetaryn.schema_migration (
  version integer PRIMARY KEY CHECK (version > 0), applied_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE noetaryn.object (
  sha256 text PRIMARY KEY CHECK (sha256 ~ '^[0-9a-f]{64}$'),
  logical_bytes bigint NOT NULL CHECK (logical_bytes >= 0),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE noetaryn.representation (
  logical_sha256 text NOT NULL REFERENCES noetaryn.object(sha256),
  physical_sha256 text NOT NULL CHECK (physical_sha256 ~ '^[0-9a-f]{64}$'),
  encoding text NOT NULL CHECK (encoding IN ('raw','zstd')),
  physical_bytes bigint NOT NULL CHECK (physical_bytes >= 0),
  storage_key text NOT NULL UNIQUE,
  format_version integer NOT NULL CHECK (format_version > 0),
  PRIMARY KEY (logical_sha256, physical_sha256)
);
CREATE TABLE noetaryn.manifest (
  sha256 text PRIMARY KEY REFERENCES noetaryn.object(sha256),
  kind text NOT NULL CHECK (kind IN ('dataset','tokenizer','tokens','checkpoint','experiment','evaluation')),
  format_version integer NOT NULL CHECK (format_version > 0),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE noetaryn.manifest_object (
  manifest_sha256 text NOT NULL REFERENCES noetaryn.manifest(sha256),
  ordinal bigint NOT NULL CHECK (ordinal >= 0),
  object_sha256 text NOT NULL REFERENCES noetaryn.object(sha256),
  role text NOT NULL,
  PRIMARY KEY (manifest_sha256, ordinal)
);
CREATE INDEX manifest_object_reverse ON noetaryn.manifest_object(object_sha256);
CREATE TABLE noetaryn.manifest_parent (
  child_sha256 text NOT NULL REFERENCES noetaryn.manifest(sha256),
  parent_sha256 text NOT NULL REFERENCES noetaryn.manifest(sha256),
  CHECK (child_sha256 <> parent_sha256),
  PRIMARY KEY (child_sha256,parent_sha256)
);
CREATE TABLE noetaryn.provenance (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  object_sha256 text NOT NULL REFERENCES noetaryn.object(sha256),
  source_id text NOT NULL,
  acquired_at timestamptz NOT NULL,
  rights_status text NOT NULL CHECK (rights_status IN ('quarantine','approved','rejected','withdrawn')),
  rights_evidence text NOT NULL,
  transform_version text NOT NULL,
  reviewer text
);
CREATE INDEX provenance_object ON noetaryn.provenance(object_sha256);
INSERT INTO noetaryn.schema_migration(version) VALUES (1);
COMMIT;
-- Application must enforce append-only immutable records, rights admission, acyclic
-- lineage, separate evaluator roles and durable object verification before commit.
-- These cross-record invariants and permissions require integration tests and operator setup.
