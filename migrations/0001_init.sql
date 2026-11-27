-- 0001: index storage (FR-4).
-- Works on plain Postgres + pgvector and on Supabase (vector extension available).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE index_versions (
    version         text PRIMARY KEY,
    created_at      timestamptz NOT NULL DEFAULT now(),
    config          jsonb NOT NULL,
    source_manifest jsonb NOT NULL
);

CREATE TABLE chunks (
    index_version text NOT NULL REFERENCES index_versions (version) ON DELETE CASCADE,
    chunk_id      text NOT NULL,
    source_id     text NOT NULL,
    ordinal       integer NOT NULL CHECK (ordinal >= 0),
    heading_path  text[] NOT NULL DEFAULT '{}',
    text          text NOT NULL,
    PRIMARY KEY (index_version, chunk_id)
);

CREATE INDEX chunks_source_ordinal_idx ON chunks (index_version, source_id, ordinal);

-- No fixed dimension: several embedding models coexist across index versions.
-- Search is an exact cosine scan (<=>), so no ANN index is created.
CREATE TABLE chunk_embeddings (
    index_version text NOT NULL,
    chunk_id      text NOT NULL,
    model         text NOT NULL,
    embedding     vector NOT NULL,
    PRIMARY KEY (index_version, chunk_id),
    FOREIGN KEY (index_version, chunk_id)
        REFERENCES chunks (index_version, chunk_id) ON DELETE CASCADE
);

-- Supabase exposes the public schema over its REST API; RLS without policies
-- blocks that path. The table owner (direct DATABASE_URL) is unaffected.
ALTER TABLE index_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunk_embeddings ENABLE ROW LEVEL SECURITY;
