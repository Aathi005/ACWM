CREATE EXTENSION IF NOT EXISTS vector;

-- ── 1. Tenants ──────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Default tenant for local development & single-team demos
INSERT INTO tenants (tenant_id, name)
VALUES ('00000000-0000-0000-0000-000000000001', 'default')
ON CONFLICT (name) DO NOTHING;

-- ── 2. Documents (metadata; raw bytes live in S3/R2/Blob) ───────
CREATE TABLE IF NOT EXISTS documents (
    doc_id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id      uuid NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    filename       text NOT NULL,
    mime_type      text NOT NULL,
    size_bytes     bigint NOT NULL CHECK (size_bytes >= 0),
    sha256_hash    text NOT NULL,
    storage_key    text NOT NULL UNIQUE,
    parsed_md_key  text,
    allowed_roles  text[] NOT NULL DEFAULT ARRAY['user']::text[],
    status         text NOT NULL DEFAULT 'pending'
                   CHECK (status IN ('pending', 'processing', 'indexed', 'failed')),
    error_message  text,
    chunk_count    integer NOT NULL DEFAULT 0,
    uploaded_by    text,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, sha256_hash)
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_status
    ON documents (tenant_id, status);

-- ── 3. Chunks + 384-dim embeddings + full-text index ────────────
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id         uuid NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    tenant_id      uuid NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    chunk_index    integer NOT NULL,
    page_num       integer,
    section_title  text,
    content        text NOT NULL,
    token_count    integer NOT NULL CHECK (token_count >= 0),
    allowed_roles  text[] NOT NULL DEFAULT ARRAY['user']::text[],
    embedding      vector(384) NOT NULL,
    tsv            tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant
    ON chunks (tenant_id);

CREATE INDEX IF NOT EXISTS idx_chunks_roles_gin
    ON chunks USING gin (allowed_roles);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ── 4. Immutable query & ingestion audit log ────────────────────
CREATE TABLE IF NOT EXISTS audit_logs (
    log_id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id          uuid NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    user_id            text,
    event_type         text NOT NULL,
    method             text,
    question_sha256    text,
    retrieved_chunk_ids uuid[],
    budget_tokens      integer,
    context_tokens     integer,
    latency_ms         double precision,
    status             text NOT NULL,
    created_at         timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_time
    ON audit_logs (tenant_id, created_at DESC);

-- ── 5. Fail-closed Row-Level Security (use a non-superuser role) ─
-- Your app sets `SET LOCAL app.current_tenant_id = '<uuid>';` per request.
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;

ALTER TABLE audit_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE audit_logs FORCE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation_documents ON documents
    USING (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid);

CREATE POLICY tenant_isolation_chunks ON chunks
    USING (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid);

CREATE POLICY tenant_isolation_audit_logs ON audit_logs
    USING (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid);

-- ── 6. Permission-aware hybrid search (BM25-style + vector + RRF) ─
CREATE OR REPLACE FUNCTION hybrid_search_chunks(
    p_tenant_id       uuid,
    p_allowed_roles   text[],
    p_query_text      text,
    p_query_embedding vector(384),
    p_candidate_k     integer DEFAULT 50,
    p_limit           integer DEFAULT 20,
    p_rrf_k           integer DEFAULT 60
)
RETURNS TABLE (
    chunk_id      uuid,
    doc_id        uuid,
    page_num      integer,
    section_title text,
    content       text,
    token_count   integer,
    lexical_score double precision,
    cosine_dist   double precision,
    rrf_score     double precision
)
LANGUAGE sql STABLE AS $$
WITH q AS (
    SELECT websearch_to_tsquery('english', p_query_text) AS tsq
),
lexical AS (
    SELECT
        c.chunk_id,
        ts_rank_cd(c.tsv, q.tsq)::double precision AS lex_score,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.tsv, q.tsq) DESC) AS rnk
    FROM chunks c, q
    WHERE c.tenant_id = p_tenant_id
      AND c.allowed_roles && p_allowed_roles
      AND c.tsv @@ q.tsq
    LIMIT p_candidate_k
),
semantic AS (
    SELECT
        c.chunk_id,
        (c.embedding <=> p_query_embedding)::double precision AS cos_dist,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> p_query_embedding ASC) AS rnk
    FROM chunks c
    WHERE c.tenant_id = p_tenant_id
      AND c.allowed_roles && p_allowed_roles
    LIMIT p_candidate_k
),
fused AS (
    SELECT
        COALESCE(l.chunk_id, s.chunk_id) AS chunk_id,
        COALESCE(l.lex_score, 0.0) AS lexical_score,
        COALESCE(s.cos_dist, 1.0) AS cosine_dist,
        (
            COALESCE(1.0 / (p_rrf_k + l.rnk), 0.0)
            + COALESCE(1.0 / (p_rrf_k + s.rnk), 0.0)
        )::double precision AS rrf_score
    FROM lexical l
    FULL OUTER JOIN semantic s ON l.chunk_id = s.chunk_id
)
SELECT
    c.chunk_id,
    c.doc_id,
    c.page_num,
    c.section_title,
    c.content,
    c.token_count,
    f.lexical_score,
    f.cosine_dist,
    f.rrf_score
FROM fused f
JOIN chunks c ON c.chunk_id = f.chunk_id
ORDER BY f.rrf_score DESC
LIMIT p_limit;
$$;