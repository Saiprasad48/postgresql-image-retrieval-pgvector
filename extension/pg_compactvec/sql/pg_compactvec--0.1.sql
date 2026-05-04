CREATE OR REPLACE FUNCTION qdist_l2_c(
    q_embedding SMALLINT[],
    q_scale DOUBLE PRECISION,
    query_vec DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION
AS 'MODULE_PATHNAME', 'qdist_l2_c'
LANGUAGE C
IMMUTABLE
STRICT
PARALLEL SAFE;

CREATE OR REPLACE FUNCTION compactvec_topk_c(
    query_vec DOUBLE PRECISION[],
    k INTEGER,
    candidate_k INTEGER
)
RETURNS TABLE (
    image_id INTEGER,
    label TEXT,
    path TEXT,
    approx_distance DOUBLE PRECISION
)
AS 'MODULE_PATHNAME', 'compactvec_topk_c'
LANGUAGE C
STABLE
STRICT;

CREATE OR REPLACE FUNCTION compactvec_topk_rerank_c(
    query_vec DOUBLE PRECISION[],
    k INTEGER,
    candidate_k INTEGER
)
RETURNS TABLE (
    image_id INTEGER,
    label TEXT,
    path TEXT,
    approx_distance DOUBLE PRECISION,
    exact_distance DOUBLE PRECISION
)
AS 'MODULE_PATHNAME', 'compactvec_topk_rerank_c'
LANGUAGE C
STABLE
STRICT;

CREATE OR REPLACE FUNCTION reconstruct_qvec(
    q_embedding SMALLINT[],
    q_scale DOUBLE PRECISION
)
RETURNS DOUBLE PRECISION[]
LANGUAGE SQL
IMMUTABLE
STRICT
AS $$
    SELECT array_agg((val::double precision) * q_scale ORDER BY ord)
    FROM unnest(q_embedding) WITH ORDINALITY AS t(val, ord);
$$;

CREATE OR REPLACE FUNCTION dp_to_halfvec(query_vec DOUBLE PRECISION[])
RETURNS halfvec
LANGUAGE SQL
IMMUTABLE
STRICT
AS $$
    SELECT ('[' || array_to_string(query_vec, ',') || ']')::halfvec
$$;