CREATE OR REPLACE FUNCTION baseline_hnsw_topk_label(
    query_vec halfvec(2048),
    k INTEGER,
    target_label TEXT
)
RETURNS TABLE (
    image_id INTEGER,
    label TEXT,
    path TEXT,
    distance DOUBLE PRECISION
)
LANGUAGE SQL
AS $$
    SELECT
        i.image_id,
        i.label,
        i.path,
        (i.embedding <-> query_vec) AS distance
    FROM images i
    WHERE i.label = target_label
    ORDER BY i.embedding <-> query_vec
    LIMIT k;
$$;
