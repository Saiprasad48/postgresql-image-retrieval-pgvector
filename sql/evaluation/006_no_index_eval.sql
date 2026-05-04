\pset pager off
\timing on

-- Query image
SELECT image_id, label, path
FROM eval_queries
LIMIT 1;

-- ============================================================
-- A. Exact search with indexes enabled
-- ============================================================

SET enable_indexscan = on;
SET enable_bitmapscan = on;
SET enable_seqscan = on;

EXPLAIN ANALYZE
SELECT image_id, label, path,
       embedding <-> dp_to_halfvec(
           (SELECT reconstruct_qvec(q_embedding, q_scale)
            FROM eval_queries
            LIMIT 1)
       ) AS distance
FROM compact_images
ORDER BY distance
LIMIT 5;

-- ============================================================
-- B. Exact brute-force search with index scans disabled
-- ============================================================

SET enable_indexscan = off;
SET enable_bitmapscan = off;
SET enable_seqscan = on;

EXPLAIN ANALYZE
SELECT image_id, label, path,
       embedding <-> dp_to_halfvec(
           (SELECT reconstruct_qvec(q_embedding, q_scale)
            FROM eval_queries
            LIMIT 1)
       ) AS distance
FROM compact_images
ORDER BY distance
LIMIT 5;

-- ============================================================
-- C. Compact approximate retrieval
-- ============================================================

EXPLAIN ANALYZE
SELECT *
FROM compactvec_topk_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    5,
    20
);

-- ============================================================
-- D. Compact shortlist + exact rerank
-- ============================================================

EXPLAIN ANALYZE
SELECT *
FROM compactvec_topk_rerank_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    5,
    20
);

RESET enable_indexscan;
RESET enable_bitmapscan;
RESET enable_seqscan;
