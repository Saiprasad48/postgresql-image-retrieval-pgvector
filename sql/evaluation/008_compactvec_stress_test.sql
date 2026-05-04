\pset pager off
\timing on

-- Query image
SELECT image_id, label, path
FROM eval_queries
LIMIT 1;

-- Exact top-1 baseline
SELECT image_id, label, path,
       embedding <-> (
           SELECT embedding
           FROM eval_queries
           LIMIT 1
       ) AS exact_distance
FROM compact_images
ORDER BY exact_distance
LIMIT 1;

-- Compact approximate with tiny candidate_k values
SELECT 'candidate_k_1' AS test, *
FROM compactvec_topk_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    1,
    1
);

SELECT 'candidate_k_2' AS test, *
FROM compactvec_topk_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    1,
    2
);

SELECT 'candidate_k_3' AS test, *
FROM compactvec_topk_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    1,
    3
);

-- Rerank with tiny candidate_k values
SELECT 'rerank_candidate_k_1' AS test, *
FROM compactvec_topk_rerank_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    1,
    1
);

SELECT 'rerank_candidate_k_2' AS test, *
FROM compactvec_topk_rerank_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    1,
    2
);

SELECT 'rerank_candidate_k_3' AS test, *
FROM compactvec_topk_rerank_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    1,
    3
);
