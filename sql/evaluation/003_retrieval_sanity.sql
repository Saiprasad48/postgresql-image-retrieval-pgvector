\pset pager off

-- Query image used for sanity check
SELECT image_id, label, path
FROM eval_queries
LIMIT 1;

-- Exact pgvector baseline
SELECT image_id, label, path,
       embedding <-> dp_to_halfvec(
           (SELECT reconstruct_qvec(q_embedding, q_scale)
            FROM eval_queries
            LIMIT 1)
       ) AS exact_distance
FROM compact_images
ORDER BY exact_distance
LIMIT 5;

-- Compact approximate retrieval
SELECT *
FROM compactvec_topk_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    5,
    20
);

-- Compact shortlist + exact rerank
SELECT *
FROM compactvec_topk_rerank_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    5,
    20
);
