\pset pager off

EXPLAIN ANALYZE
SELECT *
FROM compactvec_topk_c(
    (SELECT reconstruct_qvec(q_embedding, q_scale)
     FROM eval_queries
     LIMIT 1),
    5,
    20
);

EXPLAIN ANALYZE
SELECT image_id, label, path,
       embedding <-> (
           SELECT embedding
           FROM eval_queries
           LIMIT 1
       ) AS distance
FROM compact_images
ORDER BY distance
LIMIT 5;
