\pset pager off
\timing on

-- Pick one query image
SELECT image_id, label, path
FROM eval_queries
WHERE label = 'horse'
LIMIT 1;

-- Exact filtered baseline using full embedding
EXPLAIN ANALYZE
SELECT image_id, label, path,
       embedding <-> (
           SELECT embedding
           FROM eval_queries
           WHERE label = 'horse'
           LIMIT 1
       ) AS distance
FROM compact_images
WHERE label = 'horse'
ORDER BY distance
LIMIT 5;

-- pg_adaptvec adaptive filtered retrieval
EXPLAIN ANALYZE
SELECT *
FROM adaptvec_topk_label_c(
    (SELECT embedding::text
     FROM eval_queries
     WHERE label = 'horse'
     LIMIT 1),
    5,
    'horse',
    2.0,
    500
);
