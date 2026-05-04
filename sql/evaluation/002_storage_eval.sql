\pset pager off

SELECT
    'embedding_halfvec' AS representation,
    AVG(pg_column_size(embedding)) AS avg_bytes
FROM compact_images;

SELECT
    'quantized_smallint_array_plus_scale' AS representation,
    AVG(pg_column_size(q_embedding) + pg_column_size(q_scale)) AS avg_bytes
FROM compact_images;

SELECT
    pg_size_pretty(pg_total_relation_size('images')) AS images_total_size,
    pg_size_pretty(pg_total_relation_size('compact_images')) AS compact_images_total_size;

SELECT
    relname AS object_name,
    pg_size_pretty(pg_relation_size(oid)) AS size
FROM pg_class
WHERE relname LIKE '%images%'
   OR relname LIKE '%embedding%'
ORDER BY pg_relation_size(oid) DESC;
