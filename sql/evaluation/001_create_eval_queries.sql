DROP TABLE IF EXISTS eval_queries;

CREATE TABLE eval_queries AS
WITH ranked AS (
    SELECT image_id, label, path, q_embedding, q_scale, embedding,
           ROW_NUMBER() OVER (PARTITION BY label ORDER BY image_id) AS rn
    FROM compact_images
)
SELECT image_id, label, path, q_embedding, q_scale, embedding
FROM ranked
WHERE rn <= 2
ORDER BY label, image_id;

SELECT image_id, label, path
FROM eval_queries;
