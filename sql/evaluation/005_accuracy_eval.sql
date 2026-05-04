\pset pager off

DROP TABLE IF EXISTS eval_accuracy_results;

CREATE TABLE eval_accuracy_results (
    query_id INT,
    query_label TEXT,
    method TEXT,
    candidate_k INT,
    recall_at_5 DOUBLE PRECISION,
    same_label_at_5 DOUBLE PRECISION,
    top1_match BOOLEAN
);

WITH candidate_settings(candidate_k) AS (
    VALUES (5), (10), (20), (50), (100), (200), (500)
),
exact_results AS (
    SELECT q.image_id AS query_id,
           q.label AS query_label,
           r.image_id AS result_id,
           ROW_NUMBER() OVER (
               PARTITION BY q.image_id
               ORDER BY r.embedding <-> dp_to_halfvec(reconstruct_qvec(q.q_embedding, q.q_scale))
           ) AS rank
    FROM eval_queries q
    CROSS JOIN compact_images r
),
exact_top5 AS (
    SELECT *
    FROM exact_results
    WHERE rank <= 5
),
compact_approx AS (
    SELECT q.image_id AS query_id,
           q.label AS query_label,
           cs.candidate_k,
           r.image_id AS result_id,
           r.label AS result_label,
           ROW_NUMBER() OVER (
               PARTITION BY q.image_id, cs.candidate_k
               ORDER BY r.approx_distance
           ) AS rank
    FROM eval_queries q
    CROSS JOIN candidate_settings cs
    CROSS JOIN LATERAL compactvec_topk_c(
        reconstruct_qvec(q.q_embedding, q.q_scale),
        5,
        cs.candidate_k
    ) r
),
compact_rerank AS (
    SELECT q.image_id AS query_id,
           q.label AS query_label,
           cs.candidate_k,
           r.image_id AS result_id,
           r.label AS result_label,
           ROW_NUMBER() OVER (
               PARTITION BY q.image_id, cs.candidate_k
               ORDER BY r.exact_distance
           ) AS rank
    FROM eval_queries q
    CROSS JOIN candidate_settings cs
    CROSS JOIN LATERAL compactvec_topk_rerank_c(
        reconstruct_qvec(q.q_embedding, q.q_scale),
        5,
        cs.candidate_k
    ) r
),
approx_metrics AS (
    SELECT ca.query_id,
           ca.query_label,
           'compact_approx' AS method,
           ca.candidate_k,
           COUNT(et.result_id)::double precision / 5.0 AS recall_at_5,
           SUM(CASE WHEN ca.result_label = ca.query_label THEN 1 ELSE 0 END)::double precision / 5.0 AS same_label_at_5,
           MAX(CASE WHEN ca.rank = 1 AND et.rank = 1 AND ca.result_id = et.result_id THEN 1 ELSE 0 END)::boolean AS top1_match
    FROM compact_approx ca
    LEFT JOIN exact_top5 et
      ON ca.query_id = et.query_id
     AND ca.result_id = et.result_id
    WHERE ca.rank <= 5
    GROUP BY ca.query_id, ca.query_label, ca.candidate_k
),
rerank_metrics AS (
    SELECT cr.query_id,
           cr.query_label,
           'compact_rerank' AS method,
           cr.candidate_k,
           COUNT(et.result_id)::double precision / 5.0 AS recall_at_5,
           SUM(CASE WHEN cr.result_label = cr.query_label THEN 1 ELSE 0 END)::double precision / 5.0 AS same_label_at_5,
           MAX(CASE WHEN cr.rank = 1 AND et.rank = 1 AND cr.result_id = et.result_id THEN 1 ELSE 0 END)::boolean AS top1_match
    FROM compact_rerank cr
    LEFT JOIN exact_top5 et
      ON cr.query_id = et.query_id
     AND cr.result_id = et.result_id
    WHERE cr.rank <= 5
    GROUP BY cr.query_id, cr.query_label, cr.candidate_k
)
INSERT INTO eval_accuracy_results
SELECT * FROM approx_metrics
UNION ALL
SELECT * FROM rerank_metrics;

SELECT method,
       candidate_k,
       ROUND(AVG(recall_at_5)::numeric, 3) AS avg_recall_at_5,
       ROUND(AVG(same_label_at_5)::numeric, 3) AS avg_same_label_at_5,
       ROUND(AVG(CASE WHEN top1_match THEN 1 ELSE 0 END)::numeric, 3) AS top1_match_rate
FROM eval_accuracy_results
GROUP BY method, candidate_k
ORDER BY method, candidate_k;
