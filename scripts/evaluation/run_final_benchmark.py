#!/usr/bin/env python3

import csv
import os
import statistics
import time
from typing import List, Dict, Any, Tuple

import psycopg2


DB_CONFIG = {
    "host": os.getenv("PGHOST", "localhost"),
    "port": os.getenv("PGPORT", "5432"),
    "dbname": os.getenv("PGDATABASE", "imagedb"),
    "user": os.getenv("PGUSER", "postgres"),
    "password": os.getenv("PGPASSWORD", "postgres"),
}

K = 5
CANDIDATE_K_VALUES = [5, 10, 20, 50, 100, 200, 500]

RESULT_DIR = "results/evaluation"
os.makedirs(RESULT_DIR, exist_ok=True)


def parse_vector_text(vec_text: str) -> List[float]:
    vec_text = vec_text.strip()

    if vec_text.startswith("[") and vec_text.endswith("]"):
        vec_text = vec_text[1:-1]
    elif vec_text.startswith("{") and vec_text.endswith("}"):
        vec_text = vec_text[1:-1]

    if not vec_text:
        return []

    return [float(x) for x in vec_text.split(",")]


def timed_query(cur, sql: str, params: Tuple[Any, ...]) -> Tuple[List[Tuple], float]:
    start = time.perf_counter()
    cur.execute(sql, params)
    rows = cur.fetchall()
    end = time.perf_counter()
    return rows, (end - start) * 1000.0


def recall_at_k(result_ids: List[int], exact_ids: List[int], k: int) -> float:
    return len(set(result_ids[:k]).intersection(set(exact_ids[:k]))) / float(k)


def top1_match(result_ids: List[int], exact_ids: List[int]) -> bool:
    return bool(result_ids and exact_ids and result_ids[0] == exact_ids[0])


def same_label_at_k(rows: List[Tuple], query_label: str, label_index: int, k: int) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows[:k] if row[label_index] == query_label) / float(k)


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    values_sorted = sorted(values)
    idx = int(round((len(values_sorted) - 1) * p))
    return values_sorted[idx]


def set_index_mode(cur, enabled: bool) -> None:
    if enabled:
        cur.execute("SET enable_indexscan = on")
        cur.execute("SET enable_bitmapscan = on")
        cur.execute("SET enable_seqscan = on")
    else:
        cur.execute("SET enable_indexscan = off")
        cur.execute("SET enable_bitmapscan = off")
        cur.execute("SET enable_seqscan = on")


def main() -> None:
    conn = psycopg2.connect(**DB_CONFIG)

    exact_sql = """
        SELECT image_id, label, path,
               embedding <-> dp_to_halfvec(%s::double precision[]) AS distance
        FROM compact_images
        ORDER BY distance
        LIMIT %s
    """

    compact_approx_sql = """
        SELECT image_id, label, path, approx_distance
        FROM compactvec_topk_c(%s::double precision[], %s, %s)
    """

    compact_rerank_sql = """
        SELECT image_id, label, path, approx_distance, exact_distance
        FROM compactvec_topk_rerank_c(%s::double precision[], %s, %s)
    """

    with conn.cursor() as cur:
        cur.execute("""
            SELECT image_id, label, path, embedding::text
            FROM eval_queries
            ORDER BY label, image_id
        """)
        query_rows = cur.fetchall()

    print(f"Loaded {len(query_rows)} evaluation queries")

    detailed_rows: List[Dict[str, Any]] = []

    with conn.cursor() as cur:
        for query_id, query_label, query_path, embedding_text in query_rows:
            query_vec = parse_vector_text(embedding_text)

            if len(query_vec) != 2048:
                raise ValueError(f"Query {query_id} has dimension {len(query_vec)}, expected 2048")

            print(f"Running query_id={query_id}, label={query_label}")

            # ------------------------------------------------------------
            # Ground truth: exact no-index sequential scan
            # This is the reference set for Recall@5.
            # ------------------------------------------------------------
            set_index_mode(cur, enabled=False)
            exact_no_index_rows, exact_no_index_ms = timed_query(cur, exact_sql, (query_vec, K))
            exact_ids = [row[0] for row in exact_no_index_rows]

            detailed_rows.append({
                "query_id": query_id,
                "query_label": query_label,
                "method": "exact_no_index",
                "candidate_k": "",
                "latency_ms": exact_no_index_ms,
                "recall_at_5": 1.0,
                "same_label_at_5": same_label_at_k(exact_no_index_rows, query_label, 1, K),
                "top1_match": True,
                "result_ids": "|".join(str(x) for x in exact_ids),
            })

            # ------------------------------------------------------------
            # Indexed pgvector/HNSW baseline.
            # Compared against exact_no_index ground truth.
            # ------------------------------------------------------------
            set_index_mode(cur, enabled=True)
            exact_index_rows, exact_index_ms = timed_query(cur, exact_sql, (query_vec, K))
            exact_index_ids = [row[0] for row in exact_index_rows]

            detailed_rows.append({
                "query_id": query_id,
                "query_label": query_label,
                "method": "exact_index_enabled",
                "candidate_k": "",
                "latency_ms": exact_index_ms,
                "recall_at_5": recall_at_k(exact_index_ids, exact_ids, K),
                "same_label_at_5": same_label_at_k(exact_index_rows, query_label, 1, K),
                "top1_match": top1_match(exact_index_ids, exact_ids),
                "result_ids": "|".join(str(x) for x in exact_index_ids),
            })

            # ------------------------------------------------------------
            # Compact methods.
            # ------------------------------------------------------------
            for candidate_k in CANDIDATE_K_VALUES:
                approx_rows, approx_ms = timed_query(
                    cur,
                    compact_approx_sql,
                    (query_vec, K, candidate_k),
                )
                approx_ids = [row[0] for row in approx_rows]

                detailed_rows.append({
                    "query_id": query_id,
                    "query_label": query_label,
                    "method": "compact_approx",
                    "candidate_k": candidate_k,
                    "latency_ms": approx_ms,
                    "recall_at_5": recall_at_k(approx_ids, exact_ids, K),
                    "same_label_at_5": same_label_at_k(approx_rows, query_label, 1, K),
                    "top1_match": top1_match(approx_ids, exact_ids),
                    "result_ids": "|".join(str(x) for x in approx_ids),
                })

                rerank_rows, rerank_ms = timed_query(
                    cur,
                    compact_rerank_sql,
                    (query_vec, K, candidate_k),
                )
                rerank_ids = [row[0] for row in rerank_rows]

                detailed_rows.append({
                    "query_id": query_id,
                    "query_label": query_label,
                    "method": "compact_rerank",
                    "candidate_k": candidate_k,
                    "latency_ms": rerank_ms,
                    "recall_at_5": recall_at_k(rerank_ids, exact_ids, K),
                    "same_label_at_5": same_label_at_k(rerank_rows, query_label, 1, K),
                    "top1_match": top1_match(rerank_ids, exact_ids),
                    "result_ids": "|".join(str(x) for x in rerank_ids),
                })

    detailed_path = os.path.join(RESULT_DIR, "final_detailed_results_v2.csv")
    with open(detailed_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "query_id",
            "query_label",
            "method",
            "candidate_k",
            "latency_ms",
            "recall_at_5",
            "same_label_at_5",
            "top1_match",
            "result_ids",
        ])
        writer.writeheader()
        writer.writerows(detailed_rows)

    summary_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for row in detailed_rows:
        key = (row["method"], str(row["candidate_k"]))
        summary_groups.setdefault(key, []).append(row)

    summary_rows = []

    for (method, candidate_k), rows in sorted(summary_groups.items()):
        latencies = [float(r["latency_ms"]) for r in rows]
        recalls = [float(r["recall_at_5"]) for r in rows]
        same_labels = [float(r["same_label_at_5"]) for r in rows]
        top1s = [1.0 if r["top1_match"] else 0.0 for r in rows]

        summary_rows.append({
            "method": method,
            "candidate_k": candidate_k,
            "num_queries": len(rows),
            "avg_latency_ms": statistics.mean(latencies),
            "p50_latency_ms": statistics.median(latencies),
            "p95_latency_ms": percentile(latencies, 0.95),
            "avg_recall_at_5": statistics.mean(recalls),
            "avg_same_label_at_5": statistics.mean(same_labels),
            "top1_match_rate": statistics.mean(top1s),
        })

    summary_path = os.path.join(RESULT_DIR, "final_summary_results_v2.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "method",
            "candidate_k",
            "num_queries",
            "avg_latency_ms",
            "p50_latency_ms",
            "p95_latency_ms",
            "avg_recall_at_5",
            "avg_same_label_at_5",
            "top1_match_rate",
        ])
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nWrote detailed results to: {detailed_path}")
    print(f"Wrote summary results to: {summary_path}")

    print("\nSummary:")
    for row in summary_rows:
        print(
            f"{row['method']:20s} "
            f"candidate_k={str(row['candidate_k']):>4s} "
            f"avg_latency={row['avg_latency_ms']:.2f} ms "
            f"p95={row['p95_latency_ms']:.2f} ms "
            f"recall@5={row['avg_recall_at_5']:.3f} "
            f"same_label@5={row['avg_same_label_at_5']:.3f} "
            f"top1={row['top1_match_rate']:.3f}"
        )

    conn.close()


if __name__ == "__main__":
    main()