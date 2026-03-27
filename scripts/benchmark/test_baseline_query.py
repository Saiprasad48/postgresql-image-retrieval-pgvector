import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd

from src.db_connect import get_connection


def vector_to_pg(vector):
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


def main():
    df = pd.read_parquet("data/processed/embeddings.parquet")
    query_row = df.iloc[0]

    query_vec = vector_to_pg(query_row["embedding"])
    query_label = str(query_row["label"])

    print(f"Using query image_id: {query_row['image_id']}")
    print(f"Using query label: {query_label}")

    conn = get_connection()
    cur = conn.cursor()

    print("\n--- baseline_exact_topk ---")
    cur.execute(
        "SELECT * FROM baseline_exact_topk(%s::halfvec, %s);",
        (query_vec, 5)
    )
    for row in cur.fetchall():
        print(row)

    print("\n--- baseline_hnsw_topk ---")
    cur.execute(
        "SELECT * FROM baseline_hnsw_topk(%s::halfvec, %s);",
        (query_vec, 5)
    )
    for row in cur.fetchall():
        print(row)

    print("\n--- baseline_hnsw_topk_label ---")
    cur.execute(
        "SELECT * FROM baseline_hnsw_topk_label(%s::halfvec, %s, %s);",
        (query_vec, 5, query_label)
    )
    for row in cur.fetchall():
        print(row)

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
