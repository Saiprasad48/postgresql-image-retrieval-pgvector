import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
from tqdm import tqdm
from psycopg2.extras import execute_batch

from src.db_connect import get_connection


PARQUET_FILE = "data/processed/embeddings.parquet"
BATCH_SIZE = 500


def vector_to_pg(vector):
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


def main():
    df = pd.read_parquet(PARQUET_FILE)
    print(f"Loaded parquet with shape: {df.shape}")

    conn = get_connection()
    cur = conn.cursor()

    insert_sql = """
        INSERT INTO images (image_id, label, path, embedding)
        VALUES (%s, %s, %s, %s::halfvec)
    """

    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Preparing rows"):
        records.append(
            (
                int(row["image_id"]),
                str(row["label"]),
                str(row["path"]),
                vector_to_pg(row["embedding"]),
            )
        )

    for i in tqdm(range(0, len(records), BATCH_SIZE), desc="Inserting batches"):
        batch = records[i:i + BATCH_SIZE]
        execute_batch(cur, insert_sql, batch, page_size=BATCH_SIZE)
        conn.commit()

    cur.close()
    conn.close()
    print("Finished loading embeddings into PostgreSQL.")


if __name__ == "__main__":
    main()