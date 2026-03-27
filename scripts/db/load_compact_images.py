#!/usr/bin/env python3

import math
import os
from typing import List, Tuple

import psycopg2
from psycopg2.extras import execute_batch


DB_HOST = os.getenv("PGHOST", "localhost")
DB_PORT = os.getenv("PGPORT", "5432")
DB_NAME = os.getenv("PGDATABASE", "imagedb")
DB_USER = os.getenv("PGUSER", "postgres")
DB_PASS = os.getenv("PGPASSWORD", "postgres")

BATCH_SIZE = 500
DIM = 2048
QMAX = 32767


def parse_embedding(raw) -> List[float]:
    """
    Converts the embedding returned by PostgreSQL into a Python list[float].
    Handles:
      - Python list/tuple
      - pgvector-like text form: '[0.1,0.2,...]'
      - string with braces/brackets
    """
    if isinstance(raw, (list, tuple)):
        vec = [float(x) for x in raw]
    elif isinstance(raw, str):
        s = raw.strip()
        s = s.replace("{", "[").replace("}", "]")
        s = s.strip("[]")
        if not s:
            vec = []
        else:
            vec = [float(x.strip()) for x in s.split(",")]
    else:
        raise TypeError(f"Unsupported embedding type: {type(raw)}")

    if len(vec) != DIM:
        raise ValueError(f"Expected dimension {DIM}, got {len(vec)}")

    return vec


def quantize_vector(vec: List[float]) -> Tuple[List[int], float]:
    """
    Per-vector scalar quantization:
      q_scale = max(abs(x_i)) / 32767
      q_i = round(x_i / q_scale)

    Special case:
      zero vector => q_scale = 1.0 and all q_i = 0
    """
    max_abs = max(abs(x) for x in vec)

    if max_abs == 0.0:
        return [0] * len(vec), 1.0

    q_scale = max_abs / QMAX
    q_embedding = []

    for x in vec:
        q = int(round(x / q_scale))
        if q > QMAX:
            q = QMAX
        elif q < -QMAX:
            q = -QMAX
        q_embedding.append(q)

    return q_embedding, q_scale


def main() -> None:
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASS,
    )
    conn.autocommit = False

    try:
        with conn.cursor() as cur:
            print("Reading from images...")
            cur.execute("""
                SELECT image_id, label, path, embedding::text
                FROM images
                ORDER BY image_id
            """)
            rows = cur.fetchall()

        print(f"Fetched {len(rows)} rows")

        insert_sql = """
            INSERT INTO compact_images (
                image_id, label, path, embedding, q_embedding, q_scale
            )
            VALUES (%s, %s, %s, %s::halfvec, %s, %s)
            ON CONFLICT (image_id) DO UPDATE
            SET label = EXCLUDED.label,
                path = EXCLUDED.path,
                embedding = EXCLUDED.embedding,
                q_embedding = EXCLUDED.q_embedding,
                q_scale = EXCLUDED.q_scale
        """

        batch = []
        total = 0

        with conn.cursor() as cur:

            cur.execute("""
                SELECT current_database(),
                    current_user,
                    inet_server_addr(),
                    inet_server_port(),
                    version()
            """)
            print("CONNECTED TO:", cur.fetchone())



            for image_id, label, path, embedding_text in rows:
                vec = parse_embedding(embedding_text)
                q_embedding, q_scale = quantize_vector(vec)

                batch.append((
                    image_id,
                    label,
                    path,
                    embedding_text,
                    q_embedding,
                    q_scale,
                ))

                if len(batch) >= BATCH_SIZE:
                    execute_batch(cur, insert_sql, batch, page_size=BATCH_SIZE)
                    conn.commit()
                    total += len(batch)
                    print(f"Inserted/updated {total} rows")
                    batch.clear()

            if batch:
                execute_batch(cur, insert_sql, batch, page_size=BATCH_SIZE)
                conn.commit()
                total += len(batch)
                print(f"Inserted/updated {total} rows")

        print("Done.")

        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM compact_images")
            print("ROW COUNT INSIDE SCRIPT DB:", cur.fetchone()[0])

    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
