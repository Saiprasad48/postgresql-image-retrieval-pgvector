# PostgreSQL-Based Content-Based Image Retrieval

**Repository Owner:** Sai Prasad Reddy Kukudala  
**Project Type:** Group Project — CS 5513 Advanced Database Management Systems  
**Timeline:** January 2026 – May 2026

## Overview

This project implements a content-based image retrieval system inside PostgreSQL. Instead of searching images by file name, caption, or manually assigned tags, the system searches by visual similarity. Each image is converted into a 2048-dimensional ResNet-50 embedding, stored inside PostgreSQL, and retrieved using vector similarity search.

The project uses PostgreSQL as more than a storage layer. Image metadata, embeddings, exact vector search, approximate nearest-neighbor search, filtered retrieval, compact vector scoring, and benchmark analysis are handled through database-side logic.

## Problem Statement

Modern image collections need fast similarity search, but many systems separate vector search from relational metadata filtering. This can make it harder to combine nearest-neighbor retrieval with SQL predicates such as class labels or categories.

This project explores how PostgreSQL can support image retrieval directly using vector indexes and custom database extensions.

## Key Features

- Stores image metadata and 2048-dimensional embeddings in PostgreSQL.
- Uses `pgvector` with `halfvec(2048)` for vector storage.
- Supports exact top-k retrieval using L2 distance.
- Builds an HNSW index for approximate nearest-neighbor search.
- Implements `pg_adaptvec`, a PostgreSQL C extension for adaptive filtered vector search.
- Implements `pg_compactvec`, a PostgreSQL C extension for compact vector retrieval using scalar-quantized vectors.
- Evaluates retrieval quality using Recall@5, top-1 agreement, same-label@5, and latency.
- Benchmarks the system on a 50,000-image CIFAR-10 workload.

## Tech Stack

- PostgreSQL 15
- pgvector
- Docker / Docker Compose
- Python
- ResNet-50 embeddings
- CIFAR-10 dataset
- C extensions for PostgreSQL
- SQL / PL/pgSQL
- HNSW indexing
- Pandas / NumPy / benchmark scripts

## System Architecture

```text
Image Dataset
     |
     v
Offline Processing
(metadata + query split + ResNet-50 embeddings)
     |
     v
PostgreSQL Storage Layer
(images table + halfvec(2048) + HNSW index)
     |
     +-------------------------+
     |                         |
     v                         v
Baseline Retrieval        Custom Extensions
Exact top-k / HNSW        pg_adaptvec + pg_compactvec
     |                         |
     +------------+------------+
                  v
        Benchmark and Analysis
```

## Database Design

The main table stores one row per image:

```sql
CREATE TABLE images (
    image_id INT PRIMARY KEY,
    label TEXT,
    path TEXT,
    embedding halfvec(2048)
);
```

The compact retrieval path uses a second table:

```sql
CREATE TABLE compact_images (
    image_id INT PRIMARY KEY,
    label TEXT NOT NULL,
    path TEXT NOT NULL,
    embedding halfvec(2048) NOT NULL,
    q_embedding SMALLINT[] NOT NULL,
    q_scale DOUBLE PRECISION NOT NULL,
    CHECK (array_length(q_embedding, 1) = 2048),
    CHECK (q_scale > 0)
);
```

## Custom Extensions

### pg_adaptvec

`pg_adaptvec` improves filtered vector search. A fixed ANN candidate count can perform poorly when a metadata filter is selective. For example, if a query asks for the nearest images with label `horse`, retrieving only the nearest 5 ANN candidates may not return enough horse images.

This extension estimates label selectivity inside PostgreSQL and computes an adaptive candidate count:

```text
C = min(max_c, ceil(alpha * K / selectivity))
```

It then retrieves candidates, applies the label filter, reranks by vector distance, and returns the final top-k results.

### pg_compactvec

`pg_compactvec` explores compact vector retrieval. It stores a scalar-quantized representation of each embedding using `SMALLINT[]` values and a per-vector scale. The compact representation is used for approximate shortlist generation, and the original full embedding is used for reranking.

This demonstrates a database-side approach for reducing vector representation cost while preserving ranking quality.

## Experimental Results

The system was evaluated on 50,000 CIFAR-10 images with 2048-dimensional ResNet-50 embeddings.

Main results:

- The full database-side pipeline was successfully built and tested.
- `pg_adaptvec` reduced one filtered horse-query runtime from **891.052 ms** to **203.033 ms**.
- The 20-query benchmark achieved **Recall@5 = 1.000** and **top-1 agreement = 1.000** against the exact baseline for the tested workload.
- The compact vector representation reduced average per-vector storage from about **4100 bytes** to **2912 bytes** for the quantized representation plus scale.
- `pg_compactvec` preserved retrieval quality, but the current prototype was slower than the optimized pgvector baseline in repeated latency benchmarks.

## Repository Structure

```text
.
├── docker-compose.yml          # PostgreSQL / pgvector environment
├── requirements.txt            # Python dependencies
├── 002_create_hnsw_index.sql   # HNSW index creation script
├── src/                        # Python source files
├── sql/                        # SQL schema and query scripts
├── scripts/                    # Loading, setup, and benchmark scripts
├── extension/                  # PostgreSQL C extension source code
├── results/                    # Benchmark outputs and selected result plots
└── README.md
```

## How to Run

Start the PostgreSQL environment:

```bash
docker compose up -d
```

Create and activate a Python environment:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create database objects and indexes using the SQL scripts:

```bash
psql -U postgres -d postgres -f 002_create_hnsw_index.sql
```

Run the project scripts from the `scripts/` and `src/` folders in this order:

1. Generate or load image metadata.
2. Generate ResNet-50 embeddings.
3. Load embeddings into PostgreSQL.
4. Build the HNSW index.
5. Build and install the PostgreSQL extensions.
6. Load compact vector representations.
7. Run retrieval benchmarks.
8. Review outputs in the `results/` folder.

> Note: Raw datasets, generated embeddings, local database files, and virtual environments are not included in the repository. They can be regenerated using the project scripts.

## What I Learned

This project strengthened my understanding of vector databases, PostgreSQL extension development, approximate nearest-neighbor search, filtered vector retrieval, and database-side benchmarking. It also showed the importance of reporting both strengths and limitations: `pg_adaptvec` produced a clear filtered-search speedup, while `pg_compactvec` preserved quality but still needs optimization to outperform mature vector-search paths.

## Future Improvements

- Add broader benchmarks across more query types and datasets.
- Optimize `pg_compactvec` by reducing array reconstruction overhead.
- Store compact vectors in a more efficient binary layout.
- Add an index or block-pruning strategy for compact vector search.
- Compare scalar quantization with product quantization.
- Improve automation for full reproducibility from dataset download to benchmark generation.

## Author

Sai Prasad Reddy Kukudala
