CREATE INDEX IF NOT EXISTS idx_images_embedding_hnsw
ON images
USING hnsw (embedding halfvec_l2_ops);
