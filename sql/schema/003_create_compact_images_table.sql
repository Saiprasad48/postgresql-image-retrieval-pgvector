DROP TABLE IF EXISTS compact_images;

CREATE TABLE compact_images (
    image_id     INT PRIMARY KEY,
    label        TEXT NOT NULL,
    path         TEXT NOT NULL,
    embedding    halfvec(2048) NOT NULL,
    q_embedding  SMALLINT[] NOT NULL,
    q_scale      DOUBLE PRECISION NOT NULL,
    CHECK (array_length(q_embedding, 1) = 2048),
    CHECK (q_scale > 0)
);

CREATE INDEX idx_compact_images_label ON compact_images(label);
