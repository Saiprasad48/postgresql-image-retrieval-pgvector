CREATE TABLE images (
    image_id SERIAL PRIMARY KEY,
    label TEXT,
    path TEXT,
    embedding vector(2048)
);
