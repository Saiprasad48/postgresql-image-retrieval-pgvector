DROP TABLE IF EXISTS images;

CREATE TABLE images (
    image_id INTEGER PRIMARY KEY,
    label TEXT NOT NULL,
    path TEXT NOT NULL,
    embedding halfvec(2048) NOT NULL
);
