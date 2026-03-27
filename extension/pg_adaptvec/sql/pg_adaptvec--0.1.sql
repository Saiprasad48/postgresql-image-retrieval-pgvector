CREATE FUNCTION adaptvec_candidate_count_c(integer, double precision, double precision, integer)
RETURNS integer
AS 'MODULE_PATHNAME', 'adaptvec_candidate_count_c'
LANGUAGE C STRICT;

CREATE FUNCTION estimate_label_selectivity_c(text)
RETURNS double precision
AS 'MODULE_PATHNAME', 'estimate_label_selectivity_c'
LANGUAGE C STRICT;


CREATE FUNCTION adaptvec_topk_label_c(
    query_vec text,
    k integer,
    target_label text,
    alpha double precision,
    max_c integer
)
RETURNS TABLE (
    image_id integer,
    label text,
    path text,
    distance double precision,
    selectivity double precision,
    candidate_count integer
)
AS 'MODULE_PATHNAME', 'adaptvec_topk_label_c'
LANGUAGE C STRICT;