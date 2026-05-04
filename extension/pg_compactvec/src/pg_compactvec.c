#include "postgres.h"

#include "fmgr.h"
#include "utils/array.h"
#include "catalog/pg_type.h"
#include "executor/spi.h"
#include "funcapi.h"
#include "utils/tuplestore.h"

#include <math.h>

PG_MODULE_MAGIC;

PG_FUNCTION_INFO_V1(qdist_l2_c);
PG_FUNCTION_INFO_V1(compactvec_topk_c);
PG_FUNCTION_INFO_V1(compactvec_topk_rerank_c);

/*
 * Shared helper: compute L2 distance between reconstructed quantized vector
 * and query vector.
 */
static double
compute_quantized_l2(ArrayType *qarr, double q_scale, ArrayType *query_arr)
{
    int16      *q_values;
    Datum      *query_datums;
    bool       *query_nulls;
    int         q_ndim;
    int         query_ndim;
    int        *q_dims;
    int        *query_dims;
    int         q_nelems;
    int         query_nelems;
    int         i;
    double      sum_sq = 0.0;

    if (q_scale <= 0.0)
        ereport(ERROR,
                (errmsg("q_scale must be > 0")));

    if (ARR_ELEMTYPE(qarr) != INT2OID)
        ereport(ERROR,
                (errmsg("q_embedding must be SMALLINT[]")));

    q_ndim = ARR_NDIM(qarr);
    if (q_ndim != 1)
        ereport(ERROR,
                (errmsg("q_embedding must be one-dimensional")));

    q_dims = ARR_DIMS(qarr);
    q_nelems = ArrayGetNItems(q_ndim, q_dims);

    if (ARR_ELEMTYPE(query_arr) != FLOAT8OID)
        ereport(ERROR,
                (errmsg("query_vec must be DOUBLE PRECISION[]")));

    query_ndim = ARR_NDIM(query_arr);
    if (query_ndim != 1)
        ereport(ERROR,
                (errmsg("query_vec must be one-dimensional")));

    query_dims = ARR_DIMS(query_arr);
    query_nelems = ArrayGetNItems(query_ndim, query_dims);

    if (q_nelems != query_nelems)
        ereport(ERROR,
                (errmsg("dimension mismatch: q_embedding has %d elements but query_vec has %d elements",
                        q_nelems, query_nelems)));

    if (ARR_HASNULL(qarr))
        ereport(ERROR,
                (errmsg("q_embedding must not contain NULLs")));

    q_values = (int16 *) ARR_DATA_PTR(qarr);

    deconstruct_array(query_arr,
                      FLOAT8OID,
                      sizeof(float8),
                      FLOAT8PASSBYVAL,
                      TYPALIGN_DOUBLE,
                      &query_datums,
                      &query_nulls,
                      &query_nelems);

    for (i = 0; i < q_nelems; i++)
    {
        double recon;
        double qv;
        double diff;

        if (query_nulls[i])
            ereport(ERROR,
                    (errmsg("query_vec must not contain NULLs")));

        recon = ((double) q_values[i]) * q_scale;
        qv = DatumGetFloat8(query_datums[i]);
        diff = recon - qv;
        sum_sq += diff * diff;
    }

    pfree(query_datums);
    pfree(query_nulls);

    return sqrt(sum_sq);
}

static void
validate_topk_inputs(ArrayType *query_arr, int32 k, int32 candidate_k)
{
    int query_ndim;
    int *query_dims;
    int query_nelems;

    if (k <= 0)
        ereport(ERROR, (errmsg("k must be > 0")));

    if (candidate_k <= 0)
        ereport(ERROR, (errmsg("candidate_k must be > 0")));

    if (candidate_k < k)
        ereport(ERROR, (errmsg("candidate_k must be >= k")));

    if (ARR_ELEMTYPE(query_arr) != FLOAT8OID)
        ereport(ERROR,
                (errmsg("query_vec must be DOUBLE PRECISION[]")));

    query_ndim = ARR_NDIM(query_arr);
    if (query_ndim != 1)
        ereport(ERROR,
                (errmsg("query_vec must be one-dimensional")));

    query_dims = ARR_DIMS(query_arr);
    query_nelems = ArrayGetNItems(query_ndim, query_dims);

    if (query_nelems != 2048)
        ereport(ERROR,
                (errmsg("query_vec must have 2048 dimensions, got %d",
                        query_nelems)));

    if (ARR_HASNULL(query_arr))
        ereport(ERROR,
                (errmsg("query_vec must not contain NULLs")));
}

static void
check_materialize_context(ReturnSetInfo *rsinfo)
{
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
        ereport(ERROR,
                (errmsg("set-valued function called in context that cannot accept a set")));

    if (!(rsinfo->allowedModes & SFRM_Materialize))
        ereport(ERROR,
                (errmsg("materialize mode required, but it is not allowed in this context")));
}

Datum
qdist_l2_c(PG_FUNCTION_ARGS)
{
    ArrayType  *qarr;
    ArrayType  *query_arr;
    double      q_scale;
    double      dist;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
        PG_RETURN_NULL();

    qarr = PG_GETARG_ARRAYTYPE_P(0);
    q_scale = PG_GETARG_FLOAT8(1);
    query_arr = PG_GETARG_ARRAYTYPE_P(2);

    dist = compute_quantized_l2(qarr, q_scale, query_arr);

    PG_RETURN_FLOAT8(dist);
}

Datum
compactvec_topk_c(PG_FUNCTION_ARGS)
{
    ReturnSetInfo   *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    MemoryContext    per_query_ctx;
    MemoryContext    oldcontext;
    TupleDesc        tupdesc;
    Tuplestorestate *tupstore;

    ArrayType       *query_arr;
    int32            k;
    int32            candidate_k;

    Oid              argtypes[3];
    Datum            values[3];

    int              ret;
    uint64           i;

    check_materialize_context(rsinfo);

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
        ereport(ERROR,
                (errmsg("arguments must not be NULL")));

    query_arr = PG_GETARG_ARRAYTYPE_P(0);
    k = PG_GETARG_INT32(1);
    candidate_k = PG_GETARG_INT32(2);

    validate_topk_inputs(query_arr, k, candidate_k);

    per_query_ctx = rsinfo->econtext->ecxt_per_query_memory;
    oldcontext = MemoryContextSwitchTo(per_query_ctx);

    tupdesc = CreateTemplateTupleDesc(4);
    TupleDescInitEntry(tupdesc, (AttrNumber) 1, "image_id", INT4OID, -1, 0);
    TupleDescInitEntry(tupdesc, (AttrNumber) 2, "label", TEXTOID, -1, 0);
    TupleDescInitEntry(tupdesc, (AttrNumber) 3, "path", TEXTOID, -1, 0);
    TupleDescInitEntry(tupdesc, (AttrNumber) 4, "approx_distance", FLOAT8OID, -1, 0);
    tupdesc = BlessTupleDesc(tupdesc);

    tupstore = tuplestore_begin_heap(true, false, 1024);

    if (SPI_connect() != SPI_OK_CONNECT)
        ereport(ERROR, (errmsg("SPI_connect failed")));

    argtypes[0] = FLOAT8ARRAYOID;
    argtypes[1] = INT4OID;
    argtypes[2] = INT4OID;

    values[0] = PointerGetDatum(query_arr);
    values[1] = Int32GetDatum(k);
    values[2] = Int32GetDatum(candidate_k);

    ret = SPI_execute_with_args(
        "WITH shortlist AS ( "
        "    SELECT image_id, label, path, "
        "           qdist_l2_c(q_embedding, q_scale, $1) AS approx_distance "
        "    FROM compact_images "
        "    ORDER BY approx_distance "
        "    LIMIT $3 "
        ") "
        "SELECT image_id, label, path, approx_distance "
        "FROM shortlist "
        "ORDER BY approx_distance "
        "LIMIT $2",
        3,
        argtypes,
        values,
        NULL,
        true,
        0
    );

    if (ret != SPI_OK_SELECT)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("SPI_execute_with_args failed in compactvec_topk_c")));
    }

    for (i = 0; i < SPI_processed; i++)
    {
        HeapTuple   spi_tuple = SPI_tuptable->vals[i];
        TupleDesc   spi_tupdesc = SPI_tuptable->tupdesc;
        Datum       row_values[4];
        bool        row_nulls[4] = {false, false, false, false};
        bool        isnull;

        row_values[0] = SPI_getbinval(spi_tuple, spi_tupdesc, 1, &isnull);
        row_nulls[0] = isnull;

        row_values[1] = SPI_getbinval(spi_tuple, spi_tupdesc, 2, &isnull);
        row_nulls[1] = isnull;

        row_values[2] = SPI_getbinval(spi_tuple, spi_tupdesc, 3, &isnull);
        row_nulls[2] = isnull;

        row_values[3] = SPI_getbinval(spi_tuple, spi_tupdesc, 4, &isnull);
        row_nulls[3] = isnull;

        tuplestore_putvalues(tupstore, tupdesc, row_values, row_nulls);
    }

    SPI_finish();

    tuplestore_donestoring(tupstore);

    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    MemoryContextSwitchTo(oldcontext);

    PG_RETURN_NULL();
}

Datum
compactvec_topk_rerank_c(PG_FUNCTION_ARGS)
{
    ReturnSetInfo   *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    MemoryContext    per_query_ctx;
    MemoryContext    oldcontext;
    TupleDesc        tupdesc;
    Tuplestorestate *tupstore;

    ArrayType       *query_arr;
    int32            k;
    int32            candidate_k;

    Oid              argtypes[3];
    Datum            values[3];

    int              ret;
    uint64           i;

    check_materialize_context(rsinfo);

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
        ereport(ERROR,
                (errmsg("arguments must not be NULL")));

    query_arr = PG_GETARG_ARRAYTYPE_P(0);
    k = PG_GETARG_INT32(1);
    candidate_k = PG_GETARG_INT32(2);

    validate_topk_inputs(query_arr, k, candidate_k);

    per_query_ctx = rsinfo->econtext->ecxt_per_query_memory;
    oldcontext = MemoryContextSwitchTo(per_query_ctx);

    tupdesc = CreateTemplateTupleDesc(5);
    TupleDescInitEntry(tupdesc, (AttrNumber) 1, "image_id", INT4OID, -1, 0);
    TupleDescInitEntry(tupdesc, (AttrNumber) 2, "label", TEXTOID, -1, 0);
    TupleDescInitEntry(tupdesc, (AttrNumber) 3, "path", TEXTOID, -1, 0);
    TupleDescInitEntry(tupdesc, (AttrNumber) 4, "approx_distance", FLOAT8OID, -1, 0);
    TupleDescInitEntry(tupdesc, (AttrNumber) 5, "exact_distance", FLOAT8OID, -1, 0);
    tupdesc = BlessTupleDesc(tupdesc);

    tupstore = tuplestore_begin_heap(true, false, 1024);

    if (SPI_connect() != SPI_OK_CONNECT)
        ereport(ERROR, (errmsg("SPI_connect failed")));

    argtypes[0] = FLOAT8ARRAYOID;
    argtypes[1] = INT4OID;
    argtypes[2] = INT4OID;

    values[0] = PointerGetDatum(query_arr);
    values[1] = Int32GetDatum(k);
    values[2] = Int32GetDatum(candidate_k);

    ret = SPI_execute_with_args(
        "WITH shortlist AS ( "
        "    SELECT image_id, label, path, embedding, "
        "           qdist_l2_c(q_embedding, q_scale, $1) AS approx_distance "
        "    FROM compact_images "
        "    ORDER BY approx_distance "
        "    LIMIT $3 "
        ") "
        "SELECT image_id, label, path, approx_distance, "
        "       embedding <-> dp_to_halfvec($1) AS exact_distance "
        "FROM shortlist "
        "ORDER BY exact_distance "
        "LIMIT $2",
        3,
        argtypes,
        values,
        NULL,
        true,
        0
    );

    if (ret != SPI_OK_SELECT)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("SPI_execute_with_args failed in compactvec_topk_rerank_c")));
    }

    for (i = 0; i < SPI_processed; i++)
    {
        HeapTuple   spi_tuple = SPI_tuptable->vals[i];
        TupleDesc   spi_tupdesc = SPI_tuptable->tupdesc;
        Datum       row_values[5];
        bool        row_nulls[5] = {false, false, false, false, false};
        bool        isnull;

        row_values[0] = SPI_getbinval(spi_tuple, spi_tupdesc, 1, &isnull);
        row_nulls[0] = isnull;

        row_values[1] = SPI_getbinval(spi_tuple, spi_tupdesc, 2, &isnull);
        row_nulls[1] = isnull;

        row_values[2] = SPI_getbinval(spi_tuple, spi_tupdesc, 3, &isnull);
        row_nulls[2] = isnull;

        row_values[3] = SPI_getbinval(spi_tuple, spi_tupdesc, 4, &isnull);
        row_nulls[3] = isnull;

        row_values[4] = SPI_getbinval(spi_tuple, spi_tupdesc, 5, &isnull);
        row_nulls[4] = isnull;

        tuplestore_putvalues(tupstore, tupdesc, row_values, row_nulls);
    }

    SPI_finish();

    tuplestore_donestoring(tupstore);

    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    MemoryContextSwitchTo(oldcontext);

    PG_RETURN_NULL();
}