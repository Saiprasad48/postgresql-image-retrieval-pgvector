#include "postgres.h"
#include "fmgr.h"
#include "executor/spi.h"
#include "utils/builtins.h"
#include "funcapi.h"
#include "catalog/pg_type.h"
#include "utils/memutils.h"
#include "access/tupdesc.h"
#include <math.h>

PG_MODULE_MAGIC;

Datum adaptvec_candidate_count_c(PG_FUNCTION_ARGS);
Datum estimate_label_selectivity_c(PG_FUNCTION_ARGS);
Datum adaptvec_topk_label_c(PG_FUNCTION_ARGS);

PG_FUNCTION_INFO_V1(adaptvec_candidate_count_c);
PG_FUNCTION_INFO_V1(estimate_label_selectivity_c);
PG_FUNCTION_INFO_V1(adaptvec_topk_label_c);

/*
 * adaptvec_candidate_count_c(k, s, alpha, max_c)
 * Returns: min(max_c, ceil(alpha * k / s)), but never less than k.
 */
Datum
adaptvec_candidate_count_c(PG_FUNCTION_ARGS)
{
    int32 k = PG_GETARG_INT32(0);
    float8 s = PG_GETARG_FLOAT8(1);
    float8 alpha = PG_GETARG_FLOAT8(2);
    int32 max_c = PG_GETARG_INT32(3);
    int32 c;

    if (s <= 0.0)
        PG_RETURN_INT32(max_c);

    c = (int32) ceil(alpha * ((float8) k) / s);

    if (c > max_c)
        c = max_c;

    if (c < k)
        c = k;

    PG_RETURN_INT32(c);
}

/*
 * estimate_label_selectivity_c(target_label)
 * Computes COUNT(*) WHERE label = target_label / COUNT(*)
 */
Datum
estimate_label_selectivity_c(PG_FUNCTION_ARGS)
{
    text *label_text = PG_GETARG_TEXT_PP(0);
    char *label = text_to_cstring(label_text);

    int spi_rc;
    uint64 total_count = 0;
    uint64 label_count = 0;
    bool isnull;

    Oid argtypes[1] = {TEXTOID};
    Datum values[1];
    const char nulls[1] = {' '};

    values[0] = CStringGetTextDatum(label);

    if (SPI_connect() != SPI_OK_CONNECT)
        elog(ERROR, "SPI_connect failed");

    spi_rc = SPI_execute("SELECT COUNT(*) FROM images", true, 0);
    if (spi_rc != SPI_OK_SELECT)
    {
        SPI_finish();
        elog(ERROR, "failed to execute total count query");
    }

    if (SPI_processed > 0)
    {
        Datum d = SPI_getbinval(SPI_tuptable->vals[0],
                                SPI_tuptable->tupdesc,
                                1,
                                &isnull);
        if (!isnull)
            total_count = DatumGetInt64(d);
    }

    spi_rc = SPI_execute_with_args(
        "SELECT COUNT(*) FROM images WHERE label = $1",
        1,
        argtypes,
        values,
        nulls,
        true,
        0
    );

    if (spi_rc != SPI_OK_SELECT)
    {
        SPI_finish();
        elog(ERROR, "failed to execute label count query");
    }

    if (SPI_processed > 0)
    {
        Datum d = SPI_getbinval(SPI_tuptable->vals[0],
                                SPI_tuptable->tupdesc,
                                1,
                                &isnull);
        if (!isnull)
            label_count = DatumGetInt64(d);
    }

    SPI_finish();

    if (total_count == 0)
        PG_RETURN_FLOAT8(0.0);

    PG_RETURN_FLOAT8((float8) label_count / (float8) total_count);
}

Datum
adaptvec_topk_label_c(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    typedef struct
    {
        int row_count;
        int current_row;

        int32 *image_ids;
        char **labels;
        char **paths;
        float8 *distances;

        float8 selectivity;
        int32 candidate_count;
    } adaptvec_result_ctx;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        adaptvec_result_ctx *ctx;

        text   *query_vec_text = PG_GETARG_TEXT_PP(0);
        int32   k = PG_GETARG_INT32(1);
        text   *target_label_text = PG_GETARG_TEXT_PP(2);
        float8  alpha = PG_GETARG_FLOAT8(3);
        int32   max_c = PG_GETARG_INT32(4);

        char   *query_vec = text_to_cstring(query_vec_text);
        char   *target_label = text_to_cstring(target_label_text);

        float8 selectivity;
        int32 candidate_count;

        char *sql;
        int spi_rc;
        TupleDesc tupdesc;

        Oid argtypes[2] = {TEXTOID, TEXTOID};
        Datum values[2];
        const char nulls[2] = {' ', ' '};

        uint64 i;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);

        ctx = (adaptvec_result_ctx *) palloc0(sizeof(adaptvec_result_ctx));

        if (k <= 0)
            ereport(ERROR, (errmsg("k must be > 0")));
        if (alpha <= 0.0)
            ereport(ERROR, (errmsg("alpha must be > 0")));
        if (max_c <= 0)
            ereport(ERROR, (errmsg("max_c must be > 0")));

        if (SPI_connect() != SPI_OK_CONNECT)
            ereport(ERROR, (errmsg("SPI_connect failed")));

        /*
         * Step 1: estimate selectivity
         */
        values[0] = CStringGetTextDatum(target_label);

        spi_rc = SPI_execute("SELECT COUNT(*)::float8 FROM images", true, 1);
        if (spi_rc != SPI_OK_SELECT || SPI_processed != 1)
        {
            SPI_finish();
            ereport(ERROR, (errmsg("failed to query total image count")));
        }

        {
            bool isnull;
            Datum d = SPI_getbinval(SPI_tuptable->vals[0],
                                    SPI_tuptable->tupdesc,
                                    1,
                                    &isnull);
            float8 total_count;

            if (isnull)
            {
                SPI_finish();
                ereport(ERROR, (errmsg("total image count is NULL")));
            }

            total_count = DatumGetFloat8(d);

            spi_rc = SPI_execute_with_args(
                "SELECT COUNT(*)::float8 FROM images WHERE label = $1",
                1,
                argtypes + 1,   /* TEXTOID for target_label only */
                values,
                nulls,
                true,
                1);

            if (spi_rc != SPI_OK_SELECT || SPI_processed != 1)
            {
                SPI_finish();
                ereport(ERROR, (errmsg("failed to query label image count")));
            }

            {
                Datum d2 = SPI_getbinval(SPI_tuptable->vals[0],
                                         SPI_tuptable->tupdesc,
                                         1,
                                         &isnull);
                float8 label_count;

                if (isnull)
                {
                    SPI_finish();
                    ereport(ERROR, (errmsg("label image count is NULL")));
                }

                label_count = DatumGetFloat8(d2);

                if (total_count <= 0.0)
                    selectivity = 0.0;
                else
                    selectivity = label_count / total_count;
            }
        }

        /*
         * Step 2: candidate count
         */
        if (selectivity <= 0.0)
            candidate_count = max_c;
        else
        {
            candidate_count = (int32) ceil(alpha * ((float8) k) / selectivity);

            if (candidate_count > max_c)
                candidate_count = max_c;
            if (candidate_count < k)
                candidate_count = k;
        }

        /*
         * Step 3: run adaptive search
         * query_vec is text and cast to halfvec inside SQL
         */
        sql = psprintf(
            "WITH candidates AS ( "
            "  SELECT image_id, label, path, (embedding <-> $1::halfvec) AS distance "
            "  FROM images "
            "  ORDER BY embedding <-> $1::halfvec "
            "  LIMIT %d "
            ") "
            "SELECT image_id, label, path, distance "
            "FROM candidates "
            "WHERE label = $2 "
            "ORDER BY distance "
            "LIMIT %d",
            candidate_count,
            k
        );

        values[0] = CStringGetTextDatum(query_vec);
        values[1] = CStringGetTextDatum(target_label);

        spi_rc = SPI_execute_with_args(
            sql,
            2,
            argtypes,
            values,
            nulls,
            true,
            0
        );

        if (spi_rc != SPI_OK_SELECT)
        {
            SPI_finish();
            ereport(ERROR, (errmsg("adaptive retrieval query failed")));
        }

        ctx->row_count = (int) SPI_processed;
        ctx->current_row = 0;
        ctx->selectivity = selectivity;
        ctx->candidate_count = candidate_count;

        if (ctx->row_count > 0)
        {
            ctx->image_ids = (int32 *) palloc(sizeof(int32) * ctx->row_count);
            ctx->labels = (char **) palloc(sizeof(char *) * ctx->row_count);
            ctx->paths = (char **) palloc(sizeof(char *) * ctx->row_count);
            ctx->distances = (float8 *) palloc(sizeof(float8) * ctx->row_count);

            for (i = 0; i < SPI_processed; i++)
            {
                HeapTuple tuple = SPI_tuptable->vals[i];
                TupleDesc tupdesc = SPI_tuptable->tupdesc;
                bool isnull;
                Datum d;

                d = SPI_getbinval(tuple, tupdesc, 1, &isnull);
                ctx->image_ids[i] = isnull ? 0 : DatumGetInt32(d);

                d = SPI_getbinval(tuple, tupdesc, 2, &isnull);
                ctx->labels[i] = isnull ? pstrdup("") : TextDatumGetCString(d);

                d = SPI_getbinval(tuple, tupdesc, 3, &isnull);
                ctx->paths[i] = isnull ? pstrdup("") : TextDatumGetCString(d);

                d = SPI_getbinval(tuple, tupdesc, 4, &isnull);
                ctx->distances[i] = isnull ? 0.0 : DatumGetFloat8(d);
            }
        }


        

        SPI_finish();

        

        funcctx->user_fctx = ctx;

        tupdesc = CreateTemplateTupleDesc(6);
        TupleDescInitEntry(tupdesc, (AttrNumber) 1, "image_id", INT4OID, -1, 0);
        TupleDescInitEntry(tupdesc, (AttrNumber) 2, "label", TEXTOID, -1, 0);
        TupleDescInitEntry(tupdesc, (AttrNumber) 3, "path", TEXTOID, -1, 0);
        TupleDescInitEntry(tupdesc, (AttrNumber) 4, "distance", FLOAT8OID, -1, 0);
        TupleDescInitEntry(tupdesc, (AttrNumber) 5, "selectivity", FLOAT8OID, -1, 0);
        TupleDescInitEntry(tupdesc, (AttrNumber) 6, "candidate_count", INT4OID, -1, 0);

        funcctx->tuple_desc = BlessTupleDesc(tupdesc);

        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();

    {
        adaptvec_result_ctx *ctx = (adaptvec_result_ctx *) funcctx->user_fctx;

        if (ctx->current_row < ctx->row_count)
        {
            Datum values[6];
            bool nulls[6] = {false, false, false, false, false, false};
            HeapTuple tuple;
            Datum result;
            int i = ctx->current_row;

            values[0] = Int32GetDatum(ctx->image_ids[i]);
            values[1] = CStringGetTextDatum(ctx->labels[i]);
            values[2] = CStringGetTextDatum(ctx->paths[i]);
            values[3] = Float8GetDatum(ctx->distances[i]);
            values[4] = Float8GetDatum(ctx->selectivity);
            values[5] = Int32GetDatum(ctx->candidate_count);

            tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
            result = HeapTupleGetDatum(tuple);

            ctx->current_row++;

            SRF_RETURN_NEXT(funcctx, result);
        }
        else
        {
            SRF_RETURN_DONE(funcctx);
        }
    }
}
