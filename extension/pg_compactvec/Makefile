EXTENSION = pg_compactvec
MODULE_big = pg_compactvec
OBJS = src/pg_compactvec.o

DATA = sql/pg_compactvec--0.1.sql

PG_CONFIG ?= /usr/lib/postgresql/15/bin/pg_config
PGXS := $(shell $(PG_CONFIG) --pgxs)
include $(PGXS)
