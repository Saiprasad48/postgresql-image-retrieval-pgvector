EXTENSION = pg_adaptvec
MODULE_big = pg_adaptvec
OBJS = src/pg_adaptvec.o
DATA = sql/pg_adaptvec--0.1.sql

PG_CONFIG = pg_config
PGXS := $(shell $(PG_CONFIG) --pgxs)
include $(PGXS)
