UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB      := lit_operator/liblit.dylib
LIBFLAGS := -dynamiclib
else
LIB      := lit_operator/liblit.so
LIBFLAGS := -shared -fPIC
endif
CC ?= cc
CORES := lit_operator/lit_core.c lit_operator/lit_operator.c lit_operator/dense.c

.PHONY: lib clean
lib: $(LIB)
$(LIB): $(CORES) lit_operator/lit_core.h lit_operator/lit_operator.h lit_operator/dense.h
	$(CC) -O2 -std=c11 -Wall -Wextra -I lit_operator $(LIBFLAGS) $(CORES) -o $(LIB)
clean:
	rm -f $(LIB)
