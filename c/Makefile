# Makefile for the Colibrì-style Hy3 engine (c/hy3.c).
# Pure C, zero deps (OpenMP via the platform compiler). Streams BF16 safetensors
# from disk; routed experts cached per-layer in an LRU (int8 dequant-on-use).
#
# Build:
#   make            -> hy3  (Linux/macOS)
#   make hy3.exe    -> hy3.exe (Windows / MinGW-w64 / MSYS2, static)
#   make test       -> (no unit tests yet for hy3; placeholder)
#   make clean
#
# Run (after downloading the model into ./model):
#   python ../hy3_run.py chat --model ./model --n 64 --cap 16 --bits 8
#
# Env knobs the engine reads: SNAP (model dir), N_NEW (gen tokens), MTP (0/1).

IS_WIN := $(if $(filter Windows_NT,$(OS)),1,)
UNAME_S := $(shell uname -s 2>/dev/null)

ifeq ($(IS_WIN),1)
CC      = gcc
ARCH   ?= native
CFLAGS  = -D_FILE_OFFSET_BITS=64 -O3 -march=$(ARCH) -fopenmp -Wall -Wextra \
          -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-function
LDFLAGS = -lm -fopenmp -static
EXE     = .exe
else
CC      = gcc
ARCH   ?= native
CFLAGS  = -O3 -march=$(ARCH) -fopenmp -Wall -Wextra -Wno-unused-parameter \
          -Wno-misleading-indentation -Wno-unused-function
LDFLAGS = -lm -fopenmp
EXE     =
endif

all: hy3$(EXE)

hy3$(EXE): hy3.c st.h json.h compat.h
	$(CC) $(CFLAGS) hy3.c -o hy3$(EXE) $(LDFLAGS)

clean:
	rm -f hy3$(EXE)

.PHONY: all clean
