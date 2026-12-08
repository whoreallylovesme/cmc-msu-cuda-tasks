NVCC ?= nvcc
CC ?= cc
ARCH ?= sm_60
L ?= 384
CPPFLAGS += -DL=$(L)
NVCCFLAGS ?= -O2 -std=c++11 -arch=$(ARCH)
CFLAGS ?= -O2 -std=c99
OMPFLAGS ?= -fopenmp
LDLIBS ?= -lm

.PHONY: all run run-cpu run-omp clean

all: jac3d jac3d-cpu jac3d-omp

jac3d: jac3d.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -o $@ $<

jac3d-cpu: jac3d.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $< $(LDLIBS)

jac3d-omp: jac3d_omp.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

run: jac3d
	./jac3d

run-cpu: jac3d-cpu
	ulimit -s unlimited && ./jac3d-cpu

run-omp: jac3d-omp
	./jac3d-omp

clean:
	rm -f jac3d jac3d-cpu jac3d-omp
