NVCC ?= nvcc
CC ?= cc
ARCH ?= sm_60
N ?= 384
CPPFLAGS += -Dnx=$(N) -Dny=$(N) -Dnz=$(N)
NVCCFLAGS ?= -O2 -std=c++11 -arch=$(ARCH)
CFLAGS ?= -O2 -std=c99
OMPFLAGS ?= -fopenmp
LDLIBS ?= -lm

.PHONY: all run run-cpu run-omp clean

all: adi3d-gpu adi3d-cpu adi3d-omp

adi3d-gpu: adi3d.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -o $@ $<

adi3d-cpu: adi3d.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $< $(LDLIBS)

adi3d-omp: adi3d_omp.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

run: adi3d-gpu
	./adi3d-gpu

run-cpu: adi3d-cpu
	ulimit -s unlimited && ./adi3d-cpu

run-omp: adi3d-omp
	./adi3d-omp

clean:
	rm -f adi3d-gpu adi3d-cpu adi3d-omp
