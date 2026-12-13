NVCC ?= nvcc
CC ?= cc
ARCH ?= sm_60
N ?= 384
ITERS ?= 100
CPPFLAGS += -Dnx=$(N) -Dny=$(N) -Dnz=$(N) -DITMAX=$(ITERS)
NVCCFLAGS ?= -O2 -std=c++11 -arch=$(ARCH)
CFLAGS ?= -O2 -std=c99
OMPFLAGS ?= -fopenmp
LDLIBS ?= -lm

.PHONY: all run run-cpu run-omp compare clean

all: adi3d-gpu adi3d-cpu adi3d-omp

adi3d-gpu: adi3d.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -o $@ $<

adi3d-cpu: adi3d.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $< $(LDLIBS)

adi3d-omp: adi3d_omp.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

adi3d-cpu-dump: adi3d.c ../common/dump_arrays.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -DDUMP_ARRAYS -o $@ adi3d.c $(LDLIBS)

adi3d-omp-dump: adi3d_omp.c ../common/dump_arrays.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -DDUMP_ARRAYS -o $@ adi3d_omp.c $(LDLIBS)

adi3d-gpu-dump: adi3d.cu ../common/dump_arrays.h
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -DDUMP_ARRAYS -o $@ adi3d.cu

compare-arrays: ../common/compare_arrays.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

run: adi3d-gpu
	./adi3d-gpu

run-cpu: adi3d-cpu
	ulimit -s unlimited && ./adi3d-cpu

run-omp: adi3d-omp
	./adi3d-omp

compare: adi3d-cpu-dump adi3d-omp-dump adi3d-gpu-dump compare-arrays
	mkdir -p compare/cpu compare/omp compare/gpu
	cd compare/cpu && ../../adi3d-cpu-dump > cpu.out
	cd compare/omp && OMP_NUM_THREADS=1 ../../adi3d-omp-dump > omp.out
	cd compare/gpu && ../../adi3d-gpu-dump > gpu.out
	./compare-arrays 1e-12 compare/cpu/a.bin compare/gpu/a.bin
	./compare-arrays 1e-12 compare/omp/a.bin compare/gpu/a.bin

clean:
	rm -f adi3d-gpu adi3d-cpu adi3d-omp adi3d-cpu-dump adi3d-omp-dump adi3d-gpu-dump compare-arrays
	rm -rf compare
