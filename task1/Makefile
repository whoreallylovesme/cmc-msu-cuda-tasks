NVCC ?= nvcc
CC ?= cc
ARCH ?= sm_60
L ?= 384
ITERS ?= 100
CPPFLAGS += -DL=$(L) -DITMAX=$(ITERS)
NVCCFLAGS ?= -O2 -std=c++11 -arch=$(ARCH)
CFLAGS ?= -O2 -std=c99
OMPFLAGS ?= -fopenmp
LDLIBS ?= -lm

.PHONY: all run run-cpu run-omp compare clean

all: jac3d jac3d-cpu jac3d-omp

jac3d: jac3d.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -o $@ $<

jac3d-cpu: jac3d.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $< $(LDLIBS)

jac3d-omp: jac3d_omp.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

jac3d-cpu-dump: jac3d.c ../common/dump_arrays.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -DDUMP_ARRAYS -o $@ jac3d.c $(LDLIBS)

jac3d-omp-dump: jac3d_omp.c ../common/dump_arrays.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -DDUMP_ARRAYS -o $@ jac3d_omp.c $(LDLIBS)

jac3d-gpu-dump: jac3d.cu ../common/dump_arrays.h
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -DDUMP_ARRAYS -o $@ jac3d.cu

compare-arrays: ../common/compare_arrays.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

run: jac3d
	./jac3d

run-cpu: jac3d-cpu
	ulimit -s unlimited && ./jac3d-cpu

run-omp: jac3d-omp
	./jac3d-omp

compare: jac3d-cpu-dump jac3d-omp-dump jac3d-gpu-dump compare-arrays
	mkdir -p compare/cpu compare/omp compare/gpu
	ulimit -s unlimited && cd compare/cpu && ../../jac3d-cpu-dump > cpu.out
	cd compare/omp && OMP_NUM_THREADS=1 ../../jac3d-omp-dump > omp.out
	cd compare/gpu && ../../jac3d-gpu-dump > gpu.out
	./compare-arrays 0 compare/cpu/a.bin compare/gpu/a.bin compare/cpu/b.bin compare/gpu/b.bin
	./compare-arrays 0 compare/omp/a.bin compare/gpu/a.bin compare/omp/b.bin compare/gpu/b.bin

clean:
	rm -f jac3d jac3d-cpu jac3d-omp jac3d-cpu-dump jac3d-omp-dump jac3d-gpu-dump compare-arrays
	rm -rf compare
