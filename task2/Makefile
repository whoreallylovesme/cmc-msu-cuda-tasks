NVCC ?= nvcc
ARCH ?= sm_60
N ?= 384
CPPFLAGS += -Dnx=$(N) -Dny=$(N) -Dnz=$(N)
NVCCFLAGS ?= -O2 -std=c++11 -arch=$(ARCH)

.PHONY: all run clean

all: adi3d-gpu

adi3d-gpu: adi3d.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -o $@ $<

run: adi3d-gpu
	./adi3d-gpu

clean:
	rm -f adi3d-gpu
