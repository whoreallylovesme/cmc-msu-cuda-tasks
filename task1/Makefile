NVCC ?= nvcc
ARCH ?= sm_60
L ?= 384
CPPFLAGS += -DL=$(L)
NVCCFLAGS ?= -O2 -std=c++11 -arch=$(ARCH)

.PHONY: all run clean

all: jac3d

jac3d: jac3d.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -o $@ $<

run: jac3d
	./jac3d

clean:
	rm -f jac3d
