#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>

#include <stdio.h>
#include <stdlib.h>

#define Max(a, b) ((a) > (b) ? (a) : (b))

#define SAFE_CALL(call)                                                       \
    do {                                                                      \
        const cudaError_t safe_call_status = (call);                           \
        if (safe_call_status != cudaSuccess) {                                 \
            fprintf(stderr, "ERROR [%s] in line %d, %s: %s\n",                \
                    __FILE__, __LINE__, #call,                                \
                    cudaGetErrorString(safe_call_status));                     \
            exit(EXIT_FAILURE);                                                \
        }                                                                     \
    } while (0)

__device__ void reduceBlockMax(double value, unsigned int tid,
                               unsigned int blockSize, double *result) {
    extern __shared__ double values[];
    values[tid] = value;
    __syncthreads();

    for (unsigned int stride = blockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            values[tid] = Max(values[tid], values[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        *result = values[0];
    }
}

__global__ void reduceEps(const double *blockMaxima, unsigned int blockCount,
                          double *eps) {
    double maximum = 0.0;
    for (unsigned int index = threadIdx.x; index < blockCount; index += blockDim.x) {
        maximum = Max(maximum, blockMaxima[index]);
    }
    reduceBlockMax(maximum, threadIdx.x, blockDim.x, eps);
}

#endif
