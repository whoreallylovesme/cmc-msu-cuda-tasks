#include <math.h>

#include "../common/cuda_utils.cuh"

#ifdef DUMP_ARRAYS
#include "../common/dump_arrays.h"
#endif

#define MAXEPS 0.01
#define ITMAX 100
#ifndef nx
#define nx 384
#endif
#ifndef ny
#define ny 384
#endif
#ifndef nz
#define nz 384
#endif
#define INDEX(i, j, k) (((size_t)(i) * ny + (j)) * nz + (k))
#define ELEMENT_COUNT ((size_t)nx * ny * nz)
#define ARRAY_BYTES (ELEMENT_COUNT * sizeof(double))
#define REDUCTION_THREADS 256
#define SCAN_CHUNK 1024

__global__ void initialize(double *A) {
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx || j >= ny || k >= nz) {
        return;
    }

    size_t index = INDEX(i, j, k);
    if (i == 0 || j == 0 || k == 0 ||
        i == nx - 1 || j == ny - 1 || k == nz - 1) {
        A[index] = 10.0 * i / (nx - 1) +
                   10.0 * j / (ny - 1) +
                   10.0 * k / (nz - 1);
    } else {
        A[index] = 0;
    }
}

__global__ void scanX(double *A, int start) {
    int k = blockIdx.x % (nz - 2) + 1;
    int j = blockIdx.x / (nz - 2) + 1;
    unsigned int tid = threadIdx.x;
    int length = nx - 2 - start;
    if (length > SCAN_CHUNK) {
        length = SCAN_CHUNK;
    }

    extern __shared__ double data[];
    double *coefficient = data;
    double *constant = data + blockDim.x;
    double boundary = A[INDEX(start, j, k)];
    double next = tid < length ? A[INDEX(start + tid + 2, j, k)] : 0.0;
    coefficient[tid] = tid < length ? 0.5 : 1.0;
    constant[tid] = tid < length ? next / 2 : 0.0;

    for (unsigned int distance = 1; distance < blockDim.x; distance <<= 1) {
        __syncthreads();
        double previousCoefficient = tid >= distance ? coefficient[tid - distance] : 1.0;
        double previousConstant = tid >= distance ? constant[tid - distance] : 0.0;
        __syncthreads();
        if (tid >= distance) {
            double currentCoefficient = coefficient[tid];
            double currentConstant = constant[tid];
            coefficient[tid] = currentCoefficient * previousCoefficient;
            constant[tid] = currentCoefficient * previousConstant + currentConstant;
        }
    }

    if (tid < length) {
        A[INDEX(start + tid + 1, j, k)] = coefficient[tid] * boundary + constant[tid];
    }
}

__global__ void scanY(double *A, int start) {
    int k = blockIdx.x % (nz - 2) + 1;
    int i = blockIdx.x / (nz - 2) + 1;
    unsigned int tid = threadIdx.x;
    int length = ny - 2 - start;
    if (length > SCAN_CHUNK) {
        length = SCAN_CHUNK;
    }

    extern __shared__ double data[];
    double *coefficient = data;
    double *constant = data + blockDim.x;
    double boundary = A[INDEX(i, start, k)];
    double next = tid < length ? A[INDEX(i, start + tid + 2, k)] : 0.0;
    coefficient[tid] = tid < length ? 0.5 : 1.0;
    constant[tid] = tid < length ? next / 2 : 0.0;

    for (unsigned int distance = 1; distance < blockDim.x; distance <<= 1) {
        __syncthreads();
        double previousCoefficient = tid >= distance ? coefficient[tid - distance] : 1.0;
        double previousConstant = tid >= distance ? constant[tid - distance] : 0.0;
        __syncthreads();
        if (tid >= distance) {
            double currentCoefficient = coefficient[tid];
            double currentConstant = constant[tid];
            coefficient[tid] = currentCoefficient * previousCoefficient;
            constant[tid] = currentCoefficient * previousConstant + currentConstant;
        }
    }

    if (tid < length) {
        A[INDEX(i, start + tid + 1, k)] = coefficient[tid] * boundary + constant[tid];
    }
}

__global__ void scanZ(double *A, int start, double *blockMaxima) {
    int j = blockIdx.x % (ny - 2) + 1;
    int i = blockIdx.x / (ny - 2) + 1;
    unsigned int tid = threadIdx.x;
    int length = nz - 2 - start;
    if (length > SCAN_CHUNK) {
        length = SCAN_CHUNK;
    }

    extern __shared__ double data[];
    double *coefficient = data;
    double *constant = data + blockDim.x;
    double boundary = A[INDEX(i, j, start)];
    double next = tid < length ? A[INDEX(i, j, start + tid + 2)] : 0.0;
    double oldValue = tid < length ? A[INDEX(i, j, start + tid + 1)] : 0.0;
    coefficient[tid] = tid < length ? 0.5 : 1.0;
    constant[tid] = tid < length ? next / 2 : 0.0;

    for (unsigned int distance = 1; distance < blockDim.x; distance <<= 1) {
        __syncthreads();
        double previousCoefficient = tid >= distance ? coefficient[tid - distance] : 1.0;
        double previousConstant = tid >= distance ? constant[tid - distance] : 0.0;
        __syncthreads();
        if (tid >= distance) {
            double currentCoefficient = coefficient[tid];
            double currentConstant = constant[tid];
            coefficient[tid] = currentCoefficient * previousCoefficient;
            constant[tid] = currentCoefficient * previousConstant + currentConstant;
        }
    }

    double change = 0.0;
    if (tid < length) {
        double value = coefficient[tid] * boundary + constant[tid];
        change = fabs(oldValue - value);
        A[INDEX(i, j, start + tid + 1)] = value;
    }
    __syncthreads();
    reduceBlockMax(change, tid, blockDim.x, &blockMaxima[blockIdx.x]);
}

int threadCount(int length) {
    int threads = 32;
    while (threads < length) {
        threads <<= 1;
    }
    return threads;
}

int main() {
    SAFE_CALL(cudaSetDevice(0));
    cudaDeviceProp properties;
    SAFE_CALL(cudaGetDeviceProperties(&properties, 0));
    printf("GPU=%s\n", properties.name);
    printf("GPU_MEMORY=%zu bytes (%.2f MiB)\n",
           (size_t)properties.totalGlobalMem,
           properties.totalGlobalMem / (1024.0 * 1024.0));
    printf("SIZE=%dx%dx%d\n", nx, ny, nz);

    double *A;
    double *blockMaxima;
    double *deviceEps;
    int xLines = (ny - 2) * (nz - 2);
    int yLines = (nx - 2) * (nz - 2);
    int zLines = (nx - 2) * (ny - 2);
    SAFE_CALL(cudaMalloc((void **)&A, ARRAY_BYTES));
    SAFE_CALL(cudaMalloc((void **)&blockMaxima,
                         (size_t)zLines * sizeof(double)));
    SAFE_CALL(cudaMalloc((void **)&deviceEps, sizeof(double)));

    dim3 initBlock(8, 8, 4);
    dim3 initGrid((nz + initBlock.x - 1) / initBlock.x,
                  (ny + initBlock.y - 1) / initBlock.y,
                  (nx + initBlock.z - 1) / initBlock.z);
    cudaEvent_t start;
    cudaEvent_t stop;
    SAFE_CALL(cudaEventCreate(&start));
    SAFE_CALL(cudaEventCreate(&stop));
    SAFE_CALL(cudaEventRecord(start, 0));

    initialize<<<initGrid, initBlock>>>(A);
    SAFE_CALL(cudaGetLastError());

    int completed = 0;
    for (int it = 1; it <= ITMAX; ++it) {
        for (int start = 0; start < nx - 2; start += SCAN_CHUNK) {
            int length = nx - 2 - start;
            if (length > SCAN_CHUNK) length = SCAN_CHUNK;
            int threads = threadCount(length);
            size_t sharedBytes = 2 * threads * sizeof(double);
            scanX<<<xLines, threads, sharedBytes>>>(A, start);
            SAFE_CALL(cudaGetLastError());
        }
        for (int start = 0; start < ny - 2; start += SCAN_CHUNK) {
            int length = ny - 2 - start;
            if (length > SCAN_CHUNK) length = SCAN_CHUNK;
            int threads = threadCount(length);
            size_t sharedBytes = 2 * threads * sizeof(double);
            scanY<<<yLines, threads, sharedBytes>>>(A, start);
            SAFE_CALL(cudaGetLastError());
        }
        for (int start = 0; start < nz - 2; start += SCAN_CHUNK) {
            int length = nz - 2 - start;
            if (length > SCAN_CHUNK) length = SCAN_CHUNK;
            int threads = threadCount(length);
            size_t sharedBytes = 2 * threads * sizeof(double);
            scanZ<<<zLines, threads, sharedBytes>>>(A, start, blockMaxima);
            SAFE_CALL(cudaGetLastError());
        }
        reduceEps<<<1, REDUCTION_THREADS,
                    REDUCTION_THREADS * sizeof(double)>>>(blockMaxima, zLines, deviceEps);
        SAFE_CALL(cudaGetLastError());

        double eps;
        SAFE_CALL(cudaMemcpy(&eps, deviceEps, sizeof(eps), cudaMemcpyDeviceToHost));
        completed = it;
        printf("IT=%d, EPS=%.7E\n", it, eps);
        if (eps < MAXEPS) {
            break;
        }
    }

    SAFE_CALL(cudaEventRecord(stop, 0));
    SAFE_CALL(cudaEventSynchronize(stop));
    float milliseconds;
    SAFE_CALL(cudaEventElapsedTime(&milliseconds, start, stop));
    SAFE_CALL(cudaEventDestroy(start));
    SAFE_CALL(cudaEventDestroy(stop));

#ifdef DUMP_ARRAYS
    double *hostA = (double *)malloc(ARRAY_BYTES);
    if (hostA == NULL) {
        fprintf(stderr, "Host memory allocation failed\n");
        return EXIT_FAILURE;
    }
    SAFE_CALL(cudaMemcpy(hostA, A, ARRAY_BYTES, cudaMemcpyDeviceToHost));
    dumpArray("a.bin", hostA, ELEMENT_COUNT);
    free(hostA);
#endif

    SAFE_CALL(cudaFree(deviceEps));
    SAFE_CALL(cudaFree(blockMaxima));
    SAFE_CALL(cudaFree(A));

    printf("ITERS=%d\n", completed);
    printf("TIME=%.6fs\n", milliseconds / 1000.0);
    return EXIT_SUCCESS;
}
