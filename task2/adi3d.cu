#include <math.h>

#include "../common/cuda_utils.cuh"

#ifdef DUMP_ARRAYS
#include "../common/dump_arrays.h"
#endif

#define MAXEPS 0.01
#ifndef ITMAX
#define ITMAX 100
#endif
#ifndef nx
#define nx 384
#endif
#ifndef ny
#define ny 384
#endif
#ifndef nz
#define nz 384
#endif
#define BLOCK_THREADS 1024
#ifndef Z_THREADS
#define Z_THREADS 32
#endif
#ifndef Z_LOAD_WIDTH
#define Z_LOAD_WIDTH 32
#endif
#define Z_TILE (Z_LOAD_WIDTH - 1)
#define Z_STRIDE (Z_LOAD_WIDTH + 1)
#define INDEX(i, j, k) (((size_t)(i) * ny + (j)) * nz + (k))
#define ELEMENT_COUNT ((size_t)nx * ny * nz)
#define ARRAY_BYTES (ELEMENT_COUNT * sizeof(double))
#define GRID_SIZE(lines, threads) (((lines) + (threads) - 1) / (threads))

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

__global__ void passX(double *A) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    int k = line % (nz - 2) + 1;
    int j = line / (nz - 2) + 1;
    if (j >= ny - 1) {
        return;
    }

    double previous = A[INDEX(0, j, k)];
    #pragma unroll 8
    for (int i = 1; i < nx - 1; ++i) {
        double next = A[INDEX(i + 1, j, k)];
        double value = (previous + next) / 2;
        A[INDEX(i, j, k)] = value;
        previous = value;
    }
}

__global__ void passY(double *A) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    int k = line % (nz - 2) + 1;
    int i = line / (nz - 2) + 1;
    if (i >= nx - 1) {
        return;
    }

    double previous = A[INDEX(i, 0, k)];
    #pragma unroll 8
    for (int j = 1; j < ny - 1; ++j) {
        double next = A[INDEX(i, j + 1, k)];
        double value = (previous + next) / 2;
        A[INDEX(i, j, k)] = value;
        previous = value;
    }
}

__global__ void passZ(double *A, double *blockMaxima) {
    extern __shared__ double tile[];
    size_t *lineBases = (size_t *)(tile + Z_THREADS * Z_STRIDE);
    int line = blockIdx.x * Z_THREADS + threadIdx.x;
    int zLines = (nx - 2) * (ny - 2);
    bool valid = line < zLines;
    double previous = 0.0;
    double maximum = 0.0;

    if (valid) {
        int j = line % (ny - 2) + 1;
        int i = line / (ny - 2) + 1;
        size_t base = INDEX(i, j, 0);
        lineBases[threadIdx.x] = base;
        previous = A[base];
    }
    __syncthreads();

    for (int k0 = 1; k0 < nz - 1; k0 += Z_TILE) {
        int length = Z_TILE < nz - 1 - k0 ? Z_TILE : nz - 1 - k0;
        int loadWidth = length + 1;
        for (int index = threadIdx.x; index < Z_THREADS * Z_LOAD_WIDTH;
             index += Z_THREADS) {
            int localLine = index / Z_LOAD_WIDTH;
            int offset = index - localLine * Z_LOAD_WIDTH;
            if (offset < loadWidth &&
                blockIdx.x * Z_THREADS + localLine < zLines) {
                tile[localLine * Z_STRIDE + offset] =
                    __ldg(&A[lineBases[localLine] + k0 + offset]);
            }
        }
        __syncthreads();

        if (valid) {
            double *lineTile = tile + threadIdx.x * Z_STRIDE;
            double oldValue = lineTile[0];
            #pragma unroll 8
            for (int offset = 0; offset < length; ++offset) {
                double next = lineTile[offset + 1];
                double value = (previous + next) / 2;
                maximum = MAX(maximum, fabs(oldValue - value));
                lineTile[offset] = value;
                previous = value;
                oldValue = next;
            }
        }
        __syncthreads();

        for (int index = threadIdx.x; index < Z_THREADS * Z_TILE;
             index += Z_THREADS) {
            int localLine = index / Z_TILE;
            int offset = index - localLine * Z_TILE;
            if (offset < length &&
                blockIdx.x * Z_THREADS + localLine < zLines) {
                A[lineBases[localLine] + k0 + offset] =
                    tile[localLine * Z_STRIDE + offset];
            }
        }
        __syncthreads();
    }

    reduceBlockMax(maximum, threadIdx.x, Z_THREADS,
                   &blockMaxima[blockIdx.x]);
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
    printf("Z_CONFIG=threads=%d,load_width=%d,shared=%zu bytes\n",
           Z_THREADS, Z_LOAD_WIDTH,
           (size_t)Z_THREADS * (Z_STRIDE + 1) * sizeof(double));

    double *A;
    double *blockMaxima;
    double *deviceEps;
    int xLines = (ny - 2) * (nz - 2);
    int yLines = (nx - 2) * (nz - 2);
    int zLines = (nx - 2) * (ny - 2);
    unsigned int zBlocks = GRID_SIZE(zLines, Z_THREADS);
    size_t zSharedBytes = (size_t)Z_THREADS * (Z_STRIDE + 1) * sizeof(double);
    SAFE_CALL(cudaMalloc((void **)&A, ARRAY_BYTES));
    SAFE_CALL(cudaMalloc((void **)&blockMaxima,
                         (size_t)zBlocks * sizeof(double)));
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
        passX<<<GRID_SIZE(xLines, BLOCK_THREADS), BLOCK_THREADS>>>(A);
        SAFE_CALL(cudaGetLastError());
        passY<<<GRID_SIZE(yLines, BLOCK_THREADS), BLOCK_THREADS>>>(A);
        SAFE_CALL(cudaGetLastError());
        passZ<<<zBlocks, Z_THREADS, zSharedBytes>>>(A, blockMaxima);
        SAFE_CALL(cudaGetLastError());
        reduceEps<<<1, BLOCK_THREADS, BLOCK_THREADS * sizeof(double)>>>(blockMaxima, zBlocks, deviceEps);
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
