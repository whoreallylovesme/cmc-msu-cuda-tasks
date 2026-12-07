#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define MAXEPS 0.5f
#define ITMAX 100
#ifndef L
#define L 384
#endif
#define BLOCK_X 8
#define BLOCK_Y 8
#define BLOCK_Z 4
#define BLOCK_THREADS (BLOCK_X * BLOCK_Y * BLOCK_Z)
#define Max(a, b) ((a) > (b) ? (a) : (b))
#define INDEX(i, j, k, n) (((size_t)(i) * (n) + (j)) * (n) + (k))
#define ELEMENT_COUNT(n) ((size_t)(n) * (n) * (n))
#define ARRAY_BYTES(n) (ELEMENT_COUNT(n) * sizeof(double))
#define GRID_X(n) (((n) + BLOCK_X - 1) / BLOCK_X)
#define GRID_Y(n) (((n) + BLOCK_Y - 1) / BLOCK_Y)
#define GRID_Z(n) (((n) + BLOCK_Z - 1) / BLOCK_Z)
#define BLOCK_COUNT(n) ((unsigned int)GRID_X(n) * GRID_Y(n) * GRID_Z(n))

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

__global__ void kernel1(double *A, double *B, int n) {
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n || k >= n) {
        return;
    }

    size_t index = INDEX(i, j, k, n);
    A[index] = 0;
    if (i == 0 || j == 0 || k == 0 ||
        i == n - 1 || j == n - 1 || k == n - 1) {
        B[index] = 0;
    } else {
        B[index] = 4 + i + j + k;
    }
}

__device__ void reduceBlockMax(double value, unsigned int tid, double *result) {
    __shared__ double values[BLOCK_THREADS];
    values[tid] = value;
    __syncthreads();

    for (unsigned int stride = BLOCK_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            values[tid] = Max(values[tid], values[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        *result = values[0];
    }
}

__global__ void kernel2(double *A, const double *B,
                        double *blockMaxima, int n) {
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    double change = 0.0;
    if (i > 0 && j > 0 && k > 0 && i < n - 1 && j < n - 1 && k < n - 1) {
        size_t index = INDEX(i, j, k, n);
        double next = B[index];
        change = fabs(next - A[index]);
        A[index] = next;
    }

    unsigned int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    unsigned int block = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    reduceBlockMax(change, tid, &blockMaxima[block]);
}

__global__ void reduceEps(const double *blockMaxima, unsigned int blockCount,
                          double *eps) {
    double maximum = 0.0;
    for (unsigned int index = threadIdx.x; index < blockCount; index += blockDim.x) {
        maximum = Max(maximum, blockMaxima[index]);
    }
    reduceBlockMax(maximum, threadIdx.x, eps);
}

__global__ void kernel3(const double *A, double *B, int n) {
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 || j == 0 || k == 0 || i >= n - 1 || j >= n - 1 || k >= n - 1) {
        return;
    }

    B[INDEX(i, j, k, n)] =
        (A[INDEX(i - 1, j, k, n)] +
         A[INDEX(i, j - 1, k, n)] +
         A[INDEX(i, j, k - 1, n)] +
         A[INDEX(i, j, k + 1, n)] +
         A[INDEX(i, j + 1, k, n)] +
         A[INDEX(i + 1, j, k, n)]) / 6.0f;
}

int main() {
    const int n = L;

    SAFE_CALL(cudaSetDevice(0));
    cudaDeviceProp properties;
    SAFE_CALL(cudaGetDeviceProperties(&properties, 0));
    printf("GPU=%s\n", properties.name);
    printf("GPU_MEMORY=%zu bytes (%.2f MiB)\n",
           (size_t)properties.totalGlobalMem,
           properties.totalGlobalMem / (1024.0 * 1024.0));
    printf("L=%d\n", n);

    double *A;
    double *B;
    double *blockMaxima;
    double *deviceEps;
    SAFE_CALL(cudaMalloc((void **)&A, ARRAY_BYTES(n)));
    SAFE_CALL(cudaMalloc((void **)&B, ARRAY_BYTES(n)));
    SAFE_CALL(cudaMalloc((void **)&blockMaxima,
                         (size_t)BLOCK_COUNT(n) * sizeof(double)));
    SAFE_CALL(cudaMalloc((void **)&deviceEps, sizeof(double)));

    dim3 block(BLOCK_X, BLOCK_Y, BLOCK_Z);
    dim3 grid(GRID_X(n), GRID_Y(n), GRID_Z(n));
    unsigned int blockCount = BLOCK_COUNT(n);
    cudaEvent_t start;
    cudaEvent_t stop;
    SAFE_CALL(cudaEventCreate(&start));
    SAFE_CALL(cudaEventCreate(&stop));
    SAFE_CALL(cudaEventRecord(start, 0));

    kernel1<<<grid, block>>>(A, B, n);
    SAFE_CALL(cudaGetLastError());

    int completed = 0;
    for (int it = 1; it <= ITMAX; ++it) {
        kernel2<<<grid, block>>>(A, B, blockMaxima, n);
        SAFE_CALL(cudaGetLastError());
        kernel3<<<grid, block>>>(A, B, n);
        SAFE_CALL(cudaGetLastError());
        reduceEps<<<1, BLOCK_THREADS>>>(blockMaxima, blockCount, deviceEps);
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

    SAFE_CALL(cudaFree(deviceEps));
    SAFE_CALL(cudaFree(blockMaxima));
    SAFE_CALL(cudaFree(B));
    SAFE_CALL(cudaFree(A));

    printf("SIZE=%d^3=%zu\n", n, ELEMENT_COUNT(n));
    printf("ITERS=%d\n", completed);
    printf("TIME=%.6fs\n", milliseconds / 1000.0);
    return EXIT_SUCCESS;
}
