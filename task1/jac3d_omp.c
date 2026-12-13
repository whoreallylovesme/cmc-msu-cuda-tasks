#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef DUMP_ARRAYS
#include "../common/dump_arrays.h"
#endif

#define MAXEPS 0.5f
#ifndef ITMAX
#define ITMAX 100
#endif
#ifndef L
#define L 384
#endif
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define INDEX(i, j, k) (((size_t)(i) * L + (j)) * L + (k))
#define ELEMENT_COUNT ((size_t)L * L * L)
#define ARRAY_BYTES (ELEMENT_COUNT * sizeof(double))

int main() {
    double *A = (double *)malloc(ARRAY_BYTES);
    double *B = (double *)malloc(ARRAY_BYTES);
    if (A == NULL || B == NULL) {
        fprintf(stderr, "Host memory allocation failed\n");
        return EXIT_FAILURE;
    }

    double start = omp_get_wtime();

    #pragma omp parallel for
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            for (int k = 0; k < L; ++k) {
                size_t index = INDEX(i, j, k);
                A[index] = 0;
                if (i == 0 || j == 0 || k == 0 ||
                    i == L - 1 || j == L - 1 || k == L - 1) {
                    B[index] = 0;
                } else {
                    B[index] = 4 + i + j + k;
                }
            }
        }
    }

    int completed = 0;
    for (int it = 1; it <= ITMAX; ++it) {
        double eps = 0.0;

        #pragma omp parallel for reduction(max:eps)
        for (int i = 1; i < L - 1; ++i) {
            for (int j = 1; j < L - 1; ++j) {
                for (int k = 1; k < L - 1; ++k) {
                    size_t index = INDEX(i, j, k);
                    double next = B[index];
                    eps = MAX(eps, fabs(next - A[index]));
                    A[index] = next;
                }
            }
        }

        #pragma omp parallel for
        for (int i = 1; i < L - 1; ++i) {
            for (int j = 1; j < L - 1; ++j) {
                for (int k = 1; k < L - 1; ++k) {
                    B[INDEX(i, j, k)] =
                        (A[INDEX(i - 1, j, k)] +
                         A[INDEX(i, j - 1, k)] +
                         A[INDEX(i, j, k - 1)] +
                         A[INDEX(i, j, k + 1)] +
                         A[INDEX(i, j + 1, k)] +
                         A[INDEX(i + 1, j, k)]) / 6.0f;
                }
            }
        }

        completed = it;
        printf("IT=%d, EPS=%.7E\n", it, eps);
        if (eps < MAXEPS) {
            break;
        }
    }

    double elapsed = omp_get_wtime() - start;
    printf("SIZE=%d^3=%zu\n", L, ELEMENT_COUNT);
    printf("ITERS=%d\n", completed);
    printf("TIME=%.6fs\n", elapsed);

#ifdef DUMP_ARRAYS
    dumpArray("a.bin", A, ELEMENT_COUNT);
    dumpArray("b.bin", B, ELEMENT_COUNT);
#endif

    free(B);
    free(A);
    return EXIT_SUCCESS;
}
