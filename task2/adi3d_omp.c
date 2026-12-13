#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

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
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define INDEX(i, j, k) (((size_t)(i) * ny + (j)) * nz + (k))
#define ELEMENT_COUNT ((size_t)nx * ny * nz)
#define ARRAY_BYTES (ELEMENT_COUNT * sizeof(double))

int main() {
    double *A = (double *)malloc(ARRAY_BYTES);
    if (A == NULL) {
        fprintf(stderr, "Host memory allocation failed\n");
        return EXIT_FAILURE;
    }

    double start = omp_get_wtime();

    #pragma omp parallel for
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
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
        }
    }

    int completed = 0;
    for (int it = 1; it <= ITMAX; ++it) {
        #pragma omp parallel for
        for (int line = 0; line < (ny - 2) * (nz - 2); ++line) {
            int k = line % (nz - 2) + 1;
            int j = line / (nz - 2) + 1;
            double previous = A[INDEX(0, j, k)];
            for (int i = 1; i < nx - 1; ++i) {
                double next = A[INDEX(i + 1, j, k)];
                double value = (previous + next) / 2;
                A[INDEX(i, j, k)] = value;
                previous = value;
            }
        }

        #pragma omp parallel for
        for (int line = 0; line < (nx - 2) * (nz - 2); ++line) {
            int k = line % (nz - 2) + 1;
            int i = line / (nz - 2) + 1;
            double previous = A[INDEX(i, 0, k)];
            for (int j = 1; j < ny - 1; ++j) {
                double next = A[INDEX(i, j + 1, k)];
                double value = (previous + next) / 2;
                A[INDEX(i, j, k)] = value;
                previous = value;
            }
        }

        double eps = 0.0;
        #pragma omp parallel for reduction(max:eps)
        for (int line = 0; line < (nx - 2) * (ny - 2); ++line) {
            int j = line % (ny - 2) + 1;
            int i = line / (ny - 2) + 1;
            double previous = A[INDEX(i, j, 0)];
            double oldValue = A[INDEX(i, j, 1)];
            for (int k = 1; k < nz - 1; ++k) {
                double next = A[INDEX(i, j, k + 1)];
                double value = (previous + next) / 2;
                eps = MAX(eps, fabs(oldValue - value));
                A[INDEX(i, j, k)] = value;
                previous = value;
                oldValue = next;
            }
        }

        completed = it;
        printf("IT=%d, EPS=%.7E\n", it, eps);
        if (eps < MAXEPS) {
            break;
        }
    }

    double elapsed = omp_get_wtime() - start;
    printf("SIZE=%dx%dx%d\n", nx, ny, nz);
    printf("ITERS=%d\n", completed);
    printf("TIME=%.6fs\n", elapsed);

#ifdef DUMP_ARRAYS
    dumpArray("a.bin", A, ELEMENT_COUNT);
#endif

    free(A);
    return EXIT_SUCCESS;
}
