#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    (void)argc;
    double tolerance = strtod(argv[1], NULL);
    FILE *cpuFile = fopen(argv[2], "rb");
    FILE *gpuFile = fopen(argv[3], "rb");
    double maximum = 0.0;
    size_t index = 0;

    for (;;) {
        double cpuValue;
        double gpuValue;
        if (fread(&cpuValue, sizeof(double), 1, cpuFile) != 1 ||
            fread(&gpuValue, sizeof(double), 1, gpuFile) != 1) {
            break;
        }

        double difference = fabs(cpuValue - gpuValue);
        if (difference > maximum) {
            maximum = difference;
        }
        if (difference > tolerance) {
            printf("MISMATCH at %zu: CPU=%.17E GPU=%.17E DIFF=%.17E\n",
                   index, cpuValue, gpuValue, difference);
            return EXIT_FAILURE;
        }
        ++index;
    }

    printf("MAX_DIFF=%.17E\n", maximum);
    printf("COMPARISON=OK\n");
    fclose(cpuFile);
    fclose(gpuFile);
    return EXIT_SUCCESS;
}
