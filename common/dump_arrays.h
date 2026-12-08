#ifndef DUMP_ARRAYS_H
#define DUMP_ARRAYS_H

#include <stdio.h>
#include <stdlib.h>

static void dumpArray(const char *filename, const double *array, size_t count) {
    FILE *file = fopen(filename, "wb");
    if (file == NULL) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
    if (fwrite(array, sizeof(double), count, file) != count) {
        fprintf(stderr, "Failed to write %s\n", filename);
        fclose(file);
        exit(EXIT_FAILURE);
    }
    if (fclose(file) != 0) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
}

#endif
