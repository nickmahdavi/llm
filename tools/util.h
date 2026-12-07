#ifndef UTIL_H
#define UTIL_H

#include "struct.h"

#define GB(n) ((size_t)n * ((size_t)1 << 30))

void print_shape(Tensor *t);
void tprint(Tensor *in);
void thead(Tensor *in, int max);
size_t tok_mem(int len, int max_vocab);
const char *fmt_size(size_t bytes, char *buf, size_t buflen);
void redraw_progress_bar(char *initial, int n);
double get_time();
size_t get_size(Config *config);
void pprint_size(Pool *p);

#endif