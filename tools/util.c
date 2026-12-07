#include <string.h>
#include <time.h>
#include <math.h>
#include <stdio.h>
#include "struct.h"
#include "tok.h"
#include "util.h"
#include "ops.h"

void print_shape(Tensor *t) {
    printf("(%d, %d, %d, %d)\n", t->shape[0], t->shape[1], t->shape[2], t->shape[3]);
}

void tprint(Tensor *in) {
    int size = (int)tsize(in);
    for (int i = 0; i < size; i++) {
        printf("%f ", in->data[i]);
    }
    printf("\n");
}

void thead(Tensor *in, int max) {
    int size = (int)tsize(in);
    for (int i = 0; i < (max < size ? max : size); i++) {
        printf("%f ", in->data[i]);
    }
    printf("\n");
}

void pprint_size(Pool *p) {
    char buf1[32];
    char buf2[32];
    printf("%s / %s used\n", fmt_size(p->off, buf1, 32), fmt_size(p->size, buf2, 32));
}

size_t tok_mem(int len, int max_vocab) {
   size_t max_bigrams = (size_t)(250.0 * pow(len, 0.6));

    size_t token_size = sizeof(Token) * len;
    size_t bigram_size = sizeof(TokenInfo) * max_bigrams;
    size_t vocab_size = sizeof(Vocab) + sizeof(TokenInfo *) * max_bigrams;
    size_t heap_size = sizeof(TokenHeap) + sizeof(TokenInfo *) * max_bigrams;
    size_t hash_size = sizeof(TokenHashMap) + sizeof(Bucket) * round_up_pow2((size_t)max_bigrams);
    size_t table_size = sizeof(TokenTable) + (sizeof(char *) + sizeof(char) * 4 + sizeof(int)) * max_vocab;
    
    return token_size + bigram_size + vocab_size + heap_size + hash_size + table_size + sizeof(BPE);
}

const char *fmt_size(size_t bytes, char *buf, size_t buflen) {
    const char *units[] = {"B", "KB", "MB", "GB", "TB", "PB"};
    int i = 0;
    double size = (double)bytes;

    while (size >= 1024.0 && i < 5) {
        size /= 1024.0;
        i++;
    }

    if (i == 0)
        snprintf(buf, buflen, "%zu B", bytes);
    else
        snprintf(buf, buflen, "%.2f %s", size, units[i]);

    return buf;
}

void redraw_progress_bar(char *initial, int n) {
    char bar[13];
    bar[0] = '[';
    bar[12] = ']';
    for (int i = 0; i < 10; i++) bar[i+1] = (i < n) ? '-' : 32;
    printf("\r%s%s", initial, bar);
    fflush(stdout);
}

double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

size_t get_size(Config *config) {
    size_t x_size = (config->max_batch * config->max_seq * config->dmodel);

    size_t aa_size = 2 * x_size + (3 * config->dmodel / config->nheads + config->max_seq) + x_size;
    size_t aw_size = (config->dmodel * config->dmodel) * 3 + (config->dmodel * config->dmodel);

    size_t fa_size = (config->max_batch * config->max_seq) * (9 * config->dmodel);
    size_t fw_size = 2 * config->dmodel * config->dff + config->dff + config->dmodel;

    size_t la_size = (config->max_batch * config->max_seq) * (2 + config->dmodel);
    size_t lw_size = 2 * config->dmodel;

    size_t deca_size = aa_size + fa_size + 2 * la_size + 2 * x_size;
    size_t decw_size = aw_size + fw_size + 2 * lw_size;

    size_t w_count = ((config->nvocab * config->dmodel) + (config->dmodel * config->dmodel) + config->nlayers * decw_size + lw_size);
    size_t a_count = (2 * x_size + config->nlayers * deca_size + la_size + 2 * (config->max_batch * config->max_seq * config->nvocab));

    size_t w_size = (sizeof(float)) * w_count;
    size_t a_size = (sizeof(float)) * a_count;

    //size_t data_size = 2 * config->max_batch * config->max_seq * config->nvocab * (N_TRAIN + N_TEST);
    
    return 3 * (w_size * 2 + a_size);// + data_size * 2;
}
