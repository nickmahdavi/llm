#ifndef TRAIN_H
#define TRAIN_H

#include "struct.h"

#define N_TRAIN 100
#define N_TEST 100
#define N_EPOCHS 200

typedef struct {
    Tensor **X;
    Tensor **y;
    int train;
    int test;
} Data;

typedef struct {
    Data *data;
    Tokenized *corpus;
    Activations *acts;
    Weights *weights;
    Weights *grad;
    Weights *m;
    Weights *v;
    Weights *tests;
    Config *config;
    int epochs;
} TrainCtx;

typedef struct {
    unsigned long long w_count, a_count, w_size, a_size;
    int wlog, alog;
} ModelSize;

Config *init_config(size_t size);
Data *datagen(int n_train, int n_test, Config *config);
Data *co_datagen(int n_train, int n_test, Config *config);
void load_batch(Tokenized *corpus, int chunk, Tensor *X, Tensor *y, Config *config);
Data *format_data(Tokenized *corpus, int n_train, int n_test, Config *config);
TrainCtx *init_train(Tokenized *data, int n_train, int n_test, int epochs, Config *config);
TrainCtx *init_mock_train(int n_train, int n_test, int epochs, Config *config);
void train_loop(TrainCtx *ctx);
void grad_check(TrainCtx *ctx);
void grad_test(TrainCtx *ctx);
void print_results(TrainCtx *ctx);

#endif