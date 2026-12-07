#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "struct.h"
#include "train.h"
#include "grad.h"
#include "init.h"
#include "layers.h"
#include "ops.h"
#include "tok.h"
#include "checker.h"
#include "util.h"

/*
#define N_TRAIN 100
#define N_TEST 100
#define N_EPOCHS 200
#define GRAD_BATCH 1

#define VOCAB 4096
#define DMODEL 64
#define DFF (4 * DMODEL)
#define EPS 1e-8
#define BATCH 1
#define SEQ 64
#define HEADS 4
#define LAYERS 6
#define DK (DMODEL / HEADS)

#define BETA1 0.9
#define BETA2 0.95
#define LAMBDA 0.1
#define ETA_MAX 3e-4
#define ETA_MIN (ETA_MAX * 0.1f)
#define MAX_NORM 1.0f
#define NWARMUP 2000
#define NDECAY ((N_TRAIN * N_TEST * N_EPOCHS) - NWARMUP)
*/

#define N_TRAIN 100
#define N_TEST 100
#define N_EPOCHS 200
#define GRAD_BATCH 1

#define VOCAB 4
#define DMODEL 4
#define DFF (4 * DMODEL)
#define EPS 1e-8
#define BATCH 1
#define SEQ 4
#define HEADS 4
#define LAYERS 6
#define DK (DMODEL / HEADS)

#define BETA1 0.9
#define BETA2 0.95
#define LAMBDA 0.1
#define ETA_MAX 3e-4
#define ETA_MIN (ETA_MAX * 0.1f)
#define MAX_NORM 1.0f
#define NWARMUP 2000
#define NDECAY ((N_TRAIN * N_TEST * N_EPOCHS) - NWARMUP)

Config *init_config(size_t size) {
    Config *config = malloc(sizeof(Config));
    *config = (Config){
        .nvocab = VOCAB,
        .dmodel = DMODEL,
        .dff = DFF,
        .eps = EPS,
        .beta1 = BETA1,
        .beta2 = BETA2,
        .nwarmup = NWARMUP,
        .ndecay = NDECAY,
        .eta_max = ETA_MAX,
        .eta_min = ETA_MIN,
        .lambda = LAMBDA,
        .max_norm = MAX_NORM,
        .max_batch = BATCH,
        .max_seq = SEQ,
        .nheads = HEADS,
        .nlayers = LAYERS,
        .pool = pinit(malloc(size), size)
    };

    return config;
}

Data *datagen(int n_train, int n_test, Config *config) {
    int n = n_train + n_test;
    Data *data = palloc(config->pool, sizeof(Data));
    data->X = palloc(config->pool, sizeof(Tensor *) * n);
    data->y = palloc(config->pool, sizeof(Tensor *) * n);
    data->train = n_train;
    data->test = n_test;
    for (int i = 0; i < n; i++) {
        data->X[i] = palloct(config->pool, config->max_batch, 1, config->max_seq, config->nvocab);
        data->y[i] = palloct(config->pool, config->max_batch, 1, config->max_seq, config->nvocab);
        for (int b = 0; b < config->max_batch; b++) {
            int first = rand() % config->nvocab;
            int base_b = b * config->max_seq * config->nvocab;
            for (int j = 0; j < config->max_seq; j++) {
                int tok = (j == 0) ? first : rand() % config->nvocab;
                int base = base_b + j * config->nvocab;
                data->X[i]->data[base + tok] = 1.0f;
                data->y[i]->data[base + first] = 1.0f;
            }
        }
    }
        /*
        for (int b = 0; b < config->max_batch; b++) {
            int tok = rand() % config->nvocab;
            for (int j = 0; j < config->max_seq; j++) {
                int next = (tok + 1) % config->nvocab;
                int base = b * config->max_seq * config->nvocab + j * config->nvocab;
                data->X[i]->data[base + tok] = 1.0f;
                data->y[i]->data[base + next] = 1.0f;
                tok = next;
            }
        }
    }*/
    return data;
}

Data *co_datagen(int n_train, int n_test, Config *config) {
    int n = n_train + n_test;
    Data *data = palloc(config->pool, sizeof(Data));
    data->X = palloc(config->pool, sizeof(Tensor *) * n);
    data->y = palloc(config->pool, sizeof(Tensor *) * n);
    data->train = n_train;
    data->test = n_test;
    for (int i = 0; i < n; i++) {
        data->X[i] = palloct(config->pool, config->max_batch, 1, 1, config->max_seq);
        data->y[i] = palloct(config->pool, config->max_batch, 1, 1, config->max_seq);
        for (int b = 0; b < config->max_batch; b++) {
            int first = rand() % config->nvocab;
            int base = b * config->max_seq;
            for (int j = 0; j < config->max_seq; j++) {
                int tok = (j == 0) ? first : rand() % config->nvocab;
                data->X[i]->data[base + j] = (float)tok;
                data->y[i]->data[base + j] = first;
            }
        }
    }
    return data;
}

void load_batch(Tokenized *corpus, int chunk, Tensor *X, Tensor *y, Config *config) {
    memset(X->data, 0, tsizeof(X));
    memset(y->data, 0, tsizeof(y));
    int ci = chunk * config->max_batch * config->max_seq;
    for (int b = 0; b < config->max_batch; b++) {
        int base_b = b * config->max_seq * config->nvocab;
        for (int j = 0; j < config->max_seq; j++) {
            int base = base_b + j * config->nvocab;
            X->data[base + corpus->tokens[ci++]] = 1.0f;
            y->data[base + corpus->tokens[ci]] = 1.0f;
        }
    }
}

Data *format_data(Tokenized *corpus, int n_train, int n_test, Config *config) {
    int n = n_train + n_test;
    Data *data = palloc(config->pool, sizeof(Data));
    data->X = palloc(config->pool, sizeof(Tensor *) * n);
    data->y = palloc(config->pool, sizeof(Tensor *) * n);
    data->train = n_train;
    data->test = n_test;
    int ci = 0;
    for (int i = 0; i < n; i++) {
        //char buf[32];
        //printf("%s\n", fmt_size(config->pool->off, buf, 32));
        data->X[i] = palloct(config->pool, config->max_batch, 1, config->max_seq, config->nvocab);
        data->y[i] = palloct(config->pool, config->max_batch, 1, config->max_seq, config->nvocab);
        for (int b = 0; b < config->max_batch; b++) {
            int base_b = b * config->max_seq * config->nvocab;
            for (int j = 0; j < config->max_seq; j++) {
                int base = base_b + j * config->nvocab;
                data->X[i]->data[base + corpus->tokens[ci++]] = 1.0f;
                data->y[i]->data[base + corpus->tokens[ci]] = 1.0f;
            }
        }
    }
        /*
        for (int b = 0; b < config->max_batch; b++) {
            int tok = rand() % config->nvocab;
            for (int j = 0; j < config->max_seq; j++) {
                int next = (tok + 1) % config->nvocab;
                int base = b * config->max_seq * config->nvocab + j * config->nvocab;
                data->X[i]->data[base + tok] = 1.0f;
                data->y[i]->data[base + next] = 1.0f;
                tok = next;
            }
        }
    }*/
    return data;
}

TrainCtx *init_train(Tokenized *data, int n_train, int n_test, int epochs, Config *config) {
    assert((n_train + n_test) * config->max_seq * config->max_batch <= data->len);
    TrainCtx *ctx = palloc(config->pool, sizeof(TrainCtx));
    ctx->data = format_data(data, n_train, n_test, config);
    ctx->corpus = data;
    ctx->acts = init_acts(config);
    ctx->weights = init_weights(config);
    ctx->grad = init_copy_zeros(ctx->weights, config);
    ctx->tests = init_gradient_checker(3, config);
    ctx->m = init_copy_zeros(ctx->weights, config);
    ctx->v = init_copy_zeros(ctx->weights, config);
    ctx->config = config;
    ctx->epochs = epochs;
    return ctx;
}

TrainCtx *init_mock_train(int n_train, int n_test, int epochs, Config *config) {
    Data *data = co_datagen(n_train, n_test, config);
    // assert((n_train + n_test) * config->max_seq * config->max_batch <= data->len);
    TrainCtx *ctx = palloc(config->pool, sizeof(TrainCtx));
    ctx->data = data;
    ctx->corpus = NULL;
    ctx->acts = init_acts(config);
    ctx->weights = init_weights(config);
    ctx->grad = init_copy_zeros(ctx->weights, config);
    ctx->tests = init_gradient_checker(3, config);
    ctx->m = init_copy_zeros(ctx->weights, config);
    ctx->v = init_copy_zeros(ctx->weights, config);
    ctx->config = config;
    ctx->epochs = epochs;
    return ctx;
}

void train_loop(TrainCtx *ctx) {
    int t = 1;
    for (int e = 1; e <= ctx->epochs; e++) {
        printf("epoch %d: ", e);
        double fwd = 0, back = 0;
        float loss = 0;
        for (int i = 0; i < ctx->data->train; i++) {
            double t1 = get_time();
            forward(ctx->data->X[i], ctx->weights, ctx->acts, ctx->config);
            double t2 = get_time();
            backpropagate(ctx->data->X[i], ctx->data->y[i], ctx->acts, ctx->weights, ctx->grad, ctx->config);
            if ((i + 1) % GRAD_BATCH == 0) {
                adamw(t++, GRAD_BATCH, ctx->weights, ctx->grad, ctx->m, ctx->v, ctx->config);
                zero_grad(ctx->grad, ctx->config);
            }
            double t3 = get_time();

            fwd += t2 - t1;
            back += t3 - t2;
            float cur = crossentropy(&ctx->acts->probs, ctx->data->y[i]);
            loss += cur;
            if (i % (ctx->data->train / 10) == 0) {
                printf("%d/%d: loss %f (took %.3f s forward, %.3f s back) \n", i, ctx->data->train, cur, t2 - t1, t3 - t2);
            }
        }

        printf("avg forward pass %.3fs, backwards pass %.3fs, est loss %f\n", fwd, back, loss / N_TRAIN);
        if ((e + 1) % 10 == 0) {
            float loss = 0;
            for (int i = ctx->data->train; i < ctx->data->train + ctx->data->test; i++) {
                forward(ctx->data->X[i], ctx->weights, ctx->acts, ctx->config);
                loss += crossentropy(&ctx->acts->probs, ctx->data->y[i]);
            }
            loss /= ctx->data->test;
            printf("Validation loss %f \n", loss);
        }
    }
}

void grad_check(TrainCtx *ctx) {
    forward(ctx->data->X[0], ctx->weights, ctx->acts, ctx->config);
    check_gradients(ctx->tests, ctx->data->X[0], ctx->data->y[0], ctx->acts, ctx->weights, ctx->grad, ctx->config);
}

void grad_test(TrainCtx *ctx) {
    grad_check(ctx);
    print_results(ctx);
}

void print_results(TrainCtx *ctx) {
    Weights *results = ctx->tests;
    printf("Embedding: ");
    tprint(&results->token_emb);
    printf("Positional embedding: ");
    tprint(&results->pos_emb);

    #define T(fld, t) \
        printf("    " #fld "." #t ": "); \
        tprint(&results->layers[i].fld.t);
    for (int i = 0; i < ctx->config->nlayers; i++) {
        printf("Decoder %d:\n", i+1);
        T(rms1, gamma);
        T(attn, WQ);
        T(attn, WK);
        T(attn, WV);
        T(attn, WO);
        T(rms2, gamma);
        T(ff, W1);
        T(ff, b1);
        T(ff, W2);
        T(ff, b2);
    }
    #undef T

    printf("Final RMS: ");
    tprint(&results->last_rms.gamma);
    printf("Unembedding: ");
    tprint(&results->token_unemb);
}