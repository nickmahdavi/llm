#include <stdio.h>
#include "struct.h"
#include "io.h"
#include "train.h"
#include "layers.h"
#include "util.h"

int main(int argc, char **argv) {
    srand(42);
    srand48(42);
    srandom(42);
    Config *config = init_config(GB(5));
    TrainCtx *ctx = init_mock_train(100, 100, 100, config);
    //forward(ctx->data->X[0], ctx->weights, ctx->acts, ctx->config);
    //grad_test(ctx);
    train_loop(ctx);
    free(config->pool->base);
    free(config);
}