#include <stdio.h>
#include "struct.h"
#include "io.h"
#include "train.h"
#include "layers.h"
#include "util.h"

int main(int argc, char **argv) {
    if (argc < 5) return 1;

    char *corpus = argv[1];
    int max_vocab = (int)strtol(argv[2], NULL, 10);
    char *vocab = argv[3];
    char *merges = argv[4];

    Config *config = init_config(GB(5));
    pprint_size(config->pool);
    TokenTable *table = train_from_file(corpus, max_vocab, config->pool);
    pprint_size(config->pool);
    write_vocab(vocab, merges, table);
    prollback(config->pool, 0);
    table = load_vocab(vocab, merges, config->pool);
    Tokenized *data = tokenize_file(corpus, table, config->pool);
    char *p = decode(data, table, config->pool);
    printf("%.100s\n", p);

    free(config->pool->base);
    free(config);
}