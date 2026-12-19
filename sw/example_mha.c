/*
 * example_mha.c -- multi-head self-attention on ATTN-X.
 * The accelerator computes one head per run; the CPU loops over heads
 * (Q/K/V projections and the output projection stay on the CPU / another
 * engine).  Build for a bare-metal target with the accelerator mapped at
 * ATTN_X_BASE, e.g.:  riscv64-unknown-elf-gcc -O2 example_mha.c attn_x.c -lm
 */
#include "attn_x.h"
#include <math.h>

#ifndef ATTN_X_BASE
#define ATTN_X_BASE 0x40000000u
#endif
#define HEADS 8
#define SEQ   64
#define DHEAD 32

/* per-head int8 tensors, already projected and quantised (scale 1/32) */
int8_t Q[HEADS][SEQ][DHEAD], K[HEADS][SEQ][DHEAD], V[HEADS][SEQ][DHEAD];
int8_t O[HEADS][SEQ][DHEAD];

int main(void)
{
    attn_x_t dev;
    if (attn_x_init(&dev, ATTN_X_BASE) != 0 || dev.d != DHEAD) return 1;

    const double sq = 1.0 / 32, sk = 1.0 / 32;               /* quant scales */
    attn_x_scale_t sc = attn_x_scale(sq * sk / sqrt((double)DHEAD));

    long total = 0;
    for (int h = 0; h < HEADS; h++) {
        long c = attn_x_run(&dev, &Q[h][0][0], &K[h][0][0], &V[h][0][0],
                            &O[h][0][0], SEQ, sc, /*causal=*/1);
        if (c < 0) return 2;
        total += c;
    }
    return total > 0 ? 0 : 3;
}
