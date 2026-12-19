/*
 * attn_x.h -- bare-metal driver for the ATTN-X attention accelerator
 * (AXI4-Lite memory-mapped, see docs/architecture.md section 6).
 */
#ifndef ATTN_X_H
#define ATTN_X_H

#include <stdint.h>
#include <stddef.h>

/* register offsets (bytes) */
#define ATTN_X_CTRL        0x00000u
#define ATTN_X_STATUS      0x00004u
#define ATTN_X_SEQ_LEN     0x00008u
#define ATTN_X_SCALE_MUL   0x0000Cu
#define ATTN_X_SCALE_SHIFT 0x00010u
#define ATTN_X_IRQ_EN      0x00014u
#define ATTN_X_CYCLES      0x00018u
#define ATTN_X_HWCFG       0x0001Cu
#define ATTN_X_VERSION     0x00020u
#define ATTN_X_Q_BASE      0x04000u
#define ATTN_X_K_BASE      0x08000u
#define ATTN_X_V_BASE      0x0C000u
#define ATTN_X_O_BASE      0x10000u

#define ATTN_X_CTRL_START  (1u << 0)
#define ATTN_X_CTRL_CAUSAL (1u << 1)
#define ATTN_X_STATUS_BUSY (1u << 0)
#define ATTN_X_STATUS_DONE (1u << 1)
#define ATTN_X_VERSION_ID  0x41540100u

typedef struct {
    volatile uint8_t *base;   /* MMIO base address of the accelerator */
    uint32_t d;               /* head dimension (from HWCFG)           */
    uint32_t nmax;            /* max sequence length (from HWCFG)      */
} attn_x_t;

/* Softmax scale encoding: logits are c * (q . k) in natural-log units.
 * SCALE_MUL / 2^SCALE_SHIFT = c * log2(e) * 256 (see model/attn_golden.py). */
typedef struct { uint16_t mul; uint8_t shift; } attn_x_scale_t;

int            attn_x_init(attn_x_t *dev, uintptr_t base);
attn_x_scale_t attn_x_scale(double c);
/* q, k, v, o: row-major int8 [n][d].  Returns cycles used, or -1 on error. */
long           attn_x_run(attn_x_t *dev, const int8_t *q, const int8_t *k,
                          const int8_t *v, int8_t *o, uint32_t n,
                          attn_x_scale_t scale, int causal);

#endif
