/*
 * attn_x.c -- bare-metal driver for the ATTN-X attention accelerator.
 * Polling flow; set IRQ_EN and wait on the interrupt line for an IRQ flow.
 */
#include "attn_x.h"
#include <math.h>
#include <string.h>

static inline void wr32(attn_x_t *d, uint32_t off, uint32_t v)
{ *(volatile uint32_t *)(d->base + off) = v; }

static inline uint32_t rd32(attn_x_t *d, uint32_t off)
{ return *(volatile uint32_t *)(d->base + off); }

int attn_x_init(attn_x_t *dev, uintptr_t base)
{
    dev->base = (volatile uint8_t *)base;
    if (rd32(dev, ATTN_X_VERSION) != ATTN_X_VERSION_ID)
        return -1;
    uint32_t cfg = rd32(dev, ATTN_X_HWCFG);
    dev->d    = cfg & 0xFFFFu;
    dev->nmax = cfg >> 16;
    return 0;
}

attn_x_scale_t attn_x_scale(double c)
{
    /* target = c * log2(e) * 2^8, encoded as 16-bit mantissa + shift */
    double target = c * 1.4426950408889634 * 256.0;
    attn_x_scale_t s = {0, 0};
    int shift = 0;
    if (target <= 0.0) return s;
    while (target * ldexp(1.0, shift + 1) < 65536.0 && shift < 63) shift++;
    double m = floor(target * ldexp(1.0, shift) + 0.5);
    s.mul   = (uint16_t)(m > 65535.0 ? 65535.0 : m);
    s.shift = (uint8_t)shift;
    return s;
}

static void load(attn_x_t *dev, uint32_t base, const int8_t *m, uint32_t n)
{
    uint32_t words = n * dev->d / 4u;
    for (uint32_t w = 0; w < words; w++) {
        uint32_t x;
        memcpy(&x, m + 4u * w, 4);        /* little-endian packing, elem 0 in LSBs */
        wr32(dev, base + 4u * w, x);
    }
}

long attn_x_run(attn_x_t *dev, const int8_t *q, const int8_t *k, const int8_t *v,
                int8_t *o, uint32_t n, attn_x_scale_t scale, int causal)
{
    if (n == 0 || n > dev->nmax) return -1;
    if (rd32(dev, ATTN_X_STATUS) & ATTN_X_STATUS_BUSY) return -1;

    wr32(dev, ATTN_X_SEQ_LEN, n);
    wr32(dev, ATTN_X_SCALE_MUL, scale.mul);
    wr32(dev, ATTN_X_SCALE_SHIFT, scale.shift);
    load(dev, ATTN_X_Q_BASE, q, n);
    load(dev, ATTN_X_K_BASE, k, n);
    load(dev, ATTN_X_V_BASE, v, n);

    wr32(dev, ATTN_X_CTRL, ATTN_X_CTRL_START | (causal ? ATTN_X_CTRL_CAUSAL : 0u));
    while (!(rd32(dev, ATTN_X_STATUS) & ATTN_X_STATUS_DONE))
        ;                                  /* ~N^2 cycles */
    wr32(dev, ATTN_X_STATUS, ATTN_X_STATUS_DONE);     /* W1C */

    uint32_t words = n * dev->d / 4u;
    for (uint32_t w = 0; w < words; w++) {
        uint32_t x = rd32(dev, ATTN_X_O_BASE + 4u * w);
        memcpy(o + 4u * w, &x, 4);
    }
    return (long)rd32(dev, ATTN_X_CYCLES);
}
