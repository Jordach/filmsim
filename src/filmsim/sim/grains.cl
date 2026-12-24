/* Monte Carlo grain on the graphics card: the grains of ``mc``, with the same random numbers.  Used through ``gpu``.

   Plain OpenCL C 1.2 without double precision, since Apple's and some of Intel's cards don't have it.  The CPU counts
   the grains (``gpu._count``), and random numbers are the first 32 bits of the CPU's, which moves hardly any grain.
   What doesn't change within a launch is in ``Block``.  GRAINS: per thread, so that enough threads have work. */

#define GOLDEN 0x9E3779B97F4A7C15UL
#define M1 0xBF58476D1CE4E5B9UL
#define M2 0x94D049BB133111EBUL
#define OFFSET (1L << 40)
#define FIXED 4194304.0f  /* dye is added up in whole steps, so the order of adding can't matter */
#define CLUMP_STREAM 900000
#define OFFSPRING_STREAM 1000000
#define OFFSPRING_STRIDE (1L << 22)
#define TWO_PI 6.28318530717958648f
#define QUARTER_PI 0.78539816339744831f
#define INV_LN10 0.43429448190325183f

static inline ulong mix64(ulong z) {
    z = (z ^ (z >> 30)) * M1;
    z = (z ^ (z >> 27)) * M2;
    return z ^ (z >> 31);
}

static inline ulong key(long a, long b, long c, long d) {
    ulong h = mix64((ulong)(a + OFFSET) * GOLDEN);
    h = mix64(h ^ ((ulong)(b + OFFSET) * GOLDEN));
    h = mix64(h ^ ((ulong)(c + OFFSET) * GOLDEN));
    return mix64(h ^ ((ulong)(d + OFFSET) * GOLDEN));
}

static inline ulong bits(ulong k, long i) { return mix64(k + (ulong)(i + 1) * GOLDEN); }

static inline float uniform_f(ulong k, long i) { return ((float)(uint)(bits(k, i) >> 32) + 0.5f) * (1.0f / 4294967296.0f); }

/* rng.poisson, exactly: ``steps`` are the random numbers (53 bits) up to which there are 0, 1, 2 … grains.  Without steps, the normal approximation. */
static int poisson(__global const ulong *steps, int size, float mean, ulong k, long i) {
    if (size == 0) {
        float z = sqrt(-2.0f * log(uniform_f(k, 2 * i))) * cos(TWO_PI * uniform_f(k, 2 * i + 1));
        return max(0, (int)(mean + sqrt(mean) * z + 0.5f));
    }
    ulong h = bits(k, i) >> 11;
    int lo = 0, hi = size;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (h > steps[mid]) lo = mid + 1; else hi = mid;
    }
    return lo;
}

typedef struct {  /* laid out as ``gpu.BLOCK`` */
    float tab_lo, tab_per, cloud, px, sub;
    int rate, by, bx, bh, bw, h, w, ah, aw, tab;
} Block;

static inline float bilinear(__global const float *img, int h, int w, float fy, float fx) {
    fy = clamp(fy, 0.0f, (float)(h - 1));
    fx = clamp(fx, 0.0f, (float)(w - 1));
    int y0 = (int)fy, x0 = (int)fx;
    int y1 = min(y0 + 1, h - 1), x1 = min(x0 + 1, w - 1);
    float ty = fy - (float)y0, tx = fx - (float)x0;
    float a = img[y0 * w + x0] * (1.0f - tx) + img[y0 * w + x1] * tx;
    float b = img[y1 * w + x0] * (1.0f - tx) + img[y1 * w + x1] * tx;
    return a * (1.0f - ty) + b * ty;
}

static inline float develops(__global const float *table, int size, float lam, float lo, float per) {
    if (lam <= 0.0f) return 0.0f;
    float x = (log(lam) - lo) * per;
    if (x < 0.0f) return 0.0f;
    if (x >= (float)(size - 1)) return 1.0f;
    int j = (int)x;
    float f = x - (float)j;
    return table[j] * (1.0f - f) + table[j + 1] * f;
}

/* Develop one grain at gx, gy (µm from the block's corner) and add its disc to the sub-samples, only the ends of each row.
   ``pop``: ln of the diameter, its spread, largest diameter, quantum efficiency, fog, thickness.
   ``rate`` 1: keep what the first developer leaves (reversal), 2: what it develops. */
static inline void grain(volatile __global uint *buf, ulong k, long base, float gx, float gy, __global const float *phi, __global const float *cover,
                  __global const float *act, __constant const float *pop, __global const float *table, const Block *b) {
    long i = base / 2 + 1;
    float u1 = uniform_f(k, 2 * i), u2 = uniform_f(k, 2 * i + 1);
    float z = sqrt(-2.0f * log(u1)) * cos(TWO_PI * u2);
    float d = min(exp(pop[0] + pop[1] * z), pop[2]);
    float ix = gx / b->px + (float)b->bx - 0.5f, iy = gy / b->px + (float)b->by - 0.5f;
    float fog = pop[4];
    float pd = fog + (1.0f - fog) * develops(table, b->tab, pop[3] * QUARTER_PI * d * d * bilinear(phi, b->h, b->w, iy, ix), b->tab_lo, b->tab_per);
    float u = uniform_f(k, base + 4);
    if (b->rate) {
        if ((u < 1.0f - pow(max(1.0f - pd, 0.0f), bilinear(act, b->ah, b->aw, iy, ix))) == (b->rate == 1)) return;
    } else if (u >= pd) return;
    float c = bilinear(cover, b->h, b->w, iy, ix);
    if (c <= 0.0f) return;
    float t = pop[5] > 0.0f ? pop[5] : d;
    float r = 0.5f * d * sqrt(c * t);
    uint add = 1;
    if (b->cloud >= 0.0f) {
        float grain2 = r * r, r2c = b->cloud * b->cloud + grain2;
        add = (uint)(grain2 / r2c * INV_LN10 * FIXED + 0.5f);
        r = sqrt(r2c);
    }
    float r2 = r * r, sub = b->sub;
    int jy1 = min(b->bh - 1, (int)floor((gy + r) / sub - 0.5f));
    for (int jy = max(0, (int)ceil((gy - r) / sub - 0.5f)); jy <= jy1; jy++) {
        float dy = ((float)jy + 0.5f) * sub - gy;
        if (dy * dy > r2) continue;
        float half_ = sqrt(r2 - dy * dy);
        int jx0 = max(0, (int)ceil((gx - half_) / sub - 0.5f)), jx1 = min(b->bw - 1, (int)floor((gx + half_) / sub - 0.5f));
        if (jx0 <= jx1) {
            atomic_add(buf + jy * b->bw + jx0, add);
            if (jx1 + 1 < b->bw) atomic_sub(buf + jy * b->bw + jx1 + 1, add);
        }
    }
}

#define FIELDS __global const float *phi, __global const float *cover, __global const float *act, __constant const float *pop, __global const float *table, Block b

/* grains at random places: one thread for every GRAINS of a cell.  ``left``, ``top``: the first cell from the block's corner, µm */
__kernel void scattered(volatile __global uint *buf, long first, long last, __global const int *counts, int slots, long cx_lo, long cy_lo, int ncx,
                        float side, float left, float top, long seed, long stream, FIELDS) {
    long t = first + get_global_id(0);
    if (t >= last) return;
    int n = t / slots, part = t % slots;
    if (part * GRAINS >= counts[n]) return;
    long cx = cx_lo + n % ncx, cy = cy_lo + n / ncx;
    ulong k = key(seed, stream, cx, cy);
    float x0 = fma((float)(n % ncx), side, left), y0 = fma((float)(n / ncx), side, top);
    int end = min((part + 1) * GRAINS, counts[n]);
    for (int i = part * GRAINS; i < end; i++) {
        long base = 8 * ((long)i + 1);
        grain(buf, k, base, x0 + uniform_f(k, base) * side, y0 + uniform_f(k, base + 1) * side, phi, cover, act, pop, table, &b);
    }
}

/* grains of one population in clumps: ``parts`` threads per clump.  ``high``, ``wide``: the block's size in µm */
__kernel void clumped(volatile __global uint *buf, long first, long last, __global const int *counts, int slots, long cx_lo, long cy_lo, int ncx,
                      float side, float left, float top, long seed, long layer, int p, float mean, __global const ulong *steps, int size, int parts,
                      float radius, float reach, float high, float wide, FIELDS) {
    long t = first + get_global_id(0);
    if (t >= last) return;
    int n = t / slots, c = (t % slots) / parts, part = (t % slots) % parts;
    if (c >= counts[n]) return;
    long qx = cx_lo + n % ncx, qy = cy_lo + n / ncx;
    ulong kp = key(seed, CLUMP_STREAM + layer, qx, qy);
    float x0 = fma(uniform_f(kp, 2 * c + 2), side, fma((float)(n % ncx), side, left)), y0 = fma(uniform_f(kp, 2 * c + 3), side, fma((float)(n / ncx), side, top));
    if (x0 + reach < 0.0f || x0 - reach > wide || y0 + reach < 0.0f || y0 - reach > high) return;
    ulong kk = key(seed, OFFSPRING_STREAM + layer * 64 + p, qx, qy);
    long off = (c + 1) * OFFSPRING_STRIDE;
    int total = poisson(steps, size, mean, kk, off);
    int end = part == parts - 1 ? total : min((part + 1) * GRAINS, total);  /* the last one takes a rare excess */
    for (int i = part * GRAINS; i < end; i++) {
        long base = off + 8 * ((long)i + 1);
        float rr = radius * sqrt(uniform_f(kk, base)), ang = TWO_PI * uniform_f(kk, base + 1);
        grain(buf, kk, base, x0 + rr * cos(ang), y0 + rr * sin(ang), phi, cover, act, pop, table, &b);
    }
}

/* one thread per row of sub-samples: adds up the ends of the discs, gives each pixel's share, and leaves ``buf`` empty */
__kernel void rows(__global uint *buf, int bh, int tw, int ss, int dye, __constant const float *tpow, __global float *part) {
    int n = get_global_id(0);
    if (n >= bh) return;
    int at = n * tw * ss;
    uint v = 0;
    for (int x = 0; x < tw; x++) {
        float s = 0.0f;
        for (int a = 0; a < ss; a++, at++) {
            v += buf[at];
            buf[at] = 0;
            s += dye ? (float)v / FIXED : tpow[min((int)v, 255)];
        }
        part[n * tw + x] = s;
    }
}

/* one thread per pixel: the mean of its rows of sub-samples */
__kernel void average(__global const float *part, int th, int tw, int ss, __global float *out) {
    int n = get_global_id(0);
    if (n >= th * tw) return;
    int y = n / tw, x = n % tw;
    float s = 0.0f;
    for (int a = 0; a < ss; a++) s += part[(y * ss + a) * tw + x];
    out[n] = s / (float)(ss * ss);
}

__kernel void clear(__global uint *buf) { buf[get_global_id(0)] = 0; }
