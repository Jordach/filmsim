/* The analytic render on the graphics card, from linear RGB to the scan or the print: what ``pipeline``, ``optics``, ``grain``,
   ``dye``, ``positive``, ``printing`` and ``fast`` do per pixel on the CPU.  ``gpu_film.py`` runs these.
   OpenCL C 1.2, single precision throughout.  Kernels that take ``w`` and ``h`` may be launched for some of the rows only. */

#define GOLDEN 0x9E3779B97F4A7C15UL
#define M1 0xBF58476D1CE4E5B9UL
#define M2 0x94D049BB133111EBUL
#define OFFSET (1L << 40)
#define LN2 0.69314718055994531f
#define LOG10_2 0.30102999566398120f
#define LOG2_10 3.3219280948873623f
#define INV_LN10 0.43429448190325183f

/* ---------------------------------------------------------------- exposure */

__kernel void expose(__global const float *lin, __global float *phi, float4 w, float2 t, float4 blue, float4 red, float h_white) {
    size_t i = get_global_id(0);
    float3 x = vload3(i, lin);
    float top = max(max(x.x, max(x.y, x.z)), 0.0f);
    float b = clamp(dot(x, blue.xyz), 0.0f, top), r = clamp(dot(x, red.xyz), 0.0f, top);
    phi[i] = max(h_white * (dot(x, w.xyz) + t.x * b + t.y * r), 0.0f);
}

/* upsample._look_up: spectra from a table over the two weaker channels, as with Jakob and Hanika or Smits */
__kernel void expose_faces(__global const float *lin, __global float *phi, __global const float *nodes, __global const float *table, int n) {
    size_t p = get_global_id(0);
    float3 x = vload3(p, lin);
    int c = x.y > x.x ? 1 : 0;
    if (x.z > max(x.x, x.y)) c = 2;
    float top = c == 0 ? x.x : c == 1 ? x.y : x.z;
    if (!(top > 0.0f)) { phi[p] = 0.0f; return; }
    float u = max((c == 0 ? x.y : x.x) / top, 0.0f), v = max((c == 2 ? x.y : x.z) / top, 0.0f);
    int i = min((int)(sqrt(u) * (n - 1)), n - 2), j = min((int)(sqrt(v) * (n - 1)), n - 2);
    float fu = (u - nodes[i]) / (nodes[i + 1] - nodes[i]), fv = (v - nodes[j]) / (nodes[j + 1] - nodes[j]);
    __global const float *t = table + c * n * n;
    float t00 = t[i * n + j], t11 = t[(i + 1) * n + j + 1];
    float mid = fu >= fv ? t[(i + 1) * n + j] : t[i * n + j + 1], a = fu >= fv ? fu : fv, b = fu >= fv ? fv : fu;
    phi[p] = top * (t00 + a * (mid - t00) + b * (t11 - mid));
}

__kernel void scaled(__global const float *in, __global float *out, float k) { size_t i = get_global_id(0); out[i] = in[i] * k; }

/* ---------------------------------------------------------------- light spread, by FFT */

static inline int mirror(int i, int n) {  /* numpy's "symmetric" */
    int p = 2 * n;
    i = ((i % p) + p) % p;
    return i < n ? i : p - 1 - i;
}

/* direct light in the real part, returning light in the imaginary part */
__kernel void pack(__global const float *direct, __global const float *back, __global float2 *z, int h, int w, int pad) {
    int x = get_global_id(0), y = get_global_id(1);
    int at = mirror(y - pad, h) * w + mirror(x - pad, w);
    z[(size_t)y * get_global_size(0) + x] = (float2)(direct[at], back[at]);
}

static inline float2 cmul(float2 a, float2 b) { return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
static inline float2 minus_i(float2 a) { return (float2)(a.y, -a.x); }

static inline void dft4(float2 *v0, float2 *v1, float2 *v2, float2 *v3) {
    float2 a = *v0 + *v2, b = *v0 - *v2, c = *v1 + *v3, d = minus_i(*v1 - *v3);
    *v0 = a + c; *v1 = b + d; *v2 = a - c; *v3 = b - d;
}

/* One Stockham pass over all lines.  ``step``: from one element of a line to the next, ``line``: from one line to the next. */
#define PASS(R, BODY) \
__kernel void pass##R(__global const float2 *in, __global float2 *out, __global const float2 *tw, int n, int l, int step, int line, int swap) { \
    int c = get_global_id(swap ? 0 : 1), i = get_global_id(swap ? 1 : 0); \
    size_t base = (size_t)c * line; \
    int m = n / R, k = i % l, d = n / (l * R); \
    float2 v[R]; \
    for (int j = 0; j < R; j++) v[j] = in[base + (size_t)(i + j * m) * step]; \
    for (int j = 1; j < R; j++) v[j] = cmul(v[j], tw[j * k * d]); \
    BODY \
    int o = (i / l) * l * R + k; \
    for (int j = 0; j < R; j++) out[base + (size_t)(o + j * l) * step] = v[j]; \
}

PASS(2, float2 a = v[0]; v[0] = a + v[1]; v[1] = a - v[1];)
PASS(3, float2 s = v[1] + v[2]; float2 d3 = 0.86602540378443865f * minus_i(v[1] - v[2]); float2 a = v[0] - 0.5f * s;
     v[0] += s; v[1] = a + d3; v[2] = a - d3;)
PASS(4, dft4(v, v + 1, v + 2, v + 3);)
PASS(5, float2 s1 = v[1] + v[4]; float2 s2 = v[2] + v[3]; float2 d1 = minus_i(v[1] - v[4]); float2 d2 = minus_i(v[2] - v[3]); float2 z = v[0];
     float2 a = z + 0.30901699437494742f * s1 - 0.80901699437494742f * s2; float2 b = z - 0.80901699437494742f * s1 + 0.30901699437494742f * s2;
     float2 e = 0.95105651629515357f * d1 + 0.58778525229247313f * d2; float2 f = 0.58778525229247313f * d1 - 0.95105651629515357f * d2;
     v[0] = z + s1 + s2; v[1] = a + e; v[2] = b + f; v[3] = b - f; v[4] = a - e;)
PASS(8, dft4(v, v + 2, v + 4, v + 6); dft4(v + 1, v + 3, v + 5, v + 7);
     float2 o1 = 0.70710678118654752f * (v[3] + minus_i(v[3])); float2 o2 = minus_i(v[5]); float2 o3 = 0.70710678118654752f * (minus_i(v[7]) - v[7]);
     float2 e0 = v[0]; float2 e1 = v[2]; float2 e2 = v[4]; float2 e3 = v[6]; float2 o0 = v[1];
     v[0] = e0 + o0; v[4] = e0 - o0; v[1] = e1 + o1; v[5] = e1 - o1; v[2] = e2 + o2; v[6] = e2 - o2; v[3] = e3 + o3; v[7] = e3 - o3;)

/* direct · t1 + back · t2, conjugated so that another forward transform leaves the picture in the real part */
__kernel void transfer(__global float2 *z, __global const float2 *table, float px_um, float knee, float below, float above, int last) {
    int x = get_global_id(0), y = get_global_id(1), w = get_global_size(0), h = get_global_size(1);
    float fx = (float)(x < (w + 1) / 2 ? x : x - w) / ((float)w * px_um), fy = (float)(y < (h + 1) / 2 ? y : y - h) / ((float)h * px_um);
    float f = sqrt(fx * fx + fy * fy);
    float at = f <= knee ? f * below : knee * below + (f - knee) * above;
    int j = min((int)at, last - 1);
    float2 t = mix(table[j], table[j + 1], at - (float)j);
    size_t i = (size_t)y * w + x;
    float2 v = cmul(z[i], (float2)(t.x, -t.y));
    z[i] = (float2)(v.x, -v.y);
}

__kernel void unpack(__global const float2 *z, __global float *phi, int pad, int nw, float scale) {
    int x = get_global_id(0), y = get_global_id(1);
    phi[(size_t)y * get_global_size(0) + x] = max(z[(size_t)(y + pad) * nw + x + pad].x * scale, 0.0f);
}

/* ---------------------------------------------------------------- development */

static inline float supply(float x, float left) {
    float few = 1.0f - x * (1.0f / 2 - x * (1.0f / 6 - x * (1.0f / 24 - x * (1.0f / 120))));
    return x < 0.2f ? few : (1.0f - left) / x;
}

static inline float2 moments(__global const float2 *lut, float phi, float4 at) {  /* at: floor, scale, start, top */
    float x = clamp(log2(max(phi, at.x)) * at.y - at.z, 0.0f, at.w);
    int j = (int)x;
    return mix(lut[j], lut[j + 1], x - (float)j);
}

__kernel void add_fraction(__global const float *phi, __global const float2 *lut, float4 at, float per_capacity, __global float *sum) {
    size_t i = get_global_id(0);
    sum[i] += moments(lut, phi[i], at).x * per_capacity;
}

__kernel void released(__global const float *fraction, float runs_out_at, __global float *out) {
    size_t i = get_global_id(0);
    out[i] = runs_out_at > 0.0f ? 1.0f - exp(-fraction[i] / runs_out_at) : fraction[i];
}

/* one direction of a separable blur with repeated edges */
__kernel void blur(__global const float *in, __global float *out, __global const float *k, int r, int down, int w, int h) {
    int x = get_global_id(0), y = get_global_id(1);
    float s = 0.0f;
    if (down) for (int a = -r; a <= r; a++) s += k[a + r] * in[(size_t)clamp(y + a, 0, h - 1) * w + x];
    else for (int a = -r; a <= r; a++) s += k[a + r] * in[(size_t)y * w + clamp(x + a, 0, w - 1)];
    out[(size_t)y * w + x] = s;
}

/* the same for RGB */
__kernel void blur3(__global const float *in, __global float *out, __global const float *k, int r, int down, int w, int h) {
    int x = get_global_id(0), y = get_global_id(1);
    float3 s = 0.0f;
    if (down) for (int a = -r; a <= r; a++) s += k[a + r] * vload3((size_t)clamp(y + a, 0, h - 1) * w + x, in);
    else for (int a = -r; a <= r; a++) s += k[a + r] * vload3((size_t)y * w + clamp(x + a, 0, w - 1), in);
    vstore3(s, (size_t)y * w + x, out);
}

/* fraction left by the first developer → fraction it developed */
__kernel void complement(__global float *v) { size_t i = get_global_id(0); v[i] = 1.0f - v[i]; }

__kernel void add_scaled(__global float *sum, __global const float *v, float k) { size_t i = get_global_id(0); sum[i] += k * v[i]; }

static inline int find(__global const float *xs, int size, float v) {  /* xs filled up to a power of two, as fast.search */
    int at = 0;
    for (int step = size / 2; step > 0; step /= 2) if (xs[at + step] <= v) at += step;
    return at;
}

/* covering factor: development × local inhibition × published tone */
__kernel void covering(__global const float *fraction, __global float *inhibitor, float local_, __global const float *xs, __global const float *fs,
                       __global const float *slope, int size) {
    size_t i = get_global_id(0);
    float tone = 1.0f;
    if (size > 0) {
        float v = max(fraction[i], xs[0]);
        int j = find(xs, size, v);
        tone = fs[j] + slope[j] * (v - xs[j]);
    }
    inhibitor[i] = local_ * exp(-max(inhibitor[i], 0.0f)) * tone;
}

/* activity of the first developer: ``first``: inhibition where everything is developed */
__kernel void activity(__global float *inhibitor, float activity_, float first) { size_t i = get_global_id(0); inhibitor[i] = activity_ * exp(first - inhibitor[i]); }

static inline float2 limited(float2 m, float wanted) {  /* by the couplers */
    float r = max(wanted, 1e-6f), left = exp(-r);
    return (float2)(m.x * supply(r, left), m.y * left * left);
}

__kernel void add_coverage(__global const float *phi, __global const float *cover, __global const float2 *lut, float4 at, float run_out, __global float2 *lam) {
    size_t i = get_global_id(0);
    float c = cover[i];
    float2 m = moments(lut, phi[i], at);
    if (run_out > 0.0f) m = limited(m, run_out * m.x * c);
    lam[i] += (float2)(m.x * c, m.y * c * c);
}

/* where inhibition acts on the rate: a table over the light and the first developer's activity (``by``: start and entries per unit of ln activity, last place) */
__kernel void add_coverage_by_rate(__global const float *phi, __global const float *act, __global const float2 *lut, float4 at, float4 by, int across, float c,
                                   float run_out, __global float2 *lam) {
    size_t i = get_global_id(0);
    float x = clamp(log2(max(phi[i], at.x)) * at.y - at.z, 0.0f, at.w), y = clamp((log(max(act[i], 1e-12f)) - by.x) * by.y, 0.0f, by.z);
    int j = (int)x, k = (int)y;
    __global const float2 *t = lut + j * across + k;
    float f = x - (float)j, g = y - (float)k;
    float2 m = mix(mix(t[0], t[across], f), mix(t[1], t[across + 1], f), g);
    if (run_out > 0.0f) m = limited(m, run_out * m.x * c);
    lam[i] += (float2)(m.x * c, m.y * c * c);
}

/* ---------------------------------------------------------------- clumps placed one by one */

static inline ulong mix64(ulong z) {
    z = (z ^ (z >> 30)) * M1;
    z = (z ^ (z >> 27)) * M2;
    return z ^ (z >> 31);
}
static inline ulong key2(ulong k, long v) { return mix64(k ^ ((ulong)(v + OFFSET) * GOLDEN)); }
static inline float uniform_f(ulong k, ulong i) { return ((float)(uint)(mix64(k + (i + 1) * GOLDEN) >> 32) + 0.5f) * (1.0f / 4294967296.0f); }

/* mc._clump_tiles.  ``counts``: clumps per cell; ``cols``, ``rows``: per pixel its first cell, ``dx``, ``dy``: and how far into it the pixel starts.
   Silver (``out2``): mean transmittance and grain variance under the clumps; dye: the mean factor on the density of grains. */
__kernel void clumps(__global const float2 *lams, __global const int *counts, int across, int down, long cx, long cy, long seed, long stream,
                     __global const int *cols, __global const float *dx, __global const int *rows, __global const float *dy,
                     float cell, float radius, float px, int ss, float f, float m, float opacity, __global const float *g, float per_step, int entries,
                     int silver, __global float *out, __global float *out2, int w, int h) {
    int x = get_global_id(0), y = get_global_id(1);
    size_t i = (size_t)y * w + x;
    int n[MOST_SUB * MOST_SUB];
    float sub = px / ss, r2 = radius * radius;
    for (int a = 0; a < ss * ss; a++) n[a] = 0;
    ulong k0 = mix64(mix64((ulong)(seed + OFFSET) * GOLDEN) ^ ((ulong)(stream + OFFSET) * GOLDEN));
    for (int qx = cols[x]; qx < across && (qx - cols[x]) * cell - dx[x] <= px + radius; qx++) {
        ulong kx = key2(k0, cx + qx);
        for (int qy = rows[y]; qy < down && (qy - rows[y]) * cell - dy[y] <= px + radius; qy++) {
            int many = counts[qy * across + qx];
            if (many == 0) continue;
            ulong k = key2(kx, cy + qy);
            for (int c = 0; c < many; c++) {
                float u = ((qx - cols[x]) + uniform_f(k, 2 * c + 2)) * cell - dx[x], v = ((qy - rows[y]) + uniform_f(k, 2 * c + 3)) * cell - dy[y];
                if (u + radius < 0.0f || u - radius > px || v + radius < 0.0f || v - radius > px) continue;
                for (int b = 0; b < ss; b++) {
                    float ey = (b + 0.5f) * sub - v;
                    for (int a = 0; a < ss; a++) {
                        float ex = (a + 0.5f) * sub - u;
                        n[b * ss + a] += ex * ex + ey * ey <= r2;
                    }
                }
            }
        }
    }
    float t = 0.0f, s = 0.0f, lam = lams[i].x;
    for (int a = 0; a < ss * ss; a++) {
        float here = (1.0f - f) + f * n[a] / m;
        if (silver) {
            float at = min(here * lam * per_step, entries - 1.001f);
            int j = (int)at;
            t += exp(-opacity * here * lam);
            s += mix(g[j], g[j + 1], at - (float)j);
        } else t += here;
    }
    out[i] = t / (ss * ss);
    if (silver) out2[i] = s / (ss * ss);
}

/* ---------------------------------------------------------------- grain of a dye layer */

/* → variance, third moment, share of the far-reaching noise.  See grain.dye_statistics; tab: reach, third, reach for that, far share */
__kernel void statistics(__global const float2 *lams, __global const float *cover, int by_rate, __global const float *clumps, int clumped, float covering, __global const float *xs, __global const float4 *tab,
                         __global const float4 *slope, int size, float4 from, __global const float2 *ap, int entries, float4 scale,
                         __global float *amount, __global float *var, __global float *third, __global float *share) {
    size_t i = get_global_id(0);
    float lam = lams[i].x, lam2 = lams[i].y, s = clumped ? clumps[i] : 1.0f, top = (float)(entries - 1) - 1e-4f;
    float x = max(lam / covering, xs[0]);
    int k = find(xs, size, x);
    float4 v = tab[k] + slope[k] * (x - xs[k]);
    share[i] = v.w;
    float seen = clamp((v.x - from.x) * from.y, 0.0f, top);
    int j = (int)seen;
    var[i] = lam2 * s * scale.x * mix(ap[j].x, ap[j + 1].x, seen - (float)j) + lam * lam * scale.y;
    x = max(max(lam, 1e-12f) / (by_rate ? covering : max(cover[i], 1e-12f)), xs[0]);
    k = find(xs, size, x);
    v = tab[k] + slope[k] * (x - xs[k]);
    seen = clamp((v.z - from.z) * from.w, 0.0f, top);
    j = (int)seen;
    third[i] = v.y * lam2 * lam2 / max(lam, 1e-12f) * scale.z * mix(ap[j].y, ap[j + 1].y, seen - (float)j);
    amount[i] = lam * s * INV_LN10;
}

/* rng.normal_field: the same random numbers */
__kernel void noise(__global float *out, long x0, long y0, long seed, long stream) {
    size_t x = get_global_id(0), y = get_global_id(1);
    ulong k = mix64(mix64((ulong)(seed + OFFSET) * GOLDEN) ^ ((ulong)(stream + OFFSET) * GOLDEN));
    k = mix64(k ^ ((ulong)(x0 + (long)x + OFFSET) * GOLDEN));
    k = mix64(k ^ ((ulong)(y0 + (long)y + OFFSET) * GOLDEN));
    out[y * get_global_size(0) + x] = sqrt(max(-2.0f * log(uniform_f(k, 0)), 0.0f)) * cospi(2.0f * uniform_f(k, 1));
}

static inline float bend(float z, float g) {
    float a = min(fabs(g), 8.0f), h = 0.5f * a * a + a * sqrt(1.0f + 0.25f * a * a);
    float b = exp2(log2(1.0f + h) * (1.0f / 3.0f)), w = b + 1.0f / b - 1.0f;
    float s2 = max(log(max(w, 1.0f)), 0.0f), sign_ = g > 0.0f ? 1.0f : -1.0f;
    if (a < 0.02f) return z + g / 6.0f * (z * z - 1.0f);
    return sign_ * (exp(sqrt(s2) * sign_ * z - 0.5f * s2) - 1.0f) / sqrt(max(w - 1.0f, 1e-9f));
}

/* pipeline.analytic_dye's convolutions and grain.dye_grain in one: edges repeated.
   ``noise`` is wider than the picture by ``r`` on each side. */
__kernel void dye_grain(__global const float *amount, __global const float *var, __global const float *third, __global const float *share, __global const float *white,
                        __global const float *spread, int rs, __global const float *far, int r, __global const float *near, int rn, float both, __global float *out, int plane, int w, int h) {
    int x = get_global_id(0), y = get_global_id(1);
    size_t i = (size_t)y * w + x;
    float q = 0.0f, num = 0.0f, less = 0.0f, v = 0.0f;
    for (int b = -rs; b <= rs; b++) {
        size_t row = (size_t)clamp(y + b, 0, h - 1) * w;
        for (int a = -rs; a <= rs; a++) q += spread[(b + rs) * (2 * rs + 1) + a + rs] * amount[row + clamp(x + a, 0, w - 1)];
    }
    for (int b = -r; b <= r; b++) {
        size_t row = (size_t)clamp(y + b, 0, h - 1) * w, wrow = (size_t)(y + b + r) * (w + 2 * r) + x + r;
        for (int a = -r; a <= r; a++) {
            float s2 = var[row + clamp(x + a, 0, w - 1)], n = sqrt(s2) * white[wrow + a], f = far[(b + r) * (2 * r + 1) + a + r];
            num += n * f;
            v += s2 * f * f;
            if (rn >= 0 && abs(a) <= rn && abs(b) <= rn) less += n * near[(b + rn) * (2 * rn + 1) + a + rn];
        }
    }
    v = max(v, 1e-20f);
    float sd = sqrt(v);
    if (rn >= 0) {
        float f = share[i], g = 1.0f - f;
        num = (f * num + g * less) / sqrt(f * f + g * g + 2.0f * f * g * both);
    }
    out[(size_t)plane * w * h + i] = max(max(q, 0.0f) + sd * bend(num / sd, third[i] / v / sd), 0.0f);
}

/* ---------------------------------------------------------------- grain of a silver layer */

/* A layer's transmittance, multiplied into ``t``: pipeline.analytic_layer and grain.silver_grain.
   ``tab``: over the coverage, with entries that get wider apart as it rises: the grains' variance, the clumps', the third moment's gain.
   ``xs``, ``tt``, ``ts``: the third moment over the coverage per covering factor.  ``clump``: fraction, mean number over a point, opacity.
   ``disc``: makes neighbours in ``white`` share grains. */
__kernel void silver_grain(__global const float2 *lams, __global const float *cover, float covering /* 0: as in ``cover`` */, __global const float4 *tab, int entries, float per_root,
                           __global const float *xs, __global const float *tt, __global const float *ts, int size, float third_scale, float4 clump,
                           __global const float *placed_t, __global const float *placed_g, int placed, __global const float *white, __global const float *disc, int r,
                           __global float *t, int w, int h) {
    int x = get_global_id(0), y = get_global_id(1);
    size_t i = (size_t)y * w + x;
    float z = 0.0f;
    for (int b = -r; b <= r; b++) {
        size_t row = (size_t)(y + b + r) * (w + 2 * r) + x + r;
        for (int a = -r; a <= r; a++) z += disc[(b + r) * (2 * r + 1) + a + r] * white[row + a];
    }
    float lam = lams[i].x, lam2 = lams[i].y, some = max(lam, 1e-12f), seen = clump.z * lam;
    float at = min(sqrt(lam) * per_root, entries - 1.001f);
    int j = (int)at;
    float4 v = mix(tab[j], tab[j + 1], at - (float)j);
    float inside = clump.x > 0.0f ? -clump.y * expm1(-clump.x * seen / clump.y) : 0.0f, eff = min((1.0f - clump.x) * seen + inside, 80.0f);
    float per = lam > 1e-12f ? lam2 / some : 0.0f, e = exp(-eff), rel;
    if (placed) {
        e = placed_t[i];
        rel = e > 1e-18f ? min(per * v.x * placed_g[i] / e / e, (1.0f - e) / e) : 0.0f;
    } else rel = min(per * v.x + v.y, expm1(clump.x > 0.0f ? eff : clump.z * seen));
    float third = 0.0f;
    if (size > 0) {
        float q = max(some / (covering > 0.0f ? covering : max(cover[i], 1e-12f)), xs[0]);
        int k = find(xs, size, q);
        third = (tt[k] + ts[k] * (q - xs[k])) * lam2 * lam2 / some * v.z * third_scale;
    }
    float got = clamp(e, 0.0f, 1.0f);
    if (rel > 1e-12f) {
        float log_v = log1p(rel), u = expm1(min(log_v / 0.3f, 50.0f));
        float theta = min(max(0.5f * third / log_v, 0.02f * sqrt(rel)), u + sqrt(u * u + u));
        float k = log_v / log1p(theta * theta / (1.0f + 2.0f * theta));
        float g = max(1.0f - 1.0f / (9.0f * k) + z / (3.0f * sqrt(k)), 0.0f);
        got = clamp(e * exp(k * (log1p(theta) - theta * g * g * g)), 0.0f, 1.0f);
    }
    t[i] *= got;
}

/* ---------------------------------------------------------------- light through the dyes */

/* dye.light_through: Σ over the wavelengths of ``lit`` × every layer's transmittance, × ``silver``.  ``q``: one picture per layer, one after the other.
   ``planes``: the channels come out one after the other, and not pixel by pixel. */
__kernel void light(__global const float *q, int layers, __global const float *tables, __global const int *start, __global const int *entries,
                    __global const float *per_unit, __global const float *first, __global const float *lit, int channels, int nk,
                    __global const float *silver, int with_silver, int planes, __global float *out, int w, int h) {
    size_t i = (size_t)get_global_id(1) * w + get_global_id(0), n = (size_t)w * h;
    __global const float *at[MOST_LAYERS];
    float f[MOST_LAYERS], sum[MOST_CHANNELS];
    for (int l = 0; l < layers; l++) {
        float x = clamp(q[l * n + i] * per_unit[l] - first[l], 0.0f, entries[l] - 1.001f);
        int j = (int)x;
        f[l] = x - (float)j;
        at[l] = tables + start[l] + j * nk;
    }
    for (int c = 0; c < channels; c++) sum[c] = 0.0f;
    for (int k = 0; k < nk; k++) {
        float t = 1.0f;
        for (int l = 0; l < layers; l++) t *= mix(at[l][k], at[l][k + nk], f[l]);
        for (int c = 0; c < channels; c++) sum[c] += lit[c * nk + k] * t;
    }
    float s = with_silver ? silver[i] : 1.0f;
    for (int c = 0; c < channels; c++) out[planes ? c * n + i : i * channels + c] = sum[c] * s;
}

/* printing.condenser */
__kernel void condense(__global const float *t, __global float *out, float c, float root, float share) {
    size_t i = get_global_id(0);
    float d = -LOG10_2 * log2(max(t[i], 1e-7f));
    out[i] = exp2(-LOG2_10 * (d + share * max(pow(max(c * d, 0.0f), root) - d, 0.0f)));
}

/* passthrough.PerfectNegative.amounts */
__kernel void perfect_negative(__global const float *lin, __global float *out, int colour, float4 luma, float gradient, float darkest) {
    size_t i = get_global_id(0), n = get_global_size(0);
    float3 x = vload3(i, lin);
    if (!colour) x = dot(x, luma.xyz);
    x = gradient * LOG10_2 * log2(max(x, darkest) / darkest);
    out[i] = x.x; out[n + i] = x.y; out[2 * n + i] = x.z;
}

/* ---------------------------------------------------------------- the scan */

static inline float srgb(float y) {
    float c = 1.055f * exp2(log2(max(y, 1e-6f)) * (1.0f / 2.4f)) - 0.055f;
    return clamp(y > 0.0031308f ? c : y * 12.92f, 0.0f, 1.0f);
}

static inline float3 densities(__global const float *t, size_t i, int channels, float4 offset) {
    float3 v = channels == 3 ? vload3(i, t) : (float3)(t[i]);
    return -LOG10_2 * log2(max(v, 1e-7f)) - offset.xyz;
}

static inline float3 exposures(__global const float *t, size_t i, int channels, float4 offset, float4 slope, float4 m0, float4 m1, float4 m2, float4 shift) {
    float3 d = densities(t, i, channels, offset) * slope.xyz;
    return (float3)(dot(m0.xyz, d), dot(m1.xyz, d), dot(m2.xyz, d)) - shift.xyz;
}

/* fast.invert */
__kernel void invert(__global const float *t, int channels, float4 offset, float4 slope, float4 m0, float4 m1, float4 m2, float4 shift, float4 black, float shoulder,
                     int mixed, float4 l0, float4 l1, float4 l2, __global float *out) {
    size_t i = get_global_id(0);
    float3 e = exposures(t, i, channels, offset, slope, m0, m1, m2, shift);
    float3 y = max((0.18f * exp2(clamp(e, -8.0f, 8.0f) * LOG2_10) - black.xyz) * (0.18f / (0.18f - black.xyz)), 0.0f);
    if (mixed) y = max((float3)(dot(l0.xyz, y), dot(l1.xyz, y), dot(l2.xyz, y)), 0.0f);
    float room = 1.0f - shoulder;
    float3 rolled = shoulder + room * (1.0f - exp(-(y - shoulder) / room));
    vstore3(select(rolled, y, islessequal(y, (float3)shoulder)), i, out);
}

/* a positive: the density above clear film through the profile (``way`` 1: a matrix, 2: the light box's table, 3: a plate, 4: a matrix on the light, 0: as it is) */
__kernel void positive(__global const float *t, int channels, float4 offset, float gain, int way, float4 m0, float4 m1, float4 m2, float fog,
                       __global const float *box, float start, float step_, int nodes, __global float *out) {
    size_t i = get_global_id(0);
    float3 d = densities(t, i, channels, offset), y;
    if (way == 2) {
        float3 v = clamp((d - start) / step_, 0.0f, nodes - 1.001f);
        int3 j = convert_int3(v);
        v -= convert_float3(j);
        y = 0.0f;
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int c = 0; c < 2; c++)
            y += (a ? v.x : 1.0f - v.x) * (b ? v.y : 1.0f - v.y) * (c ? v.z : 1.0f - v.z) * vload3((size_t)((j.x + a) * nodes + j.y + b) * nodes + j.z + c, box);
    } else if (way == 3) y = m1.xyz + (m0.xyz - m1.xyz) * (1.0f - exp2(-LOG2_10 * max(d + fog, 0.0f)));
    else {
        if (way == 1) d = (float3)(dot(m0.xyz, d), dot(m1.xyz, d), dot(m2.xyz, d));
        y = exp2(-LOG2_10 * d);
        if (way == 4) y = max((float3)(dot(m0.xyz, y), dot(m1.xyz, y), dot(m2.xyz, y)), 0.0f);
    }
    vstore3(y * gain, i, out);
}

/* sums along each row, for the automatic balance: of the log10 exposures of a negative, or of the log10 light of a positive */
__kernel void row_exposures(__global const float *t, int channels, float4 offset, float4 slope, float4 m0, float4 m1, float4 m2, float4 shift, int w, __global float *out) {
    size_t y = get_global_id(0);
    float3 s = 0.0f;
    for (int x = 0; x < w; x++) s += exposures(t, y * w + x, channels, offset, slope, m0, m1, m2, shift);
    vstore3(s / w, y, out);
}
__kernel void row_light(__global const float *rgb, int w, __global float *out) {
    size_t y = get_global_id(0);
    float3 s = 0.0f;
    for (int x = 0; x < w; x++) s += LOG10_2 * log2(max(vload3(y * w + x, rgb), 1e-6f));
    vstore3(s / w, y, out);
}

__kernel void times_plus(__global float *rgb, float4 k, float plus) { size_t i = get_global_id(0); vstore3(vload3(i, rgb) * k.xyz + plus, i, rgb); }

/* fast.levels */
__kernel void levels(__global float *rgb, float4 black, float4 span, float4 power, int plain) {
    size_t i = get_global_id(0);
    float3 y = clamp(vload3(i, rgb), 0.0f, 1.0f);
    y = (float3)(srgb(y.x), srgb(y.y), srgb(y.z));
    if (!plain) {
        float3 x = clamp((y - black.xyz) / span.xyz, 0.0f, 1.0f);
        y = select((float3)(0.0f), min(exp2(log2(max(x, 1e-12f)) * power.xyz), 1.0f), isgreater(x, (float3)(0.0f)));
    }
    vstore3(y, i, rgb);
}

__kernel void sharpen(__global float *rgb, __global const float *soft, float amount) {
    size_t i = get_global_id(0);
    float3 v = vload3(i, rgb);
    vstore3(clamp(v + (v - vload3(i, soft)) * amount, 0.0f, 1.0f), i, rgb);
}
