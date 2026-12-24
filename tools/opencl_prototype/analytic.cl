/* The analytic render of colour negative film, from linear RGB to the scan: what ``sim/pipeline.py``, ``optics.py``,
   ``grain.py``, ``dye.py`` and ``fast.py`` do on the CPU, in single precision throughout.  No double precision is needed. */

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

/* one direction of a separable blur with repeated edges, σ up to 48 px */
__kernel void blur(__global const float *in, __global float *out, __constant const float *k, int r, int down) {
    int x = get_global_id(0), y = get_global_id(1), w = get_global_size(0), h = get_global_size(1);
    float s = 0.0f;
    for (int a = -r; a <= r; a++) s += k[a + r] * (down ? in[clamp(y + a, 0, h - 1) * w + x] : in[y * w + clamp(x + a, 0, w - 1)]);
    out[y * w + x] = s;
}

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

__kernel void add_coverage(__global const float *phi, __global const float *cover, __global const float2 *lut, float4 at, float run_out, __global float2 *lam) {
    size_t i = get_global_id(0);
    float c = cover[i];
    float2 m = moments(lut, phi[i], at);
    if (run_out > 0.0f) {
        float r = max(run_out * m.x * c, 1e-6f), left = exp(-r);
        m = (float2)(m.x * supply(r, left), m.y * left * left);
    }
    lam[i] += (float2)(m.x * c, m.y * c * c);
}

/* ---------------------------------------------------------------- grain of a dye layer */

/* → variance, third moment, share of the far-reaching noise.  See grain.dye_statistics; tab: reach, third, reach for that, far share */
__kernel void statistics(__global const float2 *lams, __global const float *cover, float covering, __global const float *xs, __global const float4 *tab,
                         __global const float4 *slope, int size, float4 from, __global const float2 *ap, int entries, float4 scale,
                         __global float *amount, __global float *var, __global float *third, __global float *share) {
    size_t i = get_global_id(0);
    float lam = lams[i].x, lam2 = lams[i].y, top = (float)(entries - 1) - 1e-4f;
    float x = max(lam / covering, xs[0]);
    int k = find(xs, size, x);
    float4 v = tab[k] + slope[k] * (x - xs[k]);
    share[i] = v.w;
    float seen = clamp((v.x - from.x) * from.y, 0.0f, top);
    int j = (int)seen;
    var[i] = lam2 * scale.x * mix(ap[j].x, ap[j + 1].x, seen - (float)j) + lam * lam * scale.y;
    x = max(max(lam, 1e-12f) / max(cover[i], 1e-12f), xs[0]);
    k = find(xs, size, x);
    v = tab[k] + slope[k] * (x - xs[k]);
    seen = clamp((v.z - from.z) * from.w, 0.0f, top);
    j = (int)seen;
    third[i] = v.y * lam2 * lam2 / max(lam, 1e-12f) * scale.z * mix(ap[j].y, ap[j + 1].y, seen - (float)j);
    amount[i] = lam * INV_LN10;
}

static inline ulong mix64(ulong z) {
    z = (z ^ (z >> 30)) * M1;
    z = (z ^ (z >> 27)) * M2;
    return z ^ (z >> 31);
}

static inline float uniform_f(ulong k, ulong i) { return ((float)(uint)(mix64(k + (i + 1) * GOLDEN) >> 32) + 0.5f) * (1.0f / 4294967296.0f); }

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

/* pipeline.analytic_dye's convolutions and grain.dye_grain in one: kernels up to 17 × 17, edges repeated.
   ``noise`` is wider than the picture by ``r`` on each side. */
__kernel void dye_grain(__global const float *amount, __global const float *var, __global const float *third, __global const float *share, __global const float *white,
                        __constant const float *spread, int rs, __constant const float *far, int r, __constant const float *near, int rn, float both, __global float *out) {
    int x = get_global_id(0), y = get_global_id(1), w = get_global_size(0), h = get_global_size(1);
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
    out[i] = max(max(q, 0.0f) + sd * bend(num / sd, third[i] / v / sd), 0.0f);
}

/* ---------------------------------------------------------------- light through three dyes, and the scan */

static inline float2 place(float q, float per_unit, float first, int entries, int *j) {
    float x = max(q * per_unit - first, 0.0f);
    *j = min((int)x, entries - 2);
    return (float2)(x - (float)*j, 0.0f);
}

static inline float srgb(float y) {
    float c = 1.055f * exp2(log2(max(y, 1e-6f)) * (1.0f / 2.4f)) - 0.055f;
    return clamp(y > 0.0031308f ? c : y * 12.92f, 0.0f, 1.0f);
}

__kernel void scan(__global const float *qa, __global const float *qb, __global const float *qc, __global const float *ta, __global const float *tb, __global const float *tc,
                   int4 entries, float4 per_unit, float4 first, __constant const float *lit, int nk,
                   float4 offset, float4 slope, float4 m0, float4 m1, float4 m2, float4 shift, float4 black, float shoulder, __global float *out) {
    size_t i = get_global_id(0);
    int ja, jb, jc;
    float fa = place(qa[i], per_unit.x, first.x, entries.x, &ja).x, fb = place(qb[i], per_unit.y, first.y, entries.y, &jb).x,
          fc = place(qc[i], per_unit.z, first.z, entries.z, &jc).x;
    __global const float *a = ta + ja * nk, *b = tb + jb * nk, *c = tc + jc * nk;
    float3 light = 0.0f;
    for (int k = 0; k < nk; k++) {
        float t = mix(a[k], a[k + nk], fa) * mix(b[k], b[k + nk], fb) * mix(c[k], c[k + nk], fc);
        light += (float3)(lit[k], lit[nk + k], lit[2 * nk + k]) * t;
    }
    float3 lg = (-LOG10_2 * log2(max(light, 1e-7f)) - offset.xyz) * slope.xyz;
    float3 e = (float3)(dot(m0.xyz, lg), dot(m1.xyz, lg), dot(m2.xyz, lg)) - shift.xyz;
    float3 y = max((0.18f * exp2(clamp(e, -8.0f, 8.0f) * LOG2_10) - black.xyz) * (0.18f / (0.18f - black.xyz)), 0.0f);
    float room = 1.0f - shoulder;
    float3 rolled = shoulder + room * (1.0f - exp(-(y - shoulder) / room));
    y = clamp(select(rolled, y, islessequal(y, (float3)shoulder)), 0.0f, 1.0f);
    vstore3((float3)(srgb(y.x), srgb(y.y), srgb(y.z)), i, out);
}

__kernel void to_screen(__global const float *rgb, __global uint *out) {
    size_t i = get_global_id(0);
    uint3 v = convert_uint3(clamp(vload3(i, rgb), 0.0f, 1.0f) * 255.0f + 0.5f);
    out[i] = 0xFF000000u | (v.x << 16) | (v.y << 8) | v.z;
}
