// The forward of the in-process networks on one block per request, operation for operation the one of econ/nnk.rs: fused
// multiply-adds in ascending order with the bias last, sums in eight lanes, the same polynomials (their constants are put in by
// gpu/mod.rs), division and square root rounded as IEEE 754 asks (--prec-div, --prec-sqrt, no --ftz, --fmad=false). Every result
// is therefore the processor's, bit for bit, however many requests a launch carries.
//
// A matrix of `rows` rows lies feature by feature: m[feature * stride + row], the stride a multiple of 4, so that a thread reads
// four rows of a feature at once. Weights: w[input * outputs + output]. Rows beyond the last one hold whatever comes out.
#define tid ((int)threadIdx.x)
#define sync() __syncthreads()
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
#define pad4(n) (((n) + 3) & ~3)

static __device__ __forceinline__ float bits(u32 u) { return __uint_as_float(u); }
static __device__ __forceinline__ float4 f4(float a) { return make_float4(a, a, a, a); }
#define EACH(e) make_float4(e(x), e(y), e(z), e(w))
static __device__ __forceinline__ float4 add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
static __device__ __forceinline__ float4 sub(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
static __device__ __forceinline__ float4 mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
static __device__ __forceinline__ float4 dvd(float4 a, float4 b) { return make_float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
static __device__ __forceinline__ float4 fma4(float4 a, float4 b, float4 c) { return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)); }
static __device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) { return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w)); }

static __device__ __forceinline__ float4 max4(float4 a, float4 b) { return make_float4(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w); }

static __device__ __forceinline__ float exp8(float x) {
    x = x > bits(EXP_LO) ? x : bits(EXP_LO);
    float n = rintf(x * bits(EXP_N));
    float r = fmaf(-n, bits(EXP_L1), x);
    r = fmaf(-n, bits(EXP_L2), r);
    float p = bits(EXP_0);
    p = fmaf(p, r, bits(EXP_1)); p = fmaf(p, r, bits(EXP_2)); p = fmaf(p, r, bits(EXP_3)); p = fmaf(p, r, bits(EXP_4)); p = fmaf(p, r, bits(EXP_5));
    p = fmaf(p, r * r, r) + 1.0f;
    return p * __int_as_float(((int)n + 127) << 23);
}
static __device__ __forceinline__ float4 exp8(float4 v) { return make_float4(exp8(v.x), exp8(v.y), exp8(v.z), exp8(v.w)); }
static __device__ __forceinline__ float flip(float a, float s) { return __uint_as_float(__float_as_uint(a) ^ (__float_as_uint(s) & 0x80000000u)); }
static __device__ __forceinline__ float gelu(float v) {
    float x = v * bits(GELU_S);
    float t = 1.0f / fmaf(fabsf(x), bits(GELU_P), 1.0f);
    float r = fmaf(bits(GELU_5), t, bits(GELU_4));
    r = fmaf(r, t, bits(GELU_3)); r = fmaf(r, t, bits(GELU_2)); r = fmaf(r, t, bits(GELU_1));
    float e = exp8(-(x * x));
    float erf = flip(fmaf(-(e * t), r, 1.0f), x);
    return (v * 0.5f) * (1.0f + erf);
}
static __device__ __forceinline__ float4 gelu(float4 v) { return make_float4(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w)); }
static __device__ __forceinline__ float relu(float v) { return v > 0.0f ? v : 0.0f; }
static __device__ __forceinline__ float4 relu(float4 v) { return make_float4(relu(v.x), relu(v.y), relu(v.z), relu(v.w)); }
// the eight lanes of a sum or of a maximum, per group of eight threads (norm, mha)
__shared__ float4 LANE[TEAM / 8][8], LANE2[TEAM / 8][8];
// nnk.rs hsum over eight lanes
#define HSUM(a) add(add(add(a[0], a[4]), add(a[2], a[6])), add(add(a[1], a[5]), add(a[3], a[7])))

// cycles between the marks of a block, kept in builds with MARKS (gpu/mod.rs marks())
struct Clock {
#ifdef MARKS
    long long *p, t;
    __device__ void start(float* at) { p = (long long*)at; t = clock64(); if (tid == 0) p[0] = 0; }
    __device__ void mark() { if (tid == 0 && p[0] < 500) { const long long c = clock64(); p[++p[0]] = c - t; t = c; } }
#else
    __device__ void start(float*) {}
    __device__ void mark() {}
#endif
};

struct Mat { const float* w; const float* b; int i, o; };
struct Norm { const float* g; const float* b; };
struct Enc { Norm ln1; Mat qkv, out; Norm ln2; Mat f1, f2; };

enum { SET, PLUS, GELU, RELU };
// y <- act(x . W + b), or y += x . W + b. Outputs from `split` on go row by row (row * width + output) to v instead. The products
// between two barriers share the threads: `at` is the thread that begins with this one; the next one's is returned
template <int ACT> static __device__ __forceinline__ int part(int at, const Mat& m, const float* __restrict__ x, int xs, int rows, float* __restrict__ y, int ys, int split = 1 << 30, float* __restrict__ v = 0, int width = 0) {
    const int rg = (rows + 3) >> 2, n = rg * (m.o >> 2), ws = m.o >> 2, ins = m.i;
    xs >>= 2;
    for (int t = tid >= at ? tid - at : tid + TEAM - at; t < n; t += TEAM) {
        const int c = t / rg, r = t - c * rg;
        const float4* __restrict__ wp = (const float4*)m.w + c;
        const float4* __restrict__ xp = (const float4*)x + r;
        float4 a0 = f4(0), a1 = a0, a2 = a0, a3 = a0;
#pragma unroll 8
        for (int k = 0; k < ins; k++) {
            const float4 w = wp[k * ws], q = xp[k * xs];
            a0 = fma4(q, w.x, a0); a1 = fma4(q, w.y, a1); a2 = fma4(q, w.z, a2); a3 = fma4(q, w.w, a3);
        }
        const float4 b = ((const float4*)m.b)[c];
        a0 = add(a0, f4(b.x)); a1 = add(a1, f4(b.y)); a2 = add(a2, f4(b.z)); a3 = add(a3, f4(b.w));
        if (ACT == GELU) { a0 = gelu(a0); a1 = gelu(a1); a2 = gelu(a2); a3 = gelu(a3); }
        if (ACT == RELU) { a0 = relu(a0); a1 = relu(a1); a2 = relu(a2); a3 = relu(a3); }
        if (c * 4 >= split) {
            float4* o = (float4*)(v + r * 4 * width + c * 4 - split);
            o[0] = make_float4(a0.x, a1.x, a2.x, a3.x); o[width >> 2] = make_float4(a0.y, a1.y, a2.y, a3.y);
            o[(width >> 2) * 2] = make_float4(a0.z, a1.z, a2.z, a3.z); o[(width >> 2) * 3] = make_float4(a0.w, a1.w, a2.w, a3.w);
        } else {
            float4* o = (float4*)(y + c * 4 * ys) + r;
            const int s = ys >> 2;
            if (ACT == PLUS) { a0 = add(o[0], a0); a1 = add(o[s], a1); a2 = add(o[2 * s], a2); a3 = add(o[3 * s], a3); }
            o[0] = a0; o[s] = a1; o[2 * s] = a2; o[3 * s] = a3;
        }
    }
    return (at + n) % TEAM;
}
template <int ACT> static __device__ __forceinline__ void mul(const Mat& m, const float* x, int xs, int rows, float* y, int ys, int split = 1 << 30, float* v = 0, int width = 0) { part<ACT>(0, m, x, xs, rows, y, ys, split, v, width); sync(); }
// nn.LayerNorm of each row, D features (a multiple of 16), then ACT. Eight threads share four rows: thread u adds up the lanes u
// and u + 8, which nnk.rs adds to one another before it adds the eight
template <int D, int ACT> static __device__ __forceinline__ void norm(const Norm& m, const float* __restrict__ x, int xs, int rows, float* __restrict__ y, int ys) {
    float4 (*lane)[8] = LANE, (*lane2)[8] = LANE2;
    const float inv = 1.0f / D;
    const int rg = (rows + 3) >> 2, g = tid >> 3, u = tid & 7, s = xs >> 2, z = ys >> 2;
    for (int base = 0; base < rg; base += TEAM / 8) {
        const int r = base + g;
        const bool on = r < rg;
        const float4* __restrict__ xp = (const float4*)x + r + u * s;
        float4 mean, q;
        if (on) {
            float4 a = f4(0), b = f4(0);
#pragma unroll
            for (int i = 0; i < D / 16; i++) { a = add(a, xp[16 * i * s]); b = add(b, xp[(16 * i + 8) * s]); }
            lane[g][u] = add(a, b);
        }
        sync();
        if (on) {
            mean = mul(HSUM(lane[g]), f4(inv));
            float4 a = f4(0), b = f4(0);
#pragma unroll
            for (int i = 0; i < D / 16; i++) { const float4 v = sub(xp[16 * i * s], mean), w = sub(xp[(16 * i + 8) * s], mean); a = fma4(v, v, a); b = fma4(w, w, b); }
            lane2[g][u] = add(a, b);
        }
        sync();
        if (on) {
            q = add(mul(HSUM(lane2[g]), f4(inv)), f4(bits(NORM_EPS)));
            q = make_float4(1.0f / sqrtf(q.x), 1.0f / sqrtf(q.y), 1.0f / sqrtf(q.z), 1.0f / sqrtf(q.w));
            float4* __restrict__ yp = (float4*)y + r;
#pragma unroll
            for (int i = 0; i < D / 8; i++) {
                const int j = 8 * i + u;
                float4 e = fma4(mul(sub(xp[8 * i * s], mean), q), m.g[j], f4(m.b[j]));
                if (ACT == GELU) e = gelu(e);
                yp[j * z] = e;
            }
        }
    }
    sync();
}
// attention of nq query rows over nk keys and values of width d in heads of 32: q, k feature by feature, v row by row (v[row * vw
// + feature]); s: room for heads * pad4(nk) * pad4(nq); o feature by feature
static __device__ __forceinline__ void mha(const float* __restrict__ q, int qs, const float* __restrict__ k, int ks, const float* __restrict__ v, int vw, int nq, int nk, int heads, float* __restrict__ s, float* __restrict__ o, int os) {
    const int qg = (nq + 3) >> 2, kg = (nk + 3) >> 2, ss = qg;
    // s[h][j][i] = q_i . k_j
    for (int t = tid; t < heads * kg * qg; t += TEAM) {
        const int i = t % qg, u = t / qg, j = u % kg, h = u / kg;
        const float4* __restrict__ qp = (const float4*)(q + h * 32 * qs) + i;
        const float4* __restrict__ kp = (const float4*)(k + h * 32 * ks) + j;
        float4 a0 = f4(0), a1 = a0, a2 = a0, a3 = a0;
#pragma unroll 8
        for (int f = 0; f < 32; f++) {
            const float4 x = qp[f * (qs >> 2)], w = kp[f * (ks >> 2)];
            a0 = fma4(x, w.x, a0); a1 = fma4(x, w.y, a1); a2 = fma4(x, w.z, a2); a3 = fma4(x, w.w, a3);
        }
        float4* p = (float4*)s + (h * kg * 4 + j * 4) * ss + i;
        p[0] = a0; p[ss] = a1; p[2 * ss] = a2; p[3 * ss] = a3;
    }
    sync();
    // softmax over the keys, the row filled up to a multiple of 16 with minus infinity; eight threads share four queries, one per
    // lane of the sum
    {
        float4 (*lane)[8] = LANE, (*lane2)[8] = LANE2;
        const int full = (nk + 15) & ~15, g = tid >> 3, u = tid & 7;
        const float4 sc = f4(bits(HEAD_SCALE)), none = f4(bits(0xff800000u));
        for (int base = 0; base < heads * qg; base += TEAM / 8) {
            const int t = base + g;
            const bool on = t < heads * qg;
            float4* __restrict__ p = (float4*)s + (t / qg) * kg * 4 * ss + t % qg;
            if (on) {
                float4 m = none;
                for (int j = u; j < nk; j += 8) m = max4(mul(p[j * ss], sc), m);
                lane[g][u] = m;
            }
            sync();
            if (on) {
                const float4* l = lane[g];
                const float4 m = max4(max4(max4(l[0], l[1]), max4(l[2], l[3])), max4(max4(l[4], l[5]), max4(l[6], l[7])));
                float4 z = f4(0);
                for (int j = u; j < full; j += 8) {
                    const float4 e = exp8(sub(j < nk ? mul(p[j * ss], sc) : none, m));
                    if (j < nk) p[j * ss] = e;
                    z = add(z, e);
                }
                lane2[g][u] = z;
            }
            sync();
            if (on) {
                const float4 sum = HSUM(lane2[g]);
                for (int j = u; j < nk; j += 8) p[j * ss] = dvd(p[j * ss], sum);
            }
        }
        sync();
    }
    for (int t = tid; t < heads * 8 * qg; t += TEAM) {
        const int i = t % qg, u = t / qg, h = u >> 3;
        const float4* __restrict__ p = (const float4*)s + h * kg * 4 * ss + i;
        const float4* __restrict__ vp = (const float4*)v + u;
        float4 a0 = f4(0), a1 = a0, a2 = a0, a3 = a0;
#pragma unroll 8
        for (int j = 0; j < nk; j++) {
            const float4 x = p[j * ss], w = vp[j * (vw >> 2)];
            a0 = fma4(x, w.x, a0); a1 = fma4(x, w.y, a1); a2 = fma4(x, w.z, a2); a3 = fma4(x, w.w, a3);
        }
        float4* y = (float4*)(o + u * 4 * os) + i;
        const int z = os >> 2;
        y[0] = a0; y[z] = a1; y[2 * z] = a2; y[3 * z] = a3;
    }
    sync();
}
// a pre-norm transformer layer on n rows of x; room: d * 5 * ns + heads * ns * ns + ffn * ns, ns = pad4(n)
template <int ACT, int D> static __device__ __forceinline__ void layer(const Enc& e, int heads, float* x, int n, float* room, Clock& c) {
    const int ns = pad4(n), d = D;
    float *a = room, *qk = a + d * ns, *v = qk + 2 * d * ns, *s = v + d * ns, *f = s + heads * ns * ns;
    norm<D, SET>(e.ln1, x, ns, n, a, ns); c.mark();
    mul<SET>(e.qkv, a, ns, n, qk, ns, 2 * d, v, d); c.mark();
    mha(qk, ns, qk + d * ns, ns, v, d, n, n, heads, s, a, ns); c.mark();
    mul<PLUS>(e.out, a, ns, n, x, ns); c.mark();
    norm<D, SET>(e.ln2, x, ns, n, a, ns); c.mark();
    mul<ACT>(e.f1, a, ns, n, f, ns); c.mark();
    mul<PLUS>(e.f2, f, ns, n, x, ns); c.mark();
}
// the block's input from the host's memory
static __device__ __forceinline__ void fetch(const void* from, void* to, int bytes) {
    const uint4* a = (const uint4*)from; uint4* b = (uint4*)to;
    for (int i = tid; i < (bytes + 15) >> 4; i += TEAM) b[i] = a[i];
    sync();
}
// the reply is written: the host may read it
static __device__ __forceinline__ void finish(volatile u32* flag, u32 ticket) { sync(); if (tid == 0) { __threadfence_system(); *flag = ticket; } }

// ---------------------------------------------------------------------------------------------------------------- economy
struct Economy {
    const float *emb, *temb, *ta, *tb, *tc, *ctemb, *yemb;    // [row][ED]
    Mat fproj[5]; Enc layers[3]; Norm ln; Mat v1, v2, ldyn, q1, q2; Norm qln; Mat xq, xkv, xout; Norm oln; Mat o1, o2;
};
// a request: the head, u16 type and 12 embedding rows (0: none) of n tokens, 7 x u16 of k candidates (card, target, item, type,
// hash, two tokens or 65535), then f32 features: 32 x ns, 92 x ks. The reply: k logits, the value
struct EconomyHead { u32 ticket, n, k, pad; };
#define ECONOMY_IN(n, k) (16 + (((n) * 13 + (k) * 7 + 7) & ~7) * 2 + (32 * pad4(n) + 92 * pad4(k)) * 4)

static __device__ __forceinline__ void economy_block(const Economy& m, const u32* in, float* out, volatile u32* flag, float* ws) {
    Clock clk; clk.start(out + 1024);
    const EconomyHead hd = *(const EconomyHead*)in;
    const int n = hd.n, k = hd.k, ns = pad4(n), ks = pad4(k);
    fetch(in, ws, ECONOMY_IN(n, k)); clk.mark();
    const u16 *tok = (const u16*)(ws + 4), *cand = tok + n * 13;
    const float *f = ws + 4 + ((n * 13 + k * 7 + 7) & ~7) / 2, *dy = f + 32 * ns;
    float *x = ws + ((ECONOMY_IN(n, k) + 63) & ~63) / 4, *h = x + ED * ns, *room = h + ED * ns;
    // token embeddings, then the features through the type's own columns
    for (int t = tid; t < n * (ED / 4); t += TEAM) {
        const int c = t / n, r = t - c * n;
        const u16* id = tok + r * 13;
        float4 e = ((const float4*)m.temb)[id[0] * (ED / 4) + c];
        for (int j = 1; j < 13; j++) if (id[j]) e = add(e, ((const float4*)m.emb)[id[j] * (ED / 4) + c]);
        const Mat& p = m.fproj[id[0]];
        float4 a = f4(0);
#pragma unroll 8
        for (int j = 0; j < 32; j++) a = fma4(((const float4*)p.w)[j * (ED / 4) + c], f[j * ns + r], a);
        e = add(e, add(a, ((const float4*)p.b)[c]));
        x[(c * 4) * ns + r] = e.x; x[(c * 4 + 1) * ns + r] = e.y; x[(c * 4 + 2) * ns + r] = e.z; x[(c * 4 + 3) * ns + r] = e.w;
    }
    sync();
    clk.mark();
    for (int l = 0; l < 3; l++) layer<GELU, ED>(m.layers[l], EH, x, n, room, clk);
    norm<ED, SET>(m.ln, x, ns, n, h, ns);
    // the value: the global token, the mean of the units, their number
    float *vin = room, *vf = vin + (2 * ED + 1) * 4, *vo = vf + 256 * 4;
    for (int c = tid; c < ED; c += TEAM) {
        float a = 0.0f; int u = 0;
        for (int t = 0; t < n; t++) if (tok[t * 13] == 1) { a += h[c * ns + t]; u++; }
        if (u) a /= (float)u;
        vin[c * 4] = h[c * ns]; vin[(ED + c) * 4] = a;
        if (c == 0) vin[2 * ED * 4] = (float)u / 10.0f;
    }
    sync();
    mul<GELU>(m.v1, vin, 4, 1, vf, 4);
    mul<SET>(m.v2, vf, 4, 1, vo, 4);
    if (tid == 0) out[k] = vo[0];
    clk.mark();
    // candidates: the card, the target, the item, the features, the type, the hash; the tokens pointed at; the global token
    float *p = room, *g = p + 4 * ED * ks, *q = g + 2 * ED * ks, *z = q + ED * ks, *kv = z + ED * ks, *vv = kv + ED * ns, *s = vv + ED * ns;
    mul<SET>(m.ldyn, dy, ks, k, z, ks);
    for (int t = tid; t < k * (ED / 4); t += TEAM) {
        const int c = t / k, r = t - c * k;
        const u16* a = cand + r * 7;
        const float4 d4 = make_float4(z[(c * 4) * ks + r], z[(c * 4 + 1) * ks + r], z[(c * 4 + 2) * ks + r], z[(c * 4 + 3) * ks + r]);
#define AT(tab, i) ((const float4*)m.tab)[(i) * (ED / 4) + c]
        const float4 e = add(add(add(add(add(AT(ta, a[0]), AT(tb, a[1])), AT(tc, a[2])), d4), AT(ctemb, a[3])), AT(yemb, a[4]));
        p[(c * 4) * ks + r] = e.x; p[(c * 4 + 1) * ks + r] = e.y; p[(c * 4 + 2) * ks + r] = e.z; p[(c * 4 + 3) * ks + r] = e.w;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            p[(ED + c * 4 + i) * ks + r] = a[5] == 65535 ? 0.0f : h[(c * 4 + i) * ns + a[5]];
            p[(2 * ED + c * 4 + i) * ks + r] = a[6] == 65535 ? 0.0f : h[(c * 4 + i) * ns + a[6]];
            p[(3 * ED + c * 4 + i) * ks + r] = h[(c * 4 + i) * ns];
        }
    }
    sync();
    clk.mark();
    mul<GELU>(m.q1, p, ks, k, g, ks); clk.mark();
    mul<SET>(m.q2, g, ks, k, z, ks);
    norm<ED, SET>(m.qln, z, ks, k, q, ks);
    clk.mark();
    mul<SET>(m.xq, q, ks, k, z, ks);
    mul<SET>(m.xkv, h, ns, n, kv, ns, ED, vv, ED);
    clk.mark();
    mha(z, ks, kv, ns, vv, ED, k, n, EH, s, p, ks); clk.mark();
    mul<PLUS>(m.xout, p, ks, k, q, ks);
    norm<ED, SET>(m.oln, q, ks, k, z, ks);
    mul<GELU>(m.o1, z, ks, k, g, ks);
    mul<SET>(m.o2, g, ks, k, p, ks);
    for (int j = tid; j < k; j += TEAM) out[j] = p[j];
    clk.mark();
    finish(flag, hd.ticket);
}

// -------------------------------------------------------------------------------------------------------------- placement
// One block decodes a whole request as placenet.rs greedy_in does: forward, the best (piece, tile, facing) goes on the board, the
// next forward, until no piece can be placed.
#define PF 195    // features of a piece, of a tile, of the global token
#define TF 46
#define GF 463
struct Place {
    Mat piece[2], tile[2], glob[2]; Enc layers[PL]; Norm norm; Mat head[2], pu, tv, gg, fr, bh, gc; Norm ph_ln; Mat ph2, ph4;
    const float *typ, *demb, *dd;    // [3][PD], [4][8], [4][PH]
};
// a request: this head; per tile * 4 + facing the tiles around it, see AHEAD; a bit each: the free ones; per fielded piece those it
// may take; then f32: the tiles' rows (48 each), the pieces' (196), the global token's (464), the geometry of each
// piece on each tile and facing (8). The reply: the number of steps, tile and facing per slot, the value of each step's choice
struct PlaceHead {
    u32 ticket, sn, nt, pn, prio, pad[3];      // slots, tiles, fielded pieces; bit p: piece p goes first
    signed char at[24]; u8 dir[24], slot[24], spare[24];    // per slot its tile (-1: none) and facing; per fielded piece its slot
    u8 on[128];                                // per tile 1 + the slot that stands on it, 0: none; on[nt] = 0
};
// the tile in front of and behind tile * 4 + facing: by board index (the tokens' counts), on the board only (the place head)
#define AHEAD(x) ((x) & 255)
#define BEHIND(x) ((x) >> 8 & 255)
#define FRONT(x) ((x) >> 16 & 255)
#define BACK(x) ((x) >> 24)
#define PLACE_WORDS(nt, pn, w) (((nt) * 4 + (w) + (pn) * (w) + 3) & ~3)

__shared__ int PICK[24], FIRST[26], ROWS[24], ROWT[128], SPOT[TEAM], NQ, KS, KT;
__shared__ u32 WORD[TEAM];
__shared__ float TOP[25][8], SUM[25][8], LM[25], LZ[25];
__shared__ u8 CAN[24];
__shared__ u64 BEST;

// fdlibm's log as jsmath.rs has it, two roundings in a * b + c, for numbers from 1 on
static __device__ __forceinline__ double log_js(double x) {
    const double hi = 6.93147180369123816490e-01, lo = 1.90821492927058770002e-10;
    int hx = __double2hiint(x), k = (hx >> 20) - 1023;
    hx &= 0xfffff;
    const int i = (hx + 0x95f64) & 0x100000;
    x = __hiloint2double(hx | (i ^ 0x3ff00000), __double2loint(x));
    k += i >> 20;
    const double f = x - 1.0, dk = (double)k;
    if ((0xfffff & (2 + hx)) < 3) {
        if (f == 0.0) return k == 0 ? 0.0 : dk * hi + dk * lo;
        const double r = f * f * (-0.33333333333333333 * f + 0.5);
        return k == 0 ? f - r : dk * hi + -((-dk * lo + r) - f);
    }
    const double s = f / (2.0 + f), z = s * s, w = z * z;
    const double t1 = w * (w * (w * 1.531383769920937332e-01 + 2.222219843214978396e-01) + 3.999999999940941908e-01);
    const double t2 = z * (w * (w * (w * 1.479819860511658591e-01 + 1.818357216161805012e-01) + 2.857142874366239149e-01) + 6.666666666666735130e-01);
    const double r = t2 + t1;
    if (((hx - 0x6147a) | (0x6b851 - hx)) > 0) {
        const double h = 0.5 * f * f;
        return k == 0 ? f - (-s * (h + r) + h) : dk * hi + -((h - (s * (h + r) + dk * lo)) - f);
    }
    return k == 0 ? -s * (f - r) + f : dk * hi + -((s * (f - r) + -(dk * lo)) - f);
}

static __device__ __forceinline__ void place_block(const Place& m, const u32* in, u32* out, volatile u32* flag, float* ws) {
    Clock clk; clk.start((float*)out + 1024);
    const PlaceHead* ih = (const PlaceHead*)in;
    const u32 ticket = ih->ticket, prio = ih->prio;
    const int sn = ih->sn, nt = ih->nt, pn = ih->pn, W = (nt + 7) >> 3, words = PLACE_WORDS(nt, pn, W);
    const int bytes = sizeof(PlaceHead) + 4 * (words + nt * 48 + sn * 196 + 464 + pn * nt * 32);
    fetch(in, ws, bytes);
    PlaceHead& hd = *(PlaceHead*)ws;
    u32 *near = (u32*)(&hd + 1), *open = near + nt * 4, *fit = open + W;
    float *T = (float*)near + words, *P = T + nt * 48, *G = P + sn * 196, *geo = G + 464;
    const int n = 1 + sn + nt, ns = pad4(n);
    // the tokens' embeddings, the encoder's state, its output, the tiles in the place head
    float *x0 = ws + ((bytes + 63) & ~63) / 4, *x = x0 + PD * ns, *h = x + PD * ns, *tv = h + PD * ns, *room = tv + PH * nt;
    // the rows to embed: all at first, then those that changed
    if (tid < sn) ROWS[tid] = tid;
    if (tid < nt) ROWT[tid] = tid;
    if (tid == 0) { KS = sn; KT = nt; }
    int steps = 0;
    for (; steps < pn; steps++) {
        // ---- the pieces to choose from: not on the board, with a free tile they may take; if there are some that go first, those
        if (tid < pn) CAN[tid] = 0;
        sync();
        for (int t = tid; t < pn * W; t += TEAM) { const int p = t / W; if (hd.at[hd.slot[p]] < 0 && (fit[t] & open[t - p * W])) CAN[p] = 1; }
        sync();
        if (tid == 0) {
            bool first = false; int placed = 0, q = 0;
            for (int p = 0; p < pn; p++) { placed += hd.at[hd.slot[p]] >= 0; first |= CAN[p] && (prio >> p & 1); }
            for (int p = 0; p < pn; p++) if (CAN[p] && (!first || (prio >> p & 1))) PICK[q++] = p;
            NQ = q;
            G[GF - 1] = (float)placed / 10.0f;
        }
        sync();
        const int nq = NQ, ks = KS, kt = KT;
        if (nq == 0) break;
        clk.mark();
        // ---- token embeddings
        {
            const int k4 = pad4(ks), t4 = pad4(kt), all = ks + kt + 1;
            float *pi = room, *ph = pi + 196 * k4, *po = ph + PD * k4, *ti = po + PD * k4, *th = ti + 48 * t4, *to = th + PD * t4, *gi = to + PD * t4, *gh = gi + 464 * 4, *go = gh + PD * 4, *tw = go + PD * 4;
            for (int t = tid; t < PF * ks; t += TEAM) { const int f = t / ks, r = t - f * ks; pi[f * k4 + r] = P[ROWS[r] * 196 + f]; }
            for (int t = tid; t < TF * kt; t += TEAM) { const int f = t / kt, r = t - f * kt; ti[f * t4 + r] = T[ROWT[r] * 48 + f]; }
            for (int t = tid; t < GF; t += TEAM) gi[t * 4] = G[t];
            sync();
            int a = part<GELU>(0, m.piece[0], pi, k4, ks, ph, k4);
            a = part<GELU>(a, m.tile[0], ti, t4, kt, th, t4);
            part<GELU>(a, m.glob[0], gi, 4, 1, gh, 4);
            sync();
            a = part<SET>(0, m.piece[1], ph, k4, ks, po, k4);
            a = part<SET>(a, m.tile[1], th, t4, kt, to, t4);
            part<SET>(a, m.glob[1], gh, 4, 1, go, 4);
            sync();
            // the place head reads the tiles before the type is added
            part<SET>(0, m.tv, to, t4, kt, 0, 4, 0, tw, PH);
            for (int t = tid; t < all * PD; t += TEAM) {
                const int f = t / all, r = t - f * all;
                if (r < ks) x0[f * ns + 1 + ROWS[r]] = po[f * k4 + r] + m.typ[PD + f];
                else if (r < ks + kt) x0[f * ns + 1 + sn + ROWT[r - ks]] = to[f * t4 + r - ks] + m.typ[2 * PD + f];
                else x0[f * ns] = go[f * 4] + m.typ[f];
            }
            sync();
            for (int t = tid; t < kt * (PH / 4); t += TEAM) { const int r = t / (PH / 4); ((float4*)tv)[(ROWT[r] - r) * (PH / 4) + t] = ((const float4*)tw)[t]; }
            for (int t = tid; t < PD * ns / 4; t += TEAM) ((float4*)x)[t] = ((const float4*)x0)[t];
            sync();
        }
        clk.mark();
        // ---- encoder
        for (int l = 0; l < PL; l++) layer<RELU, PD>(m.layers[l], PHEADS, x, n, room, clk);
        norm<PD, SET>(m.norm, x, ns, n, h, ns);
        clk.mark();
        // ---- piece head; the pieces, the global token and the slots in the place head; the legal entries
        const int q4 = pad4(nq), s4 = pad4(sn + 1);
        float *hi = room, *hh = hi + 2 * PD * q4, *pl = hh + PD * q4, *pu = pl + 4 * q4, *gc = pu + PH * q4, *fr = gc + PH * 4, *bh = fr + PH * s4;
        u32* ent = (u32*)(bh + PH * s4);
        for (int t = tid; t < 2 * PD * nq; t += TEAM) { const int f = t / nq, r = t - f * nq; hi[f * q4 + r] = f < PD ? h[f * ns + 1 + hd.slot[PICK[r]]] : h[(f - PD) * ns]; }
        for (int t = tid; t < nq * W; t += TEAM) { const int q = t / W, w = t - q * W; const u32 b = fit[PICK[q] * W + w] & open[w]; WORD[t] = b; SPOT[t] = __popc(b); }
        sync();
        int a = part<GELU>(0, m.head[0], hi, q4, nq, hh, q4);
        a = part<SET>(a, m.pu, hi, q4, nq, 0, 4, 0, pu, PH);
        a = part<SET>(a, m.gc, h, ns, 1, 0, 4, 0, gc, PH);
        a = part<SET>(a, m.fr, h, ns, sn + 1, 0, 4, 0, fr, PH);
        part<SET>(a, m.bh, h, ns, sn + 1, 0, 4, 0, bh, PH);
        if (tid == 0) { int e = 0; for (int t = 0; t < nq * W; t++) { if (t % W == 0) FIRST[t / W] = e; const int c = SPOT[t]; SPOT[t] = e; e += c; } FIRST[nq] = e; }
        sync();
        const int ne = FIRST[nq], es = pad4(ne);
        float *z = (float*)ent + es, *y = z + PH * es, *lo = y + PH * es;
        // row 0 is the global token's: there it stands for "no piece", a token of zeros, which leaves the bias
        if (tid < PH) { fr[tid] = 0.0f + m.fr.b[tid]; bh[tid] = 0.0f + m.bh.b[tid]; }
        if (tid < nq * W) { const int w = (tid % W) * 32 - 1, q = (tid / W) << 16; int e = SPOT[tid]; for (u32 b = WORD[tid]; b; b &= b - 1) ent[e++] = q | (w + __ffs(b)); }
        part<SET>(0, m.head[1], hh, q4, nq, pl, q4);
        sync();
        clk.mark();
        // ---- place head: model.forward's sum order ((((pu + tv) + gg) + dd) + (fr + bh)) + gc
        for (int t = tid; t < ne * (PH / 4); t += TEAM) {
            const int i = t / (PH / 4), c = t - i * (PH / 4), q = ent[i] >> 16, td = ent[i] & 65535;
            const int ahead = hd.on[FRONT(near[td])], behind = hd.on[BACK(near[td])];
#define ROW(tab, r) ((const float4*)(tab))[(r) * (PH / 4) + c]
            const float4 *g = (const float4*)geo + (PICK[q] * nt * 4 + td) * 2, g0 = g[0], g1 = g[1];
            float4 v = fma4(ROW(m.gg.w, 0), g0.x, f4(0));
            v = fma4(ROW(m.gg.w, 1), g0.y, v); v = fma4(ROW(m.gg.w, 2), g0.z, v); v = fma4(ROW(m.gg.w, 3), g0.w, v);
            v = fma4(ROW(m.gg.w, 4), g1.x, v); v = fma4(ROW(m.gg.w, 5), g1.y, v); v = fma4(ROW(m.gg.w, 6), g1.z, v);
            v = fma4(ROW(m.gg.w, 7), ahead ? 1.0f : 0.0f, v); v = fma4(ROW(m.gg.w, 8), behind ? 1.0f : 0.0f, v);
            v = add(v, ROW(m.gg.b, 0));
            v = add(add(add(add(ROW(pu, q), ROW(tv, td >> 2)), v), ROW(m.dd, td & 3)), add(ROW(fr, ahead), ROW(bh, behind)));
            v = add(v, ROW(gc, 0));
            float* o = z + c * 4 * es + i;
            o[0] = v.x; o[es] = v.y; o[2 * es] = v.z; o[3 * es] = v.w;
        }
        sync();
        norm<PH, GELU>(m.ph_ln, z, es, ne, z, es);
        mul<GELU>(m.ph2, z, es, ne, y, es);
        mul<SET>(m.ph4, y, es, ne, lo, es);
        clk.mark();
        // ---- nnk.rs log_norm of each piece's entries and (the last group) of the pieces: eight threads, the lanes of the sum
        {
            const int g = tid >> 3, u = tid & 7, c = g < nq ? FIRST[g + 1] - FIRST[g] : g == nq ? nq : 0;
            const float none = bits(0xff800000u), *l = g < nq ? lo + FIRST[g] : pl;
            float b = none, s = 0.0f;
            for (int i = u; i < c; i += 8) b = l[i] > b ? l[i] : b;
            if (c) TOP[g][u] = b;
            if (tid == 0) BEST = 0;
            sync();
            if (c) {
                b = none;
                for (int i = 0; i < 8; i++) b = TOP[g][i] > b ? TOP[g][i] : b;
                for (int i = u; i < ((c + 7) & ~7); i += 8) s += exp8((i < c ? l[i] : none) - b);
                SUM[g][u] = s;
                if (u == 0) LM[g] = b;
            }
            sync();
            if (c && u == 0) { const float* e = SUM[g]; LZ[g] = (float)log_js((double)(((e[0] + e[4]) + (e[2] + e[6])) + ((e[1] + e[5]) + (e[3] + e[7])))); }
            sync();
        }
        // ---- the best entry, the first of equal ones: the largest (value, earliness)
        u64 best = 0;
        for (int i = tid; i < ne; i += TEAM) {
            const int q = ent[i] >> 16;
            const u32 v = __float_as_uint((((pl[q] - LM[nq]) - LZ[nq]) + ((lo[i] - LM[q]) - LZ[q])) + 0.0f);
            const u64 key = (u64)(v >> 31 ? ~v : v | 0x80000000u) << 32 | (0xffffffffu - (u32)i);
            if (key > best) best = key;
        }
        if (best) atomicMax(&BEST, best);
        sync();
        // ---- it goes on the board; the rows that change: the piece, its tile, the tiles in front of and behind it
        {
            const u32 e = ent[0xffffffffu - (u32)BEST], v = (u32)(BEST >> 32);
            const int p = PICK[e >> 16], td = e & 65535, t = td >> 2, s = hd.slot[p], a = AHEAD(near[td]), b = BEHIND(near[td]);
            if (tid == 0) {
                hd.at[s] = t; hd.dir[s] = td & 3; hd.on[t] = 1 + s; open[t >> 3] &= ~(15u << ((t & 7) * 4));
                T[t * 48 + 43] += 1.0f;
                if (a < nt) T[a * 48 + 44] += 1.0f;
                if (b < nt) T[b * 48 + 45] += 1.0f;
                int k = 0;
                ROWS[0] = s; ROWT[k++] = t;
                if (a < nt && a != t) ROWT[k++] = a;
                if (b < nt && b != t && b != a) ROWT[k++] = b;
                KS = 1; KT = k;
                P[s * 196 + 147] = 1.0f;
                out[49 + steps] = v >> 31 ? v & 0x7fffffffu : ~v;
            }
            // row and column as the tile has them, the facing, the geometry
            if (tid < 32) P[s * 196 + 148 + tid] = T[t * 48 + tid];
            if (tid < 8) P[s * 196 + 180 + tid] = m.demb[(td & 3) * 8 + tid];
            if (tid < 7) P[s * 196 + 188 + tid] = geo[(p * nt * 4 + td) * 8 + tid];
        }
        clk.mark();
    }
    sync();
    if (tid < sn) { out[1 + tid] = (u32)(int)hd.at[tid]; out[25 + tid] = hd.dir[tid]; }
    if (tid == 0) out[0] = steps;
    finish(flag, ticket);
}

// block b works on slot slots[b]: its request, its reply, its flag (host memory), its workspace
struct Where { const void* net; u32* in; float* out; u32* flag; float* ws; u64 in_size, out_size, ws_size; u16 slots[LAUNCH]; };
#define ENTRY(name, Net, Out) extern "C" __global__ __launch_bounds__(TEAM) void name(Where w) { \
    const u64 s = w.slots[blockIdx.x]; \
    name##_block(*(const Net*)w.net, (const u32*)((char*)w.in + s * w.in_size), (Out*)((char*)w.out + s * w.out_size), w.flag + s * 16, (float*)((char*)w.ws + s * w.ws_size)); }
ENTRY(economy, Economy, float)
ENTRY(place, Place, u32)
