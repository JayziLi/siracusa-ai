// The parts of the PPO step that are not matrix products (those stay with cuBLAS): packed tokens and candidates, layer norm,
// GELU, attention, the loss, and their gradients, the optimizer. Python side, weights and buffers: fast_update.py.
// Every sum has a fixed order (block partials, fixed point for the embedding tables), so a step gives the same bits every time.
typedef unsigned short u16; typedef unsigned char u8; typedef long long i64;
#define DEV static __device__ __forceinline__
#define R __restrict__
#define KERNEL extern "C" __global__ void
#define tid ((int)threadIdx.x)
#define blk ((int)blockIdx.x)
#define ROWS 32            // rows that a block of a column-summing kernel takes
#define FIX 17592186044416.f   // 2^44
// given by the compiler's options: TP, the most tokens of a decision (a multiple of 32), MOST, its most candidates in 128s
#define TU (TP/32)
#ifndef CH
#define CH (TP <= 64 ? 32 : 16)   // queries that the backward of the attention takes at a time
#endif

DEV float4 operator+(float4 a, float4 b) { return make_float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w); }
DEV float4 operator-(float4 a, float b) { return make_float4(a.x-b, a.y-b, a.z-b, a.w-b); }
DEV float4 operator*(float4 a, float4 b) { return make_float4(a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w); }
DEV float4 operator*(float4 a, float b) { return make_float4(a.x*b, a.y*b, a.z*b, a.w*b); }
DEV float4 mad(float4 a, float4 b, float4 c) { return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)); }
DEV float4 zero4() { return make_float4(0.f, 0.f, 0.f, 0.f); }
DEV float sum4(float4 a) { return (a.x+a.y)+(a.z+a.w); }
DEV float dot4(float4 a, float4 b) { return fmaf(a.x, b.x, a.y*b.y)+fmaf(a.z, b.z, a.w*b.w); }
DEV float4 ld(const float* p, int i) { return ((const float4*)p)[i]; }
DEV void st(float* p, int i, float4 v) { ((float4*)p)[i] = v; }
DEV float wsum(float v) { for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(~0u, v, k); return v; }
DEV float wmax(float v) { for (int k = 16; k; k >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, k)); return v; }
DEV float half(u16 h) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
DEV float symlog(float x) { return copysignf(log1pf(fabsf(x)), x); }

// Where the decisions and the tables of the steps lie (fast_update.IN, the same order). A recorded step reads the addresses
// here, so that it stays good when they move
struct In {
    const u8* TYP; const u16 *EID, *TF; const short* CI; const u16* CD; const float *BI, *REF; float *LPS, *VAL;
    const int *TO, *CO, *ACT; const float *LP, *ADV, *RET;
    const int *IDS, *TOF, *COF, *CNT; const float* HP; float* LOG;
};

// ---- which rows a step takes. A record that does not exist (in a minibatch of fewer than B) has no tokens and no candidates
KERNEL k_index(const In* R in, const int* sp, int B, int N, int C, int* rid, int* toff, int* coff, int* tg, int* cg, int* cr) {
    int s = *sp, r = blk, i = tid;
    const int *tf = in->TOF+s*(B+1), *cf = in->COF+s*(B+1);
    int id = in->IDS[s*B+r], t0 = tf[r], t1 = tf[r+1], c0 = cf[r], c1 = cf[r+1];
    if (!i) { rid[r] = id; toff[r] = t0; coff[r] = c0; if (r == B-1) { toff[B] = t1; coff[B] = c1; } }
    int ta = in->TO[id], ca = in->CO[id];
    for (int k = t0+i; k < t1; k += 128) tg[k] = ta+k-t0;
    for (int k = c0+i; k < c1; k += 128) { cg[k] = ca+k-c0; cr[k] = r; }
    if (r == B-1) {
        for (int k = t1+i; k < N; k += 128) tg[k] = -1;
        for (int k = c1+i; k < C; k += 128) { cg[k] = -1; cr[k] = -1; }
    }
}

// the round's tokens, once: type and embedding rows (the rows in use first)
KERNEL k_prep(const short* TI, const int* off, u8* TYP, u16* EID, int n) {
    int g = blk*256+tid; if (g >= n) return;
    const short* t = TI+g*12; int ty = t[0] < 0 ? 0 : t[0] > 4 ? 4 : t[0], k = 0;
    TYP[g] = ty;
    for (int c = 0; c < 12; c++) { int o = off[ty*12+c], v = t[c]; if (o >= 0 && v > 0) EID[g*12+k++] = o+v; }
    for (; k < 12; k++) EID[g*12+k] = 0;
}

// ---- inputs of the two wide first layers: [type x 32 features | type | 1] and [92 features | kind | Y | 1]
KERNEL k_tokfeat(const In* R in, const int* R tg, int N, float* R S) {
    int e = blk*256+tid; if (e >= N*42) return;
    const u8* R TYP = in->TYP; const u16* R TF = in->TF;
    int c = e%42, g = tg[e/42]; float4 v = zero4();
    if (g >= 0) {
        int ty = TYP[g], k = c-ty*8;
        if (k >= 0 && k < 8) { const u16* h = TF+g*32+k*4; v = make_float4(symlog(half(h[0])), symlog(half(h[1])), symlog(half(h[2])), symlog(half(h[3]))); }
        else if (c == 40) { v.x = ty == 0; v.y = ty == 1; v.z = ty == 2; v.w = ty == 3; }
        else if (c == 41) { v.x = ty == 4; v.y = 1.f; }
    }
    st(S, e, v);
}
KERNEL k_candfeat(const In* R in, const int* R cg, int C, float* R S) {
    int e = blk*256+tid; if (e >= C*44) return;
    const short* R CI = in->CI; const u16* R CD = in->CD;
    int c = e%44, g = cg[e/44]; float4 v = zero4();
    if (g >= 0) {
        if (c < 23) { const u16* h = CD+g*92+c*4; v = make_float4(symlog(half(h[0])), symlog(half(h[1])), symlog(half(h[2])), symlog(half(h[3]))); }
        else {
            int a = c*4, x = 92+CI[g*7], y = 108+CI[g*7+4];
            v = make_float4(a == x || a == y || a == 172, a+1 == x || a+1 == y, a+2 == x || a+2 == y, a+3 == x || a+3 == y);
        }
    }
    st(S, e, v);
}
KERNEL k_embadd(const In* R in, const int* R tg, const float* R E, float* R x, int N) {
    int e = blk*256+tid; if (e >= N*32) return;
    const u16* R EID = in->EID;
    int g = tg[e>>5]; if (g < 0) return;
    float4 v = ld(x, e);
    for (int j = 0; j < 12; j++) { int id = EID[g*12+j]; if (!id) break; v = v+ld(E, id*32+(e&31)); }
    st(x, e, v);
}
// cumulated biases of the residual stream: the stream itself is kept without them, each norm adds its own sum
KERNEL k_cb(const float* P, const int* at, int n, float* cb) {
    float s = 0; cb[tid] = 0;
    for (int j = 0; j < n; j++) { s += P[at[j]+tid]; cb[(j+1)*128+tid] = s; }
}

// ---- layer norm, a warp a row
KERNEL k_lnf(const float* R x, const float* R add, const float* R g, const float* R b, float* R y, float* R n, float* R rs) {
    int row = blk*4+(tid>>5), c = tid&31;
    float4 v = ld(x, row*32+c)+ld(add, c);
    v = v-wsum(sum4(v))*(1/128.f);
    float r = rsqrtf(wsum(dot4(v, v))*(1/128.f)+1e-5f);
    v = v*r;
    st(n, row*32+c, v); st(y, row*32+c, mad(v, ld(g, c), ld(b, c)));
    if (!c) rs[row] = r;
}
// g: gradient of y. out = up + gradient of x. Column sums into the block's row of part: gain, bias, out (a bias added before the norm); -1: not wanted
KERNEL k_lnb(const float* R g, const float* R n, const float* R rs, const float* R gam, const float* up, float* out, float* R part, int pw, int og, int ob, int oo) {
    static __shared__ float4 sh[8][3][32];
    int w = tid>>5, c = tid&31;
    float4 G = ld(gam, c), a = zero4(), b = a, o = a;
    for (int i = w; i < ROWS; i += 8) {
        int row = blk*ROWS+i, e = row*32+c;
        float4 y = ld(g, e), m = ld(n, e), z = y*G;
        a = mad(y, m, a); b = b+y;
        float mean = wsum(sum4(z))*(1/128.f), d = wsum(dot4(z, m))*(1/128.f);
        z = mad(m, make_float4(-d, -d, -d, -d), z-mean)*rs[row];
        if (up) z = z+ld(up, e);
        st(out, e, z); o = o+z;
    }
    sh[w][0][c] = a; sh[w][1][c] = b; sh[w][2][c] = o;
    __syncthreads();
    if (tid < 96) {
        int at = tid < 32 ? og : tid < 64 ? ob : oo;
        if (at >= 0) { float4 s = sh[0][tid>>5][c]; for (int k = 1; k < 8; k++) s = s+sh[k][tid>>5][c]; st(part+blk*pw+at, c, s); }
    }
}

// ---- GELU and its derivative; with a term of the record for the candidates' first layer
DEV float gelu(float x, float& d, int approx) {
    if (approx) { float t = tanhf(1.1283791670955126f*0.70710678118654752f*(x+0.044715f*x*x*x)); d = 0; return 0.5f*x*(1.f+t); }
    float c = normcdff(x); d = fmaf(x, 0.3989422804014327f*expf(-0.5f*x*x), c); return x*c;
}
DEV float4 gelu4(float4 x, float4& d, int approx) { return make_float4(gelu(x.x, d.x, approx), gelu(x.y, d.y, approx), gelu(x.z, d.z, approx), gelu(x.w, d.w, approx)); }
KERNEL k_gelu(float* R z, const float* R b, const float* R rec, const int* R cr, float* R d, int rows, int w4, const int* R tanh) {
    int e = blk*256+tid; if (e >= rows*w4) return;
    int row = e/w4, c = e-row*w4, approx = tanh ? *tanh : 0; float4 v = ld(z, e)+ld(b, c), q;
    if (rec) { int r = cr[row]; if (r >= 0) v = v+ld(rec, r*w4+c); }
    v = gelu4(v, q, approx);
    st(z, e, v); if (d) st(d, e, q);
}
KERNEL k_gelub(float* R g, const float* R d, float* R part, int pw, int ob) {      // 512 wide, 1024 threads
    static __shared__ float4 sh[8][128];
    int w = tid>>7, c = tid&127; float4 a = zero4();
    for (int i = w; i < ROWS; i += 8) { int e = (blk*ROWS+i)*128+c; float4 v = ld(g, e)*ld(d, e); st(g, e, v); a = a+v; }
    sh[w][c] = a;
    __syncthreads();
    if (tid < 128) { float4 s = sh[0][c]; for (int k = 1; k < 8; k++) s = s+sh[k][c]; st(part+blk*pw+ob, c, s); }
}
KERNEL k_zb(float* R g, const float* R d, const int* R coff, float* R GS, float* R part, int pw, int ob, int B, int C) {   // 256 wide, a block a record
    static __shared__ float4 sh[4][64];
    int w = tid>>6, c = tid&63, c0 = coff[blk], n = coff[blk+1]-c0; float4 a = zero4();
    for (int i = w; i < n; i += 4) { int e = (c0+i)*64+c; float4 v = ld(g, e)*ld(d, e); st(g, e, v); a = a+v; }
    sh[w][c] = a;
    __syncthreads();
    if (!w) { float4 s = (sh[0][c]+sh[1][c])+(sh[2][c]+sh[3][c]); st(GS, blk*64+c, s); st(part+blk*pw+ob, c, s); }
    if (blk == B-1) for (int i = coff[B]+w; i < C; i += 4) st(g, i*64+c, zero4());
}

// ---- attention of a record's queries (tokens or candidates) to its tokens; a block a record and head, a warp a query
#define SCALE 0.17677669529663688f
KERNEL k_attf(const float* R q, int qs, const float* R bq, const float* R kv, int ks, const float* R bk, const int* R qoff, const int* R toff,
              float* R A, float* R o, int B, int Nq) {
    extern __shared__ float sh[];
    int r = blk>>2, h = blk&3, t0 = toff[r], T = toff[r+1]-t0, q0 = qoff[r], M = qoff[r+1]-q0;
    float4 *K = (float4*)sh, *V = K+TP*8; float* as = (float*)(V+TP*8);
    const float4 *gk = (const float4*)kv+h*8, *bk4 = (const float4*)bk+h*8;
    for (int i = tid; i < T*8; i += 256) {
        int at = (t0+(i>>3))*(ks>>2)+(i&7);
        K[(i&7)*TP+(i>>3)] = gk[at]+bk4[i&7]; V[i] = gk[at+32]+bk4[32+(i&7)];       // a warp reads 32 neighbouring tokens of K, 32 components of V
    }
    __syncthreads();
    int w = tid>>5, l = tid&31; float* a = as+w*TP;
    for (int m = w; m < M; m += 8) {
        float4 qv[8]; const float4* gq = (const float4*)q+(q0+m)*(qs>>2)+h*8;
        for (int k = 0; k < 8; k++) qv[k] = gq[k]+ld(bq, h*8+k);
        float s[TU], mx = -1e30f;
        for (int u = 0; u < TU; u++) {
            int j = l+32*u; s[u] = -1e30f;
            if (j < T) { float4 x = qv[0]*K[j]; for (int k = 1; k < 8; k++) x = mad(qv[k], K[k*TP+j], x); s[u] = sum4(x)*SCALE; }
            mx = fmaxf(mx, s[u]);
        }
        mx = wmax(mx);
        for (int u = 0; u < TU; u++) s[u] = l+32*u < T ? expf(s[u]-mx) : 0.f;
        float z = 0; for (int u = 0; u < TU; u++) z += s[u];
        z = 1.f/wsum(z);
        for (int u = 0; u < TU; u++) { s[u] *= z; a[l+32*u] = s[u]; if (A) A[((q0+m)*4+h)*TP+l+32*u] = s[u]; }
        __syncwarp();
        float x = 0; const float* v = (const float*)V+l;
        for (int j = 0; j < T; j++) x = fmaf(a[j], v[j*32], x);
        o[(q0+m)*128+h*32+l] = x;
        __syncwarp();
    }
    if (r == B-1) for (int i = qoff[B]*32+tid; i < Nq*32; i += 256) if ((i&31) >> 3 == h) st(o, i, zero4());
}
// its gradient, CH queries at a time
KERNEL k_attb(const float* R go, const float* R q, int qs, const float* R bq, const float* R kv, int ks, const float* R bk, const int* R qoff, const int* R toff,
              const float* R A, float* R gq, float* R gkv, float* R part, int pw, int oq, int ok, int B, int Nq, int N) {
    extern __shared__ float sh[];
    int r = blk>>2, h = blk&3, t0 = toff[r], T = toff[r+1]-t0, q0 = qoff[r], M = qoff[r+1]-q0;
    float4 *K = (float4*)sh, *V = K+TP*8, *Q = V+TP*8, *G = Q+CH*8; float *as = (float*)(G+CH*8), *gs = as+CH*TP, *su = gs+CH*TP;     // su: 8 warps x 3 x 32
    const float4 *gk = (const float4*)kv+h*8, *bk4 = (const float4*)bk+h*8;
    for (int i = tid; i < T*8; i += 256) {
        int at = (t0+(i>>3))*(ks>>2)+(i&7);
        K[i] = gk[at]+bk4[i&7]; V[(i&7)*TP+(i>>3)] = gk[at+32]+bk4[32+(i&7)];
    }
    int w = tid>>5, l = tid&31; float sq = 0, sk = 0, sv = 0, dk[TP/8], dv[TP/8];
    for (int i = 0; i < TP/8; i++) dk[i] = dv[i] = 0;
    for (int c = 0; c < M; c += CH) {
        int n = M-c < CH ? M-c : CH, qc = q0+c;
        __syncthreads();
        for (int i = tid; i < n*8; i += 256) { Q[i] = ld(q, (qc+(i>>3))*(qs>>2)+h*8+(i&7))+ld(bq, h*8+(i&7)); G[i] = ld(go, (qc+(i>>3))*32+h*8+(i&7)); }
        __syncthreads();
        for (int m = w; m < n; m += 8) {             // through the softmax, then to the query
            float4 gv[8]; for (int k = 0; k < 8; k++) gv[k] = G[m*8+k];
            float a[TU], g[TU], e = 0;
            for (int u = 0; u < TU; u++) {
                int j = l+32*u; a[u] = g[u] = 0;
                if (j < T) { a[u] = A[((qc+m)*4+h)*TP+j]; float4 x = gv[0]*V[j]; for (int k = 1; k < 8; k++) x = mad(gv[k], V[k*TP+j], x); g[u] = sum4(x); }
                e = fmaf(a[u], g[u], e);
            }
            e = wsum(e);
            for (int u = 0; u < TU; u++) { int j = l+32*u; if (j < T) { as[m*TP+j] = a[u]; gs[m*TP+j] = a[u]*(g[u]-e)*SCALE; } }
            __syncwarp();
            float x = 0; const float *k = (const float*)K+l, *s = gs+m*TP;
            for (int j = 0; j < T; j++) x = fmaf(s[j], k[j*32], x);
            gq[(qc+m)*qs+h*32+l] = x; sq += x;
            __syncwarp();
        }
        __syncthreads();
        const float *qq = (const float*)Q+l, *gg = (const float*)G+l;
        for (int m = 0; m < n; m++) {                // to the keys and values: tokens w, w+8, ...
            float x = qq[m*32], y = gg[m*32]; const float *s = gs+m*TP+w, *a = as+m*TP+w;
#pragma unroll
            for (int i = 0; i < TP/8; i++) if (w+8*i < T) { dk[i] = fmaf(s[8*i], x, dk[i]); dv[i] = fmaf(a[8*i], y, dv[i]); }
        }
    }
#pragma unroll
    for (int i = 0; i < TP/8; i++) { int j = w+8*i; if (j < T) { float* d = gkv+(t0+j)*ks+h*32+l; d[0] = dk[i]; d[128] = dv[i]; sk += dk[i]; sv += dv[i]; } }
    su[w*96+l] = sq; su[w*96+32+l] = sk; su[w*96+64+l] = sv;
    __syncthreads();
    if (tid < 96) {
        float s = 0; for (int k = 0; k < 8; k++) s += su[k*96+tid];
        part[r*pw+(tid < 32 ? oq : tid < 64 ? ok : ok+128)+h*32+l] = s;
    }
    if (r == B-1) {                                  // rows that do not exist
        int qw = qs>>2, kw = ks>>2;
        for (int i = qoff[B]*8+tid; i < Nq*8; i += 256) st(gq, (i>>3)*qw+h*8+(i&7), zero4());
        for (int i = toff[B]*8+tid; i < N*8; i += 256) { int at = (i>>3)*kw+h*8+(i&7); st(gkv, at, zero4()); st(gkv, at+32, zero4()); }
    }
}
// ---- value head's input: the global token, the mean of the pieces, their number
KERNEL k_vin(const In* R in, const int* R toff, const int* R tg, const float* R h, float* R vin) {
    const u8* R TYP = in->TYP;
    int t0 = toff[blk], T = toff[blk+1]-t0, n = 0; float4 s = zero4();
    for (int t = 0; t < T; t++) if (TYP[tg[t0+t]] == 1) { n++; s = s+ld(h, (t0+t)*32+tid); }
    float* o = vin+blk*264;
    st(o, tid, T ? ld(h, t0*32+tid) : zero4()); st(o, 32+tid, s*(1.f/(n ? n : 1)));
    if (!tid) { st(o, 64, make_float4(n/10.f, 0, 0, 0)); st(o, 65, zero4()); }
}
// candidates: own embedding plus the projected pieces and item, and the two tokens they point to
KERNEL k_cand(const In* R in, const int* R cg, const int* R cr, const int* R toff, const float* R q0, const float* R LT, int ob, int oi, const float* R h, float* R z, int C) {
    int e = blk*256+tid; if (e >= C*96) return;
    const short* R CI = in->CI;
    int row = e/96, c = e-row*96, g = cg[row]; float4 v = zero4();
    if (g >= 0) {
        const short* x = CI+g*7;
        if (c < 32) {
            v = ld(q0, row*32+c);
            if (x[1] > 0) v = v+ld(LT, x[1]*32+c);
            if (x[2] > 0) v = v+ld(LT, (ob+x[2])*32+c);
            if (x[3] > 0) v = v+ld(LT, (oi+x[3])*32+c);
        } else { int p = x[c < 64 ? 5 : 6]; if (p >= 0) v = ld(h, (toff[cr[row]]+p)*32+(c&31)); }
    }
    st(z, e, v);
}
// gradient of the token outputs from the candidates' pointers, the global token's uses and the value head. A block a record and quarter of the width
KERNEL k_candb(const In* R in, const int* R coff, const int* R cg, const int* R toff, const int* R tg, const float* R gz, const float* R gh0, const float* R gvin, float* R gh, int B, int N) {
    extern __shared__ float sh[];
    const u8* R TYP = in->TYP; const short* R CI = in->CI;
    int r = blk>>2, q = blk&3, w = tid>>5, l = tid&31, d = q*32+l, c0 = coff[r], M = coff[r+1]-c0, t0 = toff[r], T = toff[r+1]-t0;
    float* s = sh+w*TP*32+l;
    for (int t = 0; t < T; t++) s[t*32] = 0;
    for (int i = w; i < M; i += 4) {
        const short* x = CI+cg[c0+i]*7; const float* g = gz+(c0+i)*384+d;
        if (x[5] >= 0) s[x[5]*32] += g[128];
        if (x[6] >= 0) s[x[6]*32] += g[256];
    }
    int n = 0; for (int t = 0; t < T; t++) n += TYP[tg[t0+t]] == 1;
    float u = gvin[r*264+128+d]*(1.f/(n ? n : 1));
    __syncthreads();
    for (int t = w; t < T; t += 4) {
        const float* a = sh+t*32+l; int k = TP*32;
        float v = (a[0]+a[k])+(a[2*k]+a[3*k]);
        if (!t) v += gh0[r*128+d]+gvin[r*264+d];
        if (TYP[tg[t0+t]] == 1) v += u;
        gh[(t0+t)*128+d] = v;
    }
    if (r == B-1) for (int t = toff[B]+w; t < N; t += 4) gh[t*128+d] = 0;
}

// ---- gradients of the embedding tables: many rows into few, in fixed point (the order of the additions does not matter then)
DEV void fx(i64* p, float v) { atomicAdd((unsigned long long*)p, (unsigned long long)llrintf(v*FIX)); }
KERNEL k_fxcand(const In* R in, const int* R cg, const float* R gz, i64* F, int ob, int oi, int C) {
    int e = blk*256+tid; if (e >= C*128) return;
    const short* R CI = in->CI;
    int row = e>>7, d = e&127, g = cg[row]; if (g < 0) return;
    const short* x = CI+g*7; float v = gz[row*384+d];
    if (x[1] > 0) fx(F+x[1]*128+d, v);
    if (x[2] > 0) fx(F+(ob+x[2])*128+d, v);
    if (x[3] > 0) fx(F+(oi+x[3])*128+d, v);
}
KERNEL k_fxtok(const In* R in, const int* R tg, const float* R gx, i64* F, int N) {
    int e = blk*256+tid; if (e >= N*128) return;
    const u16* R EID = in->EID;
    int d = e&127, g = tg[e>>7]; if (g < 0) return;
    float v = gx[e];
    for (int j = 0; j < 12; j++) { int id = EID[g*12+j]; if (!id) break; fx(F+id*128+d, v); }
}
KERNEL k_fxout(i64* R F, float* R o, int n) { int e = blk*256+tid; if (e < n) { o[e] = (float)((double)F[e]*(1./17592186044416.)); F[e] = 0; } }

// ---- last layer of a head: GELU, then one number a row (V float4 a thread: width 128 V)
template <int V> DEV void outf(const float* R z, const float* R b, const float* R w, const float* R b2, float* R act, float* R d, float* R out, int approx) {
    int row = blk*4+(tid>>5), c = tid&31; float s = 0;
    for (int k = 0; k < V; k++) {
        int e = row*32*V+c+32*k; float4 q, v = gelu4(ld(z, e)+ld(b, c+32*k), q, approx);
        if (act) { st(act, e, v); st(d, e, q); }
        s += dot4(v, ld(w, c+32*k));
    }
    s = wsum(s); if (!c) out[row] = s+b2[0];
}
KERNEL k_outf1(const float* z, const float* b, const float* w, const float* b2, float* act, float* d, float* out) { outf<1>(z, b, w, b2, act, d, out, 0); }
KERNEL k_outf2(const float* z, const float* b, const float* w, const float* b2, float* act, float* d, float* out) { outf<2>(z, b, w, b2, act, d, out, 0); }
template <int V> DEV void outb(const float* R gl, const float* R w, const float* R act, const float* R d, float* R go, float* R part, int pw, int ow, int ob, int ob2) {
    static __shared__ float4 sh[8][2*V][32]; static __shared__ float sb[8];
    int g = tid>>5, c = tid&31; float4 a[V], b[V]; float s = 0;
    for (int k = 0; k < V; k++) a[k] = b[k] = zero4();
    for (int i = g; i < ROWS; i += 8) {
        int row = blk*ROWS+i; float x = gl[row]; s += x;
        for (int k = 0; k < V; k++) { int e = row*32*V+c+32*k; float4 v = ld(w, c+32*k)*ld(d, e)*x; st(go, e, v); b[k] = b[k]+v; a[k] = a[k]+ld(act, e)*x; }
    }
    for (int k = 0; k < V; k++) { sh[g][k][c] = a[k]; sh[g][V+k][c] = b[k]; }
    if (!c) sb[g] = s;
    __syncthreads();
    if (tid < 64*V) { int k = tid>>5; float4 x = sh[0][k][c]; for (int j = 1; j < 8; j++) x = x+sh[j][k][c]; st(part+blk*pw+(k < V ? ow : ob), c+32*(k%V), x); }
    if (!tid) { float x = 0; for (int j = 0; j < 8; j++) x += sb[j]; part[blk*pw+ob2] = x; }
}
KERNEL k_outb1(const float* gl, const float* w, const float* act, const float* d, float* go, float* part, int pw, int ow, int ob, int ob2) { outb<1>(gl, w, act, d, go, part, pw, ow, ob, ob2); }
KERNEL k_outb2(const float* gl, const float* w, const float* act, const float* d, float* go, float* part, int pw, int ow, int ob, int ob2) { outb<2>(gl, w, act, d, go, part, pw, ow, ob, ob2); }

// ---- a record's loss (online.step) and its gradient; 128 threads, a candidate a thread
DEV float bsum(float v, float* s) { v = wsum(v); if (!(tid&31)) s[tid>>5] = v; __syncthreads(); v = (s[0]+s[1])+(s[2]+s[3]); __syncthreads(); return v; }
DEV float bmax(float v, float* s) { v = wmax(v); if (!(tid&31)) s[tid>>5] = v; __syncthreads(); v = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])); __syncthreads(); return v; }
#define EACH(i) for (int i = tid; i < M; i += 128)
KERNEL k_eval(const In* R in, const int* R rid, const int* R coff, const int* R cg, const float* R lg, const float* R v, const float* R cf) {
    static __shared__ float sb[4];
    int c0 = coff[blk], M = coff[blk+1]-c0; if (!M) return;
    const float* R BI = in->BI; float* R LPS = in->LPS;
    if (!tid) in->VAL[rid[blk]] = v[blk];
    float it = 1.f/cf[0], s[MOST], mx = -1e30f, z = 0;
    EACH(i) { s[i>>7] = (lg[c0+i]+BI[cg[c0+i]])*it; mx = fmaxf(mx, s[i>>7]); }
    mx = bmax(mx, sb);
    EACH(i) z += expf(s[i>>7]-mx);
    z = logf(bsum(z, sb));
    EACH(i) LPS[cg[c0+i]] = s[i>>7]-mx-z;
}
KERNEL k_loss(const In* R in, const int* R rid, const int* R coff, const int* R cg, const int* R sp, const float* R lg, const float* R v,
              const float* R cf /* temperature, 1 - and 1 + the clip, weights of value, KL, entropy, largest gradient, 1/spread of the squared value error or 0: smooth L1 */,
              float* R gl, float* R gv, float* R lr, int B, int C) {
    static __shared__ float sb[4];
    const float *R BI = in->BI, *R REF = in->REF;
    int r = blk, c0 = coff[r], M = coff[r+1]-c0, id = rid[r]; float it = 1.f/cf[0], w = 1.f/in->CNT[*sp];
    if (M) {
        float s[MOST], f[MOST], p[MOST], mx = -1e30f, z = 0, kl = 0, en = 0, la = 0, gs = 0;
        EACH(i) { int k = i>>7; s[k] = (lg[c0+i]+BI[cg[c0+i]])*it; f[k] = REF[cg[c0+i]]; mx = fmaxf(mx, s[k]); }
        mx = bmax(mx, sb);
        EACH(i) z += expf(s[i>>7]-mx);
        z = logf(bsum(z, sb));
        int a = in->ACT[id];
        EACH(i) { int k = i>>7; s[k] = s[k]-mx-z; p[k] = expf(s[k]); kl = fmaf(p[k], s[k]-f[k], kl); en = fmaf(p[k], s[k], en); if (i == a) la = s[k]; }
        kl = bsum(kl, sb); en = bsum(en, sb); la = bsum(la, sb);
        float diff = la-in->LP[id], ratio = expf(diff), adv = in->ADV[id], cl = fminf(fmaxf(ratio, cf[1]), cf[2]), x = ratio*adv, y = cl*adv;
        float gx = x < y ? 1.f : x == y ? .5f : 0.f, gy = (y < x ? 1.f : x == y ? .5f : 0.f)*(ratio >= cf[1] && ratio <= cf[2]), gd = -adv*(gx+gy)*ratio;
        EACH(i) { int k = i>>7; f[k] = p[k]*(cf[4]*(s[k]-f[k]+1.f)+cf[5]*(s[k]+1.f))+(i == a ? gd : 0.f); gs += f[k]; }
        gs = bsum(gs, sb);
        EACH(i) { int k = i>>7; gl[c0+i] = (f[k]-p[k]*gs)*it*w; }
        if (!tid) {
            float e = v[r]-in->RET[id], vl;
            if (cf[7] > 0) { e *= cf[7]; gv[r] = cf[3]*w*2.f*e*cf[7]; vl = e*e; }
            else { float ae = fabsf(e); gv[r] = cf[3]*w*(ae < 1.f ? e : copysignf(1.f, e)); vl = ae < 1.f ? .5f*e*e : ae-.5f; }
            float* o = lr+r*8; o[0] = -fminf(x, y)*w; o[1] = vl*w; o[2] = cf[4] != 0 ? kl*w : 0.f; o[3] = -en*w; o[4] = (ratio-1.f-diff)*w; o[5] = fabsf(diff); o[6] = 0; o[7] = ratio < cf[1] || ratio > cf[2] ? w : 0.f;
        }
    } else if (!tid) { gv[r] = 0; for (int k = 0; k < 8; k++) lr[r*8+k] = 0; }
    if (r == B-1) for (int i = coff[B]+tid; i < C; i += 128) gl[i] = 0;
}

// ---- gradient norm (as clip_grad_norm_), AdamW (as torch's foreach one), the step's log and the step counter
KERNEL k_norm(const float* R g, int n, double* R o) {
    static __shared__ double sh[8];
    int e = blk*4096+tid*16; double s = 0;
    for (int k = 0; k < 4; k++) if (e+k*4 < n) { float4 v = ld(g, (e>>2)+k); s += (double)v.x*v.x+(double)v.y*v.y+(double)v.z*v.z+(double)v.w*v.w; }
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    if (!(tid&31)) sh[tid>>5] = s;
    __syncthreads();
    if (!tid) { s = 0; for (int k = 0; k < 8; k++) s += sh[k]; o[blk] = s; }
}
KERNEL k_total(const In* R in, const double* R o, int n, const float* R lr, int B, const float* R cf, const int* R sp, float* R coef) {
    static __shared__ double sh[8]; static __shared__ float sl[8][8];
    double s = 0; for (int i = tid; i < n; i += 256) s += o[i];
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    float l[8] = {0, 0, 0, 0, 0, 0, 0, 0};                     // a column a number of the log: 5 is a maximum, the others are sums
    for (int r = tid; r < B; r += 256) for (int k = 0; k < 8; k++) l[k] = k != 5 ? l[k]+lr[r*8+k] : fmaxf(l[k], lr[r*8+k]);
    for (int k = 0; k < 8; k++) l[k] = k != 5 ? wsum(l[k]) : wmax(l[k]);
    if (!(tid&31)) { sh[tid>>5] = s; for (int k = 0; k < 8; k++) sl[tid>>5][k] = l[k]; }
    __syncthreads();
    if (!tid) {
        s = 0; for (int k = 0; k < 8; k++) s += sh[k];
        float norm = (float)sqrt(s), c = cf[6]/(norm+1e-6f); coef[0] = c < 1.f ? c : norm == norm ? 1.f : norm;
        float* L = in->LOG+sp[0]*8;
        for (int k = 0; k < 8; k++) { float x = sl[0][k]; for (int j = 1; j < 8; j++) x = k != 5 ? x+sl[j][k] : fmaxf(x, sl[j][k]); L[k] = k == 6 ? norm : x; }
    }
}
KERNEL k_adam(const In* R in, float* R p, float* R m, float* R v, const float* R g, int n, const float* R coef, const int* R sp) {
    int e = blk*256+tid; if (e >= n) return;
    const float* R h = in->HP+sp[0]*8;                           // rate/(1-b1^t), root of 1-b2^t, what the decay leaves, 1-b1, 1-b2, eps
    float x = g[e]*coef[0], b2 = h[4];
    float a = m[e]; a = a+h[3]*(x-a); m[e] = a;
    float b = v[e]*(1.f-b2); b = b+b2*x*x; v[e] = b;
    p[e] = p[e]*h[2]-h[0]*(a/(sqrtf(b)/h[1]+h[5]));
}
KERNEL k_next(int* s) { s[0]++; }
