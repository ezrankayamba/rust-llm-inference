// CUDA port of metal.metal: matvec over GGUF-encoded weights plus the per-layer ops.
// Compiled at runtime with NVRTC. One warp computes one matvec output row, or one row of a
// matmul for a tile of TILE tokens; each lane takes one weight of every 32.
// No #include: NVRTC's builtin headers vary by toolkit version, so f16 is decoded by hand.

typedef unsigned char uchar;
typedef unsigned int uint;
typedef unsigned long long ulong;

#define ROWS_PER_BLOCK 4
#define TILE 32

#define NEG_INF __uint_as_float(0xff800000u)

// Programmatic dependent launch (compute capability 9.0+, compiled with RLI_PDL): a kernel may
// be launched while the one before it finishes, so every kernel waits here for the one before
// it to complete and its writes to be visible before doing anything else.
// Letting the next kernel launch early as well (`griddepcontrol.launch_dependents` here) made
// decode slower: Qwen4 2.5%, Qwen3-0.6B 30%.
#if defined(RLI_PDL) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define PDL_WAIT()
#endif

// Little-endian IEEE half at p (any alignment) to f32.
__device__ inline float h_bits(uint b) {
    uint sign = (b & 0x8000u) << 16, e = (b >> 10) & 31, m = b & 1023;
    if (e == 0) {
        float f = (float)m * 5.9604645e-8f;  // subnormal: m * 2^-24
        return sign ? -f : f;
    }
    uint bits = e == 31 ? (sign | 0x7f800000u | (m << 13)) : (sign | ((e + 112) << 23) | (m << 13));
    return __uint_as_float(bits);
}

__device__ inline float h(const uchar* p) {
    return h_bits((uint)p[0] | ((uint)p[1] << 8));
}

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// Weight l (0..32) of chunk c (32 weights) of the row at r, per weight type. A warp calls these
// with l = its lane, so its 32 loads of a weight's bytes or of x are next to each other.
__device__ inline float wt_f32(const uchar* r, uint c, uint l) {
    return ((const float*)r)[c * 32 + l];
}

__device__ inline float wt_f16(const uchar* r, uint c, uint l) {
    return h(r + (c * 32 + l) * 2);
}

// A bf16 is the upper half of an f32.
__device__ inline float wt_bf16(const uchar* r, uint c, uint l) {
    return __uint_as_float((uint)((const unsigned short*)r)[c * 32 + l] << 16);
}

__device__ inline float wt_q4_0(const uchar* r, uint c, uint l) {
    const uchar* b = r + c * 18;
    uchar q = b[2 + (l & 15)];
    return h(b) * (float)((int)(l < 16 ? (q & 15) : (q >> 4)) - 8);
}

__device__ inline float wt_q5_0(const uchar* r, uint c, uint l) {
    const uchar* b = r + c * 22;
    uint qh = (uint)b[2] | ((uint)b[3] << 8) | ((uint)b[4] << 16) | ((uint)b[5] << 24);
    uchar q = b[6 + (l & 15)];
    uint v = (l < 16 ? (q & 15) : (q >> 4)) | (((qh >> l) & 1) << 4);
    return h(b) * (float)((int)v - 16);
}

__device__ inline float wt_q8_0(const uchar* r, uint c, uint l) {
    const uchar* b = r + c * 34;
    return h(b) * (float)((const signed char*)b)[2 + l];
}

__device__ inline void scale_min_k4(uint j, const uchar* q, float* sc, float* m) {
    if (j < 4) {
        *sc = (float)(q[j] & 63);
        *m = (float)(q[j + 4] & 63);
    } else {
        *sc = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ inline float wt_q4_k(const uchar* r, uint c, uint l) {
    uint sub = c % 8;
    const uchar* b = r + (c / 8) * 144;
    float sc, m;
    scale_min_k4(sub, b + 4, &sc, &m);
    uchar q = b[16 + 32 * (sub / 2) + l];
    uint v = (sub & 1) ? (q >> 4) : (q & 15);
    return h(b) * sc * (float)v - h(b + 2) * m;
}

__device__ inline float wt_q5_k(const uchar* r, uint c, uint l) {
    uint sub = c % 8;
    const uchar* b = r + (c / 8) * 176;
    float sc, m;
    scale_min_k4(sub, b + 4, &sc, &m);
    uchar q = b[48 + 32 * (sub / 2) + l];
    uint v = ((sub & 1) ? (q >> 4) : (q & 15)) + (((b[16 + l] >> sub) & 1) << 4);
    return h(b) * sc * (float)v - h(b + 2) * m;
}

__device__ inline float wt_q6_k(const uchar* r, uint c, uint l) {
    uint j = c % 8, n = j / 4, k = j % 4;
    const uchar* b = r + (c / 8) * 210;
    uchar ql = b[64 * n + 32 * (k % 2) + l];
    uchar qh = b[128 + 32 * n + l];
    float sc = (float)((const signed char*)b)[192 + 8 * n + 2 * k + l / 16];
    uint lo = k < 2 ? (ql & 15) : (ql >> 4);
    int q = (int)(lo | (((qh >> (2 * k)) & 3) << 4)) - 32;
    return h(b + 208) * sc * (float)q;
}

// NVFP4: 64 weights a block, a UE4M3 scale byte per 16, then 32 bytes of E2M1 codes; a
// sub-block's weights 0..8 are the low nibbles of its 8 bytes, 8..16 the high ones. The codes
// decode doubled (whole numbers) and the scale halved, as in ggml. The tensor's own scale is
// the kernels' `scale`, applied to their results.
__device__ inline float fp4(uint q) {
    // E2M1 doubled: exponent e and mantissa bit m give m (e = 0) or (2 + m) << (e - 1).
    uint e = (q >> 1) & 3, m = q & 1;
    float v = (float)(e == 0 ? m : (2 + m) << (e - 1));
    return q & 8 ? -v : v;
}

__device__ inline float ue4m3(uint x) {
    uint e = (x >> 3) & 15, m = x & 7;
    if (x == 0 || x == 0x7f) return 0.0f;
    return e == 0 ? (float)m * (1.0f / 1024.0f) : __uint_as_float(((e + 119) << 23) | (m << 20));
}

__device__ inline float wt_nvfp4(const uchar* r, uint c, uint l) {
    uint sub = 2 * (c % 2) + l / 16, j = l % 16;
    const uchar* b = r + (c / 2) * 36;
    uchar q = b[4 + 8 * sub + j % 8];
    return ue4m3(b[sub]) * fp4(j < 8 ? q & 15 : q >> 4);
}

// y = W x, one grid row (y) per matrix of a stack: row e uses the matrix ids[e] * id_stride
// bytes after w_off, x at (e / x_div) * x_stride and y at e * y_stride. A plain matvec is one
// row with ids[0] = 0. MoE layers run every token's chosen experts as rows: x_div experts read
// one token's x.
#define MATVEC(NAME, WT)                                                                       \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const float* x, ulong x_off,      \
                                float* y, ulong y_off, uint rows, uint cols, uint row_bytes,   \
                                const uint* ids, ulong id_stride, uint x_stride,               \
                                uint x_div, uint y_stride, float scale) { PDL_WAIT();          \
    /* A block of 128 threads takes 4 rows, a warp each. One of 256 takes a single row, its */ \
    /* 8 warps every 8th step of it: a small matrix (a MoE router) is all memory latency,   */ \
    /* and that leaves each warp fewer rounds of reads.                                     */ \
    __shared__ float red[8];                                                                   \
    uint warp = threadIdx.x / 32, lane = threadIdx.x % 32;                                     \
    bool wide = blockDim.x > ROWS_PER_BLOCK * 32;                                              \
    uint row = wide ? blockIdx.x : blockIdx.x * ROWS_PER_BLOCK + warp;                         \
    uint c0 = wide ? warp : 0, step = wide ? 8 : 1, steps = cols / 32;                         \
    if (row >= rows) return;                                                                   \
    uint e = blockIdx.y;                                                                       \
    const uchar* r = w + w_off + (ulong)ids[e] * id_stride + (ulong)row * row_bytes;           \
    const float* xs = x + x_off + (ulong)(e / x_div) * x_stride + lane;                        \
    float acc = 0;                                                                             \
    /* 8 steps' reads are issued before the first is used: used at once, each makes the   */   \
    /* warp wait out the memory latency.                                                   */   \
    for (uint c = c0; c < steps; c += 8 * step) {                                              \
        float wv[8], xv[8];                                                                    \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < 8; j++) {                                                         \
            uint cj = min(c + j * step, steps - 1);                                            \
            wv[j] = WT(r, cj, lane);                                                           \
            xv[j] = xs[cj * 32];                                                               \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < 8; j++)                                                           \
            if (c + j * step < steps) acc += wv[j] * xv[j];                                    \
    }                                                                                          \
    acc = warp_sum(acc);                                                                       \
    if (wide) {                                                                                \
        if (lane == 0) red[warp] = acc;                                                        \
        __syncthreads();                                                                       \
        acc = 0;                                                                               \
        for (uint i = 0; i < 8; i++) acc += red[i];                                            \
        if (warp) return;                                                                      \
    }                                                                                          \
    if (lane == 0) y[y_off + (ulong)e * y_stride + row] = acc * scale;                         \
}

// The tensor-core compile (RLI_MMA, see MATMUL_MMA) builds only its own kernels.
#ifndef RLI_MMA
MATVEC(matvec_f32, wt_f32)
MATVEC(matvec_f16, wt_f16)
MATVEC(matvec_bf16, wt_bf16)
#endif

// Two bytes at p (even address) as a little-endian u16.
__device__ inline uint u16(const uchar* p) {
    return *(const unsigned short*)p;
}

// The quantized matvecs take 256 weights per step (a K-quant super-block, or 8 blocks of 32):
// a lane's share of the dot product of the weights at b with their 256 values of x. Each lane
// decodes 8 weights from a few bytes and their scales once, where the wt_* functions above
// decode the scales for every weight.
__device__ inline float sb_q4_0(const uchar* b, const float* x, uint lane) {
    uint blk = lane / 4, i = 4 * (lane % 4);
    b += 18 * blk;
    const uchar* q = b + 2 + i;
    const float* x0 = x + 32 * blk + i;
    float s = 0;
    for (uint k = 0; k < 4; k++)
        s += (float)((int)(q[k] & 15) - 8) * x0[k] + (float)((int)(q[k] >> 4) - 8) * x0[k + 16];
    return h(b) * s;
}

__device__ inline float sb_q5_0(const uchar* b, const float* x, uint lane) {
    uint blk = lane / 4, i = 4 * (lane % 4);
    b += 22 * blk;
    uint qh = (uint)b[2] | ((uint)b[3] << 8) | ((uint)b[4] << 16) | ((uint)b[5] << 24);
    const uchar* q = b + 6 + i;
    const float* x0 = x + 32 * blk + i;
    float s = 0;
    for (uint k = 0; k < 4; k++) {
        int lo = (int)((q[k] & 15) | (((qh >> (i + k)) & 1) << 4)) - 16;
        int hi = (int)((q[k] >> 4) | (((qh >> (i + k + 16)) & 1) << 4)) - 16;
        s += (float)lo * x0[k] + (float)hi * x0[k + 16];
    }
    return h(b) * s;
}

__device__ inline float sb_q8_0(const uchar* b, const float* x, uint lane) {
    uint blk = lane / 4, i = 8 * (lane % 4);
    b += 34 * blk;
    const signed char* q = (const signed char*)b + 2 + i;
    const float* xs = x + 32 * blk + i;
    float s = 0;
    for (uint k = 0; k < 8; k++) s += (float)q[k] * xs[k];
    return h(b) * s;
}

__device__ inline float sb_q4_k(const uchar* b, const float* x, uint lane) {
    uint p = lane / 8, i = 4 * (lane % 8);  // nibble pair p: sub-blocks 2p (low) and 2p + 1
    float sc0, m0, sc1, m1;
    scale_min_k4(2 * p, b + 4, &sc0, &m0);
    scale_min_k4(2 * p + 1, b + 4, &sc1, &m1);
    const uchar* q = b + 16 + 4 * lane;
    const float* x0 = x + 64 * p + i;
    const float* x1 = x0 + 32;
    float s0 = 0, s1 = 0, t0 = 0, t1 = 0;
    for (uint k = 0; k < 4; k++) {
        s0 += (float)(q[k] & 15) * x0[k];
        s1 += (float)(q[k] >> 4) * x1[k];
        t0 += x0[k];
        t1 += x1[k];
    }
    return h(b) * (sc0 * s0 + sc1 * s1) - h(b + 2) * (m0 * t0 + m1 * t1);
}

__device__ inline float sb_q5_k(const uchar* b, const float* x, uint lane) {
    uint p = lane / 8, i = 4 * (lane % 8);
    float sc0, m0, sc1, m1;
    scale_min_k4(2 * p, b + 4, &sc0, &m0);
    scale_min_k4(2 * p + 1, b + 4, &sc1, &m1);
    const uchar* qh = b + 16 + i;
    const uchar* q = b + 48 + 4 * lane;
    const float* x0 = x + 64 * p + i;
    const float* x1 = x0 + 32;
    float s0 = 0, s1 = 0, t0 = 0, t1 = 0;
    for (uint k = 0; k < 4; k++) {
        s0 += (float)((q[k] & 15) | (((qh[k] >> (2 * p)) & 1) << 4)) * x0[k];
        s1 += (float)((q[k] >> 4) | (((qh[k] >> (2 * p + 1)) & 1) << 4)) * x1[k];
        t0 += x0[k];
        t1 += x1[k];
    }
    return h(b) * (sc0 * s0 + sc1 * s1) - h(b + 2) * (m0 * t0 + m1 * t1);
}

__device__ inline float sb_q6_k(const uchar* b, const float* x, uint lane) {
    uint n = lane / 16, j = 2 * (lane % 16);  // half n, positions j and j + 1 of its 32
    uint ql0 = u16(b + 64 * n + j), ql1 = u16(b + 64 * n + 32 + j), qh = u16(b + 128 + 32 * n + j);
    const signed char* sc = (const signed char*)b + 192 + 8 * n + j / 16;
    const float* xs = x + 128 * n + j;
    float s = 0;
    for (uint k = 0; k < 4; k++) {  // quarter k of the half: 32 weights
        uint ql = k % 2 ? ql1 : ql0, sh = k < 2 ? 0 : 4;
        int q0 = (int)(((ql >> sh) & 15) | (((qh >> (2 * k)) & 3) << 4)) - 32;
        int q1 = (int)(((ql >> (8 + sh)) & 15) | (((qh >> (8 + 2 * k)) & 3) << 4)) - 32;
        s += (float)sc[2 * k] * ((float)q0 * xs[32 * k] + (float)q1 * xs[32 * k + 1]);
    }
    return h(b + 208) * s;
}

// 256 weights are 4 NVFP4 blocks: a lane takes half a sub-block, 8 weights from 4 bytes (their
// low nibbles are weights i..i+4 and the high ones i+8..i+12 of the sub-block).
__device__ inline float sb_nvfp4(const uchar* b, const float* x, uint lane) {
    uint sub = lane / 2, i = 4 * (lane % 2);  // sub-block 0..16 of the 256 weights
    const uchar* blk = b + 36 * (sub / 4);
    const uchar* q = blk + 4 + 8 * (sub % 4) + i;
    const float* x0 = x + 16 * sub + i;
    float s = 0;
    for (uint k = 0; k < 4; k++) s += fp4(q[k] & 15) * x0[k] + fp4(q[k] >> 4) * x0[k + 8];
    return ue4m3(blk[sub % 4]) * s;
}

// SB_BYTES is the size of 256 weights. Columns past the last whole 256 (a 32-weight format
// can have some) go one weight per lane, as in MATVEC. A block of 256 threads takes one row,
// as in MATVEC: a matrix of few rows (Qwen4's 260 x 8192 stream mixing) in blocks of 4 left
// most multiprocessors idle.
#define MATVEC_SB(NAME, SB, SB_BYTES, WT)                                                      \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const float* x, ulong x_off,      \
                                float* y, ulong y_off, uint rows, uint cols, uint row_bytes,   \
                                const uint* ids, ulong id_stride, uint x_stride,               \
                                uint x_div, uint y_stride, float scale) { PDL_WAIT();          \
    __shared__ float red[8];                                                                   \
    uint warp = threadIdx.x / 32, lane = threadIdx.x % 32;                                     \
    bool wide = blockDim.x > ROWS_PER_BLOCK * 32;                                              \
    uint row = wide ? blockIdx.x : blockIdx.x * ROWS_PER_BLOCK + warp;                         \
    uint c0 = wide ? warp : 0, step = wide ? 8 : 1;                                            \
    if (row >= rows) return;                                                                   \
    uint e = blockIdx.y;                                                                       \
    const uchar* r = w + w_off + (ulong)ids[e] * id_stride + (ulong)row * row_bytes;           \
    const float* xs = x + x_off + (ulong)(e / x_div) * x_stride;                               \
    float acc = 0;                                                                             \
    for (uint c = c0; c < cols / 256; c += step)                                               \
        acc += SB(r + c * SB_BYTES, xs + c * 256, lane);                                       \
    for (uint c = cols / 256 * 8 + c0; c < cols / 32; c += step)                               \
        acc += WT(r, c, lane) * xs[c * 32 + lane];                                             \
    acc = warp_sum(acc);                                                                       \
    if (wide) {                                                                                \
        if (lane == 0) red[warp] = acc;                                                        \
        __syncthreads();                                                                       \
        acc = 0;                                                                               \
        for (uint i = 0; i < 8; i++) acc += red[i];                                            \
        if (warp) return;                                                                      \
    }                                                                                          \
    if (lane == 0) y[y_off + (ulong)e * y_stride + row] = acc * scale;                         \
}

#ifndef RLI_MMA
MATVEC_SB(matvec_q4_0, sb_q4_0, 8 * 18, wt_q4_0)
MATVEC_SB(matvec_q5_0, sb_q5_0, 8 * 22, wt_q5_0)
MATVEC_SB(matvec_q8_0, sb_q8_0, 8 * 34, wt_q8_0)
MATVEC_SB(matvec_q4_k, sb_q4_k, 144, wt_q4_k)
MATVEC_SB(matvec_q5_k, sb_q5_k, 176, wt_q5_k)
MATVEC_SB(matvec_q6_k, sb_q6_k, 210, wt_q6_k)
MATVEC_SB(matvec_nvfp4, sb_nvfp4, 4 * 36, wt_nvfp4)
#endif

// Y = X W^T for n_tok tokens: x is n_tok rows of cols, y is n_tok rows of `rows`. Grid: x over
// groups of ROWS_PER_BLOCK weight rows, y over tiles of TILE tokens. A warp decodes each weight
// of its row once and multiplies it into every token of its tile. A tile's tokens past the last
// one repeat it and are not written, which keeps the loops' bounds constant.
#define MATMUL(NAME, WT)                                                                       \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const float* x, ulong x_off,      \
                                float* y, ulong y_off, uint rows, uint cols, uint row_bytes,   \
                                uint n_tok, float scale) { PDL_WAIT();                         \
    uint row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;                                 \
    uint lane = threadIdx.x % 32;                                                              \
    uint t0 = blockIdx.y * TILE;                                                               \
    if (row >= rows) return;                                                                   \
    uint last = n_tok - 1 - t0;                                                                \
    const uchar* r = w + w_off + (ulong)row * row_bytes;                                       \
    const float* xt[TILE];                                                                     \
    float acc[TILE];                                                                           \
    for (uint t = 0; t < TILE; t++) {                                                          \
        xt[t] = x + x_off + (ulong)(t0 + (t < last ? t : last)) * cols + lane;                 \
        acc[t] = 0;                                                                            \
    }                                                                                          \
    for (uint c = 0; c < cols / 32; c++) {                                                     \
        float wv = WT(r, c, lane);                                                             \
        for (uint t = 0; t < TILE; t++) acc[t] += wv * xt[t][c * 32];                          \
    }                                                                                          \
    for (uint t = 0; t < TILE; t++) {                                                          \
        float a = warp_sum(acc[t]);                                                            \
        if (lane == 0 && t <= last) y[y_off + (ulong)(t0 + t) * rows + row] = a * scale;       \
    }                                                                                          \
}

#ifndef RLI_MMA
MATMUL(matmul_f32, wt_f32)
MATMUL(matmul_f16, wt_f16)
MATMUL(matmul_bf16, wt_bf16)
MATMUL(matmul_q4_0, wt_q4_0)
MATMUL(matmul_q5_0, wt_q5_0)
MATMUL(matmul_q8_0, wt_q8_0)
MATMUL(matmul_q4_k, wt_q4_k)
MATMUL(matmul_q5_k, wt_q5_k)
MATMUL(matmul_q6_k, wt_q6_k)
MATMUL(matmul_nvfp4, wt_nvfp4)
#endif

// ---- f16 GEMM for long prompts: weights dequantized to f16 once per matmul ----
//
// The int8 tensor-core matmul spends most of its time scaling each 32-column product by its
// two block scales. Weights and activations as f16 need none of that: a matmul over 64 tokens
// or more dequantizes its matrix into scratch (`dequant_*`) and multiplies it by the
// activations (`to_f16`) on f16 tensor cores (`gemm_f16`, in the tensor-core compile).

__device__ inline unsigned short f2h(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

#ifndef RLI_MMA
extern "C" __global__ void to_f16(const float* x, ulong x_off, unsigned short* out, uint n) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2h(x[x_off + i]);
}

// to_f16, and zeros in up to three results of the matmuls that will add into them (n0, n1
// and n2 values; 0 for none): a launch instead of four.
extern "C" __global__ void to_f16_zero(const float* x, ulong x_off, unsigned short* out, uint n,
                                       float* z0, ulong o0, uint n0, float* z1, ulong o1, uint n1,
                                       float* z2, ulong o2, uint n2) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2h(x[x_off + i]);
    if (i < n0) z0[o0 + i] = 0;
    if (i < n1) z1[o1 + i] = 0;
    if (i < n2) z2[o2 + i] = 0;
}

// A warp per 32 weights of a row.
#define DEQUANT(NAME, WT)                                                                      \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, unsigned short* out, uint rows, uint cols, \
                                uint row_bytes, float scale) { PDL_WAIT();                     \
    uint lane = threadIdx.x % 32;                                                              \
    ulong chunk = (ulong)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;                    \
    uint row = (uint)(chunk / (cols / 32)), c = (uint)(chunk % (cols / 32));                   \
    if (row >= rows) return;                                                                   \
    float v = WT(w + w_off + (ulong)row * row_bytes, c, lane);                                 \
    out[(ulong)row * cols + c * 32 + lane] = f2h(v * scale);                                   \
}

DEQUANT(dequant_f32, wt_f32)
DEQUANT(dequant_f16, wt_f16)
DEQUANT(dequant_bf16, wt_bf16)
DEQUANT(dequant_q4_0, wt_q4_0)
DEQUANT(dequant_q5_0, wt_q5_0)
DEQUANT(dequant_q8_0, wt_q8_0)
DEQUANT(dequant_q5_k, wt_q5_k)
DEQUANT(dequant_nvfp4, wt_nvfp4)
#endif

// ---- Int8 matmul: activations quantized to int8, 4 products per dp4a ----
//
// Y = X W^T for n_tok tokens over activations quantized by quant_x. A block of 8 warps takes 32
// weight rows (a lane each) and MQ_T tokens (MQ_T / 8 per warp). Per 256 columns it copies that
// tile to shared memory, the weights decoded to int8 with a scale and an offset per 16 values,
// then every thread multiplies its row into its warp's tokens. Weights are stored transposed
// with a pad (word * MQ_PAD + row) so a warp's 32 rows read 32 different banks.
#define MQ_T 64
#define MQ_TPW (MQ_T / 8)
#define MQ_PAD 33

// c plus the dot product of the four int8 in a with those in b: one instruction on compute
// capability 6.1 and up, which this file is compiled for. No headers are included here, so the
// intrinsic is spelled out; a host build of this file supplies its own.
#ifndef RLI_HOST_BUILD
__device__ inline int dp4a(int a, int b, int c) {
    int r;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
#endif

// Four bytes at p (even address) as a little-endian u32.
__device__ inline uint u32e(const uchar* p) {
    return u16(p) | (u16(p + 2) << 16);
}

// The 32 values a warp holds, one per lane, as block `blk` of quantized activations:
// q = round(v / d) with d = max|v| / 127, as int8 in xq; d in xd; and d * (the sum of q) for
// each half of the block in xs, which the weight formats with an offset need. The kernels
// that produce a matvec's input call it on their way out, which saves `quant_x`'s launch.
__device__ inline void quant_block(float v, ulong blk, signed char* xq, float* xd, float* xs) {
    uint lane = threadIdx.x % 32;
    float mx = warp_max(fabsf(v));
    float inv = mx > 0 ? 127.0f / mx : 0.0f;
    int q = (int)rintf(v * inv);
    xq[blk * 32 + lane] = (signed char)q;
    float lo = warp_sum(lane < 16 ? (float)q : 0.0f), hi = warp_sum(lane < 16 ? 0.0f : (float)q);
    if (lane == 0) {
        float d = mx / 127.0f;
        xd[blk] = d;
        xs[2 * blk] = d * lo;
        xs[2 * blk + 1] = d * hi;
    }
}

// One 32-value block of one token per warp.
extern "C" __global__ void quant_x(const float* x, ulong x_off, signed char* xq, float* xd,
                                   float* xs, uint n_blocks) { PDL_WAIT();
    uint blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (blk >= n_blocks) return;
    quant_block(x[x_off + (ulong)blk * 32 + threadIdx.x % 32], blk, xq, xd, xs);
}

// Tile loaders: a lane's share of the 256 weights at b, for tile row r. They fill wq (64 words
// of 4 int8), and per 16 weights ws and wm, so that weight = ws * q - wm.
__device__ inline void mq_load_q4_k(const uchar* b, uint lane, uint r, uint* wq, float* ws,
                                    float* wm) {
    uint q = u32e(b + 16 + 4 * lane);  // low nibbles: sub-block 2p; high: 2p + 1
    uint p = lane / 8, i = lane % 8;
    wq[(16 * p + i) * MQ_PAD + r] = q & 0x0F0F0F0Fu;
    wq[(16 * p + 8 + i) * MQ_PAD + r] = (q >> 4) & 0x0F0F0F0Fu;
    if (lane < 16) {
        float sc, m;
        scale_min_k4(lane / 2, b + 4, &sc, &m);
        ws[lane * MQ_PAD + r] = h(b) * sc;
        wm[lane * MQ_PAD + r] = h(b + 2) * m;
    }
}

__device__ inline void mq_load_q6_k(const uchar* b, uint lane, uint r, uint* wq, float* ws,
                                    float* wm) {
    uint k = lane / 8, l = 4 * (lane % 8);  // quarter k of a half, values l..l + 3 of its 32
    for (uint n = 0; n < 2; n++) {
        uint ql = u32e(b + 64 * n + 32 * (k % 2) + l), qh = u32e(b + 128 + 32 * n + l);
        uint v = ((ql >> (k < 2 ? 0 : 4)) & 0x0F0F0F0Fu) | (((qh >> (2 * k)) & 0x03030303u) << 4);
        // Each byte is 0..63; subtract 32 from each without borrowing across bytes.
        wq[(32 * n + lane) * MQ_PAD + r] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    }
    if (lane < 16) {
        ws[lane * MQ_PAD + r] = h(b + 208) * (float)((const signed char*)b)[192 + lane];
        wm[lane * MQ_PAD + r] = 0;
    }
}

#define MATMUL_Q(NAME, LOAD, SB_BYTES)                                                         \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const uint* xq, const float* xd,  \
                                const float* xs, float* y, ulong y_off, uint rows, uint cols,  \
                                uint row_bytes, uint n_tok) { PDL_WAIT();                      \
    __shared__ uint wq[64 * MQ_PAD];                                                           \
    __shared__ float ws[16 * MQ_PAD];                                                          \
    __shared__ float wm[16 * MQ_PAD];                                                          \
    __shared__ uint tq[MQ_T * 64];                                                             \
    __shared__ float td[MQ_T * 8];                                                             \
    __shared__ float ts[MQ_T * 16];                                                            \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint row0 = blockIdx.x * 32, t0 = blockIdx.y * MQ_T;                                       \
    uint last = n_tok - 1 - t0;                                                                \
    float acc[MQ_TPW];                                                                         \
    for (uint j = 0; j < MQ_TPW; j++) acc[j] = 0;                                              \
    for (uint k = 0; k < cols / 256; k++) {                                                    \
        for (uint r = warp; r < 32; r += 8) {                                                  \
            uint row = row0 + r < rows ? row0 + r : rows - 1;                                  \
            LOAD(w + w_off + (ulong)row * row_bytes + (ulong)k * SB_BYTES, lane, r, wq, ws, wm); \
        }                                                                                      \
        for (uint t = warp; t < MQ_T; t += 8) {                                                \
            ulong tok = t0 + (t < last ? t : last);                                            \
            const uint* src = xq + tok * (cols / 4) + k * 64;                                  \
            tq[t * 64 + lane] = src[lane];                                                     \
            tq[t * 64 + 32 + lane] = src[32 + lane];                                           \
            if (lane < 8) td[t * 8 + lane] = xd[tok * (cols / 32) + k * 8 + lane];             \
            if (lane < 16) ts[t * 16 + lane] = xs[tok * (cols / 16) + k * 16 + lane];          \
        }                                                                                      \
        __syncthreads();                                                                       \
        if (warp * MQ_TPW <= last) {                                                           \
            for (uint g = 0; g < 16; g++) {                                                    \
                const uint* wg = wq + 4 * g * MQ_PAD + lane;                                   \
                int w0 = wg[0], w1 = wg[MQ_PAD], w2 = wg[2 * MQ_PAD], w3 = wg[3 * MQ_PAD];     \
                float sc = ws[g * MQ_PAD + lane], mn = wm[g * MQ_PAD + lane];                  \
                for (uint j = 0; j < MQ_TPW; j++) {                                            \
                    uint t = warp * MQ_TPW + j;                                                \
                    const int* xw = (const int*)tq + t * 64 + 4 * g;                           \
                    int si = dp4a(w0, xw[0], 0);                                             \
                    si = dp4a(w1, xw[1], si);                                                \
                    si = dp4a(w2, xw[2], si);                                                \
                    si = dp4a(w3, xw[3], si);                                                \
                    acc[j] += sc * td[t * 8 + g / 2] * (float)si - mn * ts[t * 16 + g];        \
                }                                                                              \
            }                                                                                  \
        }                                                                                      \
        __syncthreads();                                                                       \
    }                                                                                          \
    for (uint j = 0; j < MQ_TPW; j++) {                                                        \
        uint t = warp * MQ_TPW + j;                                                            \
        if (t <= last && row0 + lane < rows) y[y_off + (ulong)(t0 + t) * rows + row0 + lane] = acc[j]; \
    }                                                                                          \
}

#ifndef RLI_MMA
MATMUL_Q(mmq_q4_k, mq_load_q4_k, 144)
MATMUL_Q(mmq_q6_k, mq_load_q6_k, 210)
#endif

// The n (token, expert) pairs of a chunk grouped by expert: perm lists the pairs expert by
// expert, and expert e's are perm[start[e]] up to perm[start[e + 1]]. One block.
extern "C" __global__ void moe_group(const uint* ids, uint* perm, uint* start, uint n,
                                     uint n_expert) { PDL_WAIT();
    __shared__ uint cnt[2049];
    uint t = threadIdx.x;
    for (uint e = t; e <= n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (uint i = t; i < n; i += blockDim.x) atomicAdd(&cnt[ids[i] + 1], 1u);
    __syncthreads();
    if (t == 0)
        for (uint e = 1; e <= n_expert; e++) cnt[e] += cnt[e - 1];
    __syncthreads();
    for (uint e = t; e <= n_expert; e += blockDim.x) start[e] = cnt[e];
    __syncthreads();
    for (uint i = t; i < n; i += blockDim.x) perm[atomicAdd(&cnt[ids[i]], 1u)] = i;
}

// MATMUL_Q for stacked experts over the pairs moe_group listed: block (x, e) takes 32 rows of
// expert e (matrices `stride` bytes apart) and multiplies them into every pair that chose e,
// MQI_T at a time, so an expert's weights are decoded once per chunk and not once per pair.
// Pair p reads activation row p / x_div and writes row p of y. An expert has few pairs, so
// they are dealt out to the warps in turn: 16 pairs are two per warp, not two warps' worth.
#ifndef MQI_T
#define MQI_T 64
#endif
#define MQI_TPW (MQI_T / 8)
#define MATMUL_Q_ID(NAME, LOAD, SB_BYTES)                                                      \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, ulong stride, const uint* perm,   \
                                const uint* start, const uint* xq, const float* xd,            \
                                const float* xs, uint x_div, float* y, ulong y_off, uint rows, \
                                uint cols, uint row_bytes) { PDL_WAIT();                       \
    __shared__ uint wq[64 * MQ_PAD];                                                           \
    __shared__ float ws[16 * MQ_PAD];                                                          \
    __shared__ float wm[16 * MQ_PAD];                                                          \
    __shared__ uint tq[MQI_T * 64];                                                             \
    __shared__ float td[MQI_T * 8];                                                             \
    __shared__ float ts[MQI_T * 16];                                                            \
    __shared__ uint pr[MQI_T];                                                                 \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint row0 = blockIdx.x * 32, p1 = start[blockIdx.y + 1];                                   \
    w += w_off + blockIdx.y * stride;                                                          \
    for (uint p0 = start[blockIdx.y]; p0 < p1; p0 += MQI_T) {                                  \
        uint last = (p1 - p0 < MQI_T ? p1 - p0 : MQI_T) - 1;                                    \
        if (threadIdx.x <= last) pr[threadIdx.x] = perm[p0 + threadIdx.x];                     \
        __syncthreads();                                                                       \
        float acc[MQI_TPW];                                                                    \
        for (uint j = 0; j < MQI_TPW; j++) acc[j] = 0;                                         \
        for (uint k = 0; k < cols / 256; k++) {                                                \
            for (uint r = warp; r < 32; r += 8) {                                              \
                uint row = row0 + r < rows ? row0 + r : rows - 1;                              \
                LOAD(w + (ulong)row * row_bytes + (ulong)k * SB_BYTES, lane, r, wq, ws, wm);   \
            }                                                                                  \
            for (uint t = warp; t <= last; t += 8) {                                           \
                ulong tok = pr[t] / x_div;                                                     \
                const uint* src = xq + tok * (cols / 4) + k * 64;                              \
                tq[t * 64 + lane] = src[lane];                                                 \
                tq[t * 64 + 32 + lane] = src[32 + lane];                                       \
                if (lane < 8) td[t * 8 + lane] = xd[tok * (cols / 32) + k * 8 + lane];         \
                if (lane < 16) ts[t * 16 + lane] = xs[tok * (cols / 16) + k * 16 + lane];      \
            }                                                                                  \
            __syncthreads();                                                                   \
            if (warp <= last) {                                                                \
                for (uint g = 0; g < 16; g++) {                                                \
                    const uint* wg = wq + 4 * g * MQ_PAD + lane;                               \
                    int w0 = wg[0], w1 = wg[MQ_PAD], w2 = wg[2 * MQ_PAD], w3 = wg[3 * MQ_PAD]; \
                    float sc = ws[g * MQ_PAD + lane], mn = wm[g * MQ_PAD + lane];              \
                    for (uint j = 0; j < MQI_TPW; j++) {                                       \
                        uint t = j * 8 + warp;                                                 \
                        if (t > last) break;                                                   \
                        const int* xw = (const int*)tq + t * 64 + 4 * g;                       \
                        int si = dp4a(w0, xw[0], 0);                                           \
                        si = dp4a(w1, xw[1], si);                                              \
                        si = dp4a(w2, xw[2], si);                                              \
                        si = dp4a(w3, xw[3], si);                                              \
                        acc[j] += sc * td[t * 8 + g / 2] * (float)si - mn * ts[t * 16 + g];    \
                    }                                                                          \
                }                                                                              \
            }                                                                                  \
            __syncthreads();                                                                   \
        }                                                                                      \
        for (uint j = 0; j < MQI_TPW; j++) {                                                   \
            uint t = j * 8 + warp;                                                             \
            if (t <= last && row0 + lane < rows) y[y_off + (ulong)pr[t] * rows + row0 + lane] = acc[j]; \
        }                                                                                      \
        __syncthreads();                                                                       \
    }                                                                                          \
}

#ifndef RLI_MMA
MATMUL_Q_ID(mmq_q4_k_id, mq_load_q4_k, 144)
MATMUL_Q_ID(mmq_q6_k_id, mq_load_q6_k, 210)
#endif

// ---- Int8 matvec: one token (or one matrix of a stack per grid row) over quant_x's output ----
//
// A warp takes one weight row, several super-blocks a step, and each lane a whole sub-block:
// it decodes that sub-block's scale, chains its weights through dp4a into one integer and
// converts once. `left` is the number of super-blocks left in the row.

// 4 weights of quarter k of a half Q6_K super-block, from their low nibbles (in ql, already
// the right 4 bytes) and high bit pairs, as int8.
__device__ inline uint word_q6_k(uint ql, uint qh, uint k) {
    uint v = ((ql >> (k < 2 ? 0 : 4)) & 0x0F0F0F0Fu) | (((qh >> (2 * k)) & 0x03030303u) << 4);
    // Each byte is 0..63; subtract 32 from each without borrowing across bytes.
    return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

// 16 bytes at a 16-byte boundary, as one read.
struct __attribute__((aligned(16))) U128 {
    uint v[4];
};

// Q4_K, 4 super-blocks a step, in four 16-byte reads a lane (the row must lie at a multiple of
// 16 bytes): the super-block's scales, 16 bytes of nibbles and the 16 activations under each
// half of them. Lane 8u + j of super-block u decodes sub-block j's scale; its 16 bytes are
// weights 16 (j % 2).. of sub-blocks j & ~1 (low nibbles) and j | 1 (high), so it also needs
// the scale its neighbour decoded.
__device__ inline float mvq_q4_k_step(const uchar* r, const int* xq, const float* xd,
                                      const float* xs, uint left, uint lane) {
    uint u = lane / 8, j = lane % 8, hf = j % 2, l = j % 4;
    float f = 0, mins = 0;
    int s0 = 0, s1 = 0;
    if (u < left) {
        const uchar* b = r + u * 144;
        U128 hd = *(const U128*)b;
        U128 q = *(const U128*)(b + 16 + 16 * j);
        U128 x0 = *(const U128*)(xq + 64 * u + 16 * (j / 2) + 4 * hf);
        U128 x1 = *(const U128*)(xq + 64 * u + 16 * (j / 2) + 8 + 4 * hf);
        _Pragma("unroll")
        for (uint k = 0; k < 4; k++) {
            s0 = dp4a(q.v[k] & 0x0F0F0F0Fu, x0.v[k], s0);
            s1 = dp4a((q.v[k] >> 4) & 0x0F0F0F0Fu, x1.v[k], s1);
        }
        // Scale bytes l, 4 + l and 8 + l of the 12 that follow d and dmin.
        uint b0 = (hd.v[1] >> 8 * l) & 255, b1 = (hd.v[2] >> 8 * l) & 255;
        uint b2 = (hd.v[3] >> 8 * l) & 255;
        uint sc = j < 4 ? b0 & 63 : (b2 & 15) | ((b0 >> 6) << 4);
        uint mn = j < 4 ? b1 & 63 : (b2 >> 4) | ((b1 >> 6) << 4);
        f = h_bits(hd.v[0] & 0xFFFF) * (float)sc * xd[8 * u + j];
        mins = h_bits(hd.v[0] >> 16) * (float)mn * (xs[16 * u + 2 * j] + xs[16 * u + 2 * j + 1]);
    }
    float fo = __shfl_xor_sync(0xffffffff, f, 1);
    return (hf ? fo : f) * (float)s0 + (hf ? f : fo) * (float)s1 - mins;
}

// mvq_q4_k_step for 8 super-blocks, both halves read before either is used: with few rows in
// flight (a token's matvecs) a warp's time is the waits for its reads, and this halves them
// (decode on an A100: Llama-3.2-1B +4.5%, Qwen3-30B-A3B +3%, Mistral-7B +1.9%). Over the 128
// (token, expert) rows of a 16-token MoE chunk it was 2% slower: mvq_q4_k_many keeps 4 a step.
__device__ inline float mvq_q4_k_step8(const uchar* r, const int* xq, const float* xd,
                                      const float* xs, uint left, uint lane) {
    uint u = lane / 8, j = lane % 8, hf = j % 2, l = j % 4;
    float f[2] = {0, 0}, mins[2] = {0, 0};
    int s0[2] = {0, 0}, s1[2] = {0, 0};
    U128 hd[2], q[2], x0[2], x1[2];
    float d[2], sa[2], sb[2];
    // Both halves of the step's 8 super-blocks are read before either is used.
    #pragma unroll
    for (uint t = 0; t < 2; t++) {
        uint v = u + 4 * t;
        if (v >= left) continue;
        const uchar* b = r + v * 144;
        hd[t] = *(const U128*)b;
        q[t] = *(const U128*)(b + 16 + 16 * j);
        x0[t] = *(const U128*)(xq + 64 * v + 16 * (j / 2) + 4 * hf);
        x1[t] = *(const U128*)(xq + 64 * v + 16 * (j / 2) + 8 + 4 * hf);
        d[t] = xd[8 * v + j];
        sa[t] = xs[16 * v + 2 * j];
        sb[t] = xs[16 * v + 2 * j + 1];
    }
    #pragma unroll
    for (uint t = 0; t < 2; t++) {
        if (u + 4 * t >= left) continue;
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            s0[t] = dp4a(q[t].v[k] & 0x0F0F0F0Fu, x0[t].v[k], s0[t]);
            s1[t] = dp4a((q[t].v[k] >> 4) & 0x0F0F0F0Fu, x1[t].v[k], s1[t]);
        }
        uint b0 = (hd[t].v[1] >> 8 * l) & 255, b1 = (hd[t].v[2] >> 8 * l) & 255;
        uint b2 = (hd[t].v[3] >> 8 * l) & 255;
        uint sc = j < 4 ? b0 & 63 : (b2 & 15) | ((b0 >> 6) << 4);
        uint mn = j < 4 ? b1 & 63 : (b2 >> 4) | ((b1 >> 6) << 4);
        f[t] = h_bits(hd[t].v[0] & 0xFFFF) * (float)sc * d[t];
        mins[t] = h_bits(hd[t].v[0] >> 16) * (float)mn * (sa[t] + sb[t]);
    }
    float fo0 = __shfl_xor_sync(0xffffffff, f[0], 1), fo1 = __shfl_xor_sync(0xffffffff, f[1], 1);
    return (hf ? fo0 : f[0]) * (float)s0[0] + (hf ? f[0] : fo0) * (float)s1[0] - mins[0] +
           (hf ? fo1 : f[1]) * (float)s0[1] + (hf ? f[1] : fo1) * (float)s1[1] - mins[1];
}

// The 8 weights of E2M1 codes q (bytes i..i + 3 of a sub-block: low nibbles weights i..,
// high ones i + 8..) as int8, doubled as in fp4(): lo gets the low nibbles', hi the high ones'.
// __byte_perm picks bytes by 3-bit index, so each code's magnitude is looked up in the
// positive and the negative halves of the table and a third pick takes one by its sign bit
// (ggml's way); the codes come out in nibble order, which the last two picks sort.
__device__ inline void fp4x8(uint q, uint* lo, uint* hi) {
    const uint p0 = 0x03020100u, p1 = 0x0C080604u, n0 = 0xFDFEFF00u, n1 = 0xF4F8FAFCu;
    uint sign = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint t0 = __byte_perm(__byte_perm(p0, p1, q), __byte_perm(n0, n1, q), sign);
    uint t1 = __byte_perm(__byte_perm(p0, p1, q >> 16), __byte_perm(n0, n1, q >> 16), sign >> 16);
    *lo = __byte_perm(t0, t1, 0x6420);
    *hi = __byte_perm(t0, t1, 0x7531);
}

// NVFP4, a unit of 4 blocks (256 weights, 144 bytes) per 8 lanes and 8 units a step, every
// read issued before any is used, as in mvq_q4_k_step8. Lane 8u + j takes block j / 2,
// sub-blocks 2 (j % 2) and 2 (j % 2) + 1: 16 bytes of codes in 4-byte reads (blocks are 36
// bytes), the block's 4 scale bytes, and the 32 activations under them, one int8 block.
__device__ inline float mvq_nvfp4_step8(const uchar* r, const int* xq, const float* xd,
                                        const float* xs, uint left, uint lane) {
    uint u = lane / 8, j = lane % 8, hf = j % 2;
    uint q[2][4], sc[2];
    U128 xa[2], xb[2];
    float d[2];
    #pragma unroll
    for (uint t = 0; t < 2; t++) {
        uint v = u + 4 * t;
        if (v >= left) continue;
        const uint* b = (const uint*)(r + v * 144 + 36 * (j / 2));
        sc[t] = b[0];
        #pragma unroll
        for (uint k = 0; k < 4; k++) q[t][k] = b[1 + 4 * hf + k];
        xa[t] = *(const U128*)(xq + 64 * v + 8 * j);
        xb[t] = *(const U128*)(xq + 64 * v + 8 * j + 4);
        d[t] = xd[8 * v + j];
    }
    float acc = 0;
    #pragma unroll
    for (uint t = 0; t < 2; t++) {
        if (u + 4 * t >= left) continue;
        uint l[4], hi[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) fp4x8(q[t][k], &l[k], &hi[k]);
        int sa = dp4a(l[0], xa[t].v[0], 0), sb = dp4a(l[2], xb[t].v[0], 0);
        sa = dp4a(l[1], xa[t].v[1], sa);
        sb = dp4a(l[3], xb[t].v[1], sb);
        sa = dp4a(hi[0], xa[t].v[2], sa);
        sb = dp4a(hi[2], xb[t].v[2], sb);
        sa = dp4a(hi[1], xa[t].v[3], sa);
        sb = dp4a(hi[3], xb[t].v[3], sb);
        uint s = sc[t] >> 16 * hf;
        acc += d[t] * (ue4m3(s & 255) * (float)sa + ue4m3((s >> 8) & 255) * (float)sb);
    }
    return acc;
}

struct __attribute__((aligned(16))) UL2 {
    ulong v[2];
};

// The 24 bytes at p, at any address, from the two 16-byte words around it: two reads where
// byte or 2-byte loads would be a dozen. Reads up to 14 bytes past them, which the weight
// arena's slack allows for.
__device__ inline void ld24(const uchar* p, ulong* out) {
    uint o = (uint)((ulong)p & 15), sh = 8 * (o & 7);
    const UL2* w = (const UL2*)(p - o);
    UL2 lo = w[0], hi = w[1];
    ulong a = o < 8 ? lo.v[0] : lo.v[1], b = o < 8 ? lo.v[1] : hi.v[0];
    ulong c = o < 8 ? hi.v[0] : hi.v[1], d = o < 8 ? hi.v[1] : 0;
    if (sh) {
        a = (a >> sh) | (b << (64 - sh));
        b = (b >> sh) | (c << (64 - sh));
        c = (c >> sh) | (d << (64 - sh));
    }
    out[0] = a;
    out[1] = b;
    out[2] = c;
}

// Q6_K, 4 super-blocks a step. Lane 8u + j of super-block u takes 16 bytes of low bits (half
// n = j / 4 of the block, its bytes 32 kk + 16 hf on): their low nibbles are 16 weights of
// quarter kk and their high nibbles 16 of quarter kk + 2, 64 weights on.
__device__ inline float mvq_q6_k_step(const uchar* r, const int* xq, const float* xd,
                                      const float* xs, uint left, uint lane) {
    uint u = lane / 8, j = lane % 8;
    if (u >= left) return 0;
    uint n = j / 4, kk = j / 2 % 2, hf = j % 2;
    const uchar* b = r + u * 210;
    ulong ql[3], qh[3], sc[3];
    ld24(b + 64 * n + 32 * kk + 16 * hf, ql);
    ld24(b + 128 + 32 * n + 16 * hf, qh);
    ld24(b + 192, sc);
    uint at = 128 * n + 32 * kk + 16 * hf;  // the first weight's index in the super-block
    U128 xa = *(const U128*)(xq + 64 * u + at / 4);
    U128 xb = *(const U128*)(xq + 64 * u + at / 4 + 16);
    int sa = 0, sb = 0;
    _Pragma("unroll")
    for (uint t = 0; t < 4; t++) {
        uint lw = (uint)(ql[t / 2] >> 32 * (t % 2)), hw = (uint)(qh[t / 2] >> 32 * (t % 2));
        sa = dp4a(word_q6_k(lw, hw, kk), xa.v[t], sa);
        sb = dp4a(word_q6_k(lw, hw, kk + 2), xb.v[t], sb);
    }
    // The scales of the two groups of 16: bytes at / 16 and at / 16 + 4 of 16, then d.
    uint ia = at / 16;
    float fa = (float)(signed char)(sc[ia / 8] >> 8 * (ia % 8));
    float fb = (float)(signed char)(sc[ia / 8] >> 8 * (ia % 8 + 4));
    const float* dx = xd + 8 * u + at / 32;
    return h_bits((uint)sc[2] & 0xFFFF) * (fa * dx[0] * (float)sa + fb * dx[2] * (float)sb);
}

// Scale and minimum of sub-block i, from the 12 scale bytes in words 1..3 of a Q4_K
// super-block's first 16 bytes.
__device__ inline void q4_k_scale(const U128& hd, uint i, float* sc, float* mn) {
    uint l = i % 4;
    uint b0 = (hd.v[1] >> 8 * l) & 255, b1 = (hd.v[2] >> 8 * l) & 255;
    uint b2 = (hd.v[3] >> 8 * l) & 255;
    *sc = h_bits(hd.v[0] & 0xFFFF) * (float)(i < 4 ? b0 & 63 : (b2 & 15) | ((b0 >> 6) << 4));
    *mn = h_bits(hd.v[0] >> 16) * (float)(i < 4 ? b1 & 63 : (b2 >> 4) | ((b1 >> 6) << 4));
}

#ifndef RLI_MMA

// Q4_K written out as f16, in 16-byte reads and stores (the row must lie at a multiple of 16
// bytes; `dequant_q4_k_any` below takes any). A warp takes 4 super-blocks of a row; lane
// 8u + j reads 16 bytes of super-block u, which hold weights 16 (j % 2).. of sub-blocks
// j & ~1 (low nibbles) and j | 1 (high).
extern "C" __global__ void dequant_q4_k(const uchar* w, ulong w_off, unsigned short* out,
                                        uint rows, uint cols, uint row_bytes) { PDL_WAIT();
    uint lane = threadIdx.x % 32, u = lane / 8, j = lane % 8;
    uint steps = (cols / 256 + 3) / 4;
    ulong chunk = (ulong)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    uint row = (uint)(chunk / steps), sb = 4 * (uint)(chunk % steps) + u;
    if (row >= rows || sb >= cols / 256) return;
    const uchar* b = w + w_off + (ulong)row * row_bytes + (ulong)sb * 144;
    U128 hd = *(const U128*)b;
    U128 q = *(const U128*)(b + 16 + 16 * j);
    float sa, ma, sc, mc;
    q4_k_scale(hd, j & ~1u, &sa, &ma);
    q4_k_scale(hd, j | 1u, &sc, &mc);
    U128 lo[2], hi[2];
    #pragma unroll
    for (uint k = 0; k < 8; k++) {
        // Two weights a word: bytes 2k and 2k + 1 of the 16.
        uint by = (q.v[k / 2] >> 16 * (k % 2)) & 0xFFFF;
        uint a0 = f2h(sa * (float)(by & 15) - ma), a1 = f2h(sa * (float)((by >> 8) & 15) - ma);
        uint c0 = f2h(sc * (float)((by >> 4) & 15) - mc), c1 = f2h(sc * (float)(by >> 12) - mc);
        lo[k / 4].v[k % 4] = a0 | (a1 << 16);
        hi[k / 4].v[k % 4] = c0 | (c1 << 16);
    }
    U128* o = (U128*)(out + (ulong)row * cols + sb * 256 + 32 * (j & ~1u) + 16 * (j % 2));
    o[0] = lo[0];
    o[1] = lo[1];
    o[4] = hi[0];
    o[5] = hi[1];
}
DEQUANT(dequant_q4_k_any, wt_q4_k)

// Q6_K written out as f16, a warp per super-block: a lane takes 8 weights (8 bytes of low
// bits and of high bits through `ld24`, as blocks of 210 bytes are aligned to nothing) and
// stores them as one 16-byte word. A thread per weight took 5 byte loads and a 2-byte store
// each, 280 us for a 4096x4096 matrix on an A100.
extern "C" __global__ void dequant_q6_k(const uchar* w, ulong w_off, unsigned short* out,
                                        uint rows, uint cols, uint row_bytes) { PDL_WAIT();
    uint lane = threadIdx.x % 32, nsb = cols / 256;
    ulong chunk = (ulong)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    uint row = (uint)(chunk / nsb), sb = (uint)(chunk % nsb);
    if (row >= rows) return;
    const uchar* b = w + w_off + (ulong)row * row_bytes + (ulong)sb * 210;
    // As wt_q6_k for weights 8 lane..: half n, quarter k of it, bytes m0.. of the quarter.
    uint n = lane / 16, k = (lane % 16) / 4, m0 = 8 * (lane % 4);
    ulong ql[3], qh[3];
    ld24(b + 64 * n + 32 * (k % 2) + m0, ql);
    ld24(b + 128 + 32 * n + m0, qh);
    float sc = (float)((const signed char*)b)[192 + 8 * n + 2 * k + m0 / 16];
    float d = h(b + 208);
    U128 o;
    #pragma unroll
    for (uint t = 0; t < 8; t++) {
        uint lb = (uint)(ql[0] >> 8 * t) & 255, hb = (uint)(qh[0] >> 8 * t) & 255;
        uint lo = k < 2 ? (lb & 15) : (lb >> 4);
        int q = (int)(lo | (((hb >> (2 * k)) & 3) << 4)) - 32;
        uint v = f2h(d * sc * (float)q);
        o.v[t / 2] = t % 2 ? o.v[t / 2] | (v << 16) : v;
    }
    *(U128*)(out + (ulong)row * cols + sb * 256 + 8 * lane) = o;
}
#endif

// Grid rows, ids and strides as in MATVEC; x_stride counts values of x. With `add`, the result
// is added to y. The *_pair kernels take a grid two deep, whose second layer runs a matrix (or
// stack) of the same shape z_stride bytes after the first over the same x, into y2: a token's
// gate and up in one launch. They are separate kernels because the three parameters alone
// made the plain ones 2-5% slower.
#define MVQ_PAIR_ARGS , float* y2, ulong y2_off, ulong z_stride
#define MVQ_PAIR_PICK                                                                          \
    if (blockIdx.z) {                                                                          \
        w_off += z_stride;                                                                     \
        y = y2;                                                                                \
        y_off = y2_off;                                                                        \
    }
#define MATVEC_Q(NAME, STEP, SB_BYTES, NSB, ARGS, PICK, SCALE)                                 \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const int* xq, const float* xd,   \
                                const float* xs, float* y, ulong y_off, uint rows, uint cols,  \
                                uint row_bytes, const uint* ids, ulong id_stride,              \
                                uint x_stride, uint x_div, uint y_stride, uint add ARGS) { PDL_WAIT();     \
    uint row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;                                 \
    uint lane = threadIdx.x % 32;                                                              \
    if (row >= rows) return;                                                                   \
    uint e = blockIdx.y, n_sb = cols / 256;                                                    \
    PICK                                                                                       \
    const uchar* r = w + w_off + (ulong)ids[e] * id_stride + (ulong)row * row_bytes;           \
    ulong xo = (ulong)(e / x_div) * x_stride;                                                  \
    const int* q = xq + xo / 4;                                                                \
    const float* d = xd + xo / 32;                                                             \
    const float* s = xs + xo / 16;                                                             \
    float acc = 0;                                                                             \
    for (uint c = 0; c < n_sb; c += NSB)                                                       \
        acc += STEP(r + c * SB_BYTES, q + 64 * c, d + 8 * c, s + 16 * c, n_sb - c, lane);      \
    acc = warp_sum(acc) * SCALE;                                                               \
    float* yr = y + y_off + (ulong)e * y_stride + row;                                         \
    if (lane == 0) *yr = add ? *yr + acc : acc;                                                \
}

#ifndef RLI_MMA
MATVEC_Q(mvq_q4_k, mvq_q4_k_step8, 144, 8, , , 1.0f)
MATVEC_Q(mvq_q4_k_many, mvq_q4_k_step, 144, 4, , , 1.0f)
MATVEC_Q(mvq_q6_k, mvq_q6_k_step, 210, 4, , , 1.0f)
MATVEC_Q(mvq_q4_k_pair, mvq_q4_k_step8, 144, 8, MVQ_PAIR_ARGS, MVQ_PAIR_PICK, 1.0f)
MATVEC_Q(mvq_q6_k_pair, mvq_q6_k_step, 210, 4, MVQ_PAIR_ARGS, MVQ_PAIR_PICK, 1.0f)
// 8 bytes at an 8-byte boundary, as one read.
struct __attribute__((aligned(8))) U64 {
    uint v[2];
};

// Q8_0, a super-block of 8 blocks a step: lane 4j + k takes weights 8k.. of block j, in 2-byte
// reads (Q8_0 tensors need not lie at a multiple of 4 bytes), against 8 activations in one.
__device__ inline float mvq_q8_0_step(const uchar* r, const int* xq, const float* xd,
                                      const float* xs, uint left, uint lane) {
    uint j = lane / 4, k = lane % 4;
    const uchar* b = r + j * 34;
    U64 x = *(const U64*)(xq + 8 * j + 2 * k);
    int s = dp4a(u32e(b + 2 + 8 * k), x.v[0], 0);
    s = dp4a(u32e(b + 6 + 8 * k), x.v[1], s);
    return h_bits(u16(b)) * xd[j] * (float)s;
}

// MATVEC_Q a super-block a step, which also runs on blocks of 8 warps that each take a row's
// every 8th super-block (as MATVEC_SB does): Qwen4's Q8_0 matrices have 260 to 2048 rows, too
// few to fill the GPU at a warp a row. Apart from MATVEC_Q, whose kernels the test would slow.
#define MATVEC_Q_WIDE(NAME, STEP, SB_BYTES, ARGS, PICK)                                        \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const int* xq, const float* xd,   \
                                const float* xs, float* y, ulong y_off, uint rows, uint cols,  \
                                uint row_bytes, const uint* ids, ulong id_stride,              \
                                uint x_stride, uint x_div, uint y_stride, uint add ARGS) { PDL_WAIT();     \
    __shared__ float red[8];                                                                   \
    uint warp = threadIdx.x / 32, lane = threadIdx.x % 32;                                     \
    bool wide = blockDim.x > ROWS_PER_BLOCK * 32;                                              \
    uint row = wide ? blockIdx.x : blockIdx.x * ROWS_PER_BLOCK + warp;                         \
    uint c0 = wide ? warp : 0, step = wide ? 8 : 1;                                            \
    if (row >= rows) return;                                                                   \
    uint e = blockIdx.y, n_sb = cols / 256;                                                    \
    PICK                                                                                       \
    const uchar* r = w + w_off + (ulong)ids[e] * id_stride + (ulong)row * row_bytes;           \
    ulong xo = (ulong)(e / x_div) * x_stride;                                                  \
    const int* q = xq + xo / 4;                                                                \
    const float* d = xd + xo / 32;                                                             \
    const float* s = xs + xo / 16;                                                             \
    float acc = 0;                                                                             \
    for (uint c = c0; c < n_sb; c += step)                                                     \
        acc += STEP(r + c * SB_BYTES, q + 64 * c, d + 8 * c, s + 16 * c, n_sb - c, lane);      \
    acc = warp_sum(acc);                                                                       \
    if (wide) {                                                                                \
        if (lane == 0) red[warp] = acc;                                                        \
        __syncthreads();                                                                       \
        acc = 0;                                                                               \
        for (uint i = 0; i < 8; i++) acc += red[i];                                            \
        if (warp) return;                                                                      \
    }                                                                                          \
    float* yr = y + y_off + (ulong)e * y_stride + row;                                         \
    if (lane == 0) *yr = add ? *yr + acc : acc;                                                \
}
MATVEC_Q_WIDE(mvq_q8_0, mvq_q8_0_step, 272, , )
MATVEC_Q_WIDE(mvq_q8_0_pair, mvq_q8_0_step, 272, MVQ_PAIR_ARGS, MVQ_PAIR_PICK)
// NVFP4 matrices take their tensor scales: the pair's second matrix has its own.
#define MVQ_SCALE_ARGS , float scale
#define MVQ_PAIR_SCALE_ARGS MVQ_PAIR_ARGS, float scale, float scale2
#define MVQ_PAIR_SCALE_PICK                                                                    \
    MVQ_PAIR_PICK                                                                              \
    if (blockIdx.z) scale = scale2;
MATVEC_Q(mvq_nvfp4, mvq_nvfp4_step8, 144, 8, MVQ_SCALE_ARGS, , scale)
MATVEC_Q(mvq_nvfp4_pair, mvq_nvfp4_step8, 144, 8, MVQ_PAIR_SCALE_ARGS, MVQ_PAIR_SCALE_PICK, scale)

// mvq_q4_k for a few tokens of one matrix: a warp takes a weight row and up to MVM_P tokens
// a pass, so the row's weights and scales are read and decoded once for all of them, where
// a grid row per token read them once each. Token t reads row t of the activations and
// writes (with `add`, adds into) row t of y.
// A kernel per MVM_P, since one that holds 4 tokens' activations runs 2 tokens 6% slower
// than one that holds 2 (Mistral-7B, 2-token chunks: 225 -> 240 tok/s).
#define MVQ_MULTI(NAME, MVM_P)                                                                 \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const int* xq,                    \
                                          const float* xd, const float* xs, float* y,          \
                                          ulong y_off, uint rows, uint cols, uint row_bytes,   \
                                          uint n_tok, uint add) { PDL_WAIT();                  \
    uint row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;                                 \
    uint lane = threadIdx.x % 32, n_sb = cols / 256;                                           \
    if (row >= rows) return;                                                                   \
    const uchar* r = w + w_off + (ulong)row * row_bytes;                                       \
    uint u = lane / 8, j = lane % 8, hf = j % 2, l = j % 4;                                    \
    for (uint p0 = 0; p0 < n_tok; p0 += MVM_P) {                                               \
        uint np = n_tok - p0 < MVM_P ? n_tok - p0 : MVM_P;                                     \
        float acc[MVM_P];                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < MVM_P; p++) acc[p] = 0;                                           \
        for (uint c = 0; c < n_sb; c += 4) {                                                   \
            float f[MVM_P], mins[MVM_P];                                                       \
            int s0[MVM_P], s1[MVM_P];                                                          \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < MVM_P; p++) {                                                 \
                f[p] = mins[p] = 0;                                                            \
                s0[p] = s1[p] = 0;                                                             \
            }                                                                                  \
            if (c + u < n_sb) {                                                                \
                const uchar* b = r + (c + u) * 144;                                            \
                U128 hd = *(const U128*)b;                                                     \
                U128 q = *(const U128*)(b + 16 + 16 * j);                                      \
                U128 x0[MVM_P], x1[MVM_P];                                                     \
                float d[MVM_P], sa[MVM_P], sb[MVM_P];                                          \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < MVM_P; p++) {                                             \
                    if (p >= np) continue;                                                     \
                    ulong xo = (ulong)(p0 + p) * cols + 256 * (c + u);                         \
                    x0[p] = *(const U128*)(xq + xo / 4 + 16 * (j / 2) + 4 * hf);               \
                    x1[p] = *(const U128*)(xq + xo / 4 + 16 * (j / 2) + 8 + 4 * hf);           \
                    d[p] = xd[xo / 32 + j];                                                    \
                    sa[p] = xs[xo / 16 + 2 * j];                                               \
                    sb[p] = xs[xo / 16 + 2 * j + 1];                                           \
                }                                                                              \
                uint b0 = (hd.v[1] >> 8 * l) & 255, b1 = (hd.v[2] >> 8 * l) & 255;             \
                uint b2 = (hd.v[3] >> 8 * l) & 255;                                            \
                uint sc = j < 4 ? b0 & 63 : (b2 & 15) | ((b0 >> 6) << 4);                      \
                uint mn = j < 4 ? b1 & 63 : (b2 >> 4) | ((b1 >> 6) << 4);                      \
                float fs = h_bits(hd.v[0] & 0xFFFF) * (float)sc;                               \
                float fm = h_bits(hd.v[0] >> 16) * (float)mn;                                  \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < MVM_P; p++) {                                             \
                    if (p >= np) continue;                                                     \
                    _Pragma("unroll")                                                          \
                    for (uint k = 0; k < 4; k++) {                                             \
                        s0[p] = dp4a(q.v[k] & 0x0F0F0F0Fu, x0[p].v[k], s0[p]);                 \
                        s1[p] = dp4a((q.v[k] >> 4) & 0x0F0F0F0Fu, x1[p].v[k], s1[p]);          \
                    }                                                                          \
                    f[p] = fs * d[p];                                                          \
                    mins[p] = fm * (sa[p] + sb[p]);                                            \
                }                                                                              \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < MVM_P; p++) {                                                 \
                if (p >= np) continue;                                                         \
                float fo = __shfl_xor_sync(0xffffffff, f[p], 1);                               \
                float fa = hf ? fo : f[p], fb = hf ? f[p] : fo;                                \
                acc[p] += fa * (float)s0[p] + fb * (float)s1[p] - mins[p];                     \
            }                                                                                  \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < MVM_P; p++) {                                                     \
            if (p >= np) continue;                                                             \
            float a = warp_sum(acc[p]);                                                        \
            float* yr = y + y_off + (ulong)(p0 + p) * rows + row;                              \
            if (lane == 0) *yr = add ? *yr + a : a;                                            \
        }                                                                                      \
    }                                                                                          \
}
MVQ_MULTI(mvq_q4_k_multi2, 2)
MVQ_MULTI(mvq_q4_k_multi3, 3)
MVQ_MULTI(mvq_q4_k_multi4, 4)
// The same for Q6_K: mvq_q6_k_step's weights, decoded once for the pass's tokens.
#define MVQ6_MULTI(NAME, MVM_P)                                                                \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const int* xq,                    \
                                const float* xd, const float* xs, float* y,                    \
                                ulong y_off, uint rows, uint cols, uint row_bytes,             \
                                uint n_tok, uint add) { PDL_WAIT();                            \
    uint row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;                                 \
    uint lane = threadIdx.x % 32, n_sb = cols / 256;                                           \
    if (row >= rows) return;                                                                   \
    const uchar* r = w + w_off + (ulong)row * row_bytes;                                       \
    uint u = lane / 8, j = lane % 8, n = j / 4, kk = j / 2 % 2, hf = j % 2;                    \
    uint at = 128 * n + 32 * kk + 16 * hf, ia = at / 16;                                       \
    for (uint p0 = 0; p0 < n_tok; p0 += MVM_P) {                                               \
        uint np = n_tok - p0 < MVM_P ? n_tok - p0 : MVM_P;                                     \
        float acc[MVM_P];                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < MVM_P; p++) acc[p] = 0;                                           \
        for (uint c = 0; c + u < n_sb; c += 4) {                                               \
            const uchar* b = r + (c + u) * 210;                                                \
            ulong ql[3], qh[3], sc[3];                                                         \
            ld24(b + 64 * n + 32 * kk + 16 * hf, ql);                                          \
            ld24(b + 128 + 32 * n + 16 * hf, qh);                                              \
            ld24(b + 192, sc);                                                                 \
            U128 xa[MVM_P], xb[MVM_P];                                                         \
            float da[MVM_P], db[MVM_P];                                                        \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < MVM_P; p++) {                                                 \
                if (p >= np) continue;                                                         \
                ulong xo = (ulong)(p0 + p) * cols + 256 * (c + u) + at;                        \
                xa[p] = *(const U128*)(xq + xo / 4);                                           \
                xb[p] = *(const U128*)(xq + xo / 4 + 16);                                      \
                da[p] = xd[xo / 32];                                                           \
                db[p] = xd[xo / 32 + 2];                                                       \
            }                                                                                  \
            uint wa[4], wb[4];                                                                 \
            _Pragma("unroll")                                                                  \
            for (uint t = 0; t < 4; t++) {                                                     \
                uint lw = (uint)(ql[t / 2] >> 32 * (t % 2));                                   \
                uint hw = (uint)(qh[t / 2] >> 32 * (t % 2));                                   \
                wa[t] = word_q6_k(lw, hw, kk);                                                 \
                wb[t] = word_q6_k(lw, hw, kk + 2);                                             \
            }                                                                                  \
            float d = h_bits((uint)sc[2] & 0xFFFF);                                            \
            float fa = d * (float)(signed char)(sc[ia / 8] >> 8 * (ia % 8));                   \
            float fb = d * (float)(signed char)(sc[ia / 8] >> 8 * (ia % 8 + 4));               \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < MVM_P; p++) {                                                 \
                if (p >= np) continue;                                                         \
                int sa = 0, sb = 0;                                                            \
                _Pragma("unroll")                                                              \
                for (uint t = 0; t < 4; t++) {                                                 \
                    sa = dp4a(wa[t], xa[p].v[t], sa);                                          \
                    sb = dp4a(wb[t], xb[p].v[t], sb);                                          \
                }                                                                              \
                acc[p] += fa * da[p] * (float)sa + fb * db[p] * (float)sb;                     \
            }                                                                                  \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < MVM_P; p++) {                                                     \
            if (p >= np) continue;                                                             \
            float a = warp_sum(acc[p]);                                                        \
            float* yr = y + y_off + (ulong)(p0 + p) * rows + row;                              \
            if (lane == 0) *yr = add ? *yr + a : a;                                            \
        }                                                                                      \
    }                                                                                          \
}
MVQ6_MULTI(mvq_q6_k_multi2, 2)
MVQ6_MULTI(mvq_q6_k_multi4, 4)
#endif

#ifdef RLI_MMA
// The same product on int8 tensor cores (compute capability 8.0 and up; this part is compiled
// separately, for that and with a cap on registers). One instruction multiplies 16 weight rows
// by 8 tokens over 16 or 32 columns for a whole warp: lane 4i + j gives the 4 weights of rows
// i and i + 8 at columns 4j..4j+3 (and 16 + 4j.. for 32 columns) and the same columns of token
// i, and receives the sums of rows i and i + 8 with tokens 2j and 2j + 1.
//
// A block takes MA_R rows and MA_T tokens, 128 columns at a time. Warp w owns 16 rows
// (w % MA_RG), keeps their weights and scales in registers, and runs them against every
// (MA_NW / MA_RG)-th octet of tokens. Rows and tokens lie MA_S words apart in shared memory so
// a warp's loads fall in different banks. On an A100 the multiplies are a small part of the
// time: what set the shape was reading the tiles (larger is better) against registers per
// thread, which limit how many warps a multiprocessor holds (smaller is better). Every block
// stages its tokens again, so the tile is tall: 64 rows by 128 tokens read four times the
// weights' bytes in tokens on a 64-token chunk.
//
// T is the tokens of a block: a chunk of up to 16 or 32 has kernels of that size, since a
// block stages its whole tile whatever the chunk holds. At 16 the Q4_K lanes read their
// operands from the matrix themselves (DIRECT; a warp shares its rows with no other, so
// shared memory was a detour, 109 us against 91 for 14336x4096): no gain at 32 tokens, and
// 20% slower at 64.
//
// With `parts` the grid is that many times as deep: a block takes one part of the column
// steps and adds its sums into y, which the caller has set. Few rows are few blocks, and
// most of the GPU idle (a 4096x4096 matrix by 64 tokens: 179 us in 32 blocks, 56 in 512).
// `parts` 0 stores the sums of all the columns.
#define MA_R 128
#define MA_NW 8
#define MA_S 36
#define MA_RG (MA_R / 16)
#define MA_NO(T) ((T) / 8 / (MA_NW / MA_RG))

// c += a b^T over 16 columns or 32.
__device__ inline void mma16_s8(int a0, int a1, int b, int* c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

__device__ inline void mma32_s8(int a0, int a1, int a2, int a3, int b0, int b1, int* c) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// c += a b^T over 16 columns of f16: lane 4i + j gives columns 2j, 2j + 1 and 8 + 2j, 9 + 2j
// of rows i and i + 8 and of token i, and receives the sums of rows i and i + 8 with tokens
// 2j and 2j + 1.
__device__ inline void mma16_f16(const uint* a, uint b0, uint b1, float* c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#ifdef RLI_FP4
// NVFP4 by FP4 tensor cores (compute capability 12.0: a fourth compile, for compute_120a).
// The activations are quantized to NVFP4 too, in the weights' own block layout: a row of a
// token is blocks of 64 values, 4 UE4M3 scale bytes (one per 16) and 32 bytes of E2M1 codes,
// byte j of a sub-block's 8 holding value j (low nibble) and j + 8 (high). As in ggml, each
// token also has a scale of its own (its largest value / (6 * 448), in xg), so the
// sub-blocks' scales fit UE4M3's range; each sub-block's scale is the one of the five
// codes nearest max / 6 that leaves the least squared error.

// p[0..8] as E2M1 codes rounded to nearest, p[n] in nibble n (CUTLASS's conversion).
__device__ inline uint e2m1x8(const float* p) {
    uint r;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3}; }"
        : "=r"(r)
        : "f"(p[0]), "f"(p[1]), "f"(p[2]), "f"(p[3]), "f"(p[4]), "f"(p[5]), "f"(p[6]),
          "f"(p[7]));
    return r;
}

// A positive v as UE4M3, rounded to nearest (448 at most).
__device__ inline uint to_ue4m3(float v) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    return r & 0x7f;
}

// The squared error of the 16 values v (already divided by the token's scale) as E2M1 codes
// under the sub-block scale of code c.
__device__ inline float fp4_err(const float* v, uint c) {
    float s = 2.0f * ue4m3(c), inv = s > 0 ? 1.0f / s : 0.0f, e = 0;
    #pragma unroll
    for (uint h = 0; h < 2; h++) {
        float p[8];
        #pragma unroll
        for (uint k = 0; k < 8; k++) p[k] = v[8 * h + k] * inv;
        uint q = e2m1x8(p);
        #pragma unroll
        for (uint k = 0; k < 8; k++) {
            float d = fabsf(v[8 * h + k]) - fabsf(fp4((q >> 4 * k) & 15)) * 0.5f * s;
            e += d * d;
        }
    }
    return e;
}

// A block per token: x (rows of cols f32) to NVFP4 rows of cols / 64 * 36 bytes in xf, and
// the token's scale in xg.
extern "C" __global__ void __launch_bounds__(256) quant_fp4(const float* x, ulong x_off,
                                                           uchar* xf, float* xg, uint cols) { PDL_WAIT();
    __shared__ float part[8];
    const float* xr = x + x_off + (ulong)blockIdx.x * cols;
    float mx = 0;
    for (uint i = threadIdx.x; i < cols; i += 256) mx = fmaxf(mx, fabsf(xr[i]));
    mx = warp_max(mx);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = mx;
    __syncthreads();
    mx = part[0];
    for (uint i = 1; i < 8; i++) mx = fmaxf(mx, part[i]);
    float g = mx / (6.0f * 448.0f), inv_g = g > 0 ? 1.0f / g : 0.0f;
    if (threadIdx.x == 0) xg[blockIdx.x] = g;
    uchar* row = xf + (ulong)blockIdx.x * (cols / 64 * 36);
    for (uint sb = threadIdx.x; sb < cols / 16; sb += 256) {
        float v[16], m = 0;
        #pragma unroll
        for (uint k = 0; k < 16; k++) {
            v[k] = xr[16 * sb + k] * inv_g;
            m = fmaxf(m, fabsf(v[k]));
        }
        uint first = to_ue4m3(m / 6.0f), best = first;
        float best_err = fp4_err(v, first);
        const int tries[4] = {-1, 1, -2, 2};
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            int c = (int)first + tries[i];
            if (c < 0 || c > 0x7e) continue;
            float e = fp4_err(v, (uint)c);
            if (e < best_err) {
                best_err = e;
                best = (uint)c;
            }
        }
        float s = 2.0f * ue4m3(best), inv = s > 0 ? 1.0f / s : 0.0f;
        // Byte j of the 8 holds value j and value j + 8.
        float p0[8], p1[8];
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            p0[2 * j] = v[j] * inv;
            p0[2 * j + 1] = v[j + 8] * inv;
            p1[2 * j] = v[j + 4] * inv;
            p1[2 * j + 1] = v[j + 12] * inv;
        }
        uint q0 = e2m1x8(p0), q1 = e2m1x8(p1);
        uchar* b = row + (sb / 4) * 36;
        b[sb % 4] = (uchar)best;
        uint* c = (uint*)(b + 4 + 8 * (sb % 4));
        c[0] = q0;
        c[1] = q1;
    }
}

// d += (a * scales of a) (b * scales of b)^T over 64 columns: a is 16 rows (lane 4i + j gives
// words j and 4 + j of the codes of rows i and i + 8), b 8 tokens (words j and 4 + j of token
// i), each word 8 codes in nibble order; sa is the 4 scale bytes of row i + 8 (l % 2) and sb
// those of token i, and lane 4i + j receives the sums of rows i and i + 8 with tokens 2j and
// 2j + 1.
__device__ inline void mma_fp4(const uint* a, uint b0, uint b1, uint sa, uint sb, float* d) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
        "e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, "
        "{0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// y = scale * W x (y += with `add`) for n_tok tokens that quant_fp4 wrote to xf and xg. A
// block takes 128 rows by 64 tokens, 256 columns (4 blocks, 144 bytes a row) a step, staged
// as they lie in the file, rows MF_W words apart (36: a warp's reads of 8 rows fall in 32
// banks). Its 8 warps each take 32 rows by 32 tokens. Rows and tokens past the end are
// staged as the last one, and not written. With `parts` above 1 the grid is that many
// deep: a block takes its share of the steps and adds its sums into y, which the caller has
// set (`add` is then ignored).
#define MF_R 128
#define MF_T 64
#define MF_W 36
extern "C" __global__ void __launch_bounds__(256) mmf_nvfp4(
    const uchar* w, ulong w_off, const uchar* xf, const float* xg, float* y, ulong y_off,
    uint rows, uint cols, uint row_bytes, uint n_tok, uint add, float scale, uint parts) { PDL_WAIT();
    __shared__ uint sw[MF_R * MF_W], sx[MF_T * MF_W];
    uint tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    uint wr = 32 * (warp % 4), wt = 32 * (warp / 4), g = lane / 4, tg = lane % 4;
    uint row0 = blockIdx.x * MF_R, tok0 = (blockIdx.y / parts) * MF_T, part = blockIdx.y % parts;
    float acc[2][4][4];
    #pragma unroll
    for (uint m = 0; m < 2; m++)
        #pragma unroll
        for (uint t = 0; t < 4; t++)
            #pragma unroll
            for (uint i = 0; i < 4; i++) acc[m][t][i] = 0;
    // Thread tid stages 16-byte words tid, tid + 256, ... of the 128 x 9 of weights and the
    // 64 x 9 of tokens.
    const uchar* wp[5];
    const uchar* xp[3];
    #pragma unroll
    for (uint k = 0; k < 5; k++) {
        uint i = tid + 256 * k, r = row0 + i / 9;
        wp[k] = w + w_off + (ulong)(r < rows ? r : rows - 1) * row_bytes + 16 * (i % 9);
    }
    #pragma unroll
    for (uint k = 0; k < 3; k++) {
        uint i = tid + 256 * k, t = tok0 + i / 9;
        xp[k] = xf + (ulong)(t < n_tok ? t : n_tok - 1) * row_bytes + 16 * (i % 9);
    }
    U128 pw[5], px[3];
    uint all = cols / 256, first = part * all / parts, steps = (part + 1) * all / parts;
    #pragma unroll
    for (uint k = 0; k < 5; k++) {
        wp[k] += (ulong)first * 144;
        if (tid + 256 * k < MF_R * 9) pw[k] = *(const U128*)wp[k];
    }
    #pragma unroll
    for (uint k = 0; k < 3; k++) {
        xp[k] += (ulong)first * 144;
        if (tid + 256 * k < MF_T * 9) px[k] = *(const U128*)xp[k];
    }
    steps -= first;
    for (uint st = 0; st < steps; st++) {
        #pragma unroll
        for (uint k = 0; k < 5; k++) {
            uint i = tid + 256 * k;
            if (i < MF_R * 9) *(U128*)&sw[(i / 9) * MF_W + 4 * (i % 9)] = pw[k];
        }
        #pragma unroll
        for (uint k = 0; k < 3; k++) {
            uint i = tid + 256 * k;
            if (i < MF_T * 9) *(U128*)&sx[(i / 9) * MF_W + 4 * (i % 9)] = px[k];
        }
        __syncthreads();
        // The next step's reads go out before this one multiplies.
        if (st + 1 < steps) {
            ulong o = (ulong)(st + 1) * 144;
            #pragma unroll
            for (uint k = 0; k < 5; k++)
                if (tid + 256 * k < MF_R * 9) pw[k] = *(const U128*)(wp[k] + o);
            #pragma unroll
            for (uint k = 0; k < 3; k++)
                if (tid + 256 * k < MF_T * 9) px[k] = *(const U128*)(xp[k] + o);
        }
        #pragma unroll
        for (uint kb = 0; kb < 4; kb++) {
            uint base = 9 * kb;
            uint a[2][4], sa[2];
            #pragma unroll
            for (uint m = 0; m < 2; m++) {
                const uint* r = sw + (wr + 16 * m + g) * MF_W + base;
                a[m][0] = r[1 + tg];
                a[m][1] = r[8 * MF_W + 1 + tg];
                a[m][2] = r[5 + tg];
                a[m][3] = r[8 * MF_W + 5 + tg];
                sa[m] = r[8 * MF_W * (lane % 2)];
            }
            #pragma unroll
            for (uint t = 0; t < 4; t++) {
                const uint* x = sx + (wt + 8 * t + g) * MF_W + base;
                uint b0 = x[1 + tg], b1 = x[5 + tg], sb = x[0];
                #pragma unroll
                for (uint m = 0; m < 2; m++) mma_fp4(a[m], b0, b1, sa[m], sb, acc[m][t]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint m = 0; m < 2; m++)
        #pragma unroll
        for (uint t = 0; t < 4; t++)
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint r = row0 + wr + 16 * m + g + 8 * (i / 2);
                uint tk = tok0 + wt + 8 * t + 2 * tg + i % 2;
                if (r >= rows || tk >= n_tok) continue;
                float v = acc[m][t][i] * scale * xg[tk];
                float* yr = y + y_off + (ulong)tk * rows + r;
                if (parts > 1)
                    atomicAdd(yr, v);
                else
                    *yr = add ? *yr + v : v;
            }
}

#elif defined(RLI_MMK)
// Q4_K by int8 tensor cores, written for instruction count: one block per multiprocessor keeps
// it busy, so a step costs what its instructions do, and MATMUL_MMA's step is 1500 a warp,
// most of them loading (a decode that 4 lanes of 32 take part in, words read as two halves).
// Here every lane of a load has work: a row's 64 quant bytes go to four lanes as 16-byte
// reads, its four scales to the same four, a token's 128 values to eight. The work is dealt
// evenly to the blocks launched, whatever the shape (llama.cpp's stream-k): the units are a
// tile's 128-column steps, block b takes units b U / B up to (b + 1) U / B, and every block
// adds its sums into y, which is zero or the residual stream.
struct __attribute__((aligned(16))) F128 {
    float v[4];
};
__device__ inline float h2f(uint b) {
    float f;
    unsigned short h = (unsigned short)b;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
// Four (two) 8 x 16-byte matrices from shared memory into a warp's registers in one
// instruction: lane l gives the address of row l % 8 of matrix l / 8, and receives bytes
// 4 (l % 4).. of row l / 4 of each.
__device__ inline void ldm4(const uint* p, int* a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "l"(p));
}
__device__ inline void ldm2(const uint* p, int* b) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "l"(p));
}
// The same from a 32-bit shared-memory address (shared_addr): from a generic pointer, each
// use rebuilt the address in 64 bits from the shared window (12 instructions where the
// lean Q4_K block reads its tokens, 8 times a step).
__device__ inline uint shared_addr(const void* p) {
    uint a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
__device__ inline void ldm2s(uint a, int* b) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(a));
}
#define MK_S 36
#define MMK_READ_W(KH)                                                                         \
        _Pragma("unroll")                                                                      \
        for (uint i = 0; i < 2; i++) {                                                         \
            const uchar* sb = rp[i] + (ulong)((KH) / 2) * 144;                                 \
            q[i] = *(const U128*)(sb + 16 + 64 * ((KH) % 2) + 16 * gj);                        \
            h[i] = *(const U128*)sb;                                                           \
        }
// Q8_0: lane gj of a row takes block gj of the step, 2 bytes of scale and 32 int8 weights at
// an even address, as 8 words in q and h and the scale in d8.
#define MMK8_READ_W(KH)                                                                        \
        _Pragma("unroll")                                                                      \
        for (uint i = 0; i < 2; i++) {                                                         \
            const uchar* bk = rp[i] + (ulong)(KH) * 136 + 34 * gj;                             \
            d8[i] = u16(bk);                                                                   \
            _Pragma("unroll")                                                                  \
            for (uint j = 0; j < 4; j++) {                                                     \
                q[i].v[j] = u32e(bk + 2 + 4 * j);                                              \
                h[i].v[j] = u32e(bk + 18 + 4 * j);                                             \
            }                                                                                  \
        }
#define MMK_READ_X(KH, T, Q8)                                                                  \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / 32; p++) {                                                    \
            xv[p] = *(const U128*)(xp[p] + (KH) * 32);                                         \
            dv[p] = *(const F128*)(dp[p] + (KH) * 4);                                          \
            if (!Q8) {                                                                         \
                s0[p] = *(const F128*)(sp[p] + (KH) * 8);                                      \
                s1[p] = *(const F128*)(sp[p] + (KH) * 8 + 4);                                  \
            }                                                                                  \
        }
// AHEAD: 1 reads a step's weights and tokens before the step before it multiplies, 2 only
// its weights (the 128-token block has no registers left for the tokens: 14336x4096 by 512
// tokens 246 us without, 290 with all read ahead).
// The kernels' parameters: over the tokens of a chunk, or (ID) over the pairs moe_group
// listed, for stacked experts `stride` bytes apart, where pair p reads activation row
// p / x_div and writes row p of y: an expert's weights are loaded once for all its pairs.
#define MMK_SIG                                                                                \
    const uchar* w, ulong w_off, const uint* xq, const float* xd, const float* xs, float* y,   \
    ulong y_off, uint rows, uint cols, uint row_bytes, uint n_tok, uint parts
#define MMK_PRE                                                                                \
    const uint* perm = 0;                                                                      \
    const uint* start = 0;                                                                     \
    ulong stride = 0;                                                                          \
    uint x_div = 1;
#define MMK_SIG_ID                                                                             \
    const uchar* w, ulong w_off, ulong stride, const uint* perm, const uint* start,            \
    const uint* xq, const float* xd, const float* xs, uint x_div, float* y, ulong y_off,       \
    uint rows, uint cols, uint row_bytes
#define MMK_PRE_ID uint n_tok = 0;
#define MATMUL_MMK(NAME, SIG, PRE, ID, T, NTX, AHEAD, Q8)                                      \
extern "C" __global__ void NAME(SIG) { PDL_WAIT();                                             \
    PRE                                                                                        \
    __shared__ uint wq[128 * MK_S];                                                            \
    __shared__ uint tq[T * MK_S];                                                              \
    __shared__ float ws[128 * 4];                                                              \
    __shared__ float wm[128 * 4];                                                              \
    __shared__ float td[T * 4];                                                                \
    __shared__ float ts[T * 4];                                                                \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint gi = lane / 4, gj = lane % 4;                                                         \
    /* This warp's rows and tokens: 16 NTX from rb, 8 in every 8 NTX from tw. */               \
    uint rb = warp / NTX * 16 * NTX, tw = warp % NTX * 8;                                      \
    /* ID: block (x, e) takes row tile x of expert e, over the pairs that chose e. */          \
    uint ey = ID ? blockIdx.y : 0, pb = ID ? start[ey] : 0;                                    \
    uint np = ID ? start[ey + 1] - pb : n_tok;                                                 \
    const uchar* wb = w + w_off + ey * stride;                                                 \
    uint nrt = ID ? 1 : (rows + 127) / 128, nk = cols / 128;                                   \
    /* Rust keeps units times blocks under 2^32. */                                            \
    uint units = nrt * ((np + T - 1) / T) * nk;                                                \
    uint u = ID ? 0 : blockIdx.x * units / gridDim.x;                                          \
    uint ue = ID ? units : (blockIdx.x + 1) * units / gridDim.x;                               \
    while (u < ue) {                                                                           \
        uint tile = u / nk, k0 = u % nk;                                                       \
        uint k1 = ue - u < nk - k0 ? k0 + (ue - u) : nk;                                       \
        uint row0 = (ID ? blockIdx.x : tile % nrt) * 128, t0 = tile / nrt * T;                 \
        uint last = np - 1 - t0;                                                               \
        const uchar* rp[2];                                                                    \
        const uint* xp[T / 32];                                                                \
        const float* dp[T / 32];                                                               \
        const float* sp[T / 32];                                                               \
        _Pragma("unroll")                                                                      \
        for (uint i = 0; i < 2; i++) {                                                         \
            uint r = row0 + 16 * warp + 8 * i + gi;                                            \
            rp[i] = wb + (ulong)(r < rows ? r : rows - 1) * row_bytes;                         \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / 32; p++) {                                                    \
            uint t = warp * (T / 8) + 4 * p + lane / 8;                                        \
            ulong tok = t0 + (t < last ? t : last);                                            \
            if (ID) tok = perm[pb + tok] / x_div;                                              \
            xp[p] = xq + tok * (cols / 4) + 4 * (lane % 8);                                    \
            dp[p] = xd + tok * (cols / 32);                                                    \
            sp[p] = xs + tok * (cols / 16);                                                    \
        }                                                                                      \
        float acc[T / 2];                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < T / 2; j++) acc[j] = 0;                                           \
        U128 q[2], h[2], xv[T / 32];                                                           \
        uint d8[2];                                                                            \
        F128 dv[T / 32], s0[T / 32], s1[T / 32];                                               \
        if (Q8) {                                                                              \
            MMK8_READ_W(k0)                                                                    \
        } else {                                                                               \
            MMK_READ_W(k0)                                                                     \
        }                                                                                      \
        if (AHEAD == 1) {                                                                      \
            MMK_READ_X(k0, T, Q8)                                                              \
        }                                                                                      \
        for (uint kh = k0; kh < k1; kh++) {                                                    \
            uint hf = kh % 2;                                                                  \
            if (AHEAD != 1) {                                                                  \
                MMK_READ_X(kh, T, Q8)                                                          \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint i = 0; i < 2; i++) {                                                     \
                uint r = 16 * warp + 8 * i + gi;                                               \
                if (Q8) {                                                                      \
                    uint* wr = wq + r * MK_S + 8 * gj;                                         \
                    *(U128*)wr = q[i];                                                         \
                    *(U128*)(wr + 4) = h[i];                                                   \
                    ws[r * 4 + gj] = h2f(d8[i]);                                               \
                    continue;                                                                  \
                }                                                                              \
                U128 lo, hi;                                                                   \
                _Pragma("unroll")                                                              \
                for (uint j = 0; j < 4; j++) {                                                 \
                    lo.v[j] = q[i].v[j] & 0x0F0F0F0Fu;                                         \
                    hi.v[j] = (q[i].v[j] >> 4) & 0x0F0F0F0Fu;                                  \
                }                                                                              \
                /* Low nibbles are sub-block 2 (gj / 2), high the one after. */                \
                uint* wr = wq + r * MK_S + 16 * (gj / 2) + 4 * (gj % 2);                       \
                *(U128*)wr = lo;                                                               \
                *(U128*)(wr + 8) = hi;                                                         \
                /* Sub-block 4 hf + gj: bytes gj, 4 + gj and 8 + gj of the 12 scale bytes. */  \
                uint b0 = (h[i].v[1] >> 8 * gj) & 255, b1 = (h[i].v[2] >> 8 * gj) & 255;       \
                uint b2 = (h[i].v[3] >> 8 * gj) & 255;                                         \
                uint sc = hf ? (b2 & 0xF) | ((b0 >> 6) << 4) : b0 & 63;                        \
                uint mn = hf ? (b2 >> 4) | ((b1 >> 6) << 4) : b1 & 63;                         \
                ws[r * 4 + gj] = h2f(h[i].v[0] & 0xFFFF) * (float)sc;                          \
                wm[r * 4 + gj] = h2f(h[i].v[0] >> 16) * (float)mn;                             \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < T / 32; p++) {                                                \
                uint t = warp * (T / 8) + 4 * p + lane / 8;                                    \
                *(U128*)(tq + t * MK_S + 4 * (lane % 8)) = xv[p];                              \
                *(F128*)(td + t * 4) = dv[p];                                                  \
                if (!Q8) {                                                                     \
                    F128 sm;                                                                   \
                    _Pragma("unroll")                                                          \
                    for (uint j = 0; j < 4; j++)                                               \
                        sm.v[j] = (j < 2 ? s0[p] : s1[p]).v[2 * (j % 2)] +                     \
                                  (j < 2 ? s0[p] : s1[p]).v[2 * (j % 2) + 1];                  \
                    *(F128*)(ts + t * 4) = sm;                                                 \
                }                                                                              \
            }                                                                                  \
            __syncthreads();                                                                   \
            /* The next step's reads are issued before this one's products: a block is alone   \
               on its multiprocessor, with nothing else to run while it waits on memory. */    \
            if (kh + 1 < k1) {                                                                 \
                if (Q8) {                                                                      \
                    MMK8_READ_W(kh + 1)                                                        \
                } else {                                                                       \
                    MMK_READ_W(kh + 1)                                                         \
                }                                                                              \
                if (AHEAD == 1) {                                                              \
                    MMK_READ_X(kh + 1, T, Q8)                                                  \
                }                                                                              \
            }                                                                                  \
            /* A warp takes NTX groups of 16 rows against the same tokens, so one load of the  \
               tokens serves them all. ldmatrix: lane l gives the address of row l % 8 of      \
               16-byte matrix l / 8. */                                                        \
            int a[NTX][4][4];                                                                  \
            F128 sa[NTX], sb[NTX], ma[NTX], mb[NTX];                                           \
            _Pragma("unroll")                                                                  \
            for (uint n = 0; n < NTX; n++) {                                                   \
                uint r = rb + 16 * n;                                                          \
                const uint* am = wq + (r + lane % 8 + 8 * (lane / 8 % 2)) * MK_S +             \
                                 4 * (lane / 16);                                              \
                _Pragma("unroll")                                                              \
                for (uint g = 0; g < 4; g++) ldm4(am + 8 * g, a[n][g]);                        \
                sa[n] = *(const F128*)(ws + (r + gi) * 4);                                     \
                sb[n] = *(const F128*)(ws + (r + gi + 8) * 4);                                 \
                if (!Q8) {                                                                     \
                    ma[n] = *(const F128*)(wm + (r + gi) * 4);                                 \
                    mb[n] = *(const F128*)(wm + (r + gi + 8) * 4);                             \
                }                                                                              \
            }                                                                                  \
            /* This lane's row of the token tile, as a shared address: the rest are constant   \
               offsets from it. */                                                             \
            uint tqa = shared_addr(tq + (tw + lane % 8) * MK_S + 4 * (lane / 8 % 2));          \
            _Pragma("unroll")                                                                  \
            for (uint o = 0; o < T / (8 * NTX); o++) {                                         \
                uint tb = 8 * NTX * o + tw, ta = tb + 2 * gj;                                  \
                if (tb > last) continue;                                                       \
                F128 d0 = *(const F128*)(td + ta * 4), d1 = *(const F128*)(td + ta * 4 + 4);   \
                F128 e0, e1;                                                                   \
                if (!Q8) {                                                                     \
                    e0 = *(const F128*)(ts + ta * 4);                                          \
                    e1 = *(const F128*)(ts + ta * 4 + 4);                                      \
                }                                                                              \
                int b[4][2];                                                                   \
                _Pragma("unroll")                                                              \
                for (uint g = 0; g < 4; g++)                                                   \
                    ldm2s(tqa + 4 * (8 * NTX * o * MK_S + 8 * g), b[g]);                       \
                /* A row group's four products are issued before any is used: converting each \
                   as it came waited out the multiply (4.7% of the stall samples under ncu). */ \
                _Pragma("unroll")                                                              \
                for (uint n = 0; n < NTX; n++) {                                               \
                    int c[4][4] = {};                                                          \
                    _Pragma("unroll")                                                          \
                    for (uint g = 0; g < 4; g++) {                                             \
                        const int* an = a[n][g];                                               \
                        mma32_s8(an[0], an[1], an[2], an[3], b[g][0], b[g][1], c[g]);          \
                    }                                                                          \
                    float* ac = acc + 4 * (NTX * o + n);                                       \
                    _Pragma("unroll")                                                          \
                    for (uint g = 0; g < 4; g++) {                                             \
                        ac[0] = fmaf(sa[n].v[g] * d0.v[g], (float)c[g][0], ac[0]);             \
                        ac[1] = fmaf(sa[n].v[g] * d1.v[g], (float)c[g][1], ac[1]);             \
                        ac[2] = fmaf(sb[n].v[g] * d0.v[g], (float)c[g][2], ac[2]);             \
                        ac[3] = fmaf(sb[n].v[g] * d1.v[g], (float)c[g][3], ac[3]);             \
                        if (!Q8) {                                                             \
                            ac[0] = fmaf(-ma[n].v[g], e0.v[g], ac[0]);                         \
                            ac[1] = fmaf(-ma[n].v[g], e1.v[g], ac[1]);                         \
                            ac[2] = fmaf(-mb[n].v[g], e0.v[g], ac[2]);                         \
                            ac[3] = fmaf(-mb[n].v[g], e1.v[g], ac[3]);                         \
                        }                                                                      \
                    }                                                                          \
                }                                                                              \
            }                                                                                  \
            __syncthreads();                                                                   \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < T / 2; j++) {                                                     \
            uint t = 8 * NTX * (j / 4 / NTX) + tw + 2 * gj + j % 2;                            \
            uint row = row0 + rb + 16 * (j / 4 % NTX) + gi + 8 * (j / 2 % 2);                  \
            if (t > last || row >= rows) continue;                                             \
            if (ID) y[y_off + (ulong)perm[pb + t0 + t] * rows + row] = acc[j];                 \
            else atomicAdd(y + y_off + (ulong)(t0 + t) * rows + row, acc[j]);                  \
        }                                                                                      \
        u += k1 - k0;                                                                          \
    }                                                                                          \
}

MATMUL_MMK(mmk_q4_k_t32, MMK_SIG, MMK_PRE, 0, 32, 1, 1, 0)
MATMUL_MMK(mmk_q4_k_t64, MMK_SIG, MMK_PRE, 0, 64, 2, 1, 0)
MATMUL_MMK(mmk_q4_k_t128, MMK_SIG, MMK_PRE, 0, 128, 2, 2, 0)
MATMUL_MMK(mmk_q4_k_id32, MMK_SIG_ID, MMK_PRE_ID, 1, 32, 1, 1, 0)
MATMUL_MMK(mmk_q4_k_id64, MMK_SIG_ID, MMK_PRE_ID, 1, 64, 2, 1, 0)
// Q8_0 (Q8 1): the weights are int8 already, a scale per 32 as the activations have, and no
// offsets; a step is a row's 4 blocks.
MATMUL_MMK(mmk_q8_0_t32, MMK_SIG, MMK_PRE, 0, 32, 1, 1, 1)
MATMUL_MMK(mmk_q8_0_t64, MMK_SIG, MMK_PRE, 0, 64, 2, 1, 1)
MATMUL_MMK(mmk_q8_0_t128, MMK_SIG, MMK_PRE, 0, 128, 2, 2, 1)

// The same for Q6_K: 16 columns a scale, so twice the multiplies, and no offsets. Its rows
// lie at even addresses only, so a quant word is read as two halves. A lane reads a word of
// low bits and one of high bits and decodes both nibbles, two words, from them (llama.cpp's
// load; taking one word, and half of each read: 4096x14336 by 128 tokens 109 -> 96 us).
__device__ inline void ldm1(const uint* p, int* b) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.b16 {%0}, [%1];" : "=r"(b[0]) : "l"(p));
}
#define MMK6_READ_W(KH)                                                                        \
        {                                                                                      \
            const uchar* sb = wb + (ulong)((KH) / 2) * 210;                                    \
            uint hf = (KH) % 2;                                                                \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 8; p++) {                                                     \
                v0[p] = u32e(sb + ro[p] + 64 * hf + 4 * tx);                                   \
                v1[p] = u32e(sb + ro[p] + 128 + 32 * hf + 4 * (tx % 8));                       \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 4; p++) {                                                     \
                hd[p] = u16(sb + rs[p] + 208);                                                 \
                sc[p] = ((const signed char*)sb)[rs[p] + 192 + 8 * hf + lane % 8];             \
            }                                                                                  \
        }
#define MMK6_READ_X(KH, T)                                                                     \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / 32; p++) {                                                    \
            xv[p] = *(const U128*)(xp[p] + (KH) * 32);                                         \
            dv[p] = *(const F128*)(dp[p] + (KH) * 4);                                          \
        }
#define MATMUL_MMK6(NAME, SIG, PRE, ID, T, NTX, AHEAD)                                         \
extern "C" __global__ void NAME(SIG) { PDL_WAIT();                                             \
    PRE                                                                                        \
    __shared__ uint wq[128 * MK_S];                                                            \
    __shared__ uint tq[T * MK_S];                                                              \
    __shared__ int ws[128 * 8];                                                                \
    __shared__ float wd[128];                                                                  \
    __shared__ float td[T * 4];                                                                \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint gi = lane / 4, gj = lane % 4;                                                         \
    uint rb = warp / NTX * 16 * NTX, tw = warp % NTX * 8;                                      \
    /* ID: block (x, e) takes row tile x of expert e, over the pairs that chose e. */          \
    uint ey = ID ? blockIdx.y : 0, pb = ID ? start[ey] : 0;                                    \
    uint np = ID ? start[ey + 1] - pb : n_tok;                                                 \
    const uchar* wb = w + w_off + ey * stride;                                                 \
    uint nrt = ID ? 1 : (rows + 127) / 128, nk = cols / 128;                                   \
    /* Rust keeps units times blocks under 2^32. */                                            \
    uint units = nrt * ((np + T - 1) / T) * nk;                                                \
    uint u = ID ? 0 : blockIdx.x * units / gridDim.x;                                          \
    uint ue = ID ? units : (blockIdx.x + 1) * units / gridDim.x;                               \
    while (u < ue) {                                                                           \
        uint tile = u / nk, k0 = u % nk;                                                       \
        uint k1 = ue - u < nk - k0 ? k0 + (ue - u) : nk;                                       \
        uint row0 = (ID ? blockIdx.x : tile % nrt) * 128, t0 = tile / nrt * T;                 \
        uint last = np - 1 - t0;                                                               \
        /* Rows 16 warp + 2 p + lane / 16 of the tile for quants (16 lanes a row, each reading \
           a word of low nibbles, 32 columns apart from the high ones, and the word of high    \
           bits both use), and a row to every 8 lanes for scales. */                           \
        uint ro[8], rs[4];                                                                     \
        const uint* xp[T / 32];                                                                \
        const float* dp[T / 32];                                                               \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < 8; p++) {                                                         \
            uint r = row0 + 16 * warp + 2 * p + lane / 16;                                     \
            ro[p] = (r < rows ? r : rows - 1) * row_bytes;                                     \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < 4; p++) {                                                         \
            uint r = row0 + 16 * warp + 4 * p + lane / 8;                                      \
            rs[p] = (r < rows ? r : rows - 1) * row_bytes;                                     \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / 32; p++) {                                                    \
            uint t = warp * (T / 8) + 4 * p + lane / 8;                                        \
            ulong tok = t0 + (t < last ? t : last);                                            \
            if (ID) tok = perm[pb + tok] / x_div;                                              \
            xp[p] = xq + tok * (cols / 4) + 4 * (lane % 8);                                    \
            dp[p] = xd + tok * (cols / 32);                                                    \
        }                                                                                      \
        float acc[T / 2];                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < T / 2; j++) acc[j] = 0;                                           \
        uint tx = lane % 16, up = lane / 16;                                                   \
        uint v0[8], v1[8], hd[4];                                                              \
        int sc[4];                                                                             \
        U128 xv[T / 32];                                                                       \
        F128 dv[T / 32];                                                                       \
        /* AHEAD as in MATMUL_MMK; 0 reads nothing ahead, which is what Q6_K measures best     \
           with (16 rows of quants in registers: 4096x14336 by 512 tokens 319 us, 334). */     \
        if (AHEAD) {                                                                           \
            MMK6_READ_W(k0)                                                                    \
        }                                                                                      \
        if (AHEAD == 1) {                                                                      \
            MMK6_READ_X(k0, T)                                                                 \
        }                                                                                      \
        for (uint kh = k0; kh < k1; kh++) {                                                    \
            if (!(AHEAD)) {                                                                    \
                MMK6_READ_W(kh)                                                                \
            }                                                                                  \
            if (AHEAD != 1) {                                                                  \
                MMK6_READ_X(kh, T)                                                             \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 8; p++) {                                                     \
                /* Word tx of the row: quarter tx / 8 (low nibbles), and tx / 8 + 2 (high). */ \
                uint hb = v1[p] >> (tx & 8) / 4;                                               \
                uint lo = (v0[p] & 0x0F0F0F0Fu) | ((hb << 4) & 0x30303030u);                   \
                uint hi = ((v0[p] >> 4) & 0x0F0F0F0Fu) | (hb & 0x30303030u);                   \
                lo = ((lo | 0x80808080u) - 0x20202020u) ^ 0x80808080u;                         \
                hi = ((hi | 0x80808080u) - 0x20202020u) ^ 0x80808080u;                         \
                /* The second row's lanes store their high word first, so the two halves of    \
                   the warp write different banks (rows are MK_S = 4 banks apart). */          \
                uint* wr = wq + (16 * warp + 2 * p + up) * MK_S + tx;                          \
                wr[16 * up] = up ? hi : lo;                                                    \
                wr[16 - 16 * up] = up ? lo : hi;                                               \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 4; p++) {                                                     \
                ws[(16 * warp + 4 * p + lane / 8) * 8 + lane % 8] = sc[p];                     \
                wd[16 * warp + 4 * p + lane / 8] = h2f(hd[p]);                                 \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < T / 32; p++) {                                                \
                uint t = warp * (T / 8) + 4 * p + lane / 8;                                    \
                *(U128*)(tq + t * MK_S + 4 * (lane % 8)) = xv[p];                              \
                *(F128*)(td + t * 4) = dv[p];                                                  \
            }                                                                                  \
            __syncthreads();                                                                   \
            if ((AHEAD) && kh + 1 < k1) {                                                      \
                MMK6_READ_W(kh + 1)                                                            \
                if (AHEAD == 1) {                                                              \
                    MMK6_READ_X(kh + 1, T)                                                     \
                }                                                                              \
            }                                                                                  \
            /* The scales are integers: the two products of a 32-column block are scaled and   \
               added as integers, then meet the block's activation scale as one float, and     \
               the row's scale once a step. */                                                 \
            int a[NTX][8][2];                                                                  \
            U128 sa[NTX][2], sd[NTX][2];                                                       \
            float wa[NTX], wb[NTX];                                                            \
            _Pragma("unroll")                                                                  \
            for (uint n = 0; n < NTX; n++) {                                                   \
                uint r = rb + 16 * n;                                                          \
                const uint* am = wq + (r + lane % 8 + 8 * (lane / 8 % 2)) * MK_S;              \
                _Pragma("unroll")                                                              \
                for (uint g = 0; g < 8; g++) ldm2(am + 4 * g, a[n][g]);                        \
                _Pragma("unroll")                                                              \
                for (uint j = 0; j < 2; j++) {                                                 \
                    sa[n][j] = *(const U128*)(ws + (r + gi) * 8 + 4 * j);                      \
                    sd[n][j] = *(const U128*)(ws + (r + gi + 8) * 8 + 4 * j);                  \
                }                                                                              \
                wa[n] = wd[r + gi];                                                            \
                wb[n] = wd[r + gi + 8];                                                        \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint o = 0; o < T / (8 * NTX); o++) {                                         \
                uint tb = 8 * NTX * o + tw, ta = tb + 2 * gj;                                  \
                if (tb > last) continue;                                                       \
                F128 d0 = *(const F128*)(td + ta * 4), d1 = *(const F128*)(td + ta * 4 + 4);   \
                float f[NTX][4];                                                               \
                _Pragma("unroll")                                                              \
                for (uint j = 0; j < 4 * NTX; j++) f[j / 4][j % 4] = 0;                        \
                _Pragma("unroll")                                                              \
                for (uint g = 0; g < 8; g += 2) {                                              \
                    int b0, b1;                                                                \
                    ldm1(tq + (tb + lane % 8) * MK_S + 4 * g, &b0);                            \
                    ldm1(tq + (tb + lane % 8) * MK_S + 4 * g + 4, &b1);                        \
                    _Pragma("unroll")                                                          \
                    for (uint n = 0; n < NTX; n++) {                                           \
                        int c[4] = {0, 0, 0, 0}, e[4] = {0, 0, 0, 0};                          \
                        int s0 = sa[n][g / 4].v[g % 4], s1 = sa[n][g / 4].v[g % 4 + 1];        \
                        int s2 = sd[n][g / 4].v[g % 4], s3 = sd[n][g / 4].v[g % 4 + 1];        \
                        mma16_s8(a[n][g][0], a[n][g][1], b0, c);                               \
                        mma16_s8(a[n][g + 1][0], a[n][g + 1][1], b1, e);                       \
                        f[n][0] = fmaf(d0.v[g / 2], (float)(c[0] * s0 + e[0] * s1), f[n][0]);  \
                        f[n][1] = fmaf(d1.v[g / 2], (float)(c[1] * s0 + e[1] * s1), f[n][1]);  \
                        f[n][2] = fmaf(d0.v[g / 2], (float)(c[2] * s2 + e[2] * s3), f[n][2]);  \
                        f[n][3] = fmaf(d1.v[g / 2], (float)(c[3] * s2 + e[3] * s3), f[n][3]);  \
                    }                                                                          \
                }                                                                              \
                _Pragma("unroll")                                                              \
                for (uint n = 0; n < NTX; n++) {                                               \
                    float* ac = acc + 4 * (NTX * o + n);                                       \
                    ac[0] = fmaf(wa[n], f[n][0], ac[0]);                                       \
                    ac[1] = fmaf(wa[n], f[n][1], ac[1]);                                       \
                    ac[2] = fmaf(wb[n], f[n][2], ac[2]);                                       \
                    ac[3] = fmaf(wb[n], f[n][3], ac[3]);                                       \
                }                                                                              \
            }                                                                                  \
            __syncthreads();                                                                   \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < T / 2; j++) {                                                     \
            uint t = 8 * NTX * (j / 4 / NTX) + tw + 2 * gj + j % 2;                            \
            uint row = row0 + rb + 16 * (j / 4 % NTX) + gi + 8 * (j / 2 % 2);                  \
            if (t > last || row >= rows) continue;                                             \
            if (ID) y[y_off + (ulong)perm[pb + t0 + t] * rows + row] = acc[j];                 \
            else atomicAdd(y + y_off + (ulong)(t0 + t) * rows + row, acc[j]);                  \
        }                                                                                      \
        u += k1 - k0;                                                                          \
    }                                                                                          \
}

// NVFP4 the same way: a scale per 16 columns, a UE4M3 float that meets each product as a
// float, and the tensor's scale at the end. A step's 128 columns are two 36-byte blocks of a
// row; a lane reads one word of codes (8 of them, at 4 bytes' alignment) and fp4x8 turns it
// into the two int8 words of the columns it holds, which go where MATMUL_MMK6's do.
#define MMKF_SIG MMK_SIG, float scale
#define MMKF_READ_W(KH)                                                                        \
        {                                                                                      \
            const uchar* sb = wb + (ulong)(KH) * 72;                                           \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 8; p++)                                                       \
                v0[p] = *(const uint*)(sb + ro[p] + 36 * (tx / 8) + 4 + 4 * (tx % 8));         \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 4; p++) sc[p] = sb[rs[p] + 36 * (lane % 8 / 4) + lane % 4];   \
        }
#define MATMUL_MMKF(NAME, T, NTX)                                                              \
extern "C" __global__ void NAME(MMKF_SIG) { PDL_WAIT();                                        \
    MMK_PRE                                                                                    \
    __shared__ uint wq[128 * MK_S];                                                            \
    __shared__ uint tq[T * MK_S];                                                              \
    __shared__ float ws[128 * 8];                                                              \
    __shared__ float td[T * 4];                                                                \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint gi = lane / 4, gj = lane % 4;                                                         \
    uint rb = warp / NTX * 16 * NTX, tw = warp % NTX * 8;                                      \
    const uchar* wb = w + w_off;                                                               \
    uint nrt = (rows + 127) / 128, nk = cols / 128;                                            \
    /* Rust keeps units times blocks under 2^32. */                                            \
    uint units = nrt * ((n_tok + T - 1) / T) * nk;                                             \
    uint u = blockIdx.x * units / gridDim.x, ue = (blockIdx.x + 1) * units / gridDim.x;        \
    while (u < ue) {                                                                           \
        uint tile = u / nk, k0 = u % nk;                                                       \
        uint k1 = ue - u < nk - k0 ? k0 + (ue - u) : nk;                                       \
        uint row0 = tile % nrt * 128, t0 = tile / nrt * T;                                     \
        uint last = n_tok - 1 - t0;                                                            \
        /* As in MATMUL_MMK6: rows 16 warp + 2 p + lane / 16 for codes, 16 lanes a row, and a  \
           row to every 8 lanes for scales. */                                                 \
        uint ro[8], rs[4];                                                                     \
        const uint* xp[T / 32];                                                                \
        const float* dp[T / 32];                                                               \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < 8; p++) {                                                         \
            uint r = row0 + 16 * warp + 2 * p + lane / 16;                                     \
            ro[p] = (r < rows ? r : rows - 1) * row_bytes;                                     \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < 4; p++) {                                                         \
            uint r = row0 + 16 * warp + 4 * p + lane / 8;                                      \
            rs[p] = (r < rows ? r : rows - 1) * row_bytes;                                     \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / 32; p++) {                                                    \
            uint t = warp * (T / 8) + 4 * p + lane / 8;                                        \
            ulong tok = t0 + (t < last ? t : last);                                            \
            xp[p] = xq + tok * (cols / 4) + 4 * (lane % 8);                                    \
            dp[p] = xd + tok * (cols / 32);                                                    \
        }                                                                                      \
        float acc[T / 2];                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < T / 2; j++) acc[j] = 0;                                           \
        uint tx = lane % 16, up = lane / 16;                                                   \
        uint v0[8], sc[4];                                                                     \
        U128 xv[T / 32];                                                                       \
        F128 dv[T / 32];                                                                       \
        for (uint kh = k0; kh < k1; kh++) {                                                    \
            MMKF_READ_W(kh)                                                                    \
            MMK6_READ_X(kh, T)                                                                 \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 8; p++) {                                                     \
                /* Code word tx is block tx / 8, sub-block tx / 2 % 4, its half tx % 2: its    \
                   low nibbles are int8 word 16 (tx / 8) + 4 (tx / 2 % 4) + tx % 2 of the row, \
                   its high ones the word 2 after. The second row's lanes store their high     \
                   word first, so the two halves of the warp write different banks. */         \
                uint lo, hi;                                                                   \
                fp4x8(v0[p], &lo, &hi);                                                        \
                uint* wr = wq + (16 * warp + 2 * p + up) * MK_S + 16 * (tx / 8) +              \
                           4 * (tx / 2 % 4) + tx % 2;                                          \
                wr[2 * up] = up ? hi : lo;                                                     \
                wr[2 - 2 * up] = up ? lo : hi;                                                 \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < 4; p++)                                                       \
                ws[(16 * warp + 4 * p + lane / 8) * 8 + lane % 8] = ue4m3(sc[p]);              \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < T / 32; p++) {                                                \
                uint t = warp * (T / 8) + 4 * p + lane / 8;                                    \
                *(U128*)(tq + t * MK_S + 4 * (lane % 8)) = xv[p];                              \
                *(F128*)(td + t * 4) = dv[p];                                                  \
            }                                                                                  \
            __syncthreads();                                                                   \
            int a[NTX][8][2];                                                                  \
            F128 sa[NTX][2], sd[NTX][2];                                                       \
            _Pragma("unroll")                                                                  \
            for (uint n = 0; n < NTX; n++) {                                                   \
                uint r = rb + 16 * n;                                                          \
                const uint* am = wq + (r + lane % 8 + 8 * (lane / 8 % 2)) * MK_S;              \
                _Pragma("unroll")                                                              \
                for (uint g = 0; g < 8; g++) ldm2(am + 4 * g, a[n][g]);                        \
                _Pragma("unroll")                                                              \
                for (uint j = 0; j < 2; j++) {                                                 \
                    sa[n][j] = *(const F128*)(ws + (r + gi) * 8 + 4 * j);                      \
                    sd[n][j] = *(const F128*)(ws + (r + gi + 8) * 8 + 4 * j);                  \
                }                                                                              \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint o = 0; o < T / (8 * NTX); o++) {                                         \
                uint tb = 8 * NTX * o + tw, ta = tb + 2 * gj;                                  \
                if (tb > last) continue;                                                       \
                F128 d0 = *(const F128*)(td + ta * 4), d1 = *(const F128*)(td + ta * 4 + 4);   \
                float f[NTX][4];                                                               \
                _Pragma("unroll")                                                              \
                for (uint j = 0; j < 4 * NTX; j++) f[j / 4][j % 4] = 0;                        \
                _Pragma("unroll")                                                              \
                for (uint g = 0; g < 8; g += 2) {                                              \
                    int b0, b1;                                                                \
                    ldm1(tq + (tb + lane % 8) * MK_S + 4 * g, &b0);                            \
                    ldm1(tq + (tb + lane % 8) * MK_S + 4 * g + 4, &b1);                        \
                    _Pragma("unroll")                                                          \
                    for (uint n = 0; n < NTX; n++) {                                           \
                        int c[4] = {0, 0, 0, 0}, e[4] = {0, 0, 0, 0};                          \
                        float s0 = sa[n][g / 4].v[g % 4], s1 = sa[n][g / 4].v[g % 4 + 1];      \
                        float s2 = sd[n][g / 4].v[g % 4], s3 = sd[n][g / 4].v[g % 4 + 1];      \
                        mma16_s8(a[n][g][0], a[n][g][1], b0, c);                               \
                        mma16_s8(a[n][g + 1][0], a[n][g + 1][1], b1, e);                       \
                        float da = d0.v[g / 2], db = d1.v[g / 2];                              \
                        f[n][0] = fmaf(da, fmaf((float)c[0], s0, (float)e[0] * s1), f[n][0]);  \
                        f[n][1] = fmaf(db, fmaf((float)c[1], s0, (float)e[1] * s1), f[n][1]);  \
                        f[n][2] = fmaf(da, fmaf((float)c[2], s2, (float)e[2] * s3), f[n][2]);  \
                        f[n][3] = fmaf(db, fmaf((float)c[3], s2, (float)e[3] * s3), f[n][3]);  \
                    }                                                                          \
                }                                                                              \
                _Pragma("unroll")                                                              \
                for (uint n = 0; n < NTX; n++) {                                               \
                    float* ac = acc + 4 * (NTX * o + n);                                       \
                    _Pragma("unroll")                                                          \
                    for (uint i = 0; i < 4; i++) ac[i] = fmaf(scale, f[n][i], ac[i]);          \
                }                                                                              \
            }                                                                                  \
            __syncthreads();                                                                   \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < T / 2; j++) {                                                     \
            uint t = 8 * NTX * (j / 4 / NTX) + tw + 2 * gj + j % 2;                            \
            uint row = row0 + rb + 16 * (j / 4 % NTX) + gi + 8 * (j / 2 % 2);                  \
            if (t > last || row >= rows) continue;                                             \
            atomicAdd(y + y_off + (ulong)(t0 + t) * rows + row, acc[j]);                       \
        }                                                                                      \
        u += k1 - k0;                                                                          \
    }                                                                                          \
}
MATMUL_MMKF(mmk_nvfp4_t32, 32, 1)
MATMUL_MMKF(mmk_nvfp4_t64, 64, 2)
MATMUL_MMKF(mmk_nvfp4_t128, 128, 2)

MATMUL_MMK6(mmk_q6_k_t32, MMK_SIG, MMK_PRE, 0, 32, 1, 0)
MATMUL_MMK6(mmk_q6_k_t64, MMK_SIG, MMK_PRE, 0, 64, 2, 0)
MATMUL_MMK6(mmk_q6_k_t128, MMK_SIG, MMK_PRE, 0, 128, 2, 0)
MATMUL_MMK6(mmk_q6_k_id32, MMK_SIG_ID, MMK_PRE_ID, 1, 32, 1, 0)
MATMUL_MMK6(mmk_q6_k_id64, MMK_SIG_ID, MMK_PRE_ID, 1, 64, 2, 0)

// Causal attention in one kernel (flash attention): scores, softmax and the weighted sum of V
// for 64 query rows (tokens by the query heads of one KV head, as in attn_pv_h) without
// writing the scores out. A warp owns 16 rows: their queries stay in registers as f16, and
// each 32-position step of K and V, staged in f16, gives the warp's scores on tensor cores,
// a running maximum and sum per row (the sums rescaled when the maximum grows), and the
// products with V added into the row's results, which are divided by the sum at the end.
// Positions past those the block's last token sees are staged as zeros (V must not be NaN).
#define FA_KS 68  // words between staged rows of K
#define FA_VS 20  // words between staged rows of V^T (32 positions)
template <uint HD>
__device__ inline void attn_flash(const float* q, const float* kc, const float* vc, float* out,
                                  unsigned short* oh, uint half, uint n_head, uint n_kv,
                                  uint n_pos, uint kv_dim, float scale, uint n_tok) {
    __shared__ uint kt[32 * FA_KS];
    __shared__ uint vt[HD * FA_VS];
    const uint N4 = HD / 4, LOADS = 32 * N4 / 128;
    uint tid = threadIdx.x, g_n = n_head / n_kv, t0 = blockIdx.y * (64 / g_n);
    uint t_end = min(t0 + 64 / g_n, n_tok), limit = n_pos + t_end - 1;
    uint lane = tid % 32, warp = tid / 32, gi = lane / 4, gj = lane % 4;
    uint kvh = blockIdx.x, head0 = kvh * g_n;
    // The warp's rows gi and gi + 8: token, positions seen (1 for rows past the last token,
    // whose results are not written), and the query fragments of all of head_dim.
    uint rt[2], vis[2];
    uint qa[HD / 16][4];
    #pragma unroll
    for (uint h = 0; h < 2; h++) {
        uint r = 16 * warp + gi + 8 * h;
        rt[h] = t0 + r / g_n;
        vis[h] = rt[h] < n_tok ? n_pos + rt[h] : 1;
        const float* qr = q + ((ulong)rt[h] * n_head + head0 + r % g_n) * HD;
        #pragma unroll
        for (uint k = 0; k < HD / 16; k++) {
            float2 lo = make_float2(0, 0), hi = make_float2(0, 0);
            if (rt[h] < n_tok) {
                lo = *(const float2*)(qr + 16 * k + 2 * gj);
                hi = *(const float2*)(qr + 16 * k + 8 + 2 * gj);
            }
            qa[k][h] = f2h(lo.x) | ((uint)f2h(lo.y) << 16);
            qa[k][2 + h] = f2h(hi.x) | ((uint)f2h(hi.y) << 16);
        }
    }
    // The last position any row of this warp sees: later steps are all masked for it.
    uint w_last = t0 + (16 * warp + 15) / g_n;
    uint w_vis = n_pos + min(w_last, n_tok - 1);
    bool w_live = t0 + 16 * warp / g_n < n_tok;
    float sl = scale * 1.4426950408889634f;  // exp(x) = exp2(x log2 e)
    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0, 0};
    float acc[HD / 8][4];
    #pragma unroll
    for (uint o = 0; o < HD / 8; o++) acc[o][0] = acc[o][1] = acc[o][2] = acc[o][3] = 0;
    for (uint base = 0; base < limit; base += 32) {
        float4 kr[LOADS], vr[LOADS];
        #pragma unroll
        for (uint j = 0; j < LOADS; j++) {
            uint i = tid + j * 128, p = i / N4, d = 4 * (i % N4);
            ulong at = (ulong)(base + p) * kv_dim + kvh * HD + d;
            bool in = base + p < limit;
            kr[j] = in ? *(const float4*)(kc + at) : make_float4(0, 0, 0, 0);
            vr[j] = in ? *(const float4*)(vc + at) : make_float4(0, 0, 0, 0);
        }
        unsigned short* vh = (unsigned short*)vt;
        #pragma unroll
        for (uint j = 0; j < LOADS; j++) {
            uint i = tid + j * 128, p = i / N4, d = 4 * (i % N4);
            kt[p * FA_KS + d / 2] = f2h(kr[j].x) | ((uint)f2h(kr[j].y) << 16);
            kt[p * FA_KS + d / 2 + 1] = f2h(kr[j].z) | ((uint)f2h(kr[j].w) << 16);
            vh[d * 2 * FA_VS + p] = f2h(vr[j].x);
            vh[(d + 1) * 2 * FA_VS + p] = f2h(vr[j].y);
            vh[(d + 2) * 2 * FA_VS + p] = f2h(vr[j].z);
            vh[(d + 3) * 2 * FA_VS + p] = f2h(vr[j].w);
        }
        __syncthreads();
        if (w_live && base < w_vis) {
            float sc[4][4];
            #pragma unroll
            for (uint n = 0; n < 4; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0;
            #pragma unroll
            for (uint k = 0; k < HD / 16; k++) {
                #pragma unroll
                for (uint n = 0; n < 4; n++) {
                    const uint* bp = kt + (8 * n + gi) * FA_KS + 8 * k + gj;
                    mma16_f16(qa[k], bp[0], bp[4], sc[n]);
                }
            }
            float mx[2] = {NEG_INF, NEG_INF};
            #pragma unroll
            for (uint n = 0; n < 4; n++) {
                #pragma unroll
                for (uint e = 0; e < 4; e++) {
                    uint h = e / 2, p = base + 8 * n + 2 * gj + e % 2;
                    float v = p < vis[h] ? sc[n][e] * sl : NEG_INF;
                    sc[n][e] = v;
                    mx[h] = fmaxf(mx[h], v);
                }
            }
            float corr[2];
            #pragma unroll
            for (uint h = 0; h < 2; h++) {
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 1));
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 2));
                float mn = fmaxf(m[h], mx[h]);
                corr[h] = exp2f(m[h] - mn);
                m[h] = mn;
                l[h] *= corr[h];
            }
            #pragma unroll
            for (uint n = 0; n < 4; n++) {
                #pragma unroll
                for (uint e = 0; e < 4; e++) {
                    float pe = exp2f(sc[n][e] - m[e / 2]);
                    sc[n][e] = pe;
                    l[e / 2] += pe;
                }
            }
            #pragma unroll
            for (uint o = 0; o < HD / 8; o++) {
                acc[o][0] *= corr[0];
                acc[o][1] *= corr[0];
                acc[o][2] *= corr[1];
                acc[o][3] *= corr[1];
            }
            #pragma unroll
            for (uint kh = 0; kh < 2; kh++) {
                uint a[4] = {
                    f2h(sc[2 * kh][0]) | ((uint)f2h(sc[2 * kh][1]) << 16),
                    f2h(sc[2 * kh][2]) | ((uint)f2h(sc[2 * kh][3]) << 16),
                    f2h(sc[2 * kh + 1][0]) | ((uint)f2h(sc[2 * kh + 1][1]) << 16),
                    f2h(sc[2 * kh + 1][2]) | ((uint)f2h(sc[2 * kh + 1][3]) << 16),
                };
                #pragma unroll
                for (uint o = 0; o < HD / 8; o++) {
                    const uint* bp = vt + (8 * o + gi) * FA_VS + 8 * kh + gj;
                    mma16_f16(a, bp[0], bp[4], acc[o]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint h = 0; h < 2; h++) {
        l[h] += __shfl_xor_sync(0xffffffff, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffff, l[h], 2);
    }
    #pragma unroll
    for (uint h = 0; h < 2; h++) {
        uint r = 16 * warp + gi + 8 * h;
        if (rt[h] >= n_tok) continue;
        float inv = 1.0f / l[h];
        ulong row = ((ulong)rt[h] * n_head + head0 + r % g_n) * HD;
        #pragma unroll
        for (uint o = 0; o < HD / 8; o++) {
            #pragma unroll
            for (uint e = 0; e < 2; e++) {
                ulong at = row + 8 * o + 2 * gj + e;
                float v = acc[o][2 * h + e] * inv;
                out[at] = v;
                if (half) oh[at] = f2h(v);
            }
        }
    }
}

#define ATTN_FLASH(NAME, HD)                                                                   \
extern "C" __global__ void __launch_bounds__(128) NAME(                                        \
    const float* q, const float* kc, const float* vc, float* out, unsigned short* oh,          \
    uint half, uint n_head, uint n_kv, uint n_pos, uint kv_dim, float scale, uint n_tok) { PDL_WAIT();     \
    attn_flash<HD>(q, kc, vc, out, oh, half, n_head, n_kv, n_pos, kv_dim, scale, n_tok);       \
}
ATTN_FLASH(attn_flash_64, 64)
ATTN_FLASH(attn_flash_128, 128)
// attn_flash for head size 256 (Qwen4) with its sparse attention's mask: the same steps, VD of
// the HD values a block (grid z), the queries' fragments and all the sums not fitting in
// registers together. Kept apart from attn_flash: one template for both slowed the head-64
// kernel by 4-5% (Llama-3.2-1B pp2048).
#define FA_MASK_WORDS 2048  // the block's tokens' kept-block bits
template <uint HD, uint VD>
__device__ inline void attn_flash_masked(const float* q, const float* kc, const float* vc, float* out,
                                  unsigned short* oh, uint half, uint n_head, uint n_kv,
                                  uint n_pos, uint kv_dim, float scale, uint n_tok,
                                  const uint* sel, uint ratio, uint keep) {
    const uint KS = HD / 2 + 4;
    __shared__ uint kt[32 * KS];
    __shared__ uint vt[VD * FA_VS];
    __shared__ uint kept[FA_MASK_WORDS];
    const uint N4 = HD / 4, LOADS = 32 * N4 / 128, V4 = VD / 4, VLOADS = 32 * V4 / 128;
    const uint v0 = blockIdx.z * VD;
    uint tid = threadIdx.x, g_n = n_head / n_kv, t0 = blockIdx.y * (64 / g_n);
    uint t_end = min(t0 + 64 / g_n, n_tok), limit = n_pos + t_end - 1;
    uint lane = tid % 32, warp = tid / 32, gi = lane / 4, gj = lane % 4;
    uint kvh = blockIdx.x, head0 = kvh * g_n;
    // Each of the block's tokens' kept blocks, a bit each, `words` a token.
    uint words = ratio ? ((n_pos + n_tok) / ratio + 31) / 32 : 0;
    if (ratio) {
        uint ntb = t_end - t0;
        for (uint w = tid; w < ntb * words; w += 128) kept[w] = 0;
        __syncthreads();
        for (uint tt = 0; tt < ntb; tt++) {
            if ((n_pos + t0 + tt) / ratio <= keep) continue;
            const uint* sb = sel + (ulong)(t0 + tt) * keep;
            for (uint j = tid; j < keep; j += 128) atomicOr(&kept[tt * words + sb[j] / 32], 1u << sb[j] % 32);
        }
        __syncthreads();
    }
    // The warp's rows gi and gi + 8: token, positions seen (1 for rows past the last token,
    // whose results are not written), and the query fragments of all of head_dim.
    uint rt[2], vis[2], full[2];
    uint qa[HD / 16][4];
    #pragma unroll
    for (uint h = 0; h < 2; h++) {
        uint r = 16 * warp + gi + 8 * h;
        rt[h] = t0 + r / g_n;
        vis[h] = rt[h] < n_tok ? n_pos + rt[h] : 1;
        full[h] = ratio && vis[h] / ratio > keep ? vis[h] - vis[h] % ratio : 0;
        const float* qr = q + ((ulong)rt[h] * n_head + head0 + r % g_n) * HD;
        #pragma unroll
        for (uint k = 0; k < HD / 16; k++) {
            float2 lo = make_float2(0, 0), hi = make_float2(0, 0);
            if (rt[h] < n_tok) {
                lo = *(const float2*)(qr + 16 * k + 2 * gj);
                hi = *(const float2*)(qr + 16 * k + 8 + 2 * gj);
            }
            qa[k][h] = f2h(lo.x) | ((uint)f2h(lo.y) << 16);
            qa[k][2 + h] = f2h(hi.x) | ((uint)f2h(hi.y) << 16);
        }
    }
    // The last position any row of this warp sees: later steps are all masked for it.
    uint w_last = t0 + (16 * warp + 15) / g_n;
    uint w_vis = n_pos + min(w_last, n_tok - 1);
    bool w_live = t0 + 16 * warp / g_n < n_tok;
    float sl = scale * 1.4426950408889634f;  // exp(x) = exp2(x log2 e)
    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0, 0};
    float acc[VD / 8][4];
    #pragma unroll
    for (uint o = 0; o < VD / 8; o++) acc[o][0] = acc[o][1] = acc[o][2] = acc[o][3] = 0;
    unsigned short* vh = (unsigned short*)vt;
    auto stage_k = [&](float4 r, uint i) {
        uint p = i / N4, d = 4 * (i % N4);
        kt[p * KS + d / 2] = f2h(r.x) | ((uint)f2h(r.y) << 16);
        kt[p * KS + d / 2 + 1] = f2h(r.z) | ((uint)f2h(r.w) << 16);
    };
    auto stage_v = [&](float4 r, uint i) {
        uint p = i / V4, d = 4 * (i % V4);
        vh[d * 2 * FA_VS + p] = f2h(r.x);
        vh[(d + 1) * 2 * FA_VS + p] = f2h(r.y);
        vh[(d + 2) * 2 * FA_VS + p] = f2h(r.z);
        vh[(d + 3) * 2 * FA_VS + p] = f2h(r.w);
    };
    auto load_k = [&](uint base, uint i) {
        uint p = i / N4, d = 4 * (i % N4);
        ulong at = (ulong)(base + p) * kv_dim + kvh * HD + d;
        return base + p < limit ? *(const float4*)(kc + at) : make_float4(0, 0, 0, 0);
    };
    auto load_v = [&](uint base, uint i) {
        uint p = i / V4, d = 4 * (i % V4);
        ulong at = (ulong)(base + p) * kv_dim + kvh * HD + v0 + d;
        return base + p < limit ? *(const float4*)(vc + at) : make_float4(0, 0, 0, 0);
    };
    for (uint base = 0; base < limit; base += 32) {
        // A quarter of K's reads at a time, and V's: all of them would not fit in registers.
        #pragma unroll
        for (uint g = 0; g < 4; g++) {
            float4 kr[LOADS / 4], vr[VLOADS / 4];
            #pragma unroll
            for (uint j = 0; j < LOADS / 4; j++) kr[j] = load_k(base, tid + (g * LOADS / 4 + j) * 128);
            #pragma unroll
            for (uint j = 0; j < VLOADS / 4; j++) vr[j] = load_v(base, tid + (g * VLOADS / 4 + j) * 128);
            #pragma unroll
            for (uint j = 0; j < LOADS / 4; j++) stage_k(kr[j], tid + (g * LOADS / 4 + j) * 128);
            #pragma unroll
            for (uint j = 0; j < VLOADS / 4; j++) stage_v(vr[j], tid + (g * VLOADS / 4 + j) * 128);
        }
        __syncthreads();
        if (w_live && base < w_vis) {
            float sc[4][4];
            #pragma unroll
            for (uint n = 0; n < 4; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0;
            #pragma unroll
            for (uint k = 0; k < HD / 16; k++) {
                #pragma unroll
                for (uint n = 0; n < 4; n++) {
                    const uint* bp = kt + (8 * n + gi) * KS + 8 * k + gj;
                    mma16_f16(qa[k], bp[0], bp[4], sc[n]);
                }
            }
            float mx[2] = {NEG_INF, NEG_INF};
            #pragma unroll
            for (uint n = 0; n < 4; n++) {
                #pragma unroll
                for (uint e = 0; e < 4; e++) {
                    uint h = e / 2, p = base + 8 * n + 2 * gj + e % 2;
                    float v = p < vis[h] ? sc[n][e] * sl : NEG_INF;
                    if (p < full[h]) {
                        uint b = p / ratio, tl = rt[h] - t0;
                        if (!(kept[tl * words + b / 32] >> (b % 32) & 1)) v = NEG_INF;
                    }
                    sc[n][e] = v;
                    mx[h] = fmaxf(mx[h], v);
                }
            }
            float corr[2];
            #pragma unroll
            for (uint h = 0; h < 2; h++) {
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 1));
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 2));
                float mn = fmaxf(m[h], mx[h]);
                // A masked row may have seen nothing yet: no rescaling then.
                corr[h] = mn == NEG_INF ? 1.0f : exp2f(m[h] - mn);
                m[h] = mn;
                l[h] *= corr[h];
            }
            #pragma unroll
            for (uint n = 0; n < 4; n++) {
                #pragma unroll
                for (uint e = 0; e < 4; e++) {
                    float pe = sc[n][e] == NEG_INF ? 0.0f : exp2f(sc[n][e] - m[e / 2]);
                    sc[n][e] = pe;
                    l[e / 2] += pe;
                }
            }
            #pragma unroll
            for (uint o = 0; o < VD / 8; o++) {
                acc[o][0] *= corr[0];
                acc[o][1] *= corr[0];
                acc[o][2] *= corr[1];
                acc[o][3] *= corr[1];
            }
            #pragma unroll
            for (uint kh = 0; kh < 2; kh++) {
                uint a[4] = {
                    f2h(sc[2 * kh][0]) | ((uint)f2h(sc[2 * kh][1]) << 16),
                    f2h(sc[2 * kh][2]) | ((uint)f2h(sc[2 * kh][3]) << 16),
                    f2h(sc[2 * kh + 1][0]) | ((uint)f2h(sc[2 * kh + 1][1]) << 16),
                    f2h(sc[2 * kh + 1][2]) | ((uint)f2h(sc[2 * kh + 1][3]) << 16),
                };
                #pragma unroll
                for (uint o = 0; o < VD / 8; o++) {
                    const uint* bp = vt + (8 * o + gi) * FA_VS + 8 * kh + gj;
                    mma16_f16(a, bp[0], bp[4], acc[o]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint h = 0; h < 2; h++) {
        l[h] += __shfl_xor_sync(0xffffffff, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffff, l[h], 2);
    }
    #pragma unroll
    for (uint h = 0; h < 2; h++) {
        uint r = 16 * warp + gi + 8 * h;
        if (rt[h] >= n_tok) continue;
        float inv = 1.0f / l[h];
        ulong row = ((ulong)rt[h] * n_head + head0 + r % g_n) * HD;
        #pragma unroll
        for (uint o = 0; o < VD / 8; o++) {
            #pragma unroll
            for (uint e = 0; e < 2; e++) {
                ulong at = row + v0 + 8 * o + 2 * gj + e;
                float v = acc[o][2 * h + e] * inv;
                out[at] = v;
                if (half) oh[at] = f2h(v);
            }
        }
    }
}

// Head size 256 (Qwen4), with its sparse attention's mask: half the values a block (grid z).
extern "C" __global__ void __launch_bounds__(128) attn_flash_256(
    const float* q, const float* kc, const float* vc, float* out, unsigned short* oh, uint half,
    uint n_head, uint n_kv, uint n_pos, uint kv_dim, float scale, uint n_tok, const uint* sel,
    uint ratio, uint keep) { PDL_WAIT();
    attn_flash_masked<256, 128>(q, kc, vc, out, oh, half, n_head, n_kv, n_pos, kv_dim, scale,
                               n_tok, sel, ratio, keep);
}
// `delta_net` over a prompt chunk on bf16 tensor cores, llama.cpp's schedule (its
// `gdn_single`): a block of 8 warps per (value head, DM_V of its state columns) takes the
// tokens DM_C at a time, its part of the state held in the warps' accumulators throughout.
// With g_t the cumulative log decay from the chunk's start and S0 the state there:
// delta_t = beta_t (v_t - e^g_t k_t S0); (I + A) X = delta with A[t][s] = beta_t
// e^(g_t - g_s) k_t.k_s for s < t (forward substitution, in f32); o_t = e^g_t q_t S0 +
// sum over s <= t of e^(g_t - g_s) q_t.k_s X_s; the next S = e^g_last S0 + sum over s of
// e^(g_last - g_s) k_s X_s^T. Each product splits its operands into a bf16 and the bf16 of
// what that left, and adds three products (hi hi, hi lo, lo hi), close to f32. dk is DM_D.
// On the RTX 5090 the CUDA-core form (`delta_prep`, `delta_chunks`) took 360 us a 512-token
// chunk's layer of Qwen4; llama.cpp's took 99.
#define DM_C 16
#define DM_V 32
#define DM_D 128
#define DM_P 4

// The bf16 pair of (a, b), a in the low half; and the bf16 pair of what that left of them.
__device__ inline void bf_split(float a, float b, uint& hi, uint& lo) {
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(b), "f"(a));
    float ra = a - __uint_as_float(hi << 16), rb = b - __uint_as_float(hi & 0xffff0000u);
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(rb), "f"(ra));
}

__device__ inline void mma16_bf16(const uint* a, uint b0, uint b1, float* c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// c (a 16 x 8 tile: lane 4i + j holds rows i and i + 8, columns 2j and 2j + 1) += A B over K,
// A(m, k) and B(k, n) read through the accessors.
template <int K, class FA, class FB>
__device__ inline void dm_product(float* c, FA A, FB B) {
    uint lane = threadIdx.x % 32, g = lane / 4, q = 2 * (lane % 4);
#pragma unroll
    for (int k0 = 0; k0 < K; k0 += 16) {
        uint ah[4], al[4], bh[2], bl[2];
        bf_split(A(g, k0 + q), A(g, k0 + q + 1), ah[0], al[0]);
        bf_split(A(g + 8, k0 + q), A(g + 8, k0 + q + 1), ah[1], al[1]);
        bf_split(A(g, k0 + q + 8), A(g, k0 + q + 9), ah[2], al[2]);
        bf_split(A(g + 8, k0 + q + 8), A(g + 8, k0 + q + 9), ah[3], al[3]);
        bf_split(B(k0 + q, g), B(k0 + q + 1, g), bh[0], bl[0]);
        bf_split(B(k0 + q + 8, g), B(k0 + q + 9, g), bh[1], bl[1]);
        mma16_bf16(al, bh[0], bh[1], c);
        mma16_bf16(ah, bl[0], bl[1], c);
        mma16_bf16(ah, bh[0], bh[1], c);
    }
}

extern "C" __global__ void __launch_bounds__(256) delta_mma(
    const float* qkv, ulong qkv_off, const float* ba, ulong ba_off, const float* dt_bias,
    const float* a, float* S, float* o, ulong o_off, uint n, uint n_k, uint n_v, uint ch,
    float eps, float scale) { PDL_WAIT();
    __shared__ float qs[DM_C][DM_D + DM_P], ks[DM_C][DM_D + DM_P], ss[DM_D][DM_V + DM_P];
    __shared__ float lw[DM_C][DM_C + 1], pp[DM_C][DM_C + 1];
    __shared__ float dl[DM_C][DM_V + 1], base[DM_C][DM_V + 1], lg[DM_C], bt[DM_C];
    uint tid = threadIdx.x, warp = tid / 32, lane = tid % 32, gq = lane / 4, q2 = 2 * (lane % 4);
    uint h = blockIdx.x / (DM_D / DM_V), v0 = (blockIdx.x % (DM_D / DM_V)) * DM_V;
    uint kh = h % n_k;
    float* Sh = S + (ulong)h * DM_D * DM_D + v0;
    // Warp w's state tiles: w, w + 8, w + 16, w + 24 of the 8 x 4 tiles of 16 rows by 8.
    float st[4][4];
#pragma unroll
    for (uint j = 0; j < 4; j++) {
        uint ti = warp + 8 * j, r = (ti / 4) * 16 + gq, c = (ti % 4) * 8 + q2;
        st[j][0] = Sh[(ulong)r * DM_D + c];
        st[j][1] = Sh[(ulong)r * DM_D + c + 1];
        st[j][2] = Sh[(ulong)(r + 8) * DM_D + c];
        st[j][3] = Sh[(ulong)(r + 8) * DM_D + c + 1];
    }
    const float al_bias = dt_bias[h], a_h = a[h];
    for (uint t0 = 0; t0 < n; t0 += DM_C) {
        uint valid = min((uint)DM_C, n - t0);
        {
            // q and k of a token over 16 threads, 8 dims each: unit length, q times scale.
            uint t = tid / 16, p = 8 * (tid % 16);
            bool on = t < valid;
            const float* row = qkv + qkv_off + (ulong)(t0 + (on ? t : 0)) * ch;
            float qv[8], kv[8], sq = 0, sk = 0;
#pragma unroll
            for (uint d = 0; d < 8; d++) {
                qv[d] = on ? row[kh * DM_D + p + d] : 0.0f;
                kv[d] = on ? row[(n_k + kh) * DM_D + p + d] : 0.0f;
                sq += qv[d] * qv[d];
                sk += kv[d] * kv[d];
            }
#pragma unroll
            for (int m = 8; m > 0; m >>= 1) {
                sq += __shfl_xor_sync(0xffffffff, sq, m);
                sk += __shfl_xor_sync(0xffffffff, sk, m);
            }
            float rq = rsqrtf(sq + eps) * scale, rk = rsqrtf(sk + eps);
#pragma unroll
            for (uint d = 0; d < 8; d++) {
                qs[t][p + d] = qv[d] * rq;
                ks[t][p + d] = kv[d] * rk;
            }
        }
        if (warp == 0) {
            // beta and the cumulative log decay; tokens past n add nothing.
            float l = 0, b = 0;
            if (lane < valid) {
                const float* bb = ba + ba_off + (ulong)(t0 + lane) * 2 * n_v;
                b = 1.0f / (1.0f + expf(-bb[h]));
                float al = bb[n_v + h] + al_bias;
                l = (al > 20.0f ? al : logf(1.0f + expf(al))) * a_h;
            }
#pragma unroll
            for (int m = 1; m < DM_C; m <<= 1) {
                float u = __shfl_up_sync(0xffffffff, l, m);
                if (lane >= (uint)m) l += u;
            }
            if (lane < DM_C) {
                lg[lane] = l;
                bt[lane] = b;
            }
        }
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint ti = warp + 8 * j, r = (ti / 4) * 16 + gq, c = (ti % 4) * 8 + q2;
            ss[r][c] = st[j][0];
            ss[r][c + 1] = st[j][1];
            ss[r + 8][c] = st[j][2];
            ss[r + 8][c + 1] = st[j][3];
        }
        __syncthreads();
        {
            // Warps 0-3: q S, 4-7: k S, 8 columns each.
            uint c0 = (warp % 4) * 8;
            bool isq = warp < 4;
            float acc[4] = {0, 0, 0, 0};
            auto bs = [&](uint k, uint nn) { return ss[k][c0 + nn]; };
            if (isq)
                dm_product<DM_D>(acc, [&](uint m, uint k) { return qs[m][k]; }, bs);
            else
                dm_product<DM_D>(acc, [&](uint m, uint k) { return ks[m][k]; }, bs);
            const float* vrow = qkv + qkv_off + 2 * n_k * DM_D + h * DM_D + v0;
#pragma unroll
            for (uint e = 0; e < 4; e++) {
                uint t = gq + 8 * (e / 2), v = c0 + q2 + e % 2;
                float dec = expf(lg[t]);
                if (isq) {
                    base[t][v] = dec * acc[e];
                } else {
                    float vv = t < valid ? vrow[(ulong)(t0 + t) * ch + v] : 0.0f;
                    dl[t][v] = bt[t] * (vv - dec * acc[e]);
                }
            }
        }
        if (warp < 4) {
            // Warps 0-1: k k^T, 2-3: q k^T, 8 columns each.
            bool gram = warp < 2;
            uint c0 = (warp % 2) * 8;
            float acc[4] = {0, 0, 0, 0};
            auto bk = [&](uint k, uint nn) { return ks[c0 + nn][k]; };
            if (gram)
                dm_product<DM_D>(acc, [&](uint m, uint k) { return ks[m][k]; }, bk);
            else
                dm_product<DM_D>(acc, [&](uint m, uint k) { return qs[m][k]; }, bk);
#pragma unroll
            for (uint e = 0; e < 4; e++) {
                uint rr = gq + 8 * (e / 2), cc = c0 + q2 + e % 2;
                float v = rr < valid && cc <= rr ? acc[e] * expf(lg[rr] - lg[cc]) : 0.0f;
                if (gram)
                    lw[rr][cc] = cc < rr ? v * bt[rr] : 0.0f;
                else
                    pp[rr][cc] = v;
            }
        }
        __syncthreads();
        if (warp == 0) {
            // X by forward substitution, a lane per column.
            float x[DM_C];
#pragma unroll
            for (uint t = 0; t < DM_C; t++) {
                float s = dl[t][lane];
#pragma unroll
                for (uint u = 0; u < t; u++) s -= lw[t][u] * x[u];
                x[t] = s;
                dl[t][lane] = s;
            }
        }
        __syncthreads();
        for (uint e = tid; e < DM_C * DM_V; e += 256) {
            uint t = e / DM_V, v = e % DM_V;
            float out = base[t][v];
            for (uint s = 0; s <= t; s++) out += pp[t][s] * dl[s][v];
            if (t < valid) o[o_off + (ulong)(t0 + t) * n_v * DM_D + h * DM_D + v0 + v] = out;
        }
        __syncthreads();
        float last = lg[DM_C - 1];
        for (uint e = tid; e < DM_C * DM_V; e += 256) {
            uint t = e / DM_V, v = e % DM_V;
            dl[t][v] *= expf(last - lg[t]);
        }
        __syncthreads();
        float dec = expf(last);
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint ti = warp + 8 * j, r = (ti / 4) * 16, c = (ti % 4) * 8;
#pragma unroll
            for (uint e = 0; e < 4; e++) st[j][e] *= dec;
            dm_product<DM_C>(st[j], [&](uint m, uint k) { return ks[k][r + m]; },
                             [&](uint k, uint nn) { return dl[k][c + nn]; });
        }
        __syncthreads();
    }
#pragma unroll
    for (uint j = 0; j < 4; j++) {
        uint ti = warp + 8 * j, r = (ti / 4) * 16 + gq, c = (ti % 4) * 8 + q2;
        Sh[(ulong)r * DM_D + c] = st[j][0];
        Sh[(ulong)r * DM_D + c + 1] = st[j][1];
        Sh[(ulong)(r + 8) * DM_D + c] = st[j][2];
        Sh[(ulong)(r + 8) * DM_D + c + 1] = st[j][3];
    }
}

#else  // the tensor-core kernels of the second compile
// Tile loading reads everything it needs from global memory into registers before it stores
// anything: a warp waits for a read only when it uses the result, so the reads of all its rows
// are in flight together. With a store after each read they took one memory latency per row.
#define MA_ROWP(R) (w + sb_off + (ulong)(row0 + (R) < rows ? row0 + (R) : rows - 1) * row_bytes)

// K32: one scale per 32 weights (Q4_K, with an offset wm), so a step covers 32 columns and a
// row's half super-block takes 16 lanes; otherwise 16 columns and 32 lanes (Q6_K, no offset).
// Weights are ws * q - wm.
#define MATMUL_MMA(NAME, SB_BYTES, K32, T)                                                           \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, const uint* xq, const float* xd,  \
                                const float* xs, float* y, ulong y_off, uint rows, uint cols,  \
                                uint row_bytes, uint n_tok, uint parts) { PDL_WAIT();          \
    const uint NG = K32 ? 4 : 8, NP = MA_R / MA_NW / (K32 ? 2 : 1), NT = T / MA_NW;         \
    uint acc_on = parts, ntt = (n_tok + T - 1) / T, part = blockIdx.y / ntt;             \
    if (!parts) parts = 1;                                                                     \
    const bool DIRECT = K32 && T <= 16;                                                        \
    __shared__ uint wq[DIRECT ? 1 : MA_R * MA_S];                                              \
    __shared__ uint tq[T * MA_S];                                                           \
    __shared__ float ws[DIRECT ? 1 : MA_R * (K32 ? 4 : 8)];                                    \
    __shared__ float wm[K32 && !DIRECT ? MA_R * 4 : 1];                                        \
    __shared__ float td[T * 4];                                                             \
    __shared__ float ts[K32 ? T * 4 : 1];                                                   \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint gi = lane / 4, gj = lane % 4;                                                         \
    uint row0 = blockIdx.x * MA_R, t0 = blockIdx.y % ntt * T;                               \
    uint last = n_tok - 1 - t0;                                                                \
    uint ra = 16 * (warp % MA_RG) + gi, ow = warp / MA_RG;                                     \
    float acc[4 * MA_NO(T)];                                                                      \
    _Pragma("unroll")                                                                          \
    for (uint j = 0; j < 4 * MA_NO(T); j++) acc[j] = 0;                                           \
    for (uint kh = part * (cols / 128) / parts; kh < (part + 1) * (cols / 128) / parts; kh++) {\
        ulong sb_off = w_off + (ulong)(kh / 2) * SB_BYTES;                                     \
        uint hf = kh % 2;                                                                      \
        uint v0[16], v1[16], w2[8], w3[8];                                                     \
        int a[8][4];                                                                           \
        float sa[8], sb[8], ma[8], mb[8];                                                      \
        if (DIRECT) {                                                                          \
            /* A warp's rows are its own: each lane reads its operands from the matrix. */     \
            const uchar* rb[2] = {MA_ROWP(ra), MA_ROWP(ra + 8)};                               \
            _Pragma("unroll")                                                                  \
            for (uint i = 0; i < 8; i++)                                                       \
                v0[i] = u32e(rb[i % 2] + 16 + 64 * hf + 32 * (i / 4) + 16 * (i / 2 % 2) + 4 * gj);\
            _Pragma("unroll")                                                                  \
            for (uint i = 0; i < 8; i++) v1[i] = u32e(rb[i % 2] + 4 * (i / 2));                \
            _Pragma("unroll")                                                                  \
            for (uint i = 0; i < 8; i++) {                                                     \
                /* Low nibbles are sub-block 2 (i / 4), high the next; columns 16 (i / 2 % 2).. */\
                a[2 * (i / 4)][i % 2 + 2 * (i / 2 % 2)] = v0[i] & 0x0F0F0F0Fu;                 \
                a[2 * (i / 4) + 1][i % 2 + 2 * (i / 2 % 2)] = (v0[i] >> 4) & 0x0F0F0F0Fu;      \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint i = 0; i < 8; i++) {                                                     \
                /* Sub-block 4 hf + l of row i % 2: bytes l, 4 + l and 8 + l of the 12. */     \
                uint r = i % 2, l = i / 2;                                                     \
                uint b0 = (v1[2 + r] >> 8 * l) & 255, b1 = (v1[4 + r] >> 8 * l) & 255;         \
                uint b2 = (v1[6 + r] >> 8 * l) & 255;                                          \
                uint sc = hf ? (b2 & 0xF) | ((b0 >> 6) << 4) : b0 & 63;                        \
                uint mn = hf ? (b2 >> 4) | ((b1 >> 6) << 4) : b1 & 63;                         \
                (r ? sb : sa)[l] = h_bits(v1[r] & 0xFFFF) * (float)sc;                         \
                (r ? mb : ma)[l] = h_bits(v1[r] >> 16) * (float)mn;                            \
            }                                                                                  \
        } else if (K32) {                                                                      \
            uint l = lane % 16, rl = 2 * warp + lane / 16;                                     \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < NP; p++)                                                      \
                v0[p] = u32e(MA_ROWP(rl + p * 2 * MA_NW) + 16 + 64 * hf + 4 * l);              \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < NP; p++) {                                                    \
                uint* wr = wq + (rl + p * 2 * MA_NW) * MA_S + 16 * (l / 8) + l % 8;            \
                wr[0] = v0[p] & 0x0F0F0F0Fu; /* low nibbles: sub-block 2 (l / 8) */            \
                wr[8] = (v0[p] >> 4) & 0x0F0F0F0Fu;                                            \
            }                                                                                  \
            if (l < 4) {                                                                       \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < NP; p++) {                                                \
                    const uchar* b = MA_ROWP(rl + p * 2 * MA_NW);                              \
                    v0[p] = u32e(b);                                                           \
                    v1[p] = u32e(b + 4);                                                       \
                    w2[p] = u32e(b + 8);                                                       \
                    w3[p] = u32e(b + 12);                                                      \
                }                                                                              \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < NP; p++) {                                                \
                    /* Sub-block 4 hf + l: bytes l, 4 + l and 8 + l of the 12 scale bytes. */  \
                    uint b0 = (v1[p] >> 8 * l) & 255, b1 = (w2[p] >> 8 * l) & 255;             \
                    uint b2 = (w3[p] >> 8 * l) & 255;                                          \
                    uint sc = hf ? (b2 & 0xF) | ((b0 >> 6) << 4) : b0 & 63;                    \
                    uint mn = hf ? (b2 >> 4) | ((b1 >> 6) << 4) : b1 & 63;                     \
                    uint r = rl + p * 2 * MA_NW;                                               \
                    ws[r * 4 + l] = h_bits(v0[p] & 0xFFFF) * (float)sc;                        \
                    wm[K32 ? r * 4 + l : 0] = h_bits(v0[p] >> 16) * (float)mn;                 \
                }                                                                              \
            }                                                                                  \
        } else {                                                                               \
            uint k = lane / 8, i = 4 * (lane % 8);                                             \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < NP; p++) {                                                    \
                const uchar* b = MA_ROWP(warp + p * MA_NW);                                    \
                v0[p] = u32e(b + 64 * hf + 32 * (k % 2) + i);                                  \
                v1[p] = u32e(b + 128 + 32 * hf + i);                                           \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < NP; p++)                                                      \
                wq[(warp + p * MA_NW) * MA_S + lane] = word_q6_k(v0[p], v1[p], k);          \
            if (lane < 8) {                                                                    \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < NP; p++) {                                                \
                    const uchar* b = MA_ROWP(warp + p * MA_NW);                                \
                    v0[p] = u16(b + 208);                                                      \
                    v1[p] = (uint)(int)((const signed char*)b)[192 + 8 * hf + lane];           \
                }                                                                              \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < NP; p++)                                                  \
                    ws[(warp + p * MA_NW) * 8 + lane] = h_bits(v0[p]) * (float)(int)v1[p];     \
            }                                                                                  \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < NT; p++) {                                                        \
            uint t = warp + p * MA_NW;                                                         \
            v0[p] = xq[(ulong)(t0 + (t < last ? t : last)) * (cols / 4) + kh * 32 + lane];     \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < NT; p++) tq[(warp + p * MA_NW) * MA_S + lane] = v0[p];            \
        if (lane < 4) {                                                                        \
            float f0[16], f1[16], f2[16];                                                      \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < NT; p++) {                                                    \
                uint t = warp + p * MA_NW;                                                     \
                ulong tok = t0 + (t < last ? t : last);                                        \
                f0[p] = xd[tok * (cols / 32) + kh * 4 + lane];                                 \
                f1[p] = K32 ? xs[tok * (cols / 16) + kh * 8 + 2 * lane] : 0;                   \
                f2[p] = K32 ? xs[tok * (cols / 16) + kh * 8 + 2 * lane + 1] : 0;               \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < NT; p++) {                                                    \
                uint t = warp + p * MA_NW;                                                     \
                td[t * 4 + lane] = f0[p];                                                      \
                if (K32) ts[t * 4 + lane] = f1[p] + f2[p];                                     \
            }                                                                                  \
        }                                                                                      \
        __syncthreads();                                                                       \
        {                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint g = 0; g < (DIRECT ? 0 : NG); g++) {                                         \
            const uint* ap = wq + ra * MA_S + (K32 ? 8 : 4) * g + gj;                          \
            a[g][0] = ap[0];                                                                   \
            a[g][1] = ap[8 * MA_S];                                                            \
            a[g][2] = K32 ? ap[4] : 0;                                                         \
            a[g][3] = K32 ? ap[8 * MA_S + 4] : 0;                                              \
            sa[g] = ws[ra * NG + g];                                                           \
            sb[g] = ws[(ra + 8) * NG + g];                                                     \
            ma[g] = K32 ? wm[ra * NG + g] : 0;                                                 \
            mb[g] = K32 ? wm[(ra + 8) * NG + g] : 0;                                           \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint o = 0; o < MA_NO(T); o++) {                                                     \
            uint tb = (o * (MA_NW / MA_RG) + ow) * 8, ta = tb + 2 * gj;                        \
            if (tb > last) continue;                                                           \
            _Pragma("unroll")                                                                  \
            for (uint g = 0; g < NG; g++) {                                                    \
                const uint* bp = tq + (tb + gi) * MA_S + (K32 ? 8 : 4) * g + gj;               \
                uint di = K32 ? g : g / 2;                                                     \
                float d0 = td[ta * 4 + di], d1 = td[(ta + 1) * 4 + di];                        \
                int c[4] = {0, 0, 0, 0};                                                       \
                if (K32) mma32_s8(a[g][0], a[g][1], a[g][2], a[g][3], bp[0], bp[4], c);        \
                else mma16_s8(a[g][0], a[g][1], bp[0], c);                                     \
                acc[4 * o] += sa[g] * d0 * (float)c[0];                                        \
                acc[4 * o + 1] += sa[g] * d1 * (float)c[1];                                    \
                acc[4 * o + 2] += sb[g] * d0 * (float)c[2];                                    \
                acc[4 * o + 3] += sb[g] * d1 * (float)c[3];                                    \
                if (K32) {                                                                     \
                    float s0 = ts[ta * 4 + g], s1 = ts[(ta + 1) * 4 + g];                      \
                    acc[4 * o] -= ma[g] * s0;                                                  \
                    acc[4 * o + 1] -= ma[g] * s1;                                              \
                    acc[4 * o + 2] -= mb[g] * s0;                                              \
                    acc[4 * o + 3] -= mb[g] * s1;                                              \
                }                                                                              \
            }                                                                                  \
        }                                                                                      \
        }                                                                                      \
        __syncthreads();                                                                       \
    }                                                                                          \
    _Pragma("unroll")                                                                          \
    for (uint j = 0; j < 4 * MA_NO(T); j++) {                                                     \
        uint t = (j / 4 * (MA_NW / MA_RG) + ow) * 8 + 2 * gj + j % 2;                          \
        uint row = row0 + ra + 8 * (j / 2 % 2);                                                \
        if (t > last || row >= rows) continue;                                                 \
        if (acc_on) atomicAdd(y + y_off + (ulong)(t0 + t) * rows + row, acc[j]);               \
        else y[y_off + (ulong)(t0 + t) * rows + row] = acc[j];                                 \
    }                                                                                          \
}

MATMUL_MMA(mma_q4_k, 144, 1, 64)
MATMUL_MMA(mma_q6_k, 210, 0, 64)
MATMUL_MMA(mma_q4_k_t32, 144, 1, 32)
MATMUL_MMA(mma_q6_k_t32, 210, 0, 32)
MATMUL_MMA(mma_q4_k_t16, 144, 1, 16)
MATMUL_MMA(mma_q6_k_t16, 210, 0, 16)

// y = W x for n_tok tokens, W and x in f16 (rows of cols, a multiple of GE_K). A block of NW
// warps takes R rows and T tokens, GE_K columns at a time through shared memory; a warp owns
// 16 rows, holds their weights in registers and runs them against 8 octets of tokens. Rows
// and tokens lie GE_S words apart so a warp's loads fall in different banks. Tiles are copied
// 16 bytes at a time, every read issued before the first store (see MATMUL_MMA): thread i
// takes words 4 (i % 8).. of rows and tokens i / 8 + 4 NW p.
//
// More tokens per block means fewer reads of the weights, but a matrix of few rows then has
// too few blocks to occupy the GPU, which costs more: the caller picks. Blocks of 32 rows or
// 256 tokens were slower on an A100, and so are those of 128 rows unless about as many run
// as the GPU holds (docs/benchmarks.md). For that the columns can be split too: the grid is
// `parts` times as deep in tokens, block y takes token tile y % ntt and part y / ntt of the
// column steps, and each adds its sums into y (`acc`), which the caller has set. That is a
// kernel of its own (ACC): an atomic add costs these blocks nothing measurable, but the
// choices made at run time made the other kernels 4-8% slower. It also takes a range of the
// rows: `rows` of them from `base`, of a y with `ldy` rows a token.
#define GE_K 64
#define GE_S 36
struct __attribute__((aligned(16))) V128 {
    uint v[4];
};
#define GEMM_F16(NAME, R, T, NW, RG, ACC)                                                         \
extern "C" __global__ void NAME(const uint* wh, const uint* xh, float* y, ulong y_off,         \
                                uint rows, uint cols, uint n_tok, uint parts, uint base,       \
                                uint ldy, uint acc) { PDL_WAIT();                              \
    const uint NRG = R / (16 * RG), NWG = NW / NRG, NO = T / 8 / NWG;                          \
    if (!ACC) parts = 1, base = 0, ldy = rows, acc = 0;                                        \
    __shared__ uint wt[R * GE_S];                                                              \
    __shared__ uint xt[T * GE_S];                                                              \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint gi = lane / 4, gj = lane % 4;                                                         \
    uint ntt = (n_tok + T - 1) / T, part = ACC ? blockIdx.y / ntt : 0, steps = cols / GE_K;    \
    uint row0 = blockIdx.x * R, t0 = (ACC ? blockIdx.y % ntt : blockIdx.y) * T;                \
    uint last = n_tok - 1 - t0, kw = cols / 2;                                                 \
    uint ra = 16 * RG * (warp % NRG) + gi, ow = warp / NRG;                                    \
    uint tr = threadIdx.x / 8, tw = 4 * (threadIdx.x % 8);                                     \
    float c[RG][T / 8 / (NW / (R / (16 * RG)))][4];                                            \
    _Pragma("unroll")                                                                          \
    for (uint g = 0; g < RG; g++)                                                              \
        _Pragma("unroll")                                                                      \
        for (uint o = 0; o < NO; o++) c[g][o][0] = c[g][o][1] = c[g][o][2] = c[g][o][3] = 0;   \
    for (uint ks = part * steps / parts; ks < (part + 1) * steps / parts; ks++) {              \
        V128 v[8];                                                                             \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < R / (4 * NW); p++) {                                              \
            uint r = row0 + tr + 4 * NW * p;                                                   \
            r = base + (r < rows ? r : rows - 1);                                              \
            v[p] = *(const V128*)(wh + (ulong)r * kw + ks * (GE_K / 2) + tw);                  \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < R / (4 * NW); p++)                                                \
            *(V128*)(wt + (tr + 4 * NW * p) * GE_S + tw) = v[p];                               \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / (4 * NW); p++) {                                              \
            uint t = tr + 4 * NW * p;                                                          \
            v[p] = *(const V128*)(xh + (ulong)(t0 + (t < last ? t : last)) * kw + ks * (GE_K / 2) + tw); \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / (4 * NW); p++)                                                \
            *(V128*)(xt + (tr + 4 * NW * p) * GE_S + tw) = v[p];                               \
        __syncthreads();                                                                       \
        uint a[RG][GE_K / 16][4];                                                              \
        _Pragma("unroll")                                                                      \
        for (uint g = 0; g < RG; g++)                                                          \
            _Pragma("unroll")                                                                  \
            for (uint k = 0; k < GE_K / 16; k++) {                                             \
                const uint* ap = wt + (ra + 16 * g) * GE_S + 8 * k + gj;                       \
                a[g][k][0] = ap[0];                                                            \
                a[g][k][1] = ap[8 * GE_S];                                                     \
                a[g][k][2] = ap[4];                                                            \
                a[g][k][3] = ap[8 * GE_S + 4];                                                 \
            }                                                                                  \
        _Pragma("unroll")                                                                      \
        for (uint o = 0; o < NO; o++) {                                                        \
            uint tb = (NWG * o + ow) * 8;                                                      \
            if (tb > last) continue;                                                           \
            _Pragma("unroll")                                                                  \
            for (uint k = 0; k < GE_K / 16; k++) {                                             \
                const uint* bp = xt + (tb + gi) * GE_S + 8 * k + gj;                           \
                uint b0 = bp[0], b1 = bp[4];                                                   \
                _Pragma("unroll")                                                              \
                for (uint g = 0; g < RG; g++) mma16_f16(a[g][k], b0, b1, c[g][o]);             \
            }                                                                                  \
        }                                                                                      \
        __syncthreads();                                                                       \
    }                                                                                          \
    _Pragma("unroll")                                                                          \
    for (uint g = 0; g < RG; g++)                                                              \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < 4 * NO; j++) {                                                    \
            uint t = (NWG * (j / 4) + ow) * 8 + 2 * gj + j % 2;                                \
            uint row = row0 + ra + 16 * g + 8 * (j / 2 % 2);                                   \
            if (t > last || row >= rows) continue;                                             \
            float* out = y + y_off + (ulong)(t0 + t) * ldy + base + row;                       \
            if (acc)                                                                           \
                atomicAdd(out, c[g][j / 4][j % 4]);                                            \
            else                                                                               \
                *out = c[g][j / 4][j % 4];                                                     \
        }                                                                                      \
}

GEMM_F16(gemm_f16_64x64, 64, 64, 8, 1, 0)
// Four warps of four row groups each, so a read of the token tile feeds four products: 14-20%
// faster on an A100 than eight warps of one group, 5-7% than four of two.
GEMM_F16(gemm_f16_64x128, 64, 128, 4, 4, 0)
// A warp of 64 rows by 64 tokens: where the column parts fill the GPU (`gemm_parts`).
GEMM_F16(gemm_f16_128x128, 128, 128, 4, 4, 1)

// Eight bytes at any address, as two aligned reads (so up to 8 bytes past the end are read;
// the weights end in slack for that).
__device__ inline ulong ld8(const uchar* p) {
    const ulong* a = (const ulong*)((ulong)p & ~7ull);
    uint sh = 8 * (uint)((ulong)p & 7);
    ulong lo = a[0], hi = a[1];
    return sh ? (lo >> sh) | (hi << (64 - sh)) : lo;
}

// The decoders of GEMM_ID. A step is 64 columns: quarter j of the super-block at b, of which
// a thread decodes 16 weights of one row, columns 8 dp.. (lo) and 32 + 8 dp.. (hi), as f16.
// *_hdr reads what a super-block's four steps share, *_load a step's bytes (`first` in the
// block's first step; `raw` is kept from step to step), *_dec decodes.
//
// Q4_K: the quarter is 32 bytes, the low nibbles one sub-block and the high ones the next.
// The row must lie at a multiple of 16 bytes.
__device__ inline void gq4_k_hdr(const uchar* b, ulong* hdr) {
    hdr[0] = ((const ulong*)b)[0];
    hdr[1] = ((const ulong*)b)[1];
    // d and dmin as f32, converted here and not in each of the super-block's four steps.
    hdr[2] = __float_as_uint(h_bits((uint)hdr[0] & 0xFFFF)) |
             ((ulong)__float_as_uint(h_bits((uint)(hdr[0] >> 16) & 0xFFFF)) << 32);
}
__device__ inline void gq4_k_load(const uchar* b, uint j, bool first, uint dp, ulong* raw) {
    raw[0] = *(const ulong*)(b + 16 + 32 * j + 8 * dp);
}
// The scales and offsets of sub-blocks 2j (sa, ma) and 2j + 1 (sc, mc), from gq4_k_hdr's words.
__device__ inline void gq4_k_scales(const ulong* hdr, uint j, float* sa, float* ma, float* sc,
                                    float* mc) {
    float d = __uint_as_float((uint)hdr[2]), dmin = __uint_as_float((uint)(hdr[2] >> 32));
    // 6 bits each, the first four sub-blocks' in a byte's low bits, the rest split between
    // the top two bits of those bytes and a nibble (q4_k_scale).
    uint v1 = (uint)(hdr[0] >> 32), v2 = (uint)hdr[1], v3 = (uint)(hdr[1] >> 32);
    uint b0 = (v1 >> 16 * (j % 2)) & 0xFFFF, b1 = (v2 >> 16 * (j % 2)) & 0xFFFF;
    uint b2 = (v3 >> 16 * (j % 2)) & 0xFFFF;
    uint sl = j < 2 ? b0 : (b2 & 0x0F0F) | ((b0 >> 2) & 0x3030);
    uint ml = j < 2 ? b1 : ((b2 >> 4) & 0x0F0F) | ((b1 >> 2) & 0x3030);
    *sa = d * (float)(sl & 63), *sc = d * (float)((sl >> 8) & 63);
    *ma = dmin * (float)(ml & 63), *mc = dmin * (float)((ml >> 8) & 63);
}
__device__ inline void gq4_k_dec(const ulong* hdr, const ulong* raw, uint j, uint dp, V128& lo,
                                 V128& hi) {
    float sa, ma, sc, mc;
    gq4_k_scales(hdr, j, &sa, &ma, &sc, &mc);
    #pragma unroll
    for (uint k = 0; k < 4; k++) {
        uint by = (uint)(raw[0] >> 16 * k) & 0xFFFF;
        uint a0 = f2h(sa * (float)(by & 15) - ma);
        uint a1 = f2h(sa * (float)((by >> 8) & 15) - ma);
        uint c0 = f2h(sc * (float)((by >> 4) & 15) - mc);
        uint c1 = f2h(sc * (float)(by >> 12) - mc);
        lo.v[k] = a0 | (a1 << 16);
        hi.v[k] = c0 | (c1 << 16);
    }
}

// Q6_K: half j / 2 of the super-block has 64 bytes of low nibbles and 32 of high bit pairs;
// quarter j takes the nibbles' low (j even) or high halves, and a scale per 16 weights.
__device__ inline void gq6_k_hdr(const uchar* b, ulong* hdr) {
    hdr[0] = ld8(b + 192);
    hdr[1] = ld8(b + 200);
    hdr[2] = ld8(b + 208);
}
__device__ inline void gq6_k_load(const uchar* b, uint j, bool first, uint dp, ulong* raw) {
    // Quarters 2n and 2n + 1 are the two nibbles of the same bytes: read once for both.
    if (j % 2 && !first) return;
    uint n = j / 2;
    raw[0] = ld8(b + 64 * n + 8 * dp);
    raw[1] = ld8(b + 64 * n + 32 + 8 * dp);
    raw[2] = ld8(b + 128 + 32 * n + 8 * dp);
}
__device__ inline void gq6_k_dec(const ulong* hdr, const ulong* raw, uint j, uint dp, V128& lo,
                                 V128& hi) {
    uint sh = 4 * (j % 2), is = 8 * (j / 2) + dp / 2 + sh;
    float d = h_bits((uint)hdr[2] & 0xFFFF);
    float fa = d * (float)(signed char)(hdr[is / 8] >> 8 * (is % 8));
    float fb = d * (float)(signed char)(hdr[(is + 2) / 8] >> 8 * ((is + 2) % 8));
    ulong qa = raw[0] >> sh, qb = raw[1] >> sh, ha = raw[2] >> sh, hb = raw[2] >> (sh + 2);
    #pragma unroll
    for (uint k = 0; k < 4; k++) {
        uint a = (uint)(qa >> 16 * k), c = (uint)(qb >> 16 * k);
        uint e = (uint)(ha >> 16 * k), g = (uint)(hb >> 16 * k);
        int a0 = (a & 15) | ((e & 3) << 4), a1 = ((a >> 8) & 15) | (((e >> 8) & 3) << 4);
        int c0 = (c & 15) | ((g & 3) << 4), c1 = ((c >> 8) & 15) | (((g >> 8) & 3) << 4);
        lo.v[k] = f2h(fa * (float)(a0 - 32)) | ((uint)f2h(fa * (float)(a1 - 32)) << 16);
        hi.v[k] = f2h(fb * (float)(c0 - 32)) | ((uint)f2h(fb * (float)(c1 - 32)) << 16);
    }
}

// Q8_0 and Q5_0 have no super-block: "b" is 8 blocks of 32 weights, and step j takes blocks
// 2j (lo) and 2j + 1 (hi), so the columns need only be a multiple of 64. A block's scale and
// (Q5_0) fifth bits ride in raw[2]; nothing is shared from step to step.
__device__ inline void gq_none_hdr(const uchar*, ulong*) {}
// Q8_0: 34 bytes, d then 32 int8.
__device__ inline void gq8_0_load(const uchar* b, uint j, bool first, uint dp, ulong* raw) {
    const uchar* a = b + 68 * j;
    raw[0] = ld8(a + 2 + 8 * dp);
    raw[1] = ld8(a + 36 + 8 * dp);
    raw[2] = (ulong)*(const unsigned short*)a | ((ulong)*(const unsigned short*)(a + 34) << 16);
}
__device__ inline void gq8_0_dec(const ulong*, const ulong* raw, uint j, uint dp, V128& lo,
                                 V128& hi) {
    float da = h_bits((uint)raw[2] & 0xFFFF), db = h_bits((uint)(raw[2] >> 16) & 0xFFFF);
    #pragma unroll
    for (uint k = 0; k < 4; k++) {
        float a0 = (float)(signed char)(raw[0] >> 16 * k), a1 = (float)(signed char)(raw[0] >> (16 * k + 8));
        float c0 = (float)(signed char)(raw[1] >> 16 * k), c1 = (float)(signed char)(raw[1] >> (16 * k + 8));
        lo.v[k] = f2h(da * a0) | ((uint)f2h(da * a1) << 16);
        hi.v[k] = f2h(db * c0) | ((uint)f2h(db * c1) << 16);
    }
}
// Q5_0: 22 bytes, d, 32 fifth bits, then 16 bytes whose low nibbles are weights 0..15 and high
// ones 16..31. Columns 8 dp.. are nibbles 4 (dp / 2) of bytes 8 (dp % 2)..
__device__ inline void gq5_0_load(const uchar* b, uint j, bool first, uint dp, ulong* raw) {
    const uchar* a = b + 44 * j;
    raw[0] = ld8(a + 6 + 8 * (dp % 2));
    raw[1] = ld8(a + 28 + 8 * (dp % 2));
    ulong ha = (ld8(a + 2) >> 8 * dp) & 0xFF, hb = (ld8(a + 24) >> 8 * dp) & 0xFF;
    raw[2] = (ulong)*(const unsigned short*)a | ((ulong)*(const unsigned short*)(a + 22) << 16) |
             (ha << 32) | (hb << 40);
}
__device__ inline void gq5_0_dec(const ulong*, const ulong* raw, uint j, uint dp, V128& lo,
                                 V128& hi) {
    float da = h_bits((uint)raw[2] & 0xFFFF), db = h_bits((uint)(raw[2] >> 16) & 0xFFFF);
    uint sh = 4 * (dp / 2), ha = (uint)(raw[2] >> 32) & 0xFF, hb = (uint)(raw[2] >> 40) & 0xFF;
    #pragma unroll
    for (uint k = 0; k < 4; k++) {
        uint qa = (uint)(raw[0] >> 16 * k) >> sh, qc = (uint)(raw[1] >> 16 * k) >> sh;
        int a0 = (int)((qa & 15) | ((ha >> 2 * k) & 1) << 4) - 16;
        int a1 = (int)(((qa >> 8) & 15) | ((ha >> (2 * k + 1)) & 1) << 4) - 16;
        int c0 = (int)((qc & 15) | ((hb >> 2 * k) & 1) << 4) - 16;
        int c1 = (int)(((qc >> 8) & 15) | ((hb >> (2 * k + 1)) & 1) << 4) - 16;
        lo.v[k] = f2h(da * (float)a0) | ((uint)f2h(da * (float)a1) << 16);
        hi.v[k] = f2h(db * (float)c0) | ((uint)f2h(db * (float)c1) << 16);
    }
}

// GEMM_F16 for stacked experts over the pairs moe_group listed, the weights decoded to f16 on
// the way into shared memory: block (x, e) takes 64 rows of expert e (matrices `stride` bytes
// apart) and the pairs that chose e, 64 at a time. Pair p reads row p / x_div of xh and writes
// row p of y. Thread i decodes for row i / 4, into words 4 (i % 4).. of each half of the step.
// As in GEMM_F16, a step's reads are all issued before its first store.
// T is the tokens a block takes at a time, 64 or 128, and it has 4 NW warps: each takes 16
// rows by T / NW tokens, and the first 8 decode. 128 tokens on 8 warps had a warp hold twice
// the sums and tiles, and ran Q4_K 6-13% slower than on 16 (Q6_K, though, 40% faster).
// With AHEAD a step's reads are issued before the step before it multiplies, so they are
// under way meanwhile: Q4_K 14336x4096 by 72 tokens 180 us -> 164, by 256 tokens 404 -> 377;
// Q6_K 3-7% slower for it.
#define GEMM_ID(NAME, SB_BYTES, HDR, LOAD, DEC, DENSE, ARGS, NTOK, PARTS, T, NW, AHEAD)        \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, ulong stride, const uint* perm,   \
                                const uint* start, const uint* xh, uint x_div, float* y,       \
                                ulong y_off, uint rows, uint cols, uint row_bytes ARGS) { PDL_WAIT();      \
    uint ntt = DENSE ? ((NTOK) + T - 1) / T : 1, part = DENSE ? blockIdx.y / ntt : 0;          \
    uint ey = DENSE ? 0 : blockIdx.y, pb = DENSE ? blockIdx.y % ntt * T : start[ey];           \
    uint kb = part * (cols / 64) / (PARTS), ke = (part + 1) * (cols / 64) / (PARTS);           \
    __shared__ uint wt[64 * GE_S];                                                             \
    __shared__ uint xt[T * GE_S];                                                              \
    __shared__ uint pr[T];                                                                     \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;                                     \
    uint gi = lane / 4, gj = lane % 4;                                                         \
    uint row0 = blockIdx.x * 64, kw = cols / 2;                                                \
    uint p1 = DENSE ? ((NTOK) < pb + T ? (NTOK) : pb + T) : start[ey + 1];                     \
    uint ra = 16 * (warp % 4) + gi, ow = warp / 4;                                             \
    uint tr = threadIdx.x / 8, tw = 4 * (threadIdx.x % 8);                                     \
    uint dr = threadIdx.x / 4, dp = threadIdx.x % 4;                                           \
    bool dec = threadIdx.x < 256;                                                              \
    const uchar* wr = w + w_off + ey * stride +                                                \
                      (ulong)(row0 + dr < rows ? row0 + dr : rows - 1) * row_bytes;            \
    for (uint p0 = pb; p0 < p1; p0 += T) {                                                     \
        uint last = (p1 - p0 < T ? p1 - p0 : T) - 1;                                           \
        if (threadIdx.x <= last) pr[threadIdx.x] = DENSE ? p0 + threadIdx.x : perm[p0 + threadIdx.x];\
        __syncthreads();                                                                       \
        ulong xr[T / (16 * NW)];                                                               \
        _Pragma("unroll")                                                                      \
        for (uint p = 0; p < T / (16 * NW); p++)                                               \
            xr[p] = tr + 16 * NW * p <= last ? pr[tr + 16 * NW * p] / x_div : 0;               \
        float c[T / (8 * NW)][4];                                                              \
        _Pragma("unroll")                                                                      \
        for (uint o = 0; o < T / (8 * NW); o++) c[o][0] = c[o][1] = c[o][2] = c[o][3] = 0;     \
        ulong hdr[3], raw[3];                                                                  \
        V128 v[T / (16 * NW)];                                                                 \
        for (uint ks = kb; ks < ke; ks++) {                                                    \
            uint j = ks % 4;                                                                   \
            if (!(AHEAD) || ks == kb) {                                                        \
                const uchar* b = wr + (ulong)(ks / 4) * SB_BYTES;                              \
                if (dec) {                                                                     \
                    if (j == 0 || ks == kb) HDR(b, hdr);                                       \
                    LOAD(b, j, ks == kb, dp, raw);                                             \
                }                                                                              \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < T / (16 * NW); p++)                                       \
                    if (tr + 16 * NW * p <= last)                                              \
                        v[p] = *(const V128*)(xh + xr[p] * kw + ks * 32 + tw);                 \
            }                                                                                  \
            if (dec) {                                                                         \
                V128 lo, hi;                                                                   \
                DEC(hdr, raw, j, dp, lo, hi);                                                  \
                *(V128*)(wt + dr * GE_S + 4 * dp) = lo;                                        \
                *(V128*)(wt + dr * GE_S + 16 + 4 * dp) = hi;                                   \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint p = 0; p < T / (16 * NW); p++)                                           \
                if (tr + 16 * NW * p <= last)                                                  \
                    *(V128*)(xt + (tr + 16 * NW * p) * GE_S + tw) = v[p];                      \
            __syncthreads();                                                                   \
            /* The next step's reads, issued before this one's products. */                    \
            if ((AHEAD) && ks + 1 < ke) {                                                      \
                uint j1 = (ks + 1) % 4;                                                        \
                const uchar* b1 = wr + (ulong)((ks + 1) / 4) * SB_BYTES;                       \
                if (dec) {                                                                     \
                    if (j1 == 0) HDR(b1, hdr);                                                 \
                    LOAD(b1, j1, false, dp, raw);                                              \
                }                                                                              \
                _Pragma("unroll")                                                              \
                for (uint p = 0; p < T / (16 * NW); p++)                                       \
                    if (tr + 16 * NW * p <= last)                                              \
                        v[p] = *(const V128*)(xh + xr[p] * kw + (ks + 1) * 32 + tw);           \
            }                                                                                  \
            uint a[4][4];                                                                      \
            _Pragma("unroll")                                                                  \
            for (uint k = 0; k < 4; k++) {                                                     \
                const uint* ap = wt + ra * GE_S + 8 * k + gj;                                  \
                a[k][0] = ap[0];                                                               \
                a[k][1] = ap[8 * GE_S];                                                        \
                a[k][2] = ap[4];                                                               \
                a[k][3] = ap[8 * GE_S + 4];                                                    \
            }                                                                                  \
            _Pragma("unroll")                                                                  \
            for (uint o = 0; o < T / (8 * NW); o++) {                                          \
                uint tb = (NW * o + ow) * 8;                                                   \
                if (tb > last) continue;                                                       \
                _Pragma("unroll")                                                              \
                for (uint k = 0; k < 4; k++) {                                                 \
                    const uint* bp = xt + (tb + gi) * GE_S + 8 * k + gj;                       \
                    mma16_f16(a[k], bp[0], bp[4], c[o]);                                       \
                }                                                                              \
            }                                                                                  \
            __syncthreads();                                                                   \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < T / (2 * NW); j++) {                                              \
            uint t = (NW * (j / 4) + ow) * 8 + 2 * gj + j % 2;                                 \
            uint row = row0 + ra + 8 * (j / 2 % 2);                                            \
            if (t > last || row >= rows) continue;                                             \
            float* out = y + y_off + (ulong)pr[t] * rows + row;                                \
            if (DENSE) atomicAdd(out, c[j / 4][j % 4]);                                        \
            else *out = c[j / 4][j % 4];                                                       \
        }                                                                                      \
        __syncthreads();                                                                       \
    }                                                                                          \
}

GEMM_ID(gemm_q4_k_id, 144, gq4_k_hdr, gq4_k_load, gq4_k_dec, 0, , 0, 1, 64, 2, 1)
GEMM_ID(gemm_q6_k_id, 210, gq6_k_hdr, gq6_k_load, gq6_k_dec, 0, , 0, 1, 64, 2, 0)
// DeepSeek-V2-Lite's Q4_K_M experts have Q8_0 and Q5_0 down projections, which ran as an f32
// matvec per (token, expert) pair: 5.8 ms a layer over 512 tokens on an RTX 5090.
GEMM_ID(gemm_q8_0_id, 272, gq_none_hdr, gq8_0_load, gq8_0_dec, 0, , 0, 1, 64, 2, 1)
GEMM_ID(gemm_q5_0_id, 176, gq_none_hdr, gq5_0_load, gq5_0_dec, 0, , 0, 1, 64, 2, 1)
#define GEMM_DENSE_ARGS , uint n_tok, uint parts
GEMM_ID(gemm_q4_k_dense, 144, gq4_k_hdr, gq4_k_load, gq4_k_dec, 1, GEMM_DENSE_ARGS, n_tok, parts, 64, 2, 1)
GEMM_ID(gemm_q4_k_dense128, 144, gq4_k_hdr, gq4_k_load, gq4_k_dec, 1, GEMM_DENSE_ARGS, n_tok, parts, 128, 4, 1)
GEMM_ID(gemm_q6_k_dense, 210, gq6_k_hdr, gq6_k_load, gq6_k_dec, 1, GEMM_DENSE_ARGS, n_tok, parts, 64, 2, 0)
GEMM_ID(gemm_q6_k_dense128, 210, gq6_k_hdr, gq6_k_load, gq6_k_dec, 1, GEMM_DENSE_ARGS, n_tok, parts, 128, 2, 0)

// GEMM_ID for few tokens a tile: a block takes 128 rows by 32 tokens, and a lane decodes the
// weights of its own two rows that its multiplies take straight from the matrix. Only the
// tokens go through shared memory: a warp shares its rows with no other, and staging them
// cost more than decoding them. A step's 64 columns are dealt so that lane gj's 16 are those
// of one 8-byte word of the row, 8gj.. and 32 + 8gj.. (four 2-byte reads per row, with the
// columns in order, were 6% slower): multiply k takes columns 8gj + 4k + 2half.. as its
// columns 8half + 2gj.., and the tokens are staged in that order.
//
// *_load reads a step's bytes of one row (kept from step to step in `raw`; `first` in the
// block's first step), *_dec decodes them into rows h of the four multiplies' fragments.
//
// Q4_K: the low nibbles are sub-block 2j, the high ones 2j + 1. Rows must lie at a multiple
// of 16 bytes.
__device__ inline void dq4_k_load(const uchar* b, uint j, bool first, uint gj, ulong* raw) {
    raw[0] = *(const ulong*)(b + 16 + 32 * j + 8 * gj);
}
__device__ inline void dq4_k_dec(const ulong* hdr, const ulong* raw, uint j, uint gj, uint h,
                                 uint a[4][4]) {
    float sa, ma, sc, mc;
    gq4_k_scales(hdr, j, &sa, &ma, &sc, &mc);
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint q = (uint)(raw[0] >> 16 * i) & 0xFFFF;
        uint a0 = f2h(sa * (float)(q & 15) - ma);
        uint a1 = f2h(sa * (float)((q >> 8) & 15) - ma);
        uint c0 = f2h(sc * (float)((q >> 4) & 15) - mc);
        uint c1 = f2h(sc * (float)(q >> 12) - mc);
        // Multiply i / 2 of each sub-block; rows h, its columns 2gj.. then 8 + 2gj...
        a[i / 2][h + 2 * (i % 2)] = a0 | (a1 << 16);
        a[2 + i / 2][h + 2 * (i % 2)] = c0 | (c1 << 16);
    }
}
// Q6_K: 8 bytes of low nibbles for each half of the lane's columns and 8 of high bits for
// both, read once for the two steps that share them; the lane's columns share a scale.
__device__ inline void dq6_k_load(const uchar* b, uint j, bool first, uint gj, ulong* raw) {
    if (j % 2 && !first) return;
    raw[0] = ld8(b + 64 * (j / 2) + 8 * gj);
    raw[1] = ld8(b + 64 * (j / 2) + 32 + 8 * gj);
    raw[2] = ld8(b + 128 + 32 * (j / 2) + 8 * gj);
}
__device__ inline void dq6_k_dec(const ulong* hdr, const ulong* raw, uint j, uint gj, uint h,
                                 uint a[4][4]) {
    uint sh = 4 * (j % 2), ia = 8 * (j / 2) + sh + gj / 2, ic = ia + 2;
    float d = h_bits((uint)hdr[2] & 0xFFFF);
    float fa = d * (float)(signed char)(hdr[ia / 8] >> 8 * (ia % 8));
    float fc = d * (float)(signed char)(hdr[ic / 8] >> 8 * (ic % 8));
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint la = (uint)(raw[0] >> 16 * i) >> sh, lc = (uint)(raw[1] >> 16 * i) >> sh;
        uint e = (uint)(raw[2] >> 16 * i) >> sh, g = e >> 2;
        int a0 = (la & 15) | ((e & 3) << 4), a1 = ((la >> 8) & 15) | (((e >> 8) & 3) << 4);
        int c0 = (lc & 15) | ((g & 3) << 4), c1 = ((lc >> 8) & 15) | (((g >> 8) & 3) << 4);
        a[i / 2][h + 2 * (i % 2)] =
            f2h(fa * (float)(a0 - 32)) | ((uint)f2h(fa * (float)(a1 - 32)) << 16);
        a[2 + i / 2][h + 2 * (i % 2)] =
            f2h(fc * (float)(c0 - 32)) | ((uint)f2h(fc * (float)(c1 - 32)) << 16);
    }
}

// With ID, block (x, e) takes 128 rows of expert e and the pairs that chose it, 32 at a
// time, and stores its results; without, 32 of a chunk's tokens and a part of the columns,
// adding into y.
#define GEMM_DIRECT(NAME, SB_BYTES, HDR, LOAD, DEC, ID, ARGS, NTOK, PARTS)                     \
extern "C" __global__ void NAME(const uchar* w, ulong w_off, ulong stride, const uint* perm,   \
                                const uint* start, const uint* xh, uint x_div, float* y,       \
                                ulong y_off, uint rows, uint cols, uint row_bytes ARGS) { PDL_WAIT();      \
    __shared__ uint xt[32 * GE_S];                                                             \
    __shared__ uint pr[32];                                                                    \
    uint ntt = ID ? 1 : ((NTOK) + 31) / 32, part = ID ? 0 : blockIdx.y / ntt;                  \
    uint ey = ID ? blockIdx.y : 0, pb = ID ? start[ey] : blockIdx.y % ntt * 32;                \
    uint p1 = ID ? start[ey + 1] : ((NTOK) < pb + 32 ? (NTOK) : pb + 32);                      \
    uint kb = part * (cols / 64) / (PARTS), ke = (part + 1) * (cols / 64) / (PARTS);           \
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32, gi = lane / 4, gj = lane % 4;       \
    uint row0 = blockIdx.x * 128, ra = 16 * warp + gi, kw = cols / 2;                          \
    uint tr = threadIdx.x / 8, tw = 4 * (threadIdx.x % 8);                                     \
    const uchar* wr[2];                                                                        \
    _Pragma("unroll")                                                                          \
    for (uint h = 0; h < 2; h++) {                                                             \
        uint r = row0 + ra + 8 * h;                                                            \
        wr[h] = w + w_off + ey * stride + (ulong)(r < rows ? r : rows - 1) * row_bytes;        \
    }                                                                                          \
    for (uint p0 = pb; p0 < p1; p0 += 32) {                                                    \
        uint last = (p1 - p0 < 32 ? p1 - p0 : 32) - 1;                                         \
        if (ID) {                                                                              \
            if (threadIdx.x <= last) pr[threadIdx.x] = perm[p0 + threadIdx.x];                 \
            __syncthreads();                                                                   \
        }                                                                                      \
        uint tl = tr <= last ? tr : last;                                                      \
        ulong xr = ID ? pr[tl] / x_div : p0 + tl;                                              \
        const V128* xp = (const V128*)(xh + xr * kw + tw);                                     \
        float c[4][4];                                                                         \
        _Pragma("unroll")                                                                      \
        for (uint o = 0; o < 4; o++) c[o][0] = c[o][1] = c[o][2] = c[o][3] = 0;                \
        ulong hdr[2][3], raw[2][3];                                                            \
        for (uint ks = kb; ks < ke; ks++) {                                                    \
            uint j = ks % 4;                                                                   \
            _Pragma("unroll")                                                                  \
            for (uint h = 0; h < 2; h++) {                                                     \
                const uchar* b = wr[h] + (ulong)(ks / 4) * SB_BYTES;                           \
                if (j == 0 || ks == kb) HDR(b, hdr[h]);                                        \
                LOAD(b, j, ks == kb, gj, raw[h]);                                              \
            }                                                                                  \
            V128 v = xp[ks * 8];                                                               \
            _Pragma("unroll")                                                                  \
            for (uint i = 0; i < 4; i++)                                                       \
                xt[tr * GE_S + 16 * (tw / 16) + 4 * i + tw / 4 % 4] = v.v[i];                  \
            uint a[4][4];                                                                      \
            _Pragma("unroll")                                                                  \
            for (uint h = 0; h < 2; h++) DEC(hdr[h], raw[h], j, gj, h, a);                     \
            __syncthreads();                                                                   \
            _Pragma("unroll")                                                                  \
            for (uint o = 0; o < 4; o++) {                                                     \
                if (8 * o > last) continue;                                                    \
                _Pragma("unroll")                                                              \
                for (uint k = 0; k < 4; k++) {                                                 \
                    const uint* bp = xt + (8 * o + gi) * GE_S + 8 * k + gj;                    \
                    mma16_f16(a[k], bp[0], bp[4], c[o]);                                       \
                }                                                                              \
            }                                                                                  \
            __syncthreads();                                                                   \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < 16; j++) {                                                        \
            uint t = 8 * (j / 4) + 2 * gj + j % 2, row = row0 + ra + 8 * (j / 2 % 2);          \
            if (t > last || row >= rows) continue;                                             \
            float* out = y + y_off + (ulong)(ID ? pr[t] : p0 + t) * rows + row;                \
            if (ID) *out = c[j / 4][j % 4];                                                    \
            else atomicAdd(out, c[j / 4][j % 4]);                                              \
        }                                                                                      \
        if (ID) __syncthreads();                                                               \
    }                                                                                          \
}

GEMM_DIRECT(gemm_q4_k_direct, 144, gq4_k_hdr, dq4_k_load, dq4_k_dec, 0, GEMM_DENSE_ARGS, n_tok, parts)
GEMM_DIRECT(gemm_q6_k_direct, 210, gq6_k_hdr, dq6_k_load, dq6_k_dec, 0, GEMM_DENSE_ARGS, n_tok, parts)
GEMM_DIRECT(gemm_q4_k_direct_id, 144, gq4_k_hdr, dq4_k_load, dq4_k_dec, 1, , 0, 1)
GEMM_DIRECT(gemm_q6_k_direct_id, 210, gq6_k_hdr, dq6_k_load, dq6_k_dec, 1, , 0, 1)

// attn_scores and attn_pv (below, in the other compile) on f16 tensor cores, with f32 sums:
// the same grids and tiles of 32 query rows by 32 positions, staged as f16. head_dim a
// multiple of 32, at most 128 (`attn_scores_h`) or 256 (`attn_scores_h256`, whose staged
// tiles take twice the shared memory, so it has a kernel of its own). Not under `precise`.
//
// Scores: a warp takes 16 query rows by 8 positions; Q is the product's rows, K its columns.
// AT_S: words between staged rows (head_dim / 2 and 4), so a warp's reads fall in 32 banks.
#define ATTN_SCORES_H(NAME, AT_S)                                                              \
extern "C" __global__ void NAME(const float* q, const float* kc, float* scores, uint n_head,   \
                                uint n_kv, uint head_dim, uint n_pos, uint kv_dim,             \
                                uint max_ctx, float scale, uint tok0, uint n_tok) { PDL_WAIT();            \
    __shared__ uint kt[32 * AT_S];                                                             \
    __shared__ uint qt[32 * AT_S];                                                             \
    uint tid = threadIdx.x, g_n = n_head / n_kv, tpt = 32 / g_n;                               \
    uint base = blockIdx.y * 32, t0 = blockIdx.z * tpt;                                        \
    uint t_end = min(t0 + tpt, n_tok);                                                         \
    if (base >= n_pos + tok0 + t_end - 1) return;                                              \
    uint n4 = head_dim / 4;                                                                    \
    /* Four 16-byte words of each tile a thread at a time, all read before the first store. */ \
    for (uint h0 = 0; h0 < 32 * n4; h0 += 4 * blockDim.x) {                                    \
        float4 kr[4], qr[4];                                                                   \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < 4; j++) {                                                         \
            uint i = h0 + tid + j * blockDim.x, r = i / n4, d = 4 * (i % n4);                  \
            uint t = t0 + r / g_n;                                                             \
            kr[j] = qr[j] = make_float4(0, 0, 0, 0);                                           \
            if (i >= 32 * n4) continue;                                                        \
            if (base + r < n_pos + tok0 + t_end - 1)                                           \
                kr[j] = *(const float4*)(kc + (ulong)(base + r) * kv_dim                       \
                                         + blockIdx.x * head_dim + d);                         \
            if (t < n_tok)                                                                     \
                qr[j] = *(const float4*)(                                                      \
                    q + ((ulong)(tok0 + t) * n_head + blockIdx.x * g_n + r % g_n) * head_dim   \
                    + d);                                                                      \
        }                                                                                      \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < 4; j++) {                                                         \
            uint i = h0 + tid + j * blockDim.x, r = i / n4, w = 2 * (i % n4);                  \
            if (i >= 32 * n4) continue;                                                        \
            kt[r * AT_S + w] = f2h(kr[j].x) | ((uint)f2h(kr[j].y) << 16);                      \
            kt[r * AT_S + w + 1] = f2h(kr[j].z) | ((uint)f2h(kr[j].w) << 16);                  \
            qt[r * AT_S + w] = f2h(qr[j].x) | ((uint)f2h(qr[j].y) << 16);                      \
            qt[r * AT_S + w + 1] = f2h(qr[j].z) | ((uint)f2h(qr[j].w) << 16);                  \
        }                                                                                      \
    }                                                                                          \
    __syncthreads();                                                                           \
    uint lane = tid % 32, warp = tid / 32, gi = lane / 4, gj = lane % 4;                       \
    uint rg = warp % 2, oc = warp / 2;                                                         \
    float c[4] = {0, 0, 0, 0};                                                                 \
    for (uint k = 0; k < head_dim / 16; k++) {                                                 \
        const uint* ap = qt + (16 * rg + gi) * AT_S + 8 * k + gj;                              \
        const uint* bp = kt + (8 * oc + gi) * AT_S + 8 * k + gj;                               \
        uint a[4] = {ap[0], ap[8 * AT_S], ap[4], ap[8 * AT_S + 4]};                            \
        mma16_f16(a, bp[0], bp[4], c);                                                         \
    }                                                                                          \
    _Pragma("unroll")                                                                          \
    for (uint j = 0; j < 4; j++) {                                                             \
        uint r = 16 * rg + gi + 8 * (j / 2), p = 8 * oc + 2 * gj + j % 2, t = t0 + r / g_n;    \
        if (t < n_tok && base + p < n_pos + tok0 + t)                                          \
            scores[((ulong)t * n_head + blockIdx.x * g_n + r % g_n) * max_ctx + base + p] =    \
                c[j] * scale;                                                                  \
    }                                                                                          \
}
ATTN_SCORES_H(attn_scores_h, 68)
ATTN_SCORES_H(attn_scores_h256, 132)

// The weighted sums of V: 256 threads a block; a warp takes 16 query rows by head_dim / 4
// values, the scores its product's rows and V, staged with a row per value, its columns.
// A head_dim over 128 is split into parts of 128 values (blockIdx.z), each reading the scores.
// With `half` the result goes to oh as f16 too, for the output projection.
#define AV_S 20  // words between staged rows of 16
#define PVH_R 64  // query rows a block
#define PVH_READ(BASE)                                                                         \
    _Pragma("unroll")                                                                          \
    for (uint j = 0; j < 4; j++) {                                                             \
        uint i = tid + j * blockDim.x, p = i / n4;                                             \
        vr[j] = i < 32 * n4 && (BASE) + p < limit                                              \
            ? *(const float4*)(vc + (ulong)((BASE) + p) * kv_dim + blockIdx.x * head_dim + d0  \
                               + 4 * (i % n4))                                                 \
            : make_float4(0, 0, 0, 0);                                                         \
    }                                                                                          \
    _Pragma("unroll")                                                                          \
    for (uint j = 0; j < PVH_R / 16; j++) {                                                    \
        uint i = tid + j * blockDim.x, r = i / 16, t = t0 + r / g_n;                           \
        const float* sc =                                                                      \
            scores + ((ulong)t * n_head + blockIdx.x * g_n + r % g_n) * max_ctx + (BASE);      \
        _Pragma("unroll")                                                                      \
        for (uint e = 0; e < 2; e++) {                                                         \
            uint p = 2 * (i % 16) + e;                                                         \
            sr[j][e] = t < n_tok && (BASE) + p < n_pos + tok0 + t ? sc[p] : 0.0f;              \
        }                                                                                      \
    }
extern "C" __global__ void attn_pv_h(const float* scores, const float* vc, float* out,
                                     uint n_head, uint n_kv, uint head_dim, uint n_pos,
                                     uint kv_dim, uint max_ctx, uint tok0, uint n_tok,
                                     unsigned short* oh, uint half) { PDL_WAIT();
    __shared__ uint vt[128 * AV_S];
    __shared__ uint ps[PVH_R * AV_S];
    uint tid = threadIdx.x, g_n = n_head / n_kv, tpt = PVH_R / g_n, t0 = blockIdx.y * tpt;
    uint t_end = min(t0 + tpt, n_tok), limit = n_pos + tok0 + t_end - 1;
    uint hdb = min(head_dim, 128u), d0 = blockIdx.z * hdb;
    uint n4 = hdb / 4, no = hdb * PVH_R / 1024;
    uint lane = tid % 32, warp = tid / 32, gi = lane / 4, gj = lane % 4;
    uint rg = warp % (PVH_R / 16), o0 = (warp / (PVH_R / 16)) * no;
    float c[PVH_R / 8][4];
    #pragma unroll
    for (uint o = 0; o < PVH_R / 8; o++) c[o][0] = c[o][1] = c[o][2] = c[o][3] = 0;
    float4 vr[4];
    float sr[PVH_R / 16][2];
    PVH_READ(0)
    for (uint base = 0; base < limit; base += 32) {
        unsigned short* vh = (unsigned short*)vt;
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint i = tid + j * blockDim.x, p = i / n4, d = 4 * (i % n4);
            if (i >= 32 * n4) continue;
            vh[d * 2 * AV_S + p] = f2h(vr[j].x);
            vh[(d + 1) * 2 * AV_S + p] = f2h(vr[j].y);
            vh[(d + 2) * 2 * AV_S + p] = f2h(vr[j].z);
            vh[(d + 3) * 2 * AV_S + p] = f2h(vr[j].w);
        }
        #pragma unroll
        for (uint j = 0; j < PVH_R / 16; j++) {
            uint i = tid + j * blockDim.x;
            ps[i / 16 * AV_S + i % 16] = f2h(sr[j][0]) | ((uint)f2h(sr[j][1]) << 16);
        }
        // The next step's tiles, read while this one is multiplied.
        if (base + 32 < limit) {
            PVH_READ(base + 32)
        }
        __syncthreads();
        #pragma unroll
        for (uint kh = 0; kh < 2; kh++) {
            const uint* ap = ps + (16 * rg + gi) * AV_S + 8 * kh + gj;
            uint a[4] = {ap[0], ap[8 * AV_S], ap[4], ap[8 * AV_S + 4]};
            #pragma unroll
            for (uint o = 0; o < PVH_R / 8; o++) {
                if (o >= no) continue;
                const uint* bp = vt + (8 * (o0 + o) + gi) * AV_S + 8 * kh + gj;
                mma16_f16(a, bp[0], bp[4], c[o]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint j = 0; j < PVH_R / 2; j++) {
        uint o = j / 4, r = 16 * rg + gi + 8 * (j / 2 % 2), t = t0 + r / g_n;
        if (o >= no || t >= n_tok) continue;
        uint d = d0 + 8 * (o0 + o) + 2 * gj + j % 2;
        ulong at = ((ulong)(tok0 + t) * n_head + blockIdx.x * g_n + r % g_n) * head_dim + d;
        out[at] = c[o][j % 4];
        if (half) oh[at] = f2h(c[o][j % 4]);
    }
}


#endif  // RLI_MMK
#else  // the rest of the file is not part of the tensor-core compile

// Block-wide reductions for blockDim.x <= 1024 (a multiple of 32).
__device__ inline float block_sum(float v, float* red) {
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32, n_warps = blockDim.x / 32;
    v = warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = threadIdx.x < n_warps ? red[threadIdx.x] : 0.0f;
    if (warp == 0) t = warp_sum(t);
    if (threadIdx.x == 0) red[0] = t;
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}

__device__ inline float block_max(float v, float* red) {
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32, n_warps = blockDim.x / 32;
    v = warp_max(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = threadIdx.x < n_warps ? red[threadIdx.x] : NEG_INF;
    if (warp == 0) t = warp_max(t);
    if (threadIdx.x == 0) red[0] = t;
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}

// One block per row of n; in-place when x_off == out_off on the same buffer.
// With `quant` 1 (n a multiple of 32), the result is quantized into xq, xd, xs as well; with
// 2, written as f16 at xq, for the tensor-core matmuls (a launch of `to_f16` less).
extern "C" __global__ void rmsnorm(const float* x, ulong x_off, float* out, ulong out_off,
                                   const float* w, uint n, float eps, signed char* xq,
                                   float* xd, float* xs, uint quant) { PDL_WAIT();
    __shared__ float red[32];
    const float* xr = x + x_off + (ulong)blockIdx.x * n;
    float* o = out + out_off + (ulong)blockIdx.x * n;
    float s = 0;
    for (uint i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, red);
    float scale = rsqrtf(s / (float)n + eps);
    for (uint i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * scale * w[i];
        o[i] = v;
        if (quant == 1) quant_block(v, ((ulong)blockIdx.x * n + i) / 32, xq, xd, xs);
        if (quant == 2) ((unsigned short*)xq)[(ulong)blockIdx.x * n + i] = f2h(v);
    }
}

// Moves w values per (token, head) between layouts: dst[t * out_row + h * out_head + out_off + j]
// = src[t * in_row + h * in_head + in_off + j], for m tokens of nh heads.
extern "C" __global__ void copy_heads(const float* src, ulong src_off, float* dst, ulong dst_off,
                                      uint m, uint nh, uint w, uint in_row, uint in_head,
                                      uint in_off, uint out_row, uint out_head, uint out_off) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * nh * w) return;
    uint j = i % w, r = i / w, h = r % nh, t = r / nh;
    dst[dst_off + (ulong)t * out_row + h * out_head + out_off + j] =
        src[src_off + (ulong)t * in_row + h * in_head + in_off + j];
}

// DeepSeek's latent attention over a chunk of query tokens: a cache row of MLA_ROW values per
// position (MLA_ROPE rotated key dims, then the latent) is the key of every head, and its latent
// part the value. A block takes MLA_H heads of token blockIdx.y, which share its causal limit,
// so each key is read once for all of them (the general kernel read it once per head). A step
// takes MLA_K keys: thread i holds dims MLA_SL (i / MLA_K).. of key i % MLA_K in registers
// (one read a step, and the next step's issued before this one's softmax and sums) and forms
// partial scores with all 16 heads' queries in shared memory, which warp shuffles and `ps`
// add up. Scoring in chunks staged through shared memory instead, with two barriers and a
// wait on memory per 64 dims, ran V2-Lite decode at 290 tok/s where this runs 347. The
// online softmax takes a thread per head; then each thread adds 4 heads by 8 value dims,
// read as float4s straight from the cache. f32 throughout: absorbed queries are large (on
// Metal, half precision moved V2-Lite's logits by 0.72).
// With `split` (one token: decode), block z takes positions z * part_len.. only and writes its
// sums unnormalized to `part`, MLA_PART values per head and part (the output dims, then the
// running maximum and sum), which attention_mla_merge combines: one block for a token's 16
// heads left the GPU idle (V2-Lite decode at 2048 positions 69 tok/s, llama.cpp 219).
#define MLA_ROPE 64
#define MLA_LAT 512
#define MLA_ROW 576
#define MLA_H 16
#define MLA_K 16
#define MLA_SL (MLA_ROW / 16)
#define MLA_QS (MLA_ROW + 1)
#define MLA_PART (MLA_LAT + 2)
extern "C" __global__ void attention_mla(const float* q, const float* kc, float* out, uint n_head,
                                         uint n_pos, float scale, uint split, uint part_len,
                                         float* part) { PDL_WAIT();
    __shared__ float sq[MLA_H * MLA_QS];
    __shared__ float ps[8 * MLA_H * MLA_K];
    __shared__ float sp[MLA_H * MLA_K];
    __shared__ float sc[MLA_H];
    uint tid = threadIdx.x, lane = tid % 32, warp = tid / 32, h0 = blockIdx.x * MLA_H;
    uint t = blockIdx.y;
    uint seen = n_pos + t;  // positions 0..seen - 1
    uint lo = split ? blockIdx.z * part_len : 0, hi = split ? min(seen, lo + part_len) : seen;
    uint pr = 4 * (tid / 64), pc = 8 * (tid % 64);  // the outputs this thread holds
    float o[4][8];
    #pragma unroll
    for (uint r = 0; r < 4; r++)
        #pragma unroll
        for (uint c = 0; c < 8; c++) o[r][c] = 0;
    float m = NEG_INF, l = 0;  // row tid's, for tid < MLA_H
    if (lo < hi) {
        const float* qt = q + ((ulong)t * n_head + h0) * MLA_ROW;
        for (uint e = tid; e < MLA_H * MLA_ROW; e += 256)
            sq[e / MLA_ROW * MLA_QS + e % MLA_ROW] = qt[e] * scale;
        uint kj = tid % MLA_K, sl = (tid / MLA_K) * MLA_SL;
        float4 kr[MLA_SL / 4];
        {
            const float4* kp = (const float4*)(kc + (ulong)min(lo + kj, hi - 1) * MLA_ROW + sl);
            #pragma unroll
            for (uint i = 0; i < MLA_SL / 4; i++) kr[i] = kp[i];
        }
        __syncthreads();
        for (uint base = lo; base < hi; base += MLA_K) {
            float s[MLA_H];
            #pragma unroll
            for (uint r = 0; r < MLA_H; r++) {
                const float* qr = sq + r * MLA_QS + sl;
                float a = 0;
                #pragma unroll
                for (uint i = 0; i < MLA_SL / 4; i++)
                    a += qr[4 * i] * kr[i].x + qr[4 * i + 1] * kr[i].y + qr[4 * i + 2] * kr[i].z +
                         qr[4 * i + 3] * kr[i].w;
                s[r] = a;
            }
            // The next step's slice, read while this one finishes.
            if (base + MLA_K < hi) {
                uint pos = min(base + MLA_K + kj, hi - 1);
                const float4* kp = (const float4*)(kc + (ulong)pos * MLA_ROW + sl);
                #pragma unroll
                for (uint i = 0; i < MLA_SL / 4; i++) kr[i] = kp[i];
            }
            // Lanes 16.. hold the next slice of the same keys.
            #pragma unroll
            for (uint r = 0; r < MLA_H; r++) s[r] += __shfl_xor_sync(0xffffffffu, s[r], 16);
            if (lane < MLA_K) {
                #pragma unroll
                for (uint r = 0; r < MLA_H; r++) ps[(warp * MLA_H + r) * MLA_K + lane] = s[r];
            }
            __syncthreads();
            {
                uint r = tid / MLA_K, j = tid % MLA_K;
                float v = 0;
                #pragma unroll
                for (uint w = 0; w < 8; w++) v += ps[(w * MLA_H + r) * MLA_K + j];
                sp[tid] = base + j < hi ? v : NEG_INF;
            }
            __syncthreads();
            if (tid < MLA_H) {
                float* row = sp + tid * MLA_K;
                float mx = m;
                for (uint j = 0; j < MLA_K; j++) mx = fmaxf(mx, row[j]);
                float sum = 0;
                for (uint j = 0; j < MLA_K; j++) {
                    float pj = __expf(row[j] - mx);
                    row[j] = pj;
                    sum += pj;
                }
                float corr = __expf(m - mx);
                l = l * corr + sum;
                m = mx;
                sc[tid] = corr;
            }
            __syncthreads();
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                float c = sc[pr + r];
                #pragma unroll
                for (uint i = 0; i < 8; i++) o[r][i] *= c;
            }
            uint nk = min((uint)MLA_K, hi - base);
            for (uint j = 0; j < nk; j++) {
                const float4* vp =
                    (const float4*)(kc + (ulong)(base + j) * MLA_ROW + MLA_ROPE + pc);
                float4 a = vp[0], b = vp[1];
                #pragma unroll
                for (uint r = 0; r < 4; r++) {
                    float p = sp[(pr + r) * MLA_K + j];
                    o[r][0] += p * a.x, o[r][1] += p * a.y, o[r][2] += p * a.z, o[r][3] += p * a.w;
                    o[r][4] += p * b.x, o[r][5] += p * b.y, o[r][6] += p * b.z, o[r][7] += p * b.w;
                }
            }
            // `sp` and `ps` are written again next step.
            __syncthreads();
        }
    }
    if (split) {
        // An empty part (past the context) leaves maximum -inf, sum 0 and zeros.
        ulong at = ((ulong)h0 * gridDim.z + blockIdx.z) * MLA_PART;
        if (tid < MLA_H) {
            part[at + (ulong)tid * gridDim.z * MLA_PART + MLA_LAT] = m;
            part[at + (ulong)tid * gridDim.z * MLA_PART + MLA_LAT + 1] = l;
        }
        #pragma unroll
        for (uint r = 0; r < 4; r++) {
            float* od = part + at + (ulong)(pr + r) * gridDim.z * MLA_PART + pc;
            #pragma unroll
            for (uint i = 0; i < 8; i++) od[i] = o[r][i];
        }
        return;
    }
    if (tid < MLA_H) sc[tid] = 1.0f / l;
    __syncthreads();
    #pragma unroll
    for (uint r = 0; r < 4; r++) {
        float* od = out + ((ulong)t * n_head + h0 + pr + r) * MLA_ROW + MLA_ROPE + pc;
        float inv = sc[pr + r];
        #pragma unroll
        for (uint i = 0; i < 8; i++) od[i] = o[r][i] * inv;
    }
}

// DeepSeek's cache rows and rotated query dims, one launch where copying, norming and rotating
// them took five (a decoded token's launches are most of its time). Blocks 0..n_kv each make
// cache row b from kv_a's row b (lat latent values, then rd key dims): the rotated key dims at
// position pos_kv + b, then the normed latent. Blocks from n_kv take a (token, head) pair p of
// the queries (q_hd values a head, the rotated ones last) and write its rotated dims at the
// start of its row of qr (lat + rd values a head), at position pos_q + p / n_head. The
// rotation is `rope`'s, interleaved pairs.
extern "C" __global__ void mla_rows(const float* kva, ulong kva_off, float* cache, ulong cache_off,
                                    const float* wn, uint n_kv, uint pos_kv, const float* q,
                                    ulong q_off, float* qr, ulong qr_off, uint q_hd, uint n_head,
                                    uint pos_q, uint lat, uint rd, const float* ff, uint has_ff,
                                    float theta, float eps) { PDL_WAIT();
    __shared__ float red[32];
    uint b = blockIdx.x, tid = threadIdx.x, row = lat + rd;
    const float* src;
    float* dst;
    uint pos;
    if (b < n_kv) {
        const float* in = kva + kva_off + (ulong)b * row;
        float* out = cache + cache_off + (ulong)b * row;
        float s = 0;
        for (uint i = tid; i < lat; i += blockDim.x) s += in[i] * in[i];
        s = block_sum(s, red);
        float sc = rsqrtf(s / (float)lat + eps);
        for (uint i = tid; i < lat; i += blockDim.x) out[rd + i] = in[i] * sc * wn[i];
        src = in + lat, dst = out, pos = pos_kv + b;
    } else {
        uint p = b - n_kv;
        src = q + q_off + (ulong)p * q_hd + (q_hd - rd);
        dst = qr + qr_off + (ulong)p * row;
        pos = pos_q + p / n_head;
    }
    if (tid < rd / 2) {
        float freq = powf(theta, -2.0f * (float)tid / (float)rd);
        if (has_ff) freq /= ff[tid];
        float s, c;
        sincosf((float)pos * freq, &s, &c);
        float x0 = src[2 * tid], x1 = src[2 * tid + 1];
        dst[2 * tid] = x0 * c - x1 * s;
        dst[2 * tid + 1] = x0 * s + x1 * c;
    }
}

// attention_mla's parts of one token's head blockIdx.x, combined into its output.
extern "C" __global__ void attention_mla_merge(const float* part, float* out, uint n_parts) { PDL_WAIT();
    uint h = blockIdx.x;
    const float* p = part + (ulong)h * n_parts * MLA_PART;
    float mx = NEG_INF, l = 0;
    for (uint i = 0; i < n_parts; i++) mx = fmaxf(mx, p[i * MLA_PART + MLA_LAT]);
    for (uint i = 0; i < n_parts; i++)
        l += p[i * MLA_PART + MLA_LAT + 1] * __expf(p[i * MLA_PART + MLA_LAT] - mx);
    for (uint c = threadIdx.x; c < MLA_LAT; c += blockDim.x) {
        float acc = 0;
        for (uint i = 0; i < n_parts; i++)
            acc += p[i * MLA_PART + c] * __expf(p[i * MLA_PART + MLA_LAT] - mx);
        out[(ulong)h * MLA_ROW + MLA_ROPE + c] = acc / l;
    }
}

extern "C" __global__ void axpy(float* a, ulong a_off, const float* b, ulong b_off, uint n, float alpha) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[a_off + i] += alpha * b[b_off + i];
}

// Zeroes rows base.. (`rows` of them) of the n tokens at a, `ldy` values each.
extern "C" __global__ void zero_rows(float* a, ulong a_off, uint ldy, uint base, uint rows, uint n) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * n) a[a_off + (ulong)(i / rows) * ldy + base + i % rows] = 0;
}

// a (n values, rows of m) += b (m values) on every row.
extern "C" __global__ void add_bias(float* a, ulong a_off, const float* b, uint n, uint m) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[a_off + i] += b[i % m];
}

// `quant` as for rmsnorm.
extern "C" __global__ void swiglu(float* g, ulong g_off, const float* u, ulong u_off, uint n,
                                  signed char* xq, float* xd, float* xs, uint quant) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = g[g_off + i];
        v = v / (1.0f + expf(-v)) * u[u_off + i];
        g[g_off + i] = v;
        if (quant == 1) quant_block(v, i / 32, xq, xd, xs);
        if (quant == 2) ((unsigned short*)xq)[i] = f2h(v);
    }
}

// x holds n_heads heads of consecutive tokens, heads_per_tok each, the first at position
// pos + *posd; x2 likewise (the keys, after the queries). With `store` (rope_dim == head_dim),
// the rotated keys go to the cache rows kdst from that position on instead of back into x2,
// and vsrc's n_heads2 heads are copied to vdst there: a decoded token's launches then take
// its position from the device word and are the same every token.
extern "C" __global__ void rope(float* x, ulong x_off, const float* ff, uint has_ff, uint n_heads,
                                uint head_dim, uint rope_dim, uint pos, float theta, uint neox,
                                uint heads_per_tok, float* x2, ulong x2_off, uint n_heads2,
                                uint heads_per_tok2, const uint* posd, float* kdst,
                                const float* vsrc, float* vdst, uint kv_dim, uint store) { PDL_WAIT();
    pos += *posd;
    uint half_dim = rope_dim / 2;
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    float* out = 0;
    if (gid >= n_heads * half_dim) {
        gid -= n_heads * half_dim;
        if (gid >= n_heads2 * half_dim) {
            gid -= n_heads2 * half_dim;
            if (store && gid < n_heads2 * head_dim) vdst[(ulong)pos * kv_dim + gid] = vsrc[gid];
            return;
        }
        x = x2;
        x_off = x2_off;
        heads_per_tok = heads_per_tok2;
        if (store) out = kdst + (ulong)pos * kv_dim;
    }
    uint hh = gid / half_dim, i = gid % half_dim;
    float freq = powf(theta, -2.0f * (float)i / (float)rope_dim);
    if (has_ff) freq /= ff[i];
    float s, c;
    sincosf((float)(pos + hh / heads_per_tok) * freq, &s, &c);
    float* hd = x + x_off + (ulong)hh * head_dim;
    float* od = out ? out + (ulong)hh * head_dim : hd;
    uint a = neox ? i : 2 * i;
    uint b = neox ? i + half_dim : 2 * i + 1;
    float x0 = hd[a], x1 = hd[b];
    od[a] = x0 * c - x1 * s;
    od[b] = x0 * s + x1 * c;
}

// rmsnorm over each head (weights wq for x's heads, wk for x2's), then rope: Qwen3 normalizes
// its queries and keys, and this saves a token two launches a layer. One block per head, a
// thread per value: head_dim threads, a multiple of 32. posd, kdst, vsrc, vdst, kv_dim and
// store as in `rope`: with store, n_heads2 more blocks copy V.
extern "C" __global__ void norm_rope(float* x, ulong x_off, const float* wq, const float* ff,
                                     uint has_ff, uint n_heads, uint head_dim, uint rope_dim,
                                     uint pos, float theta, uint neox, uint heads_per_tok,
                                     float* x2, ulong x2_off, const float* wk,
                                     uint heads_per_tok2, float eps, const uint* posd,
                                     float* kdst, const float* vsrc, float* vdst, uint kv_dim,
                                     uint n_heads2, uint store) { PDL_WAIT();
    __shared__ float red[32];
    __shared__ float val[1024];
    pos += *posd;
    uint hh = blockIdx.x, i = threadIdx.x, half_dim = rope_dim / 2;
    const float* wn = wq;
    float* out = 0;
    if (hh >= n_heads + n_heads2) {
        hh -= n_heads + n_heads2;
        ulong at = (ulong)hh * head_dim + i;
        vdst[(ulong)pos * kv_dim + at] = vsrc[at];
        return;
    }
    if (hh >= n_heads) {
        hh -= n_heads;
        x = x2;
        x_off = x2_off;
        heads_per_tok = heads_per_tok2;
        wn = wk;
        if (store) out = kdst + (ulong)pos * kv_dim;
    }
    float* hd = x + x_off + (ulong)hh * head_dim;
    float* od = out ? out + (ulong)hh * head_dim : hd;
    float v = hd[i], wv = wn[i];
    float s = block_sum(v * v, red);
    v = v * rsqrtf(s / (float)head_dim + eps) * wv;
    val[i] = v;
    __syncthreads();
    if (i >= rope_dim) {
        od[i] = v;
        return;
    }
    // This value's pair, its other half, and whether this is the first of the two.
    uint j = neox ? i % half_dim : i / 2;
    bool first = neox ? i < half_dim : !(i & 1);
    uint other = neox ? (first ? i + half_dim : i - half_dim) : i ^ 1;
    float freq = powf(theta, -2.0f * (float)j / (float)rope_dim);
    if (has_ff) freq /= ff[j];
    float sn, c;
    sincosf((float)(pos + hh / heads_per_tok) * freq, &sn, &c);
    float o = val[other];
    od[i] = first ? v * c - o * sn : o * sn + v * c;
}

__device__ inline uint warp_min_u(uint v) {
    for (int o = 16; o > 0; o >>= 1) {
        uint u = __shfl_xor_sync(0xffffffff, v, o);
        v = u < v ? u : v;
    }
    return v;
}

#define TOPK_REG 8
// One warp per token: softmax over its n_expert router logits, then the k largest as its ids[]
// and w[] (renormalized to sum to 1 when norm is set). With a shared expert, a token has k + 1
// weights, the last its sigmoid gate. Takes up to 2048 experts (64 per lane).
extern "C" __global__ void moe_topk(const float* logits, const float* shared_gate, uint* ids,
                                    float* w, uint n_expert, uint k, uint norm, uint shared) { PDL_WAIT();
    // The logits and the chosen weights are kept in shared memory: every pass over device
    // memory would wait out its latency once per read.
    __shared__ float lg[2048];
    __shared__ float wk[2048];
    uint lane = threadIdx.x, tok = blockIdx.x;
    logits += (ulong)tok * n_expert;
    shared_gate += tok;
    ids += (ulong)tok * k;
    w += (ulong)tok * (k + shared);
    float chosen = 0;
    if (n_expert <= 32 * TOPK_REG) {
        // A lane's experts in registers, and one reduction of (logit, expert) a pick: through
        // shared memory with a maximum and then a minimum it took 7 us a decoded token's layer
        // (Qwen4's 256 experts), llama.cpp's way 3.2.
        float v[TOPK_REG], mx = NEG_INF;
#pragma unroll
        for (uint j = 0; j < TOPK_REG; j++) {
            uint e = lane + 32 * j;
            v[j] = e < n_expert ? logits[e] : NEG_INF;
            mx = fmaxf(mx, v[j]);
        }
        mx = warp_max(mx);
        float sum = 0;
#pragma unroll
        for (uint j = 0; j < TOPK_REG; j++)
            if (lane + 32 * j < n_expert) sum += expf(v[j] - mx);
        sum = warp_sum(sum);
        for (uint i = 0; i < k; i++) {
            float bv = NEG_INF;
            uint be = 0xffffffffu;
#pragma unroll
            for (uint j = 0; j < TOPK_REG; j++) {
                if (v[j] > bv) {
                    bv = v[j];
                    be = lane + 32 * j;
                }
            }
            // The largest logit, the lowest expert among equals.
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, o);
                uint oe = __shfl_xor_sync(0xffffffff, be, o);
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov;
                    be = oe;
                }
            }
#pragma unroll
            for (uint j = 0; j < TOPK_REG; j++)
                if (lane + 32 * j == be) v[j] = NEG_INF;
            float wi = expf(bv - mx) / sum;
            chosen += wi;
            if (lane == 0) {
                ids[i] = be < n_expert ? be : 0;  // no winner (NaN logits): stay inside the stack
                wk[i] = wi;
            }
        }
        __syncwarp();
        for (uint i = lane; i < k; i += 32) w[i] = norm ? wk[i] / chosen : wk[i];
        if (lane == 0 && shared) w[k] = 1.0f / (1.0f + expf(-shared_gate[0]));
        return;
    }
    float mx = NEG_INF;
    for (uint e = lane; e < n_expert; e += 32) {
        lg[e] = logits[e];
        mx = fmaxf(mx, lg[e]);
    }
    mx = warp_max(mx);
    float sum = 0;
    for (uint e = lane; e < n_expert; e += 32) sum += expf(lg[e] - mx);
    sum = warp_sum(sum);
    ulong taken = 0;
    for (uint i = 0; i < k; i++) {
        float bv = NEG_INF;
        uint be = 0xffffffffu;
        for (uint e = lane, j = 0; e < n_expert; e += 32, j++) {
            if (!((taken >> j) & 1) && lg[e] > bv) {
                bv = lg[e];
                be = e;
            }
        }
        float best = warp_max(bv);
        uint win = warp_min_u(bv == best ? be : 0xffffffffu);
        if (win == be && win < n_expert) taken |= 1ull << (win / 32);
        float wi = expf(best - mx) / sum;
        chosen += wi;
        if (lane == 0) {
            ids[i] = win < n_expert ? win : 0;  // no winner (NaN logits): stay inside the stack
            wk[i] = wi;
        }
    }
    __syncwarp();
    for (uint i = lane; i < k; i += 32) w[i] = norm ? wk[i] / chosen : wk[i];
    if (lane == 0 && shared) w[k] = 1.0f / (1.0f + expf(-shared_gate[0]));
}

// Row t of x (n_tok rows of n) += sum over r < m of w[t * w_stride + r] * src row t * m + r:
// each token's chosen experts' outputs, combined.
extern "C" __global__ void moe_combine(float* x, ulong x_off, const float* src, ulong src_off,
                                       const float* w, ulong w_off, uint w_stride, uint n,
                                       uint m, uint n_tok) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n_tok) return;
    uint t = i / n, j = i % n;
    const float* wt = w + w_off + (ulong)t * w_stride;
    const float* rows = src + src_off + (ulong)t * m * n + j;
    float s = 0;
    for (uint r = 0; r < m; r++) s += wt[r] * rows[(ulong)r * n];
    x[x_off + i] += s;
}

// One block per query head (x) and token (y): token tok0 + y of the batch attends to the first
// n_pos + *posd + tok0 + y cached positions. `scores` is one row of max_ctx per block. Needs
// head_dim <= blockDim.x <= 1024. With `quant` (head_dim a multiple of 32), the result is
// quantized into xq, xd, xs as well.
extern "C" __global__ void attention(const float* q, const float* kc, const float* vc, float* out,
                                     float* scores, uint n_head, uint n_kv, uint head_dim, uint n_pos,
                                     uint kv_dim, uint max_ctx, float scale, uint tok0,
                                     signed char* xq, float* xd, float* xs, uint quant,
                                     const uint* posd) { PDL_WAIT();
    __shared__ float red[32];
    __shared__ float part[1024];
    uint hh = blockIdx.x;
    uint tok = tok0 + blockIdx.y;
    n_pos += *posd + tok;
    uint kv_off = (hh / (n_head / n_kv)) * head_dim;
    const float* qh = q + ((ulong)tok * n_head + hh) * head_dim;
    float* oh = out + ((ulong)tok * n_head + hh) * head_dim;
    float* sc = scores + ((ulong)blockIdx.y * n_head + hh) * max_ctx;
    // Scores: a warp per position, its lanes across the head's values, so K is read in order.
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32, n_warps = blockDim.x / 32;
    float mx = NEG_INF;
    for (uint t = warp; t < n_pos; t += n_warps) {
        const float* k = kc + (ulong)t * kv_dim + kv_off;
        float s = 0;
        for (uint d = lane; d < head_dim; d += 32) s += qh[d] * k[d];
        s = warp_sum(s) * scale;
        if (lane == 0) sc[t] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx, red);
    float sum = 0;
    for (uint t = threadIdx.x; t < n_pos; t += blockDim.x) {
        float e = expf(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
    sum = block_sum(sum, red);  // its __syncthreads also orders the sc[] writes above
    // The weighted sum of V: `parts` threads per output value, each over every parts-th
    // position, so no thread walks the whole context.
    uint parts = blockDim.x / head_dim;
    uint d = threadIdx.x % head_dim, pt = threadIdx.x / head_dim;
    if (pt < parts) {
        float o = 0;
        for (uint t = pt; t < n_pos; t += parts) o += sc[t] * vc[(ulong)t * kv_dim + kv_off + d];
        part[pt * head_dim + d] = o;
    }
    __syncthreads();
    if (pt == 0) {
        float o = 0;
        for (uint p = 0; p < parts; p++) o += part[p * head_dim + d];
        o /= sum;
        oh[d] = o;
        if (quant) quant_block(o, (((ulong)tok * n_head + hh) * head_dim + d) / 32, xq, xd, xs);
    }
}

// Decode attention, in two launches so a long context is read by many blocks at once.
// `attention_part`: one block of AP_T threads per KV head (x) and 32 cached positions (y).
// The up to AP_G query heads sharing the KV head are scored together, so K and V are read
// once. Each block's softmax is relative to its own maximum; it writes that, the sum and the
// unnormalized weighted V per query head to `parts` (head_dim + 2 floats per head and block),
// which `attention_merge` combines. Needs head_dim <= AP_T and a multiple of 4. Under about
// 128 positions the second launch costs more than `attention` loses by reading in turn.
// The context is n_pos + *posd positions; blocks past its end leave an empty part, so the
// grid need not change every 32 positions. With `ratio` (sparse attention, Qwen4) it is the
// positions of the first min(n_pos / ratio, keep) blocks `sel` lists, in that order, then those
// of the incomplete block (`attention_sparse`'s for one token).
#define AP_T 256
#define AP_G 8   // AP_T / 32: a warp per query head in the softmax
#define AP_B 8   // reads issued together
#define AP_V 16  // values of V a thread reads at the start
#define AP_M 32  // values of the parts a merging thread reads at the start
#define AP_PARTS 2048

extern "C" __global__ void attention_part(const float* q, const float* kc, const float* vc,
                                          float* parts, uint n_head, uint n_kv, uint head_dim,
                                          uint n_pos, uint kv_dim, float scale,
                                          const uint* posd, const uint* sel, uint ratio,
                                          uint keep) { PDL_WAIT();
    __shared__ float qs[AP_G * AP_T];
    __shared__ float sc[AP_G * AP_T];
    __shared__ float ev[AP_G * 32];
    __shared__ float ms[AP_G * 2];
    uint tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    uint g_n = n_head / n_kv, h0 = blockIdx.x * g_n;
    n_pos += *posd;
    uint nk = 0, tail = 0;
    if (ratio) {
        nk = min(n_pos / ratio, keep);
        tail = n_pos - n_pos % ratio;
        n_pos = nk * ratio + n_pos % ratio;
    }
    // The cache row of attended position i.
    auto row = [&](uint i) -> ulong {
        if (!ratio) return i;
        uint j = i / ratio;
        return j < nk ? (ulong)sel[j] * ratio + i % ratio : tail + (i - nk * ratio);
    };
    uint base = blockIdx.y * 32;
    if (base >= n_pos) {
        for (uint i = tid; i < g_n * (head_dim + 2); i += AP_T) {
            uint g = i / (head_dim + 2), j = i % (head_dim + 2);
            float* part = parts + ((ulong)(h0 + g) * gridDim.y + blockIdx.y) * (head_dim + 2);
            part[j] = j == head_dim ? NEG_INF : 0.0f;
        }
        return;
    }
    uint cnt = min(32u, n_pos - base);
    ulong kv_off = (ulong)blockIdx.x * head_dim;
    // The block's reads of K and V are all issued here, before anything waits on one: a read
    // that is used at once makes the thread wait out the memory latency, and K, the scores'
    // softmax and V were three such waits in a row. For K, 8 threads per position (the lane)
    // take every 8th group of 4 values of its row (head_dim <= AP_T: at most AP_B groups).
    // For V, `np` threads per output value take every np-th position.
    uint n4 = head_dim / 4;
    uint np = AP_T / head_dim, d = tid % head_dim, pt = tid / head_dim;
    const float4* k = (const float4*)(kc + kv_off + row(base + min(lane, cnt - 1)) * kv_dim);
    float4 kk[AP_B];
    for (uint j = 0; j < AP_B; j++)
        if (warp + 8 * j < n4) kk[j] = k[warp + 8 * j];
    float vv[AP_V];
    for (uint j = 0; j < AP_V; j++)
        if (pt + j * np < cnt) vv[j] = vc[kv_off + row(base + pt + j * np) * kv_dim + d];
    for (uint i = tid; i < g_n * head_dim; i += AP_T) qs[i] = q[(ulong)h0 * head_dim + i];
    __syncthreads();
    // Scores, against four query heads at a time.
    for (uint g0 = 0; g0 < g_n; g0 += 4) {
        float s[4] = {0, 0, 0, 0};
        if (lane < cnt) {
            for (uint j = 0; j < AP_B && warp + 8 * j < n4; j++) {
                for (uint i = 0; i < 4 && g0 + i < g_n; i++) {
                    const float* qg = qs + (g0 + i) * head_dim + 4 * (warp + 8 * j);
                    s[i] += qg[0] * kk[j].x + qg[1] * kk[j].y + qg[2] * kk[j].z
                        + qg[3] * kk[j].w;
                }
            }
        }
        for (uint i = 0; i < 4; i++) sc[(g0 + i) % AP_G * AP_T + tid] = s[i];
    }
    __syncthreads();
    // Softmax within the block: warp g takes query head g, its lanes the positions.
    if (warp < g_n) {
        float v = 0;
        for (uint j = 0; j < 8; j++) v += sc[warp * AP_T + 32 * j + lane];
        v = lane < cnt ? v * scale : NEG_INF;
        float mx = warp_max(v);
        float e = lane < cnt ? expf(v - mx) : 0.0f;
        ev[warp * 32 + lane] = e;
        float sum = warp_sum(e);
        if (lane == 0) {
            ms[2 * warp] = mx;
            ms[2 * warp + 1] = sum;
        }
    }
    __syncthreads();
    // The weighted sum of V.
    for (uint g0 = 0; g0 < g_n; g0 += 4) {
        float o[4] = {0, 0, 0, 0};
        if (pt < np) {
            for (uint j = 0; j < AP_V && pt + j * np < cnt; j++)
                for (uint i = 0; i < 4; i++) o[i] += ev[(g0 + i) % AP_G * 32 + pt + j * np] * vv[j];
            for (uint p0 = pt + AP_V * np; p0 < cnt; p0 += np * AP_B) {
                float v[AP_B];
                for (uint j = 0; j < AP_B; j++)
                    v[j] = vc[kv_off + row(base + min(p0 + j * np, cnt - 1)) * kv_dim + d];
                for (uint j = 0; j < AP_B && p0 + j * np < cnt; j++)
                    for (uint i = 0; i < 4; i++)
                        o[i] += ev[(g0 + i) % AP_G * 32 + p0 + j * np] * v[j];
            }
        }
        for (uint i = 0; i < 4; i++) sc[(g0 + i) % AP_G * AP_T + tid] = o[i];
    }
    __syncthreads();
    if (pt != 0) return;
    for (uint g = 0; g < g_n; g++) {
        float o = 0;
        for (uint p = 0; p < np; p++) o += sc[g * AP_T + p * head_dim + d];
        float* part = parts + ((ulong)(h0 + g) * gridDim.y + blockIdx.y) * (head_dim + 2);
        part[d] = o;
        if (d == 0) {
            part[head_dim] = ms[2 * g];
            part[head_dim + 1] = ms[2 * g + 1];
        }
    }
}

// One block of AP_T threads per query head: the head's `n_parts` (at most AP_PARTS) partial
// results rescaled to their common maximum, added and normalized. `quant` as in `attention`.
extern "C" __global__ void attention_merge(const float* parts, float* out, uint head_dim,
                                           uint n_parts, signed char* xq, float* xd, float* xs,
                                           uint quant) { PDL_WAIT();
    __shared__ float red[32];
    __shared__ float wf[AP_PARTS];
    __shared__ float pa[AP_T];
    uint tid = threadIdx.x, stride = head_dim + 2;
    const float* part = parts + (ulong)blockIdx.x * n_parts * stride;
    // As in `attention_part`, a thread's first reads are issued before it waits on any.
    uint np = AP_T / head_dim, d = tid % head_dim, pt = tid / head_dim;
    uint c1 = min(tid, n_parts - 1);
    float m0 = part[c1 * stride + head_dim], s0 = part[c1 * stride + head_dim + 1];
    float vv[AP_M];
    for (uint j = 0; j < AP_M; j++)
        if (pt + j * np < n_parts) vv[j] = part[(pt + j * np) * stride + d];
    float mx = tid < n_parts ? m0 : NEG_INF;
    for (uint c = tid + AP_T; c < n_parts; c += AP_T)
        mx = fmaxf(mx, part[c * stride + head_dim]);
    mx = block_max(mx, red);
    float sum = 0;
    if (tid < n_parts) {
        float f = expf(m0 - mx);
        wf[tid] = f;
        sum = s0 * f;
    }
    for (uint c = tid + AP_T; c < n_parts; c += AP_T) {
        float f = expf(part[c * stride + head_dim] - mx);
        wf[c] = f;
        sum += part[c * stride + head_dim + 1] * f;
    }
    sum = block_sum(sum, red);  // its __syncthreads also orders the wf[] writes
    // `np` threads per output value, each over every np-th part.
    float o = 0;
    if (pt < np) {
        for (uint j = 0; j < AP_M && pt + j * np < n_parts; j++) o += vv[j] * wf[pt + j * np];
        for (uint c0 = pt + AP_M * np; c0 < n_parts; c0 += np * AP_B) {
            float v[AP_B];
            for (uint j = 0; j < AP_B; j++)
                v[j] = part[min(c0 + j * np, n_parts - 1) * stride + d];
            for (uint j = 0; j < AP_B && c0 + j * np < n_parts; j++) o += v[j] * wf[c0 + j * np];
        }
    }
    pa[tid] = o;
    __syncthreads();
    if (pt != 0) return;
    o = 0;
    for (uint p = 0; p < np; p++) o += pa[p * head_dim + d];
    o /= sum;
    out[(ulong)blockIdx.x * head_dim + d] = o;
    if (quant) quant_block(o, ((ulong)blockIdx.x * head_dim + d) / 32, xq, xd, xs);
}

// Prompt attention as tiled products, in three launches, so that a tile of K or V is read
// once for all the queries it meets: `attention` reads every cached row again for each query
// head and token. A query row is a (token, query head) pair; AB tokens' worth of the heads
// sharing a KV head make a tile of 32 rows, so heads per KV head must divide 32. Needs
// head_dim <= 128 and a multiple of 4. `scores` holds a row of max_ctx per head and token of
// the launch; token tok0 + t attends to the first n_pos + tok0 + t positions.

// Scores: one block of 256 threads per KV head (x), 32 cached positions (y) and tile of query
// rows (z). Thread (rows 4 rg.., position p) takes four scores.
extern "C" __global__ void attn_scores(const float* q, const float* kc, float* scores,
                                       uint n_head, uint n_kv, uint head_dim, uint n_pos,
                                       uint kv_dim, uint max_ctx, float scale, uint tok0,
                                       uint n_tok) { PDL_WAIT();
    __shared__ float ks[32 * 129];  // rows padded by one, so a warp's reads fall in 32 banks
    __shared__ float qs[32 * 128];
    uint tid = threadIdx.x, g_n = n_head / n_kv, tpt = 32 / g_n;
    uint base = blockIdx.y * 32, t0 = blockIdx.z * tpt;
    uint t_end = min(t0 + tpt, n_tok);
    if (base >= n_pos + tok0 + t_end - 1) return;  // past what the tile's last token sees
    // Both tiles in 16-byte reads (at most 4 each a thread), all issued before the first store.
    uint n4 = head_dim / 4;
    float4 kr[4], qr[4];
    _Pragma("unroll")
    for (uint j = 0; j < 4; j++) {
        uint i = tid + j * blockDim.x, r = i / n4, d = 4 * (i % n4), t = t0 + r / g_n;
        kr[j] = qr[j] = make_float4(0, 0, 0, 0);
        if (i >= 32 * n4) continue;
        if (base + r < n_pos + tok0 + t_end - 1)
            kr[j] = *(const float4*)(kc + (ulong)(base + r) * kv_dim + blockIdx.x * head_dim + d);
        if (t < n_tok)
            qr[j] = *(const float4*)(
                q + ((ulong)(tok0 + t) * n_head + blockIdx.x * g_n + r % g_n) * head_dim + d);
    }
    _Pragma("unroll")
    for (uint j = 0; j < 4; j++) {
        uint i = tid + j * blockDim.x, r = i / n4, d = 4 * (i % n4);
        if (i >= 32 * n4) continue;
        float* kd = ks + r * (head_dim + 1) + d;
        kd[0] = kr[j].x, kd[1] = kr[j].y, kd[2] = kr[j].z, kd[3] = kr[j].w;
        *(float4*)(qs + r * head_dim + d) = qr[j];
    }
    __syncthreads();
    uint p = tid % 32, rg = tid / 32;
    const float* k = ks + p * (head_dim + 1);
    const float* q4 = qs + 4 * rg * head_dim;
    float s[4] = {0, 0, 0, 0};
    for (uint d = 0; d < head_dim; d++) {
        float kd = k[d];
        _Pragma("unroll")
        for (uint j = 0; j < 4; j++) s[j] += q4[j * head_dim + d] * kd;
    }
    for (uint j = 0; j < 4; j++) {
        uint r = 4 * rg + j, t = t0 + r / g_n;
        if (t < n_tok && base + p < n_pos + tok0 + t)
            scores[((ulong)t * n_head + blockIdx.x * g_n + r % g_n) * max_ctx + base + p] =
                s[j] * scale;
    }
}

// Softmax of each row of scores in place: one block per query head (x) and token (y).
// With `ratio` (sparse attention), a token past `keep` complete blocks of that many positions
// attends only to the blocks its row of `sel` lists (`keep` a token, by the chunk's token
// index) and its incomplete one; the others' weights are 0. At most SM_BITS * 32 blocks.
#define SM_BITS 2048
extern "C" __global__ void attn_softmax(float* scores, uint n_head, uint n_pos, uint max_ctx,
                                        uint tok0, const uint* sel, uint ratio, uint keep) { PDL_WAIT();
    __shared__ float red[32];
    __shared__ uint kept[SM_BITS];
    float* sc = scores + ((ulong)blockIdx.y * n_head + blockIdx.x) * max_ctx;
    uint n = n_pos + tok0 + blockIdx.y;
    uint full = ratio && n / ratio > keep ? n - n % ratio : 0;  // masked below this
    if (full) {
        uint words = (n / ratio + 31) / 32;
        for (uint w = threadIdx.x; w < words; w += blockDim.x) kept[w] = 0;
        __syncthreads();
        const uint* s = sel + (ulong)(tok0 + blockIdx.y) * keep;
        for (uint j = threadIdx.x; j < keep; j += blockDim.x) atomicOr(&kept[s[j] / 32], 1u << s[j] % 32);
        __syncthreads();
    }
    auto on = [&](uint t) { return t >= full || (kept[t / ratio / 32] >> (t / ratio % 32) & 1); };
    float mx = NEG_INF;
    for (uint t = threadIdx.x; t < n; t += blockDim.x)
        if (on(t)) mx = fmaxf(mx, sc[t]);
    mx = block_max(mx, red);
    float sum = 0;
    for (uint t = threadIdx.x; t < n; t += blockDim.x)
        if (on(t)) sum += expf(sc[t] - mx);
    sum = block_sum(sum, red);
    for (uint t = threadIdx.x; t < n; t += blockDim.x) sc[t] = on(t) ? expf(sc[t] - mx) / sum : 0.0f;
}

// The weighted sums of V: one block of 2 head_dim threads per KV head (x) and tile of query
// rows (y), walking the context 32 positions at a time. Thread (rows 4 rg.., values 4 dq..)
// keeps 16 sums. A step's tiles are read into registers while the step before is multiplied,
// so no step waits on memory: a thread takes 4 16-byte words of V and up to PV_S scores.
#define PV_S 8
#define PV_READ(BASE)                                                                          \
    _Pragma("unroll")                                                                          \
    for (uint j = 0; j < 4; j++) {                                                             \
        uint i = tid + j * blockDim.x, p = i / n4;                                             \
        vr[j] = (BASE) + p < limit                                                             \
            ? *(const float4*)(vc + (ulong)((BASE) + p) * kv_dim + blockIdx.x * head_dim       \
                               + 4 * (i % n4))                                                 \
            : make_float4(0, 0, 0, 0);                                                         \
    }                                                                                          \
    _Pragma("unroll")                                                                          \
    for (uint j = 0; j < PV_S; j++) {                                                          \
        uint i = tid + j * blockDim.x, r = i / 32, p = i % 32, t = t0 + r / g_n;               \
        sr[j] = i < 32 * 32 && t < n_tok && (BASE) + p < n_pos + tok0 + t                      \
            ? scores[((ulong)t * n_head + blockIdx.x * g_n + r % g_n) * max_ctx + (BASE) + p]  \
            : 0.0f;                                                                            \
    }
extern "C" __global__ void attn_pv(const float* scores, const float* vc, float* out,
                                   uint n_head, uint n_kv, uint head_dim, uint n_pos,
                                   uint kv_dim, uint max_ctx, uint tok0, uint n_tok) { PDL_WAIT();
    __shared__ float vs[32 * 128];
    __shared__ float ps[32 * 32];
    uint tid = threadIdx.x, g_n = n_head / n_kv, tpt = 32 / g_n, t0 = blockIdx.y * tpt;
    uint t_end = min(t0 + tpt, n_tok), limit = n_pos + tok0 + t_end - 1;
    uint n4 = head_dim / 4, dq = tid % n4, rg = tid / n4;
    float o[16];
    for (uint i = 0; i < 16; i++) o[i] = 0;
    float4 vr[4];
    float sr[PV_S];
    PV_READ(0)
    for (uint base = 0; base < limit; base += 32) {
        _Pragma("unroll")
        for (uint j = 0; j < 4; j++) *(float4*)(vs + 4 * (tid + j * blockDim.x)) = vr[j];
        _Pragma("unroll")
        for (uint j = 0; j < PV_S; j++)
            if (tid + j * blockDim.x < 32 * 32) ps[tid + j * blockDim.x] = sr[j];
        for (uint i = tid + PV_S * blockDim.x; i < 32 * 32; i += blockDim.x) {
            uint r = i / 32, p = i % 32, t = t0 + r / g_n;
            ps[i] = t < n_tok && base + p < n_pos + tok0 + t
                ? scores[((ulong)t * n_head + blockIdx.x * g_n + r % g_n) * max_ctx + base + p]
                : 0.0f;
        }
        if (base + 32 < limit) {
            PV_READ(base + 32)
        }
        __syncthreads();
        for (uint p = 0; p < 32; p++) {
            const float* v = vs + p * head_dim + 4 * dq;
            _Pragma("unroll")
            for (uint j = 0; j < 4; j++) {
                float pr = ps[(4 * rg + j) * 32 + p];
                _Pragma("unroll")
                for (uint i = 0; i < 4; i++) o[4 * j + i] += pr * v[i];
            }
        }
        __syncthreads();
    }
    for (uint j = 0; j < 4; j++) {
        uint r = 4 * rg + j, t = t0 + r / g_n;
        if (t >= n_tok) continue;
        float* oh = out + ((ulong)(tok0 + t) * n_head + blockIdx.x * g_n + r % g_n) * head_dim;
        for (uint i = 0; i < 4; i++) oh[4 * dq + i] = o[4 * j + i];
    }
}
// y += W x for an F32 matrix over many tokens (the MoE router): a block of 256 threads takes
// 32 rows by 32 tokens and part blockIdx.z % parts of the columns, 32 at a time through shared
// memory, a thread 2 rows by 2 tokens; the parts add into y, which the caller zeroes. The
// one-warp-per-row matmul ran 128 x 2048 by 512 tokens at 2 TFLOPS on an RTX 5090. Matrix
// blockIdx.z / parts of a stack (DeepSeek's heads) is w_stride bytes on, its x and y
// x_stride and y_stride values.
extern "C" __global__ void matmul_f32_tiled(const uchar* w, ulong w_off, const float* x,
                                            ulong x_off, float* y, ulong y_off, uint rows,
                                            uint cols, uint n_tok, uint parts, ulong w_stride,
                                            ulong x_stride, ulong y_stride) { PDL_WAIT();
    __shared__ float ws[32][33];
    __shared__ float xs[32][33];
    uint hb = blockIdx.z / parts, pz = blockIdx.z % parts;
    const float* W = (const float*)(w + w_off + hb * w_stride);
    x += x_off + hb * x_stride;
    y += y_off + hb * y_stride;
    uint tid = threadIdx.x, r0 = blockIdx.x * 32, t0 = blockIdx.y * 32;
    uint tr = tid % 16, tt = tid / 16;
    uint steps = cols / 32, s0 = pz * steps / parts;
    uint s1 = (pz + 1) * steps / parts;
    float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    float wv[4], xv[4];
    #define MF_READ(S)                                                                         \
        _Pragma("unroll")                                                                      \
        for (uint j = 0; j < 4; j++) {                                                         \
            uint i = tid + 256 * j, r = i / 32, c = 32 * (S) + i % 32;                         \
            wv[j] = r0 + r < rows ? W[(ulong)(r0 + r) * cols + c] : 0.0f;                      \
            xv[j] = t0 + r < n_tok ? x[(ulong)(t0 + r) * cols + c] : 0.0f;                     \
        }
    if (s0 < s1) {
        MF_READ(s0)
    }
    for (uint st = s0; st < s1; st++) {
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint i = tid + 256 * j;
            ws[i / 32][i % 32] = wv[j];
            xs[i / 32][i % 32] = xv[j];
        }
        __syncthreads();
        if (st + 1 < s1) {
            MF_READ(st + 1)
        }
        #pragma unroll
        for (uint c = 0; c < 32; c++) {
            float w0 = ws[tr][c], w1 = ws[tr + 16][c], x0 = xs[tt][c], x1 = xs[tt + 16][c];
            a00 = fmaf(w0, x0, a00);
            a01 = fmaf(w0, x1, a01);
            a10 = fmaf(w1, x0, a10);
            a11 = fmaf(w1, x1, a11);
        }
        __syncthreads();
    }
    #undef MF_READ
    float a[4] = {a00, a01, a10, a11};
    #pragma unroll
    for (uint j = 0; j < 4; j++) {
        uint r = r0 + tr + 16 * (j / 2), t = t0 + tt + 16 * (j % 2);
        if (r < rows && t < n_tok) atomicAdd(y + (ulong)t * rows + r, a[j]);
    }
}

// ---- Qwen4: residual streams (hyper-connections), gated DeltaNet, the n-gram embedding ----

// rmsnorm, row r taking weight row r % period (Qwen4's residual streams each have their own).
extern "C" __global__ void rmsnorm_periodic(const float* x, ulong x_off, float* out,
                                            ulong out_off, const float* w, uint n, float eps,
                                            uint period, signed char* xq, float* xd, float* xs,
                                            uint quant) { PDL_WAIT();
    __shared__ float red[32];
    const float* xr = x + x_off + (ulong)blockIdx.x * n;
    float* o = out + out_off + (ulong)blockIdx.x * n;
    const float* wr = w + (ulong)(blockIdx.x % period) * n;
    float s = 0;
    for (uint i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, red);
    float scale = rsqrtf(s / (float)n + eps);
    for (uint i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * scale * wr[i];
        o[i] = v;
        if (quant) quant_block(v, ((ulong)blockIdx.x * n + i) / 32, xq, xd, xs);
    }
}

__device__ inline float sigmoidf(float v) { return 1.0f / (1.0f + expf(-v)); }

// x[t][s][j] = e[t][j]: each token's embedding as all hc of its residual streams.
extern "C" __global__ void hc_spread(float* x, ulong x_off, const float* e, ulong e_off, uint n,
                                     uint hc, uint d) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc * d) return;
    x[x_off + i] = e[e_off + (ulong)(i / (hc * d)) * d + i % d];
}

// act[t][r] = silu(lo[t][r] inv) for the rank values of rows `stride` apart: the low-rank part
// of a hyper-connection's map down (its last hc values per row are the streams' weights).
extern "C" __global__ void hc_silu(const float* lo, ulong lo_off, float* act, ulong act_off,
                                   uint n, uint rank, uint stride, float inv, signed char* xq,
                                   float* xd, float* xs, uint quant) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rank) return;
    float v = lo[lo_off + (ulong)(i / rank) * stride + i % rank] * inv;
    v *= sigmoidf(v);
    act[act_off + i] = v;
    if (quant) quant_block(v, i / 32, xq, xd, xs);
}

// The streams mixed into one input: h[t][j] = inv sum_s xn[t][s][j] sigmoid(g[t][s][j]). Also
// zeroes zero[t][j], the block's output row, which the MoE adds into.
extern "C" __global__ void hc_merge(const float* xn, ulong xn_off, const float* g, ulong g_off,
                                    float* h, ulong h_off, float* zero, ulong z_off, uint n,
                                    uint d, uint hc, float inv, signed char* xq, float* xd,
                                    float* xs, uint quant) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    ulong base = (ulong)(i / d) * hc * d + i % d;
    float s = 0;
    for (uint k = 0; k < hc; k++) s += xn[xn_off + base + k * d] * sigmoidf(g[g_off + base + k * d]);
    h[h_off + i] = s * inv;
    zero[z_off + i] = 0.0f;
    if (quant) quant_block(s * inv, i / 32, xq, xd, xs);
}

// The block's output into each stream by its weight: x[t][s][j] += 2 sigmoid(lo[t][rank + s]
// inv) out[t][j].
extern "C" __global__ void hc_combine(float* x, ulong x_off, const float* out, ulong out_off,
                                      const float* lo, ulong lo_off, uint n, uint d, uint hc,
                                      uint rank, uint stride, float inv) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc * d) return;
    uint r = i / d, s = r % hc, t = r / hc;
    float w = lo[lo_off + (ulong)t * stride + rank + s] * inv;
    x[x_off + i] += 2.0f * sigmoidf(w) * out[out_off + (ulong)t * d + i % d];
}

// Depthwise causal conv and silu over n tokens: out[t][c] = silu(sum_k w[c][k] in(t + k dil)),
// in(i) being tail row i below keep = (taps - 1) dil, else input row i - keep (rows in_stride
// apart). A thread per channel takes the tokens under keep in order, which read the tail, then
// keeps the last keep inputs there for the next pass; `conv_silu_rows` takes the rest.
extern "C" __global__ void conv_silu(const float* x, ulong x_off, float* out, ulong out_off,
                                     float* tail, const float* w, uint n, uint ch, uint taps,
                                     uint dil, uint in_stride) { PDL_WAIT();
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    uint keep = (taps - 1) * dil;
    const float* xc = x + x_off + c;
    const float* wc = w + (ulong)c * taps;
    for (uint t = 0; t < n && t < keep; t++) {
        float s = 0;
        for (uint k = 0; k < taps; k++) {
            uint i = t + k * dil;
            s += wc[k] * (i < keep ? tail[(ulong)i * ch + c] : xc[(ulong)(i - keep) * in_stride]);
        }
        out[out_off + (ulong)t * ch + c] = s * sigmoidf(s);
    }
    // Row r of the new tail is input n + r of tail ++ x, which no earlier row overwrote.
    for (uint r = 0; r < keep; r++) {
        uint i = n + r;
        tail[(ulong)r * ch + c] = i < keep ? tail[(ulong)i * ch + c] : xc[(ulong)(i - keep) * in_stride];
    }
}

// `conv_silu`'s tokens from keep on, a thread per (token, channel): they read only the input,
// so they run side by side (a thread per channel took a prompt chunk's 512 tokens in order).
extern "C" __global__ void conv_silu_rows(const float* x, ulong x_off, float* out, ulong out_off,
                                          const float* w, uint n, uint ch, uint taps, uint dil,
                                          uint in_stride) { PDL_WAIT();
    uint keep = (taps - 1) * dil;
    ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (ulong)(n - keep) * ch) return;
    uint c = i % ch, t = keep + i / ch;
    const float* xc = x + x_off + c;
    const float* wc = w + (ulong)c * taps;
    float s = 0;
    for (uint k = 0; k < taps; k++) s += wc[k] * xc[(ulong)(t + k * dil - keep) * in_stride];
    out[out_off + (ulong)t * ch + c] = s * sigmoidf(s);
}

// Gated DeltaNet, a warp per DN_COLS state columns j0.. of value head h, over n tokens in order;
// the columns' state stays in registers. Lane l takes column j0 + l % DN_COLS, rows l / DN_COLS,
// + DN_LANES, ... (dk <= DN_LANES DN_ROWS), so a sum over a column is 3 shuffle steps for all
// the warp's columns at once (a column's rows over the whole warp took 2 full sums per column:
// 8.6 us a decoded token's layer, llama.cpp's layout 3.4). Columns of S update independently,
// so the warps share nothing. Per token: q and k (key head h % n_k) scaled to unit length;
// S = decay S; delta = (v - k^T S) beta; S += k delta^T; o = q^T S / sqrt(dk), computed from
// the old S as decay q^T S + (q . k) delta, written to o unnormed (`delta_norm` norms it over
// the head). beta = sigmoid(ba[t][h]), decay = exp(softplus(ba[t][n_v + h] + dt_bias[h]) a[h]).
#define DN_COLS 4
#define DN_LANES 8
#define DN_ROWS 16
__device__ inline float col_sum(float v) {
    for (int o = DN_COLS; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

extern "C" __global__ void delta_net(const float* qkv, ulong qkv_off, const float* ba,
                                     ulong ba_off, const float* dt_bias, const float* a,
                                     float* S, float* o, ulong o_off, uint n, uint dk, uint n_k,
                                     uint n_v, uint ch, float eps, float scale) { PDL_WAIT();
    uint lane = threadIdx.x % 32, c = lane % DN_COLS, g = lane / DN_COLS;
    uint w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, per_head = dk / DN_COLS;
    if (w >= n_v * per_head) return;
    uint h = w / per_head, j0 = (w % per_head) * DN_COLS, kh = h % n_k;
    float* Sh = S + (ulong)h * dk * dk + j0 + c;
    float st[DN_ROWS];
#pragma unroll
    for (uint r = 0; r < DN_ROWS; r++) {
        uint i = g + DN_LANES * r;
        st[r] = i < dk ? Sh[(ulong)i * dk] : 0.0f;
    }
    const float al_bias = dt_bias[h], a_h = a[h];
    for (uint t = 0; t < n; t++) {
        const float* row = qkv + qkv_off + (ulong)t * ch;
        float qv[DN_ROWS], kv[DN_ROWS];
        float nq = 0, nk = 0;
#pragma unroll
        for (uint r = 0; r < DN_ROWS; r++) {
            uint i = g + DN_LANES * r;
            qv[r] = i < dk ? row[kh * dk + i] : 0.0f;
            kv[r] = i < dk ? row[(n_k + kh) * dk + i] : 0.0f;
            nq += qv[r] * qv[r];
            nk += kv[r] * kv[r];
        }
        float vv = row[2 * n_k * dk + h * dk + j0 + c];
        const float* bt = ba + ba_off + (ulong)t * 2 * n_v;
        float beta = sigmoidf(bt[h]);
        float al = bt[n_v + h] + al_bias;
        float decay = expf((al > 20.0f ? al : logf(1.0f + expf(al))) * a_h);
        float rq = rsqrtf(col_sum(nq) + eps), rk = rsqrtf(col_sum(nk) + eps);
        float qk = 0, ks = 0, qs = 0;
#pragma unroll
        for (uint r = 0; r < DN_ROWS; r++) {
            qk += qv[r] * kv[r];
            ks += kv[r] * st[r];
            qs += qv[r] * st[r];
        }
        qk = col_sum(qk) * rq * rk;
        ks = col_sum(ks) * rk;
        qs = col_sum(qs) * rq;
        float delta = (vv - decay * ks) * beta;
        float out = (decay * qs + qk * delta) * scale;
#pragma unroll
        for (uint r = 0; r < DN_ROWS; r++) st[r] = decay * st[r] + kv[r] * rk * delta;
        if (g == 0) o[o_off + (ulong)t * n_v * dk + h * dk + j0 + c] = out;
    }
#pragma unroll
    for (uint r = 0; r < DN_ROWS; r++) {
        uint i = g + DN_LANES * r;
        if (i < dk) Sh[(ulong)i * dk] = st[r];
    }
}

// `delta_net` over a prompt chunk, DN_C tokens at a time (the chunked form of the gated delta
// rule). Within a chunk starting from state S0, with g_t the cumulative decay to token t and
// r(t, s) = g_t / g_s: (I + A) D = beta V - (beta g K) S0, A[t][s] = beta_t r(t, s) k_t.k_s
// for s < t, so D = U - W S0 by forward substitution; o = (g Q) S0 + P D with P[t][s] =
// r(t, s) q_t.k_s for s <= t; the next S = g_last S0 + Kd^T D, Kd_s = r(last, s) k_s.
// `delta_prep` computes U, W, g Q, Kd, P and g_last for every (value head, chunk) at once, a
// block each; `delta_chunks` takes the chunks in order, a block per (value head, DN_BC state
// columns). Rows past n are zeros with no decay, so they change nothing. Every r is at most 1.
#define DN_C 32
#define DN_K 128
#define DN_BC 16
#define DN_SPAN(dk) (4 * DN_C * (dk) + DN_C * DN_C + 1)
extern "C" __global__ void delta_prep(const float* qkv, ulong qkv_off, const float* ba,
                                      ulong ba_off, const float* dt_bias, const float* a,
                                      float* sc, uint n, uint dk, uint n_k, uint n_v, uint ch,
                                      float eps, float scale) { PDL_WAIT();
    __shared__ float qs[DN_C][DN_K + 1], ks[DN_C][DN_K + 1], A[DN_C][DN_C + 1];
    __shared__ float lg[DN_C], beta[DN_C];
    uint h = blockIdx.x, c = blockIdx.y, kh = h % n_k, tid = threadIdx.x, nt = blockDim.x;
    uint t0 = c * DN_C, len = min(DN_C, n - t0);
    for (uint e = tid; e < DN_C * DN_K; e += nt) {
        uint t = e / DN_K, i = e % DN_K;
        bool on = t < len && i < dk;
        const float* row = qkv + qkv_off + (ulong)(t0 + t) * ch;
        qs[t][i] = on ? row[kh * dk + i] : 0.0f;
        ks[t][i] = on ? row[(n_k + kh) * dk + i] : 0.0f;
    }
    if (tid < DN_C) {
        float b = 0, l = 0;
        if (tid < len) {
            const float* bt = ba + ba_off + (ulong)(t0 + tid) * 2 * n_v;
            b = sigmoidf(bt[h]);
            float al = bt[n_v + h] + dt_bias[h];
            l = (al > 20.0f ? al : logf(1.0f + expf(al))) * a[h];
        }
        beta[tid] = b;
        lg[tid] = l;
    }
    __syncthreads();
    // Unit length, a warp per row; q also times scale.
    uint warp = tid / 32, lane = tid % 32;
    for (uint t = warp; t < DN_C; t += nt / 32) {
        float sq = 0, sk = 0;
        for (uint i = lane; i < DN_K; i += 32) {
            sq += qs[t][i] * qs[t][i];
            sk += ks[t][i] * ks[t][i];
        }
        float rq = rsqrtf(warp_sum(sq) + eps) * scale, rk = rsqrtf(warp_sum(sk) + eps);
        for (uint i = lane; i < DN_K; i += 32) {
            qs[t][i] *= rq;
            ks[t][i] *= rk;
        }
    }
    if (tid == 0)
        for (uint t = 1; t < DN_C; t++) lg[t] += lg[t - 1];
    __syncthreads();
    float* U = sc + (ulong)(h * gridDim.y + c) * DN_SPAN(dk);
    float *W = U + DN_C * dk, *Qg = W + DN_C * dk, *Kd = Qg + DN_C * dk, *P = Kd + DN_C * dk;
    for (uint e = tid; e < DN_C * DN_C; e += nt) {
        uint t = e / DN_C, s = e % DN_C;
        float kk = 0, qk = 0;
        if (s <= t)
            for (uint i = 0; i < dk; i++) {
                kk += ks[t][i] * ks[s][i];
                qk += qs[t][i] * ks[s][i];
            }
        float r = s <= t ? expf(lg[t] - lg[s]) : 0.0f;
        A[t][s] = s < t ? beta[t] * kk * r : 0.0f;
        P[e] = qk * r;
    }
    __syncthreads();
    // Forward substitution, a thread per column of beta V (U) or of beta g K (W).
    if (tid < 2 * dk) {
        bool v = tid < dk;
        uint j = v ? tid : tid - dk;
        float* out = v ? U : W;
        const float* vrow = qkv + qkv_off + (ulong)t0 * ch + 2 * n_k * dk + h * dk + j;
        float x[DN_C];
#pragma unroll
        for (uint t = 0; t < DN_C; t++) {
            float s = 0;
            if (t < len) s = beta[t] * (v ? vrow[(ulong)t * ch] : expf(lg[t]) * ks[t][j]);
#pragma unroll
            for (uint u = 0; u < t; u++) s -= A[t][u] * x[u];
            x[t] = s;
            out[t * dk + j] = s;
        }
    }
    float last = lg[DN_C - 1];
    for (uint e = tid; e < DN_C * dk; e += nt) {
        uint t = e / dk, i = e % dk;
        Qg[e] = expf(lg[t]) * qs[t][i];
        Kd[e] = expf(last - lg[t]) * ks[t][i];
    }
    if (tid == 0) P[DN_C * DN_C] = expf(last);
}

// 128 threads a block, which holds its DN_BC columns of the head's state in shared memory.
extern "C" __global__ void delta_chunks(const float* sc, float* S, float* o, ulong o_off,
                                        uint n, uint dk, uint n_v) { PDL_WAIT();
    __shared__ float Ss[DN_K][DN_BC + 1], D[DN_C][DN_BC], Ws[DN_C * DN_K], Qs[DN_C * DN_K];
    uint h = blockIdx.x, j0 = blockIdx.y * DN_BC, tid = threadIdx.x;
    uint chunks = (n + DN_C - 1) / DN_C;
    float* Sh = S + (ulong)h * dk * dk + j0;
    for (uint e = tid; e < dk * DN_BC; e += 128) Ss[e / DN_BC][e % DN_BC] = Sh[(ulong)(e / DN_BC) * dk + e % DN_BC];
    for (uint c = 0; c < chunks; c++) {
        const float* U = sc + (ulong)(h * chunks + c) * DN_SPAN(dk);
        const float *W = U + DN_C * dk, *Qg = W + DN_C * dk, *Kd = Qg + DN_C * dk;
        const float* P = Kd + DN_C * dk;
        uint t0 = c * DN_C, len = min(DN_C, n - t0);
        for (uint e = tid; e < DN_C * dk; e += 128) {
            Ws[e] = W[e];
            Qs[e] = Qg[e];
        }
        __syncthreads();
        // D = U - W S0 and the S0 part of o, (t, column) pairs a thread.
        float qs[DN_C * DN_BC / 128];
#pragma unroll
        for (uint r = 0; r < DN_C * DN_BC / 128; r++) {
            uint e = tid + 128 * r, t = e / DN_BC, jj = e % DN_BC;
            float ws = 0, q = 0;
            for (uint i = 0; i < dk; i++) {
                float s = Ss[i][jj];
                ws += Ws[t * dk + i] * s;
                q += Qs[t * dk + i] * s;
            }
            D[t][jj] = U[t * dk + j0 + jj] - ws;
            qs[r] = q;
        }
        __syncthreads();
#pragma unroll
        for (uint r = 0; r < DN_C * DN_BC / 128; r++) {
            uint e = tid + 128 * r, t = e / DN_BC, jj = e % DN_BC;
            float out = qs[r];
            for (uint s = 0; s <= t; s++) out += P[t * DN_C + s] * D[s][jj];
            if (t < len) o[o_off + (ulong)(t0 + t) * n_v * dk + h * dk + j0 + jj] = out;
        }
        float g = P[DN_C * DN_C];
        for (uint i = tid; i < dk; i += 128) {
            float acc[DN_BC];
#pragma unroll
            for (uint jj = 0; jj < DN_BC; jj++) acc[jj] = g * Ss[i][jj];
            for (uint s = 0; s < DN_C; s++) {
                float kd = Kd[s * dk + i];
#pragma unroll
                for (uint jj = 0; jj < DN_BC; jj++) acc[jj] += kd * D[s][jj];
            }
#pragma unroll
            for (uint jj = 0; jj < DN_BC; jj++) Ss[i][jj] = acc[jj];
        }
        __syncthreads();
    }
    for (uint e = tid; e < dk * DN_BC; e += 128) Sh[(ulong)(e / DN_BC) * dk + e % DN_BC] = Ss[e / DN_BC][e % DN_BC];
}

// DeltaNet's output, a block per (token, value head) of dk: RMS-normed over the head, times
// norm and sigmoid(z), in place.
extern "C" __global__ void delta_norm(float* o, ulong o_off, const float* z, ulong z_off,
                                      const float* norm, uint n_v, uint dk, uint zstride,
                                      float eps, signed char* xq, float* xd, float* xs,
                                      uint quant) { PDL_WAIT();
    __shared__ float red[32];
    uint t = blockIdx.x / n_v, h = blockIdx.x % n_v, j = threadIdx.x;
    bool on = j < dk;
    float* oh = o + o_off + (ulong)blockIdx.x * dk;
    float v = on ? oh[j] : 0.0f;
    float ms = block_sum(v * v, red) / (float)dk;
    if (on) {
        float zv = z[z_off + (ulong)t * zstride + h * dk + j];
        float r = v * rsqrtf(ms + eps) * norm[j] * sigmoidf(zv);
        oh[j] = r;
        if (quant) quant_block(r, ((ulong)blockIdx.x * dk + j) / 32, xq, xd, xs);
    }
}

// a *= sigmoid(b) for m tokens of nh heads of w values: a contiguous, b's head values at
// t * in_row + h * in_head + in_off (Qwen4's attention gate, interleaved with the queries).
extern "C" __global__ void mul_sigmoid_heads(float* a, ulong a_off, const float* b, ulong b_off,
                                             uint m, uint nh, uint w, uint in_row, uint in_head,
                                             uint in_off, signed char* xq, float* xd, float* xs,
                                             uint quant) { PDL_WAIT();
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * nh * w) return;
    uint j = i % w, r = i / w, hh = r % nh, t = r / nh;
    float v = a[a_off + i] * sigmoidf(b[b_off + (ulong)t * in_row + hh * in_head + in_off + j]);
    a[a_off + i] = v;
    if (quant) quant_block(v, i / 32, xq, xd, xs);
}

// The n-gram embedding's gate, a block per (token, stream) row r of d: s = key[r] . query[r]
// rd, gated[r] = value[r / hc] sigmoid(sign(s) sqrt(max(|s|, 1e-6))).
extern "C" __global__ void ple_gate(const float* key, ulong k_off, const float* query,
                                    ulong q_off, const float* value, ulong v_off, float* gated,
                                    ulong g_off, uint d, uint hc, float rd) { PDL_WAIT();
    __shared__ float red[32];
    ulong at = (ulong)blockIdx.x * d;
    float s = 0;
    for (uint i = threadIdx.x; i < d; i += blockDim.x) s += key[k_off + at + i] * query[q_off + at + i];
    s = block_sum(s, red) * rd;
    float sign = s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f;
    float g = sigmoidf(sign * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    const float* v = value + v_off + (ulong)(blockIdx.x / hc) * d;
    for (uint i = threadIdx.x; i < d; i += blockDim.x) gated[g_off + at + i] = v[i] * g;
}

// ---- Qwen4's sparse attention (QSA): the indexer's key blocks, their scores, the top blocks,
// and attention over the positions of the blocks a query keeps (metal.metal's, translated) ----

// Block first + blockIdx.x's key: the mean of its `ratio` positions' raw keys, normed by `w` and
// rotated (NeoX) to the block's first position, as the CPU does.
extern "C" __global__ void index_pool(const float* raw, const float* w, float* blocks, uint first,
                                      uint ratio, uint di, uint rope_dim, float theta, float eps) { PDL_WAIT();
    __shared__ float red[32];
    uint b = first + blockIdx.x;
    const float* r = raw + (ulong)b * ratio * di;
    auto mean = [&](uint d) {
        float m = 0;
        for (uint j = 0; j < ratio; j++) m += r[j * di + d];
        return m / (float)ratio;
    };
    float s = 0;
    for (uint d = threadIdx.x; d < di; d += blockDim.x) {
        float m = mean(d);
        s += m * m;
    }
    s = block_sum(s, red);
    float scale = 1.0f / sqrtf(s / (float)di + eps);
    float* o = blocks + (ulong)b * di;
    uint half_dim = rope_dim / 2;
    for (uint d = threadIdx.x; d < di; d += blockDim.x) {
        if (d >= half_dim && d < rope_dim) continue;  // rotated with its partner
        float x0 = mean(d) * scale * w[d];
        if (d >= rope_dim) {
            o[d] = x0;
            continue;
        }
        float x1 = mean(d + half_dim) * scale * w[d + half_dim];
        float freq = powf(theta, -2.0f * (float)d / (float)rope_dim);
        float sn, c;
        sincosf((float)(b * ratio) * freq, &sn, &c);
        o[d] = x0 * c - x1 * sn;
        o[d + half_dim] = x0 * sn + x1 * c;
    }
}

// scores[t * stride + b]: query t's score of key block b (x), the sum over the indexer's heads
// of max(q_h . block, 0), scaled; -inf for blocks not complete at the query's position.
extern "C" __global__ void index_scores(const float* q, ulong q_off, const float* blocks,
                                        float* scores, uint pos, uint ratio, uint stride,
                                        uint heads, uint di, float scale) { PDL_WAIT();
    uint b = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (b >= stride) return;
    float* out = scores + (ulong)t * stride + b;
    if (b >= (pos + t + 1) / ratio) {
        *out = NEG_INF;
        return;
    }
    const float4* k = (const float4*)(blocks + (ulong)b * di);
    const float4* qt = (const float4*)(q + q_off + (ulong)t * heads * di);
    float s = 0;
    for (uint h = 0; h < heads; h++) {
        float4 a = make_float4(0, 0, 0, 0);
        for (uint d = 0; d < di / 4; d++) {
            float4 x = qt[h * (di / 4) + d], y = k[d];
            a.x += x.x * y.x;
            a.y += x.y * y.y;
            a.z += x.z * y.z;
            a.w += x.w * y.w;
        }
        s += fmaxf(a.x + a.y + a.z + a.w, 0.0f);
    }
    *out = s * scale;
}

// An order-preserving map of floats to unsigned integers (-0 below +0, as Rust's total_cmp).
__device__ inline uint order_key(float f) {
    uint u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ inline uint warp_scan(uint v) {
    uint lane = threadIdx.x % 32;
    for (uint o = 1; o < 32; o <<= 1) {
        uint t = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += t;
    }
    return v;
}

// The sum of v over the threads before this one (blockDim.x a multiple of 32).
__device__ inline uint block_scan(uint v, uint* sums) {
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32, n_warps = blockDim.x / 32;
    uint incl = warp_scan(v);
    if (lane == 31) sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        uint s = lane < n_warps ? sums[lane] : 0;
        sums[32 + lane] = warp_scan(s) - s;
    }
    __syncthreads();
    uint r = sums[32 + warp] + incl - v;
    __syncthreads();
    return r;
}

// A block per query t: the `keep` best of its complete blocks, best score first and the lower
// block first among equal scores (the CPU's order), written to sel[t * keep..] in block order;
// every block while there are no more than `keep`. The keep-th best score is found 4 bits at a
// time (radix select), then each thread writes its share of the blocks in order.
extern "C" __global__ void index_topk(const float* scores, uint* sel, uint pos, uint ratio,
                                      uint stride, uint keep) { PDL_WAIT();
    __shared__ uint hist[16];
    __shared__ uint pick[2];
    __shared__ uint sums[64];
    uint t = blockIdx.x, tid = threadIdx.x, tgs = blockDim.x;
    uint nv = (pos + t + 1) / ratio;
    uint* out = sel + (ulong)t * keep;
    if (nv <= keep) {
        for (uint i = tid; i < nv; i += tgs) out[i] = i;
        return;
    }
    const float* row = scores + (ulong)t * stride;
    uint prefix = 0, mask = 0, want = keep;
    for (int shift = 28; shift >= 0; shift -= 4) {
        if (tid < 16) hist[tid] = 0;
        __syncthreads();
        for (uint i = tid; i < nv; i += tgs) {
            uint k = order_key(row[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 15], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint above = 0;
            for (int bin = 15; bin >= 0; bin--) {
                uint c = hist[bin];
                if (above + c >= want) {
                    pick[0] = (uint)bin;
                    pick[1] = want - above;
                    break;
                }
                above += c;
            }
        }
        __syncthreads();
        prefix |= pick[0] << shift;
        mask |= 15u << shift;
        want = pick[1];
        __syncthreads();  // pick and hist are rewritten next round
    }
    // `prefix` is the keep-th best key; the first `want` blocks with it are kept.
    uint per = (nv + tgs - 1) / tgs, lo = min(nv, tid * per), hi = min(nv, lo + per);
    uint eq = 0, gt = 0;
    for (uint i = lo; i < hi; i++) {
        uint k = order_key(row[i]);
        eq += k == prefix;
        gt += k > prefix;
    }
    uint eq_before = block_scan(eq, sums);
    uint take = want > eq_before ? min(want - eq_before, eq) : 0;
    uint at = block_scan(gt + take, sums);
    for (uint i = lo; i < hi; i++) {
        uint k = order_key(row[i]);
        if (k > prefix || (k == prefix && take > 0)) {
            take -= k == prefix;
            out[at++] = i;
        }
    }
}

#define SPARSE_CHUNK 256

// Attention of query head h of token t (blockIdx.x = t * n_head + h) over the positions of the
// key blocks sel[t] keeps, then its incomplete block's, split into n_parts parts (blockIdx.y)
// that `attention_merge` combines (head_dim values, the maximum, the sum), or written to `res`
// when there is one. Online softmax over chunks of SPARSE_CHUNK positions; four dims a thread,
// the positions dealt out over the threads that share them. Needs head_dim % 4 == 0 and
// head_dim / 4 <= blockDim.x <= SPARSE_CHUNK / 2, a multiple of 32.
extern "C" __global__ void attention_sparse(const float* q, ulong q_off, const float* kc,
                                            const float* vc, float* part, float* res,
                                            ulong res_off, const uint* sel, uint n_head,
                                            uint n_kv, uint hd, uint pos, uint kv_dim,
                                            float scale, uint ratio, uint keep, uint n_parts) { PDL_WAIT();
    __shared__ float sc[SPARSE_CHUNK];
    __shared__ float4 pv[SPARSE_CHUNK / 2];
    __shared__ float red[32];
    uint tid = threadIdx.x, tgs = blockDim.x;
    uint t = blockIdx.x / n_head, h = blockIdx.x % n_head;
    uint np = pos + t + 1, nk = min(np / ratio, keep);
    uint total = nk * ratio + np % ratio, tail = np - np % ratio;
    uint per = (total + n_parts - 1) / n_parts;
    uint start = min(total, blockIdx.y * per), end = min(total, start + per);
    const uint* bl = sel + (ulong)t * keep;
    uint kv_off = (h / (n_head / n_kv)) * hd;
    const float* qh = q + q_off + (ulong)blockIdx.x * hd;
    auto at = [&](uint i) {
        uint j = i / ratio;
        uint ps = j < nk ? bl[j] * ratio + i % ratio : tail + (i - nk * ratio);
        return (ulong)ps * kv_dim + kv_off;
    };
    uint groups = hd / 4, shares = tgs / groups, g = tid % groups, share = tid / groups;
    float m = NEG_INF, l = 0;
    float4 o = make_float4(0, 0, 0, 0);
    for (uint s0 = start; s0 < end; s0 += SPARSE_CHUNK) {
        uint cnt = min((uint)SPARSE_CHUNK, end - s0);
        float mx = NEG_INF;
        for (uint i = tid; i < cnt; i += tgs) {
            const float* k = kc + at(s0 + i);
            float s = 0;
            for (uint d = 0; d < hd; d++) s += qh[d] * k[d];
            s *= scale;
            sc[i] = s;
            mx = fmaxf(mx, s);
        }
        mx = block_max(mx, red);
        float mn = fmaxf(m, mx), sum = 0;
        for (uint i = tid; i < cnt; i += tgs) {
            float e = expf(sc[i] - mn);
            sc[i] = e;
            sum += e;
        }
        sum = block_sum(sum, red);  // its __syncthreads also orders the sc[] writes
        float f = expf(m - mn);
        l = l * f + sum;
        o.x *= f;
        o.y *= f;
        o.z *= f;
        o.w *= f;
        m = mn;
        if (share < shares)
            for (uint i = share; i < cnt; i += shares) {
                float4 v = *(const float4*)(vc + at(s0 + i) + 4 * g);
                float e = sc[i];
                o.x += e * v.x;
                o.y += e * v.y;
                o.z += e * v.z;
                o.w += e * v.w;
            }
        __syncthreads();  // sc is rewritten next chunk
    }
    if (share < shares) pv[tid] = o;
    __syncthreads();
    if (share != 0) return;
    for (uint j = 1; j < shares; j++) {
        float4 v = pv[j * groups + g];
        o.x += v.x;
        o.y += v.y;
        o.z += v.z;
        o.w += v.w;
    }
    if (n_parts == 1) {
        float r = 1.0f / l;
        *(float4*)(res + res_off + (ulong)blockIdx.x * hd + 4 * g) =
            make_float4(o.x * r, o.y * r, o.z * r, o.w * r);
        return;
    }
    // A part is hd + 2 floats, so not 16-byte aligned.
    float* out = part + ((ulong)blockIdx.x * n_parts + blockIdx.y) * (hd + 2);
    out[4 * g] = o.x;
    out[4 * g + 1] = o.y;
    out[4 * g + 2] = o.z;
    out[4 * g + 3] = o.w;
    if (g == 0) {
        out[hd] = m;
        out[hd + 1] = l;
    }
}
#endif  // RLI_MMA
