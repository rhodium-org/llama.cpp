// The attention shaders of this folder for CUDA, one block per work group; compiled at run time by cudabench.py. head_dim 128, 2 key/value heads.
typedef unsigned int u32; typedef unsigned short u16;
#define H 12u
#define G 2u
#define R (H/G)
#define D4 32u
__device__ __forceinline__ float f16(u16 x) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(x)); return r; }
__device__ __forceinline__ float4 f16(ushort4 x) { return make_float4(f16(x.x), f16(x.y), f16(x.z), f16(x.w)); }
__device__ __forceinline__ float dot(float4 a, float4 b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }
__device__ __forceinline__ void mad(float4 & a, float w, float4 v) { a.x += w*v.x; a.y += w*v.y; a.z += w*v.z; a.w += w*v.w; }
__device__ __forceinline__ u32 hash(u32 x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
#define CHUNKS ((n + 63)/64)
extern "C" {
// blocks (chunks, H) of 64
__global__ void score(const ushort4 * __restrict__ K, const float4 * __restrict__ Q, float * __restrict__ S, u32 n) {
    const u32 i = blockIdx.x*64 + threadIdx.x, h = blockIdx.y; if (i >= n) { return; }
    const u32 o = (h/R*((n + 15)/16) + i/16)*D4*16 + i%16; float s = 0;
    for (u32 c = 0; c < D4; ++c) { s += dot(f16(K[o + c*16]), Q[h*D4 + c]); }
    S[h*n + i] = s*rsqrtf(4.0f*D4);
}
// blocks (chunks, G) of 64
__global__ void score_g(const ushort4 * __restrict__ K, const float4 * __restrict__ Q, float * __restrict__ S, u32 n) {
    const u32 i = blockIdx.x*64 + threadIdx.x, g = blockIdx.y; if (i >= n) { return; }
    const u32 o = (g*((n + 15)/16) + i/16)*D4*16 + i%16; float s[R] = {};
    for (u32 c = 0; c < D4; ++c) { const float4 k = f16(K[o + c*16]); for (u32 h = 0; h < R; ++h) { s[h] += dot(k, Q[(g*R + h)*D4 + c]); } }
    for (u32 h = 0; h < R; ++h) { S[(g*R + h)*n + i] = s[h]*rsqrtf(4.0f*D4); }
}
// blocks (H) of 256
__global__ void soft(float * __restrict__ S, u32 * __restrict__ I, float * __restrict__ W, u32 * __restrict__ N, float * __restrict__ T, u32 n, u32 mode, float cut, u32 seed) {
    __shared__ float part[256], m, t; __shared__ u32 cnt;
    const u32 id = threadIdx.x, h = blockIdx.x, o = h*n; float a = -1e30f;
    for (u32 i = id; i < n; i += 256) { a = fmaxf(a, S[o + i]); }
    part[id] = a; __syncthreads();
    if (id == 0) { float x = -1e30f; for (u32 i = 0; i < 256; ++i) { x = fmaxf(x, part[i]); } m = x; cnt = 0; }
    __syncthreads(); a = 0;
    for (u32 i = id; i < n; i += 256) { const float w = expf(S[o + i] - m); a += w; if (mode == 0) { W[o + i] = w; } else { S[o + i] = w; } }
    part[id] = a; __syncthreads();
    if (id == 0) { float x = 0; for (u32 i = 0; i < 256; ++i) { x += part[i]; } t = x; T[h] = x; }
    __syncthreads();
    if (mode == 0) { if (id == 0) { N[h] = n; } return; }
    const float tau = cut*t;
    for (u32 i = id; i < n; i += 256) {
        float w = S[o + i]; bool take = w >= tau;
        if (!take && mode == 2 && (float) (hash(i*12 + h + seed*0x9e3779b9u) >> 8)/16777216.0f*tau < w) { take = true; w = tau; }
        if (take) { const u32 k = atomicAdd(&cnt, 1u); I[o + k] = i; W[o + k] = w; }
    }
    __syncthreads();
    if (id == 0) { N[h] = cnt; }
}
// blocks (chunks, H) of 32
__global__ void accum(const ushort4 * __restrict__ V, const u32 * __restrict__ I, const float * __restrict__ W, const u32 * __restrict__ N, float4 * __restrict__ A, u32 n, u32 mode) {
    const u32 c = threadIdx.x, k = blockIdx.x, h = blockIdx.y, end = min(N[h], k*64 + 64); if (k*64 >= end) { return; }
    const u32 o = h/R*n; float4 a = {};
    for (u32 j = k*64; j < end; ++j) { const u32 i = mode == 0 ? j : I[h*n + j]; mad(a, W[h*n + j], f16(V[(o + i)*D4 + c])); }
    A[(h*CHUNKS + k)*D4 + c] = a;
}
// blocks (chunks, G) of 32
__global__ void accum_g(const ushort4 * __restrict__ V, const float * __restrict__ W, float4 * __restrict__ A, u32 n, u32 cs) {
    const u32 c = threadIdx.x, k = blockIdx.x, g = blockIdx.y, end = min(n, k*cs + cs); float4 a[R] = {};
    for (u32 j = k*cs; j < end; ++j) { const float4 v = f16(V[(g*n + j)*D4 + c]); for (u32 h = 0; h < R; ++h) { mad(a[h], W[(g*R + h)*n + j], v); } }
    for (u32 h = 0; h < R; ++h) { A[((g*R + h)*((n + cs - 1)/cs) + k)*D4 + c] = a[h]; }
}
// blocks (H) of 32
__global__ void final_(const float4 * __restrict__ A, const float * __restrict__ W, const u32 * __restrict__ N, const float * __restrict__ T, float4 * __restrict__ O, u32 n, u32 mode, u32 cs) {
    __shared__ float part[32]; const u32 c = threadIdx.x, h = blockIdx.x, e = (N[h] + cs - 1)/cs; float4 a = {};
    for (u32 k = 0; k < e; ++k) { mad(a, 1.0f, A[(h*((n + cs - 1)/cs) + k)*D4 + c]); }
    float t = T[h];
    if (mode != 0) { float s = 0; for (u32 j = c; j < N[h]; j += 32) { s += W[h*n + j]; } part[c] = s; __syncthreads(); s = 0; for (u32 j = 0; j < 32; ++j) { s += part[j]; } t = s; }
    O[h*D4 + c] = make_float4(a.x/t, a.y/t, a.z/t, a.w/t);
}
}
