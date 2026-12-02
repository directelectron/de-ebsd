"""Fused CUDA kernels for live indexing: a master pattern sampled at rotated
detector directions in one pass, compiled at run time by CuPy.

Projecting through torch operations writes every intermediate -- the rotated
directions, their Lambert coordinates, the sampled values -- to GPU memory and
reads it back, about 390 M samples/s on a Titan X. Here each thread rotates its
direction, maps it to the square Lambert grid and interpolates the master in
registers, reading only the master (small enough to stay in L2) and writing one
value; :func:`score` does not even write that, reducing each candidate's samples
straight to its normalized cross-correlation with its pattern.

The arithmetic is :func:`de_ebsd.core.lambert.sphere_to_square` followed by
``grid_sample(mode="bilinear", align_corners=True, padding_mode="border")``, as
:meth:`MasterPattern.sample` does it; ``tests/index/test_live.py`` compares them.
CuPy is optional: without it (or off CUDA) the torch path is used.
"""

from __future__ import annotations

import functools
import importlib.util
import weakref

import torch

_SOURCE = r"""
#define SQRT_PI_HALF 1.2533141373155003f
#define SQRT_PI_OVER_2 0.886226925452758f
#define TWO_OVER_SQRT_PI 1.1283791670955126f

// A master's texture, channels of n x n texels, read a bilinear quad at a time:
// t00 at (x0, y0), t01 at (x0 + 1, y0), t10 at (x0, y0 + 1), t11 at both, each
// clamped to the channel's edge. As a flat array of floats, or as a CUDA array
// (TextureArray), whose 2D layout keeps a quad and its neighbours in one cache
// line: patterns deformed apart then share the texture cache, where the flat
// array's rows each cost their own lines.
struct FlatTexture {
    const float* __restrict__ t;
    int n;
    __device__ __forceinline__ void quad(int channel, int x0, int y0, float& t00, float& t01,
                                         float& t10, float& t11) const
    {
        int x1 = min(x0 + 1, n - 1), y1 = min(y0 + 1, n - 1);
        const float* c = t + (size_t)channel * n * n;
        t00 = c[y0 * n + x0]; t01 = c[y0 * n + x1];
        t10 = c[y1 * n + x0]; t11 = c[y1 * n + x1];
    }
};

// The channels stacked down a CUDA array, each n + 1 rows (its last repeated, as
// the flat clamp reads it) by n, clamped across: tex2Dgather returns the quad in
// one fetch, exact, and the weights stay this code's.
struct TextureArray {
    cudaTextureObject_t texture;
    int n;
    __device__ __forceinline__ void quad(int channel, int x0, int y0, float& t00, float& t01,
                                         float& t10, float& t11) const
    {
        float4 q = tex2Dgather<float4>(texture, x0 + 1.f, channel * (n + 1) + y0 + 1.f, 0);
        t00 = q.w; t01 = q.z; t10 = q.x; t11 = q.y;
    }
};

// The direction v's texel coordinates (px, py) on the modified Lambert square of
// n texels, and its hemisphere's channel offset (1 below the equator).
__device__ __forceinline__ int lambert_texel(
    int n, float vx, float vy, float vz, float& px, float& py)
{
    float inverse = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-24f));
    vx *= inverse; vy *= inverse; vz *= inverse;
    float abs_z = fabsf(vz);
    float lx = 0.f, ly = 0.f;
    if (abs_z < 1.f) {
        float root = sqrtf(fmaxf(2.f * (1.f - abs_z), 1e-30f));
        if (fabsf(vy) <= fabsf(vx)) {
            float sign = vx >= 0.f ? 1.f : -1.f;
            float safe = fabsf(vx) < 1e-12f ? 1e-12f : vx;
            lx = sign * root * SQRT_PI_OVER_2;
            ly = sign * root * TWO_OVER_SQRT_PI * atanf(vy / safe);
        } else {
            float sign = vy >= 0.f ? 1.f : -1.f;
            float safe = fabsf(vy) < 1e-12f ? 1e-12f : vy;
            lx = sign * root * TWO_OVER_SQRT_PI * atanf(vx / safe);
            ly = sign * root * SQRT_PI_OVER_2;
        }
    }
    float last = (float)(n - 1);
    px = fminf(fmaxf((lx / SQRT_PI_HALF + 1.f) * 0.5f * last, 0.f), last);
    py = fminf(fmaxf((ly / SQRT_PI_HALF + 1.f) * 0.5f * last, 0.f), last);
    return vz < 0.f ? 1 : 0;
}

template <class Texture>
__device__ __forceinline__ float sample_texture(
    const Texture& texture, int base, float vx, float vy, float vz)
{
    float px, py;
    int channel = base + lambert_texel(texture.n, vx, vy, vz, px, py);
    int x0 = (int)floorf(px), y0 = (int)floorf(py);
    float fx = px - x0, fy = py - y0;
    float t00, t01, t10, t11;
    texture.quad(channel, x0, y0, t00, t01, t10, t11);
    float top = t00 * (1.f - fx) + t01 * fx;
    float bottom = t10 * (1.f - fx) + t11 * fx;
    return top * (1.f - fy) + bottom * fy;
}

__device__ __forceinline__ float sample_master(
    const float* __restrict__ texture, int base, int n, float vx, float vy, float vz)
{
    return sample_texture(FlatTexture{texture, n}, base, vx, vy, vz);
}

// sample_master and its gradient with respect to the direction v (before it is
// normalized), into dv[3]: through the bilinear lookup of the master's own x and
// y derivatives gx, gy (per texel, smooth, not the bilinear facets' slope) or,
// with gx null, the facets' slope itself, then the Lambert square's map and the
// normalization. Clamped at the square's edge, the gradient along that axis is
// zero there.
template <class Texture>
__device__ __forceinline__ float sample_gradient(
    const Texture& texture, const float* __restrict__ gx,
    const float* __restrict__ gy, int base, float vx, float vy, float vz, float* dv)
{
    const int n = texture.n;
    float inverse = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-24f));
    float x = vx * inverse, y = vy * inverse, z = vz * inverse;
    int channel = base + (z < 0.f ? 1 : 0);
    float abs_z = fabsf(z);
    float lx = 0.f, ly = 0.f;
    float dlx[3] = {0.f, 0.f, 0.f}, dly[3] = {0.f, 0.f, 0.f};
    if (abs_z < 1.f) {
        float root = sqrtf(fmaxf(2.f * (1.f - abs_z), 1e-30f));
        // d root / d z, for the hemisphere this z is on
        float droot = -(z >= 0.f ? 1.f : -1.f) / fmaxf(root, 1e-6f);
        float planar = fmaxf(x * x + y * y, 1e-24f);
        if (fabsf(y) <= fabsf(x)) {
            float sign = x >= 0.f ? 1.f : -1.f;
            float safe = fabsf(x) < 1e-12f ? 1e-12f : x;
            float angle = atanf(y / safe);
            lx = sign * root * SQRT_PI_OVER_2;
            ly = sign * root * TWO_OVER_SQRT_PI * angle;
            dlx[2] = sign * SQRT_PI_OVER_2 * droot;
            dly[0] = -sign * TWO_OVER_SQRT_PI * root * y / planar;
            dly[1] = sign * TWO_OVER_SQRT_PI * root * x / planar;
            dly[2] = sign * TWO_OVER_SQRT_PI * angle * droot;
        } else {
            float sign = y >= 0.f ? 1.f : -1.f;
            float safe = fabsf(y) < 1e-12f ? 1e-12f : y;
            float angle = atanf(x / safe);
            lx = sign * root * TWO_OVER_SQRT_PI * angle;
            ly = sign * root * SQRT_PI_OVER_2;
            dlx[0] = sign * TWO_OVER_SQRT_PI * root * y / planar;
            dlx[1] = -sign * TWO_OVER_SQRT_PI * root * x / planar;
            dlx[2] = sign * TWO_OVER_SQRT_PI * angle * droot;
            dly[2] = sign * SQRT_PI_OVER_2 * droot;
        }
    }
    float last = (float)(n - 1);
    float scale = 0.5f * last / SQRT_PI_HALF;
    float ux = (lx / SQRT_PI_HALF + 1.f) * 0.5f * last;
    float uy = (ly / SQRT_PI_HALF + 1.f) * 0.5f * last;
    float px = fminf(fmaxf(ux, 0.f), last), py = fminf(fmaxf(uy, 0.f), last);
    float kx = (ux > 0.f && ux < last) ? scale : 0.f;
    float ky = (uy > 0.f && uy < last) ? scale : 0.f;
    int x0 = (int)floorf(px), y0 = (int)floorf(py);
    int x1 = min(x0 + 1, n - 1), y1 = min(y0 + 1, n - 1);
    float fx = px - x0, fy = py - y0;
    float w00 = (1.f - fx) * (1.f - fy), w01 = fx * (1.f - fy);
    float w10 = (1.f - fx) * fy, w11 = fx * fy;
    float t00, t01, t10, t11;
    texture.quad(channel, x0, y0, t00, t01, t10, t11);
    float s = t00 * w00 + t01 * w01 + t10 * w10 + t11 * w11;
    float sx, sy;
    if (gx) {
        size_t offset = (size_t)channel * n * n;
        int i00 = y0 * n + x0, i01 = y0 * n + x1, i10 = y1 * n + x0, i11 = y1 * n + x1;
        const float* tx = gx + offset;
        const float* ty = gy + offset;
        sx = (tx[i00] * w00 + tx[i01] * w01 + tx[i10] * w10 + tx[i11] * w11) * kx;
        sy = (ty[i00] * w00 + ty[i01] * w01 + ty[i10] * w10 + ty[i11] * w11) * ky;
    } else {
        // the bilinear sample's own slope: its facet's
        sx = ((t01 - t00) * (1.f - fy) + (t11 - t10) * fy) * kx;
        sy = ((t10 - t00) * (1.f - fx) + (t11 - t01) * fx) * ky;
    }
    float du[3];
    for (int c = 0; c < 3; c++) du[c] = sx * dlx[c] + sy * dly[c];
    float along = x * du[0] + y * du[1] + z * du[2];
    dv[0] = (du[0] - x * along) * inverse;
    dv[1] = (du[1] - y * along) * inverse;
    dv[2] = (du[2] - z * along) * inverse;
    return s;
}

template <class Texture>
__device__ __forceinline__ float sample_turned(
    const Texture& texture, int base, const float* __restrict__ r, const float* __restrict__ d)
{
    float dx = d[0], dy = d[1], dz = d[2];
    return sample_texture(texture, base,
                          r[0] * dx + r[1] * dy + r[2] * dz,
                          r[3] * dx + r[4] * dy + r[5] * dz,
                          r[6] * dx + r[7] * dy + r[8] * dz);
}

__device__ __forceinline__ float sample_rotated(
    const float* __restrict__ texture, int base, int n,
    const float* __restrict__ r, const float* __restrict__ d)
{
    return sample_turned(FlatTexture{texture, n}, base, r, d);
}

// out[m, p]: rotation m's pattern at direction p, from channel pair bases[m].
extern "C" __global__ void project(
    const float* __restrict__ texture, int n,
    const float* __restrict__ rotations, const int* __restrict__ bases,
    const float* __restrict__ directions, int pixels, long long count,
    float* __restrict__ out)
{
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    long long m = index / pixels;
    int p = (int)(index - m * pixels);
    out[index] = sample_rotated(texture, bases[m], n, rotations + m * 9, directions + p * 3);
}

// scores[m]: the normalized cross-correlation of rotation m's pattern with
// rows[m / per_row], a row already zero-mean and unit-norm. One block per m.
extern "C" __global__ void score(
    const float* __restrict__ texture, int n,
    const float* __restrict__ rotations, const int* __restrict__ bases,
    const float* __restrict__ directions, int pixels,
    const float* __restrict__ rows, int per_row,
    float* __restrict__ scores)
{
    extern __shared__ float shared[];
    long long m = blockIdx.x;
    const float* r = rotations + m * 9;
    const float* row = rows + (m / per_row) * (long long)pixels;
    int base = bases[m];
    float sum = 0.f, squares = 0.f, product = 0.f;
    for (int p = threadIdx.x; p < pixels; p += blockDim.x) {
        float s = sample_rotated(texture, base, n, r, directions + p * 3);
        sum += s; squares += s * s; product += s * row[p];
    }
    float* a = shared; float* b = shared + blockDim.x; float* c = shared + 2 * blockDim.x;
    a[threadIdx.x] = sum; b[threadIdx.x] = squares; c[threadIdx.x] = product;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) {
            a[threadIdx.x] += a[threadIdx.x + half];
            b[threadIdx.x] += b[threadIdx.x + half];
            c[threadIdx.x] += c[threadIdx.x + half];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float variance = b[0] - a[0] * a[0] / pixels;
        scores[m] = c[0] * rsqrtf(fmaxf(variance, 1e-12f));
    }
}

// The block-wide sum of each of count per-thread partial sums in `values`
// (count * blockDim.x floats, value-major); the result lands in values[i * blockDim.x].
__device__ __forceinline__ void block_sums(float* values, int count)
{
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half)
            for (int i = 0; i < count; i++)
                values[i * blockDim.x + threadIdx.x] +=
                    values[i * blockDim.x + threadIdx.x + half];
        __syncthreads();
    }
}

// ---- one block per pattern: the stepped refine and the orientation fit -------
// Each runs every level or iteration of its pattern in one launch: the block's
// threads sample and reduce over the pixels, thread 0 does the pattern's own
// arithmetic between the reductions (in double), so nothing per pattern goes
// through the host or through any other kernel.

#define FIT_THREADS 128
#define MAX_LEVELS 8
#define MAX_MULTIPLES 4

// m = a @ b, 3x3 row-major
__device__ void mat_mul(const float* a, const float* b, float* m)
{
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            m[i * 3 + j] =
                a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
}

// The rotation by vector (x, y, z) radians, Rodrigues with the series limits of
// rotation_vector_to_matrix at small angles.
__device__ void rotation(double x, double y, double z, float* r)
{
    double t2 = x * x + y * y + z * z, t = sqrt(fmax(t2, 1e-12));
    double a = t2 < 1e-12 ? 1.0 : sin(t) / t;
    double b = t2 < 1e-12 ? 0.5 : (1.0 - cos(t)) / fmax(t2, 1e-12);
    double k[9] = {0, -z, y, z, 0, -x, -y, x, 0};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double kk = k[i * 3] * k[j] + k[i * 3 + 1] * k[3 + j] + k[i * 3 + 2] * k[6 + j];
            r[i * 3 + j] = (float)((i == j ? 1.0 : 0.0) + a * k[i * 3 + j] + b * kk);
        }
}

// m = g @ (I - skew(q / sqrt 2)), then @ map if one is given: the fit's candidate
// for rotation numbers q (the trace-free basis's three rotations).
__device__ void turned(const float* g, double q0, double q1, double q2, const float* map, float* m)
{
    const double h = 0.70710678118654752;
    double wx = q0 * h, wy = q1 * h, wz = q2 * h;
    float e[9] = {1.f, (float)wz, (float)-wy,
                  (float)-wz, 1.f, (float)wx,
                  (float)wy, (float)-wx, 1.f};
    if (map) {
        float t[9];
        mat_mul(g, e, t);
        mat_mul(t, map, m);
    } else {
        mat_mul(g, e, m);
    }
}

// refine_stepped: LiveIndexer.refine on the fused path. For each step of steps
// (radians): the seven stencil candidates g @ R(stencil * step), each's normalized
// cross-correlation with its row, and g moved to the parabola's vertex per axis
// (parabola_offset). g_out, score_out: the result and its last level's score.
extern "C" __global__ void refine_stepped(
    const float* __restrict__ texture, int n,
    const float* __restrict__ g_in, const int* __restrict__ bases,
    const float* __restrict__ directions, int pixels,
    const float* __restrict__ rows, const float* __restrict__ steps, int levels, float floor_,
    float* __restrict__ g_out, float* __restrict__ score_out)
{
    __shared__ float shared[21 * FIT_THREADS];
    __shared__ float g[9], candidates[7 * 9];
    long long i = blockIdx.x;
    int t = threadIdx.x, b = blockDim.x;
    if (t < 9) g[t] = g_in[i * 9 + t];
    int base = bases[i];
    const float* row = rows + i * (long long)pixels;
    float score = 0.f;
    const int stencil[7][3] = {
        {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (int level = 0; level < levels; level++) {
        double step = steps[level];
        __syncthreads();
        if (t == 0) {
            for (int c = 0; c < 7; c++) {
                float r[9];
                rotation(stencil[c][0] * step, stencil[c][1] * step, stencil[c][2] * step, r);
                mat_mul(g, r, candidates + c * 9);
            }
        }
        __syncthreads();
        float acc[21];
        for (int k = 0; k < 21; k++) acc[k] = 0.f;
        for (int p = t; p < pixels; p += b) {
            const float* d = directions + p * 3;
            float r = row[p];
            for (int c = 0; c < 7; c++) {
                float s = sample_rotated(texture, base, n, candidates + c * 9, d);
                acc[c] += s; acc[7 + c] += s * s; acc[14 + c] += s * r;
            }
        }
        for (int k = 0; k < 21; k++) shared[k * b + t] = acc[k];
        block_sums(shared, 21);
        if (t == 0) {
            double sc[7];
            for (int c = 0; c < 7; c++) {
                double sum = shared[c * b], squares = shared[(7 + c) * b];
                double product = shared[(14 + c) * b];
                sc[c] = product / sqrt(fmax(squares - sum * sum / pixels, 1e-12));
            }
            double offset[3];
            for (int axis = 0; axis < 3; axis++) {
                double center = sc[0], plus = sc[1 + 2 * axis], minus = sc[2 + 2 * axis];
                double curvature = plus - 2 * center + minus;
                if (curvature < 0) {
                    double vertex = 0.5 * (minus - plus) / fmin(curvature, -(double)floor_);
                    offset[axis] = fmin(fmax(vertex, -1.0), 1.0);
                } else {
                    offset[axis] = (fmax(plus, minus) > center) ? (plus > minus ? 1.0 : -1.0) : 0.0;
                }
            }
            float r[9], moved[9];
            rotation(offset[0] * step, offset[1] * step, offset[2] * step, r);
            mat_mul(g, r, moved);
            for (int k = 0; k < 9; k++) g[k] = moved[k];
            score = (float)sc[0];
        }
    }
    __syncthreads();
    if (t < 9) g_out[i * 9 + t] = g[t];
    if (t == 0) score_out[i] = score;
}

// fit_orientations: refine_deformation without the strains on the fused path:
// Gauss-Newton over the three rotations, its Jacobian by central differences of
// `step`, each step capped at max_step and tried at each of multiples, keeping
// the best scored. The row is taken off the ghost as it is read; every score is
// the off-ghost one. The fit's rotation is the polar part of (I - beta)^-1: for a
// rotation beta = skew(w), the turn about w by atan|w|. A fit ending below its
// seed's score less margin is refused (g and score as given). maps: per-pattern
// center maps, or null.
extern "C" __global__ void fit_orientations(
    const float* __restrict__ texture, int n,
    const float* __restrict__ g_in, const int* __restrict__ bases, const float* __restrict__ maps,
    const float* __restrict__ directions, int pixels,
    const float* __restrict__ rows, const float* __restrict__ ghost,
    int iterations, float step, float max_step, const float* __restrict__ multiples, int count,
    float damping, float margin, float offset, float floor_,
    const float* __restrict__ grad_x, const float* __restrict__ grad_y,
    float* __restrict__ g_out, float* __restrict__ score_out, int* __restrict__ refused_out)
{
    __shared__ float shared[22 * FIT_THREADS];
    __shared__ float g[9], map[9], candidates[7 * 9];
    __shared__ double state[8];  // p[3], seed, row . ghost, 1 / its length off it, current
    long long i = blockIdx.x;
    int t = threadIdx.x, b = blockDim.x;
    if (t < 9) { g[t] = g_in[i * 9 + t]; if (maps) map[t] = maps[i * 9 + t]; }
    const float* mp = maps ? map : (const float*)0;
    int base = bases[i];
    const float* row = rows + i * (long long)pixels;

    // the row off the ghost: (row - a ghost) / |row - a ghost|, |...| = sqrt(1 - a^2)
    float a_sum = 0.f;
    if (ghost)
        for (int p = t; p < pixels; p += b) a_sum += row[p] * ghost[p];
    shared[t] = a_sum;
    block_sums(shared, 1);
    if (t == 0) {
        double a = ghost ? (double)shared[0] : 0.0;
        state[0] = state[1] = state[2] = 0.0;
        state[3] = -1e30;
        state[4] = a;
        state[5] = 1.0 / sqrt(fmax(1.0 - a * a, 1e-12));
    }
    __syncthreads();
    const float a = (float)state[4], inverse_length = (float)state[5];

    for (int iteration = 0; iteration < iterations; iteration++) {
        if (t == 0) {
            const double o[7][3] = {
                {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
            for (int c = 0; c < (grad_x ? 1 : 7); c++)
                turned(g, state[0] + step * o[c][0], state[1] + step * o[c][1],
                       state[2] + step * o[c][2], mp, candidates + c * 9);
            if (grad_x) {
                // dv/dq_k = -g skew(e_k) / sqrt 2 (map d): q's derivative of the
                // candidate's direction, the same for any q
                const float h = 0.70710678118654752f;
                for (int k = 0; k < 3; k++) {
                    float e[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    int a1 = (k + 1) % 3, a2 = (k + 2) % 3;  // skew(e_k)[a1][a2] = -1
                    e[a1 * 3 + a2] = h;
                    e[a2 * 3 + a1] = -h;
                    mat_mul(g, e, candidates + (1 + k) * 9);
                }
            }
        }
        __syncthreads();
        float acc[22];
        for (int k = 0; k < 22; k++) acc[k] = 0.f;
        float half_step = 0.5f / step;
        for (int p = t; p < pixels; p += b) {
            const float* d = directions + p * 3;
            float gh = ghost ? ghost[p] : 0.f;
            float r = (row[p] - a * gh) * inverse_length;
            float s, j[3];
            if (grad_x) {
                const float* m = candidates;
                float dv[3];
                s = sample_gradient(FlatTexture{texture, n}, grad_x, grad_y, base,
                                    m[0] * d[0] + m[1] * d[1] + m[2] * d[2],
                                    m[3] * d[0] + m[4] * d[1] + m[5] * d[2],
                                    m[6] * d[0] + m[7] * d[1] + m[8] * d[2], dv) - offset;
                float u[3] = {d[0], d[1], d[2]};
                if (mp) {
                    for (int c = 0; c < 3; c++)
                        u[c] = mp[c * 3] * d[0] + mp[c * 3 + 1] * d[1] + mp[c * 3 + 2] * d[2];
                }
                for (int k = 0; k < 3; k++) {
                    const float* w = candidates + (1 + k) * 9;
                    j[k] = dv[0] * (w[0] * u[0] + w[1] * u[1] + w[2] * u[2])
                         + dv[1] * (w[3] * u[0] + w[4] * u[1] + w[5] * u[2])
                         + dv[2] * (w[6] * u[0] + w[7] * u[1] + w[8] * u[2]);
                }
            } else {
                s = sample_rotated(texture, base, n, candidates, d) - offset;
                for (int c = 0; c < 3; c++) {
                    float plus = sample_rotated(texture, base, n, candidates + (1 + c) * 9, d);
                    float minus = sample_rotated(texture, base, n, candidates + (4 + c) * 9, d);
                    j[c] = (plus - minus) * half_step;
                }
            }
            acc[0] += s; acc[1] += s * s;
            for (int c = 0; c < 3; c++) {
                acc[2 + c] += j[c]; acc[5 + c] += s * j[c];
                acc[15 + c] += j[c] * r; acc[19 + c] += j[c] * gh;
            }
            acc[8] += j[0] * j[0]; acc[9] += j[0] * j[1]; acc[10] += j[0] * j[2];
            acc[11] += j[1] * j[1]; acc[12] += j[1] * j[2]; acc[13] += j[2] * j[2];
            acc[14] += s * r; acc[18] += s * gh;
        }
        __syncthreads();
        for (int k = 0; k < 22; k++) shared[k * b + t] = acc[k];
        block_sums(shared, 22);
        if (t == 0) {
            double S[22];
            for (int k = 0; k < 22; k++) S[k] = shared[k * b];
            double P = pixels;
            double sigma2 = fmax(S[1] - S[0] * S[0] / P, (double)floor_), sigma = sqrt(sigma2);
            double uj[3], jr[3], jg[3];
            for (int c = 0; c < 3; c++) uj[c] = S[5 + c] - S[0] * S[2 + c] / P;
            const int jidx[3][3] = {{8, 9, 10}, {9, 11, 12}, {10, 12, 13}};
            double normal[3][3];
            for (int x = 0; x < 3; x++)
                for (int y = 0; y < 3; y++)
                    normal[x][y] = (S[jidx[x][y]] - S[2 + x] * S[2 + y] / P) / sigma2
                                   - uj[x] * uj[y] / (sigma2 * sigma2);
            double fit_row = S[14] / sigma, fit_ghost = S[18] / sigma;
            for (int c = 0; c < 3; c++) {
                jr[c] = S[15 + c] / sigma - S[14] * uj[c] / (sigma2 * sigma);
                jg[c] = S[19 + c] / sigma - S[18] * uj[c] / (sigma2 * sigma);
            }
            double scale = fit_row / (1.0 - fit_ghost * fit_ghost);
            double current = scale * sqrt(fmax(1.0 - fit_ghost * fit_ghost, 0.0));
            if (iteration == 0) state[3] = current;
            double trace = 0.0;
            for (int x = 0; x < 3; x++)
                for (int y = 0; y < 3; y++) normal[x][y] -= jg[x] * jg[y];
            for (int x = 0; x < 3; x++) trace += normal[x][x];
            for (int x = 0; x < 3; x++) normal[x][x] += damping * trace / 3.0;
            double gradient[3];
            double safe = fmax(scale, (double)floor_);
            for (int c = 0; c < 3; c++)
                gradient[c] = (jr[c] + scale * jg[c] * fit_ghost) / safe;
            // the 3x3 solve by the adjugate; a singular system makes no step
            double (*A)[3] = normal;
            double c0[3] = {A[1][1] * A[2][2] - A[1][2] * A[2][1],
                            A[1][2] * A[2][0] - A[1][0] * A[2][2],
                            A[1][0] * A[2][1] - A[1][1] * A[2][0]};
            double c1[3] = {A[2][1] * A[0][2] - A[2][2] * A[0][1],
                            A[2][2] * A[0][0] - A[2][0] * A[0][2],
                            A[2][0] * A[0][1] - A[2][1] * A[0][0]};
            double c2[3] = {A[0][1] * A[1][2] - A[0][2] * A[1][1],
                            A[0][2] * A[1][0] - A[0][0] * A[1][2],
                            A[0][0] * A[1][1] - A[0][1] * A[1][0]};
            double det = A[0][0] * c0[0] + A[0][1] * c0[1] + A[0][2] * c0[2];
            double largest = fmax(fabs(A[0][0]), fmax(fabs(A[1][1]), fabs(A[2][2])));
            double change[3] = {0, 0, 0};
            if (fabs(det) > 1e-12 * largest * largest * largest) {
                for (int x = 0; x < 3; x++)
                    change[x] =
                        (c0[x] * gradient[0] + c1[x] * gradient[1] + c2[x] * gradient[2]) / det;
                if (!(isfinite(change[0]) && isfinite(change[1]) && isfinite(change[2])))
                    change[0] = change[1] = change[2] = 0.0;
            }
            double reach = fmax(fabs(change[0]), fmax(fabs(change[1]), fabs(change[2])));
            double cap = max_step / fmax(reach, (double)max_step);
            for (int x = 0; x < 3; x++) change[x] *= cap;
            state[6] = current;
            for (int m = 0; m < count; m++)
                turned(g, state[0] + multiples[m] * change[0], state[1] + multiples[m] * change[1],
                       state[2] + multiples[m] * change[2], mp, candidates + m * 9);
            // keep the step in shared for the choice below
            shared[22 * b - 3] = (float)change[0];
            shared[22 * b - 2] = (float)change[1];
            shared[22 * b - 1] = (float)change[2];
        }
        __syncthreads();
        double ch0 = shared[22 * b - 3], ch1 = shared[22 * b - 2], ch2 = shared[22 * b - 1];
        __syncthreads();
        float sums[4 * MAX_MULTIPLES];
        for (int k = 0; k < 4 * MAX_MULTIPLES; k++) sums[k] = 0.f;
        for (int p = t; p < pixels; p += b) {
            const float* d = directions + p * 3;
            float gh = ghost ? ghost[p] : 0.f;
            float r = (row[p] - a * gh) * inverse_length;
            for (int m = 0; m < count; m++) {
                float s = sample_rotated(texture, base, n, candidates + m * 9, d);
                sums[m] += s; sums[MAX_MULTIPLES + m] += s * s;
                sums[2 * MAX_MULTIPLES + m] += s * r; sums[3 * MAX_MULTIPLES + m] += s * gh;
            }
        }
        for (int k = 0; k < 4 * MAX_MULTIPLES; k++) shared[k * b + t] = sums[k];
        block_sums(shared, 4 * MAX_MULTIPLES);
        if (t == 0) {
            double best = state[6], chosen = 0.0;
            if (!isfinite(best)) best = -1e30;
            for (int m = 0; m < count; m++) {
                double sum = shared[m * b], squares = shared[(MAX_MULTIPLES + m) * b];
                double inv = 1.0 / sqrt(fmax(squares - sum * sum / pixels, 1e-12));
                double sc = shared[(2 * MAX_MULTIPLES + m) * b] * inv;
                double along = shared[(3 * MAX_MULTIPLES + m) * b] * inv;
                double score = sc / sqrt(fmax(1.0 - along * along, 1e-12));
                if (isfinite(score) && score > best) { best = score; chosen = multiples[m]; }
            }
            state[0] += chosen * ch0; state[1] += chosen * ch1; state[2] += chosen * ch2;
        }
        __syncthreads();
    }

    // the final score, and the rotation
    if (t == 0) turned(g, state[0], state[1], state[2], mp, candidates);
    __syncthreads();
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    for (int p = t; p < pixels; p += b) {
        float gh = ghost ? ghost[p] : 0.f;
        float r = (row[p] - a * gh) * inverse_length;
        float s = sample_rotated(texture, base, n, candidates, directions + p * 3);
        sums[0] += s; sums[1] += s * s; sums[2] += s * r; sums[3] += s * gh;
    }
    for (int k = 0; k < 4; k++) shared[k * b + t] = sums[k];
    block_sums(shared, 4);
    if (t == 0) {
        double variance = shared[b] - (double)shared[0] * shared[0] / pixels;
        double inv = 1.0 / sqrt(fmax(variance, 1e-12));
        double along = shared[3 * b] * inv;
        double score = shared[2 * b] * inv / sqrt(fmax(1.0 - along * along, 1e-12));
        double seed = state[3];
        bool refused = iterations > 0 && !(score >= seed - margin);
        refused_out[i] = refused ? 1 : 0;
        if (refused) {
            for (int k = 0; k < 9; k++) g_out[i * 9 + k] = g[k];
            score_out[i] = (float)seed;
        } else {
            const double h = 0.70710678118654752;
            double w[3] = {state[0] * h, state[1] * h, state[2] * h};
            double length = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            double angle = atan(length), k = length > 1e-12 ? angle / length : 1.0;
            float r[9], fitted[9];
            rotation(w[0] * k, w[1] * k, w[2] * k, r);  // the polar part of (I - beta)^-1
            float rt[9] = {r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]};
            mat_mul(g, rt, fitted);
            for (int q = 0; q < 9; q++) g_out[i * 9 + q] = fitted[q];
            score_out[i] = (float)score;
        }
    }
}
// The block-wide sums of each thread's COUNT values, into totals (double, in
// shared memory): each warp's by shuffles, then the warps' (at most
// MAX_FIT_WARPS of them) through partial. Every thread of the block calls it.
#define MAX_FIT_WARPS 8
// the most multiple of a capped step the parabola jumps to
#define PARABOLA_MOST 64.0
template <int COUNT>
__device__ __forceinline__ void block_totals(float* values, float* partial, double* totals)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < COUNT; k++)
        for (int offset = 16; offset > 0; offset >>= 1)
            values[k] += __shfl_down_sync(0xffffffffu, values[k], offset);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < COUNT; k++) partial[warp * COUNT + k] = values[k];
    __syncthreads();
    for (int k = threadIdx.x; k < COUNT; k += blockDim.x) {
        double sum = 0.0;
        for (int w = 0; w < warps; w++) sum += partial[w * COUNT + k];
        totals[k] = sum;
    }
    __syncthreads();
}

#define ROOT_HALF 0.70710678118654752
#define ROOT_SIXTH 0.40824829046386302

// m = g @ (I - beta), then @ map if one is given, for beta = sum_k p[k] B_k over
// the first M (3 or 8) of trace_free_basis's matrices: the rotations about x, y
// and z, then the five deviatoric strains.
template <int M>
__device__ void deformed(const float* g, const double* p, const float* map, float* m)
{
    double beta[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int first[3] = {1, 2, 0}, second[3] = {2, 0, 1};
    for (int c = 0; c < 3; c++) {
        int ij = first[c] * 3 + second[c], ji = second[c] * 3 + first[c];
        beta[ij] -= ROOT_HALF * p[c];
        beta[ji] += ROOT_HALF * p[c];
        if (M == 8) {
            beta[ij] += ROOT_HALF * p[3 + c];
            beta[ji] += ROOT_HALF * p[3 + c];
        }
    }
    if (M == 8) {
        beta[0] += ROOT_HALF * p[6] + ROOT_SIXTH * p[7];
        beta[4] += -ROOT_HALF * p[6] + ROOT_SIXTH * p[7];
        beta[8] -= 2.0 * ROOT_SIXTH * p[7];
    }
    float e[9];
    for (int q = 0; q < 9; q++) e[q] = (float)((q % 4 == 0 ? 1.0 : 0.0) - beta[q]);
    if (map) {
        float t[9];
        mat_mul(g, e, t);
        mat_mul(t, map, m);
    } else {
        mat_mul(g, e, m);
    }
}

// fit_passes: refine_deformation as a schedule of Gauss-Newton passes over the
// first M of the trace-free numbers (3: the rotations; 8: and the strains), the
// Jacobian from the master's gradient, and no final pass. Pass k is scored at
// full resolution or at the coarse one (coarse[k]) and moves by alpha[k] times
// its step: every pass's moments give the score where it stands for nothing, so
// the fit keeps the best-scored full-resolution point it visited (the first pass
// is at full resolution, from the given orientation: the seed). With count
// multiples, a full-resolution pass instead scores its step at each multiple and
// takes the best that beats where it stands; when none does the fit has
// converged and stops. With parabola, a full-resolution pass instead scores one
// trial multiple of its step and moves to the peak of the parabola through the
// score where it stands, the score's slope along the step (exact, from the same
// sums) and the trial's score; the next pass's score says whether the jump rose,
// and if not the fit goes back to the better of where it stood and the trial.
// The trial is the last jump's multiple, so a step that falls short by the same
// factor each pass is tried at that factor. The fit stops when neither rose, or
// when the trial would move the numbers by less than tolerance. With M = 3, g_out
// is the fitted orientation; with M = 8, p_out the best point's eight numbers,
// whose polar parts the host takes. The texture is read as a TextureArray.
template <int M>
__device__ __forceinline__ void fit_passes_body(
    unsigned long long texture_object, int n,
    const float* __restrict__ g_in, const int* __restrict__ bases,
    const float* __restrict__ maps,
    const float* __restrict__ directions, int pixels,
    const float* __restrict__ rows, const float* __restrict__ ghost,
    const float* __restrict__ coarse_directions, int coarse_pixels,
    const float* __restrict__ coarse_rows, const float* __restrict__ coarse_ghost,
    const int* __restrict__ coarse, const float* __restrict__ alpha, int passes,
    float max_step, float damping, float margin, float offset, float floor_,
    const float* __restrict__ grad_x, const float* __restrict__ grad_y,
    const float* __restrict__ multiples, int tries, int parabola, float tolerance,
    float* __restrict__ g_out, float* __restrict__ p_out,
    float* __restrict__ score_out, int* __restrict__ refused_out)
{
    // the per-pixel sums: s, s^2, j[M], s j[M], j j (upper triangle), s r, j r[M],
    // s ghost, j ghost[M], for the sample s, its derivatives j and the row r
    constexpr int J = 2, SJ = 2 + M, JJ = 2 + 2 * M, SR = JJ + M * (M + 1) / 2;
    constexpr int JR = SR + 1, SG = JR + M, JG = SG + 1, SUMS = JG + M;
    __shared__ float partial[SUMS * MAX_FIT_WARPS];
    __shared__ double totals[SUMS];
    __shared__ float g[9], map[9], candidate[9];
    // p[M], best p[M], seed, best, along full, 1/length full, along coarse, 1/length coarse
    __shared__ double state[2 * M + 6];
    double* p = state;
    double* best_p = state + M;
    double* scores = state + 2 * M;
    // the line search: its step, its candidates, the score where the pass stands,
    // whether this pass searches and whether the fit has converged
    __shared__ double step[M], standing;
    __shared__ float tried[9 * MAX_MULTIPLES];
    __shared__ int search, done;
    // the parabola's: the trial's multiple, the slope along the step, and the point
    // to go back to (with its score, and whether it was a trial) should a jump fail
    __shared__ double trial, slope, back_p[M], back_score, back_trial;
    __shared__ int pending;
    const TextureArray texture{(cudaTextureObject_t)texture_object, n};
    const int trying = parabola ? 1 : tries;
    if (threadIdx.x == 0) {
        done = 0;
        pending = 0;
        trial = (parabola && tries > 0) ? multiples[0] : 0.0;
    }
    long long i = blockIdx.x;
    int t = threadIdx.x, b = blockDim.x;
    if (t < 9) {
        g[t] = g_in[i * 9 + t];
        if (maps) map[t] = maps[i * 9 + t];
    }
    const float* mp = maps ? map : (const float*)0;
    int base = bases[i];
    const float* full_row = rows + i * (long long)pixels;
    const float* coarse_row = coarse_rows + i * (long long)coarse_pixels;

    // each row off its ghost: (row - a ghost) / sqrt(1 - a^2)
    float along[2] = {0.f, 0.f};
    if (ghost)
        for (int q = t; q < pixels; q += b) along[0] += full_row[q] * ghost[q];
    if (coarse_ghost)
        for (int q = t; q < coarse_pixels; q += b) along[1] += coarse_row[q] * coarse_ghost[q];
    block_totals<2>(along, partial, totals);
    if (t == 0) {
        for (int k = 0; k < 2 * M; k++) state[k] = 0.0;
        scores[0] = scores[1] = -1e30;
        double af = ghost ? totals[0] : 0.0, ac = coarse_ghost ? totals[1] : 0.0;
        scores[2] = af;
        scores[3] = 1.0 / sqrt(fmax(1.0 - af * af, 1e-12));
        scores[4] = ac;
        scores[5] = 1.0 / sqrt(fmax(1.0 - ac * ac, 1e-12));
    }
    __syncthreads();
    float gr[9];
    for (int q = 0; q < 9; q++) gr[q] = g[q];

    for (int pass = 0; pass < passes; pass++) {
        if (done) break;
        bool low = coarse[pass] != 0;
        const float* d_all = low ? coarse_directions : directions;
        const float* row = low ? coarse_row : full_row;
        const float* gh_all = low ? coarse_ghost : ghost;
        int count = low ? coarse_pixels : pixels;
        float a = (float)scores[low ? 4 : 2], inverse_length = (float)scores[low ? 5 : 3];
        if (t == 0) deformed<M>(g, p, mp, candidate);
        __syncthreads();
        float m[9];
        for (int q = 0; q < 9; q++) m[q] = candidate[q];
        float acc[SUMS];
#pragma unroll
        for (int k = 0; k < SUMS; k++) acc[k] = 0.f;
        for (int q = t; q < count; q += b) {
            const float* d = d_all + q * 3;
            float gh = gh_all ? gh_all[q] : 0.f;
            float r = (row[q] - a * gh) * inverse_length;
            float dv[3];
            float s = sample_gradient(texture, grad_x, grad_y, base,
                                      m[0] * d[0] + m[1] * d[1] + m[2] * d[2],
                                      m[3] * d[0] + m[4] * d[1] + m[5] * d[2],
                                      m[6] * d[0] + m[7] * d[1] + m[8] * d[2], dv) - offset;
            float u[3] = {d[0], d[1], d[2]};
            if (mp) {
                for (int c = 0; c < 3; c++)
                    u[c] = mp[c * 3] * d[0] + mp[c * 3 + 1] * d[1] + mp[c * 3 + 2] * d[2];
            }
            // dv/dp_k = -g B_k u, so j_k = -(g^T dv)^T B_k u, for the sparse B_k
            float w[3];
            for (int c = 0; c < 3; c++)
                w[c] = gr[c] * dv[0] + gr[3 + c] * dv[1] + gr[6 + c] * dv[2];
            const float h = (float)ROOT_HALF, sixth = (float)ROOT_SIXTH;
            float j[8];
            j[0] = h * (w[1] * u[2] - w[2] * u[1]);
            j[1] = h * (w[2] * u[0] - w[0] * u[2]);
            j[2] = h * (w[0] * u[1] - w[1] * u[0]);
            if (M == 8) {
                j[3] = -h * (w[1] * u[2] + w[2] * u[1]);
                j[4] = -h * (w[2] * u[0] + w[0] * u[2]);
                j[5] = -h * (w[0] * u[1] + w[1] * u[0]);
                j[6] = -h * (w[0] * u[0] - w[1] * u[1]);
                j[7] = -sixth * (w[0] * u[0] + w[1] * u[1] - 2.f * w[2] * u[2]);
            }
            acc[0] += s;
            acc[1] += s * s;
            acc[SR] += s * r;
            acc[SG] += s * gh;
            int k = JJ;
#pragma unroll
            for (int x = 0; x < M; x++) {
                acc[J + x] += j[x];
                acc[SJ + x] += s * j[x];
                acc[JR + x] += j[x] * r;
                acc[JG + x] += j[x] * gh;
#pragma unroll
                for (int y = x; y < M; y++) acc[k++] += j[x] * j[y];
            }
        }
        block_totals<SUMS>(acc, partial, totals);
        if (t == 0) {
            const double* S = totals;
            double P = count;
            double sigma2 = fmax(S[1] - S[0] * S[0] / P, (double)floor_), sigma = sqrt(sigma2);
            double uj[M], jr[M], jg[M], A[M][M];
            for (int x = 0; x < M; x++) uj[x] = S[SJ + x] - S[0] * S[J + x] / P;
            int k = JJ;
            for (int x = 0; x < M; x++)
                for (int y = x; y < M; y++, k++)
                    A[x][y] = A[y][x] = (S[k] - S[J + x] * S[J + y] / P) / sigma2
                                        - uj[x] * uj[y] / (sigma2 * sigma2);
            double fit_row = S[SR] / sigma, fit_ghost = S[SG] / sigma;
            for (int c = 0; c < M; c++) {
                jr[c] = S[JR + c] / sigma - S[SR] * uj[c] / (sigma2 * sigma);
                jg[c] = S[JG + c] / sigma - S[SG] * uj[c] / (sigma2 * sigma);
            }
            double scale = fit_row / (1.0 - fit_ghost * fit_ghost);
            double current = scale * sqrt(fmax(1.0 - fit_ghost * fit_ghost, 0.0));
            if (!low) {
                if (pass == 0) scores[0] = current;
                if (isfinite(current) && current > scores[1]) {
                    scores[1] = current;
                    for (int c = 0; c < M; c++) best_p[c] = p[c];
                }
            }
            double trace = 0.0;
            for (int x = 0; x < M; x++)
                for (int y = 0; y < M; y++) A[x][y] -= jg[x] * jg[y];
            for (int x = 0; x < M; x++) trace += A[x][x];
            for (int x = 0; x < M; x++) A[x][x] += damping * trace / M;
            double change[M];
            double safe = fmax(scale, (double)floor_);
            // the score's gradient: change times safe / sqrt(1 - ghost^2)
            double rise[M], off = sqrt(fmax(1.0 - fit_ghost * fit_ghost, 1e-12));
            for (int c = 0; c < M; c++) {
                change[c] = (jr[c] + scale * jg[c] * fit_ghost) / safe;
                rise[c] = (jr[c] + scale * jg[c] * fit_ghost) / off;
            }
            // a jump the last pass took scored no better than the point it left:
            // back to that point, and from there no step unless it was a trial's
            bool back = false;
            if (!low && parabola && pending) {
                pending = 0;
                if (!(current > back_score)) {
                    back = true;
                    for (int x = 0; x < M; x++) p[x] = back_p[x];
                    if (back_trial > 0.0) trial = back_trial;
                    else done = 1;
                }
            }
            // Cholesky in place (lower triangle); a non-positive pivot takes no step
            bool solved = true;
            for (int x = 0; x < M && solved; x++) {
                for (int y = 0; y <= x; y++) {
                    double sum = A[x][y];
                    for (int z = 0; z < y; z++) sum -= A[x][z] * A[y][z];
                    if (x != y) {
                        A[x][y] = sum / A[y][y];
                    } else if (sum > 0.0) {
                        A[x][x] = sqrt(sum);
                    } else {
                        solved = false;
                    }
                }
            }
            double reach = 0.0;
            if (solved) {
                for (int x = 0; x < M; x++) {
                    for (int z = 0; z < x; z++) change[x] -= A[x][z] * change[z];
                    change[x] /= A[x][x];
                }
                for (int x = M - 1; x >= 0; x--) {
                    for (int z = x + 1; z < M; z++) change[x] -= A[z][x] * change[z];
                    change[x] /= A[x][x];
                }
                for (int x = 0; x < M; x++) reach = fmax(reach, fabs(change[x]));
            }
            bool searching = !low && tries > 0;
            search = 0;
            if (!back && solved && isfinite(reach)) {
                double cap = alpha[pass] * max_step / fmax(reach, (double)max_step);
                if (searching) {
                    search = 1;
                    standing = current;
                    for (int x = 0; x < M; x++) step[x] = change[x] * cap;
                    slope = 0.0;
                    for (int x = 0; x < M; x++) slope += rise[x] * step[x];
                    for (int m = 0; m < trying; m++) {
                        double q[M], multiple = parabola ? trial : multiples[m];
                        for (int x = 0; x < M; x++) q[x] = p[x] + multiple * step[x];
                        deformed<M>(g, q, mp, tried + 9 * m);
                    }
                    double move = 0.0;
                    for (int x = 0; x < M; x++) move = fmax(move, fabs(step[x]));
                    // converged: no rise along the step, or the trial would move
                    // the numbers by less than the tolerance
                    if (parabola && (!(slope > 0.0) || trial * move < tolerance)) {
                        search = 0;
                        done = 1;
                    }
                } else {
                    for (int x = 0; x < M; x++) p[x] += change[x] * cap;
                }
            } else if (!back && searching) {
                done = 1;
            }
        }
        __syncthreads();
        if (search) {
            float sums[4 * MAX_MULTIPLES];
#pragma unroll
            for (int k = 0; k < 4 * MAX_MULTIPLES; k++) sums[k] = 0.f;
            for (int q = t; q < pixels; q += b) {
                const float* d = directions + q * 3;
                float gh = ghost ? ghost[q] : 0.f;
                float r = (full_row[q] - a * gh) * inverse_length;
                for (int m = 0; m < trying; m++) {
                    float s = sample_turned(texture, base, tried + 9 * m, d) - offset;
                    sums[m] += s;
                    sums[MAX_MULTIPLES + m] += s * s;
                    sums[2 * MAX_MULTIPLES + m] += s * r;
                    sums[3 * MAX_MULTIPLES + m] += s * gh;
                }
            }
            block_totals<4 * MAX_MULTIPLES>(sums, partial, totals);
            if (t == 0 && parabola) {
                double sum = totals[0], squares = totals[MAX_MULTIPLES];
                double sigma = sqrt(fmax(squares - sum * sum / pixels, (double)floor_));
                double fit_row = totals[2 * MAX_MULTIPLES] / sigma;
                double fit_ghost = totals[3 * MAX_MULTIPLES] / sigma;
                double at_trial = fit_row / sqrt(fmax(1.0 - fit_ghost * fit_ghost, 1e-12));
                if (!isfinite(at_trial)) at_trial = -1e30;
                bool better = at_trial > standing;
                if (at_trial > scores[1]) {
                    scores[1] = at_trial;
                    for (int x = 0; x < M; x++) best_p[x] = p[x] + trial * step[x];
                }
                // the parabola through the score here, its slope and the trial's score
                double curve = 2.0 * (at_trial - standing - slope * trial) / (trial * trial);
                double peak = curve < 0.0 ? -slope / curve : 8.0 * trial;
                peak = fmin(fmax(peak, trial / 16.0), fmin(8.0 * trial, (double)PARABOLA_MOST));
                if (fabs(peak - trial) <= 0.1 * trial) {
                    // the trial is the peak: take it if it rose, else converged
                    if (better) for (int x = 0; x < M; x++) p[x] += trial * step[x];
                    else done = 1;
                } else {
                    // jump to the peak; the next pass's score says whether it rose
                    for (int x = 0; x < M; x++) back_p[x] = p[x] + (better ? trial : 0.0) * step[x];
                    back_score = better ? at_trial : standing;
                    back_trial = better ? trial : 0.0;
                    for (int x = 0; x < M; x++) p[x] += peak * step[x];
                    pending = 1;
                    trial = peak;
                }
            } else if (t == 0) {
                double best = standing, chosen = 0.0;
                for (int m = 0; m < tries; m++) {
                    double sum = totals[m], squares = totals[MAX_MULTIPLES + m];
                    double sigma = sqrt(fmax(squares - sum * sum / pixels, (double)floor_));
                    double fit_row = totals[2 * MAX_MULTIPLES + m] / sigma;
                    double fit_ghost = totals[3 * MAX_MULTIPLES + m] / sigma;
                    double score = fit_row / sqrt(fmax(1.0 - fit_ghost * fit_ghost, 1e-12));
                    if (isfinite(score) && score > best) {
                        best = score;
                        chosen = multiples[m];
                    }
                }
                if (chosen > 0.0) {
                    for (int x = 0; x < M; x++) p[x] += chosen * step[x];
                    if (best > scores[1]) {
                        scores[1] = best;
                        for (int x = 0; x < M; x++) best_p[x] = p[x];
                    }
                } else {
                    done = 1;
                }
            }
            __syncthreads();
        }
    }

    if (t == 0) {
        double seed = scores[0], best = scores[1];
        bool refused = !(best >= seed - margin);
        refused_out[i] = refused ? 1 : 0;
        score_out[i] = (float)(refused ? seed : best);
        if (p_out)
            for (int k = 0; k < M; k++) p_out[i * M + k] = refused ? 0.f : (float)best_p[k];
        if (g_out && refused) {
            for (int k = 0; k < 9; k++) g_out[i * 9 + k] = g[k];
        } else if (g_out) {
            // the polar part of (I - beta)^-1 for a rotation beta = skew(w): the
            // turn about w by atan|w|
            double w[3] = {best_p[0] * ROOT_HALF, best_p[1] * ROOT_HALF, best_p[2] * ROOT_HALF};
            double length = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            double k = length > 1e-12 ? atan(length) / length : 1.0;
            float r[9], fitted[9];
            rotation(w[0] * k, w[1] * k, w[2] * k, r);
            float rt[9] = {r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]};
            mat_mul(g, rt, fitted);
            for (int q = 0; q < 9; q++) g_out[i * 9 + q] = fitted[q];
        }
    }
}

#define FIT_PASSES_ARGUMENTS \
    unsigned long long texture, int n, \
    const float* __restrict__ g_in, const int* __restrict__ bases, \
    const float* __restrict__ maps, \
    const float* __restrict__ directions, int pixels, \
    const float* __restrict__ rows, const float* __restrict__ ghost, \
    const float* __restrict__ coarse_directions, int coarse_pixels, \
    const float* __restrict__ coarse_rows, const float* __restrict__ coarse_ghost, \
    const int* __restrict__ coarse, const float* __restrict__ alpha, int passes, \
    float max_step, float damping, float margin, float offset, float floor_, \
    const float* __restrict__ grad_x, const float* __restrict__ grad_y, \
    const float* __restrict__ multiples, int tries, int parabola, float tolerance
#define FIT_PASSES_FORWARD \
    texture, n, g_in, bases, maps, directions, pixels, rows, ghost, \
    coarse_directions, coarse_pixels, coarse_rows, coarse_ghost, coarse, alpha, passes, \
    max_step, damping, margin, offset, floor_, grad_x, grad_y, multiples, tries, parabola, tolerance

// The orientation fit: g_out (N, 3, 3).
extern "C" __global__ void fit_passes(
    FIT_PASSES_ARGUMENTS,
    float* __restrict__ g_out, float* __restrict__ score_out, int* __restrict__ refused_out)
{
    fit_passes_body<3>(FIT_PASSES_FORWARD, g_out, (float*)0, score_out, refused_out);
}

// The orientation and strain fit: p_out (N, 8), the trace-free numbers.
extern "C" __global__ void fit_strain_passes(
    FIT_PASSES_ARGUMENTS,
    float* __restrict__ p_out, float* __restrict__ score_out, int* __restrict__ refused_out)
{
    fit_passes_body<8>(FIT_PASSES_FORWARD, (float*)0, p_out, score_out, refused_out);
}
// prepare: LiveIndexer.prepare in one launch, one block per frame. The frame
// (frame_rows x frame_cols) is averaged to the refine shape; then either its log
// (of itself plus log_offset of its mean, floored at log_floor), less its
// projection onto *basis* (terms orthonormal rows over the refine pixels:
// the log-polynomial background), or divided by the static background (if any)
// less one; then less its dynamic background (the refine rows
// averaged to a quarter, Gaussian-blurred with reflected edges, drawn back up
// bilinearly as F.interpolate does with align_corners=False), then averaged to
// the search shape; both are normalized as normalize_rows does. Every shape must
// divide the one before it. refine_out holds the unnormalized rows meanwhile.
#define PREPARE_THREADS 256
#define PREPARE_MAX_SMALL 1024
#define PREPARE_MAX_TERMS 28
extern "C" __global__ void prepare(
    const float* __restrict__ frames, int frame_rows, int frame_cols,
    const float* __restrict__ statics, const float* __restrict__ basis, int terms,
    float log_offset, float log_floor, int rows, int cols,
    int coarse_rows, int coarse_cols, const float* __restrict__ weights, int radius,
    int search_rows, int search_cols, float floor_,
    float* __restrict__ refine_out, float* __restrict__ search_out)
{
    __shared__ float coarse[PREPARE_MAX_SMALL], blurred[PREPARE_MAX_SMALL];
    __shared__ float search[PREPARE_MAX_SMALL], sums[2 * PREPARE_THREADS];
    __shared__ float moments[4], coefficients[PREPARE_MAX_TERMS];
    long long i = blockIdx.x;
    int t = threadIdx.x, b = blockDim.x;
    const float* frame = frames + i * (long long)frame_rows * frame_cols;
    float* out = refine_out + i * (long long)rows * cols;
    int fy = frame_rows / rows, fx = frame_cols / cols;
    float inverse_bin = 1.f / (fy * fx);

    // the frame at the refine shape, over its static background
    for (int q = t; q < rows * cols; q += b) {
        int y = q / cols, x = q - y * cols;
        const float* corner = frame + (long long)y * fy * frame_cols + x * fx;
        float total = 0.f;
        for (int dy = 0; dy < fy; dy++)
            for (int dx = 0; dx < fx; dx++) total += corner[dy * frame_cols + dx];
        float v = total * inverse_bin;
        if (!basis && statics) v = v / fmaxf(statics[q], floor_) - 1.f;
        out[q] = v;
    }
    __syncthreads();

    // the log-polynomial background: the log (of the pattern plus a share of its
    // mean) less its projection on the basis
    if (basis) {
        float own = 0.f;
        for (int q = t; q < rows * cols; q += b) own += out[q];
        sums[t] = own;
        block_sums(sums, 1);
        float offset = log_offset * sums[0] / (float)(rows * cols);
        __syncthreads();
        for (int q = t; q < rows * cols; q += b) out[q] = logf(fmaxf(out[q] + offset, log_floor));
        __syncthreads();
        for (int k = 0; k < terms; k++) {
            const float* term = basis + (long long)k * rows * cols;
            float dot = 0.f;
            for (int q = t; q < rows * cols; q += b) dot += out[q] * term[q];
            sums[t] = dot;
            block_sums(sums, 1);
            if (t == 0) coefficients[k] = sums[0];
            __syncthreads();
        }
        for (int q = t; q < rows * cols; q += b) {
            float v = out[q];
            for (int k = 0; k < terms; k++)
                v -= coefficients[k] * basis[(long long)k * rows * cols + q];
            out[q] = v;
        }
        __syncthreads();
    }

    // the dynamic background: averaged down, blurred along each axis (reflected)
    int cy = rows / coarse_rows, cx = cols / coarse_cols;
    for (int c = t; c < coarse_rows * coarse_cols; c += b) {
        int y = c / coarse_cols, x = c - y * coarse_cols;
        float total = 0.f;
        for (int dy = 0; dy < cy; dy++)
            for (int dx = 0; dx < cx; dx++) total += out[(y * cy + dy) * cols + x * cx + dx];
        coarse[c] = total / (cy * cx);
    }
    __syncthreads();
    for (int c = t; c < coarse_rows * coarse_cols; c += b) {
        int y = c / coarse_cols, x = c - y * coarse_cols;
        float total = 0.f;
        for (int k = -radius; k <= radius; k++) {
            int xx = x + k;
            xx = xx < 0 ? -xx : (xx >= coarse_cols ? 2 * coarse_cols - 2 - xx : xx);
            total += weights[k + radius] * coarse[y * coarse_cols + xx];
        }
        blurred[c] = total;
    }
    __syncthreads();
    for (int c = t; c < coarse_rows * coarse_cols; c += b) {
        int y = c / coarse_cols, x = c - y * coarse_cols;
        float total = 0.f;
        for (int k = -radius; k <= radius; k++) {
            int yy = y + k;
            yy = yy < 0 ? -yy : (yy >= coarse_rows ? 2 * coarse_rows - 2 - yy : yy);
            total += weights[k + radius] * blurred[yy * coarse_cols + x];
        }
        coarse[c] = total;
    }
    __syncthreads();

    // less the background drawn back up; the sums for the refine rows' normalization
    float sy_scale = (float)coarse_rows / rows, sx_scale = (float)coarse_cols / cols;
    float total = 0.f, squares = 0.f;
    for (int q = t; q < rows * cols; q += b) {
        int y = q / cols, x = q - y * cols;
        float sy = fmaxf((y + 0.5f) * sy_scale - 0.5f, 0.f);
        float sx = fmaxf((x + 0.5f) * sx_scale - 0.5f, 0.f);
        int y0 = (int)sy, x0 = (int)sx;
        int y1 = min(y0 + 1, coarse_rows - 1), x1 = min(x0 + 1, coarse_cols - 1);
        float ly = sy - y0, lx = sx - x0;
        const float* top = coarse + y0 * coarse_cols;
        const float* bottom = coarse + y1 * coarse_cols;
        float up = (1.f - ly) * ((1.f - lx) * top[x0] + lx * top[x1])
                 + ly * ((1.f - lx) * bottom[x0] + lx * bottom[x1]);
        float v = out[q] - up;
        out[q] = v;
        total += v; squares += v * v;
    }
    sums[t] = total;
    sums[b + t] = squares;
    block_sums(sums, 2);
    if (t == 0) {
        float n = (float)(rows * cols), mean = sums[0] / n;
        moments[0] = mean;
        moments[1] = 1.f / fmaxf(sqrtf(fmaxf(sums[b] - mean * sums[0], 0.f)), floor_);
    }
    __syncthreads();

    // the search rows: the background-free rows averaged down
    int ry = rows / search_rows, rx = cols / search_cols;
    total = 0.f; squares = 0.f;
    for (int s = t; s < search_rows * search_cols; s += b) {
        int y = s / search_cols, x = s - y * search_cols;
        float acc = 0.f;
        for (int dy = 0; dy < ry; dy++)
            for (int dx = 0; dx < rx; dx++) acc += out[(y * ry + dy) * cols + x * rx + dx];
        acc /= (ry * rx);
        search[s] = acc;
        total += acc; squares += acc * acc;
    }
    __syncthreads();
    sums[t] = total;
    sums[b + t] = squares;
    block_sums(sums, 2);
    if (t == 0) {
        float n = (float)(search_rows * search_cols), mean = sums[0] / n;
        moments[2] = mean;
        moments[3] = 1.f / fmaxf(sqrtf(fmaxf(sums[b] - mean * sums[0], 0.f)), floor_);
    }
    __syncthreads();
    float* searched = search_out + i * (long long)search_rows * search_cols;
    for (int s = t; s < search_rows * search_cols; s += b)
        searched[s] = (search[s] - moments[2]) * moments[3];
    for (int q = t; q < rows * cols; q += b) out[q] = (out[q] - moments[0]) * moments[1];
}
"""

# The in-plane search's kernels (de_ebsd.index.live.inplane): the patterns on the
# polar grid, the running best of the scaled scores, and the winners' sub-step.
# Each is written for float and for half operands; the arithmetic is float.
_INPLANE_SOURCE = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
template <typename T> __device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ float from_float<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_float<__half>(float v)
{
    return __float2half_rn(v);
}

// The image (rows x cols, pixel centers at +0.5) at gnomonic point (x, y), bilinear
// and clamped at the edge: grid_sample's align_corners=False, padding "border".
__device__ __forceinline__ float polar_sample(
    const float* __restrict__ image, int rows, int cols, float x_min, float col_scale,
    float y_max, float row_scale, float x, float y)
{
    float c = fminf(fmaxf((x - x_min) * col_scale - 0.5f, 0.f), (float)(cols - 1));
    float r = fminf(fmaxf((y_max - y) * row_scale - 0.5f, 0.f), (float)(rows - 1));
    int c0 = (int)floorf(c), r0 = (int)floorf(r);
    int c1 = min(c0 + 1, cols - 1), r1 = min(r0 + 1, rows - 1);
    float fc = c - c0, fr = r - r0;
    float top = image[r0 * cols + c0] * (1.f - fc) + image[r0 * cols + c1] * fc;
    float bottom = image[r1 * cols + c0] * (1.f - fc) + image[r1 * cols + c1] * fc;
    return top * (1.f - fr) + bottom * fr;
}

// One block per pattern: the pattern resampled on the polar grid about its center,
// weighted (radius times visibility), made mean-free and unit over the visible
// samples, written (K, N, J). A sample is interpolated twice, once for the sums and
// once for the output, rather than stored and read back.
template <typename T>
__device__ __forceinline__ void polar_patterns_impl(
    const float* __restrict__ images, int rows, int cols,
    const float* __restrict__ centers, int center_stride, float aspect,
    const float* __restrict__ radii, const float* __restrict__ cosines,
    const float* __restrict__ sines, int K, int J,
    const float* __restrict__ weights, float visible, float floor_, int N,
    T* __restrict__ out)
{
    extern __shared__ float sums[];
    int n = blockIdx.x, t = threadIdx.x, b = blockDim.x;
    const float* center = centers + (size_t)n * center_stride;
    float pcx = center[0], pcy = center[1], pcz = center[2];
    float x_min = -aspect * pcx / pcz, x_max = aspect * (1.f - pcx) / pcz;
    float y_min = -(1.f - pcy) / pcz, y_max = pcy / pcz;
    float col_scale = cols / (x_max - x_min), row_scale = rows / (y_max - y_min);
    const float* image = images + (size_t)n * rows * cols;
    int count = K * J;
    float total = 0.f, squares = 0.f;
    for (int i = t; i < count; i += b) {
        float w = weights[i];
        if (w == 0.f) continue;
        int k = i / J, j = i - k * J;
        float q = polar_sample(image, rows, cols, x_min, col_scale, y_max, row_scale,
                               radii[k] * cosines[j], radii[k] * sines[j]);
        total += w * q;
        squares += w * q * q;
    }
    sums[t] = total;
    sums[b + t] = squares;
    block_sums(sums, 2);
    float mean = sums[0] / visible;
    float scale = 1.f / fmaxf(sqrtf(fmaxf(sums[b] - mean * sums[0], 0.f)), floor_);
    for (int i = t; i < count; i += b) {
        float w = weights[i];
        int k = i / J, j = i - k * J;
        float v = 0.f;
        if (w != 0.f) {
            float q = polar_sample(image, rows, cols, x_min, col_scale, y_max, row_scale,
                                   radii[k] * cosines[j], radii[k] * sines[j]);
            v = w * (q - mean) * scale;
        }
        out[((size_t)k * N + n) * J + j] = from_float<T>(v);
    }
}

#define POLAR_PATTERNS(NAME, T)                                                        \
extern "C" __global__ void NAME(                                                       \
    const float* images, int rows, int cols, const float* centers, int center_stride,  \
    float aspect, const float* radii, const float* cosines, const float* sines, int K, \
    int J, const float* weights, float visible, float floor_, int N, T* out)          \
{                                                                                      \
    polar_patterns_impl<T>(images, rows, cols, centers, center_stride, aspect, radii,  \
                           cosines, sines, K, J, weights, visible, floor_, N, out);    \
}
POLAR_PATTERNS(polar_patterns_float, float)
POLAR_PATTERNS(polar_patterns_half, __half)

// A score and its entry as one key whose unsigned order is the score's: the float's
// bits made monotonic in the high word, the entry in the low one.
__device__ __forceinline__ unsigned long long pack_best(float v, unsigned int entry)
{
    unsigned int bits = __float_as_uint(v);
    bits = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((unsigned long long)bits << 32) | entry;
}

__device__ __forceinline__ float unpack_score(unsigned long long key)
{
    unsigned int bits = (unsigned int)(key >> 32);
    bits = (bits & 0x80000000u) ? (bits & 0x7fffffffu) : ~bits;
    return __uint_as_float(bits);
}

// Each pattern's best of one chunk of templates' scores (thetas, chunk, N), each
// scaled by its template's inverse visible norm at that angle, folded into the
// pattern's running best by one atomic max. A thread takes one pattern and a few
// templates, so the reads coalesce along the patterns and nothing per template is
// written.
template <typename T>
__device__ __forceinline__ void inplane_best_impl(
    const T* __restrict__ scores, const float* __restrict__ inverse_energy, int templates,
    int lo, int thetas, int chunk, int N, int per_thread, unsigned long long* best)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int u0 = blockIdx.y * per_thread, u1 = min(u0 + per_thread, chunk);
    if (u1 <= u0) return;
    float found = -3.402823466e38f;
    unsigned int entry = 0u;
    for (int u = u0; u < u1; u++) {
        const float* w = inverse_energy + lo + u;
        for (int m = 0; m < thetas; m++) {
            float v = to_float(scores[((size_t)m * chunk + u) * N + n]) * w[(size_t)m * templates];
            if (v > found) { found = v; entry = (unsigned int)((lo + u) * thetas + m); }
        }
    }
    atomicMax(best + n, pack_best(found, entry));
}

#define INPLANE_BEST(NAME, T)                                                         \
extern "C" __global__ void NAME(                                                      \
    const T* scores, const float* inverse_energy, int templates, int lo, int thetas,  \
    int chunk, int N, int per_thread, unsigned long long* best)                       \
{                                                                                     \
    inplane_best_impl<T>(scores, inverse_energy, templates, lo, thetas, chunk, N,     \
                         per_thread, best);                                           \
}
INPLANE_BEST(inplane_best_float, float)
INPLANE_BEST(inplane_best_half, __half)

// Each pattern's winner: its scores at the winning angle and either side, from the
// winning template's spectrum and the pattern's in float, a parabola's vertex
// between them, and the orientation g0(u) R_n(theta). Blocks of 32 patterns by
// FINISH_SLICES slices of the frequencies, the patterns along the warp so that the
// operands' reads coalesce.
#define FINISH_SLICES 8
template <typename T>
__device__ __forceinline__ void inplane_finish_impl(
    const unsigned long long* __restrict__ best, const T* __restrict__ operands,
    const T* __restrict__ spectra, const float* __restrict__ weights,
    const float* __restrict__ inverse_energy, const float* __restrict__ axes,
    const int* __restrict__ phases, const float* __restrict__ frame, int F, int K2,
    int U, int thetas, int N, int substep, long long* phase_out, float* g_out,
    float* score_out, long long* entry_out)
{
    __shared__ float partial[3][FINISH_SLICES][32];
    int lane = threadIdx.x, slice = threadIdx.y;
    int n = blockIdx.x * 32 + lane;
    bool active = n < N;
    unsigned long long key = active ? best[n] : 0ull;
    unsigned int entry = (unsigned int)(key & 0xffffffffull);
    int u = entry / thetas, m = entry - u * thetas;
    int around[3] = {(m + thetas - 1) % thetas, m, (m + 1) % thetas};
    float acc[3] = {0.f, 0.f, 0.f};
    if (active && substep) {
        for (int f = slice; f < F; f += FINISH_SLICES) {
            const T* row = spectra + ((size_t)f * U + u) * K2;
            const T* x0 = operands + (size_t)f * K2 * N + n;
            const T* x1 = operands + (size_t)(F + f) * K2 * N + n;
            float re = 0.f, im = 0.f;
            for (int c = 0; c < K2; c++) {
                float y = to_float(row[c]);
                re += y * to_float(x0[(size_t)c * N]);
                im += y * to_float(x1[(size_t)c * N]);
            }
            for (int a = 0; a < 3; a++)
                acc[a] += weights[around[a] * 2 * F + f] * re
                        + weights[around[a] * 2 * F + F + f] * im;
        }
    }
    for (int a = 0; a < 3; a++) partial[a][slice][lane] = acc[a];
    __syncthreads();
    if (slice != 0 || !active) return;
    float offset = 0.f;
    if (substep) {
        float s[3];
        for (int a = 0; a < 3; a++) {
            float total = 0.f;
            for (int i = 0; i < FINISH_SLICES; i++) total += partial[a][i][lane];
            s[a] = total * inverse_energy[(size_t)around[a] * U + u];
        }
        float curvature = s[0] - 2.f * s[1] + s[2];
        if (curvature < 0.f)
            offset = fminf(fmaxf(0.5f * (s[0] - s[2]) / curvature, -0.5f), 0.5f);
    }
    float theta = 6.283185307179586f * ((float)m + offset) / (float)thetas;
    float c = cosf(theta), s = sinf(theta);
    float rz[3][3] = {{c, -s, 0.f}, {s, c, 0.f}, {0.f, 0.f, 1.f}};
    // frame^T Rz frame: the turn by theta about the screen normal, in the sample frame
    float r[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            float total = 0.f;
            for (int a = 0; a < 3; a++)
                for (int e = 0; e < 3; e++)
                    total += frame[a * 3 + i] * rz[a][e] * frame[e * 3 + j];
            r[i][j] = total;
        }
    const float* g0 = axes + (size_t)u * 9;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            g_out[(size_t)n * 9 + i * 3 + j] =
                g0[i * 3] * r[0][j] + g0[i * 3 + 1] * r[1][j] + g0[i * 3 + 2] * r[2][j];
    phase_out[n] = phases[u];
    score_out[n] = unpack_score(key);
    entry_out[n] = (long long)entry;
}

#define INPLANE_FINISH(NAME, T)                                                       \
extern "C" __global__ void NAME(                                                      \
    const unsigned long long* best, const T* operands, const T* spectra,              \
    const float* weights, const float* inverse_energy, const float* axes,             \
    const int* phases, const float* frame, int F, int K2, int U, int thetas, int N,   \
    int substep, long long* phase_out, float* g_out, float* score_out,                \
    long long* entry_out)                                                             \
{                                                                                     \
    inplane_finish_impl<T>(best, operands, spectra, weights, inverse_energy, axes,    \
                           phases, frame, F, K2, U, thetas, N, substep, phase_out,    \
                           g_out, score_out, entry_out);                              \
}
INPLANE_FINISH(inplane_finish_float, float)
INPLANE_FINISH(inplane_finish_half, __half)
"""

#: Threads per block of :func:`score`; a power of two for its reduction.
SCORE_THREADS = 256
#: Threads per block of :func:`refine_stepped` and :func:`fit_orientations`,
#: one block per pattern (FIT_THREADS in the source).
FIT_THREADS = 128
#: The most refine levels and line-search multiples the kernels take.
MAX_LEVELS, MAX_MULTIPLES = 8, 4
#: The most warps a block of :func:`fit_passes` has (MAX_FIT_WARPS in the source).
MAX_FIT_WARPS = 8
#: Threads per block of :func:`fit_passes` with the strains, whose 72 sums a
#: thread holds where the orientation fit's hold 22. With the texture read as a
#: flat array 64 were fastest; read as a :class:`TextureArray` 256 are, on a Titan
#: X (Pascal): the simulated strain fit of 128 x 128 SiGe patterns, indexing
#: included, took 271 ms per 128 at 64, 234 at 128 and 223 at 256, and the
#: reference fit at 1024 9 ms or more a pattern at 64, 5.1 at 128 and 4.0 at 256.
FIT_STRAIN_THREADS = 256


def available(device) -> bool:
    """Whether the fused kernels can run on *device*."""
    return torch.device(device).type == "cuda" and importlib.util.find_spec("cupy") is not None


@functools.cache
def _module(device_index: int):
    import cupy

    with cupy.cuda.Device(device_index):
        return cupy.RawModule(code=_SOURCE + _INPLANE_SOURCE, options=("--use_fast_math",))


def _cupy(tensor: torch.Tensor):
    import cupy

    return cupy.from_dlpack(tensor.contiguous())


@functools.cache
def _device_constant(values: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """*values* as a tensor on *device*, uploaded once: a schedule's levels are the
    same every call, and copying a Python list to the device waits for it."""
    return torch.tensor(values, dtype=dtype, device=device)


def once_per_tensor(cache: dict, tensor: torch.Tensor, build):
    """``build(tensor)``, once while *tensor* lives: *cache* holds it by the
    tensor's ``id`` with a weak reference to it, so an entry goes with its tensor.
    Keyed by the memory's address instead, a tensor freed and another of the same
    size allocated in its place would be handed the first one's. A tensor changed
    in place keeps what was built from it before."""
    key = id(tensor)
    held = cache.get(key)
    if held is None or held[0]() is not tensor:

        def forget(ref, key=key):
            if cache.get(key, (None,))[0] is ref:
                del cache[key]

        held = (weakref.ref(tensor, forget), build(tensor))
        cache[key] = held
    return held[1]


class TextureArray:
    """A master texture ``(..., n, n)`` as a CUDA array read through a texture
    object, for the kernels that sample it as ``TextureArray`` (the CUDA source's):
    its channels stacked down the array, each ``n + 1`` rows (the last repeated,
    as the flat texture's clamp reads it) by ``n``. A bilinear quad comes in one
    ``tex2Dgather``, exact, and the array's 2D layout keeps a quad and its
    neighbours in one cache line. On the SiGe reference at 1024 (6145 texels a
    side), patterns at deformations 1e-2 apart were scored 5 to 10 times faster
    than from the flat array, whose rows each cost their own lines; the flat
    array also got slower per pattern with more patterns at once."""

    def __init__(self, texture: torch.Tensor):
        import cupy
        from cupy.cuda import runtime
        from cupy.cuda import texture as cuda_texture

        n = int(texture.shape[-1])
        channels = texture.reshape(-1, n, n).float()
        stacked = torch.cat([channels, channels[:, -1:]], dim=1).reshape(-1, n).contiguous()
        height = stacked.shape[0]
        limit = runtime.getDeviceProperties(texture.device.index or 0)["maxTexture2D"]
        if n > limit[0] or height > limit[1]:
            raise ValueError(
                f"a texture of {len(channels)} channels of {n} texels stacks to {n} x {height};"
                f" the device's 2D arrays are at most {limit[0]} x {limit[1]}"
            )
        torch.cuda.current_stream(texture.device).synchronize()
        with cupy.cuda.Device(texture.device.index or 0):
            channel = cuda_texture.ChannelFormatDescriptor(
                32, 0, 0, 0, runtime.cudaChannelFormatKindFloat
            )
            self.array = cuda_texture.CUDAarray(channel, n, height)
            self.array.copy_from(_cupy(stacked))
            resource = cuda_texture.ResourceDescriptor(
                runtime.cudaResourceTypeArray, cuArr=self.array
            )
            description = cuda_texture.TextureDescriptor(
                (runtime.cudaAddressModeClamp, runtime.cudaAddressModeClamp),
                runtime.cudaFilterModePoint,
                runtime.cudaReadModeElementType,
            )
            self.object = cuda_texture.TextureObject(resource, description)
        self.n = n

    @property
    def handle(self):
        import cupy

        return cupy.uint64(self.object.ptr)


_TEXTURE_ARRAYS: dict = {}


def texture_array(texture: torch.Tensor) -> TextureArray:
    """*texture*'s :class:`TextureArray`, made once while it lives."""
    return once_per_tensor(_TEXTURE_ARRAYS, texture, TextureArray)


def _output(out, index, shape, device, dtype):
    """``out[index]`` when the caller gave buffers, else a new tensor of *shape*."""
    if out is not None:
        return out[index]
    return torch.empty(shape, device=device, dtype=dtype)


def _launch(name, grid, block, arguments, shared_mem=0):
    import cupy

    device = torch.cuda.current_device()
    stream = cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    with cupy.cuda.Device(device), stream:
        _module(device).get_function(name)(grid, block, arguments, shared_mem=shared_mem)


def project(
    texture: torch.Tensor,
    rotations: torch.Tensor,
    bases: torch.Tensor,
    directions: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Patterns ``(M, pixels)``: *texture* ``(1, channels, n, n)`` sampled at
    *directions* ``(pixels, 3)`` turned by *rotations* ``(M, 3, 3)``, each from the
    hemisphere pair starting at its channel ``bases[m]``. Written into *out*, a
    contiguous float32 ``(M, pixels)``, when given."""
    import cupy

    m, pixels = len(rotations), len(directions)
    if out is None:
        out = torch.empty(m, pixels, device=rotations.device, dtype=torch.float32)
    count = m * pixels
    threads = 256
    texture = texture.contiguous()
    _launch(
        "project",
        ((count + threads - 1) // threads,),
        (threads,),
        (
            _cupy(texture),
            cupy.int32(texture.shape[-1]),
            _cupy(rotations.float()),
            _cupy(bases.to(torch.int32)),
            _cupy(directions.float()),
            cupy.int32(pixels),
            cupy.int64(count),
            _cupy(out),
        ),
    )
    return out


def score(
    texture: torch.Tensor,
    rotations: torch.Tensor,
    bases: torch.Tensor,
    directions: torch.Tensor,
    rows: torch.Tensor,
    per_row: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scores ``(M,)``: the normalized cross-correlation of each rotation's
    pattern (as :func:`project`) with ``rows[m // per_row]``, rows being
    zero-mean, unit-norm ``(N, pixels)``. *out*, when given, is the contiguous
    float32 ``(M,)`` buffer to write."""
    import cupy

    m = len(rotations)
    if out is None:
        out = torch.empty(m, device=rotations.device, dtype=torch.float32)
    texture = texture.contiguous()
    _launch(
        "score",
        (m,),
        (SCORE_THREADS,),
        (
            _cupy(texture),
            cupy.int32(texture.shape[-1]),
            _cupy(rotations.float()),
            _cupy(bases.to(torch.int32)),
            _cupy(directions.float()),
            cupy.int32(len(directions)),
            _cupy(rows.float()),
            cupy.int32(per_row),
            _cupy(out),
        ),
        shared_mem=3 * SCORE_THREADS * 4,
    )
    return out


def refine_stepped(texture, g, bases, directions, rows, steps, floor, out=None):
    """:meth:`LiveIndexer.refine` in one launch, one block per pattern: ``(g,
    score)`` for seeds *g* ``(N, 3, 3)``, *rows* ``(N, pixels)`` zero-mean and
    unit-norm, and *steps* (radians), at most :data:`MAX_LEVELS`. *out*, when
    given, is the contiguous ``(g, score)`` buffers to write, not *g* itself."""
    import cupy

    n = len(g)
    if len(steps) > MAX_LEVELS:
        raise ValueError(f"at most {MAX_LEVELS} refine levels")
    score = _output(out, 1, (n,), g.device, torch.float32)
    out = _output(out, 0, (n, 3, 3), g.device, torch.float32)
    texture = texture.contiguous()
    steps = _device_constant(tuple(float(s) for s in steps), torch.float32, g.device)
    _launch(
        "refine_stepped",
        (n,),
        (FIT_THREADS,),
        (
            _cupy(texture),
            cupy.int32(texture.shape[-1]),
            _cupy(g.float()),
            _cupy(bases.to(torch.int32)),
            _cupy(directions.float()),
            cupy.int32(len(directions)),
            _cupy(rows.float()),
            _cupy(steps),
            cupy.int32(len(steps)),
            cupy.float32(floor),
            _cupy(out),
            _cupy(score),
        ),
    )
    return out, score


def fit_orientations(
    texture,
    g,
    bases,
    directions,
    rows,
    ghost,
    maps,
    *,
    iterations,
    step,
    max_step,
    multiples,
    damping,
    margin,
    offset,
    floor,
    gradients=None,
):
    """:func:`~de_ebsd.index.live.deformation.refine_deformation` without the
    strains in one launch, one block per pattern: ``(g, score, refused)``. *ghost*
    ``(pixels,)`` and *maps* ``(N, 3, 3)`` may be None; *offset* is the master's
    mean, taken off the fit's samples to keep its float32 sums small. With
    *gradients* ``(grad_x, grad_y)``, the master's derivatives along its columns
    and rows, the Jacobian is the analytic one; without, central differences of
    *step*."""
    import cupy

    n = len(g)
    if len(multiples) > MAX_MULTIPLES:
        raise ValueError(f"at most {MAX_MULTIPLES} line-search multiples")
    out = torch.empty(n, 3, 3, device=g.device, dtype=torch.float32)
    score = torch.empty(n, device=g.device, dtype=torch.float32)
    texture = texture.contiguous()
    multiples = _device_constant(tuple(float(m) for m in multiples), torch.float32, g.device)
    refused = torch.empty(n, device=g.device, dtype=torch.int32)
    _launch(
        "fit_orientations",
        (n,),
        (FIT_THREADS,),
        (
            _cupy(texture),
            cupy.int32(texture.shape[-1]),
            _cupy(g.float()),
            _cupy(bases.to(torch.int32)),
            _cupy(maps.float()) if maps is not None else cupy.uint64(0),
            _cupy(directions.float()),
            cupy.int32(len(directions)),
            _cupy(rows.float()),
            _cupy(ghost.float()) if ghost is not None else cupy.uint64(0),
            cupy.int32(iterations),
            cupy.float32(step),
            cupy.float32(max_step),
            _cupy(multiples),
            cupy.int32(len(multiples)),
            cupy.float32(damping),
            cupy.float32(margin),
            cupy.float32(offset),
            cupy.float32(floor),
            _cupy(gradients[0]) if gradients is not None else cupy.uint64(0),
            _cupy(gradients[1]) if gradients is not None else cupy.uint64(0),
            _cupy(out),
            _cupy(score),
            _cupy(refused),
        ),
    )
    return out, score, refused.bool()


def fit_passes(
    texture,
    g,
    bases,
    maps,
    full,
    coarse,
    schedule,
    *,
    max_step,
    damping,
    margin,
    offset,
    floor,
    gradients,
    strain=False,
    threads=FIT_THREADS,
    multiples=(),
    parabola=False,
    tolerance=0.0,
    out=None,
):
    """The orientation fit as a *schedule* of ``(coarse, alpha)`` passes, in one
    launch, one block per pattern: ``(g, score, refused)``. *full* and *coarse*
    are each ``(directions, rows, ghost)`` at the refine's resolution and the
    coarse one (*ghost* may be None); the first pass must be at full resolution.
    *gradients* are the master's ``(grad_x, grad_y)``, or None for the slope of
    the bilinear sample itself.

    With *strain*, the five deviatoric strains are fitted with the rotations, and
    the first of the result is ``(N, 8)``: the best-scored point's numbers on
    :func:`~de_ebsd.index.live.deformation.trace_free_basis`, zero where refused.
    *threads* per block is a multiple of 32, at most 32 * MAX_FIT_WARPS.

    With *multiples* (at most :data:`MAX_MULTIPLES`), each full-resolution pass
    scores its step at each multiple and takes the best that beats where it
    stands; when none does the fit has converged and stops, so *schedule* is
    then the most passes. With *parabola* a pass instead tries one multiple, the
    first *multiples*' at first and then the last jump's, and moves to the peak
    of the parabola through the score, its slope along the step and the trial's
    score, checked by the next pass's score; the fit stops when neither rose, or
    when a trial would move the numbers by less than *tolerance*.

    *texture* is a :class:`TextureArray`, or a tensor read as its
    :func:`texture_array`, made on the first call with it: it must not change
    afterwards.

    *out*, when given, is the contiguous ``(g, score, refused)`` buffers to write,
    *refused* int32; it then comes back as that buffer, nonzero where refused,
    rather than as a new boolean tensor."""
    import cupy

    if not schedule or schedule[0][0]:
        raise ValueError("the first pass is at full resolution")
    if len(multiples) > MAX_MULTIPLES:
        raise ValueError(f"at most {MAX_MULTIPLES} line-search multiples")
    if parabola and not multiples:
        raise ValueError("the parabola starts from a first multiple")
    if threads % 32 or not 0 < threads <= 32 * MAX_FIT_WARPS:
        raise ValueError(f"threads must be a multiple of 32, at most {32 * MAX_FIT_WARPS}")
    n = len(g)
    given = out is not None
    score = _output(out, 1, (n,), g.device, torch.float32)
    refused = _output(out, 2, (n,), g.device, torch.int32)
    out = _output(out, 0, (n, 8) if strain else (n, 3, 3), g.device, torch.float32)
    # read as a CUDA array, made once per texture: the texture must not change after
    array = texture if isinstance(texture, TextureArray) else texture_array(texture)
    lows = _device_constant(tuple(int(c) for c, _ in schedule), torch.int32, g.device)
    alphas = _device_constant(tuple(float(a) for _, a in schedule), torch.float32, g.device)

    def optional(tensor):
        return _cupy(tensor.float()) if tensor is not None else cupy.uint64(0)

    (full_directions, full_rows, full_ghost), (low_directions, low_rows, low_ghost) = full, coarse
    _launch(
        "fit_strain_passes" if strain else "fit_passes",
        (n,),
        (threads,),
        (
            array.handle,
            cupy.int32(array.n),
            _cupy(g.float()),
            _cupy(bases.to(torch.int32)),
            optional(maps),
            _cupy(full_directions.float()),
            cupy.int32(len(full_directions)),
            _cupy(full_rows.float()),
            optional(full_ghost),
            _cupy(low_directions.float()),
            cupy.int32(len(low_directions)),
            _cupy(low_rows.float()),
            optional(low_ghost),
            _cupy(lows),
            _cupy(alphas),
            cupy.int32(len(schedule)),
            cupy.float32(max_step),
            cupy.float32(damping),
            cupy.float32(margin),
            cupy.float32(offset),
            cupy.float32(floor),
            optional(gradients[0] if gradients is not None else None),
            optional(gradients[1] if gradients is not None else None),
            optional(
                _device_constant(tuple(float(m) for m in multiples), torch.float32, g.device)
                if multiples
                else None
            ),
            cupy.int32(len(multiples)),
            cupy.int32(1 if parabola else 0),
            cupy.float32(tolerance),
            _cupy(out),
            _cupy(score),
            _cupy(refused),
        ),
    )
    return out, score, refused if given else refused.bool()


#: Threads per block of :func:`prepare`, and the most pixels of its coarse and
#: search shapes (PREPARE_THREADS and PREPARE_MAX_SMALL in the source).
PREPARE_THREADS, PREPARE_MAX_SMALL = 256, 1024
#: The most terms of :func:`prepare`'s log-polynomial basis (PREPARE_MAX_TERMS in
#: the source): degree 6 has 28.
PREPARE_MAX_TERMS = 28


def prepare(
    frames,
    statics,
    refine_shape,
    coarse_shape,
    search_shape,
    weights,
    floor,
    out=None,
    basis=None,
    log_offset=0.0,
    log_floor=0.0,
):
    """:meth:`LiveIndexer.prepare` in one launch, one block per frame: ``(search,
    refine)`` rows, normalized, for *frames* ``(N, H, W)`` float32 whose shape the
    refine shape divides, which divides the *coarse* (the dynamic background's)
    and *search* shapes. *statics* is the static background at the refine shape,
    or None; *weights* the dynamic background's Gaussian, its radius each side.
    *out*, when given, is the contiguous ``(search, refine)`` buffers to write.
    With *basis* ``(terms, pixels)``, orthonormal rows at the refine shape, each
    pattern's log (of itself plus *log_offset* of its mean, floored at
    *log_floor*) less its projection on them is taken
    instead of dividing by *statics*: the log-polynomial background."""
    import cupy

    if basis is not None and len(basis) > PREPARE_MAX_TERMS:
        raise ValueError(f"at most {PREPARE_MAX_TERMS} basis terms, not {len(basis)}")
    n, frame_rows, frame_cols = frames.shape
    rows, cols = refine_shape
    search_pixels = search_shape[0] * search_shape[1]
    refine = _output(out, 1, (n, rows * cols), frames.device, torch.float32)
    search = _output(out, 0, (n, search_pixels), frames.device, torch.float32)
    _launch(
        "prepare",
        (n,),
        (PREPARE_THREADS,),
        (
            _cupy(frames),
            cupy.int32(frame_rows),
            cupy.int32(frame_cols),
            _cupy(statics.float()) if statics is not None and basis is None else cupy.uint64(0),
            _cupy(basis.float().contiguous()) if basis is not None else cupy.uint64(0),
            cupy.int32(0 if basis is None else len(basis)),
            cupy.float32(log_offset),
            cupy.float32(log_floor),
            cupy.int32(rows),
            cupy.int32(cols),
            cupy.int32(coarse_shape[0]),
            cupy.int32(coarse_shape[1]),
            _cupy(weights.float()),
            cupy.int32((len(weights) - 1) // 2),
            cupy.int32(search_shape[0]),
            cupy.int32(search_shape[1]),
            cupy.float32(floor),
            _cupy(refine),
            _cupy(search),
        ),
    )
    return search, refine


def prepare_fits(frame_shape, refine_shape, coarse_shape, search_shape) -> bool:
    """Whether :func:`prepare` takes these shapes: each divides the one before."""

    def divides(big, small):
        return all(s > 0 and b % s == 0 for b, s in zip(big, small, strict=True))

    return (
        divides(frame_shape, refine_shape)
        and divides(refine_shape, coarse_shape)
        and divides(refine_shape, search_shape)
        and coarse_shape[0] * coarse_shape[1] <= PREPARE_MAX_SMALL
        and search_shape[0] * search_shape[1] <= PREPARE_MAX_SMALL
    )


#: Threads per block of :func:`polar_patterns`, one block per pattern; a power of
#: two for its reduction.
POLAR_THREADS = 256
#: Templates one thread of :func:`inplane_best` takes, each over every angle.
BEST_TEMPLATES_PER_THREAD = 4


def _suffix(dtype: torch.dtype) -> str:
    """The in-plane kernels' name suffix for operands of *dtype*."""
    if dtype == torch.float32:
        return "float"
    if dtype == torch.float16:
        return "half"
    raise ValueError(f"the in-plane kernels take float32 or float16, not {dtype}")


def polar_patterns(
    images, centers, aspect, radii, cosines, sines, weights, visible, floor, out
) -> torch.Tensor:
    """Patterns on the in-plane search's polar grid, in one launch, one block per
    pattern: *images* ``(N, rows, cols)`` float32, each read about its pattern
    center (*centers* ``(N, 3)``, or ``(3,)`` for every pattern) at radii ``(K,)``
    and angles (their *cosines* and *sines*, ``(J,)``), weighted by *weights*
    ``(K, J)`` (zero off the screen), made mean-free and unit over the samples whose
    weights sum to *visible*, into *out* ``(K, N, J)`` (float32 or float16)."""
    import cupy

    n, rows, cols = images.shape
    k, j = len(radii), len(cosines)
    _launch(
        f"polar_patterns_{_suffix(out.dtype)}",
        (n,),
        (POLAR_THREADS,),
        (
            _cupy(images),
            cupy.int32(rows),
            cupy.int32(cols),
            _cupy(centers),
            cupy.int32(3 if centers.ndim == 2 else 0),
            cupy.float32(aspect),
            _cupy(radii),
            _cupy(cosines),
            _cupy(sines),
            cupy.int32(k),
            cupy.int32(j),
            _cupy(weights),
            cupy.float32(visible),
            cupy.float32(floor),
            cupy.int32(n),
            _cupy(out),
        ),
        shared_mem=2 * POLAR_THREADS * 4,
    )
    return out


def inplane_best(scores, inverse_energy, lo, thetas, chunk, count, best) -> None:
    """Fold one chunk of the in-plane search's scores, *scores* ``(thetas, chunk,
    count)``, into each pattern's running best: ``max scores[m, u, n] *
    inverse_energy[m, lo + u]`` over the chunk, as a packed key in *best*
    ``(count,)`` int64 (the score's ordered bits high, the entry ``(lo + u) *
    thetas + m`` low), which starts at zero."""
    import cupy

    threads = 256
    per = BEST_TEMPLATES_PER_THREAD
    _launch(
        f"inplane_best_{_suffix(scores.dtype)}",
        ((count + threads - 1) // threads, (chunk + per - 1) // per),
        (threads,),
        (
            _cupy(scores),
            _cupy(inverse_energy),
            cupy.int32(inverse_energy.shape[1]),
            cupy.int32(lo),
            cupy.int32(thetas),
            cupy.int32(chunk),
            cupy.int32(count),
            cupy.int32(per),
            _cupy(best),
        ),
    )


def inplane_finish(
    best, operands, spectra, weights, inverse_energy, axes, phases, frame, thetas, substep, out
):
    """Each pattern's winner from *best* (:func:`inplane_best`'s keys) as ``(phase,
    g, score, entry)`` written into *out*: the parabolic sub-step of its in-plane
    angle (with *substep*) from the scores either side, worked out from the
    template's *spectra* ``(F, U, 2K)`` and the pattern's *operands* ``(2, F, 2K,
    N)`` with the angle *weights* ``(thetas, 2F)``, then the orientation ``axes[u]
    @ R_n(theta)``, *frame* being the detector's (rows the screen's axes in the
    sample frame)."""
    import cupy

    n = len(best)
    f, u, k2 = spectra.shape
    phase, g, score, entry = out
    _launch(
        f"inplane_finish_{_suffix(operands.dtype)}",
        ((n + 31) // 32,),
        (32, 8),
        (
            _cupy(best),
            _cupy(operands),
            _cupy(spectra),
            _cupy(weights),
            _cupy(inverse_energy),
            _cupy(axes),
            _cupy(phases),
            _cupy(frame),
            cupy.int32(f),
            cupy.int32(k2),
            cupy.int32(u),
            cupy.int32(thetas),
            cupy.int32(n),
            cupy.int32(1 if substep else 0),
            _cupy(phase),
            _cupy(g),
            _cupy(score),
            _cupy(entry),
        ),
    )
    return phase, g, score, entry
