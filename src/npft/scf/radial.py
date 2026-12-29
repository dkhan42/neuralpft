"""Reuse screened Gaussian radial factors within one molecular SCF attempt."""

import warnings
from functools import lru_cache
from itertools import pairwise

import cupy as cp
import numpy as np

from npft.scf.cuda_quadrature import _CUTOFF, _TILE, ScreenedBasis, _shell

from .source import tables

# The existing spatial plan supplies one tile per block. A cache row contains
# one exponential per lane. All shells with the same center and exponent, both
# spin channels and both directions of the linear map share this row.
_SOURCE = r"""
template<bool FILL>
__global__ void build(
    const double* points, const int* perm, const int4* tiles, const int* active,
    const double* centers, const int* start, const double* alpha,
    int* kept, long long* offsets, double* values) {
    int4 tile = tiles[blockIdx.x];
    int j = tile.x + threadIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    bool valid = j < tile.y;
    int g = valid ? perm[j] : 0;
    long long p = FILL ? offsets[row] : 0;
    for (int k = tile.z; k < tile.w; ++k) {
        int id = active[k], pair = k*(blockDim.x/32) + warp;
        double x = points[3*g] - centers[3*id];
        double y = points[3*g+1] - centers[3*id+1];
        double z = points[3*g+2] - centers[3*id+2];
        double d2 = x*x + y*y + z*z;
        int first = start[id], end = FILL ? first + kept[pair] : start[id+1];
        int h = first;
        for (; h < end; ++h) {
            double t = alpha[h]*d2;
            bool keep = valid && t <= CUTOFF;
            // Exponents increase within each center. The active range is a prefix.
            if (!FILL && !__any_sync(0xffffffff, keep)) break;
            if (FILL) values[p*32+lane] = keep ? exp(-t) : 0.;
            ++p;
        }
        if (!FILL && lane == 0) kept[pair] = h - first;
    }
    if (!FILL && lane == 0) offsets[row+1] = p;
}

template<bool ADJ>
struct Operator {
    const double* coeff;
    double* moments;
    int base;
    double wx, wy, wz;

    template<int K>
    __device__ __forceinline__ void add(
        double u, double& v, double& a, double& b, double& c,
        double f, double fx, double fy, double fz) {
        if (ADJ) {
            double r = f*u + fx*wx + fy*wy + fz*wz;
            #pragma unroll
            for (int s = 16; s; s >>= 1)
                r += __shfl_down_sync(0xffffffff, r, s);
            if ((threadIdx.x & 31) == 0) atomicAdd(moments + base + K, r);
        } else {
            double q = coeff[base + K];
            v += q*f; a += q*fx; b += q*fy; c += q*fz;
        }
    }

    template<int L>
    __device__ __forceinline__ void angular(
        int offset, double x1, double y1, double z1, double u,
        double& v, double& a, double& b, double& c) {
        base = offset;
        double x2 = x1*x1, y2 = y1*y1, z2 = z1*z1;
        double x3 = x2*x1, y3 = y2*y1, z3 = z2*z1;
        double x4 = x2*x2, y4 = y2*y2, z4 = z2*z2;
        switch (L) {
            SHELLS
        }
    }

    __device__ void apply(
        const double* points, const int* perm, const int4* tiles, const int* active,
        const double* centers, const int* start, const double* alpha,
        const int* bases, const int2* info, const int* kept, const long long* offsets,
        const double* values, double* rho, const double* weak, int n) {
        int4 tile = tiles[blockIdx.x];
        int j = tile.x + threadIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        bool valid = j < tile.y;
        int g = valid ? perm[j] : 0;
        long long p = offsets[(blockDim.x * blockIdx.x + threadIdx.x)/32];
        double s0 = 0., sx = 0., sy = 0., sz = 0.;
        if (ADJ && valid) {
            s0 = weak[g]; sx = weak[g+n]; sy = weak[g+2*n]; sz = weak[g+3*n];
        }
        for (int k = tile.z; k < tile.w; ++k) {
            int count = kept[k*(blockDim.x/32) + warp];
            if (!count) continue;
            int id = active[k];
            double x1 = points[3*g] - centers[3*id];
            double y1 = points[3*g+1] - centers[3*id+1];
            double z1 = points[3*g+2] - centers[3*id+2];
            double dot = x1*sx + y1*sy + z1*sz;
            for (int h = start[id], end = h+count; h < end; ++h) {
                double e = alpha[h], f = values[(p++)*32+lane];
                double u = 0., v = 0., a = 0., b = 0., c = 0.;
                if (ADJ) {
                    wx = f*sx; wy = f*sy; wz = f*sz;
                    u = f*(s0 - 2*e*dot);
                }
                // Sum the angular polynomials before applying the common radial factor.
                int2 group = info[h];
                switch (group.x) {
                    GROUPS
                }
                if (!ADJ) {
                    double radial = -2*e*v;
                    s0 += v*f;
                    sx += f*(a + radial*x1);
                    sy += f*(b + radial*y1);
                    sz += f*(c + radial*z1);
                }
            }
        }
        if (!ADJ && valid) {
            rho[g] = s0; rho[g+n] = sx; rho[g+2*n] = sy; rho[g+3*n] = sz;
        }
    }
};

template<bool ADJ>
__global__ void contract(
    const double* points, const int* perm, const int4* tiles, const int* active,
    const double* centers, const int* start, const double* alpha,
    const int* bases, const int2* info, const int* kept, const long long* offsets,
    const double* values, const double* input, double* output, int n, int nc) {
    int s = blockIdx.y;
    Operator<ADJ> op;
    op.coeff = ADJ ? nullptr : input+s*nc;
    op.moments = ADJ ? output+s*nc : nullptr;
    op.apply(points, perm, tiles, active, centers, start, alpha, bases, info, kept, offsets,
             values, ADJ ? nullptr : output+s*4*n, ADJ ? input+s*4*n : nullptr, n);
}
"""


@lru_cache(maxsize=16)
def _module(patterns):
    # Specialize each angular combination once. A runtime loop over shells
    # inside the radial loop makes the transpose reduction much slower.
    groups = []
    for tag, degrees in enumerate(patterns):
        groups.append(f"case {tag}:")
        for i, degree in enumerate(degrees):
            groups.append(f"angular<{degree}>(bases[group.y+{i}], x1,y1,z1,u,v,a,b,c);")
        groups.append("break;")
    code = _SOURCE.replace("CUTOFF", str(_CUTOFF)).replace("SHELLS", "\n".join(_shell(i) for i in range(5)))
    return cp.RawModule(
        code=code.replace("GROUPS", "\n".join(groups)),
        options=("-std=c++17",),
        name_expressions=["build<false>", "build<true>", "contract<false>", "contract<true>"],
    )


def _groups(aux):
    """Sort by atom and exponent, retaining the original Cartesian coefficient offsets."""
    atom, degree, alpha = tables(aux)
    order = np.lexsort((alpha, atom))
    new = (np.diff(atom[order]) != 0) | (np.diff(alpha[order]) != 0)
    shells = np.r_[0, 1 + np.flatnonzero(new), len(order)].astype(np.int32)
    first = order[shells[:-1]]
    counts = np.bincount(atom[first], minlength=aux.natm)
    start = np.cumsum(np.r_[0, counts], dtype=np.int32)
    # Stable tags keep the compiled module reusable across different atom orders.
    patterns = [tuple(degree[order[i:j]].tolist()) for i, j in pairwise(shells)]
    layouts = {pattern: i for i, pattern in enumerate(sorted(set(patterns)))}
    tags = [layouts[pattern] for pattern in patterns]
    info = np.column_stack((tags, shells[:-1])).astype(np.int32)
    bases = aux.ao_loc_nr(cart=True)[order].astype(np.int32, copy=False)
    groups = tuple(cp.asarray(x) for x in (start, alpha[first], bases, info))
    return _module(tuple(layouts)), groups


class RadialBasis(ScreenedBasis):
    """Cache FP64 auxiliary exponentials. MINAO products use the original one-shot kernel."""

    def __init__(self, aux, points, transform, seed=None):
        super().__init__(aux, points, transform, seed)
        try:
            self.cache = self._build(aux)
        except cp.cuda.memory.OutOfMemoryError:
            warnings.warn(
                "Insufficient GPU memory for the radial cache. Recomputing Gaussians.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.cache = ()
        self.cache_bytes = sum(x.nbytes for x in self.cache)

    def _build(self, aux):
        self.module, groups = _groups(aux)
        warps = _TILE // 32
        kept = cp.empty(self.n_pairs * warps, dtype=cp.int32)
        offsets = cp.zeros(self.n_tiles * warps + 1, dtype=cp.int64)
        # Count first, then fill contiguous rows without a dense point-by-shell table.
        args = (*self.args, *groups[:2], kept, offsets)
        grid = (self.n_tiles,)
        self.module.get_function("build<false>")(grid, (_TILE,), (*args, np.uint64(0)))
        cp.cumsum(offsets, out=offsets)
        values = cp.empty((int(offsets[-1].get()), 32), dtype=cp.float64)
        self.module.get_function("build<true>")(grid, (_TILE,), (*args, values))
        return (*groups, kept, offsets, values)

    def _run(self, adjoint, shells, x, out):
        if shells is not self.aux or not self.cache:
            return super()._run(adjoint, shells, x, out)
        data = cp.ascontiguousarray(x, dtype=cp.float64)
        ncart = out.shape[1] if adjoint else data.shape[1]
        kernel = self.module.get_function("contract<true>" if adjoint else "contract<false>")
        kernel(
            (self.n_tiles, len(data)),
            (_TILE,),
            (*self.args, *self.cache, data, out, np.int32(self.n), np.int32(ncart)),
        )
        return out
