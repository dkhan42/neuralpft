"""CUDA contractions for the value and gradient of local spherical Gaussians.

The quadrature grid stays in GPU4PySCF order. Only point indices are grouped
spatially. With fixed exponents, shell counts, quadrature resolution and
bounded atom density, the number of tile-center pairs is O(n_atoms).
"""

from functools import lru_cache
from itertools import product
from typing import NamedTuple

import cupy as cp
import numpy as np
from pyscf import gto

# Restrict exp(-alpha*r^2) before applying polynomial and normalization
# factors. This is a radial cutoff, not a bound on the integrated error.
_CUTOFF = 60.0
_TILE = 128  # A multiple of the warp size, including the last padded tile.


def _plan(centers, radii, grid):
    """Build a neighbor list once per geometry, in Bohr."""
    width = radii.max()
    bins = {}
    for i, cell in enumerate(np.floor(centers / width).astype(np.int64)):
        bins.setdefault(tuple(cell), []).append(i)

    # Sort by cell, then subcell for locality. Use integer keys without
    # materializing the (potentially very sparse) bounding volume.
    scaled = grid / width
    cells = np.floor(scaled).astype(np.int64)
    inner = ((scaled - cells) * 32).astype(np.int64).clip(0, 31)
    keys = np.ravel_multi_index((cells - cells.min(axis=0)).T, tuple(np.ptp(cells, axis=0) + 1))
    fine = np.ravel_multi_index(inner.T, (32, 32, 32))
    perm = np.argsort(keys * 32**3 + fine, kind="stable")
    splits = np.r_[0, 1 + np.flatnonzero(np.diff(keys[perm])), len(grid)]
    ordered = grid[perm]

    starts, limits, counts, active = [], [], [], []
    for a, b in zip(splits[:-1], splits[1:]):
        # A center outside the 27 neighboring buckets cannot reach this cell.
        x, y, z = cells[perm[a]]
        ids = np.array(
            [i for u, v, w in product((-1, 0, 1), repeat=3) for i in bins.get((x + u, y + v, z + w), ())],
            dtype=np.int32,
        )
        first = np.arange(a, b, _TILE)
        starts.append(first)
        limits.append(np.minimum(b, first + _TILE))
        lo = np.minimum.reduceat(ordered[a:b], first - a, axis=0)
        hi = np.maximum.reduceat(ordered[a:b], first - a, axis=0)

        # Conservative distance to each tile's bounding box. Bound the
        # temporary storage even for high-resolution grids and diffuse shells.
        p = centers[ids]
        for start in range(0, len(first), 256):
            sl = slice(start, start + 256)
            d = np.maximum(np.maximum(lo[sl, None] - p, p - hi[sl, None]), 0.0)
            chosen = (d * d).sum(2) <= radii[ids] ** 2
            counts.append(chosen.sum(1))
            active.append(ids[np.nonzero(chosen)[1]])

    offsets = np.cumsum(np.r_[0, np.concatenate(counts)])
    tiles = np.column_stack([np.concatenate(starts), np.concatenate(limits), offsets[:-1], offsets[1:]])
    return perm.astype(np.int32), tiles.astype(np.int32), np.concatenate(active)


def _monomial(powers):
    return " * ".join(f"{c}{i}" for c, i in zip("xyz", powers) if i) or "1.0"


def _shell(degree):
    """Unroll monomials and polynomial derivatives in PySCF Cartesian order."""
    lines = []
    terms = [(i, j, degree - i - j) for i in range(degree, -1, -1) for j in range(degree - i, -1, -1)]
    for k, powers in enumerate(terms):
        deriv = []
        for axis, power in enumerate(powers):
            q = list(powers)
            q[axis] -= 1
            deriv.append(f"{power} * {_monomial(q)}" if power else "0.0")
        lines.append(f"add<{k}>(u, v, a, b, c, {_monomial(powers)}, {', '.join(deriv)});")
    return f"case {degree}:\n" + "\n".join(lines) + "\nbreak;"


_SOURCE = r"""
// Each lane owns one point. With F = exp(-alpha r^2) and Cartesian
// monomial P, grad(F P) = F (grad(P) - 2 alpha r P). Both directions
// use the same polynomial and cutoff. ADJ applies the weak-form transpose.
template<bool ADJ>
struct Operator {
    int base;
    const double* coeff;
    double* moments;
    double wx, wy, wz;

    template<int K>
    __device__ __forceinline__ void add(
        double u, double& v, double& a, double& b, double& c,
        double f, double fx, double fy, double fz) {
        if (ADJ) {
            // One atomic sum per Cartesian component per warp.
            double r = f*u + fx*wx + fy*wy + fz*wz;
            #pragma unroll
            for (int s = 16; s; s >>= 1)
                r += __shfl_down_sync(0xffffffff, r, s);
            if ((threadIdx.x & 31) == 0) atomicAdd(moments + base + K, r);
        } else {
            double q = coeff[base + K];
            v += q*f;
            a += q*fx;
            b += q*fy;
            c += q*fz;
        }
    }

    __device__ void apply(
        const double* points, const int* perm, const int4* tiles, const int* active,
        const double* centers, const int* start, const double* alpha, const int2* info,
        double* rho, const double* weak, int n) {
        int4 task = tiles[blockIdx.x];
        int j = task.x + threadIdx.x;
        // Padded lanes must participate in warp votes and reductions.
        bool valid = j < task.y;
        int g = valid ? perm[j] : 0;
        double px = points[3*g], py = points[3*g+1], pz = points[3*g+2];
        double s0 = 0., sx = 0., sy = 0., sz = 0.;
        if (ADJ && valid) {
            s0 = weak[g]; sx = weak[g+n]; sy = weak[g+2*n]; sz = weak[g+3*n];
        }
        for (int k = task.z; k < task.w; ++k) {
            int id = active[k];
            double x1 = px - centers[3*id], y1 = py - centers[3*id+1], z1 = pz - centers[3*id+2];
            double x2 = x1*x1, y2 = y1*y1, z2 = z1*z1;
            double x3 = x2*x1, y3 = y2*y1, z3 = z2*z1;
            double x4 = x2*x2, y4 = y2*y2, z4 = z2*z2;
            double d2 = x2 + y2 + z2;
            double dot = x1*sx + y1*sy + z1*sz;
            for (int h = start[id]; h < start[id+1]; ++h) {
                double e = alpha[h], t = e*d2;
                bool keep = valid && t <= CUTOFF;
                if (!__any_sync(0xffffffff, keep)) continue;
                int2 meta = info[h];
                base = meta.y;
                double f = keep ? exp(-t) : 0.;
                double u = 0., v = 0., a = 0., b = 0., c = 0.;
                if (ADJ) {
                    wx = f*sx; wy = f*sy; wz = f*sz;
                    u = f*(s0 - 2*e*dot);
                }
                switch (meta.x) {
                    SHELLS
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
    const double* centers, const int* start, const double* alpha, const int2* info,
    const double* input, double* output, int n, int nc) {
    Operator<ADJ> op;
    int s = blockIdx.y;
    op.coeff = ADJ ? nullptr : input + s*nc;
    op.moments = ADJ ? output + s*nc : nullptr;
    op.apply(points, perm, tiles, active, centers, start, alpha, info,
             ADJ ? nullptr : output + s*4*n, ADJ ? input + s*4*n : nullptr, n);
}
"""


@lru_cache(maxsize=1)
def _module():
    code = _SOURCE.replace("CUTOFF", str(_CUTOFF)).replace("SHELLS", "\n".join(_shell(i) for i in range(5)))
    return cp.RawModule(
        code=code, options=("-std=c++17",), name_expressions=["contract<true>", "contract<false>"]
    )


class SeedProducts(NamedTuple):
    """Same-center Cartesian products in atom order, with both spin rows."""

    atom: np.ndarray
    degree: np.ndarray
    alpha: np.ndarray
    coefficients: cp.ndarray


def _shells(n_atoms, atom, degree, alpha):
    counts = np.bincount(atom, minlength=n_atoms)
    starts = np.cumsum(np.r_[0, counts]).astype(np.int32)
    sizes = (degree + 1) * (degree + 2) // 2
    info = np.column_stack((degree, sizes.cumsum() - sizes)).astype(np.int32)
    return cp.asarray(starts), cp.asarray(alpha), cp.asarray(info)


class ScreenedBasis:
    """Reuse the uniform grid's sparse spherical-to-Cartesian transform."""

    @staticmethod
    def supports(aux):
        return (
            not aux.cart
            and aux.nbas > 0
            and np.all(aux._bas[:, gto.ANG_OF] <= 4)
            and np.all(aux._bas[:, gto.NPRIM_OF] == 1)
            and np.all(aux._bas[:, gto.NCTR_OF] == 1)
            and np.all(np.diff(aux._bas[:, gto.ATOM_OF]) >= 0)
        )

    def __init__(self, aux, points, transform, seed=None):
        self.transform = transform
        self.n = len(points)
        xyz = aux.atom_coords()
        atom, degree = aux._bas[:, gto.ATOM_OF], aux._bas[:, gto.ANG_OF]
        alpha = aux._env[aux._bas[:, gto.PTR_EXP]]
        self.aux = _shells(aux.natm, atom, degree, alpha)
        # Use the union of the auxiliary and initial AO product supports.
        slowest = np.full(aux.natm, np.inf)
        np.minimum.at(slowest, atom, alpha)
        if seed is not None:
            np.minimum.at(slowest, seed.atom, seed.alpha)
            self.seed = _shells(aux.natm, seed.atom, seed.degree, seed.alpha)
        radius = np.sqrt(_CUTOFF / slowest)
        coords = cp.ascontiguousarray(points, dtype=cp.float64)
        perm, tiles, active = _plan(xyz, radius, coords.get())
        self.n_tiles = len(tiles)
        self.n_pairs = len(active)
        self.args = (
            coords,
            cp.asarray(perm),
            cp.asarray(tiles),
            cp.asarray(active),
            cp.ascontiguousarray(cp.asarray(xyz)),
        )

    def _run(self, adjoint, shells, x, out):
        kernel = _module().get_function("contract<true>" if adjoint else "contract<false>")
        data = cp.ascontiguousarray(x, dtype=cp.float64)
        ncart = out.shape[1] if adjoint else x.shape[1]
        kernel(
            (self.n_tiles, len(x)),
            (_TILE,),
            (*self.args, *shells, data, out, np.int32(self.n), np.int32(ncart)),
        )
        return out

    def seed_density(self, products):
        return self._run(False, self.seed, products.coefficients, cp.empty((2, 4, self.n)))

    def density(self, coefficients):
        """Return [rho, dx, dy, dz] for each spin, in the original grid order."""
        cart = (self.transform @ coefficients.T).T
        return self._run(False, self.aux, cart, cp.empty((len(cart), 4, self.n)))

    def moments(self, weak):
        """Apply the transpose of the screened value/gradient map."""
        if weak.shape[1:] != (4, self.n):
            raise ValueError("Expected four weak-form planes per spin on the quadrature grid")
        cart = self._run(True, self.aux, weak, cp.zeros((len(weak), self.transform.shape[0])))
        return (self.transform.T @ cart.T).T
