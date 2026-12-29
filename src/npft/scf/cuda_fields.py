"""Shared Gaussian deposition, atomic products and PBE quadrature."""

import cupy as cp
import numpy as np
from pyscf import gto

from .cuda_quadrature import SeedProducts

# A block processes consecutive voxels of one shell's bounding box. All
# Cartesian components are contracted before the one addition to that voxel.
_deposit_shells = cp.RawKernel(
    r"""
extern "C" __global__ void deposit(
    const int* tasks, const int* metadata, const double* coefficients,
    const double* px, const double* py, const double* pz, double* density,
    int ny, int nz, int sx, int sy, int sz, int powers) {
    int box = tasks[blockIdx.x];
    const int* m = metadata + box * 9;
    int lane = (blockIdx.x - m[0]) * blockDim.x + threadIdx.x;
    if (lane >= m[4] * m[5] * m[6]) return;
    int x = lane / (m[5] * m[6]);
    int y = lane / m[6] % m[5];
    int z = lane % m[6];
    int degree = m[7], coefficient = m[8];
    double val = 0.;
    for (int i = degree; i >= 0; --i) {
        double yz = 0.;
        for (int j = degree - i; j >= 0; --j) {
            int k = degree - i - j;
            yz += coefficients[coefficient++] * py[(box*powers+j)*sy+y]
                                              * pz[(box*powers+k)*sz+z];
        }
        val += px[(box*powers+i)*sx+x] * yz;
    }
    long long index = ((long long)(x + m[1])*ny + y + m[2])*nz + z + m[3];
    atomicAdd(density + index, val);
}
""",
    "deposit",
)


def _seed_products(mol, dm):
    """Expand a shell-diagonal s/p AO density into same-center Gaussian products.

    Return None for general seeds. Only transfer the small diagonal shell
    blocks, and check for *any* other nonzero entries before using them.
    """
    loc = mol.ao_loc_nr()
    allowed = [i for i in range(mol.nbas) if mol.bas_angular(i) in (0, 1)]
    if not allowed:
        return None
    indices = [np.arange(loc[i], loc[i + 1]) for i in allowed]
    rows = np.concatenate([np.repeat(a, len(a)) for a in indices])
    cols = np.concatenate([np.tile(a, len(a)) for a in indices])
    blocks = dm[:, cp.asarray(rows), cp.asarray(cols)]
    if cp.count_nonzero(blocks) != cp.count_nonzero(dm):
        return None
    atoms, degrees, alphas, coefficients = [], [], [], []
    offsets = np.cumsum([len(a) ** 2 for a in indices])
    for i, block in zip(allowed, np.split(blocks.get(), offsets[:-1], axis=1)):
        if not block.any():
            continue
        degree = mol.bas_angular(i)
        nc = mol.bas_nctr(i)
        ne = 2 * degree + 1
        exp = mol.bas_exp(i)
        # s and p each have a scalar Cartesian-to-spherical normalization.
        radial = mol.bas_ctr_coeff(i) * gto.gto_norm(degree, exp)[:, None]
        radial *= gto.cart2sph(degree)[0, 0]
        # Contract AO indices into coefficients for primitive pairs with
        # exponent alpha_p + alpha_q and polynomial degree 0 or 2.
        pairs = np.einsum("pa,saibj,qb->pqsij", radial, block.reshape(2, nc, ne, nc, ne), radial)
        p, q = np.triu_indices(len(exp))
        pairs = pairs[p, q] + pairs[q, p] * (p != q)[:, None, None, None]
        x, y = np.triu_indices(ne)  # 1 for s, or xx, xy, xz, yy, yz, zz for p
        cart = pairs[:, :, x, y] + pairs[:, :, y, x] * (x != y)
        atoms.extend([mol.bas_atom(i)] * len(p))
        degrees.extend([2 * degree] * len(p))
        alphas.extend(exp[p] + exp[q])
        coefficients.append(cart.transpose(1, 0, 2).reshape(2, -1))
    if not atoms:
        return None
    return SeedProducts(
        np.array(atoms), np.array(degrees), np.array(alphas), cp.asarray(np.concatenate(coefficients, axis=1))
    )


class CudaMolecularFields:
    def _integrate(self, sl, rho, sampled):
        """Integrate the spin-PBE weak form on the molecular quadrature."""
        multiplicity = 2 // len(rho)
        w = self.weights[sl]
        hw = w * sampled[sl]
        eh = (multiplicity * 0.5) * (hw @ rho[:, 0].sum(0))
        active = rho[:, 0] > 0
        rho *= active[:, None]
        xc_rho = multiplicity * rho.sum(0) if self.restricted else rho
        eps, vxc = self.ni.eval_xc_eff(
            "PBE", cp.ascontiguousarray(xc_rho), deriv=1, xctype="GGA", spin=int(not self.restricted)
        )[:2]
        exc = multiplicity * ((w * rho[:, 0].sum(0)) @ eps.ravel())
        weak = vxc * (w * active)[:, None, :]
        pairing = multiplicity * (weak * rho).sum()
        weak[:, 0] += hw + self.weighted_external[sl]
        return weak, eh, exc, pairing
