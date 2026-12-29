"""Bound the libcint workspace query even for distant shell indices."""

import ctypes

import cupy as cp
import numpy as np
import torch
from cupyx.scipy.sparse import csr_matrix
from pyscf import gto
from scipy import sparse

from .atomic import neighbors


def pair(aux, name, loc, i, j, p, q, out=None):
    # GTOmax_cache_size scans the union's enclosing interval. Keep only the
    # two requested blocks. Atom and environment offsets still point into
    # the full, contiguous arrays. No molecular pair optimizer is constructed.
    if i == p and j == q:
        table = aux._bas[i:j]
        offsets = loc[i : j + 1] - loc[i]
        start = 0
    else:
        table = np.concatenate((aux._bas[i:j], aux._bas[p:q]))
        offsets = np.concatenate((loc[i:j] - loc[i], loc[p : q + 1] - loc[p] + (loc[j] - loc[i])))
        start = j - i
    return gto.moleintor.getints2c(
        name,
        aux._atm,
        table,
        aux._env,
        shls_slice=(0, j - i, start, start + q - p),
        ao_loc=offsets,
        cintopt=ctypes.c_void_p(),
        out=out,
    )


class Metric:
    """Exact shell integrals inside a fixed Gaussian envelope, stored as CSR."""

    def __init__(self, aux, exponent_limit=52.0, threshold=1.0e-14):
        centers = aux.atom_coords()
        alpha = aux._env[aux._bas[:, gto.PTR_EXP]]
        min_exp = np.full(aux.natm, np.inf)
        np.minimum.at(min_exp, aux._bas[:, gto.ATOM_OF], alpha)
        radius = np.sqrt(2 * exponent_limit / min_exp.min())
        loc = aux.ao_loc_nr()
        slices = aux.aoslice_by_atom(ao_loc=loc)
        # Reuse a single AO offset vector and pass a null optimizer. No global
        # shell-pair tables are needed for libcint's one-electron integral.
        row_blocks = []
        self.pairs = 0
        for i, near in enumerate(neighbors(centers, centers, radius)):
            a, b, x, y = slices[i]
            pieces, indices = [], []
            for j in near:
                if j < i:
                    continue
                d = centers[i] - centers[j]
                if d @ d > exponent_limit * (1 / min_exp[i] + 1 / min_exp[j]):
                    continue
                c, e, u, v = slices[j]
                block = pair(aux, "int1e_ovlp_sph", loc, a, b, c, e)
                if i == j:
                    block = np.triu(block)
                    block[np.diag_indices(y - x)] *= 0.5
                pieces.append(block)
                indices.append(np.arange(u, v, dtype=np.int32))
                self.pairs += 1
            values = np.concatenate(pieces, axis=1)
            values[abs(values) < threshold] = 0
            row = sparse.csr_matrix(values)
            cols = np.concatenate(indices)[row.indices]
            row_blocks.append(sparse.csr_matrix((row.data, cols, row.indptr), shape=(y - x, int(loc[-1]))))
        upper = sparse.vstack(row_blocks, format="csr")
        self.data = csr_matrix(upper + upper.T)

    def apply(self, vectors):
        x = cp.from_dlpack(vectors.contiguous())
        return torch.from_dlpack((self.data @ x.T).T)
