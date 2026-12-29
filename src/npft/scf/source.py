"""Per-atom source transformations. The PBE path still uses the actual MINAO products."""

import numpy as np
from cupyx.scipy.sparse import csr_matrix
from pyscf import gto
from scipy.sparse import block_diag, coo_matrix


def tables(aux):
    return (aux._bas[:, gto.ATOM_OF], aux._bas[:, gto.ANG_OF], aux._env[aux._bas[:, gto.PTR_EXP]])


def cartesian(aux):
    _, d, a = tables(aux)
    blocks = [coo_matrix(gto.gto_norm(degree, b) * gto.cart2sph(degree)) for degree, b in zip(d, a)]
    return csr_matrix(block_diag(blocks, format="csr"))


def seed_fit(aux, seed):
    """Fit radial seed spin sum to atomic s functions, conserving each atom's charge."""
    coef = seed.coefficients.sum(0).get()
    _, degree, alpha = tables(aux)
    rows = aux.aoslice_by_atom()
    offsets = np.cumsum(np.r_[0, (seed.degree + 1) * (seed.degree + 2) // 2])
    out = np.zeros(aux.nao)
    cnt = np.r_[0, np.cumsum(np.bincount(seed.atom, minlength=aux.natm))]
    r = np.geomspace(1e-5, 28.0, 400)
    fit = {}
    for j, z in enumerate(aux.atom_charges()):
        i, k, p, q = rows[j]
        if z not in fit:
            mask = degree[i:k] == 0
            a = alpha[i:k][mask]
            norm = gto.gto_norm(0, a) / np.sqrt(4 * np.pi)
            tab = norm * np.exp(-np.outer(r * r, a))
            charges = norm * (np.pi / a) ** 1.5
            shape = np.zeros_like(r)
            charge = 0.0
            for s in range(cnt[j], cnt[j + 1]):
                w = coef[offsets[s] : offsets[s + 1]]
                if len(w) > 1 and not np.allclose(
                    w, w[0] * np.array([1, 0, 0, 1, 0, 1]), rtol=1e-10, atol=1e-14
                ):
                    raise ValueError("Nonradial MINAO seed")
                b = seed.alpha[s]
                shape += w[0] * np.exp(-b * r * r) * r ** seed.degree[s]
                charge += w[0] * (np.pi / b) ** 1.5 * (1 if len(w) == 1 else 1.5 / b)
            # Eliminate last coefficient with the exact integral constraint.
            shift = tab[:, -1] / charges[-1]
            y = np.linalg.lstsq(
                (tab[:, :-1] - np.outer(shift, charges[:-1])) * r[:, None] ** 2,
                (shape - charge * shift) * r**2,
                rcond=1e-13,
            )[0]
            w = np.r_[y, (charge - charges[:-1] @ y) / charges[-1]]
            c = np.zeros(q - p)
            c[np.repeat(mask, 2 * degree[i:k] + 1)] = w
            fit[z] = c
        out[p:q] = fit[z]
    return out
