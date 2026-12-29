"""Short-range Hartree correction for the initial atomic MINAO fit."""

import cupy as cp
import numpy as np
from pyscf import gto
from scipy.special import erf

from .source import tables

_adjust = cp.RawKernel(
    r"""
extern "C" __global__ void sample(const double3 *p,const double3 *atom,const int *ids,
                   const int *start,const int *labels,const int *kinds,
                   const double *table,double *out,int n,int count,double step){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    int label=labels[t];
    double3 g=p[t];
    double val=0.;
    for(int k=start[label];k<start[label+1];++k){
        int j=ids[k];
        double dx=g.x-atom[j].x,dy=g.y-atom[j].y,dz=g.z-atom[j].z;
        double r=sqrt(dx*dx+dy*dy+dz*dz)/step;
        if(r>=count-2)continue;
        int z=(int)r;
        const double *w=table+(long long)kinds[j]*count;
        double b=r-z;
        val+=w[z]+b*(w[z+1]-w[z]);
    }
    out[t]=val;
}
""",
    "sample",
)


def radial_potential(mol, aux, seed, fit, targets, st, keep):
    """Recover the short-range potential lost in the atomic MINAO fit."""
    _, d, a = tables(aux)
    # Equal total charge makes the difference rapidly decaying for every atom.
    step = 0.0005
    r = np.arange(32003) * step
    r[0] = 1.0e-14
    coeff = seed.coefficients.sum(0).get()
    offsets = np.cumsum(np.r_[0, (seed.degree + 1) * (seed.degree + 2) // 2])
    counts = np.r_[0, np.cumsum(np.bincount(seed.atom, minlength=aux.natm))]
    table = {}
    kinds = []
    for j, (s, (i, k, p, q)) in enumerate(zip(mol.elements, aux.aoslice_by_atom())):
        if s not in table:
            mask = d[i:k] == 0
            exp = a[i:k][mask]
            norm = gto.gto_norm(0, exp) / np.sqrt(4 * np.pi)
            charge = fit[p:q][np.repeat(mask, 2 * d[i:k] + 1)] * norm * (np.pi / exp) ** 1.5
            val = -charge @ erf(np.sqrt(exp[:, None]) * r) / r
            for t in range(counts[j], counts[j + 1]):
                b = seed.alpha[t]
                z = coeff[offsets[t]] * (np.pi / b) ** 1.5
                y = erf(np.sqrt(b) * r) / r
                if seed.degree[t] == 2:
                    # Radial p*p trace is the negative exponent derivative.
                    y = 1.5 / b * y - np.exp(-b * r * r) / np.sqrt(np.pi * b)
                val += z * y
            table[s] = (len(table), val)
        kinds.append(table[s][0])
    field = cp.empty(len(targets) - mol.natm)
    _adjust(
        ((len(field) + 127) // 128,),
        (128,),
        (
            targets,
            targets[-mol.natm :],
            st.ids,
            st.start,
            st.labels,
            cp.asarray(kinds, dtype=cp.int32),
            cp.asarray(np.stack([t[1] for t in table.values()])),
            field,
            np.int32(len(field)),
            np.int32(len(r)),
            np.float64(step),
        ),
    )
    return field[keep]


def seed_correction(fields, rho):
    sample = fields.radial
    fit = fields.screened.density(cp.asarray(fields.seed)[None, :])[0, 0]
    # Half the bilinear pairing of raw+fit with the potential of raw-fit.
    de = 0.5 * cp.dot(fields.weights * sample, fit + rho[:, 0].sum(0))
    return sample, de
