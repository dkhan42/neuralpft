"""Atom-centred quadrature with a spatially local, smoothly windowed Becke partition."""

import cupy as cp
import numpy as np
from gpu4pyscf.dft.gen_grid import Grids
from pyscf import gto

from .atomic import neighbors


# A complete candidate list is shared by all points in a cube. The window
# depends on the individual point, so changing the cell assignment is harmless.
class Stencil:
    def __init__(self, centers, points, radius, width=5.0):
        cells = cp.floor(points / width).astype(cp.int64)
        low = cells.min(axis=0)
        cells -= low
        shape = cells.max(axis=0) + 1
        key = (cells[:, 0] * shape[1] + cells[:, 1]) * shape[2] + cells[:, 2]
        unique, labels = cp.unique(key, return_inverse=True)
        ix = cp.stack(
            (unique // shape[2] // shape[1], unique // shape[2] % shape[1], unique % shape[2]), axis=1
        )
        centers_of_cells = ((ix + low + 0.5) * width).get()
        lists = list(neighbors(centers, centers_of_cells, radius + np.sqrt(3.0) * width / 2))
        self.labels = labels.ravel().astype(cp.int32)
        self.start = cp.asarray(np.cumsum([0] + [len(v) for v in lists]), dtype=cp.int32)
        self.ids = cp.asarray(np.concatenate(lists))
        self.max_neighbors = max(map(len, lists))


# Original three Becke polynomial iterations with Treutler radius adjustment.
# Each candidate's contribution as both competitor and owner dies off at R.
# Denominator regularization only affects otherwise empty vacuum.
_partition = cp.RawKernel(
    r"""
__device__ inline double dist(double3 a, double3 b) {
    double x=a.x-b.x, y=a.y-b.y, z=a.z-b.z;
    return sqrt(x*x+y*y+z*z);
}
__device__ inline double taper(double x, double rc, double w) {
    double t=fmin(1.,fmax(0.,(rc-x)*w));
    return t*t*t*(10.+t*(-15.+6.*t));
}
extern "C" __global__ void partition(const double3 *p, const int *owner,
        const double3 *a, const double2 *radii, const int *label, const int *offset,
        const int *ids, double *weight, int n, double rc, double width) {
    int t = blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=n) return;
    double3 g = p[t];
    int o=owner[t], b=offset[label[t]], end=offset[label[t]+1];
    if (dist(g,a[o])>=rc) {weight[t]=0.;return;}
    // Cache frequently reused distances. Overflow candidates are still
    // included, so this optimization places no cap on coordination.
    double cache[64];
    for (int k=b; k<min(b+64,end); k++) cache[k-b]=dist(g,a[ids[k]]);
    double own=0., sum=0., cover=0.;
    for (int ii=b; ii<end; ii++) {
        int i=ids[ii];
        double ri=ii-b<64 ? cache[ii-b] : dist(g,a[i]);
        if (ri>=rc) continue;
        double v=taper(ri,rc,width);
        cover += v;
        for (int jj=b; jj<end; jj++) {
            int j=ids[jj];
            if (i==j) continue;
            double rj=jj-b<64 ? cache[jj-b] : dist(g,a[j]);
            if (rj>=rc) continue;
            double x=a[i].x-a[j].x,y=a[i].y-a[j].y,z=a[i].z-a[j].z;
            double mu=(ri-rj)*rsqrt(x*x+y*y+z*z);
            double adjust=fmin(.5,fmax(-.5,.25*(radii[j].x*radii[i].y-radii[i].x*radii[j].y)));
            mu += adjust*(1.-mu*mu);
            #pragma unroll
            for (int it=0;it<3;it++) mu *= .5*(3.-mu*mu);
            v *= 1.-.5*taper(rj,rc,width)*(1.+mu);
            if (v<1.e-25) break;
        }
        sum += v;
        if (i==o) own=v;
    }
    weight[t] *= (own/fmax(1.e-90,sum))*taper(1.-cover,1.,1.);
}
""",
    "partition",
)


def quadrature(mol, level=3, radius=17.0, width=4.0, near=16.0):
    if not 0 < width < radius:
        raise ValueError("Invalid Becke taper")
    grids = Grids(mol)
    grids.level = level
    tab = grids.gen_atomic_grids(mol)
    centers = mol.atom_coords()
    a = cp.asarray(centers, order="C")
    radii = cp.asarray(np.sqrt(grids.atomic_radii[[gto.charge(s) for s in mol.elements]]))
    radii = cp.ascontiguousarray(cp.stack((radii, 1.0 / radii), axis=1))
    # No molecular grid builder, no all-pairs radius table or greedy sorting.
    names = mol.elements
    counts = np.array([len(tab[s][1]) for s in names])
    owner = cp.asarray(np.repeat(np.arange(mol.natm, dtype=np.int32), counts))
    points = cp.ascontiguousarray(cp.concatenate([tab[s][0] for s in names]) + a[owner])
    w = cp.concatenate([tab[s][1] for s in names])
    targets = cp.concatenate([points, a])
    st = Stencil(centers, targets, max(radius, near))
    _partition(
        ((len(w) + 127) // 128,),
        (128,),
        (
            points,
            owner,
            a,
            radii,
            st.labels,
            st.start,
            st.ids,
            w,
            np.int32(len(w)),
            np.float64(radius),
            np.float64(1.0 / width),
        ),
    )
    return targets, w, st


def integration_grid(mol, level):
    """Apply the SCF weight taper, also used on each displaced XC grid."""
    targets, weights, stencil = quadrature(mol, level)
    keep = cp.flatnonzero(cp.abs(weights) > 1.0e-14)
    w = weights[keep]
    t = cp.clip((cp.abs(w) - 1.0e-14) / 9.0e-14, 0.0, 1.0)
    return targets, w * t**3 * (10.0 + t * (-15.0 + 6.0 * t)), stencil, keep
