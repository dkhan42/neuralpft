"""Symmetric atom-block sparse two-centre operator with no molecular pair optimizer."""

from concurrent.futures import ThreadPoolExecutor

import cupy as cp
import numpy as np

from .atomic import neighbors
from .integrals import pair

_matvec = cp.RawKernel(
    r"""
extern "C" __global__ void apply_blocks(const int *meta,const int *tasks,const double *values,
       const double *x,double *out) {
    const int* m=meta+6*tasks[blockIdx.x];
    int i=m[0],j=m[1],ni=m[2],nj=m[3];
    int r=(blockIdx.x-m[4])*8+threadIdx.x/32;
    int k=threadIdx.x%32;
    if(r>=ni+((i==j)?0:nj))return;
    const double *a=values+m[5];
    double s=0.;
    if(r<ni) {
        for(int c=k;c<nj;c+=32) s+=a[r*nj+c]*x[j+c];
    } else {
        r-=ni;
        for(int c=k;c<ni;c+=32) s+=a[c*nj+r]*x[i+c];
        i=j;
    }
    for(int d=16;d;d>>=1) s+=__shfl_down_sync(0xffffffff,s,d);
    if(k==0) atomicAdd(out+i+r,s);
}
""",
    "apply_blocks",
)


class Blocks:
    def __init__(self, aux, omega, rc, threads=1, batch=4):
        xyz = aux.atom_coords()
        loc = aux.ao_loc_nr()
        slices = aux.aoslice_by_atom(ao_loc=loc)
        # Merge consecutive nearby centres to reduce the number of libcint calls.
        first = [0]
        for i in range(1, len(xyz)):
            d = xyz[i] - xyz[first[-1]]
            if i - first[-1] >= batch or d @ d > 6.5**2:
                first.append(i)
        chunks = list(zip(first, first[1:] + [len(xyz)]))
        ids = np.repeat(np.arange(len(first)), np.diff(first + [len(xyz)]))
        pairs = set()
        for i, adj in enumerate(neighbors(xyz, xyz, rc)):
            pairs.update((ids[i], k) for k in ids[adj] if k >= ids[i])

        def item(p):
            a, b = chunks[p[0]]
            c, d = chunks[p[1]]
            return slices[a, 0], slices[b - 1, 1], slices[c, 0], slices[d - 1, 1]

        spans = np.asarray(list(map(item, sorted(pairs))))
        a, b, c, d = loc[spans].T.astype(np.int64)
        ni, nj = b - a, d - c
        sizes = ni * nj
        nt = (ni + nj * (a != c) + 7) // 8
        offsets = sizes.cumsum() - sizes
        self.nnz = int(sizes.sum())
        if self.nnz > 2**31 - 1:
            raise OverflowError("block offsets exceed 32 bits")
        self.count = len(spans)
        data = np.empty(self.nnz, dtype=np.float64)
        with aux.with_short_range_coulomb(omega):

            def fill(k):
                i, j, p, q = spans[k]
                pair(aux, "int2c2e_sph", loc, p, q, i, j, out=data[offsets[k] : offsets[k] + sizes[k]])

            order = np.argsort(-sizes)
            if threads == 1:
                for k in order:
                    fill(k)
            else:
                with ThreadPoolExecutor(max_workers=threads) as pool:
                    list(pool.map(fill, order))
        self.meta = cp.asarray(np.column_stack((a, c, ni, nj, nt.cumsum() - nt, offsets)), dtype=cp.int32)
        self.tasks = cp.asarray(np.repeat(np.arange(self.count, dtype=np.int32), nt))
        self.data = cp.asarray(data)

    def __matmul__(self, x):
        out = cp.zeros_like(x)
        _matvec((len(self.tasks),), (256,), (self.meta, self.tasks, self.data, x, out))
        return out
