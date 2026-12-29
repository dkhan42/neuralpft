"""Free-space Ewald split for spin-summed auxiliary Gaussian densities."""

import cupy as cp
import numpy as np
import torch

from npft.scf.cuda_fields import _deposit_shells
from npft.scf.grid import _grid, convolve

from .blocks import Blocks
from .electrostatics import spectrum
from .source import cartesian, tables

_gather = cp.RawKernel(
    r"""
extern "C" __global__ void gather(
    const int* tasks, const int* offsets,const int* metadata, double* result,
    const double* px, const double* py, const double* pz, const double* v,
    int ny, int nz, int sx, int sy, int sz, int powers) {
    int box = tasks[blockIdx.x];
    const int* m = metadata + box * 9;
    int lane = (blockIdx.x - offsets[box]) * blockDim.x + threadIdx.x;
    int y = lane / m[6], z = lane % m[6];
    int degree = m[7], c = m[8];
    double acc[5]={0.,0.,0.,0.,0.};
    if (y < m[5]) {
        int yz=(y+m[2])*nz+z+m[3];
        for(int x=0;x<m[4];++x){
            double pot=v[(long long)(x+m[1])*ny*nz+yz];
            #pragma unroll
            for (int i=0;i<=4;i++) if(i<=degree) acc[i]+=pot*px[(box*powers+i)*sx+x];
        }
    }
    for(int i=degree;i>=0;--i) for(int j=degree-i;j>=0;--j){
        int k=degree-i-j;
        double u=y<m[5]?acc[i]*py[(box*powers+j)*sy+y]*pz[(box*powers+k)*sz+z]:0.;
        for(int d=16;d;d>>=1) u+=__shfl_down_sync(0xffffffff,u,d);
        if ((threadIdx.x&31)==0) atomicAdd(result+c,u);
        c++;
    }
}
""",
    "gather",
)


class Mesh:
    def __init__(self, aux, h, padding, omega, cut, transform):
        grid = _grid(aux.atom_coords(), h, padding)
        self.grid = grid
        self.h = h
        atom, degree, a = tables(aux)
        if degree.max() > 4:
            raise ValueError("through g only")
        centers = aux.atom_coords()[atom]
        # Convolve each side by a normalized Gaussian with variance 1/(4 omega^2).
        b = a / (1 + a / (2 * omega**2))
        self.scales = cp.asarray(np.repeat((b / a) ** (degree + 1.5), 2 * degree + 1))
        self.transform = transform
        self.t = transform.T.tocsr()
        self.green, self.shape = spectrum(grid.shape, h, 3 * h, True)
        axes = [o + h * np.arange(n) for o, n in zip(grid.origin_bohr, grid.shape)]
        radius = np.sqrt(cut / b)
        lo = np.column_stack([np.searchsorted(axis, c - radius) for axis, c in zip(axes, centers.T)])
        hi = np.column_stack([np.searchsorted(axis, c + radius) for axis, c in zip(axes, centers.T)])
        spans = hi - lo
        sizes = (degree + 1) * (degree + 2) // 2
        tiles = (spans.prod(axis=1) + 255) // 256
        self.tasks = cp.asarray(np.repeat(np.arange(len(b), dtype=np.int32), tiles))
        self.metadata = cp.asarray(
            np.column_stack((tiles.cumsum() - tiles, lo, spans, degree, sizes.cumsum() - sizes)),
            dtype=cp.int32,
        )
        nt = (spans[:, 1:].prod(axis=1) + 127) // 128
        self.gather_tasks = cp.asarray(np.repeat(np.arange(len(b), dtype=np.int32), nt))
        self.start = cp.asarray(nt.cumsum() - nt, dtype=cp.int32)
        strides = spans.max(axis=0)
        powers = int(degree.max()) + 1
        self.args = tuple(map(np.int32, (*grid.shape[1:], *strides, powers)))
        self.axes = []
        for dim, axis in enumerate(axes):
            idx = cp.asarray(lo[:, dim, None]) + cp.arange(strides[dim])
            u = cp.asarray(axis)[cp.minimum(idx, len(axis) - 1)] - cp.asarray(centers[:, dim, None])
            arr = cp.exp(-cp.asarray(b)[:, None] * u * u)
            self.axes.append(cp.stack([arr * u**k for k in range(powers)], axis=1))

    def apply(self, x):
        d = cp.zeros(self.grid.shape)
        c = self.transform @ (x * self.scales)
        _deposit_shells((len(self.tasks),), (256,), (self.tasks, self.metadata, c, *self.axes, d, *self.args))
        v = cp.from_dlpack(convolve(torch.from_dlpack(d), self.green, self.shape))
        out = cp.zeros_like(c)
        _gather(
            (len(self.gather_tasks),),
            (128,),
            (self.gather_tasks, self.start, self.metadata, out, *self.axes, v, *self.args),
        )
        return (self.t @ out) * (self.h**3 * self.scales)


class Ewald:
    def __init__(
        self,
        aux,
        transform=None,
        h=0.90,
        omega=0.42,
        pad=15.0,
        cut=30.0,
        rc=22.0,
        threads=4,
        batch=4,
    ):
        if min(h, omega, pad, cut, rc, batch) <= 0 or threads < 1:
            raise ValueError("Expected positive mesh, split, padding, cutoffs and thread count")
        self.size = aux.nao
        self.short = Blocks(aux, omega, rc, threads, batch)
        self.pairs = self.short.count
        self.mesh = Mesh(aux, h, pad, omega, cut, cartesian(aux) if transform is None else transform)

    def __call__(self, d):
        if not d.is_cuda or d.dtype != torch.float64 or d.shape != (self.size,):
            raise ValueError("Expected one spin-summed FP64 CUDA vector")
        x = cp.from_dlpack(d.contiguous())
        v = torch.from_dlpack(self.short @ x + self.mesh.apply(x))
        return v, 0.5 * (d @ v)
