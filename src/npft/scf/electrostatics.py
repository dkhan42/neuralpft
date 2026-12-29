"""Free-space particle mesh for ions and compact Ewald-split grid Hartree."""

import cupy as cp
import numpy as np
import torch
from scipy.fft import next_fast_len

from npft.scf.grid import convolve

# Sample the analytic smooth potential at signed voxel displacements, including
# its finite value at zero. Zero extension by 2*n-1 is enough on EACH axis.
_smooth = cp.ElementwiseKernel(
    "int32 nx, int32 ny, int32 nz, float64 h, float64 sigma, float64 volume",
    "float64 kernel",
    r"""
    long long ix=i/(ny*nz), iy=i/nz%ny, iz=i%nz;
    double dx=h*min(ix,(long long)nx-ix);
    double dy=h*min(iy,(long long)ny-iy);
    double dz=h*min(iz,(long long)nz-iz);
    double r=sqrt(dx*dx+dy*dy+dz*dz);
    kernel=volume*(r>0. ? erf(r/(sqrt(2.)*sigma))/r : sqrt(2./3.14159265358979323846)/sigma);
    """,
    "smooth_green",
)
_short = cp.ElementwiseKernel(
    "int32 nx, int32 ny, int32 nz, float64 h, float64 sigma, float64 low",
    "float64 full",
    r"""
    int nh=nz/2+1;
    long long ix=i/(ny*nh), iy=i/nh%ny, iz=i%nh;
    double kx=(2.*3.14159265358979323846/h)*min(ix,(long long)nx-ix)/nx;
    double ky=(2.*3.14159265358979323846/h)*min(iy,(long long)ny-iy)/ny;
    double kz=(2.*3.14159265358979323846/h)*iz/nz;
    double k2=kx*kx+ky*ky+kz*kz;
    full=low+(k2>0. ? -4.*3.14159265358979323846*expm1(-.5*sigma*sigma*k2)/k2 : 2.*3.14159265358979323846*sigma*sigma);
    """,
    "ewald_short",
)


def spectrum(shape, h, sigma, electrons):
    """No spherical-cutoff workspace. Real even kernel, FP64 setup."""
    fft = tuple(next_fast_len(2 * n - 1, real=True) for n in shape)
    buf = torch.empty(fft, device="cuda", dtype=torch.float64)
    _smooth(*fft, h, sigma, h**3 if electrons else 1.0, cp.from_dlpack(buf))
    spec = torch.fft.rfftn(buf).real.contiguous()
    del buf
    if electrons:
        s = cp.from_dlpack(spec)
        _short(*fft, h, sigma, s, s)
    return spec, fft


# Tensor Lagrange interpolation. The same stencil scatters ionic charges and
# gathers the smooth field, including the potential at the ions themselves.
_mesh = cp.RawKernel(
    r"""
#define P 12
__device__ inline int lagrange(double u, double *a) {
    int start=(int)floor(u)-(P/2-1);
    double x=u-start;
    #pragma unroll
    for(int i=0;i<P;i++) {
        double w=1.;
        #pragma unroll
        for(int j=0;j<P;j++) if(i!=j) w *= (x-j)/(i-j);
        a[i]=w;
    }
    return start;
}
extern "C" __global__ void mesh(const double3 *points, const double *origin, double h,
                   double *grid, int ny, int nz, double *v, int n, int scatter) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    double3 p=points[t];
    double a[P],b[P],c[P];
    int x=lagrange((p.x-origin[0])/h,a);
    int y=lagrange((p.y-origin[1])/h,b);
    int z=lagrange((p.z-origin[2])/h,c);
    double val=0.;
    for(int i=0;i<P;i++) {
        double plane=0.;
        for(int j=0;j<P;j++) {
            double line=0.;
            long long start=(((long long)x+i)*ny+y+j)*nz+z;
            #pragma unroll
            for(int k=0;k<P;k++) {
                if(scatter) atomicAdd(grid+start+k,v[t]*a[i]*b[j]*c[k]);
                else line += c[k]*grid[start+k];
            }
            plane += line*b[j];
        }
        val += plane*a[i];
    }
    if(!scatter) v[t]=val;
}
""",
    "mesh",
)

# Long range is erf(r/(sqrt(2)*sigma))/r. At quadrature points add
# the difference between GTH and the negative smooth potential,
# retaining all Gaussian corrections. At ions omit the smooth self interaction.
_correction = cp.RawKernel(
    r"""
__device__ inline double soft(double r, double s) {
    return r==0. ? sqrt(2./3.14159265358979323846)/s : erf(r/(sqrt(2.)*s))/r;
}
extern "C" __global__ void correct(const double3 *p, const double *param, double *result,
                   const int *labels, const int *starts, const int *ids,
                   double sigma, double rc, int nq, int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    double3 g=p[t];
    bool ion=t>=nq;
    double v=ion ? result[t]-param[6*(t-nq)]*soft(0.,sigma) : -result[t];
    int label=labels[t];
    for(int k=starts[label];k<starts[label+1];k++) {
        int j=ids[k];
        if(t==nq+j) continue;
        double3 a=p[nq+j];
        double x=g.x-a.x,y=g.y-a.y,z=g.z-a.z;
        double r2=x*x+y*y+z*z;
        if(r2>rc*rc) continue;
        double r=sqrt(r2);
        const double *b=param+6*j;
        if(ion) v+=b[0]*erfc(r/(sqrt(2.)*sigma))/r;
        else {
            double u=r2/(b[1]*b[1]);
            v+=b[0]*(soft(r,sigma)-soft(r,b[1]))+exp(-.5*u)*(b[2]+u*(b[3]+u*(b[4]+u*b[5])));
        }
    }
    result[t]=v;
}
""",
    "correct",
)


def ionic(mol, targets, st, sigma=2.0, step=0.38):
    """Use a separate coarser mesh for smooth electrostatics, in Bohr."""
    sigma, step = float(sigma), float(step)
    q = cp.asarray(mol.atom_charges(), dtype=cp.float64)
    n = mol.natm
    table = np.zeros((n, 6))
    table[:, 0] = mol.atom_charges()
    for i, s in enumerate(mol.elements):
        _, r, _, coeff, *_ = mol._pseudo[s]
        if r > sigma or len(coeff) > 4:
            raise ValueError("GTH beyond local correction support")
        table[i, 1] = r
        table[i, 2 : 2 + len(coeff)] = coeff
    origin = targets.min(axis=0) - 7 * step
    shape = tuple(map(int, cp.ceil((targets.max(axis=0) - origin) / step).get() + 8))
    charge = torch.zeros(shape, dtype=torch.float64, device="cuda")
    ny, nz = map(np.int32, shape[1:])
    _mesh(
        ((n + 63) // 64,),
        (64,),
        (targets[-n:], origin, step, cp.from_dlpack(charge), ny, nz, q, np.int32(n), np.int32(1)),
    )
    green, fft = spectrum(shape, step, sigma, False)
    potential = convolve(charge, green, fft)
    out = cp.empty(len(targets))
    blocks = ((len(out) + 63) // 64,)
    _mesh(
        blocks,
        (64,),
        (
            targets,
            origin,
            step,
            cp.from_dlpack(potential),
            ny,
            nz,
            out,
            np.int32(len(out)),
            np.int32(0),
        ),
    )
    _correction(
        blocks,
        (64,),
        (
            targets,
            cp.asarray(table),
            out,
            st.labels,
            st.start,
            st.ids,
            sigma,
            8.0 * sigma,
            np.int32(len(out) - n),
            np.int32(len(out)),
        ),
    )
    return out[:-n], torch.from_dlpack(0.5 * cp.dot(q, out[-n:])), fft
