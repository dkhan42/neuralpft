"""Sparse product and its adjoint. Explicit double backward, no dense matrix gradient."""

import torch


class Sparse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, rows, cols, nrows, x):
        ctx.save_for_backward(weights, rows, cols, x)
        a = torch.sparse_coo_tensor(torch.stack((rows, cols)), weights, (nrows, len(x)))
        return torch.sparse.mm(a, x)

    @staticmethod
    def backward(ctx, grad):
        w, i, j, x = ctx.saved_tensors
        dw = Dot.apply(grad, x, i, j) if ctx.needs_input_grad[0] else None
        dx = Sparse.apply(w, j, i, len(x), grad) if ctx.needs_input_grad[4] else None
        return dw, None, None, None, dx


class Dot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, v, i, j):
        ctx.save_for_backward(u, v, i, j)
        return torch.cat([(u[a] * v[b]).sum(-1) for a, b in zip(i.split(32768), j.split(32768))])

    @staticmethod
    def backward(ctx, grad):
        u, v, i, j = ctx.saved_tensors
        du = Sparse.apply(grad, i, j, len(u), v) if ctx.needs_input_grad[0] else None
        dv = Sparse.apply(grad, j, i, len(v), u) if ctx.needs_input_grad[1] else None
        return du, dv, None, None


def csr_pair(phi, cols, ncols, rows):
    """Build both static directions once for repeated inference at fixed geometry."""
    values = phi.reshape(-1)
    nrows = len(phi)
    if max(len(rows), nrows, ncols) >= 2**31:
        raise OverflowError("Use the 64-bit COO path for this grid.")
    # Stable order keeps each transposed CSR row sorted by atom index.
    order = cols.argsort(stable=True)
    # The per-atom grid stencil is already in increasing compressed node order.
    ptr1 = torch.arange(nrows + 1, device=rows.device, dtype=torch.int32) * phi.shape[1]
    ptr2 = torch.cat((cols.new_zeros(1), cols.bincount(minlength=ncols).cumsum(0))).int()
    return (
        torch.sparse_csr_tensor(ptr1, cols.int(), values, size=(nrows, ncols)),
        torch.sparse_csr_tensor(ptr2, rows[order].int(), values[order], size=(ncols, nrows)),
    )


class FixedGram(torch.autograd.Function):
    """Self-adjoint map at fixed nuclei. Never applied to live nuclear coordinates."""

    @staticmethod
    def forward(ctx, x, a, at):
        ctx.save_for_backward(a, at)
        return torch.sparse.mm(a, torch.sparse.mm(at, x))

    @staticmethod
    def backward(ctx, grad):
        return FixedGram.apply(grad.contiguous(), *ctx.saved_tensors), None, None
