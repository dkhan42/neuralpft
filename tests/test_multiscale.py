"""Multiscale equivalence, nonlocal response and derivatives without external checkpoints."""

import pytest
import torch

from npft.ksformer import KSFormer
from npft.ksformer._sparse import Sparse
from npft.ksformer.multiscale import PooledEdges, multiscale_edges


def _model(**options):
    torch.manual_seed(13)
    args = dict(
        lmax=2,
        mmax=1,
        width=8,
        depth=2,
        heads=2,
        attention="multiscale",
        radial_range=32.0,
        distance_bias=True,
        delta_learning=True,
        occupation_conditioning="repeated",
    )
    model = KSFormer(2, **(args | options)).double()
    with torch.no_grad():
        # The SAD residual head is zero at initialization. Exercise the real messages.
        model.readout[-1].weight.normal_()
        model.sad_baseline.neutral_spin_counts[1] = 0.5
    return model


@pytest.mark.parametrize("packed", [True, False])
def test_exact_energy_density_forces_and_sobolev_update(packed):
    dense = _model(attention="global", radial_range=32.0)
    new = _model()
    new.load_state_dict(dense.state_dict())
    x = torch.tensor([[0.0, 0, 0], [32.0, 0, 0], [80.0, 0, 0], [81.0, 1, 1]], dtype=torch.double)
    potential = torch.randn(4, 9, 2, dtype=x.dtype)
    grouping = dict(atom_counts=(2, 2)) if packed else dict(batch=torch.tensor([0, 0, 1, 1]))

    def run(model):
        p = x.clone().requires_grad_()
        v = potential.clone().requires_grad_()
        e = model(p, torch.ones(4, dtype=torch.long), v, x.new_ones(2), **grouping)
        dr, density = torch.autograd.grad(e.sum(), (p, v), create_graph=True)
        (e.square().sum() + dr.square().sum() + density.square().sum()).backward()
        return [e, dr, density] + [w.grad for w in model.parameters() if w.grad is not None]

    for a, b in zip(run(new), run(dense), strict=True):
        assert torch.equal(a, b)


def test_sparse_adjoint():
    i, j = torch.tensor([0, 1, 1, 2]), torch.tensor([2, 2, 0, 1])
    args = (
        torch.randn(4, dtype=torch.double, requires_grad=True),
        torch.randn(3, 3, dtype=torch.double, requires_grad=True),
    )

    def fn(weights, x):
        return Sparse.apply(weights, i, j, 3, x)

    assert torch.autograd.gradcheck(fn, args)
    assert torch.autograd.gradgradcheck(fn, args)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    ],
)
def test_far_kernel_against_explicit_pair_sum(device):
    p = torch.tensor(
        [[0.0, 0, 0], [29, 1, 1], [35, 0, 1], [41, 0, 0], [75, 0, 1]], dtype=torch.double, device=device
    )
    batch = torch.zeros(len(p), dtype=torch.long, device=device)
    r = torch.cdist(p, p)
    t = ((r - 32) / 8).clamp(0, 1)
    expected = (
        t**3
        * (10 - 15 * t + 6 * t**2)
        * sum(15 / 16 ** (k + 1) * (-(r / (8 * 2**k)).square()).exp() for k in range(16))
    )
    # Check the fixed-geometry path and the differentiable stencil path.
    for moving in (False, True):
        with torch.sparse.check_sparse_tensor_invariants():
            graph = multiscale_edges(p.requires_grad_(moving), batch, 32.0, 40.0)
        assert isinstance(graph, PooledEdges)
        f = torch.eye(len(p), device=device, dtype=p.dtype, requires_grad=True)
        y = graph.kernel(f)
        torch.testing.assert_close(y, expected, atol=5e-9, rtol=0)
        (grad,) = torch.autograd.grad(y.square().sum(), f, create_graph=True)
        (second,) = torch.autograd.grad(grad.sum(), f)
        torch.testing.assert_close(second, 2 * expected.T @ expected @ torch.ones_like(f), atol=1e-10, rtol=0)


def test_extended_graph_does_not_enumerate_all_pairs(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Large graphs must use the cell list")

    monkeypatch.setattr(torch, "triu_indices", forbidden)
    p = torch.zeros(65, 3, dtype=torch.double)
    p[:, 0] = torch.arange(65) * 12.0
    graph = multiscale_edges(p, torch.zeros(len(p), dtype=torch.long), 32.0, 40.0)
    assert isinstance(graph, PooledEdges)
    assert len(graph.edges.source) <= 8 * len(p)
    assert graph.targets.unique().numel() == len(p)


def test_packed_graph_isolation_and_cache():
    model = _model().eval()
    p = torch.tensor([[0.0, 0, 0], [3.0, 1, 0], [0.0, 0, 0], [58.0, 1, 1]], dtype=torch.double)
    z = torch.ones(len(p), dtype=torch.long)
    v = torch.randn(len(p), 9, 2, dtype=p.dtype, requires_grad=True)

    def energy():
        return model(p, z, v, p.new_ones(2), atom_counts=(2, 2))

    single = [model(p[s], z[s], v[s], p.new_ones(1)) for s in (slice(2), slice(2, 4))]
    a = energy()
    torch.testing.assert_close(a, torch.cat(single), atol=1e-11, rtol=0)
    (grad,) = torch.autograd.grad(a[0], v)
    assert grad[2:].count_nonzero() == 0
    cache = model._geometry_cache
    assert isinstance(cache[-1][0], PooledEdges)
    v = v.detach().neg().requires_grad_()
    b = energy()
    assert model._geometry_cache is cache and not torch.equal(a, b)
    p[3, 0] += 1.0
    c = energy()
    assert model._geometry_cache is not cache and (c[1] != b[1])
    p.requires_grad_()
    (dr,) = torch.autograd.grad(energy().sum(), p)
    assert model._geometry_cache is None and dr[3].norm() > 0


def test_cached_indices_do_not_alias_a_reused_batch():
    model = _model().eval()
    p = torch.tensor([[0.0, 0, 0], [60.0, 1, 0], [0.0, 0, 1], [3.0, 1, 1]], dtype=torch.double)
    batch = torch.tensor([0, 0, 1, 1])
    saved = batch.clone()
    graph = model._edge_inputs(p, batch, None)[0]
    batch.fill_(2)
    assert model._edge_inputs(p, saved, None)[0] is graph
    assert torch.equal(graph.kernel.batch, saved)
    model.float()
    assert model._geometry_cache is None


def test_isotropic_limit_and_distant_fragment():
    model = _model().eval()
    f = torch.randn(3, 9, 8, dtype=torch.double)

    def attention(p, features):
        batch = torch.zeros(len(p), dtype=torch.long)
        graph, radial, rotations = model._edge_inputs(p, batch, None)
        return model.blocks[0].attention(features, graph, radial, rotations), graph

    p = torch.tensor([[0.0, 0, 0], [60.0, 0, 0], [-60.0, 0, 0]], dtype=f.dtype, requires_grad=True)
    y, graph = attention(p, f)
    assert graph.isotropic == 1
    (dr,) = torch.autograd.grad(y.sum(), p, create_graph=True)
    (d2,) = torch.autograd.grad(dr[0, 0], p)
    assert dr.isfinite().all() and d2.isfinite().all()

    # Hold the atom features fixed to isolate the attention from spin-count conditioning.
    isolated, _ = attention(p[:2], f[:2])
    far = p.detach().clone()
    far[2, 0] = -40000.0
    combined, _ = attention(far, f)
    assert (y[:2] - isolated).abs().max() > 1e-7
    torch.testing.assert_close(combined[:2], isolated, atol=1e-9, rtol=0)


@pytest.mark.parametrize("distance", [32.0, 36.0, 40.0, 58.0])
def test_switch_and_far_field_derivatives(distance):
    model = _model()
    z = torch.ones(2, dtype=torch.long)
    v = torch.randn(2, 9, 2, dtype=torch.double, requires_grad=True)

    def values(r, second=False):
        x = v.new_tensor(r, requires_grad=True)
        p = torch.stack((v.new_zeros(3), torch.stack((x, x * 0, x * 0))))
        energy = model(p, z, v, v.new_ones(1)).sum()
        dr, density = torch.autograd.grad(energy, (x, v), create_graph=second)
        if second:
            (d2,) = torch.autograd.grad(dr, x, retain_graph=True)
            (mixed,) = torch.autograd.grad(density.sum(), x)
            return torch.stack((dr, d2, mixed)).detach()
        return torch.stack((energy, dr, density.sum())).detach()

    h = 1e-4
    finite = (values(distance + h) - values(distance - h)) / (2 * h)
    torch.testing.assert_close(values(distance, True), finite, rtol=5e-5, atol=2e-6)


def test_extended_geometry_symmetries_and_far_sobolev_training():
    from e3nn import o3

    model = _model()
    p = torch.tensor([[0.0, 0, 0], [2.0, -2, 1], [36.0, 1, 1], [55.0, -1, 2]], dtype=torch.double)
    z = torch.ones(4, dtype=torch.long)
    v = torch.randn(4, 9, 2, dtype=p.dtype, requires_grad=True)
    n = p.new_tensor([2.0])
    energy = model(p, z, v, n)
    rotation = o3.angles_to_matrix(*p.new_tensor([0.2, -0.4, 0.7]))
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(p.dtype)
        rep = o3.Irreps.spherical_harmonics(model.lmax).D_from_matrix(rotation)
    finally:
        torch.set_default_dtype(dtype)
    transformed = model((p @ rotation.T + 5).flip(0), z.flip(0), (rep @ v).flip(0), n)
    # The finite Gaussian quadrature approximates continuous rigid motions.
    torch.testing.assert_close(transformed, energy, atol=1e-8, rtol=0)
    (density,) = torch.autograd.grad(energy.sum(), v, create_graph=True)
    density.square().sum().backward()
    gradient = model.blocks[0].attention.logits.weight.grad
    assert gradient.isfinite().all() and gradient.norm() > 0
