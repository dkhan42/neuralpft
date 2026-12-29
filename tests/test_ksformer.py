import pytest
import torch
from e3nn import o3

from npft.ksformer import KSFormer, graph
from npft.ksformer.equiformer.so2 import SO2Convolution
from npft.ksformer.graph import molecular_edges


@pytest.fixture(params=[None, 2])
def example(request):
    mmax = request.param
    with torch.random.fork_rng():
        torch.manual_seed(9)
        model = KSFormer(radial_features=2, lmax=3, mmax=mmax, width=12, heads=3, depth=2).double()
        positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74], [1.2, 0.2, 1.1]], dtype=torch.float64)
        atomic_numbers = torch.tensor([1, 1, 8])
        coefficients = torch.randn(3, 16, 2, dtype=torch.float64)
    return model, positions, atomic_numbers, coefficients


def test_so2_convolution_restores_the_full_angular_layout():
    layer = SO2Convolution(lmax=5, in_channels=2, out_channels=3, mmax=2)
    full = torch.randn(2, 36, 2)
    omitted = [
        degree * (degree + 1) + order
        for degree in range(6)
        for order in range(-degree, degree + 1)
        if abs(order) > 2
    ]
    changed = full.clone()
    changed[:, omitted] = 20
    output = layer(full)
    torch.testing.assert_close(layer(full[:, layer.pack], packed=True), output[:, layer.pack])
    assert output.shape == (2, 36, 3)
    torch.testing.assert_close(output, layer(changed))
    torch.testing.assert_close(output[:, omitted], torch.zeros_like(output[:, omitted]))


@pytest.mark.parametrize("attention", ["local", "global"])
def test_rotation_translation_and_permutation(example, attention):
    model, positions, atomic_numbers, coefficients = example
    model.attention = attention
    electrons = torch.tensor([5])
    expected = model(positions, atomic_numbers, coefficients, electrons)

    angles = torch.tensor([0.3, -0.7, 1.2], dtype=positions.dtype)
    rotation = o3.angles_to_matrix(*angles)
    # The e3nn rotation generators use the default dtype.
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(positions.dtype)
        representation = o3.Irreps.spherical_harmonics(model.lmax).D_from_matrix(rotation)
    finally:
        torch.set_default_dtype(previous_dtype)
    rotated = model(positions @ rotation.mT, atomic_numbers, representation @ coefficients, electrons)
    torch.testing.assert_close(rotated, expected, atol=1e-9, rtol=1e-9)

    permute = torch.tensor([2, 0, 1])
    translated = positions[permute] + positions.new_tensor([1.0, 2.0, -3.0])
    permuted = model(translated, atomic_numbers[permute], coefficients[permute], electrons)
    torch.testing.assert_close(permuted, expected, atol=1e-12, rtol=1e-12)


def test_batch_isolation_and_empty_spin(example):
    model, positions, atomic_numbers, coefficients = example
    # Keep the atom near the diatomic so the test detects inter-molecule edges.
    positions = positions.requires_grad_()
    coefficients = coefficients.requires_grad_()
    batch = torch.tensor([0, 0, 1])
    output = model(positions, atomic_numbers, coefficients, torch.tensor([1, 3]), batch)
    separate = torch.cat(
        (
            model(positions[:2], atomic_numbers[:2], coefficients[:2], torch.tensor([1])),
            model(positions[2:], atomic_numbers[2:], coefficients[2:], torch.tensor([3])),
        )
    )
    torch.testing.assert_close(output, separate)
    (position_derivative,) = torch.autograd.grad(output[1], positions)
    torch.testing.assert_close(position_derivative, torch.zeros_like(positions))

    output = model(positions, atomic_numbers, coefficients, torch.tensor([1, 0]), batch)
    (coefficient_derivative,) = torch.autograd.grad(output[1], coefficients)
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]))
    torch.testing.assert_close(coefficient_derivative, torch.zeros_like(coefficients))


@pytest.mark.parametrize("attention", ["local"])
def test_geometry_gradient_against_finite_difference(example, attention):
    model, positions, atomic_numbers, coefficients = example
    model.attention = attention
    positions = positions.requires_grad_()
    electrons = torch.tensor([5])
    energy = model(positions, atomic_numbers, coefficients, electrons)
    (gradient,) = torch.autograd.grad(energy.sum(), positions)
    step = positions.new_zeros(positions.shape)
    step[1, 0] = 1e-5
    upper = model(positions + step, atomic_numbers, coefficients, electrons)
    lower = model(positions - step, atomic_numbers, coefficients, electrons)
    finite_difference = ((upper - lower) / (2 * step[1, 0])).squeeze()
    assert gradient[1, 0].abs() > 1e-6
    torch.testing.assert_close(gradient[1, 0], finite_difference, atol=1e-8, rtol=1e-5)


@pytest.mark.parametrize("attention", ["local"])
def test_smooth_cutoff_with_one_neighbor(example, attention):
    model, _, atomic_numbers, coefficients = example
    model.attention = attention
    electrons = torch.tensor([1])

    def energy_and_slope(distance):
        positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, distance]], dtype=torch.float64)
        positions.requires_grad_()
        energy = model(positions, atomic_numbers[:2], coefficients[:2], electrons)
        (derivative,) = torch.autograd.grad(energy.sum(), positions)
        return energy, derivative[1, 2]

    outside, outside_slope = energy_and_slope(model.cutoff + 0.1)
    cutoff, cutoff_slope = energy_and_slope(model.cutoff)
    inside, inside_slope = energy_and_slope(model.cutoff - 1e-3)
    bonded, _ = energy_and_slope(0.74)
    assert (bonded - outside).abs().item() > 1e-5
    torch.testing.assert_close(outside_slope, torch.zeros_like(outside_slope))
    torch.testing.assert_close(cutoff, outside, atol=1e-12, rtol=0)
    torch.testing.assert_close(cutoff_slope, outside_slope, atol=1e-12, rtol=0)
    torch.testing.assert_close(inside, outside, atol=1e-9, rtol=0)
    torch.testing.assert_close(inside_slope, outside_slope, atol=1e-6, rtol=0)


def test_global_attention_keeps_stretched_bonds_and_graph_boundaries():
    local = KSFormer(2, width=4, heads=1, depth=1, cutoff=5.0, radial_range=32.0).double()
    global_model = KSFormer(
        2, width=4, heads=1, depth=1, cutoff=5.0, radial_range=32.0, attention="global"
    ).double()
    global_model.load_state_dict(local.state_dict())
    positions = torch.tensor([[0, 0, 0], [0, 0, 12], [0, 0, 0]], dtype=torch.float64)
    species = torch.tensor([1, 6, 1])
    coefficients = torch.randn(3, 9, 2, generator=torch.Generator().manual_seed(42), dtype=positions.dtype)
    electrons = torch.tensor([3, 1])

    def first_block_inputs(model, coords):
        calls = []
        hook = model.blocks[0].register_forward_pre_hook(lambda _, args: calls.append(args[1:3]))
        try:
            energy = model(coords, species, coefficients, electrons, atom_counts=(2, 1))
        finally:
            hook.remove()
        return energy, *calls[0]

    _, local_edges, _ = first_block_inputs(local, positions)
    energy, edges, _ = first_block_inputs(global_model, positions)
    assert not len(local_edges.source)
    torch.testing.assert_close(edges.source, torch.tensor([0, 1]))
    torch.testing.assert_close(edges.target, torch.tensor([1, 0]))
    torch.testing.assert_close(edges.distance, positions.new_full((2,), 12.0))
    torch.testing.assert_close(edges.cutoff_weight, torch.ones_like(edges.distance))
    separate = torch.cat(
        (
            global_model(positions[:2], species[:2], coefficients[:2], electrons[:1]),
            global_model(positions[2:], species[2:], coefficients[2:], electrons[1:]),
        )
    )
    torch.testing.assert_close(energy, separate)

    positions[1, 2] = 3.0
    _, _, local_radial = first_block_inputs(local, positions)
    _, _, global_radial = first_block_inputs(global_model, positions)
    torch.testing.assert_close(global_radial, local_radial, atol=0, rtol=0)


@pytest.mark.parametrize("attention", ["local", "global"])
def test_distance_bias_preserves_initial_predictions_and_receives_gradients(attention):
    settings = dict(width=8, heads=2, depth=2, radial_distances=8, radial_range=32.0, attention=attention)
    with torch.random.fork_rng():
        torch.manual_seed(31)
        baseline = KSFormer(2, **settings).double()
        torch.manual_seed(31)
        model = KSFormer(2, **settings, distance_bias=True).double()
    baseline_state = baseline.state_dict()
    added_keys = set(model.state_dict()) - set(baseline_state)
    assert added_keys == {f"blocks.{i}.attention.distance_bias" for i in range(2)}
    for name, parameter in baseline_state.items():
        torch.testing.assert_close(model.state_dict()[name], parameter, rtol=0, atol=0)

    distance = 12.0 if attention == "global" else 3.0
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.2, distance], [1.6, 0.2, 0.9]], dtype=torch.float64)
    species = torch.tensor([1, 6, 8])
    coefficients = torch.randn(
        3, 9, 2, generator=torch.Generator().manual_seed(5), dtype=positions.dtype, requires_grad=True
    )
    electrons = torch.tensor([5])
    energy = model(positions, species, coefficients, electrons)
    torch.testing.assert_close(energy, baseline(positions, species, coefficients, electrons), rtol=0, atol=0)

    biases = tuple(block.attention.distance_bias for block in model.blocks)
    assert all(bias.shape == (2, 8) and torch.count_nonzero(bias) == 0 for bias in biases)
    energy_gradients = torch.autograd.grad(energy.sum(), biases, retain_graph=True)
    (density,) = torch.autograd.grad(energy.sum(), coefficients, create_graph=True)
    sobolev_gradients = torch.autograd.grad(density.square().mean(), biases)
    for gradient in energy_gradients + sobolev_gradients:
        assert torch.isfinite(gradient).all()
        assert (torch.count_nonzero(gradient, dim=1) > 0).all()

    with torch.no_grad():
        biases[0][0].fill_(0.5)
        changed = model(positions, species, coefficients, electrons)
    assert (changed - energy).abs().item() > 1e-8


def test_repeated_occupation_conditions_input_and_each_normalized_attention():
    options = dict(width=8, heads=2, depth=2, attention="global", delta_learning=True)
    with torch.random.fork_rng():
        torch.manual_seed(42)
        baseline = KSFormer(2, **options).double()
        torch.manual_seed(42)
        model = KSFormer(2, **options, occupation_conditioning="repeated").double()
        positions = torch.randn(13, 3, dtype=torch.double)
        potential = torch.randn(13, 9, 2, dtype=torch.double, requires_grad=True)
    assert set(model.state_dict()) - set(baseline.state_dict()) == {"occupation.weight"}
    with torch.no_grad():
        model.sad_baseline.neutral_spin_counts[1] = 0.5
        model.sad_baseline.neutral_spin_counts[8] = 3
        model.readout[-1].weight.fill_(0.1)  # Enable gradients through the zero-initialized residual.

    # H2O and OH have 8 and 7 valence electrons. Cover all five offsets in one batch.
    numbers = torch.tensor([1, 1, 8, 1, 8] * 2 + [1, 1, 8])
    counts = torch.tensor([3, 3, 4, 4, 5])
    sizes = (3, 2, 3, 2, 3)
    batch = torch.repeat_interleave(torch.tensor(sizes))
    state = model.occupation.weight[batch]
    initial = model.potential_encoder(potential)
    initial[:, 0] += model.species_embedding(numbers) + state
    inputs, normalized, messages = [], [], []
    model.blocks[0].register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    for block in model.blocks:
        block.attention_norm.register_forward_hook(lambda _, args, output: normalized.append(output))
        block.attention.register_forward_pre_hook(lambda _, args: messages.append(args[0]))
    energy = model(positions, numbers, potential, counts, atom_counts=sizes)
    torch.testing.assert_close(inputs[0], initial)
    assert len(messages) == len(model.blocks)
    for before, after in zip(normalized, messages, strict=True):
        torch.testing.assert_close(after[:, 0], before[:, 0] + state)
        torch.testing.assert_close(after[:, 1:], before[:, 1:])

    (density,) = torch.autograd.grad(energy.sum(), potential, create_graph=True)
    (gradient,) = torch.autograd.grad(density.square().mean(), model.occupation.weight)
    assert torch.isfinite(gradient).all() and (gradient.norm(dim=1) > 0).all()
    torch.testing.assert_close(model(positions, numbers, potential, counts, batch), energy)


def test_repeated_occupation_checks_range_and_preserves_empty_spins():
    with pytest.raises(ValueError, match="delta_learning"):
        KSFormer(2, occupation_conditioning="repeated")
    model = KSFormer(2, delta_learning=True, occupation_conditioning="repeated")
    model.sad_baseline.neutral_spin_counts[8] = 3
    potential = torch.randn(1, 9, 2, requires_grad=True)
    args = (torch.zeros(1, 3), torch.tensor([8]), potential)
    for count in (1, 5, 3.25):
        with pytest.raises(ValueError, match="occupied channels"):
            model(*args, torch.tensor([count]))
    energy = model(*args, torch.tensor([0]))
    (density,) = torch.autograd.grad(energy.sum(), potential)
    assert energy.item() == 0 and torch.count_nonzero(density) == 0


@pytest.mark.parametrize("attention", ["local", "global"])
def test_potential_derivative_can_train_the_model(example, attention):
    model, positions, atomic_numbers, coefficients = example
    model.attention = attention
    if attention == "global":
        positions = 6 * positions
        model.radial_range = 32.0
    coefficients.requires_grad_()
    electrons = torch.tensor([5])
    energy = model(positions, atomic_numbers, coefficients, electrons)
    (derivative,) = torch.autograd.grad(energy.sum(), coefficients, create_graph=True)
    step = coefficients.new_zeros(coefficients.shape)
    step[0, 2, 0] = 1e-5
    upper = model(positions, atomic_numbers, coefficients + step, electrons)
    lower = model(positions, atomic_numbers, coefficients - step, electrons)
    finite_difference = ((upper - lower) / (2 * step[0, 2, 0])).squeeze()
    torch.testing.assert_close(derivative[0, 2, 0], finite_difference, atol=1e-8, rtol=1e-5)

    derivative.square().mean().backward()
    params = [model.potential_encoder.weight, model.blocks[0].attention.logits.weight]
    params.extend(model.blocks[0].sphere.parameters())
    params.append(model.blocks[0].feedforward_norm.scalar_bias)
    for param in params:
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert torch.count_nonzero(param.grad) > 0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
    ],
)
@pytest.mark.parametrize("cutoff", [1.3, 4.0, 50.0])
def test_local_edges_match_the_dense_cutoff_search(cutoff, device, monkeypatch):
    generator = torch.Generator().manual_seed(5)
    # A dense cluster, an elongated chain spanning many cells, a single atom and a pair.
    counts = (40, 25, 1, 2)
    positions = torch.cat(
        (
            3 * torch.rand(40, 3, generator=generator, dtype=torch.float64),
            torch.rand(25, 3, generator=generator, dtype=torch.float64) * torch.tensor([20.0, 1.0, 1.0]) - 7,
            torch.zeros(1, 3, dtype=torch.float64),
            torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]], dtype=torch.float64),
        )
    )
    batch = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    positions, batch = positions.to(device), batch.to(device)
    dense = molecular_edges(positions, batch, None)
    keep = dense.distance < cutoff
    t = dense.distance[keep] / cutoff
    assert len(t) > 0

    def no_dense_pairs(*args, **kwargs):
        pytest.fail("A finite cutoff must use the cell list")

    monkeypatch.setattr(torch, "triu_indices", no_dense_pairs)
    monkeypatch.setattr(graph, "_packed_pairs", no_dense_pairs)
    local = molecular_edges(positions, batch, cutoff, atom_counts=counts)
    for edges in (local, molecular_edges(positions, batch, cutoff)):
        for name in ("source", "target", "displacement", "distance"):
            torch.testing.assert_close(getattr(edges, name), getattr(dense, name)[keep], atol=0, rtol=0)
    torch.testing.assert_close(
        local.cutoff_weight, (1 - t).pow(3) * (1 + 3 * t + 6 * t.square()), atol=0, rtol=0
    )


def test_local_cell_list_derivatives_match_all_pairs(example, monkeypatch):
    model, positions, numbers, potential = example
    positions[2] = positions.new_tensor([4.4, 0.5, 2.8])  # Only one of the two O-H edges survives.
    positions.requires_grad_()
    potential.requires_grad_()

    def predict():
        energy = model(positions, numbers, potential, torch.tensor([5]), atom_counts=(3,))
        density, gradient = torch.autograd.grad(energy.sum(), (potential, positions), create_graph=True)
        (mixed,) = torch.autograd.grad(density.square().sum(), model.potential_encoder.weight)
        return energy, density, gradient, mixed

    def all_pairs(x, batch, cutoff):
        first, second = torch.triu_indices(len(x), len(x), offset=1)
        inside = torch.linalg.vector_norm(x[first] - x[second], dim=-1) < cutoff
        return first[inside], second[inside]

    actual = predict()
    monkeypatch.setattr(graph, "_radius_pairs", all_pairs)
    torch.testing.assert_close(actual, predict(), atol=1e-12, rtol=1e-12)


def test_local_cache_reuses_only_fixed_geometry(example):
    model, positions, numbers, potential = example
    model.eval()
    electrons = torch.tensor([5])

    def predict(x, v):
        energy = model(x, numbers, v, electrons)
        (density,) = torch.autograd.grad(energy.sum(), v)
        return energy, density

    potential.requires_grad_()
    first, _ = predict(positions, potential)
    cached = model._geometry_cache
    assert cached is not None
    updated = (-potential).detach().requires_grad_()
    second = predict(positions.clone(), updated)
    assert model._geometry_cache is cached and not torch.equal(first, second[0])
    model.train()
    torch.testing.assert_close(predict(positions, updated), second)
    assert model._geometry_cache is None

    model.eval()
    predict(positions, updated)
    cached = model._geometry_cache
    positions[0, 0] += 0.1
    moved, _ = predict(positions, updated)
    assert model._geometry_cache is not cached and not torch.equal(second[0], moved)
    positions.requires_grad_()
    energy = model(positions, numbers, updated, electrons)
    (force,) = torch.autograd.grad(-energy.sum(), positions)
    assert model._geometry_cache is None and force.norm() > 0
