"""CPU regression coverage for the routing world model and its physical supervision."""

import importlib
import importlib.util

import pytest
import torch

from dh116.physics.bore import BoreSpec, axisymmetric_bushing_signed_distance


@pytest.fixture(scope='module', autouse=True)
def _single_cpu_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _api():
    name = 'dh116.rl.cosserat_fgn'
    assert importlib.util.find_spec(name) is not None, 'CosseratFGN is missing'
    return importlib.import_module(name)


def _state(node_count=41, batch=1):
    u = torch.linspace(0., 1., node_count)
    nodes = torch.stack((0.1 + 0.4 * u, 0.02 * u.sin(), 0.12 + 0.01 * u.sin()), dim=-1)
    arc = torch.cat((torch.zeros(1), nodes.diff(dim=0).norm(dim=-1).cumsum(dim=0)))
    hold_node = min(3, node_count // 4)
    wrist_pos = nodes[[hold_node, -hold_node - 1]] + torch.tensor((0., 0., 0.02))
    wrist_rot = torch.tensor(((1., 0., 0., 0.), (1., 0., 0., 0.)))
    pads = torch.cat((wrist_pos, wrist_rot), dim=-1)[:, None, :].expand(2, 6, 7).clone()
    pads[..., 1] += torch.linspace(-0.01, 0.01, 6)
    fixtures = torch.zeros(6, 13)
    fixtures[:, 6] = -1
    fixtures[0, 5:7] = torch.tensor((1., 0.))
    fixtures[1] = torch.tensor((0.22, 0., 0.10, 1., 0., 0., 1., 1., 0., 0.016, 0.08, 0., 0.))
    fixtures[4] = torch.tensor((0.43, 0.08, 0.14, 0., 0.8, 0.6, 2., 0., 0.008,
                                0.015, 0.002, 0.0015, 0.001))
    state = dict(
        nodes_xyz=nodes, nodes_vel=torch.zeros_like(nodes), rest_material_s=arc,
        wrist_pos=wrist_pos, wrist_rot=wrist_rot, wrist_angular_vel=torch.zeros(2, 3),
        active_q=torch.zeros(2, 6), pad_poses=pads,
        per_finger_n=torch.full((2, 5), 0.1), palm_n=torch.zeros(2),
        contact_normal=torch.zeros(2, 6, 3), fixtures=fixtures,
        material=torch.tensor((0.005, 0.08, 0.009, 0.006, 0.055)),
        anchor_s=arc[hold_node], anchor_xyz=nodes[hold_node],
    )
    return {key: value.unsqueeze(0).repeat((batch,) + (1,) * value.ndim) for key, value in state.items()}


@pytest.mark.parametrize('node_count', (41, 81))
def test_predicts_3d_geometry_and_horizon_risks_for_all_candidates(node_count):
    model = _api().CosseratFGN().eval()
    state = _state(node_count)
    actions = torch.linspace(-0.8, 0.8, 3 * 24).reshape(3, 24)
    with torch.inference_mode():
        encoded_batch_sizes = []
        receipt = model.rod_encoder.register_forward_pre_hook(
            lambda module, args: encoded_batch_sizes.append(args[0].shape[0]),
        )
        try:
            predictions = model.forward_candidates(state, actions)
        finally:
            receipt.remove()
        assert encoded_batch_sizes == [1]
        repeated = {key: value.expand((3,) + value.shape[1:]) for key, value in state.items()}
        separate = model(repeated, actions)

    shapes = {
        'positions': (3, 4, 10, node_count, 3),
        'tangents': (3, 4, 10, node_count, 3),
        'anchor_drift': (3, 4, 10),
        'exposure': (3, 4, 10),
        'contact_logits': (3, 4, 10, 2, 4),
        'topology_logits': (3, 4, 10, 5),
        'topology_direction_logits': (3, 4, 10, 5, 2),
        'failure_logits': (3, 4, 10, 5),
        'position_std': (3, 10, node_count, 3),
        'anchor_std': (3, 10),
        'exposure_std': (3, 10),
        'twist': (3, 4, 10, node_count),
    }
    for key, shape in shapes.items():
        assert predictions[key].shape == shape
        assert torch.isfinite(predictions[key]).all()
        # Differentiating adjacent FP32 positions amplifies rounding into angle error.
        atol = 2e-5 if key == 'tangents' else 1e-6
        torch.testing.assert_close(predictions[key], separate[key], atol=atol, rtol=1e-5)
    torch.testing.assert_close(predictions['tangents'].norm(dim=-1), torch.ones((3, 4, 10, node_count)))
    torch.testing.assert_close(predictions['position_std'], predictions['positions'].std(dim=1, unbiased=False))
    assert (predictions['exposure'] >= 0.).all()
    assert not torch.allclose(predictions['positions'][0], predictions['positions'][1])
    assert (predictions['position_std'] > 0.).any()


def test_world_translation_moves_predictions_and_preserves_local_readouts():
    model = _api().CosseratFGN().eval()
    state = _state()
    shifted = {key: tensor.clone() for key, tensor in state.items()}
    delta = torch.tensor((0.13, -0.05, 0.23))
    for key in ('nodes_xyz', 'wrist_pos', 'anchor_xyz'):
        shifted[key] += delta
    for key in ('pad_poses', 'fixtures'):
        shifted[key][..., :3] += delta

    with torch.inference_mode():
        base = model(state, torch.zeros(1, 24))
        moved = model(shifted, torch.zeros(1, 24))
    torch.testing.assert_close(moved['positions'], base['positions'] + delta, atol=1e-6, rtol=0.)
    for key in ('anchor_drift', 'exposure', 'contact_logits', 'topology_logits', 'failure_logits'):
        torch.testing.assert_close(base[key], moved[key], atol=1e-6, rtol=1e-5)


def test_ablation_removes_station_coordinates_and_keeps_material_properties_separate():
    api = _api()
    state = _state()
    arc = state['rest_material_s']
    new_arc = arc[:, -1:] * (arc / arc[:, -1:]).square()
    changed_station = dict(state, rest_material_s=new_arc)
    changed_material = dict(state, material=1.5 * state['material'])
    action = torch.zeros(1, 24)

    with torch.inference_mode():
        full = api.CosseratFGN(variant='full')
        assert not torch.allclose(full(state, action)['positions'], full(changed_station, action)['positions'])

        without_station = api.CosseratFGN(variant='no_material')
        torch.testing.assert_close(without_station(state, action)['positions'],
                                   without_station(changed_station, action)['positions'])
        assert not torch.allclose(without_station(state, action)['positions'],
                                  without_station(changed_material, action)['positions'])

        data = api.CosseratFGN(variant='data')
        torch.testing.assert_close(data(state, action)['positions'], data(changed_material, action)['positions'])


def test_fixture_sdf_tracks_oriented_chamfers_and_their_3d_normals():
    api = _api()
    spec = BoreSpec((0.1, -0.2, 0.3), axis_xyz=(0.2, 0.7, 0.6))
    rotated = torch.tensor(spec.frame, dtype=torch.float64)
    center = torch.tensor(spec.center_m, dtype=torch.float64)
    local = torch.tensor([
        [0.006, -0.0025, 0.001], [0.009, -0.0013, 0.001], [0.011, 0.001, 0.001],
        [0.016, 0.003, 0.001], [0.011, 0.0025, 0.001], [0.007, 0.0003, 0.001],
    ], dtype=torch.float64)
    points = (local @ rotated.T + center).reshape(1, 2, 3, 3).requires_grad_()
    fixtures = torch.zeros(1, 6, 13, dtype=torch.float64)
    fixtures[..., 6] = -1.
    fixtures[0, 4] = torch.cat((center, rotated[:, 1], points.new_tensor((
        2., 0., spec.inner_radius_m, spec.outer_radius_m(), spec.axial_thickness_m / 2.,
        spec.entrance_lead_in_m, spec.exit_lead_out_m,
    ))))

    distance, normals = api.fixture_signed_distance_and_normal(points, fixtures)
    expected = torch.from_numpy(axisymmetric_bushing_signed_distance(local.numpy(), spec)).reshape(1, 2, 3)
    torch.testing.assert_close(distance[..., 4], expected, atol=1e-11, rtol=0.)
    assert distance.shape == (1, 2, 3, 6) and normals.shape == (1, 2, 3, 6, 3)
    assert torch.isposinf(distance[..., (0, 1, 2, 3, 5)]).all()
    assert (normals[..., (0, 1, 2, 3, 5), :] == 0.).all()
    gradient, = torch.autograd.grad(distance[..., 4].sum(), points)
    torch.testing.assert_close(normals[..., 4, :], gradient, atol=1e-10, rtol=0.)
    torch.testing.assert_close(api.fixture_signed_distance(points, fixtures), distance)


def test_table_plane_and_finite_peg_distances_use_radius_and_axial_cap():
    fixtures = torch.zeros(1, 6, 13)
    fixtures[..., 6] = -1.
    fixtures[0, 0, 5:7] = torch.tensor((1., 0.))
    fixtures[0, 1] = torch.tensor((0., 0., 0., 0., 1., 0., 1., 1., 0., 0.02, 0.03, 0., 0.))
    points = torch.tensor([[[0.01, 0., 0.], [0., 0.04, 0.], [0.03, 0.04, 0.], [0., 0., -0.01]]])
    result = _api().fixture_signed_distance(points, fixtures)
    torch.testing.assert_close(result[0, :, 0], points[0, :, 2])
    torch.testing.assert_close(result[0, :, 1], torch.tensor((-0.01, 0.01, 0.01 * 2. ** 0.5, -0.01)))


def test_future_validity_and_bootstrap_mask_gate_each_members_gradients():
    api = _api()
    state = _state()
    prediction = api.CosseratFGN(variant='data')(state, torch.zeros(1, 24))
    positions = state['nodes_xyz'][:, None].expand(-1, 10, -1, -1).clone()
    positions[:, 4:] = torch.nan
    contact_mode = torch.full((1, 10, 2), -1)
    contact_mode[:, :4, 0] = 1
    topology = torch.full((1, 10, 5), torch.nan)
    topology[:, 1, 4] = 1.
    target = dict(positions=positions, contact_mode=contact_mode, topology_events=topology,
                  valid=(torch.arange(10)[None, :] < 4))
    selected = torch.tensor([[False, True, False, False]])

    losses = api.CosseratFGNLoss(variant='data')(prediction, state, target, selected)
    assert all(torch.isfinite(value) for value in losses.values())
    pos_grad, contact_grad, topo_grad = torch.autograd.grad(
        losses['total'], (prediction['positions'], prediction['contact_logits'], prediction['topology_logits']),
    )
    for gradient in (pos_grad, contact_grad, topo_grad):
        assert not gradient[:, (0, 2, 3)].any()
        assert not gradient[:, :, 4:].any()
        assert gradient[:, 1, :4].abs().sum() > 0.
    assert not contact_grad[..., 1, :].any()
    assert not topo_grad[..., :4].any()


def test_world_model_loss_checks_3d_stretch_and_table_penetration():
    api = _api()
    state = _state()
    state['fixtures'][:, 1:, 6] = -1.
    model = api.CosseratFGN()
    initial = model(state, torch.zeros(1, 24))
    loss = api.CosseratFGNLoss()
    reference = state['nodes_xyz'][:, None, None].expand_as(initial['positions'])
    stretched = reference + torch.stack((
        torch.zeros_like(reference[..., 0]),
        torch.zeros_like(reference[..., 0]),
        state['rest_material_s'][:, None, None].expand_as(reference[..., 0]),
    ), dim=-1)
    penetrates = reference - reference.new_tensor((0., 0., 0.14))

    clean = loss(dict(initial, positions=reference), state, {})
    stretched_loss = loss(dict(initial, positions=stretched), state, {})
    penetrates_loss = loss(dict(initial, positions=penetrates), state, {})
    assert clean['stretch'] < 1e-9
    assert stretched_loss['stretch'] > clean['stretch']
    assert clean['fixture'] == 0.
    assert penetrates_loss['fixture'] > 0.


def test_sectional_twist_losses_require_a_measured_angle_mask():
    api = _api()
    state = _state()
    initial = api.CosseratFGN()(state, torch.zeros(1, 24))
    twist = state['rest_material_s'][:, None, None].expand_as(initial['twist'])
    prediction = dict(initial, twist=twist)
    loss = api.CosseratFGNLoss()
    angles = torch.zeros_like(twist[:, 0])
    unobserved = loss(prediction, state, {'twist': angles})
    observed = loss(prediction, state, {'twist': angles, 'twist_mask': torch.ones_like(angles, dtype=torch.bool)})
    assert unobserved['twist_supervision'] == 0.
    assert unobserved['twist_energy'] == 0.
    assert observed['twist_supervision'] > 0.
    assert observed['twist_energy'] > 0.

    uncalibrated = dict(state, material=state['material'].clone())
    uncalibrated['material'][:, 3] = 0.
    no_gj = loss(prediction, uncalibrated, {'twist': angles, 'twist_mask': torch.ones_like(angles, dtype=torch.bool)})
    assert no_gj['twist_supervision'] > 0.
    assert no_gj['twist_energy'] == 0.


def _curved_reference():
    state = _state(3)
    state['rest_material_s'] = torch.tensor([[0., 0.1, 0.3]])
    positions = torch.tensor([[[[0., 0., 0.08], [0.1, 0., 0.08], [0.1, 0.1, 0.08]]]])
    state['nodes_xyz'] = positions[:, 0]
    prediction = _api().CosseratFGN(horizon=1)(state, torch.zeros(1, 24))
    return state, positions, prediction


def test_curvature_supervision_detects_opposite_vectors_with_equal_bending_energy():
    state, positions, prediction = _curved_reference()
    target = {'positions': positions}
    reflected = positions[:, None].expand_as(prediction['positions']) * positions.new_tensor((1., -1., 1.))
    loss = _api().CosseratFGNLoss(variant='no_material')
    terms = loss(dict(prediction, positions=reflected), state, target)

    # dT/ds changes by 2/0.15 m^-1 along y; both centerlines have equal energy.
    error = 0.08 * 2. / 0.15
    torch.testing.assert_close(terms['curvature_3d'], positions.new_tensor(error - 0.5))
    assert terms['cosserat_energy'] < 1e-10

    masked = dict(target, positions_mask=torch.tensor([[[True, True, False]]]))
    terms_masked = loss(dict(prediction, positions=reflected), state, masked)
    assert terms_masked['curvature_3d'] == 0.
    assert terms_masked['cosserat_energy'] == 0.

    terms_data = _api().CosseratFGNLoss(variant='data')(dict(prediction, positions=reflected), state, target)
    assert terms_data['curvature_3d'] == 0.
    assert terms_data['cosserat_energy'] == 0.


def test_cosserat_energy_matches_measured_height_at_each_horizon():
    state, positions, prediction = _curved_reference()
    shifted = positions[:, None].expand_as(prediction['positions']) + positions.new_tensor((0., 0., 0.02))
    terms = _api().CosseratFGNLoss()(dict(prediction, positions=shifted), state, {'positions': positions})

    # Rigid vertical motion changes gravitational potential by rho*g*dS*dz.
    delta_joule = state['material'][0, 4] * 9.81 * 0.3 * 0.02
    expected = 0.5 * (delta_joule / (0.009 / 0.08)).square()
    torch.testing.assert_close(terms['cosserat_energy'], expected, atol=1e-8, rtol=1e-5)
    assert terms['curvature_3d'] < 1e-10


def test_ensemble_energy_score_uses_only_selected_members_and_valid_horizons():
    state = _state()
    loss = _api().CosseratFGNLoss(variant='data')
    prediction = _api().CosseratFGN(variant='data', horizon=2)(state, torch.zeros(1, 24))
    target_xyz = state['nodes_xyz'][:, None].expand(-1, 2, -1, -1)
    future = target_xyz[:, None].expand_as(prediction['positions']).clone()
    future[:, 0, :, :, 2] += 0.004
    future[:, 2, :, :, 2] += 0.01
    future[:, 1, :, :, 2] += 0.1
    future[:, :, 1, :, 2] += 0.2
    future.requires_grad_()
    target = {'positions': target_xyz, 'valid': torch.tensor([[True, False]])}
    selected = torch.tensor([[True, False, True, False]])

    score = loss(dict(prediction, positions=future), state, target, selected)['uncertainty']
    # Effective pair distance appears twice in the MxM empirical distribution.
    torch.testing.assert_close(score, future.new_tensor((0.007 - 0.5 * 0.006 / 2.) / 0.01))
    gradient, = torch.autograd.grad(score, future)
    assert not gradient[:, (1, 3)].any()
    assert not gradient[:, :, 1].any()
    assert torch.isfinite(gradient).all()
    assert gradient[:, (0, 2), 0].abs().sum() > 0.
    one_member = torch.tensor([[True, False, False, False]])
    assert loss(dict(prediction, positions=future), state, target, one_member)['uncertainty'] == 0.


def test_residual_position_initialization_matches_constant_velocity_exactly():
    model = _api().CosseratFGN(horizon=10, position_model='cv_residual', action_chunk=True)
    state = _state()
    state['nodes_vel'].fill_(0.19)
    candidates = torch.linspace(-0.6, 0.6, 2 * 8 * 24).reshape(2, 8, 24)
    positions = model.forward_candidates(state, candidates)['positions']
    baseline = (state['nodes_xyz'][:, None, None]
                + state['nodes_vel'][:, None, None] * (torch.arange(1, 9).reshape(1, 1, 8, 1, 1) / 60.))
    torch.testing.assert_close(positions, baseline.expand_as(positions), rtol=0., atol=0.)
    assert torch.count_nonzero(model.rod_head.weight) == 0


def test_chunk_scoring_distinguishes_actions_only_after_they_are_applied():
    model = _api().CosseratFGN(position_model='cv_residual', action_chunk=True).eval()
    # Exercise the adapter after a nonzero learned projection.
    with torch.no_grad():
        model.chunk_head.weight.fill_(0.01)
    state = _state()
    candidates = torch.zeros((2, 8, 24))
    candidates[1, 4:, 16] = 0.4
    with torch.inference_mode():
        result = model.forward_candidates(state, candidates)
        single = model(state, candidates[:1, 0])
    for key in ('positions', 'anchor_drift', 'failure_logits', 'contact_logits', 'topology_logits'):
        torch.testing.assert_close(result[key][0], single[key][0, :, :8])
        torch.testing.assert_close(result[key][0, :, :4], result[key][1, :, :4])
        assert not torch.equal(result[key][0, :, 4:], result[key][1, :, 4:])



def test_routing_sensor_noise_is_bounded_and_preserves_native_inputs():
    state = _state(batch=3)
    original = {key: tensor.clone() for key, tensor in state.items()}
    noise = _api().perturb_routing_observation(state, generator=torch.Generator().manual_seed(31))
    node_displacement = (noise['nodes_xyz'] - state['nodes_xyz']).norm(dim=-1)
    assert (node_displacement[:, :-1] >= 0.001 - 1e-7).all()
    assert (node_displacement[:, :-1] <= 0.0025 + 1e-7).all()
    assert ((node_displacement[:, -1] >= 0.002 - 1e-7) & (node_displacement[:, -1] <= 0.004 + 1e-7)).all()
    displacement = (noise['fixtures'][:, [1, 4], :3] - state['fixtures'][:, [1, 4], :3]).norm(dim=-1)
    assert ((displacement >= 0.0015 - 1e-7) & (displacement <= 0.0025 + 1e-7)).all()
    cosine = (noise['fixtures'][:, [1, 4], 3:6] * state['fixtures'][:, [1, 4], 3:6]).sum(-1)
    angle_deg = torch.rad2deg(cosine.clamp(-1.0, 1.0).acos())
    assert ((angle_deg >= 0.999) & (angle_deg <= 2.001)).all()
    torch.testing.assert_close(noise['fixtures'][:, [0, 2, 3, 5]], state['fixtures'][:, [0, 2, 3, 5]])
    lg_relative = (noise['material'][:, 1] / state['material'][:, 1] - 1.).abs()
    assert ((lg_relative >= 0.05) & (lg_relative <= 0.10)).all()
    for key, tensor in original.items():
        assert torch.equal(tensor, state[key])


def test_routing_mpc_peg_commands_are_normal_to_native_axis_with_noisy_fixture():
    import numpy as np
    from dh116.rl.routing_mpc import RoutingMPC

    state = _state()
    state['fixtures'][0, 1, 3:6] = torch.tensor([0.999, 0.035, 0.017])
    model = _api().CosseratFGN(variant='data').eval()
    actions = []
    run = model.forward_candidates

    def capture(scene, proposal):
        actions.append(proposal.detach().numpy())
        return run(scene, proposal)

    model.forward_candidates = capture
    mpc = RoutingMPC(model, latency_limit_ms=1000)
    axis = np.array([1.0, 0., 0.])
    choice = mpc.choose(state, np.zeros(24), peg_index=0, command_axis=axis, guard=lambda *args: None)
    assert choice.candidates == 32
    np.testing.assert_allclose(actions[0][:, 15:18] @ axis, 0., atol=2e-7)
    assert np.any(np.abs(actions[0][:, 16:18]) > 0.0)


def test_spatial_guard_keeps_fingers_fixed_and_rechecks_native_bore(monkeypatch):
    import numpy as np
    from dh116.rl import routing_mpc

    guard = object.__new__(routing_mpc.NativeRightWristGuard)
    guard.centers = np.zeros((1, 3))
    guard.radii = np.zeros(1)
    guard.fixture_names = guard.fixtures = guard.bores = ()
    guard.table_top_m, guard.wire_radius_m = 0.3, 0.005
    nominal = np.zeros(24)
    action = nominal.copy()
    action[13], action[16], action[22] = 0.05, 0.10, 0.05
    history = dict(nominal=nominal, nodes=np.zeros((3, 3)), right_mesh_poses=[[0.5, 0.0, 0.6, 1., 0., 0., 0.]],
                   q=np.ones((2, 6)), pos=np.array([[.5, 0., .6], [.5, 0., .6]]), angles=np.zeros((2, 3)),
                   q_low=np.zeros(6), q_high=np.full(6, 2.0), anchor_pos=np.array([.5, 0., .6]), anchor_rot=np.eye(3),
                   mount_limit=.42, wrist_rate=.25, angular_limit=1.42, bore_axis=np.array([0., 1., 0.]))
    monkeypatch.setattr(routing_mpc, 'predict_bore_motion_clear', lambda *args: False)
    assert guard.verify(action, history['nodes'], **history) == 'action_contract'
    assert guard.verify(action, history['nodes'], spatial=True, **history) == 'native_bore_sweep'
    action[0] = 0.001
    assert guard.verify(action, history['nodes'], spatial=True, **history) == 'action_contract'

def test_v2_candidate_forecast_is_causal_and_members_respond_independently():
    torch.manual_seed(62)
    api = _api()
    model = api.CosseratFGN(architecture='v2', position_model='cv_residual', action_chunk=True).eval()
    state = _state(81)
    actions = torch.zeros(3, 10, 24)
    actions[1, 3:, 16] = 0.15
    actions[2, 3:, 16] = -0.15
    with torch.no_grad():
        result = model.forward_candidates(state, actions)
        assert result['positions'].shape == (3, 4, 10, 81, 3)
        torch.testing.assert_close(result['positions'][0, :, :3], result['positions'][1, :, :3])
        response = result['positions'][1, :, -1, -1] - result['positions'][2, :, -1, -1]
        assert response[:, 1].mean() > 1e-6
        assert response.std(dim=0).norm() > 1e-7


def test_v2_noise_contains_clean_examples_and_no_positive_radial_floor():
    state = _state(81, batch=96)
    rng = torch.Generator().manual_seed(24)
    perturbed = _api().perturb_routing_observation(state, generator=rng, clean_probability=.35)
    displacement = (perturbed['nodes_xyz'] - state['nodes_xyz']).norm(dim=-1)
    clean = displacement.amax(dim=-1) == 0.
    assert 15 < clean.sum() < 54
    assert (displacement[~clean, -1] < .001).any()
    assert (displacement[:, -1] <= .0040001).all()
    assert torch.equal(perturbed['fixtures'][clean], state['fixtures'][clean])
    assert torch.equal(perturbed['wrist_rot'][clean], state['wrist_rot'][clean])

@pytest.mark.skipif(not torch.cuda.is_available(), reason='native CUDA candidate replay')
def test_v2_candidate_replay_consumes_fresh_state_and_actions():
    from dh116.rl.routing_mpc import RoutingMPC

    controller = RoutingMPC(_api().CosseratFGN(architecture='v2', action_chunk=True).cuda().eval())
    scene = {name: value.cuda() for name, value in _state(81).items()}
    actions = torch.zeros((6, 8, 24), device='cuda')
    with torch.inference_mode():
        baseline = controller.forecast(scene, actions)['positions'].clone()
        actions[:, :, 15] = 0.12
        moved = dict(scene, nodes_xyz=scene['nodes_xyz'] + scene['nodes_xyz'].new_tensor([0., 0.001, 0.]))
        reused = controller.forecast(moved, actions)['positions'].clone()
        eager = controller.model.forward_candidates(moved, actions)['positions']
    assert len(controller._candidate_graphs) == 1
    assert next(iter(controller._candidate_graphs.values())) is not None
    torch.testing.assert_close(reused, eager)
    assert not torch.allclose(baseline, reused)



def test_refined_fixture_guard_certifies_an_elongated_link_and_rejects_contact():
    import numpy as np

    from dh116.rl.routing_mpc import NativeRightWristGuard

    spacing = 0.002
    origin = np.array([-.05, -.05, -.05])
    grid = origin + spacing * np.indices((51, 51, 51)).transpose(1, 2, 3, 0)

    def box(center, half):
        d = np.abs(grid - center) - half
        return np.linalg.norm(np.maximum(d, 0.), axis=-1) + np.minimum(d.max(axis=-1), 0.)

    link = dict(origin=origin, spacing=spacing, values=box(np.zeros(3), [.042, .003, .003]))
    fixture = dict(origin=origin, spacing=spacing, values=box(np.array([0., .018, 0.]), [.044, .003, .042]),
                   static_pose=([.5, 0., .6], [0., 0., 0., 1.]))
    broad = NativeRightWristGuard([link], [fixture], (), .005)
    refined = NativeRightWristGuard([link], [fixture], (), .005, refine_fixtures=True)
    nominal = np.zeros(24)
    nodes = np.zeros((3, 3))
    limits = dict(nominal=nominal, nodes=nodes, q=np.ones((2, 6)), pos=np.array([[.5, 0., .6]] * 2),
                  angles=np.zeros((2, 3)), q_low=np.zeros(6), q_high=np.full(6, 2.),
                  anchor_pos=np.array([.5, 0., .6]), anchor_rot=np.eye(3),
                  mount_limit=.42, wrist_rate=.25, angular_limit=1.42, bore_axis=np.array([0., 1., 0.]))
    clear = [[.5, 0., .6, 1., 0., 0., 0.]]
    colliding = [[.5, .017, .6, 1., 0., 0., 0.]]
    assert broad.verify(nominal, nodes, right_mesh_poses=clear, **limits) == 'native_fixture_sdf'
    assert refined.verify(nominal, nodes, right_mesh_poses=clear, **limits) is None
    assert refined.verify(nominal, nodes, right_mesh_poses=colliding, **limits) == 'native_fixture_sdf'



def test_compact_guard_uses_exact_distance_to_the_same_baked_plate():
    import numpy as np

    from dh116.env.routing import _bake_board_sdf, routing_board_sdf
    from dh116.rl.routing_mpc import NativeRightWristGuard, _fixture_clearance_bound

    dimensions = (.025, .3, .3)
    plate = _bake_board_sdf(dimensions)
    fixture = dict(plate, name='pegboard', spacing=plate['spacing_m'],
                   static_pose=([.4, .0, .6], [0., 0., 0., 1.]))
    link = dict(origin=np.zeros(3), spacing=.001, values=-np.ones((3, 3, 3)))
    broad = NativeRightWristGuard([link], [fixture], (), .005)
    exact = NativeRightWristGuard([link], [fixture], (), .005, analytic_board_sdf=routing_board_sdf(dimensions))
    face = .4 + dimensions[0] / 2
    centers = np.array([[face + .007, 0., .6], [face - .005, 0., .6]])
    assert _fixture_clearance_bound(centers, broad.fixtures[0])[0] < 0.
    clearance = _fixture_clearance_bound(centers, exact.fixtures[0])
    np.testing.assert_allclose(clearance, [.007 - 1e-7, -.005 - 1e-7], atol=1e-12)
