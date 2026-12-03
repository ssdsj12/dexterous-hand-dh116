"""R15 training windows must respect native episode boundaries and causal inputs."""

import numpy as np


def _capture(offset):
    count = 4
    rest = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    nodes = np.zeros((count, 3, 3), dtype=np.float32)
    nodes[:, :, 0] = offset + np.arange(count)[:, None] * 0.01
    nodes[:, :, 1] = rest - 0.5
    wxyz = np.zeros((count, 2, 4), dtype=np.float32)
    wxyz[..., 0] = 1
    steps = np.arange(count)
    fixtures = np.zeros((6, 13), dtype=np.float32)
    fixtures[:, 6] = (-1, -1, -1, -1, 2, -1)
    fixtures[4, [4, 8, 10]] = (1.0, 0.008, 0.002)
    crossing = {'slot': 'bore_0', 'sim_time_s': 2 / 60}
    captured = dict(
        nodes_xyz=nodes, nodes_vel=np.zeros_like(nodes), tangent=np.broadcast_to(
            np.array([0.0, 1.0, 0.0], dtype=np.float32), nodes.shape,
        ),
        rest_material_s=np.broadcast_to(rest, (count, 3)),
        wrist_pos=np.zeros((count, 2, 3), dtype=np.float32), wrist_rot=wxyz,
        active_q=np.zeros((count, 2, 6), dtype=np.float32),
        pad_poses=None, per_finger_n=None, palm_n=None, contact_normal=None, contact_mode=None,
        action_24d=np.repeat((steps / 10).astype(np.float32)[:, None], 24, axis=1),
        sim_time=steps / 60, stage=['thread_send'] * count,
        subgoal=[{'fixture_id': 'bore_0'}] * count, failure=[None] * count, recovery=[None] * count,
        fixtures=[dict(poses={}, axes={}, peg_side={}, sdf_clearance={}, compliance={},
                       crossing_events=[crossing] if step >= 2 else []) for step in steps],
    )
    metadata = dict(radius=0.005, Lg=0.255541743782168, EI=0.009)
    return metadata, captured, fixtures


def test_forecasts_use_current_action_and_never_cross_episode_boundaries():
    from scripts.train_cosserat_fgn import RoutingWindows, prepare_episode

    first = _capture(0.0)
    second = _capture(2.0)
    with_two = RoutingWindows([prepare_episode(*first), prepare_episode(*second)])
    state, action, target = with_two.batch([0, 2, 4], horizon=4, device='cpu')

    np.testing.assert_allclose(action[:, 0], [0.0, 0.2, 0.0])
    np.testing.assert_allclose(state['nodes_xyz'][:, -1, 0], [0.0, 0.02, 2.0])
    assert target['valid'].tolist() == [
        [True, True, True, False], [True, False, False, False], [True, True, True, False],
    ]
    np.testing.assert_allclose(target['positions'][0, :3, -1, 0], [0.01, 0.02, 0.03])
    np.testing.assert_allclose(target['positions'][1, 0, -1, 0], 0.03)
    np.testing.assert_allclose(target['positions'][2, :3, -1, 0], [2.01, 2.02, 2.03])
    assert target['topology_events'][0, :3, 3].tolist() == [0.0, 1.0, 1.0]
    assert target['topology_events'][1, 0, 3].item() == 0.0
    assert target['topology_direction_mask'][0, :3, 3].tolist() == [False, True, True]
    assert not target['topology_events_mask'][:, :, :3].any()
    assert not target['anchor_drift_mask'].any()
    assert not target['contact_mode_mask'].any()
    assert np.allclose(state['material'][:, 3], 0.0)
    assert 'twist' not in target

    first[1]['action_24d'][1:] = -1.0
    first[1]['nodes_xyz'][1:] += 1.0
    perturbed = RoutingWindows([prepare_episode(*first)])
    updated_state, updated_action, _ = perturbed.batch([0], horizon=4, device='cpu')
    np.testing.assert_allclose(updated_action[0], action[0])
    for key in state:
        np.testing.assert_allclose(updated_state[key][0], state[key][0])


def test_auc_counts_ties_and_requires_observed_positives_and_negatives():
    from scripts.train_cosserat_fgn import rank_auc

    assert rank_auc(np.array([False, True]), np.array([0.2, 0.2])) == 0.5
    assert rank_auc(np.array([False, True]), np.array([0.2, 0.8])) == 1.0
    assert rank_auc(np.array([False, False]), np.array([0.2, 0.8])) is None


def test_anchor_risk_is_timestamped_at_observed_station_exceedance():
    from scripts.train_cosserat_fgn import _event_labels

    _, samples, fixture = _capture(0.)
    samples['failure'][-1] = 'left_anchor_slip_exceeded'
    anchors = np.array([.429, .433, .441, .442], dtype=np.float32)
    labels = _event_labels(samples, np.broadcast_to(fixture, (4, 6, 13)), anchors)
    assert labels['failure_events'][:, 3].tolist() == [0., 0., 1., 0.]
    assert labels['failure_events_mask'][:, 3].tolist() == [True, True, True, False]


def test_topology_accuracy_reports_class_imbalance_and_ignores_unobserved_events():
    from scripts.train_cosserat_fgn import _binary_metrics

    logits = np.full((5, 1, 5), -10.)
    labels = np.zeros((5, 1, 5))
    labels[:2, 0, 0] = 1.
    logits[0, 0, 0] = 10.
    mask = np.zeros_like(labels, dtype=bool)
    mask[:, 0, 0] = True
    predictions = {
        'topology_logits': logits, 'topology_events': labels, 'topology_events_mask': mask,
        'topology_direction_mask': np.zeros_like(mask),
        'topology_direction': np.zeros_like(labels, dtype=int),
        'topology_direction_logits': np.zeros((5, 1, 5, 2)),
    }
    calibration = {
        'topology_temperature': 1., 'topology_bias': [0.] * 5,
        'topology_trained': [True, False, False, False, False],
        'topology_active': [True, False, False, False, False],
        'topology_thresholds': {'H1': [0.5] * 5},
    }
    metrics = _binary_metrics(predictions, calibration, 1, 'topology')
    assert metrics['peg_0']['accuracy'] == 0.8
    assert metrics['peg_0']['balanced_accuracy'] == 0.75
    assert metrics['bore_0']['accuracy'] is None


def test_world_model_chunk_targets_pair_command_prefix_with_same_episode():
    from scripts.train_cosserat_fgn import RoutingWindows, prepare_episode

    first, second = _capture(0.0), _capture(1.0)
    second[1]['action_24d'][:] = 0.7
    replay = RoutingWindows([prepare_episode(*first), prepare_episode(*second)])
    _, actions, targets = replay.batch([0, 2, 4], horizon=4, device='cpu', action_chunk=True)
    np.testing.assert_allclose(actions[:, :, 0], [[0., 0.1, 0.2, 0.3], [0.2, 0.3, 0.3, 0.3], [0.7] * 4])
    assert targets['valid'].tolist() == [[True, True, True, False], [True, False, False, False],
                                         [True, True, True, False]]



def test_residual_warm_start_preserves_r15_risk_and_checks_material_holdout(tmp_path):
    import pytest
    import torch

    from dh116.rl.cosserat_fgn import CosseratFGN
    from scripts.train_cosserat_fgn import _warm_start_r15

    legacy = CosseratFGN(hidden_dim=12)
    model = CosseratFGN(hidden_dim=12, position_model='cv_residual', action_chunk=True)
    checkpoint = tmp_path / 'legacy.pt'
    torch.save(dict(schema='dh116-cosserat-fgn-checkpoint-v1', variant='full',
                    model_kwargs=dict(hidden_dim=12, horizon=10, ensemble=4),
                    excluded_train_ei=[0.005], manifest_sha256='sealed',
                    model_state_dict=legacy.state_dict()), checkpoint)
    with pytest.raises(ValueError, match='manifest or EI holdout'):
        _warm_start_r15(model, checkpoint, 'sealed', [])
    _warm_start_r15(model, checkpoint, 'sealed', [0.005])
    for key, value in model.named_parameters():
        if key.startswith(('rod_head.', 'chunk_head.')):
            assert value.requires_grad and torch.count_nonzero(value) == 0
        elif not key.startswith('chunk_node_gate.'):
            assert not value.requires_grad
            torch.testing.assert_close(value, legacy.state_dict()[key], rtol=0, atol=0)



def test_residual_validation_can_recover_exact_constant_velocity():
    import torch

    from dh116.rl.cosserat_fgn import CosseratFGN
    from scripts.train_cosserat_fgn import RoutingWindows, _scale_residual_on_validation, prepare_episode

    metadata, captured, fixture = _capture(0.)
    captured['nodes_vel'][..., 0] = 0.6
    validation = RoutingWindows([prepare_episode(metadata, captured, fixture)])
    model = CosseratFGN(hidden_dim=12, horizon=3, position_model='cv_residual')
    with torch.no_grad():
        model.rod_head.bias.fill_(0.2)
    gains = _scale_residual_on_validation(model, validation, batch_size=8, device='cpu')
    assert gains == [0., 0., 0.]
    bias = model.rod_head.bias.reshape(model.ensemble, model.horizon, 4)
    assert torch.count_nonzero(bias[..., :3]) == 0
    torch.testing.assert_close(bias[..., 3], torch.full_like(bias[..., 3], 0.2))



def test_r18_rim_labels_mark_future_onset_without_spilling_into_another_episode():
    from scripts.train_cosserat_fgn import RoutingWindows, _pr_auc, prepare_episode

    meta, capture, fixtures = _capture(0.)
    capture['nodes_xyz'][:, -1] = np.array([0.0, -0.007, 0.012])
    for row in capture['fixtures']:
        row['fixture_loads_n'] = {'bore_0': 1.15}
        row['crossing_events'] = []
    clean = _capture(0.)
    windows = RoutingWindows([prepare_episode(meta, capture, fixtures), prepare_episode(*clean)])
    assert windows.future['failure_events'][:4, 4].tolist() == [0., 0., 0., 1.]
    assert windows.hard_origins(np.array([0, 2, 3, 4]), 4).tolist() == [0, 2]
    _, _, target = windows.batch([0, 4], horizon=4, device='cpu')
    assert target['failure_events'][0, :3, 4].tolist() == [0., 0., 1.]
    assert not target['failure_events'][1, :, 4].any()
    assert _pr_auc(np.array([False, True]), np.array([0.5, 0.5])) == 0.5



def test_fgn_micro_board_recovers_captured_profile_and_real_peg_extent():
    import pytest

    from dh116.env.routing import preset_routing_boards, random_routing_micro_board
    from scripts.train_cosserat_fgn import _recorded_routing_board

    presets = preset_routing_boards()
    for profile in ('tabletop_v2', 'legacy'):
        board = random_routing_micro_board(18002, fixture_count=2, angle_profile=profile)
        bore, peg = board.bores[0].bore, board.pegs[0]
        row = {
            'poses': {'bore_0': [bore.center_m, None], 'peg_0': [peg.center_m, None]},
            'axes': {'bore_0': bore.frame[:, 1]},
        }
        answer = _recorded_routing_board('one_peg_one_bore@micro-2-18002', row, presets)
        np.testing.assert_allclose(answer.bores[0].bore.frame, bore.frame)
        assert answer.pegs[0].half_length_m == pytest.approx(0.15357494)
        row['poses']['peg_0'][0] = np.asarray(peg.center_m) + [0.002, 0., 0.]
        with pytest.raises(ValueError, match='does not match routing micro-board'):
            _recorded_routing_board('one_peg_one_bore@micro-2-18002', row, presets)
