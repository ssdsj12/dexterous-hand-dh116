import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation


def test_fixture_coordinates_match_after_board_yaw_and_translation():
    from dh116.rl.routing_skills import fixture_to_world_action, world_to_fixture_action, world_to_fixture_frame

    axis = np.array([1.0, 1.0, 0.4])
    rotation = Rotation.from_euler('z', 35, degrees=True).as_matrix()
    command = np.linspace(-0.8, 0.8, 24)
    moved = command.copy()
    moved[12:18] = (command[12:18].reshape(2, 3) @ rotation.T).ravel()
    frame = world_to_fixture_frame([0.0, 0.0, 0.0], axis)
    moved_frame = world_to_fixture_frame([2.0, -1.0, 0.7], rotation @ axis)
    local = world_to_fixture_action(command, frame)
    np.testing.assert_allclose(local, world_to_fixture_action(moved, moved_frame), atol=1e-7)
    np.testing.assert_allclose(fixture_to_world_action(local, frame), command, atol=1e-7)
    np.testing.assert_allclose(frame[:, 1], axis / np.linalg.norm(axis), atol=1e-7)
    assert np.linalg.det(frame) == pytest.approx(1.0)


def test_stereo_deploy_contract_rejects_privileged_inputs():
    from dh116.rl.routing_skills import RoutingStereoStudent

    actor = RoutingStereoStudent().eval()
    rgb = torch.zeros(1, 3, 32, 32, dtype=torch.uint8)
    sensors = dict(
        left_rgb=rgb, right_rgb=rgb, image_valid=torch.ones(1, 2, dtype=torch.bool),
        intrinsics=torch.eye(3).repeat(1, 2, 1, 1), world_from_camera=torch.eye(4).repeat(1, 2, 1, 1),
        proprio=torch.zeros(1, 30), subgoal=torch.zeros(1, 5), wire=torch.zeros(1, 13),
    )
    with torch.inference_mode():
        action, contact = actor(sensors)
    assert action.shape == (1, 1, 24) and torch.isfinite(action).all()
    assert contact.shape == (1, 12)
    for field in ('contact_target', 'nodes_xyz', 'fixture_truth', 'per_finger_n'):
        with pytest.raises(ValueError, match='privileged'):
            actor(dict(sensors, **{field: torch.ones(1, 12)}))


def test_ddim_proposals_are_eager_deterministic_and_multimodal_given_seed():
    from dh116.rl.routing_skills import RoutingDDIM, SKILL_CONDITION_SIZE

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = RoutingDDIM().eval()
    condition = torch.zeros(1, SKILL_CONDITION_SIZE)
    first = model.propose(condition, generator=torch.Generator().manual_seed(42))
    second = model.propose(condition, generator=torch.Generator().manual_seed(42))
    assert first.shape == (8, 8, 24)
    torch.testing.assert_close(first, second)
    assert not torch.equal(first[0], first[1])
    assert torch.isfinite(first).all()
    assert first.abs().max() <= 2
    assert (first.abs() > 1.95).float().mean() < 0.30


@pytest.mark.parametrize('noisy', (False, True))
def test_diffusion_window_staging_preserves_the_per_field_float32_inputs(noisy):
    from dh116.rl.routing import _stage_diffusion_inputs
    from dh116.rl.cosserat_fgn import perturb_routing_observation
    from dh116.rl.routing_skills import apply_routing_residual, skill_condition, world_to_fixture_frame

    nodes = np.linspace(-.3, .5, 41 * 6).reshape(41, 6)[:, ::2]
    nodes[0, 0] = -0.
    values = dict(
        nodes_xyz=nodes, nodes_vel=nodes / 60., wrist_pos=nodes[:2],
        wrist_rot=np.tile([1., 0., 0., 0.], (2, 1)), active_q=np.full((2, 6), .3),
        wrist_angular_vel=np.zeros((2, 3)), per_finger_n=np.full((2, 5), .7),
        palm_n=np.zeros(2), material=np.array([.005, .25, .009, 0., .05], dtype=np.float32),
    )
    fixtures = np.zeros((6, 13))
    fixtures[:, 6] = -1.
    fixtures[4, :7] = [.3, .1, .5, 0., 1., 0., 2.]
    observation = values
    if noisy:
        sampled = perturb_routing_observation(
            {key: torch.as_tensor(value, dtype=torch.float32)[None]
             for key, value in dict(values, fixtures=fixtures).items()},
            generator=torch.Generator().manual_seed(17),
        )
        observation = {key: value[0].numpy() for key, value in sampled.items()}
    bore = observation.get('fixtures', fixtures)[4]
    condition = skill_condition(observation, center_m=bore[:3], axis_xyz=bore[3:6], stage='thread_send')
    values.update(fixtures=fixtures, rest_material_s=np.linspace(0., 1., 41),
                  pad_poses=np.zeros((2, 6, 7)), contact_normal=np.zeros((2, 6, 3)),
                  anchor_s=np.float64(.678), anchor_xyz=np.array([.3, .01, .25]))
    nominal = np.linspace(-.6, .6, 24)
    wrist, anchor = Rotation.from_euler('xyz', [[.2, -.1, .15], [0., .3, -.2]]).as_matrix()
    controls = (condition, nominal, world_to_fixture_frame(bore[:3], bore[3:6]), wrist, anchor, fixtures[4, 3:6])

    fgn_state, staged = _stage_diffusion_inputs(values, observation, controls, device='cpu')
    previous = {key: torch.as_tensor(value, dtype=torch.float32)[None] for key, value in values.items()}
    if noisy:
        previous.update({key: torch.as_tensor(value, dtype=torch.float32)[None]
                         for key, value in observation.items()})
    host_inputs = tuple(torch.as_tensor(value, dtype=torch.float32) for value in controls)
    assert fgn_state.keys() == previous.keys()
    for actual, expected in zip((*fgn_state.values(), *staged), (*previous.values(), *host_inputs), strict=True):
        assert actual.untyped_storage().data_ptr() == staged[0].untyped_storage().data_ptr()
        assert torch.equal(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32))
    residual = torch.linspace(-.1, .1, 8 * 8 * 7).reshape(8, 8, 7)
    original = apply_routing_residual(residual, *controls[1:5])
    decoded = apply_routing_residual(residual, *staged[1:5])
    assert torch.equal(decoded.view(torch.int32), original.view(torch.int32))


@pytest.mark.parametrize('architecture', ('v1', 'v2'))
def test_diffusion_rank_executes_certified_control_and_preserves_nominal_if_rejected(monkeypatch, architecture):
    from dh116.rl import cosserat_fgn, routing_skills
    from dh116.rl.routing_skills import RoutingDDIM, SKILL_CONDITION_SIZE, choose_diffusion
    from dh116.rl.cosserat_fgn import CosseratFGN
    from dh116.rl.routing_mpc import RoutingMPC

    n = 41
    center = torch.zeros(1, n, 3)
    center[0, :, 1] = torch.linspace(-1.0, -0.1, n)
    frame = torch.zeros(1, 6, 13)
    frame[:, :, 6] = -1
    frame[:, 4, 4] = 1
    frame[:, 4, 6] = 2
    frame[:, 4, 8:11] = torch.tensor([0.008, 0.03, 0.002])
    state = {
        'nodes_xyz': center, 'nodes_vel': torch.zeros_like(center), 'rest_material_s': torch.linspace(0, 1, n)[None],
        'wrist_pos': torch.zeros(1, 2, 3), 'wrist_rot': torch.tensor([[[1., 0., 0., 0.]]]).expand(1,2,4),
        'wrist_angular_vel': torch.zeros(1,2,3), 'active_q': torch.zeros(1,2,6), 'pad_poses': torch.zeros(1,2,6,7),
        'per_finger_n': torch.zeros(1,2,5), 'palm_n': torch.zeros(1,2), 'contact_normal': torch.zeros(1,2,6,3),
        'fixtures': frame, 'material': torch.tensor([[0.005, 0.25, 0.009, 0., 0.05]]),
        'anchor_s': torch.tensor([-1.]), 'anchor_xyz': torch.zeros(1,3),
    }
    model = RoutingDDIM().eval()
    mpc = RoutingMPC(CosseratFGN(position_model="cv_residual", action_chunk=True, architecture=architecture).eval(),
                     risk_aware=False, latency_limit_ms=5000.)
    if architecture == 'v2':
        original_scores = mpc._scores

        def score_with_safer_expert(*args, **kwargs):
            score, risk, spread, future = original_scores(*args, **kwargs)
            assert len(score) == 7
            score[-1] = -10.
            return score, risk, spread, future

        monkeypatch.setattr(mpc, '_scores', score_with_safer_expert)
    nominal = np.zeros(24)
    calls = []
    def check(action, prediction):
        assert prediction.shape == (4, n, 3)
        calls.append(action)
        return 'native_fixture_sdf'
    fixture_sdf = cosserat_fgn.fixture_signed_distance
    sdf_shapes = []

    def record_sdf(positions, fixtures):
        sdf_shapes.append(positions.shape)
        return fixture_sdf(positions, fixtures)

    monkeypatch.setattr(cosserat_fgn, 'fixture_signed_distance', record_sdf)
    monkeypatch.setattr(routing_skills, 'fixture_signed_distance', record_sdf)
    result = choose_diffusion(model, torch.zeros(1, SKILL_CONDITION_SIZE), np.eye(3), mpc, state, nominal,
        stage='thread_send', bore_index=0, guard=check, generator=torch.Generator().manual_seed(2),
        deadline_ms=5000.)
    assert sdf_shapes == [((7 if architecture == 'v2' else 8), 8, n, 3)], sdf_shapes
    if architecture == 'v2':
        assert not calls and result.reason == 'expert_lower_cost'
    else:
        assert calls and result.reason == 'native_fixture_sdf'
    np.testing.assert_array_equal(result.action, nominal)


def test_recovery_target_survives_the_masked_action_boundary():
    from scripts.train_routing_skills import prepare_skill_windows

    samples = {
        'stage': ['thread_send', 'regrasp_and_recover'],
        'subgoal': [{'fixture_id': 'bore_0', 'center_xyz_m': [0, 0, 0], 'bore_axis_xyz': [0, 1, 0]}] * 2,
        'fixtures': [{'poses': {}, 'axes': {}}] * 2,
        'nodes_xyz': np.zeros((2, 17, 3)), 'nodes_vel': np.zeros((2, 17, 3)),
        'wrist_pos': np.zeros((2, 2, 3)), 'wrist_rot': np.broadcast_to([1, 0, 0, 0], (2, 2, 4)),
        'active_q': np.zeros((2, 2, 6)), 'per_finger_n': np.zeros((2, 2, 5)), 'palm_n': np.zeros((2, 2)),
        'expert_action': np.zeros((2, 24)), 'action_24d': np.zeros((2, 24)),
        'recovery': [None, ['replan']], 'failure': [None, None],
    }
    value = prepare_skill_windows({'radius': 0.005, 'Lg': 0.25}, samples)
    assert value['mask'][0, :3].tolist() == [True, False, False]
    assert value['risk_mask'][0, :3].tolist() == [True, False, False]
    assert value['risk'][0, 0]
    assert not value['risk_mask'][0, 1]

    from dh116.rl.routing_skills import LOCAL_RESIDUAL_LAYOUT

    local = prepare_skill_windows({'radius': 0.005, 'Lg': 0.25}, samples, action_layout=LOCAL_RESIDUAL_LAYOUT)
    assert local['actions'].shape == (1, 8, 7)
    assert local['noisy_actions'].shape == (1, 8, 7)
    assert not np.array_equal(local['noisy_condition'], local['condition'])
    assert local['delayed_observation'].tolist() == [False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='native RGB arrives on CUDA')
def test_stereo_observation_downsizes_cuda_rgb_and_keeps_actual_camera_calibration():
    from types import SimpleNamespace
    from dh116.rl.routing_skills import stereo_observation

    image = torch.full((3, 96, 128), 0.25, device='cuda:0')
    bore = SimpleNamespace(slot='bore_0', valid=True, center_m=np.zeros(3),
                           axis_xyz=np.array([0., 1., 0.]), confidence=0.9)
    wire = SimpleNamespace(tip_valid=False, tip_m=None, tip_tangent_xyz=None,
                           points_m=np.empty((0, 3)), valid=False, visible_length_m=0., confidence=0.)
    sensors = stereo_observation(
        left_rgb=image, right_rgb=image + 0.25, image_valid=np.ones(2, dtype=bool),
        intrinsics=np.array([[[80., 0., 64.], [0., 64., 48.], [0., 0., 1.]]] * 2),
        world_from_camera=np.array([np.eye(4)] * 2), wrist_pos=np.zeros((2, 3)),
        wrist_rot=np.array([[1., 0., 0., 0.]] * 2), active_q=np.zeros((2, 6)),
        stage='thread_send', slot='bore_0', estimate=SimpleNamespace(bores=(bore,), wire=wire),
    )
    assert sensors['left_rgb'].shape == (3, 64, 96)
    assert sensors['left_rgb'].dtype == np.uint8
    assert np.all(sensors['left_rgb'] == 64) and np.all(sensors['right_rgb'] == 128)
    assert sensors['image_valid'].tolist() == [True, True]
    np.testing.assert_allclose(sensors['intrinsics'][0, :2, 2], [.5, .5])


def test_local_wrist_rotvec_feed_round_trips_and_preserves_other_controls():
    from dh116.rl.routing_skills import apply_routing_residual, encode_routing_residual, world_to_fixture_frame

    direction = np.array([0.18, 0.95, 0.26])
    frame = world_to_fixture_frame(np.zeros(3), direction)
    anchor = Rotation.from_euler('xyz', [0.2, -0.3, 0.4]).as_matrix()
    wrist = anchor @ Rotation.from_euler('XYZ', [-0.31, 0.22, 0.49]).as_matrix()
    teacher = np.linspace(-0.28, 0.29, 24)
    # Only the right-hand wrist plus both fixture-axis feed channels are learned.
    nominal = np.r_[np.full(12, 0.15), teacher[12:15], np.zeros(3), np.full(3, -0.05), np.zeros(3)]
    encoded = encode_routing_residual(teacher, frame, wrist, anchor, rotation_increment_rad=0.016)
    decoded = apply_routing_residual(encoded, nominal, frame, wrist, anchor, rotation_increment_rad=0.016)
    assert encoded.shape == (7,)
    np.testing.assert_allclose(decoded[12:18], teacher[12:18], atol=2e-7)
    np.testing.assert_allclose(decoded[21:24], teacher[21:24], atol=2e-7)
    np.testing.assert_array_equal(decoded[:12], nominal[:12])
    np.testing.assert_array_equal(decoded[18:21], nominal[18:21])
    batch = torch.as_tensor(encoded, dtype=torch.float32).expand(8, 8, 7)
    result = apply_routing_residual(batch, nominal, frame, wrist, anchor, rotation_increment_rad=0.016)
    assert result.shape == (8, 8, 24)
    torch.testing.assert_close(result[0, -1], torch.from_numpy(decoded).float(), atol=2e-5, rtol=1e-4)


def test_r18_action_chunks_and_stereo_augmentation_stay_in_sensor_contract():
    from dh116.rl.routing_skills import (
        LOCAL_RESIDUAL_LAYOUT, SKILL_CONDITION_SIZE, STEREO_FIELDS, augment_routing_stereo, make_routing_skill,
    )

    condition = torch.zeros(2, SKILL_CONDITION_SIZE)
    chunk = make_routing_skill('chunk', action_layout=LOCAL_RESIDUAL_LAYOUT)
    actions, logits = chunk(condition)
    assert actions.shape == (2, 8, 7) and logits.shape == (2, 8)
    diffuser = make_routing_skill('diffusion', action_layout=LOCAL_RESIDUAL_LAYOUT)
    proposal = diffuser.propose(condition[:1], generator=torch.Generator().manual_seed(2))
    assert proposal.shape == (8, 8, 7) and torch.isfinite(proposal).all()
    cameras = torch.full((2, 3, 32, 32), 130, dtype=torch.uint8)
    sensors = dict(
        left_rgb=cameras, right_rgb=cameras, image_valid=torch.ones(2, 2, dtype=torch.bool),
        intrinsics=torch.eye(3).repeat(2, 2, 1, 1), world_from_camera=torch.eye(4).repeat(2, 2, 1, 1),
        proprio=torch.zeros(2, 30), subgoal=torch.zeros(2, 5), wire=torch.zeros(2, 13),
    )
    outputs = augment_routing_stereo(sensors, generator=torch.Generator().manual_seed(10))
    assert outputs.keys() == STEREO_FIELDS and cameras.unique().tolist() == [130]
    assert outputs['left_rgb'].dtype == torch.uint8 and not torch.equal(outputs['left_rgb'], cameras)
    torch.testing.assert_close(outputs['intrinsics'], sensors['intrinsics'])
    stereo = make_routing_skill('stereo', action_layout=LOCAL_RESIDUAL_LAYOUT)
    stereo_action, force = stereo(outputs)
    assert stereo_action.shape == (2, 8, 7) and force.shape == (2, 12)
    with pytest.raises(ValueError, match='privileged'):
        stereo(dict(outputs, contact_target=force))


def test_paired_skill_evaluation_keeps_clean_and_noisy_takeover_cases_distinct(tmp_path):
    from scripts.evaluate_routing import _summarize, _validate

    base = dict(board='horizontal_single_bore', split='unseen_board', seed=11, micro_seed=7601,
                micro_fixtures=1, micro_angle_profile='tabletop_v2', skill_takeover='thread_send')
    plan = dict(policies={'expert': None}, cases=[
        dict(base, id='send_clean', skill_perturbation='clean'),
        dict(base, id='send_noisy', skill_perturbation='noisy'),
    ])
    _validate(plan)
    rows, groups = _summarize(plan, tmp_path)
    assert len(rows) == len(groups) == 2
    assert {group['skill_perturbation'] for group in groups} == {'clean', 'noisy'}
    assert all(group['skill_takeover'] == 'thread_send' and group['verified_episodes'] == 0 for group in groups)
    plan['cases'][1]['micro_angle_profile'] = 'legacy'
    with pytest.raises(ValueError, match='mixes geometry profiles'):
        _validate(plan)


def test_stereo_unqualified_validation_preserves_provenance_and_group_isolation(tmp_path):
    import json

    from dh116.rl.routing_data import file_sha256
    from dh116.rl.routing_skills import LOCAL_RESIDUAL_LAYOUT
    from scripts.train_routing_skills import load_stereo_data

    def write(path, obj):
        path.write_text(json.dumps(obj) + '\n')
        return file_sha256(path)

    def fixture(name, seed):
        run = tmp_path / name
        native = run / 'native'
        native.mkdir(parents=True)
        file = 'stereo_skill_lane0.npz'
        rgb = np.full((1, 3, 16, 24), 140, dtype=np.uint8)
        np.savez(native / file, left_rgb=rgb, right_rgb=rgb, image_valid=np.ones((1, 2), dtype=bool),
                 intrinsics=np.zeros((1, 2, 3, 3)), world_from_camera=np.zeros((1, 2, 4, 4)),
                 proprio=np.zeros((1, 30)), subgoal=np.zeros((1, 5)), wire=np.zeros((1, 13)),
                 expert_local_action=np.zeros((1, 24)), expert_local_residual=np.zeros((1, 7)),
                 contact_target=np.zeros((1, 12)), control_step=np.array([10]))
        board_sha, calibration_sha = 'a' * 64, 'b' * 64
        frame_sha = write(native / 'stereo_frames.jsonl', {
            'stage': 'thread_send', 'physical_time_s': 1 / 6, 'trial': 0, 'env': 0, 'window': 10,
            'clock': {'simulation_time': 1 / 6, 'frame_id': 10, 'render_frame_number': 10},
            'observation': {'calibration_sha256': calibration_sha, 'bores': [{'valid': True, 'confidence': .95}]},
        })
        attempt_sha = write(run / 'attempt.json', {
            'board_spec_sha256': board_sha, 'seed': seed, 'collect_stereo_skills': True,
            'bundle_meta': {'wire_ei_n_m2': .009}, 'micro_seed': None, 'micro_fixtures': None,
            'trials': 1, 'num_envs': 1,
        })
        capture = dict(source='native_tiled_reader', file=file, sha256=file_sha256(native / file), samples=1,
                       trial=0, env_id=0, seed=seed, board_spec_sha256=board_sha, micro_seed=None,
                       micro_fixtures=None, ei=.009, calibration_sha256=calibration_sha)
        write(native / 'result.json', {
            'failure': None, 'close_mode': 'normal', 'ppo_updates': 0, 'lifetime_released_before_close': True,
            'acquisition': {'routing_control': {'stereo_skill_captures': [capture]},
                            'perception': {'frames_sha256': frame_sha, 'calibration_sha256': calibration_sha}},
        })
        write(native / 'source_freeze_audit.json', {
            'startup_checked': True, 'admissible': True, 'drift': [], 'attempt_sha256': attempt_sha,
        })
        write(run / 'process_exit.json', {'returncode': -11})
        write(native / 'app_close_returned.json', {'app_close_returned': True})
        return run

    fit, validation = fixture('fit', 51), fixture('validation', 52)
    settings = dict(stride=1, device='cpu', unqualified_train=(fit,), action_layout=LOCAL_RESIDUAL_LAYOUT)
    partitions, audit, sources = load_stereo_data([], [], [], unqualified_val=(validation,), **settings)
    assert audit['train']['origins'] == audit['val']['origins'] == 1
    assert partitions['val']['expert_local_residual'].shape == (1, 8, 7)
    assert [row['split'] for row in sources] == ['train', 'val']
    assert all(row['process_exit'] == -11 and not row['qualification'] for row in sources)
    assert not (validation / 'routing_receipt.json').exists()
    with pytest.raises(ValueError, match='shares a training initial condition'):
        load_stereo_data([], [], [], unqualified_val=(fit,), **settings)
    with pytest.raises(ValueError, match='overlaps a holdout'):
        load_stereo_data([], [], [52], unqualified_val=(validation,), **settings)


def test_recovery_calibration_chooses_threshold_for_next_window_events():
    from scripts.train_routing_skills import _best_recovery_threshold

    scores = np.array([.02, .04, .16, .20, .24, .65])
    labels = np.array([False, False, True, True, False, False])
    threshold = _best_recovery_threshold(scores, labels)
    assert threshold == pytest.approx(.16)
    predicted = scores >= threshold
    assert np.count_nonzero(predicted & labels) == 2
    assert np.count_nonzero(predicted) == 4
    assert _best_recovery_threshold(scores, np.zeros_like(labels)) is None


def test_recovery_requires_consecutive_windows_and_hysteresis():
    from dh116.rl.routing_skills import RoutingRecoveryGate

    gate = RoutingRecoveryGate()
    for step, signal in enumerate((True, False, True, True, True)):
        assert gate.update(step, 'thread_send', high=signal, keep=signal) == (step == 4)
    assert gate.update(5, 'thread_send', high=False, keep=True)
    assert gate.update(6, 'thread_send', high=False, keep=False)
    assert not gate.update(7, 'thread_send', high=False, keep=False)
    assert not gate.update(9, 'thread_send', high=True, keep=True)
    assert not gate.update(10, 'thread_send', high=True, keep=True)
    assert not gate.update(11, 'thread_bypass', high=True, keep=True)



def test_h8_validation_applies_the_same_recovery_debounce_as_deployment():
    from scripts.train_routing_skills import _confirmed_recovery_windows

    scores = np.array([.95, .80, .95, .70, .70, .70, .66, .30, .30])
    start = np.array([True, False, True, False, False, False, False, False, False])
    assert _confirmed_recovery_windows(scores, start, .70).tolist() == [
        False, False, False, False, True, True, True, True, False,
    ]



def test_h8_calibration_caps_persistent_false_positive_rate():
    from scripts.train_routing_skills import _best_confirmed_recovery_threshold, _confirmed_recovery_windows

    scores = np.full(12, .8)
    labels = np.arange(12) == 4
    known = np.ones(12, dtype=bool)
    start = np.arange(12) == 0
    threshold = _best_confirmed_recovery_threshold(scores, labels, known, start)
    selected = _confirmed_recovery_windows(scores, start, threshold)
    assert not selected[~labels].any()


def test_r21_guidance_descends_real_fgn_cost_without_privileged_features():
    from functools import partial

    from test_core_cosserat_fgn import _state
    from dh116.rl.cosserat_fgn import CosseratFGN
    from dh116.rl.routing_skills import (
        PhysicsGuidance, apply_routing_residual, diffusion_sensor_state, world_to_fixture_frame,
    )

    torch.manual_seed(21)
    raw = _state()
    state = {key: value for key, value in raw.items()
             if key not in ('per_finger_n', 'palm_n', 'contact_normal', 'anchor_s', 'anchor_xyz')}
    with pytest.raises(ValueError, match='privileged'):
        diffusion_sensor_state(dict(state, per_finger_n=raw['per_finger_n']))
    sensors = diffusion_sensor_state(state)
    for key in ('per_finger_n', 'palm_n', 'contact_normal'):
        assert not sensors[key].count_nonzero()
    assert sensors['pad_contact_proximity'].max() > 0
    model = CosseratFGN(architecture='v2', position_model='cv_residual', action_chunk=True).eval()
    frame = torch.as_tensor(world_to_fixture_frame([0., 0., 0.], [0., 1., 0.]), dtype=torch.float32)
    decode = partial(apply_routing_residual, nominal=torch.zeros(24), frame=frame,
                     right_wrist_rot=torch.eye(3), right_anchor_rot=torch.eye(3))
    with torch.no_grad():
        guidance = PhysicsGuidance(model, sensors, decode, bore_index=0, stage='thread_send')
    blocks = torch.zeros(3, 8, 7, requires_grad=True)
    cost = guidance.cost(blocks)
    gradient, = torch.autograd.grad(cost.sum(), blocks)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 1e-6
    assert gradient[:, 1:].abs().max() > 1e-6
    refined = guidance.step(blocks, 0.075)
    assert torch.isfinite(refined).all() and not refined.requires_grad
    assert (guidance.cost(refined) < cost).all()


def test_r21_guided_batch_encodes_once_and_keeps_native_guard():
    from functools import partial
    from time import perf_counter

    from test_core_cosserat_fgn import _state
    from dh116.rl.cosserat_fgn import CosseratFGN
    from dh116.rl.routing_mpc import RoutingMPC
    from dh116.rl.routing_skills import (
        LOCAL_RESIDUAL_LAYOUT, SKILL_CONDITION_SIZE, RoutingDDIM, apply_routing_residual, choose_diffusion,
    )

    torch.manual_seed(22)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    raw = _state(81)
    sensors = {key: value.to(device) for key, value in raw.items()
               if key not in ('per_finger_n', 'palm_n', 'contact_normal', 'anchor_s', 'anchor_xyz')}
    model = CosseratFGN(architecture='v2', position_model='cv_residual', action_chunk=True).eval().to(device)
    actor = RoutingDDIM(action_layout=LOCAL_RESIDUAL_LAYOUT).eval().to(device)
    mpc = RoutingMPC(model, latency_limit_ms=5000.)
    frame = torch.eye(3, device=device)
    base = torch.zeros(24, device=device)
    condition = torch.zeros(1, SKILL_CONDITION_SIZE, device=device)
    decode = partial(apply_routing_residual, nominal=base, frame=frame, right_wrist_rot=frame, right_anchor_rot=frame)
    encodes = []
    handle = model.rod_encoder.register_forward_pre_hook(lambda *_: encodes.append(True))
    calls = []
    def guard(action, prediction):
        assert np.isfinite(prediction).all()
        calls.append(action)
        return 'native_fixture_sdf'
    try:
        result = choose_diffusion(
            actor, condition, frame, mpc, sensors, np.zeros(24), stage='thread_send',
            bore_index=0, guard=guard, decode_chunk=decode, nominal_tensor=base,
            generator=torch.Generator(device=device).manual_seed(4),
            mode='physics_guided_diffusion', started_at=perf_counter(),
        )
    finally:
        handle.remove()
    assert len(encodes) == 1 and result.candidates == 7
    np.testing.assert_array_equal(result.action, np.zeros(24))
    assert all(parameter.grad is None for parameter in model.parameters())
    pure = choose_diffusion(
        actor, condition, frame, None, sensors, np.zeros(24), stage='thread_send', bore_index=0,
        guard=guard, decode_chunk=decode, nominal_tensor=base,
        generator=torch.Generator(device=device).manual_seed(4), mode='unguided_diffusion', deadline_ms=5000.,
    )
    assert pure.reason == 'native_fixture_sdf' and calls
    np.testing.assert_array_equal(pure.action, np.zeros(24))



@pytest.mark.skipif(not torch.cuda.is_available(), reason='guided replay requires CUDA')
def test_r21_guided_cuda_replay_uses_live_scene_in_the_decision_budget():
    from time import perf_counter

    from test_core_cosserat_fgn import _state
    from dh116.rl.cosserat_fgn import CosseratFGN
    from dh116.rl.routing_mpc import RoutingMPC
    from dh116.rl.routing_skills import (
        LOCAL_RESIDUAL_LAYOUT, SKILL_CONDITION_SIZE, RoutingDDIM, _guided_cuda_payload,
    )

    device = torch.device('cuda:0')
    torch.manual_seed(21)
    raw = _state(81)
    observation = {key: value.to(device) for key, value in raw.items()
                   if key not in ('per_finger_n', 'palm_n', 'contact_normal', 'anchor_s', 'anchor_xyz')}
    world = CosseratFGN(architecture='v2', position_model='cv_residual', action_chunk=True).eval().to(device)
    diffusion = RoutingDDIM(action_layout=LOCAL_RESIDUAL_LAYOUT).eval().to(device)
    mpc = RoutingMPC(world)
    frame = torch.eye(3, device=device)
    controls = (torch.zeros(24, device=device), frame, frame, frame)
    condition = torch.zeros(1, SKILL_CONDITION_SIZE, device=device)
    durations = []
    payloads = []
    for i in range(10):
        start = perf_counter()
        payload, _ = _guided_cuda_payload(
            diffusion, mpc, observation, condition, controls, stage='thread_send', bore_index=0,
            active_pegs=(), expect_crossing=False, generator=torch.Generator(device=device).manual_seed(43),
        )
        payloads.append(payload.cpu())
        if i >= 2:
            durations.append((perf_counter() - start) * 1000.)
        if i == 0:
            observation['nodes_xyz'] = observation['nodes_xyz'] + .004
    assert len(mpc.guidance_graphs) == 1 and all(mpc.guidance_graphs.values())
    assert torch.isfinite(payloads[-1]).all()
    assert not torch.equal(payloads[0], payloads[1])
    assert np.percentile(durations, 95) < 16.7, durations


def test_r22_guided_bore_buffer_has_outward_gradient_before_contact():
    from dh116.rl.routing_skills import _guided_bore_penalty

    sdf = torch.full((2, 2, 3, 6), .010)
    sdf[0, 0, 1, 4] = .00520
    sdf[1, 0, 1, 4] = .00540
    sdf[:, 0, 1, 5] = .00510
    sdf.requires_grad_()
    penalty = _guided_bore_penalty(sdf, .005, bore_index=0)
    gradient, = torch.autograd.grad(penalty.sum(), sdf)

    assert penalty[0] > 0. and penalty[1] == 0.
    assert gradient[0, 0, 1, 4] < 0.
    assert gradient.count_nonzero() == 1


def test_r22_noisy_guidance_bounds_each_reverse_step_more_tightly():
    from dh116.rl.routing_skills import PhysicsGuidance

    actions = torch.ones(2, 8, 7)
    clean = object.__new__(PhysicsGuidance)
    noisy = object.__new__(PhysicsGuidance)
    clean.noisy_observation = False
    noisy.noisy_observation = True
    clean.cost = noisy.cost = lambda proposed: proposed.square().flatten(1).sum(-1)

    for last in (False, True):
        clean_refined = clean.denoise_step(actions, last=last)
        noisy_refined = noisy.denoise_step(actions, last=last)
        assert (clean_refined < noisy_refined).all()
        assert (noisy_refined < actions).all()
        clean_displacement = (actions - clean_refined).flatten(1).norm(dim=-1)
        noisy_displacement = (actions - noisy_refined).flatten(1).norm(dim=-1)
        assert (noisy_displacement < 0.7 * clean_displacement).all()


def test_r22_guided_send_objective_feeds_past_nominal_exposure():
    from dh116.rl.routing_skills import GUIDED_HANDOFF_RESERVE_M, _diffusion_feed_loss

    # The learned trajectory has reached the nominal 30 mm exposure.
    state = {'nodes_xyz': torch.tensor([[[0., .034, 0.]]])}
    positions = torch.tensor([[[[0., .034, 0.]]]], requires_grad=True)
    fixture = torch.zeros(13)
    fixture[10] = .002
    axis = torch.tensor([0., 1., 0.])
    normal = _diffusion_feed_loss(positions, state, fixture, axis, 'thread_send')
    guided = _diffusion_feed_loss(
        positions, state, fixture, axis, 'thread_send', exposure_margin_m=GUIDED_HANDOFF_RESERVE_M,
    )
    gradient, = torch.autograd.grad(guided.sum(), positions)

    assert normal.item() == 0. and guided.item() > 0.
    assert gradient[0, -1, -1, 1] < 0.



def test_guided_ddim_guides_all_four_reverse_steps():
    from dh116.rl.routing_skills import CHUNK_HORIZON, RoutingDDIM, SKILL_CONDITION_SIZE

    calls = []

    class Guide:
        def denoise_step(self, local, *, last):
            calls.append(last)
            return local

    model = RoutingDDIM().eval()
    model.propose(torch.zeros(1, SKILL_CONDITION_SIZE), candidates=1, guidance=Guide(),
                  initial_noise=torch.zeros(1, CHUNK_HORIZON, model.action_dim))
    assert calls == [False, False, False, True]


def test_guided_action_chunk_keeps_live_grip_and_rechecks_live_sweep():
    from dh116.rl.routing_skills import GuidedRoutingHorizon

    plan = GuidedRoutingHorizon()
    axes = np.array([0., 1., 0.])
    nominal = np.zeros(24)
    nominal[:12] = .25
    nominal[12:15] = [.18, -.3, -.12]
    nominal[18:21] = [.05, 0., -.05]
    proposed = np.full((2, 24), .4)
    forecasts = np.full((2, 4, 81, 3), .0001)
    plan.start(24, ('thread_send', 'bore_0'), (proposed, forecasts))
    nodes = np.full((81, 3), .035)
    verified = []

    def guard(action, future):
        verified.append((action, future))
        return 'native_bore_sweep' if len(verified) == 2 else None

    action, reason = plan.take(25, ('thread_send', 'bore_0'), nominal, axes, nodes, guard)
    assert reason == 'applied'
    np.testing.assert_array_equal(action[:12], nominal[:12])
    np.testing.assert_array_equal(action[18:21], nominal[18:21])
    np.testing.assert_allclose(action[12:15], [.18, .4, -.12])
    np.testing.assert_allclose(verified[0][1], np.broadcast_to(nodes + .0001, (4, 81, 3)))
    assert plan.take(26, ('thread_send', 'bore_0'), nominal, axes, nodes, guard)[1] == 'native_bore_sweep'
    assert not plan.ready(27, ('thread_send', 'bore_0'))
    plan.start(30, ('thread_send', 'bore_0'), (proposed, forecasts))
    assert not plan.ready(31, ('thread_send', 'bore_1'))
    assert not plan.ready(32, ('thread_send', 'bore_0'))



def test_guided_shield_brake_preserves_live_grip_and_stops_feed():
    from dh116.rl.routing_skills import guided_hold_action

    nominal = np.linspace(-.4, .4, 24)
    axis = np.array([.6, .8, 0.])
    brake = guided_hold_action(nominal, axis)
    np.testing.assert_array_equal(brake[:12], nominal[:12])
    np.testing.assert_array_equal(brake[18:21], nominal[18:21])
    np.testing.assert_allclose(brake[12:15] @ axis, 0., atol=1e-15)
    np.testing.assert_allclose(np.cross(brake[12:15], axis), np.cross(nominal[12:15], axis))
    np.testing.assert_array_equal(brake[15:18], 0.)
    np.testing.assert_array_equal(brake[21:24], 0.)


def test_guided_horizon_hard_limit_applies_only_to_executed_prefix():
    from dh116.rl.routing_skills import _diffusion_bore_clear

    intrusion = torch.zeros(3, 8, 4)
    intrusion[0, 7, 1] = .003
    intrusion[1, 2, 0] = .000151
    intrusion[2, 0, 1] = .00015
    assert _diffusion_bore_clear(intrusion, guided=True).tolist() == [True, False, True]
    assert _diffusion_bore_clear(intrusion, guided=False).tolist() == [False, False, True]


def test_guided_physics_proposal_begins_at_zero_and_skips_denoiser():
    from dh116.rl.routing_skills import RoutingDDIM, SKILL_CONDITION_SIZE, CHUNK_HORIZON

    states = []

    class Guide:
        def denoise_step(self, local, *, last):
            states.append(local[-1].clone())
            return local + .01

    actor = RoutingDDIM().eval()
    proposed = actor.propose(torch.zeros(1, SKILL_CONDITION_SIZE), candidates=2,
                             guidance=Guide(), physics_candidate=True)
    assert proposed.shape == (3, CHUNK_HORIZON, actor.action_dim)
    for index, state in enumerate(states):
        torch.testing.assert_close(state, torch.full_like(state, .01 * index))
    torch.testing.assert_close(proposed[-1], torch.full_like(proposed[-1], .04))


def test_guided_shield_tries_measured_recenter_retreat_then_hold():
    from dh116.rl.routing_skills import guided_shield_primitives, resolve_guided_action

    grip = np.full(12, .2)
    nodes = np.array([[0., -.15, 0.], [.001, -.07, 0.], [.0025, .001, 0.]])
    primitives = tuple(guided_shield_primitives(
        grip, nodes, np.zeros_like(nodes), np.array([0., .08, .15]),
        left_grasp_s=0., right_grasp_s=.08, bore_center=np.zeros(3),
        bore_axis=np.array([0., 1., 0.]), wrist_step_m=.004,
    ))
    assert [p[0] for p in primitives] == [
        'guided_shield_recenter', 'guided_shield_retreat', 'guided_shield_retreat_side_positive',
        'guided_shield_retreat_side_negative', 'guided_shield_retreat_axial', 'guided_shield_hold',
    ]
    for _, proposed, forecast in primitives:
        np.testing.assert_array_equal(proposed[:12], grip)
        np.testing.assert_array_equal(proposed[18:], 0.)
        assert forecast.dtype == np.float64 and forecast.shape[1:] == nodes.shape
        assert np.linalg.norm(proposed[15:18]) <= 1. + 1.e-12
    np.testing.assert_allclose(primitives[0][1][15:18], [-.5, 0., 0.], atol=1e-14)
    assert primitives[1][1][16] < -.90
    assert primitives[2][1][17] * primitives[3][1][17] < 0.
    np.testing.assert_allclose(primitives[4][1][15:18], [0., -1., 0.], atol=1e-14)
    np.testing.assert_array_equal(primitives[-1][1][12:], 0.)

    def guard(action, _forecast):
        return 'native_bore_sweep' if not action[16] else None

    action, reason, rejected = resolve_guided_action(primitives, guard)
    assert reason == 'guided_shield_retreat'
    assert rejected == {'guided_shield_recenter': 'native_bore_sweep'}
    np.testing.assert_allclose(action, primitives[1][1])
    action, reason, rejected = resolve_guided_action(primitives, lambda *_: 'native_bore_sweep')
    assert reason == 'guided_shield_stop'
    assert len(rejected) == len(primitives)
    np.testing.assert_array_equal(action, np.zeros(24))


def test_guided_progress_requires_in_bore_centered_wire_and_keeps_fallbacks():
    from dh116.rl.routing_skills import guided_shield_primitives

    options = dict(left_grasp_s=0., right_grasp_s=.08, bore_center=np.zeros(3),
                   bore_axis=np.array([0., 1., 0.]), bore_half_thickness_m=.003, wrist_step_m=.004)
    rod = np.array([[0., -.15, 0.], [0., -.07, 0.], [.001, .001, 0.]])
    def propose(nodes):
        return list(guided_shield_primitives(np.zeros(12), nodes, np.zeros_like(nodes),
                                             np.array([0., .08, .15]), **options))

    proposals = propose(rod)
    reason, command, _ = proposals[0]
    assert reason == 'guided_shield_progress'
    assert .25 <= command[16] <= .35
    assert command[15] < 0. and command[13] > 0.
    assert proposals[1][0] == 'guided_shield_recenter' and proposals[1][1][16] == 0.
    exited = np.array([[0., -.15, 0.], [0., .012, 0.], [.006, .017, 0.]])
    assert propose(exited)[0][0] == 'guided_shield_progress'
    for offset in ([.003, 0., 0.], [0., -.012, 0.], [0., .049, 0.]):
        assert all(row[0] != 'guided_shield_progress' for row in propose(rod + offset))


def test_guided_batch_bore_prescreen_skips_only_witnessed_candidates():
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing_mpc import bore_sweep_sample_clear, predict_bore_motion_clear
    from dh116.rl.routing_skills import resolve_guided_action

    bore = BoreSpec(center_m=(0., 0., 0.), axis_xyz=(0., 1., 0.), inner_radius_m=.008, axial_thickness_m=.006)
    nodes = np.array([[0., -.006, 0.], [0., -.002, 0.], [0., .002, 0.], [0., .006, 0.]])
    bad = (nodes + [.004, 0., 0.])[None]
    clear = (nodes + [.001, 0., 0.])[None]
    assert bore_sweep_sample_clear(nodes, np.concatenate((bad, clear)), (bore,), .005).tolist() == [False, True]

    exact = []
    def final(_action, proposal):
        exact.append(proposal)
        return None if predict_bore_motion_clear(nodes, proposal, (bore,), .005) else 'native_bore_sweep'

    _action, reason, failed = resolve_guided_action(
        [('bad', np.zeros(24), bad), ('safe', np.zeros(24), clear)],
        final, prefilter=lambda p: bore_sweep_sample_clear(nodes, p, (bore,), .005),
    )
    assert reason == 'safe' and failed == {'bad': 'native_bore_sweep_sample'} and len(exact) == 1



def test_guided_shield_allows_physical_clearance_inside_virtual_margin():
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing_mpc import predict_bore_motion_clear
    from dh116.rl.routing_skills import guided_shield_primitives, resolve_guided_action

    bore = BoreSpec(center_m=(0., 0., 0.), axis_xyz=(0., 1., 0.), inner_radius_m=.008, axial_thickness_m=.006)
    # Straight segment through the actual bore with .1 mm radial clearance.
    nodes = np.array([[.0029, -.008, 0.], [.0029, .008, 0.]])
    assert predict_bore_motion_clear(nodes, nodes, (bore,), .005)
    assert not predict_bore_motion_clear(nodes, nodes, (bore,), .0054)
    primitives = guided_shield_primitives(
        np.zeros(12), nodes, np.zeros_like(nodes), np.array([0., .016]),
        left_grasp_s=0., right_grasp_s=.012, bore_center=np.zeros(3),
        bore_axis=np.array([0., 1., 0.]), wrist_step_m=.004,
    )

    def physical_guard(action, forecast):
        if action[12:].any():
            return 'native_fixture_sdf'
        return None if predict_bore_motion_clear(nodes, forecast, (bore,), .005) else 'native_bore_sweep'

    action, reason, _ = resolve_guided_action(primitives, physical_guard)
    assert reason == 'guided_shield_hold'
    np.testing.assert_array_equal(action, np.zeros(24))


def test_guided_approach_slows_feed_until_tip_can_clear_aperture():
    from dh116.rl.routing_skills import _guided_approach_commands

    cmd = torch.zeros((1, 8, 24))
    cmd[..., 13] = -.15
    cmd[..., 15] = .07
    cmd[..., 16] = .25
    fixtures = torch.zeros((1, 6, 13))
    fixtures[0, 4, [4, 8, 10]] = torch.tensor([1., .008, .005])
    state = dict(fixtures=fixtures, material=torch.tensor([[.005]]),
                 nodes_xyz=torch.tensor([[[.004, -.012, 0.]]]))
    limited = _guided_approach_commands(cmd, state, 0)
    torch.testing.assert_close(limited[..., 13], cmd[..., 13])
    torch.testing.assert_close(limited[..., 15], cmd[..., 15])
    assert not limited[..., 16].count_nonzero()
    state['nodes_xyz'][0, 0, 0] = 0.
    torch.testing.assert_close(_guided_approach_commands(cmd, state, 0), cmd)
    state['nodes_xyz'][0, 0] = torch.tensor([.004, .020, 0.])
    torch.testing.assert_close(_guided_approach_commands(cmd, state, 0), cmd)

def test_guided_feed_uses_the_rod_inside_the_bore_after_the_tip_emerges():
    from dh116.rl.routing_skills import _guided_approach_commands

    command = torch.zeros((1, 8, 24))
    geometry = torch.zeros((1, 6, 13))
    geometry[0, 4, [4, 8, 10]] = torch.tensor([1., .008, .003])
    # A free end beyond the exit can droop laterally even when the bore is clear.
    points = torch.tensor([[[0., -.01, 0.], [0., .008, 0.], [.012, .022, 0.]]])
    state = dict(fixtures=geometry, material=torch.tensor([[.005]]), nodes_xyz=points)
    centered = _guided_approach_commands(command, state, 0)
    assert (centered[..., 16] >= .12).all()
    assert (centered[..., 13] >= .07).all()

    retreat = command.clone()
    retreat[..., 16] = -.20
    backed = _guided_approach_commands(retreat, state, 0)
    torch.testing.assert_close(backed[..., 16], retreat[..., 16])

    state['nodes_xyz'] = points + torch.tensor([.004, 0., 0.])
    blocked = _guided_approach_commands(command, state, 0)
    assert not blocked[..., 12:18].any()

def test_guided_compact_left_support_lifts_before_it_enters_the_fixture_envelope():
    from dh116.rl.routing_skills import _guided_approach_commands

    command = torch.zeros((1, 8, 24))
    fixtures = torch.zeros((1, 6, 13))
    fixtures[0, 4, [4, 8, 10]] = torch.tensor([1., .008, .003])
    fixtures[0, 1, [2, 6, 9]] = torch.tensor([.578, 1., .045])
    state = dict(fixtures=fixtures, material=torch.tensor([[.005]]),
                 nodes_xyz=torch.tensor([[[0., -.025, 0.], [0., -.008, 0.]]]),
                 wrist_pos=torch.tensor([[[0., 0., .528], [0., 0., .55]]]))
    corrected = _guided_approach_commands(command, state, 0)
    assert (corrected[..., 14] > .1).all()
    state['wrist_pos'][0, 0, 2] = .55
    assert not _guided_approach_commands(command, state, 0)[..., 14].any()
    state['wrist_pos'][0, 0, 2] = .528
    fixtures[0, 1, 9] = .155
    assert not _guided_approach_commands(command, state, 0)[..., 14].any()



def test_guided_ranks_padded_bore_witnesses_before_exact_guard(monkeypatch):
    from test_core_cosserat_fgn import _state
    from dh116.physics.bore import BoreSpec
    from dh116.rl import routing_skills as skills
    from dh116.rl.routing_mpc import bore_sweep_sample_clear

    class Actor:
        action_layout = skills.LEGACY_ACTION_LAYOUT

        def propose(self, _condition, **kwargs):
            assert kwargs['physics_candidate']
            return torch.zeros(7, skills.CHUNK_HORIZON, 24)

    class MPC:
        latency_limit_ms = 5000.
        risk_aware = True
        calibration = {}

        def __init__(self):
            from dh116.rl.cosserat_fgn import CosseratFGN

            self.model = CosseratFGN(architecture='v2', position_model='cv_residual', action_chunk=True)

    # The actual cable is clear. The first padded forecast hits the bore wall,
    # while the second proposal moves the same four ensemble members inward.
    bore = BoreSpec(center_m=(0., 0., 0.), axis_xyz=(0., 1., 0.), inner_radius_m=.008, axial_thickness_m=.006)
    nodes = np.stack((np.full(81, .0027), np.linspace(-.015, .015, 81), np.zeros(81)), axis=-1)
    moved = np.repeat(np.stack((nodes + [.0003, 0., 0.], nodes - [.0004, 0., 0.]))[:, None], 4, axis=1)
    assert bore_sweep_sample_clear(nodes, moved.reshape(-1, 81, 3), (bore,), .005).all()
    rows = np.zeros((2, 5 + skills.GUIDED_EXECUTION_WINDOWS * 24 + 4 * 81 * 3 * skills.GUIDED_EXECUTION_WINDOWS),
                    dtype=np.float32)
    rows[:, :3] = 1.
    rows[:, 5 + 15] = [0.10, 0.20]
    start = 5 + skills.GUIDED_EXECUTION_WINDOWS * 24
    rows[:, start:start + 4 * 81 * 3] = moved.reshape(2, -1)
    monkeypatch.setattr(skills, '_rank_diffusion_candidates', lambda *args, **kwargs: (torch.from_numpy(rows), .012))

    exact_calls = []
    prefilter_calls = []

    def exact(action, forecast):
        exact_calls.append((action[15], forecast.shape))
        return None

    def prefilter(forecasts):
        prefilter_calls.append(forecasts.shape)
        return bore_sweep_sample_clear(nodes, forecasts, (bore,), .0054)

    raw = _state(81)
    sensors = {key: value for key, value in raw.items()
               if key not in ('per_finger_n', 'palm_n', 'contact_normal', 'anchor_s', 'anchor_xyz')}
    result = skills.choose_diffusion(
        Actor(), torch.zeros(1, skills.SKILL_CONDITION_SIZE), torch.eye(3), MPC(), sensors, np.zeros(24),
        stage='thread_send', bore_index=0, guard=exact, mode='physics_guided_diffusion',
        bore_prefilter=prefilter,
    )
    assert prefilter_calls == [(8, 81, 3)]
    assert len(exact_calls) == 1
    assert exact_calls[0][0] == pytest.approx(.20)
    assert exact_calls[0][1] == (4, 81, 3)
    assert result.applied and result.action[15] == pytest.approx(.20)



def test_guided_graph_eager_fallback_builds_proximity_from_raw_sensors(monkeypatch):
    from types import SimpleNamespace

    from test_core_cosserat_fgn import _state
    from dh116.rl import routing_skills as skills

    class MissingGraph(dict):
        def __contains__(self, key):
            return True

        def __getitem__(self, key):
            return None

    model = SimpleNamespace(action_dim=7)
    model.propose = lambda *_args, **_kwargs: torch.zeros(7, skills.CHUNK_HORIZON, 7)

    observed = []

    def guidance(_model, sensors, _decode, **_kwargs):
        observed.append(sensors)
        return None

    monkeypatch.setattr(skills, 'PhysicsGuidance', guidance)
    monkeypatch.setattr(skills, '_rank_diffusion_candidates', lambda *_args, **_kwargs: (torch.zeros(2, 5), .01))
    raw = _state(81)
    sensors = {key: value for key, value in raw.items()
               if key not in ('per_finger_n', 'palm_n', 'contact_normal', 'anchor_s', 'anchor_xyz')}
    mpc = SimpleNamespace(model=None, guidance_graphs=MissingGraph(), calibration={})
    basis = torch.eye(3)
    controls = torch.zeros(24), basis, basis, basis
    skills._guided_cuda_payload(
        model, mpc, sensors, torch.zeros(1, skills.SKILL_CONDITION_SIZE), controls,
        stage='thread_send', bore_index=0, active_pegs=(), expect_crossing=False, generator=None,
    )
    actual, = observed
    expected = skills.diffusion_sensor_state(sensors)
    assert actual.keys() == expected.keys()
    assert 'pad_contact_proximity' not in sensors
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_guided_compact_rescue_certifies_a_right_only_escape():
    from dh116.rl.routing_skills import guided_shield_primitives, resolve_guided_action

    stations = np.linspace(0., 1., 81)
    nodes = np.column_stack((np.full(81, .002), stations - .9, np.zeros(81)))
    grip = np.full(12, .12)
    primitives = guided_shield_primitives(
        grip, nodes, np.zeros_like(nodes), stations, left_grasp_s=.43, right_grasp_s=.85,
        bore_center=np.zeros(3), bore_axis=np.array([0., 1., 0.]), bore_lateral=np.array([1., 0., 0.]),
        wrist_step_m=.25 / 60., bore_half_thickness_m=.002, compact_rescue_only=True,
    )

    def guard(command, forecast):
        np.testing.assert_array_equal(command[:12], grip)
        np.testing.assert_array_equal(command[12:15], np.zeros(3))
        assert np.linalg.norm(command[15:18]) <= 1.
        assert forecast.shape == (2, 81, 3)
        return 'native_bore_sweep' if np.linalg.norm(command[15:18]) < .65 else None

    chosen, reason, rejected = resolve_guided_action(primitives, guard)
    assert reason.startswith('guided_shield_retreat_compact_')
    assert np.any(chosen[15:18])
    assert all(value == 'native_bore_sweep' for value in rejected.values())


def test_guided_soft_overhang_centers_upward_while_advancing_before_the_inlet():
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing_mpc import predict_bore_motion_clear
    from dh116.rl.routing_skills import guided_shield_primitives, resolve_guided_action

    axis = np.array([0., 1., 0.])
    bore = BoreSpec(center_m=(0., 0., 0.), axis_xyz=tuple(axis), inner_radius_m=.008, axial_thickness_m=.004)
    stations = np.linspace(0., .15, 4)
    nodes = np.array([[0., -.15, 0.], [0., -.10, 0.], [0., -.055, -.0005], [0., -.008, -.0035]])

    def select(positions):
        return resolve_guided_action(
            guided_shield_primitives(
                np.zeros(12), positions, np.zeros_like(positions), stations,
                left_grasp_s=.04, right_grasp_s=.05, bore_center=np.zeros(3), bore_axis=axis,
                wrist_step_m=.004, bore_half_thickness_m=.002,
            ),
            lambda action, proposal: (None if predict_bore_motion_clear(positions, proposal, (bore,), .005)
                                      else 'native_bore_sweep'),
        )

    action, _reason, _ = select(nodes)
    assert action[16] > 0. and action[17] > 0.
    level = nodes.copy()
    level[:, 2] = nodes[-1, 2]
    action, _reason, _ = select(level)
    assert action[16] == 0.


def test_stalled_soft_overhang_bounds_the_sag_fan_without_losing_slow_feed():
    from dh116.rl.routing_skills import guided_shield_primitives

    nodes = np.array([[0., -.13, 0.], [0., -.09, 0.], [0., -.04, -.001], [0., -.009, -.004]])
    primitives = tuple(guided_shield_primitives(
        np.zeros(12), nodes, np.zeros_like(nodes), np.linspace(0., .15, 4),
        left_grasp_s=.02, right_grasp_s=.05, bore_center=np.zeros(3), bore_axis=np.array([0., 1., 0.]),
        bore_half_thickness_m=.002, wrist_step_m=.004, stalled_recenter=True,
    ))
    advancing = [action for _, action, _ in primitives if action[16] > 0.]
    assert len(advancing) <= 3
    assert any(0. < action[16] <= .13 and action[17] > 0. for action in advancing)
    assert any(np.all(action[12:] == 0.) for _, action, _ in primitives)


def test_compact_escape_fan_skips_near_duplicate_wrist_steps():
    from dh116.rl.routing_skills import guided_shield_primitives

    stations = np.linspace(0., 1., 81)
    nodes = np.column_stack((np.full(81, -.0039875), stations - .9, np.zeros(81)))
    wrist_step_m = .004
    primitives = guided_shield_primitives(
        np.zeros(12), nodes, np.zeros_like(nodes), stations,
        left_grasp_s=.43, right_grasp_s=.85, bore_center=np.zeros(3), bore_axis=np.array([0., 1., 0.]),
        bore_lateral=np.array([1., 0., 0.]), bore_half_thickness_m=.002,
        wrist_step_m=wrist_step_m, compact_rescue_only=True,
    )
    steps = np.stack([action[15:18] * wrist_step_m for _, action, _ in primitives])
    assert np.count_nonzero(np.linalg.norm(steps - [.004, 0., 0.], axis=1) < .000025) == 1
    assert np.any(steps[:, 0] < -.0039)


def test_guided_soft_overhang_can_use_slower_feed_when_first_sweep_is_rejected():
    from dh116.rl.routing_skills import guided_shield_primitives, resolve_guided_action

    nodes = np.array([[0., -.13, 0.], [0., -.09, 0.], [0., -.04, -.001], [0., -.009, -.004]])
    checked = []
    def guard(action, forecast):
        checked.append(action)
        # A fixture guard may reject the higher-speed translation envelope.
        return 'native_fixture_sdf' if action[16] > .20 else None

    action, reason, _ = resolve_guided_action(
        guided_shield_primitives(
            np.zeros(12), nodes, np.zeros_like(nodes), np.linspace(0., .15, 4),
            left_grasp_s=.02, right_grasp_s=.05, bore_center=np.zeros(3), bore_axis=np.array([0., 1., 0.]),
            bore_half_thickness_m=.002, wrist_step_m=.004,
        ),
        guard,
    )
    assert len(checked) >= 2 and 0. < action[16] <= .20
    assert action[17] > 0. and reason != 'guided_shield_stop'


def test_nonprogress_escapes_require_exact_sweep_without_progress_prefilter():
    from dh116.rl.routing_skills import resolve_guided_action

    axis = np.array([0., 1., 0.])
    nodes = np.array([[[0., .01, .1], [0., .02, .1]]])
    progress, retreat, recenter = np.zeros((3, 24))
    progress[16], retreat[16], recenter[15] = .3, -.4, .2
    sampled = []
    exact = []

    def prefilter(forecasts):
        sampled.extend(forecasts)
        return np.zeros(len(forecasts), dtype=bool)

    def guard(action, forecast):
        exact.append(action)
        return 'native_bore_sweep' if action is retreat else None

    action, reason, rejected = resolve_guided_action(
        (('advance', progress, nodes), ('retreat', retreat, nodes), ('recenter', recenter, nodes)),
        guard, prefilter=prefilter, progress_axis=axis,
    )

    assert len(sampled) == 1
    np.testing.assert_array_equal(exact, [retreat, recenter])
    np.testing.assert_array_equal(action, recenter)
    assert reason == 'recenter'
    assert rejected == {'advance': 'native_bore_sweep_sample', 'retreat': 'native_bore_sweep'}


def test_sdk_pull_table_contacts_use_lane_owner_not_solver_substep():
    from dh116.rl.routing import _sdk_pull_table_loads

    # Identical substep IDs in the two lanes must not transfer a loaded
    # working-span node on lane 0 onto the free tail in lane 1.
    capture = {
        'env_ids': torch.tensor([0, 1, 1]),
        'indices': torch.tensor([[1, 2, 4], [0, 0, 4], [2, 2, 5]]),
        'normal_force': torch.tensor([.12, .24, .48]),
    }
    material = np.array([[0., .10, .23], [0., .11, .24]])
    loads = _sdk_pull_table_loads(capture, 4, material, (0, 1))
    np.testing.assert_allclose(loads[0], [(.23, .01)], atol=1.e-8)
    np.testing.assert_allclose(loads[1], [(0., .02)], atol=1.e-8)


def test_left_feed_follow_reduces_as_anchor_slips_or_fixture_gap_closes():
    from dh116.rl.routing import _left_feed_follow_gain

    assert _left_feed_follow_gain(.003, .30) == 1.
    short = _left_feed_follow_gain(.003, .17)
    loaded = _left_feed_follow_gain(.0065, .30)
    assert 0. < loaded < short < 1.
    assert _left_feed_follow_gain(.0075, .17) <= loaded


def test_soft_pull_lift_is_bounded_and_targets_working_clearance_only():
    from dh116.rl.routing import _soft_pull_lift_target

    assert _soft_pull_lift_target(0., .002) == 0.
    assert _soft_pull_lift_target(.018, .220) == 0.
    assert .015 <= _soft_pull_lift_target(.018, .003) <= .025
    assert _soft_pull_lift_target(.018, .019) < _soft_pull_lift_target(.018, .003)


def test_left_fixture_keepout_follows_shifted_board_sdf():
    from dh116.rl.routing import _left_fixture_keepout
    from dh116.rl.routing_mpc import NativeRightWristGuard

    hand = dict(spacing=.001, origin=np.zeros(3), values=np.zeros((1, 1, 1)))
    fixture = dict(name='pegboard', spacing=.005, origin=np.full(3, -.010),
                   values=np.zeros((3, 3, 3)), static_pose=([.4, 0., .6], [0., 0., 0., 1.]))

    def board_sdf(points):
        excess = np.abs(points) - [.010, .3, .2]
        return np.linalg.norm(excess.clip(min=0.), axis=1) + np.minimum(excess.max(axis=1), 0.)

    guard = NativeRightWristGuard([hand], [fixture], (), .005, refine_fixtures=True,
                                  analytic_board_sdf=board_sdf)
    pose = np.array([[.417, 0., .6, 1., 0., 0., 0.]])
    speed = _left_fixture_keepout(guard, pose)
    assert speed[0] > .1
    np.testing.assert_allclose(speed[1:], 0.)
    pose[0, 0] += .015
    np.testing.assert_array_equal(_left_fixture_keepout(guard, pose), np.zeros(3))


def test_material_span_reserve_can_preserve_upstream_grasp():
    from dh116.rl.routing import _fit_routing_material_span

    grips = np.array([[0., -.20, .55], [0., .23, .55]])
    default = _fit_routing_material_span(grips, .45)
    guarded = _fit_routing_material_span(grips, .45, move_right_first=True, reserve_m=.032)
    np.testing.assert_array_equal(default, grips)
    np.testing.assert_array_equal(guarded[0], grips[0])
    assert np.linalg.norm(guarded[1] - guarded[0]) <= .418 + 1.e-12


def test_practical_bore_guard_certifies_minor_wall_rub_but_rejects_deep_interference():
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing_mpc import bore_sweep_sample_clear, predict_bore_motion_clear

    bore = BoreSpec(center_m=(0., 0., 0.), axis_xyz=(0., 1., 0.),
                    inner_radius_m=.008, axial_thickness_m=.004)
    safe = np.column_stack((np.full(21, .00335), np.linspace(-.025, .025, 21), np.zeros(21)))
    blocked = safe.copy()
    blocked[:, 0] = .005
    candidates = np.stack((safe, blocked))
    assert not predict_bore_motion_clear(safe, safe, (bore,), .005)
    assert bore_sweep_sample_clear(safe, candidates, (bore,), .005,
                                   penetration_limit_m=.00125).tolist() == [True, False]
    assert predict_bore_motion_clear(safe, safe, (bore,), .005, penetration_limit_m=.00125)
    assert not predict_bore_motion_clear(safe, blocked, (bore,), .005, penetration_limit_m=.00125)


def test_cooperative_feed_follows_the_upstream_material_without_reversing_on_retreat():
    from dh116.rl.routing_skills import guided_shield_primitives

    station = np.linspace(0., 1., 81)
    nodes = np.column_stack((np.full(81, .001), .35 * station - .34, np.zeros(81)))
    moves = dict((reason, (action, prediction)) for reason, action, prediction in guided_shield_primitives(
        np.zeros(12), nodes, np.zeros_like(nodes), station,
        left_grasp_s=.25, right_grasp_s=.85, bore_center=np.zeros(3), bore_axis=np.array([0., 1., 0.]),
        bore_half_thickness_m=.002, wrist_step_m=.004, left_feed_direction=np.array([.6, .8, 0.]),
    ))
    progress, forecast = moves['guided_shield_progress']
    assert progress[12] > 0. and progress[13] > 0. and progress[16] > 0.
    assert forecast[-1, 20, 0] > nodes[20, 0]
    assert not moves['guided_shield_retreat_axial'][0][12:15].any()


def test_practical_qualification_keeps_legacy_diagnostic_failures_visible():
    from dh116.rl.routing import classify_routing_completion

    facts = dict(task_completed=True, physical_failure=None,
                 required_pegs=('peg_0', 'peg_1'), required_bores=('bore_0', 'bore_1'),
                 peg_retained={'peg_0': True, 'peg_1': True},
                 peg_contact_windows={'peg_0': 8, 'peg_1': 5},
                 bore_threaded={'bore_0': True, 'bore_1': True},
                 bore_held_extension_m={'bore_0': .034, 'bore_1': .028},
                 left_slip_samples=12, left_slip_exceeded=True,
                 peak_bore_m=.00016, work_table_n=.014, work_clearance_mm=-.1)
    outcome = classify_routing_completion(**facts)
    assert outcome['practical_pass'] and not outcome['diagnostic_strict_pass']
    assert set(outcome['diagnostic_strict_failures']) == {
        'left_anchor_slip_exceeded', 'bore_penetration_exceeded_0p15mm',
        'working_wire_not_clear_of_table_during_pull',
    }
    incomplete = dict(facts, bore_held_extension_m={'bore_0': .034})
    assert not classify_routing_completion(**incomplete)['practical_pass']
    dropped = dict(facts, peg_retained={'peg_0': False, 'peg_1': True})
    assert not classify_routing_completion(**dropped)['practical_pass']
    assert not classify_routing_completion(**dict(facts, physical_failure='wire_dropped'))['practical_pass']

def test_multibore_relay_uses_latest_measured_grasp_and_preserves_previous_routes():
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['two_peg_two_bore']
    plan = plan_board_route(board, wire_length_m=1.2, anchor_station_m=.538)
    pose = np.array([[.52, -.06, .56, 1., 0., 0., 0.], [.51, .214, .58, 1., 0., 0., 0.]])
    controller = SingleLaneRoutingExpert(
        0, board, plan, start_mode='tabletop', wire_length_m=1.2, wire_radius_m=.005,
        anchor_poses_wxyz=pose, initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
    )
    live = {name: {'base_pos': pose[i, :3], 'base_rot': np.eye(3)}
            for i, name in enumerate(('left', 'right'))}
    nodes = np.column_stack((np.full(81, .514621), np.linspace(-.86, .34, 81), np.full(81, .605)))
    controller.ledger.set_initial_anchors(.54, 1.164)
    controller._capture_relay_grasp(nodes, live, .54, 1.164)
    np.testing.assert_allclose(
        live['right']['base_pos'] + live['right']['base_rot'] @ controller.air_regrasp_pivots[1],
        [.514621, .304, .605],
    )
    controller.stage = 'thread_pull'
    controller.completed_pegs.append('peg_0')
    controller.completed_bores.append('bore_0')
    controller.subgoal_idx = 2
    controller._enter('route_peg', 10., live)
    assert controller.stage == 'fixture_relay'
    controller._step_fixture_relay(
        10., 0., nodes, live, live, {'left_total_n': .6},
        {'bore_0': {'threaded': False}}, right_mesh_poses=None,
    )
    assert controller.done
    assert controller.failure_reason == 'prior_fixture_lost_during_relay'
    assert controller.completed_bores == ['bore_0']



def test_terminal_tail_reserve_tracks_fixture_geometry_without_moving_nominal_grips():
    from dataclasses import replace

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import _terminal_tail_station

    boards = preset_routing_boards()
    for name in ('one_peg_one_bore', 'one_peg_one_bore_compact'):
        board = boards[name]
        bore, peg = board.bores[0].bore, board.pegs[0]
        nominal = _terminal_tail_station(peg, bore, 1., .0125, 0.)
        assert nominal == pytest.approx(.925)
        turned = replace(bore, axis_xyz=(-.26, .92, .29))
        raised = replace(turned, center_m=(*turned.center_m[:2], turned.center_m[2] + .07))
        a = _terminal_tail_station(peg, turned, 1., .0125, 0.)
        b = _terminal_tail_station(peg, raised, 1., .0125, 0.)
        c = _terminal_tail_station(peg, raised, 1., .0125, .018)
        assert .87 < c < b <= a < nominal


def test_angled_bore_escape_rotates_the_free_tail_and_advances_inside_the_chamfer_approach():
    from dh116.rl.routing_skills import guided_shield_primitives

    station = np.linspace(0., 1., 81)
    axis = np.array([-.3, .9, .2])
    axis /= np.linalg.norm(axis)
    direction = Rotation.from_rotvec([0., 0., .95]).apply(axis)
    tip = -.006 * axis
    nodes = tip + (station - 1.)[:, None] * direction
    commands = list(guided_shield_primitives(
        np.ones(12)*.25, nodes, np.zeros_like(nodes), station,
        left_grasp_s=.45, right_grasp_s=.9, bore_center=np.zeros(3), bore_axis=axis,
        bore_half_thickness_m=.002, wrist_step_m=.004, adapt_tip_axis=True,
        right_wrist_pos=nodes[-10], right_anchor_rot=np.eye(3), right_wrist_rot=np.eye(3),
    ))
    reason, action, prediction = commands[0]
    assert reason == 'guided_shield_align_tip_axis'
    assert np.linalg.norm(action[21:24]) > 0
    assert (prediction[-1, -1] - prediction[-1, -3]) @ axis > (nodes[-1] - nodes[-3]) @ axis
    assert (prediction[-1, -1] - nodes[-1]) @ axis > .0002
    np.testing.assert_array_equal(action[:12], np.full(12, .25))


def test_tabletop_capture_shortens_the_long_wire_span_without_consuming_left_reserve():
    from dh116.rl.routing import _tabletop_capture_targets

    assert _tabletop_capture_targets(1., .0125) == pytest.approx((.1375, -.0625))
    right, left = _tabletop_capture_targets(1.2, .015)
    assert left == pytest.approx(-.0625)
    assert .095 <= right <= .115
    assert right - left > .150



def test_short_peg_support_moves_left_grip_without_pulling_back_the_exposed_tip():
    from dh116.rl.routing_skills import guided_shield_primitives

    station = np.linspace(0., 1., 81)
    nodes = np.column_stack((np.zeros(81), .6 * station - .57, np.full(81, .004)))
    cmds = list(guided_shield_primitives(
        np.zeros(12), nodes, np.zeros_like(nodes), station, left_grasp_s=.3, right_grasp_s=.9,
        bore_center=np.zeros(3), bore_axis=np.array([0., 1., 0.]), bore_half_thickness_m=.002,
        wrist_step_m=.004, left_peg_support=np.array([-.22, 0., .14]),
    ))
    reason, command, forecast = cmds[0]
    assert reason == 'guided_shield_support_peg'
    assert command[12] < 0. and command[14] > 0.
    np.testing.assert_array_equal(command[15:18], np.zeros(3))
    np.testing.assert_allclose(forecast[:, -1], np.broadcast_to(nodes[-1], (2, 3)))




def test_long_wire_palm_seating_search_holds_when_second_digit_catches():
    from dh116.rl.routing import _power_seat_phase_offset_m

    spacing = .015
    first = _power_seat_phase_offset_m(0., .40, spacing, .4, 1)
    assert -spacing / 2. <= first < 0.
    assert _power_seat_phase_offset_m(first, .74, spacing, .4, 2) == first
    assert _power_seat_phase_offset_m(first, .74, spacing, 0., 1) == first
    last = _power_seat_phase_offset_m(first, 1.10, spacing, .4, 1)
    assert 0. < last <= spacing / 2.




def test_oblique_tip_alignment_can_advance_at_standoff_without_crossing_the_lip():
    from dh116.rl.routing_skills import guided_shield_primitives

    station = np.linspace(0., 1., 81)
    axis = np.array([-.3, .93, .2])
    axis /= np.linalg.norm(axis)
    direction = Rotation.from_rotvec([0., 0., 1.]).apply(axis)
    nodes = -.035 * axis + (station - 1.)[:, None] * direction
    moves = list(guided_shield_primitives(
        np.zeros(12), nodes, np.zeros_like(nodes), station, left_grasp_s=.4, right_grasp_s=.9,
        bore_center=np.zeros(3), bore_axis=axis, bore_half_thickness_m=.002, wrist_step_m=.004,
        adapt_tip_axis=True, right_wrist_pos=nodes[-10], right_wrist_rot=np.eye(3), right_anchor_rot=np.eye(3),
    ))
    tag, _, forecast = moves[0]
    assert tag == 'guided_shield_align_tip_axis'
    assert nodes[-1] @ axis < forecast[-1, -1] @ axis < -.002



def test_rgb_routing_control_blocks_missing_geometry_and_never_substitutes_simulator_state():
    from types import SimpleNamespace
    from dh116.rl.routing import _rgb_routing_control

    visible = np.ones((81, 3))
    bore = object()
    peg = object()
    valid = SimpleNamespace(wire_nodes_m=visible, bores={'bore_0': bore}, tip_m=visible[-1],
                            pegs={'peg_0': peg}, visual_partial=True)
    result, status = _rgb_routing_control(valid, 81, requires_fixtures=True)
    assert status == 'stereo_partial'
    assert result.wire_nodes_m is visible
    assert result.bores['bore_0'] is bore and result.pegs['peg_0'] is peg
    invalid = SimpleNamespace(**(vars(valid) | {'bores': {}}))
    assert _rgb_routing_control(invalid, 81, requires_fixtures=True) == (None, 'stereo_unavailable')
    assert _rgb_routing_control(None, 81, requires_fixtures=False) == (None, 'stereo_unavailable')
    assert _rgb_routing_control(invalid, 81, requires_fixtures=False)[0].wire_nodes_m is visible


def test_wide_markerless_routing_configuration_accepts_both_boards():
    from types import SimpleNamespace
    from dh116.rl.routing import _wide_routing_control_options

    for board, profile in [('one_peg_one_bore', 'orange'), ('one_peg_one_bore', 'black_on_dark'),
                           ('one_peg_one_bore_compact', 'compact_markerless')]:
        options = SimpleNamespace(board=board, perception_mode='stereo_closed_loop',
                                  stereo_dlo_checkpoint='v81.pt', stereo_dlo_collect=None,
                                  stereo_appearance=profile, stereo_dlo_size='1280x720',
                                  stereo_baseline_m=.16)
        assert _wide_routing_control_options(options) is None
        options.stereo_baseline_m = .08
        assert '0.16' in _wide_routing_control_options(options)


def test_stereo_control_uses_visual_wire_stations_and_fixture_poses_in_the_guard():
    from dataclasses import replace
    from types import SimpleNamespace

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import _rgb_material_contacts, _rgb_wrist_guard

    station = np.linspace(0., 1., 81)
    wire = np.column_stack((np.full(81, .54), station - .5, np.full(81, .56)))
    pads = {'left': {'pocket': wire[30]}, 'right': {'thumb': wire[64], 'index': wire[65]}}
    solver = dict(left_station_m=.18, right_thumb_station_m=.28, right_index_station_m=.29,
                  left_total_n=1., right_thumb_n=1., right_index_n=1.)
    observed = _rgb_material_contacts(solver, pads, wire, station)
    assert observed['left_station_m'] == station[30]
    assert observed['right_thumb_station_m'] == station[64]
    assert observed['right_index_station_m'] == station[65]
    assert solver['left_station_m'] == .18

    board = preset_routing_boards()['one_peg_one_bore']
    bore, peg = board.bores[0].bore, board.pegs[0]
    visual_bore = replace(bore, center_m=(.51, .49, .57))
    visual_peg = replace(peg, center_m=(.42, .19, .59))
    identity = np.array([0., 0., 0., 1.])
    meshes = ({'name': 'bore_0', 'static_pose': (bore.center_m, identity)},
              {'name': 'peg_0', 'static_pose': (peg.center_m, identity)})
    native = SimpleNamespace(bores=(bore,), fixtures=((bore.center_m, np.eye(3), 'bore_sdf'),
                                                      (peg.center_m, np.eye(3), 'peg_sdf')))
    guard = _rgb_wrist_guard(native, meshes, {'bore_0': visual_bore}, {'peg_0': visual_peg}, [1., 0., 0.])
    assert guard.bores == (visual_bore,)
    np.testing.assert_allclose(guard.fixtures[0][0], visual_bore.center_m)
    np.testing.assert_allclose(guard.fixtures[1][0], visual_peg.center_m)
    assert native.bores == (bore,)


def test_stereo_peg_seating_requires_measured_contact_and_an_inboard_crossing_on_the_observed_side():
    from types import SimpleNamespace

    from dh116.rl.routing import _rgb_peg_seat_contact

    peg = SimpleNamespace(center_m=(.42, .18, .58), pass_side='above', radius_m=.019)
    crossing = {'crossing_xyz_m': [.48, .18, .596], 'depth_margin_m': .045}
    assert _rgb_peg_seat_contact(crossing, peg, .005, .3)
    assert not _rgb_peg_seat_contact(crossing, peg, .005, 0.)
    assert not _rgb_peg_seat_contact(crossing | {'depth_margin_m': .002}, peg, .005, .3)
    assert not _rgb_peg_seat_contact(crossing | {'crossing_xyz_m': [.48, .18, .564]}, peg, .005, .3)


def test_fixture_barrier_passes_outward_translation_from_motion_buffer_only():
    from dh116.rl.routing_mpc import NativeRightWristGuard

    hand = dict(spacing=.001, origin=np.zeros(3), values=np.zeros((1, 1, 1)))
    board = dict(name='pegboard', spacing=.005, origin=np.zeros(3),
                 values=np.zeros((3, 3, 3)), static_pose=([.41, 0., .6], [0., 0., 0., 1.]))
    guard = NativeRightWristGuard([hand], [board], (), .005, refine_fixtures=True,
                                  analytic_board_sdf=lambda p: p[:, 0])
    wrist = np.array([.412, 0., .6])
    q = np.zeros((2, 6))
    action = np.zeros(24)
    nodes = np.array([[0., 0., .6], [0., .1, .6]])
    kwargs = dict(nominal=action.copy(), nodes=nodes, right_mesh_poses=np.array([[*wrist, 1., 0., 0., 0.]]),
                  q=q, pos=np.array([wrist, wrist]), angles=np.zeros((2, 3)), q_low=-1., q_high=1.,
                  anchor_pos=wrist, anchor_rot=np.eye(3), mount_limit=1., wrist_rate=.24,
                  angular_limit=1., bore_axis=np.array([0., 1., 0.]), spatial=True, allow_fixture_escape=True)
    action[15] = .5
    assert guard.verify(action, nodes, **kwargs) is None
    assert guard.verify(action, None, **kwargs) == 'native_bore_sweep'
    action[15] = -.5
    assert guard.verify(action, nodes, **kwargs) == 'native_fixture_sdf'


def test_guided_takeover_waits_for_touch_and_does_not_revert_owned_wrist_to_nominal():
    from types import SimpleNamespace
    from dh116.rl.routing import _guided_wrist_authority

    expert = SimpleNamespace(done=False, start_mode='tabletop', peak_bore_conservative_upper_m=0.,
                             send_staged=False, guided_owned_stage=None)
    touch = dict(left_total_n=3., right_thumb_n=.3, right_index_n=.3)
    assert not _guided_wrist_authority('thread_send', expert, touch)
    expert.send_staged = True
    lost_digit = touch | {'right_thumb_n': .035}
    assert not _guided_wrist_authority('thread_send', expert, lost_digit)
    assert _guided_wrist_authority('thread_send', expert, touch)
    expert.guided_owned_stage = 'thread_send'
    assert _guided_wrist_authority('thread_send', expert, lost_digit)


def test_flexible_terminal_grasp_shortens_tail_without_retargeting_nominal_board():
    from dataclasses import replace
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import _terminal_tail_station

    board = preset_routing_boards()['one_peg_one_bore']
    bore = replace(board.bores[0].bore, axis_xyz=(-.26, .92, .29))
    compliant = _terminal_tail_station(board.pegs[0], bore, 1., .0125, .019, short_overhang=True)
    assert .055 <= 1. - compliant <= .075 + 1e-9


def test_r41_tactile_pinching_moves_toward_loaded_pad_without_driving_into_table():
    import numpy as np

    from dh116.rl.routing import _rgb_pinch_local_correction

    pad = {'thumb': np.array([.01, .02, .01]), 'index': np.array([-.01, .02, -.01])}
    previous = np.zeros(3)
    touching_thumb = _rgb_pinch_local_correction(previous, pad, [.42, .01], .1, tabletop=True)
    assert .0001 < touching_thumb[0] <= .001
    assert touching_thumb[2] == 0.
    np.testing.assert_array_equal(
        _rgb_pinch_local_correction(touching_thumb, pad, [.6, .8], .2, tabletop=True), touching_thumb)
    touching_index = _rgb_pinch_local_correction(previous, pad, [.01, .42], .1, tabletop=False)
    assert touching_index[0] < 0. and touching_index[2] < 0.


def test_r41_bypass_authority_waits_for_release_and_certified_retreat():
    from types import SimpleNamespace

    from dh116.rl.routing import _guided_wrist_authority

    stage = 'thread_bypass'
    expert = SimpleNamespace(guided_owned_stage=None, done=False, peak_bore_conservative_upper_m=0.,
                             bypass_guided_ready=False)
    load = dict(left_total_n=.8, right_thumb_n=.3, right_index_n=.2, right_other_n=0.)
    assert not _guided_wrist_authority(stage, expert, load)
    clear = dict(load, right_thumb_n=0., right_index_n=0.)
    assert not _guided_wrist_authority(stage, expert, clear)
    expert.bypass_guided_ready = True
    assert _guided_wrist_authority(stage, expert, clear)
    expert.guided_owned_stage = stage
    assert _guided_wrist_authority(stage, expert, load)


def test_r42_soft_single_board_uses_normal_tabletop_capture_height():
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['one_peg_one_bore']
    poses = np.array([[.72, -.06, .380, 1., 0., 0., 0.], [.72, .10, .456, 1., 0., 0., 0.]])
    expert = SingleLaneRoutingExpert(
        0, board, plan_board_route(board), start_mode='tabletop', wire_length_m=1., wire_radius_m=.005,
        anchor_poses_wxyz=poses, initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
        routing_gate_mode='practical', soft_wire_lift_m=.024,
    )
    pads = {side: {'base_pos': poses[i, :3], 'base_rot': np.eye(3),
                   'pocket': np.array([.60, -.06, .325])}
            for i, side in enumerate(('left', 'right'))}
    contacts = {'table_n': 1., 'left_total_n': 0., 'right_thumb_n': 1., 'right_index_n': 1.,
                'right_thumb_station_m': .70, 'right_index_station_m': .70,
                'left_station_m': None, 'fixture_loads_n': {}}
    wire = np.column_stack((np.full(81, .60), np.linspace(-.5, .5, 81), np.full(81, .325)))
    expert._enter('pickup_raise_for_power', 0., pads)
    expert.step(2., wire, pads, contacts)
    assert expert.stage == 'pickup_raise_for_power'
    assert expert.cmd_pos[1, 2] > poses[1, 2] + .055
    wire[:, 2] = .338
    expert.step(2.02, wire, pads, contacts)
    assert expert.stage == 'airborne_power_wrap'
    assert 'tabletop_low_dual_capture' not in expert.events



def test_r42_tactile_lift_recovers_after_lost_load_without_chasing_no_contact():
    from dh116.rl.routing import _rgb_tactile_lift_step

    rise, filtered = 0.012, .65
    first, filtered = _rgb_tactile_lift_step(rise, filtered, .070, [.06, .75])
    assert rise < first < .013
    rise = first
    for _ in range(20):
        rise, filtered = _rgb_tactile_lift_step(rise, filtered, .070, [0., 0.])
    stopped, _ = _rgb_tactile_lift_step(rise, filtered, .070, [0., 0.])
    assert rise == stopped
    for _ in range(40):
        rise, filtered = _rgb_tactile_lift_step(rise, filtered, .070, [.55, .60])
    assert stopped + .020 < rise <= .070


def test_r43_wide_pickup_aperture_and_unilateral_correction():
    import numpy as np

    from dh116.rl.routing import TABLETOP_PINCH_OPEN_RAD, _rgb_pickup_open_q, _rgb_unilateral_step

    opened = _rgb_pickup_open_q(0, 1.)
    assert opened[0] < TABLETOP_PINCH_OPEN_RAD[0, 0] - .08
    assert opened[2] < TABLETOP_PINCH_OPEN_RAD[0, 2] - .10
    pads = {'thumb': np.array([.02, 0., .30]), 'index': np.array([0., 0., .30])}
    np.testing.assert_allclose(_rgb_unilateral_step(pads, [.18, .06]), [.006, 0., 0.])
    assert _rgb_unilateral_step(pads, [.18, .09]) is None
    assert _rgb_unilateral_step(pads, [.14, .00]) is None


def test_r43_micro_lift_requires_clear_measured_pads_force_gap_and_visible_displacement():
    import numpy as np

    from dh116.rl.routing import _rgb_micro_lift_gate

    def pads(gap, z):
        return {'thumb': np.array([gap/2, 0., z]), 'index': np.array([-gap/2, 0., z])}
    assert _rgb_micro_lift_gate(pads(.004, .326), .30, 8, [None, None], [None, None]) == 'empty_pad_gap'
    assert _rgb_micro_lift_gate(pads(.010, .316), .30, 8, [.305, None], [.321, None]) == 'pads_not_clear'
    assert _rgb_micro_lift_gate(pads(.010, .326), .30, 7, [.305, None], [.321, None]) == 'bilateral_load_not_sustained'
    assert _rgb_micro_lift_gate(pads(.010, .326), .30, 8, [.305, None], [.310, None]) == 'visible_wire_did_not_rise'
    assert _rgb_micro_lift_gate(pads(.010, .326), .30, 8, [None, None], [None, None]) == 'visual_uncertain'
    assert _rgb_micro_lift_gate(pads(.010, .326), .30, 8, [.305, None], [.321, None]) == 'verified'


def test_r44_pickup_carry_preserves_verified_joint_target_and_has_bounded_relief():
    import numpy as np
    from dh116.rl.routing import _rgb_verified_carry_q

    verified = np.array([.415, .035, .788, .026, .026, .026])
    seated = _rgb_verified_carry_q(verified, verified, [1.43, 1.68], .07)
    np.testing.assert_allclose(seated, verified)
    moving = _rgb_verified_carry_q(verified, verified, [2.2, 2.4], .5)
    np.testing.assert_allclose(moving, verified)
    high = verified.copy()
    for _ in range(90):
        high = _rgb_verified_carry_q(high, verified, [8., 8.], .8)
    assert verified[2]-.028-1.e-9 <= high[2] < verified[2]
    assert 0 < high[1] < verified[1]



def test_r45_pinch_deadband_holds_when_sufficient_and_releases_on_either_jaw():
    import numpy as np
    from dh116.rl.routing import _rgb_verified_carry_q

    q = np.array([.408,.041,.751,.9,.9,.9])
    for loads in ((1.4,1.8),(1.01,1.3)):
        np.testing.assert_array_equal(_rgb_verified_carry_q(q,q,loads,.24),q)
    earlier = _rgb_verified_carry_q(q,q,(6.,1.4),0.)
    assert earlier[1] < q[1] and earlier[2] <= q[2]
    higher = _rgb_verified_carry_q(q,q,(1.1,.6),.24)
    assert higher[2] > q[2] and higher[1] == q[1]



def test_r48_wider_low_force_grasp_checks_available_optical_lift():
    import numpy as np
    from dh116.rl.routing import _rgb_micro_lift_gate

    pads = {'thumb':np.array([0.,0.,.335]), 'index':np.array([.0187,0.,.335])}
    assert _rgb_micro_lift_gate(pads,.30,16,(.31,None),(.33,None),low_force_capture=True) == 'verified'
    assert _rgb_micro_lift_gate(pads,.30,16,(None,None),(None,None),low_force_capture=True) == 'visual_uncertain'
    assert _rgb_micro_lift_gate(pads,.30,6,(.31,None),(.33,None),low_force_capture=True) != 'verified'


def test_r46_light_touch_allows_opposition_and_overload_releases_immediately():
    import numpy as np
    from dh116.rl.routing import _rgb_pickup_closing_q

    opened = np.array([.19,.016,.52,.026,.026,.026])
    closed = np.array([.397,.029,.723,.026,.026,.026])
    actual = opened.copy()
    for _ in range(50):
        actual = _rgb_pickup_closing_q(actual,closed,(.17,.04))
    assert abs(actual[0]-closed[0]) < .002
    assert actual[2] > opened[2]
    protected = _rgb_pickup_closing_q(actual,closed,(1.3,1.5))
    np.testing.assert_array_equal(protected[1:3],actual[1:3])
    assert _rgb_pickup_closing_q(actual,closed,(1.3,4.))[2] < actual[2]


def test_r46_open_descent_floor_and_contact_brake_do_not_command_downward_motion():
    import numpy as np
    from dh116.rl.routing import _rgb_pickup_descent_z

    # The low finger pad is measured at 6 mm over the table. Its still
    # descending command must floor before physical pad clearance is lost.
    z, brake = _rgb_pickup_descent_z(.39,.42,.306,.30,0.)
    assert z >= .417 and not brake
    z, brake = _rgb_pickup_descent_z(.39,.42,.306,.30,.46)
    assert z >= .420 and brake


def test_r47_optical_dropout_is_local_to_the_tactile_pickup():
    from dh116.rl.routing import _rgb_pickup_tactile_only

    assert _rgb_pickup_tactile_only('pickup_tactile_close', [.42,.12,.41])
    assert _rgb_pickup_tactile_only('pickup_micro_lift_verify', [.42,.12,.41])
    assert not _rgb_pickup_tactile_only('pickup_tactile_close', None)
    assert _rgb_pickup_tactile_only('pickup_descend', [.42,.12,.41], descending=True)
    for stage in ('pickup_descend','airborne_power_wrap','thread_send'):
        assert not _rgb_pickup_tactile_only(stage, [.42,.12,.41])


def test_r47_capture_height_uses_the_measured_jaw_drop_and_never_descends_on_contact():
    import numpy as np
    from dh116.rl.routing import _rgb_closure_height, _rgb_verified_carry_q

    # Nominal capture is too high for this open jaw arrangement.
    first = _rgb_closure_height(.440,.440,.332,.300,0.)
    assert .438 <= first < .440
    assert _rgb_closure_height(.440,.440,.332,.300,.45) >= .440
    assert _rgb_closure_height(.400,.420,.303,.300,0.) >= .421
    q = np.array([.397,.039,.741,.028,.028,.028])
    nominal = _rgb_verified_carry_q(q,q,[1.25,1.3],.7)
    ready = _rgb_verified_carry_q(q,q,[1.25,1.3],.7,handoff=True)
    np.testing.assert_array_equal(nominal,q)
    assert np.all(ready[1:3]>q[1:3])
    assert _rgb_verified_carry_q(ready,q,[1.7,4.0],.8,handoff=True)[2]<ready[2]


def test_r47_autonomous_send_velocity_reduces_when_the_measured_pinch_weakens():
    import numpy as np
    from dh116.rl.routing import _bounded_rgb_send_action

    action = np.ones(24)*.8
    axis = np.array([0.,1.,0.])
    normal = _bounded_rgb_send_action(action,axis,(1.52,1.38))
    weak = _bounded_rgb_send_action(action,axis,(.13,1.38))
    np.testing.assert_array_equal(weak[:12],action[:12])
    assert 0. < normal[16] <= .26
    assert weak[16] == 0. and weak[13] == 0.
    assert np.linalg.norm(normal[21:24]) <= .09
    assert np.linalg.norm(weak[21:24]) == 0.
    np.testing.assert_array_equal(action,np.full(24,.8))

    import torch
    batch = torch.as_tensor(np.tile(action,(2,8,1)))
    projected = _bounded_rgb_send_action(batch,torch.as_tensor(axis),(.13,1.38))
    np.testing.assert_allclose(projected[1,7].numpy(),weak,atol=1.e-10)


def test_r47_projected_escape_forecasts_the_limited_action():
    import numpy as np
    from dh116.rl.routing import _bounded_rgb_send_action
    from dh116.rl.routing_skills import guided_shield_primitives

    axis = np.array([0.,1.,0.])
    s = np.linspace(0.,1.,81)
    cable = np.column_stack((np.full_like(s,.524),s-.55,np.full_like(s,.575)))
    projected = tuple(guided_shield_primitives(
        np.zeros(12),cable,np.zeros_like(cable),s,left_grasp_s=.42,right_grasp_s=.93,
        bore_center=np.array([.515,.48,.575]),bore_axis=axis,wrist_step_m=.004,
        project_action=lambda cmd:_bounded_rgb_send_action(cmd,axis,(.18,.21)),
    ))
    assert any(np.linalg.norm(cmd[15:18])>0. for _,cmd,_ in projected)
    for _,cmd,forecast in projected:
        np.testing.assert_allclose(forecast[-1,-1]-cable[-1],.004*cmd[15:18],atol=1.e-10)


def test_r47_palm_approach_lifts_before_crossing_the_cable():
    import numpy as np
    from dh116.rl.routing import _rgb_palm_approach

    approach = np.array([.62,-.07,.37])
    start = np.array([.75,-.10,.38])
    first, phase = _rgb_palm_approach(start,approach,0)
    assert phase == 0 and first[2] > start[2]
    np.testing.assert_array_equal(first[:2],start[:2])
    raised = np.array([.75,-.10,.44])
    across, phase = _rgb_palm_approach(raised,approach,phase)
    assert phase == 1 and across[0] < raised[0] and across[2] >= raised[2]
    aligned = np.array([.621,-.070,.44])
    touch, phase = _rgb_palm_approach(aligned,approach,phase)
    assert phase == 2 and approach[2] < touch[2] < aligned[2]


def test_r47_early_rgb_send_requires_the_optical_tip_to_be_near_the_bore():
    import numpy as np
    from dh116.rl.routing import _rgb_air_send_ready

    origin = np.array([.51,.48,.57])
    axis = np.array([0.,1.,0.])
    assert _rgb_air_send_ready(origin+[.007,-.018,.008],origin,axis,(1.,1.))
    assert not _rgb_air_send_ready(origin+[.040,-.018,.008],origin,axis,(1.,1.))
    assert not _rgb_air_send_ready(origin+[.007,-.018,.008],origin,axis,(.02,1.))

def test_r48_wide_grasp_requires_ten_cleared_bilateral_windows():
    import numpy as np

    from dh116.rl.routing import _rgb_micro_lift_gate

    pads = {'thumb': np.array([.50,.15,.327]), 'index': np.array([.52,.15,.327])}
    assert _rgb_micro_lift_gate(pads,.30,10,(None,None),(None,None),low_force_capture=True) == 'visual_uncertain'
    assert _rgb_micro_lift_gate(pads,.30,10,(.30,None),(.303,None),low_force_capture=True) == 'visible_wire_did_not_rise'
    assert _rgb_micro_lift_gate(pads,.30,9,(None,None),(None,None),low_force_capture=True) != 'visual_uncertain'
    pads['index'][2] = .306
    assert _rgb_micro_lift_gate(pads,.30,10,(None,None),(None,None),low_force_capture=True) != 'visual_uncertain'


def test_r48_fk_handoff_approaches_from_below_and_stops_rising_on_palm_load():
    import numpy as np

    from dh116.rl.routing import _rgb_fk_handoff_point, _rgb_underhand_approach

    grip = np.array([.52,.14,.402])
    left_desk = np.array([.518,-.062,.305])
    right_desk = np.array([.52,.137,.305])
    point = _rgb_fk_handoff_point(grip,right_desk,left_desk,None)
    assert .34 <= point[2] <= .38 and abs(point[1]-left_desk[1]) <= .035
    pose = np.array([point[0],point[1],point[2]-.012])
    below, phase = _rgb_underhand_approach(pose,point,.305,0,0.)
    assert phase in (0,1) and below[2] < point[2]
    touch, phase = _rgb_underhand_approach(pose,point,.305,1,.10)
    assert phase == 2 and touch[2] <= pose[2]+.0001
    high = point + [.09, .02, .05]
    approach, phase = _rgb_underhand_approach(high,point,.305,0,0.)
    assert phase == 0 and approach[2] < high[2]
    np.testing.assert_array_equal(approach[:2], high[:2])
    _, far_phase = _rgb_underhand_approach(high,point,.305,0,.10)
    assert far_phase == 0
    _, released_phase = _rgb_underhand_approach(pose,point,.305,2,0.)
    assert released_phase == 1


def test_r48_visual_continuation_only_takes_over_on_bore_prediction_rejection():
    from dh116.rl.routing import _rgb_visual_continuation

    assert _rgb_visual_continuation('guided_shield_stop','native_bore_sweep',rgb=True,practical=True)
    assert not _rgb_visual_continuation('guided_shield_stop','native_fixture_sdf',rgb=True,practical=True)
    assert not _rgb_visual_continuation('guided_shield_stop','native_bore_sweep',rgb=False,practical=True)
    assert not _rgb_visual_continuation('guided_shield_stop','native_bore_sweep',rgb=True,practical=False)

def test_r48_visual_servo_cannot_ignore_the_hand_collision_guard():
    import numpy as np

    from dh116.rl.routing import _rgb_certified_visual_action

    command = np.zeros(24)
    command[15:18] = [.12,.24,-.08]
    command[7] = .01
    slower, rejection = _rgb_certified_visual_action(
        command, lambda action: 'native_fixture_sdf' if np.linalg.norm(action[15:18]) > .18 else None)
    assert rejection is None
    assert 0. < np.linalg.norm(slower[15:18]) <= .18
    np.testing.assert_array_equal(slower[:12], command[:12])
    stopped, reason = _rgb_certified_visual_action(command, lambda _: 'joint_limit')
    assert reason == 'joint_limit'
    assert not stopped.any()

def test_r48_descent_does_not_start_closing_in_free_air():
    from dh116.rl.routing import _rgb_tactile_close_ready

    assert not _rgb_tactile_close_ready(.326,.3,(0.,0.))
    assert _rgb_tactile_close_ready(.307,.3,(0.,0.))
    assert _rgb_tactile_close_ready(.32,.3,(.48,.52))


def test_r48_descent_brakes_near_the_table_without_stalling_the_open_approach():
    from dh116.rl.routing import _rgb_pickup_descent_z

    high, clear = _rgb_pickup_descent_z(.38,.44,.348,.30,0.)
    low, _ = _rgb_pickup_descent_z(.38,.41,.310,.30,0.)
    assert high <= .43801 and not clear
    assert .40920 <= low <= .41001

def test_r49_impedance_feed_requires_bilateral_support_and_unloaded_rim():
    import numpy as np

    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing import _rgb_impedance_feed

    bore = BoreSpec((.51,.48,.57))
    grip = np.array([.510,.425,.569])
    aligned = np.array([.511,.482,.570])
    free = _rgb_impedance_feed(grip, aligned, bore, (1.8,2.1), .04, False)
    assert 0. < free[1] <= .00045
    assert free[0] < 0.
    weak = _rgb_impedance_feed(grip, aligned, bore, (.12,2.1), .04, False)
    bound = _rgb_impedance_feed(grip, aligned, bore, (1.8,2.1), .40, False)
    assert weak[1] == 0. and bound[1] < 0.
    assert _rgb_impedance_feed(grip, aligned, bore, (1.8,2.1), .04, True)[1] == 0.


def test_r49_route_one_rejects_diffusion_and_nonstereo_modes():
    from types import SimpleNamespace

    from dh116.rl.routing import _wide_routing_control_options

    options = SimpleNamespace(perception_mode='stereo_closed_loop', routing_policy='visuotactile',
                              stereo_dlo_checkpoint='net.pt', stereo_dlo_size='1280x720',
                              stereo_baseline_m=.16, board='one_peg_one_bore', stereo_appearance='orange',
                              routing_depth_checkpoint='depth.pt', skill_fgn_checkpoint='fgn.pt')
    assert _wide_routing_control_options(options) is None
    options.skill_disturbance_mm = .2
    assert 'disturbance' in _wide_routing_control_options(options)
    options.skill_disturbance_mm = 0.
    options.skill_fgn_checkpoint = None
    assert 'FGN' in _wide_routing_control_options(options)
    options.perception_mode = 'ground_truth'
    assert 'stereo_closed_loop' in _wide_routing_control_options(options)


def test_r49_shield_retries_a_smaller_swept_motion_and_holds_independent_finger_goals():
    import numpy as np

    from dh116.rl.routing import _rgb_route1_shield

    rest_s = np.linspace(0., 1., 81)
    nodes = np.zeros((81, 3))
    nodes[:, 1] = rest_s
    pads = nodes[[32, 72]]
    command = np.zeros(24)
    command[2] = .2
    command[16] = .6

    def certify(candidate, forecast):
        assert forecast.dtype == np.float64
        assert candidate[2] == .2
        assert forecast[0, 1] == nodes[0, 1]
        return 'native_bore_sweep' if forecast[-1, 1] > 1.002 else None

    frame = dict(angles=np.zeros((2, 3)), anchor_rot=np.tile(np.eye(3), (2, 1, 1)))
    applied, reason = _rgb_route1_shield(command, nodes, None, pads, (.40, .90), rest_s, .3, certify, **frame)
    assert reason is None
    assert applied[16] == .3
    assert applied[2] == .2
    held, reason = _rgb_route1_shield(
        command, nodes, None, pads, (.40, .90), rest_s, .3, lambda *_: 'joint_limit', **frame,
    )
    assert reason == 'joint_limit'
    assert not held.any()


def test_r50_uncalibrated_fk_handoff_uses_the_pickup_plane_and_upstream_reach_floor():
    import numpy as np

    from dh116.rl.routing import _rgb_fk_handoff_point

    lifted = np.array([.53, .14, .38])
    desk_right = lifted - [0., 0., .075]
    desk_left = desk_right + [.02, -.11, 0.]
    inherited = _rgb_fk_handoff_point(lifted, desk_right, desk_left, None)
    adjusted = _rgb_fk_handoff_point(lifted, desk_right, desk_left, None, material_backoff=True)
    np.testing.assert_allclose(np.linalg.norm(adjusted[:2]-lifted[:2]), .174)
    np.testing.assert_allclose(adjusted[2], desk_left[2])
    assert adjusted[1] < inherited[1]


def test_r50_route1_feed_budget_is_measured_from_the_entrance():
    import pytest

    from dh116.rl.routing import _rgb_route1_feed_limit

    assert _rgb_route1_feed_limit(.070, -.043, .002) == pytest.approx(.099)
    assert _rgb_route1_feed_limit(.070, -.090, .002) == pytest.approx(.125)
    assert _rgb_route1_feed_limit(.070, -.012, .002) == pytest.approx(.070)
    assert _rgb_route1_feed_limit(.070, -.010, .002) == pytest.approx(.070)


def test_r50_handoff_prefers_registered_wire_and_preserves_its_height_on_dropouts():
    import numpy as np

    from dh116.rl.routing import _rgb_fk_handoff_point

    pickup = np.array([.590, .140, .305])
    upstream = np.array([.590, -.035, .305])
    right = np.array([.589, .141, .380])
    observed = np.array([.591, -.034, .346])
    target = _rgb_fk_handoff_point(right, pickup, upstream, observed, material_backoff=True)
    np.testing.assert_allclose(target, observed)
    moved = right + [0., .002, .004]
    predicted = _rgb_fk_handoff_point(
        moved, pickup, upstream, None, material_backoff=True, registered_offset=target-right,
    )
    np.testing.assert_allclose(predicted, observed+[0., .002, .004])


def test_r50_palm_entry_brakes_on_distal_contact_before_the_palm_is_seated():
    import numpy as np
    import pytest

    from dh116.rl.routing import _rgb_palm_entry_step

    wrist = np.array([.770, -.033, .362])
    goal = wrist + [-.060, .008, .003]
    unloaded = _rgb_palm_entry_step(wrist, goal, 0, 0.)
    distal_only = _rgb_palm_entry_step(wrist, goal, 2, 0.)
    seated = _rgb_palm_entry_step(wrist, goal, 2, .12)
    assert np.linalg.norm(distal_only-wrist) == pytest.approx(.00080)
    assert np.linalg.norm(distal_only-wrist) < np.linalg.norm(unloaded-wrist)
    assert np.linalg.norm(distal_only-wrist) < np.linalg.norm(seated-wrist)
    np.testing.assert_allclose(_rgb_palm_entry_step(wrist, wrist, 1, 0.), wrist)


def test_r51_pickup_lock_requires_stable_rgb_and_keeps_a_causal_snapshot():
    import numpy as np

    from dh116.rl.routing_handoff import TabletopPickupLock

    lock = TabletopPickupLock()
    sites = np.array([[.59, .1375, .305], [.59, -.0625, .305]])
    assert not lock.observe(sites, tick=1, confidence=.9)
    assert not lock.observe(sites + [.024, 0., 0.], tick=2, confidence=.9)
    assert not lock.observe(sites, tick=3, confidence=.9)
    assert not lock.observe(sites, tick=4, confidence=.9)
    assert lock.observe(sites + [.002, 0., 0.], tick=5, confidence=.9)
    pickup = lock.sites.copy()
    assert lock.tick == 5
    np.testing.assert_allclose(lock.tangent, [0., 1., 0.])
    assert lock.observe(sites + [.030, 0., 0.], tick=6, confidence=.9)
    np.testing.assert_array_equal(lock.sites, pickup)
    lock.reset()
    assert lock.sites is None


def test_r51_power_entry_separates_outboard_vertical_and_contact_approach():
    import numpy as np
    import pytest

    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    hand = np.array([.72, -.10, .42])
    target = np.array([.68, -.03, .39])
    outside_x = .80
    first = entry.standby_step(hand, target, outside_x)
    np.testing.assert_allclose(first, hand + [.003, 0., 0.])
    side = np.array([outside_x, -.10, .42])
    second = entry.standby_step(side, target, outside_x)
    np.testing.assert_allclose(second, side + [0., .003, 0.])
    high = np.array([outside_x, -.03, .42])
    third = entry.standby_step(high, target, outside_x)
    np.testing.assert_allclose(third, high - [0., 0., .003])
    entry.standby_step(np.array([outside_x, -.03, .39]), target, outside_x)
    assert entry.ready
    overshoot = entry.approach_step(target, target, digits=1, palm_n=0.)
    assert overshoot[0] == pytest.approx(target[0] - .00096)
    assert not entry.observe_palm(.138)
    assert not entry.observe_palm(0.)
    assert not entry.observe_palm(.211)
    assert not entry.observe_palm(.032)
    assert entry.observe_palm(.045)
    assert entry.observe_palm(.003)
    assert entry.palm_missing_windows == 1
    assert entry.handoff_dwell(4, supported=False, fingers_loaded=True) == 4
    assert entry.observe_palm(.228)
    assert entry.handoff_dwell(4, supported=True, fingers_loaded=True) == 5
    assert entry.observe_palm(.003)
    assert entry.observe_palm(0.)
    assert not entry.observe_palm(0.)
    assert entry.handoff_dwell(5, supported=False, fingers_loaded=True) == 0
    assert not entry.observe_palm(.3, valid=False)

    # A valid seated wire can touch lightly through the entire closing ramp.
    assert not entry.observe_palm(.09)
    assert not entry.observe_palm(.10)
    assert entry.observe_palm(.05)
    for load in (.051, .037, .031, .060, .078, .051, .058):
        assert entry.observe_palm(load)
    assert entry.handoff_dwell(5, supported=False, fingers_loaded=True) == 5
    assert entry.observe_palm(.019)
    assert entry.observe_palm(.022)
    assert entry.observe_palm(.019)
    assert entry.observe_palm(.019)
    assert not entry.observe_palm(.019)


def test_r52_outboard_waiting_finishes_lowering_before_horizontal_entry():
    import numpy as np

    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    target = np.array([.700, -.019, .397])
    outside = .815
    wrist = np.array([outside, target[1], .397])
    next_pose = entry.standby_step(wrist, target, outside, under_wire=True)
    assert next_pose[2] == pytest.approx(.394)
    assert next_pose[0] == outside
    assert not entry.ready
    wrist[2] = .387
    entry.standby_step(wrist, target, outside, under_wire=True)
    assert entry.ready
    assert entry.approach_step(wrist, target, digits=0, palm_n=0., under_wire=True)[0] < outside


def test_r51_open_fingertips_lower_before_crossing_the_wire():
    import numpy as np

    from dh116.rl.routing_handoff import PowerEntry

    power = PowerEntry()
    target = np.array([.700, -.019, .397])
    wrist = target + [.070, 0., 0.]
    lower = power.approach_step(wrist, target, digits=0, palm_n=0., under_wire=True)
    assert lower[0] == wrist[0]
    assert lower[2] < wrist[2]
    wrist[2] -= .010
    inward = power.approach_step(wrist, target, digits=0, palm_n=0., under_wire=True)
    assert inward[0] < wrist[0]
    assert inward[2] == wrist[2]


def test_r52_retry_from_high_pose_moves_outboard_before_lowering_without_raising():
    import numpy as np

    from dh116.rl.routing_handoff import retry_pickup_view_step

    start = np.array([.59, .14, .463])
    view = np.array([.64, .14, .403])
    first, clear = retry_pickup_view_step(start, start, view, .435)
    assert first[2] == start[2] and first[0] > start[0] and not clear
    over_view = first.copy()
    over_view[:2] = view[:2]
    lower, clear = retry_pickup_view_step(over_view, start, view, .435)
    assert lower[2] < start[2] and not clear
    at_view, clear = retry_pickup_view_step(view, start, view, .435)
    np.testing.assert_array_equal(at_view, view)
    assert clear


def test_r53_entry_preserves_far_speed_until_twenty_mm_and_slows_on_fingertip_contact():
    import numpy as np

    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    target = np.array([.700, 0., .400])
    far = target + [.044, 0., 0.]
    near = target + [.019, 0., 0.]
    assert entry.approach_step(far, target, digits=0, palm_n=0.)[0] <= far[0]-.0031
    assert 0. <= near[0]-entry.approach_step(near, target, digits=0, palm_n=0.)[0] <= .0018
    assert entry.approach_step(far, target, digits=1, palm_n=0.)[0] > far[0]-.0011


def test_r53_open_finger_clearance_uses_the_wire_and_preserves_table_margin():
    import numpy as np

    from dh116.rl.routing_handoff import compact_entry_underreach

    palm = np.array([.800, 0., .380])
    envelope = palm + [[-.060, 0., .013], [-.035,.006,.010], [.020,0.,-.060]]
    arc = np.array([[.749,-.006,.410], [.750,0.,.410], [.751,.006,.410]])
    assert compact_entry_underreach(envelope, palm, arc, .300, .005) == 0.
    arc[:, 2] -= .016
    assert .003 <= compact_entry_underreach(envelope, palm, arc, .300, .005) <= .006
    assert compact_entry_underreach(envelope, palm, arc, .317, .005) is None
    arc[:, 2] -= .004
    assert compact_entry_underreach(envelope, palm, arc, .300, .005) is None


def test_r54_first_palm_contact_keeps_a_bounded_compliant_left_step():
    import numpy as np

    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    wrist = np.array([.710, .0, .40])
    goal = wrist - [.03, 0., 0.]
    assert not entry.observe_palm(.138)
    first = entry.approach_step(wrist, goal, digits=0, palm_n=.138)
    assert first[0] == pytest.approx(wrist[0]-.0008)
    near_limit = wrist - [.0016, 0., 0.]
    assert entry.approach_step(near_limit, goal, digits=0, palm_n=0.)[0] == pytest.approx(wrist[0]-.0018)
    np.testing.assert_array_equal(entry.approach_step(first, goal, digits=0, palm_n=.28), first)


def test_r54_compact_clearance_ignores_wire_outside_the_actual_finger_sweeps():
    import numpy as np

    from dh116.rl.routing_handoff import compact_entry_underreach

    envelope = np.array([[.65, .0, .37], [.66, .008, .372], [.75, .0, .332]])
    pocket = np.array([.72, .0, .38])
    unrelated = np.array([[.84, -.002, .338], [.84, 0., .338], [.84, .002, .338]])
    assert compact_entry_underreach(envelope, pocket, unrelated, .30, .005, sweep_m=.10) == 0.
    nearby = unrelated.copy()
    nearby[:, 0] = .68
    assert compact_entry_underreach(envelope, pocket, nearby, .30, .005, sweep_m=.10) == 0.
    nearby[:, 2] = .367
    assert compact_entry_underreach(envelope, pocket, nearby, .30, .005, sweep_m=.10) is None


def test_r55_power_entry_underpasses_then_raises_with_no_lateral_command():
    import numpy as np

    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    target = np.array([.700, -.019, .397])
    near = target + [.004, 0., -.010]
    inward = entry.approach_step(near, target, digits=0, palm_n=0., under_wire=True)
    assert inward[0] < near[0]
    assert inward[2] == near[2]
    beneath = target + [.001, 0., -.010]
    rise = entry.approach_step(beneath, target, digits=0, palm_n=0., under_wire=True)
    np.testing.assert_array_equal(rise[:2], beneath[:2])
    assert rise[2] > beneath[2]
    following = entry.approach_step(rise, target, digits=0, palm_n=.14, under_wire=True)
    np.testing.assert_array_equal(following[:2], rise[:2])


def test_r55_near_palm_pause_exception_has_a_single_bounded_motion_budget():
    import numpy as np

    from dh116.rl.routing_handoff import PowerEntry

    start = np.array([.7, -.019, .397])
    wrist = start.copy()
    entry = PowerEntry()
    for _ in range(12):
        wrist = entry.low_load_step(wrist, wrist+[0., 0., .002])
    assert entry.low_load_windows == 8
    assert 0. < wrist[2]-start[2] <= .0028+1.e-12


def test_r55_compact_path_checks_horizontal_and_vertical_sweeps_separately():
    import numpy as np

    from dh116.rl.routing_handoff import compact_entry_underreach

    envelope = np.array([[.65, .0, .370], [.75, .0, .332]])
    pocket = np.array([.72, .0, .37])
    above_horizontal_only = np.array([[.671,-.002,.381], [.671,0.,.381], [.671,.002,.381]])
    assert compact_entry_underreach(envelope, pocket, above_horizontal_only, .30, .005,
                                    sweep_m=.10, raise_into_palm=True) == 0.
    at_vertical = above_horizontal_only.copy()
    at_vertical[:, 0] = .65
    assert compact_entry_underreach(envelope, pocket, at_vertical, .30, .005,
                                    sweep_m=.10, raise_into_palm=True) is None

def test_route1_tabletop_terminal_overhang_uses_observed_ei_and_visible_arc():
    from dh116.rl.routing import _rgb_terminal_station

    assert _rgb_terminal_station(1., .0125, .009, False) == pytest.approx(.9000)
    assert _rgb_terminal_station(1., .0125, .005, True) == pytest.approx(.9125)
    assert _rgb_terminal_station(1., .0125, .005, False) == pytest.approx(.9250)
    assert _rgb_terminal_station(1., .0125, None, True) == pytest.approx(.9250)

def test_route1_hold_freezes_only_new_closure():
    import numpy as np
    from dh116.rl.routing import _rgb_verified_carry_q

    q = np.array([.401, .062, .779, .05, .05, .05])
    verified = np.array([.408, .034, .730, .05, .05, .05])
    held = _rgb_verified_carry_q(q, verified, (1.38, 1.43), 2., handoff=True,
                                 overforce_n=2.55, freeze_closing=True)
    np.testing.assert_array_equal(held[1:3], q[1:3])
    assert held[0] < q[0]
    vented = _rgb_verified_carry_q(q, verified, (3.0, 1.4), 2., handoff=True,
                                   overforce_n=2.55, freeze_closing=True)
    assert vented[1] < q[1] and vented[2] == q[2]


def test_route1_cradle_uses_one_strong_touch_then_two_sustained_weak_contacts():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    wrist = np.array([.7, -.02, .36])
    target = wrist+[0.,0.,.006]
    assert not entry.observe_palm(.144)
    next_wrist = entry.approach_step(wrist, target, digits=0, palm_n=.144, under_wire=True)
    assert next_wrist[2]-wrist[2] == pytest.approx(.0012)
    assert not entry.observe_palm(.042)
    assert entry.observe_palm(.075)
    seated = entry.approach_step(next_wrist, target, digits=0, palm_n=.075, under_wire=True)
    assert seated[2]-next_wrist[2] == pytest.approx(.0012)
    np.testing.assert_array_equal(entry.approach_step(seated, target, digits=2,
                                                      palm_n=.075, under_wire=True),seated)


def test_route1_compact_route_survives_brief_occlusion_and_rejects_new_conflict():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    route = (145, 5.)
    assert entry.remember_standby_route(4., route=route, supported=True) == route
    assert entry.remember_standby_route(4.25) == route
    assert entry.remember_standby_route(4.26, conflict=True) is None
    assert entry.remember_standby_route(5., route=route, supported=True) == route
    assert entry.remember_standby_route(5.36) is None


def test_route1_cradle_climb_stops_at_measured_seat_cap_and_force_limit():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    wrist = np.array([.7, -.02, .36])
    target = wrist+[0.,0.,.004]
    at_seat = entry.approach_step(wrist, target, digits=0, palm_n=.25, under_wire=True)
    np.testing.assert_array_equal(at_seat, wrist)
    for _ in range(24):
        at_seat = entry.approach_step(at_seat, target, digits=0, palm_n=.055, under_wire=True)
    np.testing.assert_allclose(at_seat, wrist+[0.,0.,.006])
    np.testing.assert_array_equal(entry.approach_step(at_seat, target+[0.,0.,.004], digits=0,
                                                     palm_n=.04, seating_enabled=False, under_wire=True), at_seat)
    np.testing.assert_array_equal(entry.approach_step(at_seat, target+[0.,0.,.004], digits=0,
                                                     palm_n=.04, under_wire=True), at_seat)


def test_planned_regrasp_requires_connected_stereo_before_judging_peg_side():
    from types import SimpleNamespace
    import numpy as np
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import _route1_optical_peg_side

    peg = preset_routing_boards()['one_peg_one_bore'].pegs[0]
    points = np.array(peg.center_m) + [[0.,-.01,.05],[0.,.01,.05]]
    assert _route1_optical_peg_side(SimpleNamespace(
        valid=True,confidence=.8,points_m=points,segment_ids=[0,1]),peg,.005) is None
    wire = SimpleNamespace(valid=True,confidence=.8,points_m=points,segment_ids=[0,0])
    assert _route1_optical_peg_side(wire,peg,.005) is True
    points[:,2] -= .08
    assert _route1_optical_peg_side(wire,peg,.005) is False


def test_r58_handoff_deadband_and_gap_freeze_do_not_cancel_available_palm_motion():
    import numpy as np
    from dh116.rl.routing import _rgb_verified_carry_q
    from dh116.rl.routing_handoff import carry_closure_frozen

    target = np.array([.419, .050, .755, .026, .026, .026])
    verified = np.array([.419, .038, .725, .026, .026, .026])
    hold = lambda gap, loads: _rgb_verified_carry_q(target, verified, loads, .2, handoff=True,
        overforce_n=2.55, freeze_closing=carry_closure_frozen(gap, loads))
    np.testing.assert_array_equal(hold(.0185, (1.65, 1.91))[1:3], target[1:3])
    np.testing.assert_array_equal(hold(.0172, (.9, 1.5))[1:3], target[1:3])
    assert hold(.01721, (.9, 1.5))[1] > target[1]
    assert hold(.0171, (.9, 2.7))[2] < target[2]



def test_r58_short_gap_cannot_pause_the_left_palm_when_right_contact_is_healthy():
    from collections import deque
    from types import SimpleNamespace

    import numpy as np
    from dh116.rl.routing import SingleLaneRoutingExpert

    target = np.array([.410, .052, .756, .026, .026, .026])
    routing = SimpleNamespace(
        stage="airborne_power_wrap", rgb_power_entry=SimpleNamespace(cradle_tactile_confirmed=False),
        rgb_carry_started_s=0., rgb_grip_recent_gaps=deque(maxlen=6),
        rgb_grip_recent_loads=deque(maxlen=6), rgb_grip_low_windows=0,
        rgb_grip_slip_windows=0, rgb_grip_station=None, rgb_grip_pause_windows=0,
        rgb_verified_carry=target.copy(), right_pinch_close_rad=target.copy(), cmd_q=np.zeros((2,6)),
    )
    SingleLaneRoutingExpert._route1_hold_for_handoff(
        routing, .15, {'right_thumb_n':1.9, 'right_index_n':1.4},
        {'thumb':np.zeros(3),'index':np.array([.0171,0.,0.])},
    )
    assert routing.rgb_grip_closure_frozen
    assert not routing.rgb_grip_pause and not routing.rgb_grip_motion_inhibit
    np.testing.assert_array_equal(routing.cmd_q[1,1:3],target[1:3])


def test_r58_falling_gap_above_hard_floor_does_not_queue_closure_or_pause_the_palm():
    from collections import deque
    from types import SimpleNamespace

    import numpy as np
    from dh116.rl.routing import SingleLaneRoutingExpert

    target = np.array([.410, .050, .740, .026, .026, .026])
    routing = SimpleNamespace(
        stage="airborne_power_wrap", rgb_power_entry=SimpleNamespace(cradle_tactile_confirmed=False),
        rgb_carry_started_s=0., rgb_grip_recent_gaps=deque([.01748, .01746, .01744, .01742, .01740, .01738], maxlen=7),
        rgb_grip_recent_loads=deque([1.24]*6, maxlen=7), rgb_grip_low_windows=0,
        rgb_grip_slip_windows=0, rgb_grip_station=None, rgb_grip_pause_windows=0,
        rgb_verified_carry=target.copy(), right_pinch_close_rad=target.copy(), cmd_q=np.zeros((2,6)),
    )
    SingleLaneRoutingExpert._route1_hold_for_handoff(
        routing, .15, {'right_thumb_n':1.46, 'right_index_n':1.20},
        {'thumb':np.zeros(3),'index':np.array([.01736,0.,0.]), 'active_q_rad':target.copy()},
    )
    assert routing.rgb_grip_closure_frozen
    assert not routing.rgb_grip_pause and not routing.rgb_grip_motion_inhibit
    np.testing.assert_array_equal(routing.cmd_q[1,1:3],target[1:3])


def test_r59_wrap_provisional_latch_survives_one_weak_sample_and_reopens_on_air():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    assert entry.observe_cradle(.122, contact_aligned=True, arc_aligned=True, valid=True, close_fraction=0)
    assert entry.observe_cradle(.010, contact_aligned=True, arc_aligned=True, valid=True, close_fraction=.1)
    assert entry.observe_cradle(.042, contact_aligned=True, arc_aligned=True, valid=True, close_fraction=.2)
    assert entry.palm_supports_closing
    provisional = PowerEntry()
    assert not provisional.observe_cradle(0., contact_aligned=True, arc_aligned=True, valid=True, close_fraction=0.)
    assert provisional.observe_cradle(0., contact_aligned=True, arc_aligned=True, valid=True, close_fraction=0.)
    assert provisional.observe_cradle(0., contact_aligned=True, arc_aligned=True, valid=True, close_fraction=.5)
    assert not provisional.observe_cradle(0., contact_aligned=True, arc_aligned=True, valid=True, close_fraction=.5)
    assert provisional.reopen_requested


def test_r59_wrap_requires_pocket_geometry_without_palm_load():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    assert not entry.observe_cradle(.2, contact_aligned=False, arc_aligned=False, valid=True, close_fraction=0)
    assert not entry.observe_cradle(0., contact_aligned=False, arc_aligned=True, valid=True, close_fraction=0)
    assert entry.observe_cradle(0., contact_aligned=False, arc_aligned=True, valid=True, close_fraction=0)


def test_r59_stable_right_grip_can_lift_with_both_finger_targets_frozen():
    from dh116.rl.routing_handoff import carry_closure_frozen, handoff_lift_inhibited

    assert carry_closure_frozen(.018, (1.18, 1.7))
    assert not handoff_lift_inhibited(False, False)
    assert handoff_lift_inhibited(True, False)
    assert handoff_lift_inhibited(False, True)


def test_r59_standard_and_soft_long_stub_needs_bilateral_connected_stereo():
    import numpy as np
    from types import SimpleNamespace
    from dh116.rl.routing_handoff import measured_distal_arc, sufficient_airborne_overhang

    points = np.column_stack((np.zeros(13), np.linspace(-.02,.10,13), np.zeros(13)))
    wire = SimpleNamespace(points_m=points, segment_ids=np.zeros(len(points),dtype=int), tip_m=points[-1])
    assert measured_distal_arc(wire, np.zeros(3)) == pytest.approx(.10)
    assert sufficient_airborne_overhang(.10, .009)
    assert sufficient_airborne_overhang(.090, .009)
    assert not sufficient_airborne_overhang(.085, .009)
    assert sufficient_airborne_overhang(.079, .005)
    assert not sufficient_airborne_overhang(.075, .005)
    assert sufficient_airborne_overhang(.085, .005)
    wire.segment_ids[5:] = 1
    assert measured_distal_arc(wire, np.zeros(3)) is None



def test_r61_native_control_audit_serializes_numpy_gates_without_changing_values():
    import json
    import numpy as np
    from dh116.rl.routing import _routing_audit_scalar

    row = {'handoff': {'ready': np.bool_(True), 'wrench_n': np.float32(1.25), 'take': np.int64(7)}}
    assert json.loads(json.dumps(row, allow_nan=False, default=_routing_audit_scalar)) == {
        'handoff': {'ready': True, 'wrench_n': 1.25, 'take': 7}
    }
    with pytest.raises(ValueError):
        json.dumps({'load': np.float32(np.nan)}, allow_nan=False, default=_routing_audit_scalar)
    with pytest.raises(TypeError):
        json.dumps({'load': np.array([1., 2.])}, allow_nan=False, default=_routing_audit_scalar)



def test_r62_stable_grasp_inside_the_deadband_can_advance_to_wrap():
    from dh116.rl.routing_handoff import AIRBORNE_LIFT_READY_N, AIRBORNE_PINCH_DEADBAND_N, carry_closure_frozen

    assert AIRBORNE_LIFT_READY_N[0] < AIRBORNE_PINCH_DEADBAND_N[0]
    assert carry_closure_frozen(.018, (1.17, 1.7))
    assert AIRBORNE_LIFT_READY_N[0] <= 1.17 <= 1.7 <= AIRBORNE_LIFT_READY_N[1]


def test_r63_empty_air_approach_slows_before_contact():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry

    wrist = np.array([.65, .005, .39])
    target = np.array([.55, .0, .40])
    entry = PowerEntry()
    far = entry.approach_step(wrist, target, digits=0, palm_n=0., under_wire=True, fast_transit=True)
    np.testing.assert_allclose(far - wrist, [-.010, -.0025, 0.])
    high = wrist + [0., 0., .004]
    guarded = entry.approach_step(high, target, digits=0, palm_n=0., under_wire=True, fast_transit=True)
    diagonal = entry.approach_step(high, target, digits=0, palm_n=0., under_wire=True, fast_transit=True,
                                   diagonal_clear=True)
    np.testing.assert_allclose(guarded-high, [0., 0., -.0025])
    np.testing.assert_allclose(diagonal-high, [-.010, 0., -.0025])
    contact = entry.approach_step(wrist, target, digits=1, palm_n=0., under_wire=True, fast_transit=True)
    assert abs(contact[0] - wrist[0]) < .001
    aligned = np.array([.554, .0, .39])
    lift = entry.approach_step(aligned, target, digits=0, palm_n=0., under_wire=True, fast_transit=True)
    np.testing.assert_allclose(lift - aligned, [-.0012, 0., .003])


def test_r63_handoff_bleeds_only_excess_closure_under_bilateral_load():
    from collections import deque
    from types import SimpleNamespace
    import numpy as np
    from dh116.rl.routing import SingleLaneRoutingExpert

    target = np.array([.397, .050, .740, .026, .026, .026])
    for weakest, palm, expected in ((1.30, False, .00050), (1.29, False, 0.), (1.45, True, 0.)):
        route = SimpleNamespace(
            stage='airborne_power_wrap', rgb_power_entry=SimpleNamespace(cradle_tactile_confirmed=palm),
            rgb_carry_started_s=0.,
            rgb_grip_recent_gaps=deque(np.linspace(.01744, .01734, 6), maxlen=7),
            rgb_grip_recent_loads=deque([weakest]*6, maxlen=7),
            rgb_grip_low_windows=0, rgb_grip_slip_windows=0,
            rgb_grip_station=None, rgb_grip_pause_windows=0,
            rgb_verified_carry=target.copy(), right_pinch_close_rad=target.copy(),
            cmd_q=np.zeros((2, 6)),
        )
        measured = target.copy()
        measured[1:3] -= .010
        pads = {'thumb': np.zeros(3), 'index': np.array([.01732, 0., 0.]), 'active_q_rad': measured}
        SingleLaneRoutingExpert._route1_hold_for_handoff(
            route, .15, {'right_thumb_n': 1.50, 'right_index_n': weakest}, pads)
        np.testing.assert_allclose(route.right_pinch_close_rad[1:3], target[1:3] - expected)
        assert not route.rgb_grip_motion_inhibit


def test_r64_verified_palm_arms_close_despite_optical_misalignment():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    assert not entry.observe_cradle(
        .18, palm_n=.0, contact_aligned=False, arc_aligned=False, valid=True, close_fraction=0.)
    assert entry.observe_cradle(
        .053, palm_n=.053, contact_aligned=False, arc_aligned=False, valid=True, close_fraction=0.)
    wrist = np.array([.65, .0, .389])
    target = wrist - [0., 0., .003]
    lifted = entry.approach_step(wrist, target, digits=0, palm_n=.053, under_wire=True)
    assert wrist[2] < lifted[2] <= wrist[2] + .004
    assert entry.observe_cradle(
        .071, palm_n=.071, contact_aligned=False, arc_aligned=False, valid=True, close_fraction=.6)
    assert not entry.reopen_requested


def test_r64_overhang_remains_valid_only_with_continuous_qualified_grasp():
    from dh116.rl.routing_handoff import AirborneStubLock

    lock = AirborneStubLock()
    for tick in range(3):
        lock.observe(tick, .101, station_m=.900)
    assert lock.retained(22, station_m=.903) == .101
    assert lock.retained(23, station_m=.9245) == .101
    for tick in range(24,29):
        assert lock.retained(tick, station_m=.930) == .101
    assert lock.retained(29, station_m=.930) is None
    for tick in range(30,33):
        lock.observe(tick, .100, station_m=.900)
    lock.clear()
    assert lock.retained(33, station_m=.900) is None


def test_r64_real_cable_touch_prevents_provisional_air_reopen_on_brief_tactile_dip():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    assert entry.observe_cradle(.053, palm_n=.053, contact_aligned=False, arc_aligned=True,
                                valid=True, close_fraction=.46)
    for progress in (.51,.55):
        assert entry.observe_cradle(0., palm_n=0., contact_aligned=False, arc_aligned=True,
                                    valid=True, close_fraction=progress)
    assert not entry.reopen_requested
    assert not entry.observe_cradle(0., palm_n=0., contact_aligned=False, arc_aligned=True,
                                    valid=False, close_fraction=.56)


def test_r65_contact_seating_keeps_closing_on_light_palm_or_digit_support():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    pocket = np.array([.55, 0., .385])
    assert entry.observe_cradle(.071, palm_n=.071, contact_aligned=False, arc_aligned=False,
                                valid=True, close_fraction=0.)
    assert entry.close_ramp_s == .20
    wrist = entry.approach_step(pocket, pocket, digits=0, palm_n=.071, under_wire=True)
    np.testing.assert_allclose(wrist-pocket, [0.,0.,.0012])
    for load, digits in ((.032, 0), (.016, 0), (.005, 1), (.031, 1)):
        assert entry.observe_cradle(load, palm_n=load, digits=digits, contact_aligned=False,
                                    arc_aligned=False, valid=True, close_fraction=.7)
        assert entry.palm_supports_closing
        wrist = entry.approach_step(wrist, pocket, digits=digits, palm_n=load, under_wire=True)
    assert wrist[2] == pytest.approx(pocket[2] + .006)
    np.testing.assert_array_equal(entry.approach_step(wrist, pocket, digits=2,
                                                      palm_n=.25, under_wire=True), wrist)


def test_r65_detached_distal_arc_uses_only_the_tip_fragment_and_calibrated_anchor():
    import numpy as np
    from types import SimpleNamespace
    from dh116.rl.routing_handoff import measured_distal_arc

    points = np.zeros((13,3))
    points[:,1] = np.r_[[-.020,-.010,.001], np.linspace(.022,.1,10)]
    ids = np.r_[np.zeros(3,dtype=int), np.ones(10,dtype=int)]
    wire = SimpleNamespace(points_m=points, segment_ids=ids, tip_m=points[-1])
    right = np.zeros(3)
    forward = np.array([0.,1.,0.])
    assert measured_distal_arc(wire, right, forward=forward) == pytest.approx(.10)
    assert measured_distal_arc(wire, right, forward=-forward) is None
    assert measured_distal_arc(wire, right, forward=forward, tracked_span=.070) is None
    assert measured_distal_arc(wire, right, forward=forward, tracked_span=.105) == pytest.approx(.10)


def test_r65_occluded_airborne_tip_chord_requires_independent_bilateral_landmark():
    import numpy as np
    from types import SimpleNamespace
    from dh116.rl.routing_handoff import measured_distal_tip_chord

    tip = SimpleNamespace(tip_valid=True, tip_source='bilateral_supported_tip_landmark',
                          tip_confidence=.93, tip_tangent_xyz=np.array([0.,1.,0.]),
                          tip_m=np.array([0.,.101,0.]), fov_clipped=False)
    pivot = np.zeros(3)
    axis = np.array([0.,1.,0.])
    assert measured_distal_tip_chord(tip,pivot,axis,tracked_span=.100) == pytest.approx(.101)
    assert measured_distal_tip_chord(tip,pivot,axis,tracked_span=.070) is None
    assert measured_distal_tip_chord(tip,pivot,-axis,tracked_span=.100) is None
    tip.tip_source = 'predicted'
    assert measured_distal_tip_chord(tip,pivot,axis,tracked_span=.100) is None


def test_r65_retained_stub_rejects_single_optical_outliers_and_confirms_material_slip():
    from dh116.rl.routing_handoff import AirborneStubLock

    lock = AirborneStubLock()
    for tick in range(3):
        lock.observe(tick, .100, station_m=.900)
    lock.observe(3, .124, station_m=.925)
    assert lock.retained(3, station_m=.930) == .100
    assert lock.retained(3, station_m=.930) == .100
    assert lock.retained(4, station_m=None) == .100
    assert lock.retained(5, station_m=.900) == .100
    for tick in range(6,11):
        assert lock.retained(tick, station_m=.930) == .100
    assert lock.retained(11, station_m=.930) is None


def test_r66_pre_curl_begins_only_on_under_wire_vertical_entry():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    assert entry.scoop_curl(aligned=True, unloaded=True, safe=True) == 0.
    entry.vertical_entry = True
    assert entry.scoop_curl(aligned=False, unloaded=True, safe=True) == 0.
    assert entry.scoop_curl(aligned=True, unloaded=True, safe=False) == 0.
    assert entry.scoop_curl(aligned=True, unloaded=True, safe=True) == .62
    # A safety pause holds the established target instead of reopening
    # while a finger has already contacted the cable.
    assert entry.scoop_curl(aligned=True, unloaded=False, safe=True) == .62


def test_r66_rim_recenter_has_no_forward_component_and_keeps_joint_targets():
    import numpy as np
    from types import SimpleNamespace
    from dh116.rl.routing import _rgb_route1_rim_escape

    bore = SimpleNamespace(frame=np.eye(3), center_m=np.zeros(3), axial_thickness_m=.012)
    wire = np.array([[.020,-.020,0.], [.008,-.006,0.], [.005,.002,0.], [.003,.015,0.]])
    command = np.zeros(24)
    command[:12] = .3
    candidates = _rgb_route1_rim_escape(command, wire, bore, .25, .33)
    assert candidates[0][15] < 0.
    assert all(c[13] <= 0. and c[16] <= 0. for c in candidates)
    assert all(np.linalg.norm(c[15:18]) * (.25 / 60) <= .0007 for c in candidates)
    assert all(np.all(c[:12] == .3) for c in candidates)
    assert _rgb_route1_rim_escape(command, wire, bore, .25, .01) == ()


def test_r66_airborne_peg_slew_slows_loaded_pinch_without_jumping_orientation():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from dh116.rl.routing import _rgb_route1_peg_rotation

    measured = Rotation.from_euler('xyz', [.2,-.1,.3]).as_matrix()
    target = Rotation.from_euler('xyz', [-.3,.2,.1]).as_matrix()
    nominal = _rgb_route1_peg_rotation(measured, target, (1.2,1.4))
    loaded = _rgb_route1_peg_rotation(measured, target, (4.1,8.0))
    angle = lambda rotation: Rotation.from_matrix(measured.T @ rotation).magnitude()
    assert angle(nominal) <= .01200001
    assert 0. < angle(loaded) <= .00250001
    assert angle(loaded) < angle(nominal)
    np.testing.assert_allclose(_rgb_route1_peg_rotation(measured, measured, (1.2,1.4)), measured)


def test_r67_curl_uses_clear_under_wire_path_and_measured_opposing_fingers():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry, finger_scoop_clearance

    wrist = PowerEntry()
    wire = np.array([.50, .05, .37])
    geometry = np.array([[.48, .05, .35], [.50, .05, .35]] * 4)
    links = np.repeat(['finger23_link','finger33_link','finger43_link','finger53_link'],2)
    assert finger_scoop_clearance(geometry, links, wire, np.zeros(3), .005)
    assert not finger_scoop_clearance(geometry+[0.,0.,.017], links, wire, np.zeros(3), .005)
    assert wrist.scoop_curl(aligned=True, unloaded=True, safe=True, behind_wire=True) == .62
    q = np.array([.816,.544,.73,.73,.699,.73])
    assert not wrist.thumb_can_wrap(q)
    q[4] = .70
    assert wrist.thumb_can_wrap(q)


def test_r67_stub_rejects_transient_outliers_and_clears_only_on_confirmed_evidence():
    from dh116.rl.routing_handoff import AirborneStubLock

    lock = AirborneStubLock()
    for tick in range(3):
        lock.observe(tick,.100,station_m=.900)
    for tick in (3,4,5):
        lock.observe(tick,.076,station_m=.900)
    assert lock.length_m == .100
    lock.observe(6,.099,station_m=.900)
    for tick in range(7,12):
        assert lock.retained(tick,station_m=.870) == .100
        assert lock.retained(tick,station_m=.870) == .100
    assert lock.retained(12,station_m=.870) is None
    for tick in range(13,16):
        lock.observe(tick,.100,station_m=.900)
    for tick in range(16,19):
        lock.observe_release(tick,.14)
        assert lock.length_m == .100
    lock.observe_release(19,.14)
    assert lock.length_m is None
    for tick in range(20,23):
        lock.observe(tick,.100,station_m=.900)
    for tick in range(23,26):
        lock.observe(tick,.076,station_m=.900)
        assert lock.length_m == .100
    lock.observe(26,.076,station_m=.900)
    assert lock.length_m is None


def test_r67_send_pinch_does_not_open_the_other_jaw():
    import numpy as np
    from dh116.rl.routing import _rgb_route1_send_pinch

    q = np.array([.45,.268,.843,1.15,1.15,1.15])
    np.testing.assert_array_equal(_rgb_route1_send_pinch(q,(1.88,3.74)), q)
    adjusted = _rgb_route1_send_pinch(q,(4.01,12.22))
    assert adjusted[1] == q[1]
    assert adjusted[2] == pytest.approx(q[2]-.0022)
    cap = _rgb_route1_send_pinch(np.array([.45,.2779,.8499,1.15,1.15,1.15]),(.2,.2))
    np.testing.assert_allclose(cap[1:3],[.278,.850])


def test_r68_rim_recovery_retracts_before_lifting_and_requires_measured_motion():
    import numpy as np
    from dh116.rl.routing_mpc import Route1RimRecovery

    recovery = Route1RimRecovery()
    start = np.array([.54,.10,.53])
    forward = np.array([0.,1.,0.])
    for _ in range(7):
        assert recovery.step(start, forward, rejected=True, rim_n=.16, supported=True) is None
    first = recovery.step(start, forward, rejected=True, rim_n=.16, supported=True)
    assert first[1] < 0. and first[2] == 0.
    for _ in range(3):
        stalled = recovery.step(start, forward, rejected=True, rim_n=.16, supported=True)
        np.testing.assert_allclose(stalled, first)
    lifted = recovery.step(start-.005*forward, forward, rejected=True, rim_n=.04, supported=True)
    assert lifted[1] <= 1.e-9 and lifted[2] > 0.
    assert recovery.step(start, forward, rejected=True, rim_n=.16, supported=False) is None


def test_r68_airborne_route1_boards_share_staging_distance_across_ei():
    import numpy as np
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['one_peg_one_bore']
    poses = np.array([[.72,-.06,.60,1.,0.,0.,0.],[.72,.25,.69,1.,0.,0.,0.]])
    lane = SingleLaneRoutingExpert(
        0,board,plan_board_route(board),start_mode='airborne',wire_length_m=1.,wire_radius_m=.005,
        anchor_poses_wxyz=poses,initial_q_active=np.zeros((2,6)),origin_xyz=np.zeros(3),
    )
    lane.rgb_route1 = True
    lane.completed_pegs = ['peg_0']
    lane.soft_wire_lift_m = .020
    bore = lane.bores_by_id['bore_0']
    right,left = lane._bore_staging_pockets(bore,poses[1,:3],poses[0,:3],right_station_m=.900)
    np.testing.assert_allclose((right-bore.center_m)@bore.frame[:,1], -.095)
    np.testing.assert_allclose(left, poses[0,:3])


def test_r69_loaded_palm_keeps_closing_after_right_release_and_checks_opposing_thumb():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry, opposing_power_support

    entry = PowerEntry()
    entry.cradle_tactile_confirmed = entry.palm_latched = True
    contact = dict(left_palm_n=.60,left_total_n=1.0,left_loaded_digits=1,
                   left_digit_loads_n=(.4,0.,0.,0.,0.))
    assert entry.retain_caught_cable(contact, right_lost_windows=18, cable_clear=True)
    assert not entry.retain_caught_cable(contact, right_lost_windows=36, cable_clear=True)
    assert not entry.retain_caught_cable(dict(contact,left_palm_n=0.,left_total_n=0.),
                                         right_lost_windows=7,cable_clear=True)
    assert opposing_power_support(contact,np.array([1.2,.91,1.05,1.05,1.06,1.05]))
    assert not opposing_power_support(contact,np.array([1.02,.78,1.05,1.05,1.06,1.05]))
    locked_posture = np.array([1.224,1.002,1.148,1.129,1.178,1.148])
    retained = dict(contact,left_palm_n=.425,left_total_n=.586,left_digit_loads_n=(.161,0.,0.,0.,0.))
    assert not opposing_power_support(retained,locked_posture)
    assert opposing_power_support(retained,locked_posture,minimum_total_n=.40)
    assert not opposing_power_support(dict(retained,left_total_n=.399),locked_posture,minimum_total_n=.40)

    assert not opposing_power_support(dict(contact,left_digit_loads_n=(0.,.4,0.,0.,0.)),
                                      np.array([1.2,.91,1.05,1.05,1.06,1.05]))


def test_r69_occluded_exit_requires_measured_feed_and_clear_bilateral_support():
    from dh116.rl.routing_handoff import causal_bore_exit_ready

    evidence = dict(exposure=.031, feed=.048, measured_feed=.043, rim_n=.10,
                    right_loads=(.56,1.68), clear=True, visual_conflict=False)
    assert causal_bore_exit_ready(**evidence)
    assert causal_bore_exit_ready(**dict(evidence, rim_n=.251))
    assert not causal_bore_exit_ready(**dict(evidence, rim_n=.451))
    assert not causal_bore_exit_ready(**dict(evidence, measured_feed=.002))
    assert not causal_bore_exit_ready(**dict(evidence, right_loads=(0.,1.68)))
    assert not causal_bore_exit_ready(**dict(evidence, clear=False))
    assert not causal_bore_exit_ready(**dict(evidence, visual_conflict=True))


def test_r69_retract_certificate_does_not_relax_start_or_endpoint_collision_limit():
    import numpy as np
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing_mpc import predict_bore_motion_clear

    bore = BoreSpec(center_m=(0.,0.,0.),inner_radius_m=.014,axial_thickness_m=.012)
    old = np.array([[.009145,-.0005,0.],[.009145,-.0001,0.]])
    retract = old + [0.,-.005,0.]
    assert predict_bore_motion_clear(old,retract,(bore,),.005,separating=True)
    assert not predict_bore_motion_clear(old+.00002*np.array([1.,0.,0.]),retract,(bore,),.005,separating=True)
    assert not predict_bore_motion_clear(old,old+[.00002,-.00005,0.],(bore,),.005,separating=True)


def test_r69_empty_handoff_wrist_clears_outboard_before_unloaded_lift():
    import numpy as np
    from dh116.rl.routing_handoff import empty_handoff_lift

    origin = np.array([.675,.135,.505])
    early,right = empty_handoff_lift(origin,.12)
    assert early == 0.
    assert origin[0] < right[0] < origin[0]+.065
    np.testing.assert_allclose(right[1:],origin[1:])
    rise,right = empty_handoff_lift(origin,2.55)
    assert rise >= .060
    assert .055 <= right[0]-origin[0] <= .075
    assert right[2] >= origin[2]+.060

def test_r70_optical_peg_keepout_protects_both_the_sweep_and_outboard_lift():
    import numpy as np
    from dh116.env.routing import PegSpec
    from dh116.rl.routing_handoff import handoff_clearance

    peg = PegSpec('peg_0',(.50,.04,.578), radius_m=.016,half_length_m=.070)
    other = np.array([[.65,-.22,.49]])
    under = np.array([[.568,.04,.520]])
    assert not handoff_clearance(under,other,[0.,0.,.060],table_z=.30,front_x=.28,pegs=(peg,))
    assert not handoff_clearance(under,other,[0.,0.,.116],table_z=.30,front_x=.28,pegs=(peg,))
    assert handoff_clearance(under,other,[.065,0.,0.],table_z=.30,front_x=.28,pegs=(peg,))
    assert handoff_clearance(under+[.065,0.,0.],other,[0.,0.,.065],
                            table_z=.30,front_x=.28,pegs=(peg,),peg_margin_m=.040)


def test_r70_physical_catch_can_rearm_after_the_sending_pinch_is_lost():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    contact = dict(left_palm_n=.18,left_total_n=.40,left_loaded_digits=1,table_n=.02)
    assert entry.retain_caught_cable(contact,right_lost_windows=6,cable_clear=True)
    assert entry.retain_caught_cable(contact,right_lost_windows=33,cable_clear=True)
    assert not entry.retain_caught_cable(contact,right_lost_windows=36,cable_clear=True)
    assert entry.retain_caught_cable(contact,right_lost_windows=64,cable_clear=True,opposing_support=True)
    assert not entry.retain_caught_cable(contact,right_lost_windows=6,cable_clear=False)
    assert not entry.retain_caught_cable(dict(contact,table_n=.76),right_lost_windows=6,cable_clear=True)


def test_r70_locked_handoff_threshold_still_requires_opposing_contact():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    assert entry.handoff_opposition_ready(.426,.12,opposing=True,cable_clear=True,paused=True,locked=True)
    assert not entry.handoff_opposition_ready(.426,.12,opposing=True,cable_clear=True,paused=True,locked=False)
    assert not entry.handoff_opposition_ready(.426,.12,opposing=False,cable_clear=True,paused=True,locked=True)
    assert not entry.handoff_opposition_ready(.426,.76,opposing=True,cable_clear=True,paused=True,locked=True)

def test_r70_outboard_lift_uses_lateral_clearance_when_positive_x_alone_is_short():
    import numpy as np
    from dh116.env.routing import PegSpec
    from dh116.rl.routing_handoff import empty_handoff_outboard, empty_handoff_waypoint, peg_handoff_clearance

    origin = np.array([.68,.135,.505])
    peg = PegSpec('peg_0',(.50,.175,.578),radius_m=.016,half_length_m=.070)
    hand = np.array([[.548,.165,.506]])
    lift = np.array([0.,0.,.070])
    assert peg_handoff_clearance(hand+[.075,0.,0.],lift,(peg,)).min() < .04
    goal = empty_handoff_outboard(origin, origin, hand, (peg,), axis=(1.,0.,0.))
    assert .055 <= goal[0]-origin[0] <= .075000001
    assert goal[1] < origin[1]
    first = empty_handoff_waypoint(origin, goal)
    np.testing.assert_allclose(first, [goal[0],origin[1],origin[2]])
    aligned = np.array([goal[0],origin[1],origin[2]])
    np.testing.assert_allclose(empty_handoff_waypoint(aligned, goal), goal)
    assert peg_handoff_clearance(hand+goal-origin,lift,(peg,)).min() >= .045

def test_r70_occluded_handoff_lift_uses_only_retained_fk_contact_with_reserve():
    from dh116.rl.routing_handoff import handoff_wire_rise

    assert handoff_wire_rise(.014,.068,retained=True,visible_fraction=.1) == .065
    assert handoff_wire_rise(.014,.068,retained=False,visible_fraction=.1) == .014
    assert handoff_wire_rise(.014,.068,retained=True,visible_fraction=.8) == .014


def test_r71_empty_hand_can_slide_out_without_deepening_the_envelope_overlap():
    import numpy as np
    from dh116.rl.routing_handoff import handoff_clearance

    moving = np.array([[.640,.052,.410], [.750,.100,.550]])
    other = np.array([[.540,.003,.365], [.645,.05205,.530]])
    kwargs = dict(table_z=.30,front_x=.28)
    along = np.array([0.,0.,.001])
    assert not handoff_clearance(moving,other,along,**kwargs)
    assert handoff_clearance(moving,other,along,**kwargs,separating_hands=True)
    assert not handoff_clearance(moving,other,[0.,-.002,0.],**kwargs,separating_hands=True)
    assert handoff_clearance(moving,other,[0.,.002,0.],**kwargs,separating_hands=True)
    fingers = np.array([[[.61,.00,.41],[.69,.02,.49]], [[.61,.14,.41],[.69,.16,.49]]])
    receiving = np.array([[[.57,.06,.38],[.68,.10,.49]]])
    assert not handoff_clearance(fingers.reshape(-1,3),receiving.reshape(-1,3),along,**kwargs)
    assert handoff_clearance(fingers.reshape(-1,3),receiving.reshape(-1,3),along,
                             hand_bounds=(fingers,receiving),**kwargs)
    assert not handoff_clearance(fingers.reshape(-1,3),receiving.reshape(-1,3),[0.,.05,0.],
                                 hand_bounds=(fingers,receiving),**kwargs,separating_hands=True)



def test_r71_lift_preload_is_bounded_and_the_wrapping_force_cap_cannot_ratchet():
    import numpy as np
    from dh116.rl.routing_handoff import PowerEntry, handoff_lift_preload

    target = np.array([1.22,.95,1.15,1.15,1.15,1.15])
    limits = np.full(5,1.153)
    loaded = handoff_lift_preload(target,limits,.35,.18,.02,opposing=True)
    np.testing.assert_allclose(loaded-target,[0.,.004,.003,.003,.003,.003])
    np.testing.assert_array_equal(handoff_lift_preload(target,limits,.70,.18,.02,opposing=True),target)
    np.testing.assert_array_equal(handoff_lift_preload(target,limits,.35,.18,.80,opposing=True),target)
    entry = PowerEntry()
    first = entry.limit_wrap_preload(target+.06,target,4.5,opposing=True)
    np.testing.assert_allclose(first,target)
    np.testing.assert_allclose(entry.limit_wrap_preload(target+.09,target+.012,3.,opposing=True),target)
