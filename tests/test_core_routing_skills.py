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


def test_diffusion_rank_executes_certified_control_and_preserves_nominal_if_rejected():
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
    mpc = RoutingMPC(CosseratFGN(position_model="cv_residual", action_chunk=True).eval(), risk_aware=False, latency_limit_ms=5000.)
    nominal = np.zeros(24)
    calls = []
    def check(action, prediction):
        assert prediction.shape == (4, n, 3)
        calls.append(action)
        return 'native_fixture_sdf'
    result = choose_diffusion(model, torch.zeros(1, SKILL_CONDITION_SIZE), np.eye(3), mpc, state, nominal,
        stage='thread_send', bore_index=0, guard=check, generator=torch.Generator().manual_seed(2),
        deadline_ms=5000.)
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
    assert value['risk_mask'][0, :3].tolist() == [True, True, False]
    assert value['risk'][0, :2].tolist() == [False, True]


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
