"""CPU contracts at the mounted Articulation and tensor command boundaries."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from dh116.env.contracts import JOINTS
from dh116.env.contracts import expand
from dh116.hand.kinematics import JOINT_NAMES
from dh116.hand.kinematics import ANGULAR_JOINT_NAMES
from dh116.hand.articulation import RegexArticulationSide
from dh116.hand.safety import TensorControl
from dh116.rl.teacher import SharedSourceIdentity as SharedSourceIdentity
from dh116.env.contracts import surfa_contr__ACTION_CONTRACT as ACTION_CONTRACT
NAMES = list(JOINTS + JOINT_NAMES + ANGULAR_JOINT_NAMES)

class Composer:

    def __init__(self):
        self.force = torch.full((3, 23, 3), 7.0)
        self.torque = self.force.clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.force[ids] = 0
        self.torque[ids] = 0

class View:

    def __init__(self):
        self.prim_paths = [f'/World/envs/env_{i}/leftHand/wrist_fixed' for i in (10, 0, 2)]
        self.q = torch.tensor([10.0, 0.0, 2.0])[:, None].repeat(1, 17)
        self.qd = self.q + 0.25
        self.targets = self.q + 100
        self.velocity = self.q + 200
        self.effort = self.q + 300
        self.root = torch.zeros(3, 7)
        self.root[:, 0] = torch.tensor([10.0, 0.0, 2.0])
        self.root[:, 6] = 1
        self.root_velocity = torch.ones(3, 6)
        self.calls = []

    def get_dof_positions(self):
        return self.q

    def get_dof_velocities(self):
        return self.qd

    def get_dof_position_targets(self):
        return self.targets

    def get_root_transforms(self):
        return self.root

    def get_root_velocities(self):
        return self.root_velocity

    def get_link_transforms(self):
        return self.root[:, None].repeat(1, 23, 1)

    def get_link_velocities(self):
        return self.root_velocity[:, None].repeat(1, 23, 1)

    def write(self, key, data, indices):
        target = getattr(self, key)
        assert data.shape == target.shape, 'SDK selected setters require a full-view payload'
        target[indices] = data[indices]
        self.calls.append((key, indices.clone()))

    def set_dof_position_targets(self, data, indices):
        self.write('targets', data, indices)

    def set_dof_velocity_targets(self, data, indices):
        self.write('velocity', data, indices)

    def set_dof_actuation_forces(self, data, indices):
        self.write('effort', data, indices)

    def apply_forces_and_torques_at_position(self, force_data, torque_data, position_data, indices, is_global):
        assert force_data.shape == torque_data.shape == (3 * 23, 3)
        self.calls.append(('force', indices.clone()))

class Hand:
    device = 'cpu'
    joint_names = NAMES
    body_names = ['base_link'] + [f'link_{i}' for i in range(22)]
    num_instances = 3
    is_initialized = True

    def __init__(self):
        self.root_physx_view = View()
        v = self.root_physx_view
        self.data = SimpleNamespace(joint_pos_target=v.targets.clone(), joint_vel_target=v.velocity.clone(), joint_effort_target=v.effort.clone())
        self.permanent_wrench_composer = Composer()
        self.instantaneous_wrench_composer = Composer()
        self.actuators = {'active': SimpleNamespace(stiffness=torch.ones(3, 6))}

    def reset(self, env_ids):
        self.permanent_wrench_composer.reset(env_ids)
        self.instantaneous_wrench_composer.reset(env_ids)

    def cache(self, key, value, joint_ids, env_ids):
        ids = torch.arange(17) if joint_ids is None else torch.as_tensor(joint_ids)
        getattr(self.data, key)[env_ids[:, None], ids] = value

    def set_joint_position_target(self, value, joint_ids=None, env_ids=None):
        self.cache('joint_pos_target', value, joint_ids, env_ids)

    def set_joint_velocity_target(self, value, joint_ids=None, env_ids=None):
        self.cache('joint_vel_target', value, joint_ids, env_ids)

    def set_joint_effort_target(self, value, joint_ids=None, env_ids=None):
        self.cache('joint_effort_target', value, joint_ids, env_ids)

    def write_joint_state_to_sim(self, q, qd, env_ids):
        self.root_physx_view.q[env_ids] = q
        self.root_physx_view.qd[env_ids] = qd

    def write_root_pose_to_sim(self, pose, env_ids):
        self.root_physx_view.root[env_ids] = pose[:, [0, 1, 2, 4, 5, 6, 3]]

    def write_root_velocity_to_sim(self, velocity, env_ids):
        self.root_physx_view.root_velocity[env_ids] = velocity

    def write_joint_stiffness_to_sim(self, *args, **kwargs):
        pass

    def write_joint_effort_limit_to_sim(self, *args, **kwargs):
        pass

    def write_data_to_sim(self):
        raise AssertionError('selected reset must preserve other instantaneous wrenches')

def articulation():
    hand = Hand()
    ids = (0, 2, 10)
    return (RegexArticulationSide(hand, ids, tuple((f'/World/envs/env_{i}' for i in ids)), '/wrist_fixed'), hand)

def test_actual_regex_row_mapping_owns_reads_and_orders_selected_targets():
    (side, hand) = articulation()
    state = side.read()
    assert state['q'][:, 0].tolist() == [0, 2, 10] and state['root_pose_wxyz'][:, 3].tolist() == [1, 1, 1]
    hand.root_physx_view.q.add_(40)
    assert state['q'][:, 0].tolist() == [0, 2, 10]
    side.set_joint_position_target(torch.tensor([[31.0, 32.0], [41.0, 42.0]]), joint_ids=[0, 3], env_ids=[10, 0])
    assert hand.data.joint_pos_target[:2, [0, 3]].tolist() == [[31, 32], [41, 42]]
    for invalid in ([2, 2], [3], [2.5]):
        with pytest.raises(ValueError):
            side.rows(invalid)

def test_selected_reset_preserves_peer_state_targets_and_pending_reactions():
    (side, hand) = articulation()
    before = side.read()
    force = hand.instantaneous_wrench_composer.force.clone()
    q = torch.zeros(1, 17)
    q[:, :11] = torch.tensor(expand([0.2] * 6))
    qd = torch.zeros_like(q)
    pose = torch.tensor([[0.3, 0.4, 0.5, 1.0, 0.0, 0.0, 0.0]])
    side.reset(env_ids=[2], root_pose_wxyz=pose, joint_pos=q, joint_vel=qd, active_effort_limit_nm=0.2)
    after = side.read()
    for key in ('q', 'qd', 'backend_targets', 'root_pose_wxyz', 'root_velocity'):
        torch.testing.assert_close(after[key][[0, 2]], before[key][[0, 2]], rtol=0, atol=0)
    torch.testing.assert_close(after['backend_targets'][1], q[0], rtol=0, atol=0)
    torch.testing.assert_close(after['root_pose_wxyz'][1], pose[0], rtol=0, atol=0)
    assert torch.equal(hand.instantaneous_wrench_composer.force[:2], force[:2]) and (not hand.instantaneous_wrench_composer.force[2].any())
    assert all((rows.tolist() == [2] for (_, rows) in hand.root_physx_view.calls))

def control_fixture(*, soft_constraints=False):
    writes = []
    sides = {}
    for name in ('left', 'right'):
        sides[name] = SimpleNamespace(joint_names=NAMES, hand=SimpleNamespace(permanent_wrench_composer=SimpleNamespace(reset=lambda : writes.append('reset'))), set_wrenches=lambda **kw: writes.append(kw), set_joint_position_target=lambda *a, **kw: writes.append('target'))
    if soft_constraints:
        limits = torch.tensor([-1.0, 2.0]).expand(2, 17, 2)
        for side in sides.values():
            side.row_indices = torch.arange(2)
            side.hand.root_physx_view = SimpleNamespace(get_dof_limits=lambda: limits)
    batch = SimpleNamespace(sides=sides, write_data_to_sim=lambda : writes.append('write'))
    roots = torch.zeros(2, 2, 7, dtype=torch.float64)
    roots[:, :, 3] = 1
    roots[:, :, 2] = 0.6
    roots[:, 0, 0] = -0.1
    roots[:, 1, 0] = 0.1
    q = torch.zeros(2, 2, 17, dtype=torch.float32)
    q[:, :, :11] = torch.tensor(expand([0.2] * 6))
    state = dict(q=q, qd=torch.zeros_like(q), backend_targets=q.clone(), root_pose_wxyz=roots.clone(), link_pose_xyzw=torch.zeros(2, 2, 1, 7, dtype=torch.float64), body_com_pose_w=torch.zeros(2, 2, 1, 7, dtype=torch.float64))
    control = TensorControl(batch, roots, {'left.pad': dict(side='left', body_index=0),
                                           'right.pad': dict(side='right', body_index=0)},
                            ('left.pad', 'right.pad', 'table'), isolate_constraints=soft_constraints,
                            soft_constraints=soft_constraints)
    stamp = SharedSourceIdentity(1, 2, (0, 1), 'run', ('a', 'b'), ('rod0', 'rod1'), (1, 1), (0, 0), 2, 2 / 480, 1 / 480, 1 / 480, 2 / 480, 4.0, 'a' * 64, 'cpu_fixture')
    action = torch.full((2, 24), 0.2)
    action[1] *= -1
    tr = control.prepare(action, state, torch.full((2, 2), 0.01), roots, stamp=stamp)
    w = torch.zeros(2, 3, 6, dtype=torch.float64)
    source = dict(source_solver_id=1, parent_num_envs=2, run_uuid='run', source_physics_step=2, applied_physics_step=3, rod_ticks=(0, 0), episode_uids=('a', 'b'), reset_ids=(1, 1), solver_time_s=4.0, mesh_wrenches=w)
    return (control, stamp, state, tr, w, source, writes)

def test_all24_commands_and_com_wrench_reach_one_owned_sdk_transaction():
    (control, stamp, state, tr, w, source, writes) = control_fixture()
    finger = 0.2 + torch.tensor([0.2, -0.2])[:, None] * ACTION_CONTRACT['joint_rate_rad_s'] / 480
    for expected in tr['expected']:
        torch.testing.assert_close(expected[:, :6], finger.expand(-1, 6).float(), atol=1e-07, rtol=0)
        for (lo, rate) in ((6, 'translation_rate_m_s'), (9, 'rotation_rate_rad_s')):
            delta = torch.tensor([0.2, -0.2])[:, None].expand(-1, 3) * ACTION_CONTRACT[rate] / 480
            torch.testing.assert_close(expected[:, lo:lo + 3], delta, atol=1e-09, rtol=1e-05)
    state['link_pose_xyzw'][..., 0] = 48.125
    state['body_com_pose_w'][..., 0] = 48.13500000023
    w[:, :, 1] = 2.0
    w[:, :, 5] = 0.125
    control.submit(tr, stamp=stamp, wrenches=w, state=state, reaction_source=source)
    issued = [row for row in writes if isinstance(row, dict)]
    for row in issued:
        torch.testing.assert_close(row['torques'][:, :, 2], torch.full((2, 1), 0.10499999954).float(), rtol=0, atol=0)
    assert writes.count('write') == 1 and len(issued) == 2
    for s in (0, 1):
        state['backend_targets'][:, s, control.write_ids[s]] = tr['expected'][s]
    after = replace(stamp, sdk_step=3, rod_ticks=(12, 12), solver_time_s=4 + 1 / 480)
    assert not control.finish(tr, state, stamp=after).any()
    with pytest.raises(ValueError):
        control.submit(tr, stamp=stamp, wrenches=w, state=state, reaction_source=source)

@pytest.mark.parametrize('fault', ['source', 'buffer', 'force_limit', 'nonfinite_com'])
def test_reaction_faults_are_rejected_before_any_sdk_write(fault):
    (control, stamp, state, tr, w, source, writes) = control_fixture()
    if fault == 'source':
        source['reset_ids'] = (2, 1)
    elif fault == 'buffer':
        source['mesh_wrenches'] = w.clone()
    elif fault == 'force_limit':
        w[0, 0, 0] = 30 + 1e-07
    else:
        state['body_com_pose_w'][0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError):
        control.submit(tr, stamp=stamp, wrenches=w, state=state, reaction_source=source)
    assert not writes

def test_full_control_rejects_only_the_unsafe_reaction_row_before_sdk_write():
    control, stamp, state, tr, w, source, writes = control_fixture()
    control.isolate_constraints = True
    old = [row[1].clone() for row in tr['expected']]
    w[0, 0, 0] = 30 + 1e-7
    w[1, 0, 0] = 7
    control.submit(tr, stamp=stamp, wrenches=w, state=state, reaction_source=source)
    assert tr['constraint_failure'].tolist() == [True, False]
    issued = [row for row in writes if isinstance(row, dict)]
    assert issued[0]['forces'][:, 0, 0].tolist() == [0, 7]
    for side, expected in enumerate(tr['expected']):
        torch.testing.assert_close(expected[0], state['backend_targets'][0, side, control.write_ids[side]])
        torch.testing.assert_close(expected[1], old[side], atol=0, rtol=0)
    assert w[0, 0, 0] > 30


def test_soft_training_caps_submitted_force_without_altering_evidence_or_terminating():
    control, stamp, state, transaction, wrench, source, writes = control_fixture(soft_constraints=True)
    wrench[0, 0, :3] = torch.tensor([60.0, 80.0, 0.0])
    wrench[0, 0, 5] = 5.0
    wrench[1, 0, 1] = 17.0
    measured_wrench = wrench.clone()
    control.submit(transaction, stamp=stamp, wrenches=wrench, state=state, reaction_source=source)
    left = next(row for row in writes if isinstance(row, dict))
    torch.testing.assert_close(left['forces'][:, 0], torch.tensor([[24., 32., 0.], [0., 17., 0.]]))
    torch.testing.assert_close(left['torques'][:, 0, 2], torch.tensor([2.0, 0.0]))
    assert torch.equal(wrench, measured_wrench)
    assert not transaction['constraint_failure'].any()
    after = replace(stamp, sdk_step=3, rod_ticks=(12, 12), solver_time_s=4 + 1 / 480)
    joint = control.active[0][1]
    state['q'][:, 0, joint] = torch.tensor([-1.24, -1.26])
    assert control.finish(transaction, state, stamp=after).tolist() == [False, True]
    assert transaction['soft_joint_limit'].tolist() == [1.0, 1.0]


def test_wrist_projection_matches_issued_mount_targets_at_rotated_hard_stop():
    control, stamp, state, _, _, _, _ = control_fixture(soft_constraints=True)
    control.invalidate()
    # 45 degrees about Y means that independently clipping the local X
    # drive reduces world Z for this target.
    angle = torch.tensor(torch.pi / 8, dtype=torch.float64)
    anchors = state['root_pose_wxyz']
    anchors[..., 3] = angle.cos()
    anchors[..., 5] = angle.sin()
    control.palms[:] = torch.tensor([-0.089, 0., 0.089])
    base = anchors.clone()
    base[..., :3] += control.palms
    transaction = control.prepare(torch.zeros(2, 24), state, torch.full((2, 2), 0.0021, dtype=torch.float64),
                                  base, stamp=stamp)
    local = torch.stack([x[:, 6:9].double() for x in transaction['expected']], dim=1)
    c = s = 2 ** -0.5
    world = anchors[..., :3] + torch.stack((local[..., 0] * c + local[..., 2] * s, local[..., 1],
                                           -local[..., 0] * s + local[..., 2] * c), dim=-1)
    projection = transaction['projection']
    assert local.abs().max() <= 0.100000002
    assert not transaction['constraint_failure'].any()
    assert (world[..., 2] >= base[..., 2] - 1e-8).all()
    torch.testing.assert_close(projection['projected_root_poses'][..., :3], world, atol=1e-9, rtol=0)
    torch.testing.assert_close(projection['palm_offsets_m'], world - control.roots[..., :3], atol=1e-9, rtol=0)



def test_clamp_lift_dwell_is_consecutive_and_lane_local():
    from dh116.hand.safety import stable_clamp_step
    ticks = torch.zeros(2, dtype=torch.long)
    for _ in range(95):
        ticks, unlocked = stable_clamp_step(ticks, torch.tensor([True, True]), required_steps=96)
    assert not unlocked.any()
    ticks, unlocked = stable_clamp_step(ticks, torch.tensor([True, False]), required_steps=96)
    assert unlocked.tolist() == [True, False]
    assert ticks.tolist() == [96, 0]
    ticks, unlocked = stable_clamp_step(ticks, torch.tensor([False, True]), required_steps=96)
    assert ticks.tolist() == [0, 1] and not unlocked.any()



def test_reduced_dof_wrist_alignment_does_not_need_finger_arrival():
    from dh116.physics.runtime import NativeTensorPhysicsRuntime
    fields = dict(wrist_goal_m=torch.tensor([0.009, 0.001, 0.012]),
                  wrist_goal_rad=torch.tensor([0.1, 0.2, 0.1]))
    assert NativeTensorPhysicsRuntime.wrist_aligned(fields).tolist() == [True, False, False]


def test_coordinated_lift_preserves_clamp_until_lost_and_shares_mount_headroom():
    control, stamp, state, _, _, _, _ = control_fixture(soft_constraints=True)
    control.invalidate()
    control.fixed_fingers = (3, 4, 5, 9, 10, 11)
    anchors = state['root_pose_wxyz']
    angle = torch.tensor(torch.pi / 8, dtype=torch.float64)
    anchors[0, 0, 3] = angle.cos()
    anchors[0, 0, 5] = angle.sin()
    root = control.roots
    control.palms[0, 0, 0] = -0.085
    control.palms[0, 0, 2] = 0.1 * 2 ** .5 - 0.085 - 0.000025
    measured = root.clone()
    measured[..., :3] += control.palms
    pose = torch.cat([state['q'][:, side, control.active[side]].double()
                      for side in (0, 1)], dim=1)
    action = torch.zeros(2, 24)
    action[:, :12] = -1
    action[:, (14, 17)] = torch.tensor([1., -.25])
    actor_request = action.clone()

    def prepare(clamped, reference, ready, clearance=.01):
        control.pending = None
        return control.prepare(action, state, torch.full((2, 2), clearance, dtype=torch.float64),
                               measured, stamp=stamp, grasp_lift=(clamped, reference, ready))

    clamped = torch.tensor([True, False])
    ready = torch.tensor([True, False])
    reference = pose.clone()
    reference[1] = torch.nan
    good = prepare(clamped, reference, ready)
    dz = good['projection']['projected_root_poses'][..., 2] - measured[..., 2]
    torch.testing.assert_close(dz[0, 0], dz[0, 1], rtol=0, atol=1e-8)
    assert 0 < dz[0, 0] <= .000026
    assert dz[1, 0] > 0 > dz[1, 1]
    for side in (0, 1):
        first = state['backend_targets'][0, side, control.active[side][0]]
        assert 0 < first - good['expected'][side][0, 0] < .001
        torch.testing.assert_close(good['expected'][side][:, 3:6],
                                   state['backend_targets'][:, side, control.active[side][3:]])
    assert torch.equal(action, actor_request)
    assert not good['constraint_failure'].any()

    # Losing support releases both the finger band and coordinated wrist command.
    reference[0] = torch.nan
    recovery = prepare(torch.zeros_like(clamped), reference, torch.zeros_like(ready))
    dz = recovery['projection']['projected_root_poses'][..., 2] - measured[..., 2]
    assert dz[0, 0] > 0 > dz[0, 1]
    assert (state['backend_targets'][0, 0, control.active[0][0]]
            - recovery['expected'][0][0, 0]) > .002

    # On re-acquisition the measured shape can differ from the old command.
    # Bring the target back at its normal rate before permitting lift.
    reference[0] = pose[0]
    state['backend_targets'][0, 0, control.active[0][0]] += .09
    catchup = prepare(clamped, reference, ready)
    dz = catchup['projection']['projected_root_poses'][..., 2] - measured[..., 2]
    torch.testing.assert_close(dz[0], torch.zeros_like(dz[0]), atol=1e-8, rtol=0)
    drift = state['backend_targets'][0, 0, control.active[0][0]] - catchup['expected'][0][0, 0]
    assert .002 < drift <= .002501

    # Infeasible hold at the table must go through the original safe projection.
    blocked = prepare(clamped, reference, torch.zeros_like(ready), clearance=.0019)
    assert blocked['constraint_failure'][0]
    required_z = root[..., 2] + blocked['projection']['safe_z_offset_m']
    assert (blocked['projection']['projected_root_poses'][0, :, 2] >= required_z[0] - 1e-8).all()


def test_per_hand_capture_survives_load_dip_and_requires_current_bilateral_for_ascent():
    from dh116.physics.runtime import NativeTensorPhysicsRuntime

    rt = NativeTensorPhysicsRuntime.__new__(NativeTensorPhysicsRuntime)
    rt.ctrl, _, rt.state, _, _, _, _ = control_fixture(soft_constraints=True)
    rt.gated_lift = True
    rt._clamp_dwell_steps = 96
    rt._clamp_steps = torch.zeros(2, dtype=torch.long)
    rt._stable_clamp_s = rt._clamp_steps.double()
    rt._lift_unlocked = rt._clamp_steps.bool()
    rt._grasp_latched = rt._lift_unlocked.clone()
    rt._grasp_pose = torch.full((2, 12), torch.nan, dtype=torch.float64)
    rt._grasp_force = torch.zeros((2, 2, 2), dtype=torch.float64)
    rt._held_measured_q = rt._grasp_pose.clone()
    rt._filtered_load = torch.zeros_like(rt._grasp_force)
    rt._force_integral = torch.zeros_like(rt._grasp_force)
    rt._hold_trim = torch.zeros_like(rt._grasp_force)
    rt._hand_ticks = torch.zeros((2, 2), dtype=torch.long)
    rt._hand_lost_ticks = torch.zeros_like(rt._hand_ticks)
    z = torch.zeros(2)
    rt.reward = SimpleNamespace(_median=z, _min=z)
    rt.config = SimpleNamespace(success={'net_lift_m': .03})
    rt.last = SimpleNamespace(fields=dict(median_z=z, min_z=z, off_table=z.bool(), no_external_support=z.bool()))
    rt.state['backend_targets'][0, 0, rt.ctrl.active[0][0]] = .21
    loads = torch.full_like(rt._grasp_force, .41)
    def step(left, right):
        sides = torch.tensor([[left, right], [False, False]])
        rt._count_clamp(sides.all(1), sides, loads)
    for _ in range(8):
        step(True, False)
    assert rt._grasp_pose[0, 0].item() == pytest.approx(.21)
    assert rt._grasp_pose[0, 6:].isnan().all() and rt._grasp_pose[1].isnan().all()
    rt.state['backend_targets'][0, 0, rt.ctrl.active[0][0]] = .35
    for _ in range(96):
        step(True, True)
    assert rt._grasp_lift_control()[2].tolist() == [True, False]
    anchor = rt._grasp_pose[0].clone()
    loads.fill_(.12)
    step(False, True)
    assert rt._grasp_lift_control()[0].tolist() == [True, False]
    assert not rt._grasp_lift_control()[2].any()
    torch.testing.assert_close(rt._grasp_pose[0], anchor)
    assert (rt._grasp_force[0] == .41).all()
    for _ in range(95):
        step(True, True)
    assert not rt._lift_unlocked.any()
    step(True, True)
    assert rt._lift_unlocked.tolist() == [True, False]
    torch.testing.assert_close(rt._grasp_pose[0], anchor)

    loads[:, 0] = 0
    for _ in range(120):
        step(False, True)
    assert rt._grasp_pose[0, :6].isnan().all() and rt._grasp_force[0, 0].count_nonzero() == 0
    torch.testing.assert_close(rt._grasp_pose[0, 6:], anchor[6:])
    assert not rt._lift_unlocked[0]


@pytest.mark.parametrize('style,digits', [('pinch', 2), ('tripod', 3), ('power', 5)])
def test_reference_closure_preserves_authority_and_regulates_individual_pads(style, digits):
    from dh116.hand.safety import guided_closure_action
    q = torch.zeros((2, 12), dtype=torch.float64)
    reference = q[0].reshape(2, 6)
    request = torch.zeros((2, 24), dtype=q.dtype)
    loads = q.new_zeros(2, 2, digits + (style == 'power'))
    enabled = torch.tensor([True, False])
    guided = guided_closure_action(request, q, reference, loads, style, enabled)
    assert (guided[0, 1:digits + 1] > 0).all() and guided[0, 0] == 0
    assert guided[1].count_nonzero() == 0
    assert torch.equal(guided[:, 12:], request[:, 12:])
    loads[0, 0, 0] = 2.0
    guided = guided_closure_action(request, q, reference, loads, style, enabled)
    assert guided[0, 1] < 0 and guided[0, 2] > 0
    request[:, 1::2] = -1
    request[:, ::2] = 1
    assert torch.equal(request, guided_closure_action(request, q, reference, loads, style, enabled))

@pytest.mark.parametrize('style,digits', [('pinch', 2), ('tripod', 3), ('power', 5)])
def test_held_hand_resists_policy_reopening_while_peer_seeks(style, digits):
    from dh116.hand.safety import guided_closure_action
    q = torch.zeros((1, 12), dtype=torch.float64)
    goal = torch.full((1, 2, 6), .1, dtype=q.dtype)
    force = q.new_zeros(1, 2, digits + (style == 'power'))
    force[:, 0] = .3
    if style == 'tripod':
        force[:, 0, 0] = .6
    retained = force.clone()
    request = -torch.ones((1, 24), dtype=q.dtype)
    enabled = torch.tensor([True])
    result = guided_closure_action(request, q, goal, force, style, enabled, retained)
    torch.testing.assert_close(result[0, 1:digits+1], torch.zeros(digits, dtype=q.dtype))
    if style == 'power':
        assert (result[0, 7:12] > 0).all()
    force[0, 0, 1] = 0
    recovery = guided_closure_action(request, q, goal, force, style, enabled, retained)
    assert recovery[0, 2] > 0
    force[0, 0, 1] = 3.
    relief = guided_closure_action(request, q, goal, force, style, enabled, retained)
    assert relief[0, 2] < 0 and (request == -1).all()

def test_drive_preload_is_not_mistaken_for_lift_pose_drift():
    control, stamp, state, _, _, _, _ = control_fixture(soft_constraints=True)
    control.invalidate()
    measured = torch.cat([state['q'][:, s, ids].double() for s, ids in enumerate(control.active)], 1)
    drive = measured.clone()
    drive[:, 1] += .05
    state['backend_targets'][:, 0, control.active[0][1]] = drive[:, 1]
    action = torch.zeros((2, 24))
    action[:, (14, 17)] = 1
    ready = torch.ones(2, dtype=torch.bool)
    state['q'][1, 0, control.active[0][1]] -= .06
    trans = control.prepare(action, state, torch.full((2, 2), .02), control.roots,
                            stamp=stamp, grasp_lift=(ready, drive, ready), held_measured_q=measured)
    delta = trans['projection']['coordinated_lift_delta_m']
    assert delta[0] > 0 and delta[1] == 0


def test_latched_pi_is_per_hand_and_freezes_without_valid_opposition():
    from types import SimpleNamespace
    from dh116.physics.runtime import NativeTensorPhysicsRuntime

    load = torch.tensor([[[.4, .4], [.8, .8]]], dtype=torch.float64)
    rt = SimpleNamespace(style="pinch", _grasp_force=load.clone(), _filtered_load=load.clone(),
                         _hold_trim=torch.zeros_like(load), _force_integral=torch.zeros_like(load))
    neither = torch.zeros((1, 2), dtype=torch.bool)
    left = torch.tensor([[True, False]])
    weak = .25 * load
    for _ in range(160):
        NativeTensorPhysicsRuntime._update_hold_trim(rt, weak, left, neither, neither)
    assert (rt._hold_trim[0, 0] > 0).all() and rt._hold_trim[0, 0].max() <= .03 * 160 / 480
    assert not rt._hold_trim[0, 1].any()
    frozen = rt._hold_trim.clone()
    NativeTensorPhysicsRuntime._update_hold_trim(rt, weak * 0, neither, neither, neither)
    torch.testing.assert_close(rt._hold_trim, frozen)
    NativeTensorPhysicsRuntime._update_hold_trim(rt, weak * 0, neither, neither, left)
    assert not rt._hold_trim.any() and not rt._force_integral.any()


def test_power_palm_acquisition_delays_thumb_and_reopens_only_unseated_hand():
    from dh116.physics.runtime import NativeTensorPhysicsRuntime

    open_goal = torch.zeros(1, 2, 6)
    closed_goal = torch.full((2, 6), .9)
    measured = open_goal.clone()
    runtime = SimpleNamespace(
        n=1, _power_entry_gap=torch.tensor([[.006, .020]]),
        _power_entry_ticks=torch.full((1, 2), 23), _power_open_goal=open_goal,
        _power_seated_z=torch.zeros(1, 2), clear=torch.full((1, 2), .020),
        _closure_goal=closed_goal, state={'q': measured, 'backend_targets': measured.clone()},
        nodes=torch.zeros(1, 41, 3), wrist_stations=torch.tensor([[7, 33]]),
        power_palm_approach=torch.tensor([.07, .07]), _lift_unlocked=torch.tensor([False]),
        ctrl=SimpleNamespace(active=(list(range(6)), list(range(6))), roots=torch.zeros(1, 2, 7),
                             palms=torch.zeros(1, 2, 3), rates={'wrist_rate_m_s': .05}),
    )
    policy = torch.ones(1, 24)
    held = torch.zeros(1, 2, dtype=torch.bool)
    anchor = torch.full_like(open_goal, torch.nan)
    halted = torch.tensor([False])
    command, goal = NativeTensorPhysicsRuntime._power_palm_command(runtime, policy, halted, held, anchor)
    assert not command[0, :2].any() and not command[0, 6:12].any()
    torch.testing.assert_close(goal[0, 0, :2], open_goal[0, 0, :2])
    torch.testing.assert_close(goal[0, 0, 2:], closed_goal[0, 2:])
    torch.testing.assert_close(goal[0, 1], open_goal[0, 1])
    measured[0, 0, 2:] = closed_goal[0, 2:]
    command, goal = NativeTensorPhysicsRuntime._power_palm_command(runtime, policy, halted, held, anchor)
    assert command[0, :2].all()
    torch.testing.assert_close(goal[0, 0], closed_goal[0])
    runtime.clear[0, 0] = .0021
    command, goal = NativeTensorPhysicsRuntime._power_palm_command(runtime, policy, halted, held, anchor)
    assert not command[0, :6].any() and command[0, 14] > 0
    torch.testing.assert_close(goal[0, 0], runtime.state['backend_targets'][0, 0])
    runtime._power_entry_gap[0, 0] = .015
    command, goal = NativeTensorPhysicsRuntime._power_palm_command(runtime, policy, halted, held, anchor)
    assert not command[0, :6].any() and command[0, 14] > 0
    torch.testing.assert_close(goal[0, 0], runtime.state['backend_targets'][0, 0])
    runtime.clear[0, 0] = .020
    held[0, 1] = True
    anchor[0, 1] = .7
    _, goal = NativeTensorPhysicsRuntime._power_palm_command(runtime, policy, halted, held, anchor)
    torch.testing.assert_close(goal[0, 0], open_goal[0, 0])
    torch.testing.assert_close(goal[0, 1], anchor[0, 1])

@pytest.fixture
def horizontal_routing_handoff():
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['horizontal_single_bore']
    bore = board.bores[0].bore
    center = np.asarray(bore.center_m)
    forward = bore.frame[:, 1]
    positions = np.stack((center - 0.5 * forward, center - 0.06 * forward))
    poses = np.column_stack((positions, np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))))
    expert = SingleLaneRoutingExpert(
        0, board, plan_board_route(board), start_mode='airborne', wire_length_m=1.0,
        wire_radius_m=0.005, anchor_poses_wxyz=poses,
        initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
    )
    pads = {side: dict(base_pos=pos, base_rot=np.eye(3), pocket=pos, thumb=pos, index=pos, palm=pos)
            for side, pos in zip(('left', 'right'), positions, strict=True)}
    contacts = dict(fixture_loads_n={}, table_n=0.0, left_total_n=0.75, right_thumb_n=0.0,
                    right_index_n=0.0, right_thumb_station_m=None, right_index_station_m=None)
    expert.ledger.set_initial_anchors(0.45, 0.95)
    wire = center + np.linspace(-0.95, 0.035, 41)[:, None] * forward + 0.001 * bore.frame[:, 0]
    return expert, bore, pads, contacts, wire


@pytest.mark.parametrize('stage', ('thread_bypass', 'thread_receive'))
def test_routing_handoff_holds_last_left_target_when_crossing_leaves_aperture(stage, horizontal_routing_handoff):
    import numpy as np

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert.ledger.begin_planned_release(kind='bore_exit_handoff:bore_0', sim_time_s=0.0,
                                        left_force_n=0.75, exposed_m=0.025)
    expert._enter(stage, 0.0, pads)

    prior_target = expert.step(0.05, wire, pads, contacts)[0][0].copy()
    assert not np.array_equal(prior_target, pads['left']['base_pos'])

    outside = wire + 0.045 * bore.frame[:, 0]
    held_target = expert.step(0.10, outside, pads, contacts)[0][0]
    np.testing.assert_array_equal(held_target, prior_target)




@pytest.mark.parametrize('node_count', [41, 81])
def test_routing_table_pickup_turns_above_the_wire_before_closing(horizontal_routing_handoff, node_count):
    import numpy as np

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    flat_wire = np.column_stack((
        np.full(node_count, 0.430),
        np.linspace(-0.5, 0.5, node_count),
        np.full(node_count, expert.table_top_z + expert.wire_radius_m),
    ))
    thumb = 1 if node_count == 41 else 0
    thumb_step = 0.0012 if node_count == 41 else 0.0015
    expert._enter('pickup_descend', 0.0, pads)

    pre_pos, pre_rot, pre_q = (v.copy() for v in expert.step(1.2, flat_wire, pads, contacts))
    closing_pos, closing_rot, closing_q = (v.copy() for v in expert.step(2.1, flat_wire, pads, contacts))
    sliding_wire = flat_wire + np.array([0.025, 0.0, 0.0])
    at_wire_pos, at_wire_rot, at_wire_q = (v.copy() for v in expert.step(2.75, sliding_wire, pads, contacts))
    np.testing.assert_allclose(at_wire_pos[1, :2], closing_pos[1, :2])
    pickup_y_offset = 0.02141920 if node_count == 41 else -0.00445264
    selected_y = at_wire_pos[1, 1] - pickup_y_offset
    assert np.min(np.abs(flat_wire[:, 1] - selected_y)) < 1e-12
    assert pre_pos[1, 2] > closing_pos[1, 2] + 0.040
    assert closing_pos[1, 2] > at_wire_pos[1, 2]
    np.testing.assert_allclose(pre_rot[1], closing_rot[1])
    np.testing.assert_allclose(closing_rot[1], at_wire_rot[1])
    assert pre_q[1, 2] < closing_q[1, 2] < at_wire_q[1, 2]
    goal = [0.44546940, 0.03943490, 0.72175590] if node_count == 41 else [0.39708154, 0.02937113, 0.72271918]
    np.testing.assert_allclose(at_wire_q[1, :3], goal)
    np.testing.assert_allclose(at_wire_q[1, 3:], 0.026)
    contacts.update(right_thumb_n=0.55, right_index_n=0.40)
    _, _, preloaded_q = expert.step(3.0, flat_wire, pads, contacts)
    thumb_at_lift = preloaded_q[1, thumb]
    assert thumb_at_lift > at_wire_q[1, thumb]
    assert expert.stage == 'pickup_descend'
    expert._enter('pickup_raise_for_power', 3.0, pads)
    settle_pos, _, settle_q = (v.copy() for v in expert.step(3.10, flat_wire, pads, contacts))
    np.testing.assert_allclose(settle_pos[1], pads['right']['base_pos'])
    assert settle_q[1, thumb] == pytest.approx(thumb_at_lift)
    lifted_pos, _, lifted_q = expert.step(3.50, flat_wire, pads, contacts)
    lift_m = 0.0015 if node_count == 41 else 0.00912
    assert lifted_pos[1, 2] == pytest.approx(pads['right']['base_pos'][2] + lift_m)
    lift_thumb_step = 0.0018 if node_count == 41 else thumb_step
    assert lifted_q[1, thumb] == pytest.approx(thumb_at_lift + lift_thumb_step)
    np.testing.assert_allclose(lifted_q[1, 3:], 0.026)
    raised_wire = flat_wire + np.array([0.0, 0.0, 0.0325])
    _, _, raised_q = (v.copy() for v in expert.step(4.0, raised_wire, pads, contacts))
    assert expert.stage == 'airborne_power_wrap'
    contacts.update(left_total_n=0.0, right_thumb_n=3.5, right_index_n=3.5)
    _, _, hold_q = (v.copy() for v in expert.step(4.20, raised_wire, pads, contacts))
    np.testing.assert_array_equal(hold_q[0], raised_q[0])
    np.testing.assert_array_equal(hold_q[1], raised_q[1])
    contacts.update(right_thumb_n=0.5, right_index_n=0.5)
    _, _, grip_q = expert.step(4.25, raised_wire, pads, contacts)
    assert (grip_q[1, 1:3] > hold_q[1, 1:3]).all()

    index_limit = 0.790 if node_count == 41 else 0.780
    expert.right_pinch_close_rad[2] = index_limit
    contacts.update(right_thumb_n=3.5, right_index_n=0.4)
    _, _, late_q = (v.copy() for v in expert.step(4.80, raised_wire, pads, contacts))
    assert late_q[1, 2] > index_limit
    contacts['right_index_n'] = 3.5
    _, _, settled_q = expert.step(4.82, raised_wire, pads, contacts)
    np.testing.assert_array_equal(settled_q[1], late_q[1])


def test_routing_peg_tabletop_tracks_material_stations_through_xy_shift(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, TABLETOP_PINCH_OFFSET_M, plan_board_route

    _, _, base_pads, base_contacts, _ = horizontal_routing_handoff
    board = preset_routing_boards()['one_peg_one_bore']
    wire = np.column_stack((np.full(81, 0.585), np.linspace(-0.5, 0.5, 81), np.full(81, 0.305)))

    def pickup(shift):
        pads = {side: {k: v + shift if v.shape == (3,) else v.copy() for k, v in hand.items()}
                for side, hand in base_pads.items()}
        positions = [pads[side]['base_pos'] for side in ('left', 'right')]
        poses = np.column_stack((positions, np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))))
        expert = SingleLaneRoutingExpert(
            0, board, plan_board_route(board), start_mode='tabletop', wire_length_m=1.0,
            wire_radius_m=0.005, anchor_poses_wxyz=poses,
            initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
        )
        shifted_wire = wire + shift
        contacts = dict(base_contacts, right_thumb_n=0.6, right_index_n=0.6,
                        right_thumb_station_m=0.6375, right_index_station_m=0.6375)
        pickup_targets = expert.step(2.75, shifted_wire, pads, contacts)[0][1].copy()
        np.testing.assert_allclose(pickup_targets - TABLETOP_PINCH_OFFSET_M[0], shifted_wire[51], atol=1e-12)
        expert._enter('pickup_raise_for_power', 3.0, pads)
        expert.step(3.10, shifted_wire, pads, contacts)
        bowed = shifted_wire.copy()
        bowed[:, 1] += np.linspace(0.002, 0.007, 81)
        bowed[:, 2] += np.linspace(0.010, 0.046, 81)
        standby = expert.step(3.70, bowed, pads, contacts)[0][0].copy()
        bowed[:, 2] += 0.018
        expert.step(3.75, bowed, pads, contacts)
        assert expert.stage == 'airborne_power_wrap'
        probe = shifted_wire[35] + [0.010, 0.0005, 0.0]
        probe[2] = 0.38
        span = bowed[-1] - bowed[0]
        station = ((probe - bowed[0]) @ span) / (span @ span)
        assert expert.table_pickup_left_station == pytest.approx(station)
        return standby

    np.testing.assert_allclose(pickup(np.array([0.0010, 0.0018, 0.0])) - pickup(np.zeros(3)),
                               [0.0010, 0.0018, 0.0], atol=1e-12)


def test_routing_tabletop_handoff_requires_measured_co_lift(horizontal_routing_handoff):
    import numpy as np

    from dh116.rl.routing import DT_CTRL, polyline_material_xyz

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.table_pickup_left_station = 0.43
    wire[:, 2] = expert.table_top_z + 0.04
    pads['left']['pocket'] = polyline_material_xyz(wire, 0.43, expert.wire_length_m)
    pads['left']['active_q_rad'] = np.array([1.31, 0.97, 1.00, 1.00, 1.03, 0.98])
    contacts.update(left_palm_n=0.10, left_loaded_digits=2, left_station_m=0.43,
                    right_thumb_n=1.2, right_index_n=1.2, right_thumb_station_m=0.70,
                    table_n=25.4)
    expert._enter('airborne_power_wrap', 0.0, pads)

    for window in range(1, 85):
        expert.step(window * DT_CTRL, wire, pads, contacts)
    assert expert.stage == 'airborne_power_wrap'
    assert not expert.ledger.planned_release_active

    contacts.update(table_n=0.2, left_total_n=55.0)
    for window in range(85, 97):
        expert.step(window * DT_CTRL, wire, pads, contacts)
    assert expert.stage == 'airborne_power_wrap'

    contacts['left_total_n'] = 0.75
    for window in range(97, 110):
        expert.step(window * DT_CTRL, wire, pads, contacts)
    assert expert.stage == 'dual_handoff_lift'
    assert not expert.ledger.planned_release_active
    np.testing.assert_allclose(expert.left_hold_rad, [1.31, 0.974, 1.008, 1.008, 1.038, 0.988])

    start_s = expert.stage_enter_s
    for window in range(1, 63):
        expert.step(start_s + window * DT_CTRL, wire, pads, contacts)
    assert not expert.ledger.planned_release_active

    raised = np.array([0.0, 0.0, 0.069])
    for side in pads.values():
        side['base_pos'] = side['base_pos'] + raised
        side['pocket'] = side['pocket'] + raised
    contacts.update(right_thumb_n=0.0, right_index_n=0.0, left_loaded_digits=1)
    for window in range(63, 77):
        expert.step(start_s + window * DT_CTRL, wire + raised, pads, contacts)
    assert expert.stage == 'dual_handoff_lift'
    assert not expert.ledger.planned_release_active

    contacts['left_loaded_digits'] = 2
    for window in range(77, 88):
        expert.step(start_s + window * DT_CTRL, wire + raised, pads, contacts)
        if expert.stage == 'terminal_regrasp':
            break
    assert expert.stage == 'terminal_regrasp'
    assert expert.ledger.planned_release_active
    _, _, targets = expert.step(expert.stage_enter_s + DT_CTRL, wire + raised, pads, contacts)
    np.testing.assert_array_equal(targets[0], expert.left_hold_rad)



@pytest.mark.parametrize('relative_z, admissible', [(-0.030, True), (-0.240, False)])
def test_routing_terminal_airborne_checks_the_local_grasp_geometry(
    horizontal_routing_handoff, relative_z, admissible,
):
    import numpy as np

    from dh116.rl.routing import WIDE_RELEASE_PINCH_RAD, R_SEND_Y_QUAT_WXYZ, TERMINAL_AIR_AXIS_LOCAL
    from dh116.rl.routing import _quat_wxyz_to_rotmat, _rot_between

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    wire[:, 2] = 0.390
    wire[[0, -1], 2] = expert.table_top_z + expert.wire_radius_m
    contacts['table_n'] = 0.05
    pads['right']['base_pos'] = np.array([0.505, 0.420, 0.490])
    expert._enter('terminal_regrasp', 0.0, pads)
    pads['right']['base_pos'] = np.array([0.590, 0.435, 0.620])
    nominal = _quat_wxyz_to_rotmat(R_SEND_Y_QUAT_WXYZ)
    expected_rotation = _rot_between(nominal @ TERMINAL_AIR_AXIS_LOCAL[1], [0, 1, 0], max_rad=np.pi) @ nominal
    pads['right']['base_rot'] = expected_rotation
    pads['right']['active_q_rad'] = WIDE_RELEASE_PINCH_RAD.copy()
    pads['right']['collision_points_w'] = pads['right']['base_pos'] + np.array([[0.0, 0.0, relative_z]])

    _, rotation, q = expert.step(2.85, wire, pads, contacts)
    np.testing.assert_allclose(rotation[1], expected_rotation, atol=1e-10)
    np.testing.assert_array_equal(q[1], WIDE_RELEASE_PINCH_RAD)
    assert (expert.terminal_airborne_pinch is True) == admissible

    if admissible:
        contacts.update(right_thumb_n=0.25, right_index_n=0.25)
        _, _, q = expert.step(3.60, wire, pads, contacts)
        np.testing.assert_array_equal(q[1], WIDE_RELEASE_PINCH_RAD)
        assert expert.terminal_close_s == 0.0


def test_routing_tabletop_accepts_measured_power_when_right_unloads(horizontal_routing_handoff):
    import numpy as np

    from dh116.rl.routing import DT_CTRL, polyline_material_xyz

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.table_pickup_left_station = 0.43
    wire = np.linspace(wire[0], wire[-1], 81)
    wire[:, 2] = expert.table_top_z + 0.05
    expert.table_pickup_anchor = (0.64, polyline_material_xyz(wire, 0.64, expert.wire_length_m))
    pads['left']['pocket'] = polyline_material_xyz(wire, 0.43, expert.wire_length_m)
    pads['left']['active_q_rad'] = np.array([1.31, 0.97, 1.00, 1.00, 1.03, 0.98])
    contacts.update(left_total_n=1.6, left_palm_n=0.8, left_loaded_digits=2, left_station_m=0.43,
                    right_thumb_n=0.0, right_index_n=0.0,
                    left_digit_loads_n=(0.4, 0.4, 0.0, 0.0, 0.0))

    expert._enter('airborne_power_wrap', 0.0, pads)
    expert.table_power_close_s = 0.5
    for window in range(10):
        expert.step(0.7 + window * DT_CTRL, wire, pads, contacts)

    assert expert.stage == 'dual_handoff_lift'
    assert expert.ledger.right_station_m == 0.64
    assert not expert.ledger.planned_release_active

    captured = expert.left_hold_rad.copy()
    contacts.update(left_loaded_digits=1, left_digit_loads_n=(0.4, 0.0, 0.0, 0.0, 0.0))
    _, _, targets = expert.step(expert.stage_enter_s + DT_CTRL, wire, pads, contacts)
    assert targets[0, 2] > captured[2]
    np.testing.assert_array_equal(targets[0, [0, 1, 3, 4, 5]], captured[[0, 1, 3, 4, 5]])


def test_routing_left_anchor_squeeze_tracks_force_after_the_committed_grasp(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import CLOSED_POWER_RAD, DT_CTRL, SingleLaneRoutingExpert, plan_board_route

    _, _, pads, contacts, _ = horizontal_routing_handoff
    board = preset_routing_boards()['one_peg_one_bore']
    positions = np.stack([pads[side]['base_pos'] for side in ('left', 'right')])
    poses = np.column_stack((positions, np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))))
    locked_q = np.array([1.24, 0.97, 1.212, 1.20, 1.12, 0.95])
    expert = SingleLaneRoutingExpert(
        0, board, plan_board_route(board), start_mode='tabletop', wire_length_m=1.0,
        wire_radius_m=0.005, anchor_poses_wxyz=poses,
        initial_q_active=np.stack((locked_q, np.zeros(6))), origin_xyz=np.zeros(3),
        anchor_squeeze=True,
    )
    expert.left_hold_rad = locked_q.copy()
    expert.left_hold_limit_rad = np.minimum(locked_q[1:] + 0.12, CLOSED_POWER_RAD[1:])
    expert.rest_material_s = np.linspace(0.0, 1.0, 81)
    wire = np.column_stack((0.20 + expert.rest_material_s, np.full(81, -0.32), np.full(81, 0.43)))
    contacts.update(left_palm_n=0.25, left_digit_loads_n=(0.20, 0.0, 0.0, 0.0, 0.0),
                    left_total_n=0.45, right_thumb_n=1.2, right_index_n=1.2)
    expert._enter('whole_wire_lift', 0.0, pads)

    def left_target(window):
        return expert.step(window * DT_CTRL, wire, pads, contacts)[2][0].copy()

    np.testing.assert_array_equal(left_target(0), locked_q)
    expert.ledger.set_initial_anchors(0.45, 0.90)
    contacts['table_n'] = 0.10
    np.testing.assert_array_equal(left_target(1), locked_q)

    contacts.update(table_n=0.0, left_total_n=5.0)
    np.testing.assert_array_equal(left_target(2), locked_q)

    contacts['left_total_n'] = 4.90
    first = left_target(3)
    assert 0.0 < first[5] - locked_q[5] < 0.003
    contacts['left_total_n'] = 0.45
    goals = [first]
    for window in range(4, 54):
        if window == 12:
            expert._enter('route_peg', window * DT_CTRL, pads)
        elif window == 22:
            expert.subgoal_idx += 1
            expert._enter('thread_send', window * DT_CTRL, pads)
        goals.append(left_target(window))
    steps = np.diff(goals, axis=0)
    assert np.all(steps >= 0.0)
    assert np.max(steps) <= 0.003 + 1e-12
    np.testing.assert_array_equal(goals[-1][:2], locked_q[:2])
    np.testing.assert_array_equal(goals[-1][2:], expert.left_hold_limit_rad[1:])

    squeeze = expert.summary()['left_anchor_squeeze']
    assert squeeze['enabled']
    assert squeeze['updates'] > 1
    assert squeeze['first_update']['stage'] == 'whole_wire_lift'
    assert squeeze['max_force_before_update_n'] == pytest.approx(4.90)
    np.testing.assert_array_equal(squeeze['final_left_hold_rad'], goals[-1])


def test_routing_left_anchor_audits_material_projection_independently_of_contact_centroid(
    horizontal_routing_handoff,
):
    import numpy as np

    from dh116.rl.routing import DT_CTRL

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert.rest_material_s = np.linspace(0.0, 1.0, len(wire))
    expert._enter('whole_wire_lift', 0.0, pads)
    expert.step(0.0, wire, pads, contacts)
    contacts['left_station_m'] = 0.48
    expert.step(DT_CTRL, wire, pads, contacts)
    assert expert.summary()['left_anchor_first_slip_exceedance'] is None

    expert.step(2 * DT_CTRL, wire + 0.009 * bore.frame[:, 1], pads, contacts)
    report = expert.summary()
    slip = report['left_anchor_first_slip_exceedance']
    assert report['left_anchor_slip_exceeded']
    assert slip['stage'] == 'whole_wire_lift'
    assert slip['slip_mm'] == pytest.approx(9.0 / 0.985)
    assert slip['contact_centroid_station_m'] == pytest.approx(0.48)
    assert slip['reference_station_m'] == pytest.approx(0.45)
    assert slip['projected_material_station_m'] == pytest.approx(0.45 - 0.009 / 0.985)


def test_routing_tabletop_lift_preserves_the_reacquired_pinch(horizontal_routing_handoff):
    import numpy as np

    from dh116.rl.routing import TABLETOP_PINCH_CLOSED_RAD

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.tabletop_right_pivot = np.array([0.032, -0.063, 0.127])
    expert.right_pinch_close_rad = TABLETOP_PINCH_CLOSED_RAD[1].copy()
    expert._enter('whole_wire_lift', 0.0, pads)
    contacts.update(right_thumb_n=3.5, right_index_n=3.5)

    contacts.update(right_thumb_n=1.7, right_index_n=1.5)
    for window in range(1, 12):
        _, rotation, joints = expert.step(window / 60, wire, pads, contacts)
        np.testing.assert_array_equal(joints[1], TABLETOP_PINCH_CLOSED_RAD[1])
    np.testing.assert_allclose(rotation[1], pads['right']['base_rot'])

    contacts.update(right_thumb_n=0.40, right_index_n=0.35)
    _, _, joints = expert.step(0.20, wire, pads, contacts)
    assert (joints[1, 1:3] > TABLETOP_PINCH_CLOSED_RAD[1, 1:3]).all()
    np.testing.assert_array_equal(joints[1, [0, 3, 4, 5]], TABLETOP_PINCH_CLOSED_RAD[1, [0, 3, 4, 5]])
    left_station_m, right_station_m = 0.47125, 0.9125
    expert.ledger.set_initial_anchors(left_station_m, right_station_m)
    expert._enter('thread_send', 0.0, pads)
    contacts.update(right_thumb_n=1.7, right_index_n=1.5)
    expert.step(0.0, wire, pads, contacts)
    carried_q = expert.right_pinch_close_rad.copy()
    contacts.update(right_thumb_n=1.19, right_index_n=1.08)
    positions, _, joints = expert.step(0.20, wire, pads, contacts)
    np.testing.assert_array_equal(joints[1], carried_q)
    nominal = positions[1].copy()
    drift = np.array([0.0003, 0.0, -0.0004])
    positions, _, joints = expert.step(0.20, wire + drift, pads, contacts)
    np.testing.assert_allclose(positions[1] - nominal, 0.85 * drift, atol=1e-12)
    np.testing.assert_array_equal(joints[1], carried_q)
    expert.step(3.20, wire, pads, contacts)
    span = np.linalg.norm(expert.send_r_pocket_cmd - expert.send_l_pocket_cmd)
    assert span <= right_station_m - left_station_m - 0.010 + 1e-12
    assert (np.asarray(bore.center_m) - expert.send_r_pocket_cmd) @ bore.frame[:, 1] >= 0.080


def test_routing_airborne_transfer_preserves_measured_pinch(horizontal_routing_handoff):
    import numpy as np

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.air_regrasp_pivots = np.array([[0.003, -0.010, -0.020], [0.028, -0.043, 0.116]])
    expert.ledger.set_initial_anchors(0.481, 0.925)
    captured_q = np.array([0.453, 0.233, 0.807, 1.15, 1.15, 1.15])
    expert.right_pinch_close_rad = captured_q.copy()
    expert._enter('whole_wire_lift', 0.0, pads)
    contacts.update(right_thumb_n=0.8, right_index_n=0.7)

    _, _, targets = expert.step(0.35, wire, pads, contacts)
    np.testing.assert_array_equal(targets[1], captured_q)
    assert expert.tabletop_right_pivot is None


def test_routing_coarse_airborne_tip_correction_is_not_cancelled_by_grip(
    horizontal_routing_handoff,
):
    import numpy as np

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.air_regrasp_pivots = np.array([[0.003, -0.010, -0.020], [0.028, -0.043, 0.116]])
    expert.ledger.set_initial_anchors(0.468, 0.925)
    wire[:, 1] = np.linspace(bore.center_m[1] - 0.95, bore.center_m[1] - 0.020, len(wire))
    wire[:, 2] = bore.center_m[2] + 0.017
    wire[-4:, 2] = bore.center_m[2] + np.linspace(0.017, -0.009, 4)
    contacts.update(right_thumb_n=0.8, right_index_n=0.7)
    expert._enter('thread_send', 0.0, pads)

    expert.step(0.0, wire, pads, contacts)
    expert.step(1.05, wire, pads, contacts)
    assert expert.send_l_trim_radial[1] > 0.002
    assert expert.feed_insertion_m == 0.0

    from scipy.spatial.transform import Rotation
    from dh116.rl.routing import _coaxial_entry_rot

    aligned_wrist = Rotation.from_rotvec(np.array([0.398, 0.0, -0.011])).as_matrix()
    aligned_wrist = aligned_wrist @ _coaxial_entry_rot(bore.frame[:, 1])
    pads['right']['base_rot'] = aligned_wrist
    expert.cmd_rot[1] = aligned_wrist
    previous_target = expert.cmd_pos[1].copy()
    wire[-4:, 2] = bore.center_m[2] + np.linspace(0.006, 0.0005, 4)
    position, rotation, _ = expert.step(1.10, wire, pads, contacts)
    np.testing.assert_allclose(rotation[1], aligned_wrist, atol=1e-12)
    np.testing.assert_allclose(position[1], previous_target, atol=1e-12)
    assert expert.feed_insertion_m == 0.0

    expert.step(1.49, wire, pads, contacts)
    assert expert.feed_insertion_m > 0.0


def test_routing_loaded_receiver_does_not_sweep_a_threaded_wire(horizontal_routing_handoff):
    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.terminal_airborne_pinch = True
    contacts.update(right_thumb_n=0.0, right_index_n=0.5)
    expert.ledger.begin_planned_release(
        kind='bore_exit_handoff:bore_0', sim_time_s=0.0, left_force_n=0.75, exposed_m=0.030,
    )
    expert._enter('thread_receive', 0.0, pads)

    expert.step(0.20, wire, pads, contacts)
    expert.step(2.82, wire, pads, contacts)
    assert expert.done
    assert expert.failure_reason == 'thread_receive_failed_while_threaded'
    assert expert.recovery_attempts == []


def test_routing_tabletop_regrasp_trims_only_the_missing_jaw(horizontal_routing_handoff):
    import numpy as np

    from dh116.rl.routing import DT_CTRL, TABLETOP_PINCH_CLOSED_RAD

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    wire[:, 2] = expert.table_top_z + 0.05
    wire[-1, 2] = expert.table_top_z + expert.wire_radius_m
    contacts.update(right_thumb_n=0.17, right_index_n=0.02, table_n=0.10)
    expert._enter('terminal_regrasp', 0.0, pads)
    expert.terminal_airborne_pinch = False
    expert.terminal_approach_s = 1.45
    expert.terminal_close_s = 0.48
    position, _, _ = expert.step(3.45, wire, pads, contacts)
    pads['right']['base_pos'] = position[1].copy()
    _, _, q = expert.step(3.45 + DT_CTRL, wire, pads, contacts)
    closed = TABLETOP_PINCH_CLOSED_RAD[1]
    assert closed[2] < q[1, 2] <= closed[2] + 0.020
    np.testing.assert_array_equal(q[1, [0, 1, 3, 4, 5]], closed[[0, 1, 3, 4, 5]])
    assert expert.dwell == 0


def test_routing_bypass_clears_jaws_before_rising(horizontal_routing_handoff):
    import numpy as np
    from dh116.rl.routing import OPEN_PINCH_RAD, RIGHT_PINCH_POCKET_LOCAL_M, WIDE_RELEASE_PINCH_RAD

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert.ledger.begin_planned_release(kind='bore_exit_handoff:bore_0', sim_time_s=0.0,
                                        left_force_n=0.75, exposed_m=0.025)
    expert.bypass_start_pocket = pads['right']['pocket'].copy()
    expert.bypass_start_rot = np.eye(3)
    expert._enter('thread_bypass', 0.0, pads)
    contacts['right_index_n'] = 0.1
    _, _, q_open = expert.step(0.31, wire, pads, contacts)
    np.testing.assert_array_equal(q_open[1], OPEN_PINCH_RAD)
    assert expert.bypass_unclamped_s is None

    contacts['right_index_n'] = 0.0
    _, _, q_open = expert.step(0.33, wire, pads, contacts)
    np.testing.assert_array_equal(q_open[1], WIDE_RELEASE_PINCH_RAD)
    assert q_open[1, 0] > OPEN_PINCH_RAD[0]
    np.testing.assert_array_equal(q_open[1, 1:], OPEN_PINCH_RAD[1:])
    assert expert.bypass_unclamped_s == 0.33
    positions, rotations, _ = expert.step(0.43, wire, pads, contacts)
    pocket = positions[1] + rotations[1] @ RIGHT_PINCH_POCKET_LOCAL_M
    delta = (pocket - expert.bypass_start_pocket) @ bore.frame
    assert delta[0] > 0.010
    assert delta[2] < 0.0


def test_routing_bypass_keeps_left_target_when_bore_carries_load(horizontal_routing_handoff):
    import numpy as np

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.ledger.begin_planned_release(kind='bore_exit_handoff:bore_0', sim_time_s=0.0,
                                        left_force_n=0.75, exposed_m=0.025)
    expert._enter('thread_bypass', 0.0, pads)
    target = expert.step(0.05, wire, pads, contacts)[0][0].copy()
    contacts['fixture_loads_n']['bore_0'] = 0.08
    np.testing.assert_array_equal(expert.step(0.10, wire, pads, contacts)[0][0], target)

    contacts['fixture_loads_n']['bore_0'] = 0.0
    assert not np.array_equal(expert.step(0.15, wire, pads, contacts)[0][0], target)


def test_routing_segment_bypass_retreats_before_reopening_blocked_jaws(
    horizontal_routing_handoff, monkeypatch
):
    import numpy as np
    from dh116.rl import routing

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert.segment_contact = True
    expert.right_meshes = ({},)
    monkeypatch.setattr(routing, '_select_bypass_offset', lambda *args, **kwargs: None)
    expert.ledger.begin_planned_release(kind='bore_exit_handoff:bore_0', sim_time_s=0.0,
                                        left_force_n=0.75, exposed_m=0.025)
    expert.bypass_start_pocket = pads['right']['pocket'].copy()
    expert.bypass_start_rot = np.eye(3)
    expert._enter('thread_bypass', 0.0, pads)
    poses = np.zeros((1, 7))
    contacts['right_index_n'] = 0.04
    _, _, q = expert.step(0.34, wire, pads, contacts, right_mesh_poses=poses)
    assert q[1, 2] == routing.OPEN_PINCH_RAD[2]
    assert expert.bypass_unclamped_s is None

    contacts['right_index_n'] = 0.0
    positions, rotations, q = expert.step(0.35, wire, pads, contacts, right_mesh_poses=poses)
    start = positions[1] + rotations[1] @ routing.RIGHT_PINCH_POCKET_LOCAL_M
    positions, rotations, q = expert.step(0.47, wire, pads, contacts, right_mesh_poses=poses)
    pocket = positions[1] + rotations[1] @ routing.RIGHT_PINCH_POCKET_LOCAL_M
    assert (pocket - start) @ bore.frame[:, 1] < -0.007
    assert q[1, 2] == routing.OPEN_PINCH_RAD[2]
    assert expert.bypass_unclamped_s is None
    _, _, q = expert.step(0.62, wire, pads, contacts, right_mesh_poses=poses)
    assert q[1, 2] == routing.OPEN_PINCH_RAD[2]

    pads['right']['pocket'] = start - 0.018 * bore.frame[:, 1]
    _, _, q = expert.step(0.63, wire, pads, contacts, right_mesh_poses=poses)
    assert q[1, 2] < routing.OPEN_PINCH_RAD[2]
    assert np.all(q[1, 3:] < routing.OPEN_PINCH_RAD[3:])
    assert expert.stage == 'thread_bypass'
    assert not expert.recovery_attempts


def test_routing_bypass_chooses_an_escape_away_from_wire():
    import numpy as np
    from dh116.rl.routing import _select_bypass_offset

    grid = np.linspace(-0.10, 0.10, 101)
    x, y, z = np.meshgrid(grid, grid, grid, indexing='ij', sparse=True)
    sdf = np.sqrt(x**2 + y**2 + z**2) - 0.006
    pose = np.array([-0.014, 0.0, -0.011, 1.0, 0.0, 0.0, 0.0])
    mesh = dict(values=sdf, origin=np.full(3, -0.10), spacing=0.002)
    wire = np.array([[0.0, -0.02, 0.0], [0.0, 0.02, 0.0]])
    offset = _select_bypass_offset(wire, np.eye(3), 0.005, (mesh,), (pose,))
    assert offset[0] < 0.0


def test_routing_hold_cannot_clear_prior_wall_penetration(horizontal_routing_handoff):
    expert, _, pads, contacts, wire = horizontal_routing_handoff
    contacts.update(right_thumb_n=0.5, right_index_n=0.5, table_n=0.0)
    expert._enter('thread_pull', 0.0, pads)
    expert.exposed_before_pull_m = 0.001
    bore = next(iter(expert.bores_by_id.values()))
    expert.note_sdk_bore_sample(wire + 0.003 * bore.frame[:, 0], sdk_step=576, sim_time_s=1.2)
    assert expert.peak_bore_sdk_penetration_m > 0.00015
    expert.note_sdk_bore_sample(wire, sdk_step=577, sim_time_s=577 / 480)
    first_exceedance = expert.summary()['bore_sdk_first_exceedance']
    assert first_exceedance['stage'] == 'thread_pull'
    assert first_exceedance['sdk_step'] == 576
    assert first_exceedance['sim_time_s'] == 1.2
    assert first_exceedance['conservative_upper_bound_mm'] > 0.15
    expert.dwell = 29
    expert.step(1.20, wire, pads, contacts)
    assert expert.pulled_extension_m >= 0.026
    assert expert.dwell == 0
    assert not expert.success


def test_routing_airborne_hold_cannot_erase_prior_table_support(horizontal_routing_handoff):
    from dh116.rl.routing import DT_CTRL

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    contacts.update(right_thumb_n=0.5, right_index_n=0.5, table_n=0.2)
    expert._enter('thread_pull', 0.0, pads)
    expert.exposed_before_pull_m = 0.001
    expert.step(1.20, wire, pads, contacts)
    contacts['table_n'] = 0.0
    expert.dwell = 29
    expert.step(1.20 + DT_CTRL, wire, pads, contacts)
    assert not expert.success
    assert expert.dwell == 0


def test_routing_stops_insertion_and_waits_for_stable_release(horizontal_routing_handoff):
    import numpy as np
    from dh116.rl.routing import DT_CTRL

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert._enter('thread_send', 0.0, pads)
    expert.send_r_pocket_cmd = np.asarray(bore.center_m) - 0.080 * bore.frame[:, 1]
    expert.send_l_pocket_cmd = pads['left']['pocket'].copy()
    expert.send_rot_cmd = np.eye(3)
    expert.feed_insertion_m = 0.046
    contacts.update(right_thumb_n=0.5, right_index_n=0.5)

    rubbing = wire + 0.0023 * bore.frame[:, 0]
    for window in range(6):
        expert.step(2.20 + window * DT_CTRL, rubbing, pads, contacts)
    assert expert.stage == 'thread_send'
    assert expert.dwell == 0

    insertion = expert.feed_insertion_m
    for window in range(5):
        expert.step(2.30 + window * DT_CTRL, wire, pads, contacts)
        assert expert.feed_insertion_m == insertion
        assert expert.stage == 'thread_send'
    expert.step(2.30 + 5 * DT_CTRL, wire, pads, contacts)
    assert expert.stage == 'thread_bypass'
    assert expert.ledger.planned_release_active


def test_routing_segment_readout_preserves_native_normal_load():
    from dh116.physics.solver import segment_flat_cuda_pair_capture

    vectors = torch.zeros((2, 12), dtype=torch.float32)
    vectors[:, 3] = 1.0
    vectors[:, 6] = torch.tensor([0.5, 0.75])
    node = torch.zeros((1, 2, 3))
    node[0, :, 0] = vectors[:, 6]
    forces = torch.zeros((1, 2, 6))
    forces[0, :, 0] = -vectors[:, 6]
    raw = {
        'schema': 'dh116.sdf_pair_segment_cuda.v1', 'segment_mesh_id': 0,
        'native_normal_force_gpu': torch.tensor([0.65, 0.875]),
        'indices_gpu': torch.tensor([[0, 0, 0, 0], [0, 0, 1, 1]], dtype=torch.int32),
        'vectors_gpu': vectors, 'lane_meta_gpu': torch.tensor([[0, 0, 4, 2]], dtype=torch.int32),
        'node_forces_gpu': node, 'mesh_wrenches_gpu': forces,
        'num_envs': 1, 'mesh_count': 2, 'substeps': 1,
        'owner_time_s_before': 0.25, 'owner_time_s_after': 0.25,
    }
    layout = dict(n=1, vertices=2, meshes=2, substeps=1, device=torch.device('cpu'),
                  expected_owner_time_s=0.25, strict_audit=True)
    packet = segment_flat_cuda_pair_capture(raw, segment_mesh_id=0, **layout)
    torch.testing.assert_close(packet['normal_force'], torch.tensor([0.65, 0.75]).double())
    with pytest.raises(ValueError, match='segment mesh'):
        segment_flat_cuda_pair_capture(raw, segment_mesh_id=1, **layout)
    raw['native_normal_force_gpu'][0] = float('nan')
    with pytest.raises(ValueError, match='finite nonnegative'):
        segment_flat_cuda_pair_capture(raw, segment_mesh_id=0, **layout)


@pytest.mark.parametrize('board', ['up30_single_bore', 'one_peg_one_bore'])
def test_routing_segment_probe_plans_a_single_bore_on_a_typed_board(monkeypatch, tmp_path, board):
    from dh116.rl import routing

    monkeypatch.setattr(routing, 'PROJECT_ROOT', tmp_path)
    args = [
        '--plan-only', '--board', board, '--start-mode', 'tabletop',
        '--nodes', '81', '--num-envs', '2',
        '--segment-contact-manifest', 'build/candidate.json', '--output', 'runs/plan',
    ]
    assert routing.run_routing_main(args) == 0
    assert (tmp_path / 'runs/plan/route_plan.json').is_file()

    args[2] = 'slalom_three_guided'
    with pytest.raises(SystemExit) as error:
        routing.run_routing_main(args)
    assert error.value.code == 2


@pytest.mark.parametrize('inclined', [True, False])
def test_routing_can_back_out_of_a_missed_inclined_bore(horizontal_routing_handoff, inclined):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, bore, pads, contacts, _ = horizontal_routing_handoff
    if inclined:
        bore = preset_routing_boards()['up15_single_bore'].bores[0].bore
        expert.bores_by_id['bore_0'] = bore
    center = np.asarray(bore.center_m)
    e0, forward = bore.frame[:, 0], bore.frame[:, 1]
    wire = center + np.linspace(-0.970, 0.030, 81)[:, None] * forward + 0.012 * e0
    expert.start_mode = 'tabletop'
    expert.air_regrasp_pivots = np.zeros((2, 3))
    expert.ledger.set_initial_anchors(0.481, 0.925)
    contacts.update(right_thumb_n=0.5, right_index_n=0.8)
    expert._enter('thread_send', 0.0, pads)
    expert.step(0.0, wire, pads, contacts)
    positions, _, _ = expert.step(1.05, wire, pads, contacts)

    if inclined:
        shifted = positions - np.stack((expert.send_l_pocket_cmd, expert.send_r_pocket_cmd))
        assert expert.feed_insertion_m == pytest.approx(-0.050 / 60)
        assert shifted[:, 2] == pytest.approx([0.0, 0.0], abs=1e-12)
        np.testing.assert_allclose(shifted @ forward, [expert.feed_insertion_m] * 2, atol=1e-12)
        aligned_wire = wire - 0.046 * forward - 0.011 * e0
        expert.step(1.07, aligned_wire, pads, contacts)
        progressed = expert.feed_insertion_m
        expert.step(1.09, aligned_wire + 0.005 * forward, pads, contacts)
        assert expert.feed_insertion_m > progressed
    else:
        assert expert.feed_insertion_m == 0.0


def test_routing_up30_measured_staging_leaves_room_for_the_slipped_tail(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, _, pads, _, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['up30_single_bore']
    bore = expert.board_spec.bores[0].bore
    expert.ledger.set_initial_anchors(0.481, 0.925)
    right, left = expert._bore_staging_pockets(
        bore, pads['right']['pocket'], pads['left']['pocket'], right_station_m=0.925,
    )

    tip_overhang_m = 1.0 - 0.8625
    assert (right - np.asarray(bore.center_m)) @ bore.frame[:, 1] + tip_overhang_m <= -0.012
    assert left[2] >= 0.550
    assert np.linalg.norm(right - left) <= 0.925 - 0.481 - 0.010 + 1e-12


def test_routing_up30_retains_entry_pitch_while_the_wire_is_threaded(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['up30_single_bore']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    wire = np.asarray(bore.center_m) + np.linspace(-0.970, 0.030, 81)[:, None] * bore.frame[:, 1]
    expert.start_mode = 'tabletop'
    expert.air_regrasp_pivots = np.zeros((2, 3))
    expert.ledger.set_initial_anchors(0.481, 0.925)
    contacts.update(right_thumb_n=0.5, right_index_n=0.6)
    expert._enter('thread_send', 0.0, pads)
    expert.step(0.0, wire, pads, contacts)

    entry_rotation = np.array([0.62, 0.0, 0.0])
    expert.send_rot_vec = entry_rotation.copy()
    expert.step(1.1, wire, pads, contacts)

    np.testing.assert_array_equal(expert.send_rot_vec, entry_rotation)


def test_routing_peg_seat_requires_live_fixture_support(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    _, _, pads, contacts, _ = horizontal_routing_handoff
    board = preset_routing_boards()['one_peg_one_bore']
    peg = board.pegs[0]
    positions = np.stack([pads[side]['base_pos'] for side in ('left', 'right')])
    poses = np.column_stack((positions, np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))))
    expert = SingleLaneRoutingExpert(
        0, board, plan_board_route(board), start_mode='tabletop', wire_length_m=1.0,
        wire_radius_m=0.005, anchor_poses_wxyz=poses,
        initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
    )
    expert.air_regrasp_pivots = np.zeros((2, 3))
    contacts.update(right_thumb_n=0.6, right_index_n=0.6,
                    right_thumb_station_m=0.875, right_index_station_m=0.8875)
    expert.ledger.set_initial_anchors(0.481, 0.925)
    expert._enter('route_peg', 0.0, pads)
    expert.peg_seat_start_s = 1.2
    center = np.array(peg.center_m)
    center[2] += peg.radius_m + 0.004
    wire = center + np.linspace(-0.65, 0.35, 81)[:, None] * np.array([0.0, 1.0, 0.0])

    for window in range(192, 212):
        wrist, _, _ = expert.step(window / 60, wire, pads, contacts)
    bore_x = board.bores[0].bore.center_m[0]
    assert wrist[0, 0] == pytest.approx(0.482)
    assert wrist[1, 0] == pytest.approx(bore_x - 0.009)
    assert wrist[0, 1] == pytest.approx(0.045)
    assert 0.505 <= wrist[0, 2] <= 0.525
    assert expert.peg_compliance_latest[peg.slot]['passed']
    assert expert.stage == 'route_peg'
    assert not expert.completed_pegs

    contacts['fixture_loads_n'][peg.slot] = 0.04
    contacts['right_index_station_m'] = 0.925
    for window in range(212, 224):
        wrist, _, _ = expert.step(window / 60, wire, pads, contacts)
    assert expert.stage == 'route_peg'
    assert 0.382 <= wrist[1, 1] < 0.385
    assert 0.710 < wrist[1, 2] <= 0.718

    contacts['right_index_station_m'] = 0.9125
    for window in range(224, 236):
        expert.step(window / 60, wire, pads, contacts)
    assert expert.completed_pegs == [peg.slot]
    assert expert.stage == 'thread_send'
    assert expert.ledger.right_station_m == pytest.approx(0.89375)
    assert expert.ledger.rollback_or_slip_events[-1]['previous_station_m'] == 0.925


def test_routing_up30_does_not_lift_the_wire_with_a_loaded_releasing_palm(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['up30_single_bore']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    expert.terminal_airborne_pinch = True
    wire = np.asarray(bore.center_m) + np.linspace(-0.970, 0.030, 81)[:, None] * bore.frame[:, 1]
    contacts['right_other_n'] = 0.20
    expert.ledger.begin_planned_release(kind='bore_exit_handoff:bore_0', sim_time_s=0.0,
                                        left_force_n=0.75, exposed_m=0.025)
    expert._enter('thread_bypass', 0.0, pads)
    left_target = expert.cmd_pos[0].copy()

    positions, _, _ = expert.step(0.15, wire, pads, contacts)

    np.testing.assert_array_equal(positions[0], left_target)
    assert expert.bypass_unclamped_s is None


def test_routing_up30_delays_the_palm_relief_until_both_jaws_unload(horizontal_routing_handoff, monkeypatch):
    import numpy as np

    import dh116.rl.routing as routing
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import RIGHT_PINCH_POCKET_LOCAL_M

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['up30_single_bore']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    expert.terminal_airborne_pinch = True
    wire = np.asarray(bore.center_m) + np.linspace(-0.970, 0.030, 81)[:, None] * bore.frame[:, 1]
    contacts.update(right_thumb_n=0.20, right_other_n=0.20)
    expert._enter('thread_bypass', 0.0, pads)
    start = pads['right']['pocket']
    e0, e2 = bore.frame[:, 0], bore.frame[:, 2]
    positions, rotations, _ = expert.step(0.30, wire, pads, contacts)
    np.testing.assert_allclose(positions[1] + rotations[1] @ RIGHT_PINCH_POCKET_LOCAL_M, start + 0.003 * e2)

    contacts['right_thumb_n'] = 0.0
    expert.step(0.32, wire, pads, contacts)
    positions, rotations, _ = expert.step(0.62, wire, pads, contacts)
    np.testing.assert_allclose(
        positions[1] + rotations[1] @ RIGHT_PINCH_POCKET_LOCAL_M,
        start + 0.003 * e0 + 0.007 * e2,
    )
    wrist = positions[1].copy()
    positions, rotations, _ = expert.step(0.90, wire, pads, contacts)
    np.testing.assert_allclose(positions[1], wrist, atol=1e-12)
    np.testing.assert_allclose(rotations[1] @ bore.frame[:, 1], bore.frame[:, 1], atol=1e-12)
    assert np.trace(rotations[1]) == pytest.approx(1 + 2 * np.cos(np.deg2rad(6)))
    contacts['right_residual_contact'] = {
        'mesh': 'right.base_link', 'node': 67, 'mesh_load_n': 0.20,
        'normal_on_wire_world': [0.0, 0.0, -1.0],
    }
    expert.bypass_fixtures = ({},)
    poses = np.zeros((0, 7))
    monkeypatch.setattr(routing, '_bypass_release_clearance', lambda meshes, poses, fixtures, offset, table_z: -0.001)
    positions, _, _ = expert.step(0.94, wire, pads, contacts, right_mesh_poses=poses)
    np.testing.assert_allclose(positions[1], wrist, atol=1e-12)
    assert expert.bypass_normal_stroke is None

    monkeypatch.setattr(routing, '_bypass_release_clearance', lambda meshes, poses, fixtures, offset, table_z: 0.002)
    expert.step(0.96, wire, pads, contacts, right_mesh_poses=poses)
    positions, _, _ = expert.step(1.27, wire, pads, contacts, right_mesh_poses=poses)
    np.testing.assert_allclose(positions[1], wrist + [0.0, 0.0, 0.010], atol=1e-12)
    assert expert.bypass_normal_stroke['clearance_m'] == pytest.approx(0.002)
    assert expert.bypass_unclamped_s is None
    assert not expert.done

    contacts.update(right_other_n=0.0, right_residual_contact=None)
    expert.right_meshes = ({},)
    monkeypatch.setattr(routing, '_select_bypass_offset', lambda *args, **kwargs: None)
    positions, _, _ = expert.step(1.30, wire, pads, contacts, right_mesh_poses=poses)
    np.testing.assert_allclose(positions[1], wrist + [0.0, 0.0, 0.010], atol=1e-12)
    assert expert.bypass_first_full_unload['total_n'] == 0.0
    assert expert.bypass_backoff_start_s is None



def test_compact_receiver_begins_outside_board_then_returns_to_same_pocket(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import OPEN_PINCH_RAD, RECV_SYM_PINCH_RAD

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    boards = preset_routing_boards()
    bore = boards['one_peg_one_bore_compact'].bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    center = np.asarray(bore.center_m)
    wire = center + np.linspace(-.955, .045, 81)[:, None] * bore.frame[:, 1]
    contacts.update(left_total_n=2., right_thumb_n=0., right_index_n=0.)

    def target(name, t):
        expert.board_spec = boards[name]
        expert._enter('thread_receive', 0., pads)
        expert.locked_recv_pkt = center + .02 * bore.frame[:, 1]
        pos, _, q = expert.step(t, wire, pads, contacts)
        return pos[1].copy(), q[1].copy()

    compact, long = 'one_peg_one_bore_compact', 'one_peg_one_bore'
    np.testing.assert_allclose(target(compact, .04)[0] - target(long, .04)[0], [.018, 0., 0.], atol=1e-9)
    np.testing.assert_allclose(target(compact, .50)[0], target(long, .50)[0], atol=1e-9)

    # The other digits retain their original preshape while the index closes after descent.
    lower_q = RECV_SYM_PINCH_RAD.copy()
    lower_q[2] = OPEN_PINCH_RAD[2]
    np.testing.assert_allclose(target(compact, .32)[1], lower_q)
    np.testing.assert_allclose(target(compact, .42)[1], (lower_q + RECV_SYM_PINCH_RAD) / 2)
    np.testing.assert_allclose(target(compact, .52)[1], RECV_SYM_PINCH_RAD)
    np.testing.assert_allclose(target(long, .32)[1], RECV_SYM_PINCH_RAD)


def test_compact_bypass_releases_isolated_thumb_without_a_palm_stroke(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['one_peg_one_bore_compact']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    expert.terminal_airborne_pinch = True
    wire = np.asarray(bore.center_m) + np.linspace(-.955, .045, 81)[:, None] * bore.frame[:, 1]
    expert._enter('thread_bypass', 0.0, pads)
    contacts.update(right_thumb_n=.48, right_index_n=0.0, right_other_n=0.0,
                    right_palm_n=0.0, right_digit_loads_n=[.48, 0., 0., 0., 0.])
    measured = np.array([.62, .015, .17, 1.15, 1.15, 1.15])
    pads['right']['active_q_rad'] = measured.copy()
    expert.cmd_q[1] = measured.copy()

    _, _, q = expert.step(.55, wire, pads, contacts)

    assert expert.bypass_normal_stroke is None
    assert expert.bypass_thumb_relief_start_s is not None
    assert q[1, 0] == pytest.approx(measured[0] + .025)
    assert expert.bypass_unclamped_s is None



def test_routing_peg_bypass_opens_thumb_before_total_unload(horizontal_routing_handoff, monkeypatch):
    import numpy as np

    import dh116.rl.routing as routing
    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['one_peg_one_bore']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    expert.terminal_airborne_pinch = True
    wire = np.asarray(bore.center_m) + np.linspace(-0.955, 0.045, 81)[:, None] * bore.frame[:, 1]
    expert._enter('thread_bypass', 0.0, pads)
    contacts.update(right_thumb_n=0.20, right_index_n=0.0, right_other_n=0.20)
    measured_q = np.array([0.45, 0.20, 0.19, 1.15, 1.15, 1.15])
    pads['right']['active_q_rad'] = measured_q.copy()
    expert.cmd_q[1] = measured_q
    _, _, q = expert.step(0.35, wire, pads, contacts)
    assert q[1, 0] == pytest.approx(measured_q[0] + 0.035)
    assert q[1, 1] == pytest.approx(measured_q[1] - 0.035)
    np.testing.assert_array_equal(q[1, 2:], measured_q[2:])
    assert expert.bypass_unclamped_s is None

    contacts['right_thumb_normal_on_wire_world'] = [-0.6, -0.8, 0.0]
    contacts['right_residual_contact'] = {
        'mesh': 'right.base_link', 'node': 70, 'mesh_load_n': 0.20,
        'normal_on_wire_world': [0.0, 0.0, -1.0],
    }
    expert.bypass_fixtures = ({},)
    poses = np.zeros((0, 7))
    pads['right']['active_q_rad'] = np.array([0.62, 0.015, 0.25, 1.15, 1.15, 1.15])
    monkeypatch.setattr(routing, '_bypass_release_clearance', lambda meshes, poses, fixtures, offset, table_z: 0.002)
    expert.step(0.60, wire, pads, contacts, right_mesh_poses=poses)
    assert expert.bypass_normal_stroke is None
    pads['right']['active_q_rad'][2] = 0.17
    monkeypatch.setattr(routing, '_bypass_release_clearance', lambda meshes, poses, fixtures, offset, table_z: -0.001)
    expert.step(0.70, wire, pads, contacts, right_mesh_poses=poses)
    assert expert.bypass_normal_stroke is None
    monkeypatch.setattr(routing, '_bypass_release_clearance', lambda meshes, poses, fixtures, offset, table_z: 0.002)
    expert.step(0.75, wire, pads, contacts, right_mesh_poses=poses)
    offset = np.asarray(expert.bypass_normal_stroke['offset_m'])
    assert np.linalg.norm(offset) == pytest.approx(0.010)
    assert offset[2] > 0.0
    assert offset @ contacts['right_thumb_normal_on_wire_world'] < 0.0
    assert expert.bypass_unclamped_s is None
    contacts.update(right_thumb_n=0.10, right_other_n=0.20)
    expert.step(1.10, wire, pads, contacts, right_mesh_poses=poses)
    followups = expert.bypass_normal_stroke['followups']
    np.testing.assert_allclose(followups[0]['offset_m'], offset)
    contacts['right_thumb_n'] = 0.0
    expert.step(1.45, wire, pads, contacts, right_mesh_poses=poses)
    assert followups[1]['offset_m'] == [0.0, 0.0, 0.010]
    expert.step(1.85, wire, pads, contacts, right_mesh_poses=poses)
    assert len(followups) == 3
    assert followups[2]['clearance_m'] == pytest.approx(0.002)
    expert.step(2.20, wire, pads, contacts, right_mesh_poses=poses)
    assert len(followups) == 4
    expert.step(2.55, wire, pads, contacts, right_mesh_poses=poses)
    assert len(followups) == 4
    assert expert.bypass_unclamped_s is None


def test_routing_segment_jitter_is_seeded_bounded_and_planar():
    import numpy as np

    from dh116.rl.routing import _routing_piece_xy_offsets

    xy = _routing_piece_xy_offsets(32, 2026120201, 2.0)
    np.testing.assert_array_equal(_routing_piece_xy_offsets(32, 2026120201, 2.0), xy)
    np.testing.assert_array_equal(xy[:, 2], 0.0)
    assert (np.linalg.norm(xy, axis=1) <= 0.002).all()
    assert len(np.unique(xy, axis=0)) == 32
    assert not np.array_equal(_routing_piece_xy_offsets(32, 2026120202, 2.0), xy)


def test_routing_peg_pull_lifts_a_table_supported_tail_before_hold(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['one_peg_one_bore']
    bore = expert.board_spec.bores[0].bore
    peg = expert.board_spec.pegs[0]
    expert.bores_by_id['bore_0'] = bore
    expert.pegs_by_id[peg.slot] = peg
    expert.completed_pegs = [peg.slot]
    expert.peg_left_pivot = np.array([0.018, -0.027, 0.032])
    expert._enter('thread_pull', 0.0, pads)
    wire = np.asarray(bore.center_m) + np.linspace(-0.920, 0.080, 81)[:, None] * bore.frame[:, 1]
    wire[:, 2] = np.interp(wire[:, 1], [-0.5, peg.center_m[1], bore.center_m[1], 0.55],
                          [expert.table_top_z + expert.wire_radius_m, 0.603, bore.center_m[2], bore.center_m[2]])
    wire[0, 2] = expert.table_top_z + expert.wire_radius_m
    expert.exposed_before_pull_m = 0.03
    contacts.update(left_total_n=2.0, right_thumb_n=1.0, right_index_n=1.0, table_n=0.05)
    start = expert.stage_origin_pos[0, 2] - expert.origin_xyz[2]
    positions, _, _ = expert.step(0.50, wire, pads, contacts)
    assert positions[0, 2] > start
    for window in range(31, 123):
        positions, rotations, _ = expert.step(window / 60.0, wire, pads, contacts)
    origin_rotation = expert.stage_origin_rot[0]
    lifted_tangent = (rotations[0] @ origin_rotation.T) @ -bore.frame[:, 1]
    assert lifted_tangent[2] > 0.08
    pocket_offset = rotations[0] @ expert.peg_left_pivot
    original_pocket_z = start + (origin_rotation @ expert.peg_left_pivot)[2]
    assert positions[0, 2] + pocket_offset[2] - original_pocket_z == pytest.approx(0.060)
    held_rotation = rotations[0].copy()
    wire[wire[:, 1] < -0.1, 2] += 0.008
    contacts['table_n'] = 0.0
    positions, rotations, _ = expert.step(123 / 60.0, wire, pads, contacts)
    np.testing.assert_array_equal(rotations[0], held_rotation)


def test_routing_lowers_peg_transfer_without_retracting_the_right_grip(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    _, _, pads, contacts, _ = horizontal_routing_handoff
    board = preset_routing_boards()['one_peg_one_bore']
    pads['right']['base_pos'] = np.array([0.475, 0.385, 0.710])
    positions = np.stack([pads[side]['base_pos'] for side in ('left', 'right')])
    poses = np.column_stack((positions, np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))))
    q = np.array([[0.0] * 6, [0.450, 0.235, 0.810, 1.150, 1.150, 1.150]])
    expert = SingleLaneRoutingExpert(
        0, board, plan_board_route(board), start_mode='tabletop', wire_length_m=1.0,
        wire_radius_m=0.005, anchor_poses_wxyz=poses, initial_q_active=q, origin_xyz=np.zeros(3),
    )
    expert.completed_pegs = ['peg_0']
    expert.subgoal_idx = 1
    expert.air_regrasp_pivots = np.zeros((2, 3))
    expert.ledger.set_initial_anchors(0.481, 0.8625)
    expert.right_pinch_close_rad = q[1].copy()
    contacts.update(right_thumb_n=0.5, right_index_n=0.6,
                    right_thumb_station_m=0.8500, right_index_station_m=0.8750)
    wire = np.column_stack((np.full(81, 0.47), np.linspace(-0.466, 0.534, 81), np.full(81, 0.70)))
    expert._enter('thread_send', 0.0, pads)
    expert.step(0.0, wire, pads, contacts)

    target, _, joints = expert.step(0.50, wire, pads, contacts)
    assert target[1, 1] > 0.385
    assert 0.680 < target[1, 2] < 0.710
    peg_yz = np.asarray(board.pegs[0].center_m[1:])
    assert np.linalg.norm(target[1, 1:] - peg_yz) == pytest.approx(
        np.linalg.norm(positions[1, 1:] - peg_yz)
    )
    assert np.all(joints[1] >= q[1])
    assert joints[1, 1] > q[1, 1]

    # A pitched cable can move the contacts apart even while both pads carry force.
    wire[:, 2] -= 0.14 * (wire[:, 1] - 0.40)
    contacts['right_index_station_m'] = 0.8875
    _, rotations, _ = expert.step(0.50 + 1.0 / 60.0, wire, pads, contacts)
    assert expert.peg_transfer_pause is None

    contacts['right_index_station_m'] = 0.90
    _, rotations, _ = expert.step(0.50 + 2.0 / 60.0, wire, pads, contacts)
    assert expert.peg_transfer_pause['motion_s'] == pytest.approx(0.50 + 1.0 / 60.0)
    tangent = np.array([0.0, 1.0, -0.14]) / np.hypot(1.0, 0.14)
    np.testing.assert_allclose(rotations[1] @ [0.0, 1.0, 0.0], tangent, atol=1e-12)

    contacts['right_index_station_m'] = 0.875
    wire[:, 2] -= 0.22 * (wire[:, 1] - 0.40)
    tangent = np.array([0.0, 1.0, -0.36]) / np.hypot(1.0, 0.36)
    target, rotations, before_feed = expert.step(2.90, wire, pads, contacts)
    assert target[1, 2] >= board.bores[0].bore.center_m[2] + 0.047
    assert target[0, 2] == pytest.approx(positions[0, 2])
    np.testing.assert_allclose(rotations[1] @ [0.0, 1.0, 0.0], tangent, atol=1e-12)
    saved_fingers = before_feed[1].copy()

    _, rotations, feed = expert.step(3.30, wire, pads, contacts)
    assert np.linalg.norm(rotations[1] - np.eye(3)) > 0.10
    assert np.all(feed[1] >= saved_fingers)
    assert feed[1, 1] > saved_fingers[1]

    # A long terminal tail can require more than 70 mm of feed.
    bore = board.bores[0].bore
    wire_at_bore = np.asarray(bore.center_m) + np.linspace(-0.988, 0.012, 81)[:, None] * bore.frame[:, 1]
    expert.feed_insertion_m = 0.070
    expert.send_l_pocket_cmd[1] = 0.109
    target, _, _ = expert.step(3.35, wire_at_bore, pads, contacts)
    assert 0.070 < expert.feed_insertion_m <= 0.125
    assert target[0, 1] == pytest.approx(board.pegs[0].center_m[1] - 0.065)

    contacts.update(right_thumb_n=0.05, right_index_n=0.8)
    _, _, grasp = expert.step(3.37, wire_at_bore, pads, contacts)
    assert 0.448 <= grasp[1, 0] < 0.450
    assert grasp[1, 2] >= saved_fingers[2]
    expert.peg_send_thumb_trim_rad = 0.070
    _, _, grasp = expert.step(3.39, wire_at_bore, pads, contacts)
    assert grasp[1, 0] < 0.380
    contacts['right_thumb_n'] = 0.5

    # Delay the pre-alignment with a measured wide grip and leave time for feeding.
    expert._enter('thread_send', 10.0, pads)
    contacts['right_index_station_m'] = 0.90
    for k in range(448):
        expert.step(10.0 + k / 60.0, wire, pads, contacts)
    assert expert.stage == 'thread_send'
    assert not expert.recovery_attempts
    for k in range(448, 692):
        expert.step(10.0 + k / 60.0, wire, pads, contacts)
    assert expert.recovery_attempts[0]['sim_time_s'] == pytest.approx(21.5)



def test_routing_stereo_control_leaves_truth_for_audit_and_rejects_incomplete_estimates():
    from types import SimpleNamespace
    import numpy as np
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing import _routing_control_source

    truth = np.column_stack((np.zeros(81), np.linspace(-0.5, 0.5, 81), np.full(81, 0.4)))
    observed = truth + np.array([0.002, 0.0, 0.01])
    nominal_bores = {'bore_0': BoreSpec((0.5, 0.4, 0.6))}
    measured_bores = {'bore_0': BoreSpec((0.5, 0.4, 0.603))}
    candidate = SimpleNamespace(wire_nodes_m=observed, bores=measured_bores, tip_m=observed[-1])
    args = (candidate, len(truth), nominal_bores)
    assert _routing_control_source('stereo_audit', *args, stage='thread_send') == (None, None, None, 'ground_truth')
    nodes, bores, tip, source = _routing_control_source('stereo_closed_loop', *args, stage='thread_send')
    assert nodes is observed and bores is measured_bores and tip is None and source == 'stereo'

    candidate.wire_nodes_m = observed[:-1]
    nodes, bores, tip, source = _routing_control_source('stereo_closed_loop', *args, stage='thread_send')
    assert nodes is None and bores is measured_bores and tip is candidate.tip_m and source == 'stereo_partial'
    candidate.bores = {}
    assert _routing_control_source('stereo_closed_loop', *args, stage='pickup_descend') == (
        None, None, None, 'ground_truth_fallback',
    )

def test_bypass_release_freezes_motion_on_tip_rollback_and_cancels_for_lost_anchor():
    from dh116.rl.routing_bypass import BypassReleaseController
    from dh116.rl.routing_state import BypassPhase

    controller = BypassReleaseController()
    controller.reset(exposed_m=0.030)
    inputs = dict(left_force_n=0.15, exposed_m=0.030, threaded=True, fingers_ready=False)
    decision = controller.advance(age_s=0.10, **inputs)
    assert decision.phase is BypassPhase.FINGER_UNLOAD
    inputs['fingers_ready'] = True
    decision = controller.advance(age_s=0.20, **inputs)
    assert decision.phase is BypassPhase.PALM_RELEASE
    inputs['exposed_m'] = 0.026
    decision = controller.advance(age_s=0.30, **inputs)
    assert decision.hold_motion and decision.motion_age_s == pytest.approx(0.20)
    assert not controller.begin_retreat(clearance_m=0.001, right_load_n=0.0)
    inputs['exposed_m'] = 0.029
    decision = controller.advance(age_s=0.40, **inputs)
    assert not decision.hold_motion and decision.motion_age_s == pytest.approx(0.20)
    decision = controller.advance(age_s=0.50, **inputs)
    assert decision.motion_age_s == pytest.approx(0.30)
    inputs['left_force_n'] = 0.099
    decision = controller.advance(age_s=0.51, **inputs)
    assert decision.canceled and decision.hold_motion
    inputs['left_force_n'] = 0.15
    assert controller.advance(age_s=0.52, **inputs).phase is BypassPhase.CANCELED


def test_bypass_release_retreat_requires_full_unload_and_positive_clearance():
    from dh116.rl.routing_bypass import BypassReleaseController
    from dh116.rl.routing_state import BypassPhase

    controller = BypassReleaseController()
    assert not controller.begin_retreat(clearance_m=0.001, right_load_n=0.0)
    assert not controller.begin_regrasp()
    controller.advance(age_s=0.20, left_force_n=0.15, exposed_m=0.030, threaded=True, fingers_ready=True)
    assert not controller.begin_retreat(clearance_m=0.001, right_load_n=0.015)
    assert not controller.begin_retreat(clearance_m=0.0, right_load_n=0.0149)
    assert not controller.begin_retreat(clearance_m=float('nan'), right_load_n=0.0149)
    assert controller.begin_retreat(clearance_m=0.001, right_load_n=0.0149)
    assert controller.phase is BypassPhase.COLLISION_FREE_RETREAT
    controller.advance(age_s=1.20, left_force_n=0.15, exposed_m=0.030, threaded=True, fingers_ready=True)
    assert controller.begin_regrasp()
    assert controller.phase is BypassPhase.REGRASP_READY
    assert controller.snapshot()['phase_events_s'] == {
        'finger_unload': 0.0, 'palm_release': 0.20, 'collision_free_retreat': 0.20, 'regrasp_ready': 1.20,
    }


def test_bypass_palm_release_preserves_measured_separation_with_loaded_thumb():
    import numpy as np

    from dh116.rl.routing_bypass import BypassReleaseController

    controller = BypassReleaseController()
    controller.advance(age_s=0.35, left_force_n=0.15, exposed_m=0.030, threaded=True, fingers_ready=True)
    residual = dict(mesh='right.base_link', normal_on_wire_world=[0.0, 0.0, -1.0])
    thumb = np.array([-0.6, -0.8, 0.0])
    motion = controller.select_contact_relief(
        residual=residual, thumb_normal=thumb, fingers_unloaded=False, clearance=lambda offset: 0.002,
    )
    offset = np.asarray(motion['offset_m'])
    assert offset[2] > 0.009
    assert offset @ thumb < 0.0
    assert motion['clearance_m'] == pytest.approx(0.002)
    assert controller.select_contact_relief(
        residual=residual, thumb_normal=None, fingers_unloaded=True, clearance=lambda offset: 0.0,
    ) is None


def test_bypass_regrasp_requires_two_loaded_digits_at_the_same_material_anchor():
    from dh116.rl.routing_bypass import new_contact_station

    inputs = dict(thumb_force_n=0.08, index_force_n=0.08, thumb_station_m=0.90, index_station_m=0.92)
    assert new_contact_station(**inputs) == pytest.approx(0.91)
    assert new_contact_station(**dict(inputs, index_station_m=0.94)) is None
    assert new_contact_station(**dict(inputs, index_force_n=0.079)) is None
    assert new_contact_station(**dict(inputs, index_station_m=None)) is None


def test_bypass_contact_modes_use_measured_fingers_palm_and_fixture_snag():
    from dh116.rl.routing_state import ContactMode, ContactState

    contacts = dict(
        right_thumb_n=0.0, right_index_n=0.0, right_other_n=0.20,
        right_palm_n=0.20, right_digit_loads_n=(0.0, 0.0, 0.0, 0.0, 0.0),
        left_total_n=5.0,
    )
    state = ContactState.from_contacts(contacts)
    assert state.mode is ContactMode.PALM_RESIDUAL
    assert state.right_load_n == pytest.approx(0.20)
    assert state.left_force_n == pytest.approx(5.0)
    assert ContactState.from_contacts(contacts, fixture_blocked=True).mode is ContactMode.FIXTURE_SNAG
    contacts.update(right_other_n=0.22, right_digit_loads_n=(0.0, 0.0, 0.02, 0.0, 0.0))
    assert ContactState.from_contacts(contacts).mode is ContactMode.FINGER_RESIDUAL
    contacts.update(right_other_n=0.014, right_palm_n=0.0, right_digit_loads_n=(0.0, 0.0, 0.014, 0.0, 0.0))
    assert ContactState.from_contacts(contacts).mode is ContactMode.UNLOADED

def test_routing_contact_separation_keeps_retreat_clearance_strict():
    import numpy as np
    from dh116.rl.routing import _bypass_wire_clearance

    spacing = 0.001
    axes = np.arange(-0.02, 0.0201, spacing)
    xyz = np.stack(np.meshgrid(axes, axes, axes, indexing='ij'), axis=-1)
    mesh = {'values': np.linalg.norm(xyz, axis=-1) - 0.006,
            'origin': np.full(3, -0.02), 'spacing': spacing}
    pose = np.array([0., 0., 0., 1., 0., 0., 0.])
    nodes = np.array([[0.007, 0., -0.003], [0.007, 0., 0.003]])
    offsets = np.array([[-0.006, 0., 0.], [0.004, 0., 0.]])
    strict = _bypass_wire_clearance(nodes, 0.002, (mesh,), (pose,), offsets)
    separating = _bypass_wire_clearance(nodes, 0.002, (mesh,), (pose,), offsets, separating=True)
    assert (strict < 0.0).all()
    assert separating[0] > 0.004
    assert np.isneginf(separating[1])


@pytest.mark.parametrize("fixture_count", [1, 2])
def test_routing_micro_board_seed_controls_supported_fixture_poses(fixture_count):
    import numpy as np

    from dh116.env.routing import preset_routing_boards, random_routing_micro_board

    boards = [random_routing_micro_board(seed, fixture_count=fixture_count) for seed in range(8)]
    expected = preset_routing_boards()[boards[0].name]
    assert boards[0] == random_routing_micro_board(0, fixture_count=fixture_count)
    assert len(set(boards)) == len(boards)
    for board in boards:
        assert board.active_slots == expected.active_slots
        assert len(board.pegs) + len(board.bores) == fixture_count
        bore = board.bores[0].bore
        baseline_bore = expected.bores[0].bore
        assert np.linalg.norm(np.asarray(bore.center_m) - baseline_bore.center_m) <= 0.016
        assert np.linalg.norm(bore.axis_xyz) == pytest.approx(1.)
        assert bore.axis_xyz[1] >= np.cos(np.deg2rad(25.))
        assert bore.inner_radius_m == baseline_bore.inner_radius_m
        for peg in board.pegs:
            assert peg.center_m[0] - peg.half_length_m == pytest.approx(bore.board_front_x_m)
            assert peg.pass_side == "above"


def test_kit_post_close_camera_diagnostics_do_not_grant_native_qualification(tmp_path):
    from hashlib import sha256
    import json

    from scripts.evaluate_routing import read_evaluation_attempt

    native = tmp_path / "native"
    native.mkdir()
    attempt = tmp_path / "attempt.json"
    attempt.write_text(json.dumps({"routing_policy": "stereo"}))
    (tmp_path / "process_exit.json").write_text(json.dumps({"returncode": -11}))
    (native / "app_close_returned.json").write_text(json.dumps({"app_close_returned": True}))
    (native / "source_freeze_audit.json").write_text(json.dumps({
        "admissible": True, "drift": [], "attempt_sha256": sha256(attempt.read_bytes()).hexdigest(),
    }))
    (native / "result.json").write_text(json.dumps({
        "failure": None, "close_mode": "normal", "lifetime_released_before_close": True, "ppo_updates": 0,
        "acquisition": {
            "lane_episodes": [{"physical_task_completed": True, "success": True, "final_stage": "thread_pull"}],
            "routing_skills": {"learned_actions": 12},
        },
    }))
    row = read_evaluation_attempt(tmp_path)
    assert row["status"] == "process_failed"
    assert row["provisional_observations"]["physical_completed"] == 1
    assert row["provisional_observations"]["skills"]["learned_actions"] == 12
    assert row["verified_episodes"] == row["strict_successes"] == row["physical_completed"] == 0



def test_routing_material_span_keeps_right_grasp_and_reserves_slack():
    import numpy as np

    from dh116.rl.routing import _fit_routing_material_span

    right = np.array([0.505, 0.385, 0.710])
    left = np.array([0.482, -0.085, 0.710])
    stance = np.stack((left, right))
    span_m = 0.444
    chord = _fit_routing_material_span(stance, span_m)
    np.testing.assert_array_equal(chord[1], right)
    assert chord[0, 1] > left[1]
    assert np.linalg.norm(chord[1] - chord[0]) == pytest.approx(span_m - 0.012)

    peg_top = np.array([0.492, 0.175, 0.599])
    seated = _fit_routing_material_span(stance, span_m, peg_top)
    np.testing.assert_array_equal(seated[1], right)
    assert left[1] < seated[0, 1] <= peg_top[1] - 0.065
    np.testing.assert_array_equal(seated[0, [0, 2]], left[[0, 2]])
    assert np.linalg.norm(seated - peg_top, axis=1).sum() == pytest.approx(span_m - 0.012)
    np.testing.assert_array_equal(_fit_routing_material_span(seated, span_m + 0.001, peg_top), seated)
    np.testing.assert_array_equal(stance, np.stack((left, right)))


def test_routing_material_span_moves_right_when_left_setback_is_exhausted():
    import numpy as np

    from dh116.rl.routing import _fit_routing_material_span

    peg_top = np.array([0.492, 0.175, 0.599])
    stance = np.array([[0.482, -0.030, 0.515], [0.505, 0.460, 0.710]])
    span_m = 0.350
    projected = _fit_routing_material_span(stance, span_m, peg_top)

    assert projected[0, 1] == pytest.approx(peg_top[1] - 0.065)
    assert peg_top[1] < projected[1, 1] < stance[1, 1]
    np.testing.assert_array_equal(projected[:, 2], stance[:, 2])
    assert np.linalg.norm(projected - peg_top, axis=1).sum() == pytest.approx(span_m - 0.012)



def test_slalom_tabletop_pickup_clears_outer_peg_tip_and_retains_route_order():
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import plan_board_route

    board = preset_routing_boards()['slalom_three_guided']
    pickup_x = 0.430 + board.tabletop_x_shift_m
    peg_tip_x = max(peg.center_m[0] + peg.half_length_m for peg in board.pegs)
    assert pickup_x - peg_tip_x >= 0.030
    plan = plan_board_route(board)
    assert plan['visited_order'] == ['peg_0', 'bore_0', 'peg_1', 'peg_2', 'bore_1']
    assert plan['dp_matches_enumeration']



def test_slalom_terminal_departure_audits_and_moves_outward_before_rising(monkeypatch, horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl import routing

    expert, _, pads, contacts, wire = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['slalom_three_guided']
    expert._enter('terminal_regrasp', 0.0, pads)
    captured_waypoints = []

    def audit(meshes, poses, fixtures, offset, table_z, *, trajectory):
        captured_waypoints.extend((offset, *trajectory))
        return 0.002

    monkeypatch.setattr(routing, '_bypass_release_clearance', audit)
    wrist = pads['right']['base_pos']
    target, _, _ = expert.step(1.45, wire, pads, contacts, right_mesh_poses=np.zeros((1, 7)))

    np.testing.assert_allclose(captured_waypoints, [[0.080, 0, 0], [0.080, 0, 0.085]], atol=1e-12)
    np.testing.assert_allclose(target[1] - wrist, [0.080, 0, 0], atol=1e-12)



def test_routing_material_span_follows_recessed_right_station_without_dragging_left(
    horizontal_routing_handoff,
):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, _, _, _, _ = horizontal_routing_handoff
    peg = preset_routing_boards()['one_peg_one_bore'].pegs[0]
    expert.stage = 'route_peg'
    expert.ledger.set_initial_anchors(0.48, 0.925)
    expert.rest_material_s = np.linspace(0.0, 1.0, 81)
    expert.cmd_pos = np.array([[0.482, -0.030, 0.710], [0.505, 0.385, 0.710]])
    requested = expert.cmd_pos.copy()
    nodes = np.column_stack((np.full(81, 0.505), expert.rest_material_s - 0.484, np.full(81, 0.710)))
    pads = {side: dict(base_pos=pos, base_rot=np.eye(3))
            for side, pos in zip(('left', 'right'), requested, strict=True)}

    contacts = dict(right_thumb_n=1.2, right_index_n=1.0, right_thumb_station_m=0.869,
                    right_index_station_m=0.869, fixture_loads_n={})
    expert._limit_material_span(pads, np.zeros((2, 3)), nodes, peg=peg, contacts=contacts)

    np.testing.assert_array_equal(expert.cmd_pos[0], requested[0])
    assert expert.cmd_pos[1, 1] < requested[1, 1]
    assert np.linalg.norm(expert.cmd_pos[1] - expert.cmd_pos[0]) == pytest.approx(0.869 - 0.48 - 0.012)
    stats = expert.material_span_by_stage['route_peg']
    assert stats['max_right_station_recession_mm'] == pytest.approx(56.0)
    assert stats['min_commanded_slack_mm'] == pytest.approx(12.0)
    assert expert.ledger.right_station_m == 0.925

    fitted = expert.cmd_pos.copy()
    expert.cmd_pos = requested.copy()
    contacts.update(right_thumb_station_m=0.820, right_index_station_m=0.820)
    nodes[:, 1] += 0.049
    expert._limit_material_span(pads, np.zeros((2, 3)), nodes, peg=peg, contacts=contacts)
    np.testing.assert_array_equal(expert.cmd_pos, fitted)



def test_compact_peg_transfer_takes_up_excess_span_as_wire_bows_outboard(horizontal_routing_handoff):
    import numpy as np

    from dh116.env.routing import preset_routing_boards

    expert, _, _, _, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['one_peg_one_bore_compact']
    peg = expert.board_spec.pegs[0]
    expert.stage = 'thread_send'
    expert.ledger.set_initial_anchors(.440, .880)
    requested = np.array([[.478, .040, .530], [.497, .360, .625]])
    expert.cmd_pos = requested.copy()
    ys = np.linspace(-.4, .6, 81)
    xs = .486 + .055 * np.exp(-((ys - peg.center_m[1]) / .09)**2)
    nodes = np.column_stack((xs, ys, np.full(81, .602)))
    pads = {side: dict(base_pos=pos, base_rot=np.eye(3))
            for side, pos in zip(('left', 'right'), requested, strict=True)}

    expert._limit_material_span(pads, np.zeros((2, 3)), nodes, peg=peg)

    assert .005 <= requested[0, 1] - expert.cmd_pos[0, 1] <= .038 + 1e-9
    np.testing.assert_array_equal(expert.cmd_pos[1], requested[1])
    np.testing.assert_array_equal(expert.cmd_pos[0, [0, 2]], requested[0, [0, 2]])
    assert expert.material_span_by_stage['thread_send']['min_commanded_slack_mm'] >= 12. - 1e-9


@pytest.mark.parametrize('right_station_m', [0.925, 0.8775])
def test_slalom_first_peg_keeps_the_right_wrist_outside_the_remaining_pegs(right_station_m):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['slalom_three_guided']
    plan = plan_board_route(board)
    outside_x = max(peg.center_m[0] + peg.half_length_m for peg in board.pegs) + 0.040
    poses = np.array([[outside_x, -0.225, 0.710, 1, 0, 0, 0],
                      [outside_x, 0.185, 0.710, 1, 0, 0, 0]])
    expert = SingleLaneRoutingExpert(
        0, board, plan, start_mode='tabletop', wire_length_m=1.0,
        wire_radius_m=0.005, anchor_poses_wxyz=poses,
        initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
    )
    expert.air_regrasp_pivots = np.zeros((2, 3))
    expert.ledger.set_initial_anchors(0.4375, right_station_m)
    pads = {side: dict(base_pos=row[:3], base_rot=np.eye(3))
            for side, row in zip(('left', 'right'), poses, strict=True)}
    contacts = dict(fixture_loads_n={}, table_n=0.0, left_total_n=1.0,
                    right_thumb_n=1.0, right_index_n=1.0,
                    right_thumb_station_m=0.9125, right_index_station_m=0.925)
    outside_wire = np.column_stack((np.full(81, outside_x), np.linspace(-0.5, 0.5, 81), np.full(81, 0.71)))
    expert._enter('route_peg', 0.0, pads)
    cmd_pos, _, _ = expert.step(2.45, outside_wire, pads, contacts)

    assert plan['subgoals'][0]['entry_region']['center_xyz_m'][0] - 1e-12 <= cmd_pos[0, 0] < outside_x
    assert cmd_pos[1, 0] == pytest.approx(outside_x)
    assert cmd_pos[0, 2] < board.pegs[0].center_m[2]
    assert np.linalg.norm(cmd_pos[1] - cmd_pos[0]) <= right_station_m - 0.4375 - 0.012 + 1e-12



def test_routing_peg_bypass_relaxes_exclusive_middle_finger_along_a_clear_measured_normal(
    horizontal_routing_handoff, monkeypatch,
):
    import numpy as np

    import dh116.rl.routing as routing
    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['one_peg_one_bore']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    expert.terminal_airborne_pinch = True
    wire = np.asarray(bore.center_m) + np.linspace(-0.955, 0.045, 81)[:, None] * bore.frame[:, 1]
    expert._enter('thread_bypass', 0.0, pads)
    expert.bypass_fixtures = ({},)
    expert.bypass_start_pocket = pads['right']['pocket'] + [0.003, 0.0, 0.0]
    measured_q = np.array([0.62, 0.015, 0.17, 1.15, 1.15, 1.15])
    pads['right']['active_q_rad'] = measured_q
    expert.cmd_q[1] = measured_q
    contacts.update(right_thumb_n=0.02, right_other_n=1.161, right_palm_n=0.0,
                    right_digit_loads_n=[0.02, 0.0, 1.161, 0.0, 0.0])
    contacts['right_residual_contact'] = {
        'mesh': 'right.finger32_link', 'node': 72, 'mesh_load_n': 1.161,
        'normal_on_wire_world': [0.0, 0.0, -1.0],
    }
    poses = np.zeros((0, 7))
    fixture_checks = []

    def fixture_clearance(meshes, poses, fixtures, delta, table_z):
        fixture_checks.append(delta.copy())
        return 0.002

    monkeypatch.setattr(routing, '_bypass_release_clearance', fixture_clearance)
    monkeypatch.setattr(routing, '_bypass_wire_clearance', lambda *args, **kwargs: np.array([-0.001]))
    expert.step(0.60, wire, pads, contacts, right_mesh_poses=poses)
    assert expert.bypass_normal_stroke is None
    assert not fixture_checks

    contacts.update(right_thumb_n=0.0, right_digit_loads_n=[0.0, 0.0, 1.161, 0.0, 0.0])
    expert.step(0.70, wire, pads, contacts, right_mesh_poses=poses)
    assert expert.bypass_normal_stroke is None
    assert fixture_checks
    monkeypatch.setattr(routing, '_bypass_wire_clearance', lambda *args, **kwargs: np.array([0.001]))
    _, _, q = expert.step(0.81, wire, pads, contacts, right_mesh_poses=poses)
    motion = expert.bypass_normal_stroke
    assert motion['mesh'] == 'right.finger32_link'
    np.testing.assert_allclose(motion['offset_m'], [0.0, 0.0, 0.004], atol=1e-12)
    np.testing.assert_allclose(fixture_checks[-1], [0.003, 0.0, 0.004], atol=1e-12)
    np.testing.assert_array_equal(q[1], measured_q)
    assert expert.bypass_unclamped_s is None



def test_one_peg_rim_retry_uses_loaded_contact_before_the_mouth_and_only_retracts_once(
    horizontal_routing_handoff,
):
    import numpy as np

    expert, _, _, _, _ = horizontal_routing_handoff
    mouth = np.array([0.0017, -0.0070, 0.0119])
    expert.feed_insertion_m = 0.0
    for _ in range(5):
        assert expert._rim_retry_target(mouth, threaded=False, load_n=0.49, jaws_loaded=True) is None
        assert expert._rim_retry_target(mouth, threaded=False, load_n=1.55, jaws_loaded=False) is None
    for _ in range(3):
        assert expert._rim_retry_target(mouth, threaded=False, load_n=1.55, jaws_loaded=True) is None
    backoff = expert._rim_retry_target(mouth, threaded=False, load_n=1.55, jaws_loaded=True)
    assert backoff == pytest.approx(-0.010)
    assert expert._rim_retry_target(mouth, threaded=False, load_n=0.0, jaws_loaded=True) == backoff
    expert.feed_insertion_m = backoff
    assert expert._rim_retry_target(mouth, threaded=False, load_n=0.0, jaws_loaded=True) is None
    expert.feed_insertion_m = 0.0
    for _ in range(5):
        assert expert._rim_retry_target(mouth, threaded=False, load_n=1.55, jaws_loaded=True) is None



def test_one_peg_rim_retry_keeps_commanded_radial_pose_and_blends_alignment_back(horizontal_routing_handoff):
    import numpy as np
    from scipy.spatial.transform import Rotation

    expert, _, _, _, _ = horizontal_routing_handoff
    hold_pos = np.array([[0.480, 0.040, 0.515], [0.505, 0.350, 0.620]])
    hold_rot = Rotation.from_rotvec([[0., 0., 0.13], [0.08, 0., 0.]]).as_matrix()
    expert.cmd_pos = hold_pos.copy()
    expert.cmd_rot = hold_rot.copy()
    expert.radial_integral[:] = [0.009, -0.044]
    tip_at_rim = np.array([0.0017, -0.0070, 0.0119])
    for _ in range(4):
        expert._rim_retry_target(tip_at_rim, threaded=False, load_n=1.55, jaws_loaded=True)

    expert.feed_insertion_m = -0.010
    target = hold_pos + np.array([0.0, -0.010, 0.0])
    updated = target + np.array([0.002, 0.0, 0.044])
    updated_rot = hold_rot @ Rotation.from_rotvec([[0.2, 0., 0.], [0.2, 0., 0.]]).as_matrix()
    expert.cmd_pos, expert.cmd_rot = updated.copy(), updated_rot.copy()
    expert._blend_rim_retry_pose(np.array([0., 1., 0.]), blend=0.0)
    np.testing.assert_array_equal(expert.cmd_pos, target)
    np.testing.assert_array_equal(expert.cmd_rot, hold_rot)
    np.testing.assert_array_equal(expert.radial_integral, [0.009, -0.044])

    expert.cmd_pos, expert.cmd_rot = updated.copy(), updated_rot.copy()
    expert._blend_rim_retry_pose(np.array([0., 1., 0.]), blend=0.5)
    np.testing.assert_allclose(expert.cmd_pos, 0.5 * (target + updated))
    relative = Rotation.from_matrix(hold_rot.transpose(0, 2, 1) @ expert.cmd_rot)
    np.testing.assert_allclose(relative.magnitude(), [0.1, 0.1])


def test_compact_peg_depth_follows_measured_front_and_free_end():
    from dh116.env.routing import PegSpec
    from dh116.rl.routing import _compact_peg_depth

    peg = PegSpec('peg_0', (.435, .175, .578), half_length_m=.030)
    assert _compact_peg_depth(.410, peg, .39, .005) == pytest.approx(.428)
    assert _compact_peg_depth(.410, peg, .50, .005) == pytest.approx(.450)
    assert _compact_peg_depth(.410, peg, .440, .005) == pytest.approx(.440)



def test_r21_compact_seating_target_stays_rootward_of_centre():
    from dh116.env.routing import PegSpec
    from dh116.rl.routing import _compact_seat_depth

    nominal = PegSpec('peg_0', (.465, .175, .578), .016, .045, 'above')
    assert _compact_seat_depth(.420, nominal, .005) == pytest.approx(.45825)
    short = PegSpec('peg_0', (.435, .175, .578), .018, .030, 'above')
    assert .423 <= _compact_seat_depth(.405, short, .006) <= .447


def test_routing_tabletop_pull_allows_only_the_free_tail_to_touch(horizontal_routing_handoff):
    import numpy as np

    expert, bore, pads, contacts, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.ledger.set_initial_anchors(0.462, 0.95)
    expert._enter('thread_pull', 0.0, pads)
    expert.exposed_before_pull_m = 0.003
    contacts.update(right_thumb_n=0.5, right_index_n=0.5, table_n=0.0013,
                    table_material_loads=((0.1, 0.0013),))
    plane = expert.table_top_z + expert.wire_radius_m
    wire[4, 2] = plane
    expert.step(1.2, wire, pads, contacts)

    assert expert.dwell == 1
    audit = expert.summary()['pull_table_audit']
    assert audit['peak_full_table_n'] == pytest.approx(0.0013)
    assert audit['peak_free_tail_table_n'] == pytest.approx(0.0013)
    assert audit['peak_working_table_n'] == 0.0
    assert audit['min_working_clearance_mm'] > 0
    assert audit['min_free_tail_clearance_mm'] == pytest.approx(0.0)

    # A brief supported working segment during this actuator window breaks its hold.
    expert.note_sdk_pull_table_sample(wire, table_material_loads=((0.462, 0.01),))
    expert.step(1.3, wire, pads, contacts)
    assert expert.dwell == 0
    assert expert.summary()['pull_table_audit']['peak_working_table_n'] == pytest.approx(0.01)

    # Even without a reported force, touching the table in the working segment fails.
    wire[21, 2] = plane
    expert.step(1.4, wire, pads, contacts)
    assert expert.dwell == 0
    assert expert.summary()['pull_table_audit']['min_working_clearance_mm'] == pytest.approx(0.0)


def test_routing_pull_clearance_splits_at_the_interpolated_material_anchor():
    import numpy as np

    from dh116.rl.routing import _tabletop_pull_clearances

    material = np.array([0.0, 0.35, 0.8, 1.0])
    surface = 0.3
    heights = np.array([0.3, 0.28, 0.334, 0.35])
    work, tail = _tabletop_pull_clearances(heights, material, 0.575, surface)
    assert work == pytest.approx(0.007)
    assert tail == pytest.approx(-0.020)


def test_guided_compact_bypass_completes_a_certified_vertical_stroke_before_retry(
    horizontal_routing_handoff, monkeypatch,
):
    import numpy as np

    import dh116.rl.routing as routing
    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['one_peg_one_bore_compact']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    expert.segment_contact = True
    expert.terminal_airborne_pinch = True
    expert.guided_owned_stage = 'thread_send'
    expert._enter('thread_bypass', 0.0, pads)
    expert.bypass_fixtures = ({},)
    expert.right_meshes = ({},)
    expert.bypass_start_pocket = pads['right']['pocket'].copy()
    positions = np.zeros((1, 7))
    wire = np.asarray(bore.center_m) + np.linspace(-0.955, 0.045, 81)[:, None] * bore.frame[:, 1]
    monkeypatch.setattr(routing, '_select_bypass_offset', lambda *args, **kwargs: None)
    monkeypatch.setattr(routing, '_bypass_release_clearance', lambda *args, **kwargs: 0.002)

    def wire_clearance(nodes, radius, meshes, poses, offsets):
        support = (np.abs(offsets @ bore.frame[:, 0]) < 1e-12) & (offsets @ bore.frame[:, 2] > 0)
        return np.where(support, 0.002, -0.001)

    monkeypatch.setattr(routing, '_bypass_wire_clearance', wire_clearance)
    expert.step(0.34, wire, pads, contacts, right_mesh_poses=positions)
    motion = expert.bypass_separation_motion
    assert motion is not None
    assert motion['offset_m'] == pytest.approx((0.014 * bore.frame[:, 2]).tolist())
    assert expert.bypass_backoff_start_s is None
    expert.step(0.44, wire, pads, contacts, right_mesh_poses=positions)
    assert expert.bypass_separation_motion is motion
    assert expert.bypass_backoff_start_s is None


def test_guided_compact_accepts_only_certified_outward_arc_after_local_clearance(
    horizontal_routing_handoff, monkeypatch,
):
    import numpy as np

    import dh116.rl.routing as routing
    from dh116.env.routing import preset_routing_boards

    expert, _, pads, contacts, _ = horizontal_routing_handoff
    expert.board_spec = preset_routing_boards()['one_peg_one_bore_compact']
    bore = expert.board_spec.bores[0].bore
    expert.bores_by_id['bore_0'] = bore
    expert.segment_contact = True
    expert.terminal_airborne_pinch = True
    expert.guided_owned_stage = 'thread_send'
    expert._enter('thread_bypass', 0.0, pads)
    expert.bypass_fixtures = ({},)
    expert.right_meshes = ({},)
    expert.bypass_start_pocket = pads['right']['pocket'].copy()
    expert.bypass_separation_motion = dict(started_s=0.20, offset_m=[0.0, 0.0, 0.014])
    wire = np.asarray(bore.center_m) + np.linspace(-0.955, 0.045, 81)[:, None] * bore.frame[:, 1]
    measured = np.zeros((1, 7))
    monkeypatch.setattr(routing, '_select_bypass_offset', lambda *args, **kwargs: None)
    monkeypatch.setattr(routing, '_bypass_wire_clearance', lambda *args, **kwargs: np.full(len(args[4]), 0.002))
    checks = []
    def fixture_clearance(hand, poses, fixtures, delta, table, *, trajectory=(), samples_per_leg=17):
        checks.append(samples_per_leg)
        return 0.001 if samples_per_leg >= 65 and len(trajectory) == 2 else -0.001
    monkeypatch.setattr(routing, '_bypass_release_clearance', fixture_clearance)

    expert.step(0.80, wire, pads, contacts, right_mesh_poses=measured)
    assert expert.bypass_unclamped_s is not None
    assert expert.bypass_escape_offset.tolist() == pytest.approx([0.008, 0.0, 0.0])
    assert expert.bypass_escape_lift_offset.tolist() == pytest.approx([0.008, 0.0, 0.050])
    assert 65 in checks

def test_r48_optical_table_calibration_does_not_move_native_scoring_plane(horizontal_routing_handoff):
    import pytest

    expert, _, pads, _, wire = horizontal_routing_handoff
    expert.start_mode = 'tabletop'
    expert.ledger.set_initial_anchors(0.462, 0.95)
    expert._enter('thread_pull', 0., pads)
    physical_wire_height = expert.table_top_z + expert.wire_radius_m + .001
    wire[:, 2] = physical_wire_height
    expert.table_top_z += .003
    expert.note_sdk_pull_table_sample(wire, table_material_loads=())
    assert expert.pull_table_audit['min_working_clearance_mm'] == pytest.approx(1.)
    assert not expert.pull_table_window_violation
