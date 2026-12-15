import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation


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


def test_tabletop_capture_shortens_the_long_wire_span_without_consuming_left_reserve():
    from dh116.rl.routing import _tabletop_capture_targets

    assert _tabletop_capture_targets(1., .0125) == pytest.approx((.1375, -.0625))
    right, left = _tabletop_capture_targets(1.2, .015)
    assert left == pytest.approx(-.0625)
    assert .095 <= right <= .115
    assert right - left > .150


def test_long_wire_palm_seating_search_holds_when_second_digit_catches():
    from dh116.rl.routing import _power_seat_phase_offset_m

    spacing = .015
    first = _power_seat_phase_offset_m(0., .40, spacing, .4, 1)
    assert -spacing / 2. <= first < 0.
    assert _power_seat_phase_offset_m(first, .74, spacing, .4, 2) == first
    assert _power_seat_phase_offset_m(first, .74, spacing, 0., 1) == first
    last = _power_seat_phase_offset_m(first, 1.10, spacing, .4, 1)
    assert 0. < last <= spacing / 2.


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
        rgb_grip_feedback_n=None, rgb_grip_recent_loads=deque(maxlen=6), rgb_grip_low_windows=0,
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
        rgb_grip_feedback_n=None, rgb_grip_recent_loads=deque([1.24]*6, maxlen=7), rgb_grip_low_windows=0,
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
    np.testing.assert_allclose(far - wrist, [-.011, -.0025, 0.])
    high = wrist + [0., 0., .004]
    guarded = entry.approach_step(high, target, digits=0, palm_n=0., under_wire=True, fast_transit=True)
    diagonal = entry.approach_step(high, target, digits=0, palm_n=0., under_wire=True, fast_transit=True,
                                   diagonal_clear=True)
    np.testing.assert_allclose(guarded-high, [0., 0., -.0025])
    np.testing.assert_allclose(diagonal-high, [-.011, 0., -.0025])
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
    # A loaded receiving palm ends the pre-contact unwind.
    for weakest, palm, expected in ((1.46, False, .00035), (1.44, False, 0.),
                                     (1.45, True, 0.)):
        route = SimpleNamespace(
            stage='airborne_power_wrap', rgb_power_entry=SimpleNamespace(cradle_tactile_confirmed=palm),
            rgb_carry_started_s=0.,
            rgb_grip_recent_gaps=deque(np.linspace(.01744, .01734, 6), maxlen=7),
            rgb_grip_feedback_n=None, rgb_grip_recent_loads=deque([weakest]*6, maxlen=7),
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


def test_r75_send_pinches_independently_and_trims_opposition_to_a_loaded_index():
    from dh116.rl.routing import _rgb_route1_send_pinch

    q = np.array([.45,.268,.843,1.15,1.15,1.15])
    adjusted = _rgb_route1_send_pinch(q,(.10,6.08))
    assert adjusted[0] < q[0]
    assert adjusted[1] == pytest.approx(q[1]+.0020)
    assert adjusted[2] == pytest.approx(q[2]-.0014)
    index_only = _rgb_route1_send_pinch(q,(1.88,3.74))
    assert index_only[0] == q[0] and index_only[1] == q[1]
    assert index_only[2] < q[2]
    cap = _rgb_route1_send_pinch(np.array([.45,.2849,.8549,1.15,1.15,1.15]),(.2,.2))
    np.testing.assert_allclose(cap[1:3],[.2869,.8569])
    measured = np.array([.45,.278,.846,1.15,1.15,1.15])
    queued = np.array([.45,.304,.884,1.15,1.15,1.15])
    limited = _rgb_route1_send_pinch(queued,(.20,.60),measured_q=measured)
    np.testing.assert_allclose(limited[1:3],measured[1:3]+.024)
    assert limited[0] < queued[0]
    capped = _rgb_route1_send_pinch(queued,(.20,.20))
    np.testing.assert_allclose(capped[1:3],[.305,.885])


def test_r75_unilateral_pinch_blocks_axial_send_for_both_hands():
    from dh116.rl.routing import _rgb_route1_send_motion

    motion = np.array([[.001,.002,.0002],[-.001,.003,.0004]])
    axis = np.array([0.,1.,0.])
    np.testing.assert_allclose(_rgb_route1_send_motion(motion, axis, (.10,1.64)), motion*[1.,0.,1.])
    np.testing.assert_array_equal(_rgb_route1_send_motion(motion, axis, (.35,.80)), motion)
    np.testing.assert_array_equal(_rgb_route1_send_motion(-motion, axis, (.0,.8)), -motion)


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
    np.testing.assert_allclose((right-bore.center_m)@bore.frame[:,1], -.112)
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
    assert rise == .085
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
    assert handoff_wire_rise(.020,.085,retained=True,visible_fraction=.9,
                             empty_right_outboard=True) >= .067
    assert handoff_wire_rise(.020,.085,retained=False,visible_fraction=.9,
                             empty_right_outboard=True) == .020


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
    for palm, total in ((2.5,2.7),(.5,4.)):
        early = PowerEntry()
        np.testing.assert_allclose(early.limit_wrap_preload(
            target+.02,target,total,palm=palm,opposing=False),target)


def test_wrap_load_latch_suspends_wrist_seating_across_one_unloaded_frame():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    measured = np.array([1.16, .88, .73, .73, .73, .73])
    target = measured + .12
    assert not entry.wrap_motion_limited(.24, .24)
    assert entry.wrap_motion_limited(5.69, 6.0)
    entry.limit_wrap_preload(target, measured, 6.0, palm=5.69, opposing=False)
    assert entry.wrap_motion_limited(.21, .23)
    for _ in range(2):
        entry.limit_wrap_preload(target, measured, .23, palm=.21, opposing=False)
        assert entry.wrap_motion_limited(.21, .23)
    entry.limit_wrap_preload(target, measured, .23, palm=.21, opposing=False)
    assert not entry.wrap_motion_limited(.21, .23)


def test_hover_trim_starts_with_force_reserve_before_the_pads_reach_the_floor():
    from dh116.rl.routing_handoff import pinch_preload_relief

    lead = np.array([.0085,.010])
    early = pinch_preload_relief(.01825,.0001,[1.62,1.49],lead)
    assert 0. < min(early) <= max(early) <= .00035
    np.testing.assert_array_equal(pinch_preload_relief(.0177,.0001,[1.,.84],lead),0.)
    np.testing.assert_array_equal(pinch_preload_relief(.01825,.00001,[1.52,1.23],lead),0.)



@pytest.mark.parametrize('policy', ['bc', 'dagger', 'chunk', 'diffusion', 'physics_guided_diffusion', 'stereo'])
def test_native_runner_rejects_retired_policy_before_starting_worker(policy, capsys):
    from dh116.rl.routing import run_routing_main

    with pytest.raises(SystemExit) as error:
        run_routing_main(['--routing-policy', policy])
    assert error.value.code == 2
    assert 'invalid choice' in capsys.readouterr().err


def test_route1_evaluation_launches_with_optical_and_fgn_inputs(tmp_path, monkeypatch):
    from scripts import evaluate_routing as evaluation

    weights = tmp_path / 'checkpoint.pt'
    weights.touch()
    case = dict(id='single', split='in_distribution', board='one_peg_one_bore', stereo_appearance='orange')
    plan = dict(cases=[case], policies={'visuotactile': None},
                stereo_dlo_checkpoint=str(weights), routing_depth_checkpoint=str(weights),
                fgn_checkpoint=str(weights), routing_studio=True)
    evaluation._validate(plan)
    sent = []
    def record_command(argv, **options):
        sent.append(argv)
        return evaluation.subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(evaluation.subprocess, 'run', record_command)
    evaluation._run_job((case, 'visuotactile'), 0, plan, collect=False, output=tmp_path / 'runs')
    argv, = sent
    expected = {'--routing-policy': 'visuotactile', '--perception-mode': 'stereo_closed_loop',
                '--stereo-dlo-checkpoint': str(weights), '--routing-depth-checkpoint': str(weights),
                '--skill-fgn-checkpoint': str(weights)}
    assert {option: argv[argv.index(option)+1] for option in expected} == expected
    assert '--routing-checkpoint' not in argv
    assert '--routing-studio' in argv
    with pytest.raises(ValueError, match='known routing policies'):
        evaluation._validate(dict(plan, policies={'diffusion': str(weights)}))

def test_eighty_five_mm_empty_lift_extends_outboard_only_when_the_peg_requires_it():
    from dh116.env.routing import PegSpec
    from dh116.rl.routing_handoff import (
        EMPTY_HANDOFF_RISE_M, empty_handoff_outboard, peg_handoff_clearance,
    )

    wrist = np.array([.68,.175,.505])
    hand = np.array([[.51,.175,.506]])
    peg = PegSpec('peg_0',(.50,.175,.578),radius_m=.016,half_length_m=.070)
    target = empty_handoff_outboard(wrist,wrist,hand,(peg,),axis=(1.,0.,0.))
    assert target is not None and .075 < target[0]-wrist[0] <= .1051
    lift = np.array([0.,0.,EMPTY_HANDOFF_RISE_M])
    assert peg_handoff_clearance(hand+target-wrist,lift,(peg,)).min() >= .045


def test_airborne_anchor_guard_feeds_left_and_caps_working_span():
    from dh116.rl.routing import _guard_airborne_anchor_span

    measured = np.array([[0., -.20, .55], [0., .21, .55]])
    requested = measured + [[0., 0., 0.], [0., .002, 0.]]
    peg = np.array([0., 0., .55])
    guarded = _guard_airborne_anchor_span(requested, measured, .424, peg, slip_m=.0045, left_load_n=6.)
    assert 0. < guarded[0, 1]-measured[0, 1] <= .0007
    assert np.linalg.norm(guarded-peg,axis=1).sum() <= .412 + 1.e-12
    assert guarded[1, 1] > measured[1, 1]
    strained = _guard_airborne_anchor_span(requested, measured, .424, peg, slip_m=.0075, left_load_n=3.)
    np.testing.assert_allclose(strained[0], measured[0])
    assert strained[1, 1] <= measured[1, 1]


def test_airborne_left_force_servo_relaxes_loaded_joints_and_preserves_lower_band():
    from dh116.rl.routing_handoff import airborne_left_hold_target

    nominal = np.array([1.35, 1.01, 1.215, 1.215, 1.215, 1.215])
    measured = nominal - .025
    relieved = airborne_left_hold_target(nominal, measured, nominal, palm_n=12., total_n=15.)
    assert relieved[0] == nominal[0]
    assert np.all((nominal[1:]-relieved[1:] >= .0012) & (nominal[1:]-relieved[1:] <= .003801))
    assert np.all(relieved[1:] > measured[1:])
    np.testing.assert_array_equal(
        airborne_left_hold_target(relieved, relieved, nominal, palm_n=8.7, total_n=11.9), relieved)
    recovery = airborne_left_hold_target(relieved, relieved, nominal, palm_n=2., total_n=3.)
    assert np.all(recovery[1:] > relieved[1:]) and np.all(recovery[1:] <= nominal[1:])


def test_fixture_tangent_step_preserves_tangential_feed_and_spends_clearance_budget():
    from dh116.rl.routing_mpc import fixture_tangent_translation

    motion = fixture_tangent_translation(np.array([-.0007, .001, 0.]), [1., 0., 0.])
    assert 0. < motion[0] < .0005 and motion[1] == pytest.approx(.001)
    assert np.linalg.norm(motion) <= .0015
    assert fixture_tangent_translation(np.zeros(3), np.zeros(3)) is None


def test_route1_registered_span_cannot_be_shrunk_by_legacy_peg_scan():
    from types import SimpleNamespace
    from dh116.rl.routing import SingleLaneRoutingExpert

    identity = np.eye(3)
    measured = np.array([[.50, -.170, .55], [.50, .238, .55]])
    states = {name:dict(base_pos=point,base_rot=identity)
              for name,point in zip(('left','right'),measured,strict=True)}
    desired = measured.copy()
    desired[1,1] += .001
    model = SimpleNamespace(ledger=SimpleNamespace(left_station_m=.460,right_station_m=.900,
                                                   current_left_anchor_slip_m=.004),
                            peg_span_right_station_m=.849,cmd_rot=np.stack((identity,identity)),
                            cmd_pos=desired.copy(),stage='thread_send',material_span_by_stage={},
                            pegs_by_id={'peg_0':None},wire_radius_m=.005)
    SingleLaneRoutingExpert._limit_material_span(
        model, states, np.zeros((2,3)), np.zeros((81,3)), contacts={'left_total_n':7.},
        airborne_guard=True)
    np.testing.assert_allclose(model.cmd_pos,desired)
    assert model.material_span_by_stage['thread_send']['max_right_station_recession_mm']==0.


def test_recording_main_clock_fault_cannot_invalidate_stereo_pair():
    from types import SimpleNamespace
    from dh116.rl.routing import _paired_routing_main_frame

    clock = {'render_frame_number': 80}
    samples = []
    def stale_clock():
        samples.append(1)
        raise ValueError('render frame mismatch: ReferenceTime=80, IsaacReadTimes=79')

    stale = SimpleNamespace(read_clock=stale_clock)
    assert _paired_routing_main_frame(stale, clock) == (None, None, 'unmatched')
    assert len(samples) == 1
    matched = SimpleNamespace(read_clock=lambda: clock,
        read=lambda: {'raw_clock': clock, 'rgb':['synchronized']})
    assert _paired_routing_main_frame(matched, clock) == ('synchronized',80,'matched')
    decoded_stale = SimpleNamespace(read_clock=lambda: clock,
        read=lambda: {'raw_clock': {'render_frame_number':79}, 'rgb':['mismatched']})
    assert _paired_routing_main_frame(decoded_stale, clock) == (None, None, 'unmatched')


def test_r74_airborne_seating_tightens_at_old_hold_load_and_backs_off_at_upper_bound():
    from dh116.rl.routing_handoff import airborne_left_hold_target
    measured = np.array([1.25,.91,1.12,1.12,1.12,1.12])
    limit = np.array([1.35,1.01,1.215,1.215,1.215,1.215])
    seated = airborne_left_hold_target(measured, measured, limit,palm_n=2.9,total_n=6.0,
                                      seating=True)
    np.testing.assert_allclose(seated-measured,.0028)
    steady = airborne_left_hold_target(seated,seated,limit,palm_n=8.7,total_n=11.9)
    np.testing.assert_array_equal(steady,seated)
    relieved = airborne_left_hold_target(seated,seated,limit,palm_n=13.,total_n=15.)
    assert np.all(relieved[1:] < seated[1:]) and np.max(seated-relieved)<=.0101


def test_r74_prestage_rim_graze_can_begin_strict_retract_without_send_staged():
    from dh116.rl.routing_mpc import Route1RimRecovery
    recovery = Route1RimRecovery()
    axis = np.array([0.,1.,0.])
    step = recovery.step(np.zeros(3),axis,rejected=True,rim_n=.646,supported=True,prestage=True)
    assert recovery.phase == 'retract' and step @ axis < 0.
    assert recovery.step(np.zeros(3),axis,rejected=True,rim_n=.646,supported=False,
                         prestage=True) is None


def test_r74_verified_airborne_stub_ignores_uncorroborated_optical_station_drift():
    from dh116.rl.routing_handoff import AirborneStubLock
    lock = AirborneStubLock()
    for tick in range(3):
        lock.observe(tick,.0995,station_m=.836)
    for tick in range(3,10):
        lock.observe_release(tick,.50)
        assert lock.retained(tick,station_m=.932,registered=True) == pytest.approx(.0995)
    for tick in range(10,14):
        lock.observe_release(tick,.0)
    assert lock.retained(14,station_m=.932,registered=True) is None


def test_r74_tabletop_regrasp_and_lift_can_acquire_ei_before_routing():
    from dh116.rl.routing import _route1_requires_locked_ei
    assert not _route1_requires_locked_ei('terminal_regrasp')
    assert not _route1_requires_locked_ei('whole_wire_lift')
    assert _route1_requires_locked_ei('route_peg')
    assert _route1_requires_locked_ei('thread_send')
    assert _route1_requires_locked_ei('regrasp_and_recover')


def test_r75_precontact_weak_load_recovers_above_but_never_at_the_gap_floor():
    from collections import deque
    from types import SimpleNamespace
    from dh116.rl.routing import SingleLaneRoutingExpert

    target = np.array([.397,.048,.735,.026,.026,.026])
    for gap in (.01760,.01720):
        lane = SimpleNamespace(
            stage='airborne_power_wrap', rgb_power_entry=SimpleNamespace(cradle_tactile_confirmed=False),
            rgb_carry_started_s=0., rgb_grip_recent_gaps=deque(np.linspace(.01781,.01770,6),maxlen=7),
            rgb_grip_feedback_n=None, rgb_grip_recent_loads=deque([1.24]*6,maxlen=7), rgb_grip_low_windows=0,
            rgb_grip_slip_windows=0, rgb_grip_station=None, rgb_grip_pause_windows=0,
            rgb_verified_carry=target.copy(), right_pinch_close_rad=target.copy(), cmd_q=np.zeros((2,6)),
        )
        pads={'thumb':np.zeros(3),'index':np.array([gap,0.,0.]),'active_q_rad':target.copy()}
        loads={'right_thumb_n':.92,'right_index_n':.75}
        SingleLaneRoutingExpert._route1_hold_for_handoff(lane,.25,loads,pads)
        closure=lane.cmd_q[1,1:3]-target[1:3]
        if gap > .0172:
            assert not lane.rgb_grip_closure_frozen
            assert np.all((closure > 0.) & (closure <= .001201))
        else:
            assert lane.rgb_grip_closure_frozen
            np.testing.assert_array_equal(closure,0.)


def test_r74_long_airborne_staging_reserves_clearance_before_bore():
    from types import SimpleNamespace
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing import SingleLaneRoutingExpert
    expert = SimpleNamespace(wire_length_m=1.,rgb_route1=True,start_mode='airborne',
                             board_spec=SimpleNamespace(name='one_peg_one_bore'))
    bore=BoreSpec(center_m=(.5,.5,.6),axis_xyz=(0.,1.,0.),inner_radius_m=.009,
                  axial_thickness_m=.018)
    left=np.array([.5,.1,.6])
    right,upstream=SingleLaneRoutingExpert._bore_staging_pockets(expert,bore,
                                                                left+.25*bore.frame[:,1],left,
                                                                right_station_m=.900)
    assert (bore.center_m-right) @ bore.frame[:,1] >= .112-1.e-10
    np.testing.assert_array_equal(upstream,left)


def test_r74_left_seating_can_add_preload_with_observed_static_servo_offset():
    from dh116.rl.routing_handoff import airborne_left_hold_target
    measured=np.array([1.343,.952,1.214,1.215,1.215,1.215])
    target=np.array([1.35,.971,1.215,1.215,1.215,1.215])
    limit=np.array([1.35,1.01,1.215,1.215,1.215,1.215])
    updated=airborne_left_hold_target(target,measured,limit,palm_n=2.95,total_n=6.00)
    assert target[1] < updated[1] <= measured[1]+.025
    assert np.max(updated-target) <= .00181


def test_r76_slow_pad_creep_unwinds_bounded_lead_even_with_healthy_low_load():
    from dh116.rl.routing_handoff import pinch_preload_relief

    lead = np.array([.0115,.0039])
    np.testing.assert_allclose(pinch_preload_relief(.01774,.000015,[1.53,1.46],lead),
                               [.00035,0.])
    np.testing.assert_allclose(pinch_preload_relief(.01755,0.,[1.52,1.45],lead),
                               [.00035,0.])
    np.testing.assert_array_equal(pinch_preload_relief(.01749,.00002,[1.10,.82],lead),0.)
    np.testing.assert_allclose(
        pinch_preload_relief(.01752,.000015,[1.30,1.21],lead,after_palm_contact=True),
        0.,
    )
    np.testing.assert_array_equal(
        pinch_preload_relief(.01752,.000015,[1.20,.82],lead,after_palm_contact=True), 0.,
    )
    np.testing.assert_array_equal(
        pinch_preload_relief(.0180,.00010,[1.43,1.40],lead,after_palm_contact=True), 0.,
    )


def test_r76_left_airborne_seats_at_r75_black_load_without_undoing_relief_guard():
    from dh116.rl.routing_handoff import airborne_left_hold_target

    measured = np.array([1.13,.880,1.18,1.18,1.18,1.18])
    target = measured+.019
    limit = np.full(6,1.35)
    tightened = airborne_left_hold_target(target,measured,limit,palm_n=4.12,total_n=7.72)
    np.testing.assert_allclose(tightened-target,.0018)
    np.testing.assert_array_equal(
        airborne_left_hold_target(tightened,measured,limit,palm_n=6.,total_n=9.5),tightened)
    relief = airborne_left_hold_target(tightened,measured,limit,palm_n=10.8,total_n=14.)
    assert np.all(relief[1:] < tightened[1:])
    assert np.max(tightened-relief) <= .003801


def test_r76_terminal_target_survives_own_occlusion_but_not_anchor_drift():
    from dh116.rl.routing_handoff import TerminalRegraspLock

    lock = TerminalRegraspLock()
    anchor = np.array([.61,-.06,.76])
    target = np.array([.61,.21,.52])
    direction = np.array([.01,.16,-.12])
    lock.observe(2.40,anchor,target,direction)
    lock.observe(2.45,anchor,target+[.002,0.,0.],direction)
    assert lock.target(2.45,anchor) is None
    lock.observe(2.50,anchor,target,direction)
    np.testing.assert_allclose(lock.target(5.85,anchor)[0],target,atol=.001)
    assert lock.target(5.87,anchor+[0.,0.,.022]) is None
    assert lock.target(8.51,anchor) is None



def test_r76_latched_terminal_arc_reassociates_bilateral_pad_stations_under_occlusion():
    from dh116.rl.routing_handoff import TerminalRegraspLock

    lock = TerminalRegraspLock()
    anchor = np.array([.61,-.06,.76])
    point = np.array([.60,.23,.48])
    tangent = np.array([0.,.8,-.6])
    for time in (2.40,2.45,2.50):
        lock.observe(time,anchor,point,tangent)
    pads = np.array([point+.009*tangent+[.016,0.,0.],point-.005*tangent-[.017,0.,0.]])
    pair = lock.contact_stations(5.75,anchor,point+[.006,0.,0.],pads,.925,.0125)
    np.testing.assert_allclose(pair,[.934,.920])
    assert lock.contact_stations(5.75,anchor,point+[.024,0.,0.],pads,.925,.0125) is None
    farther_pads = pads + .022*tangent
    assert lock.contact_stations(5.75,anchor,point,farther_pads,.925,.0125) is None
    assert lock.contact_stations(5.75,anchor+[0.,0.,.02],point,pads,.925,.0125) is None


def test_r77_entrance_face_exterior_retract_does_not_license_advancing_or_new_overlap():
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing_mpc import predict_bore_motion_clear

    bore = BoreSpec(center_m=(0., 0., 0.), inner_radius_m=.014, axial_thickness_m=.012)
    # Outside the entrance face, above the throat, but the observed capsule overlaps.
    old = np.array([[.019,-.0106,0.], [.020,-.0106,0.]])
    retreat = old + [0.,-.001,0.]
    assert predict_bore_motion_clear(old, retreat, (bore,), .005, separating=True)
    assert not predict_bore_motion_clear(old, retreat, (bore,), .005)
    assert not predict_bore_motion_clear(old, old+[0.,.0003,0.], (bore,), .005, separating=True)
    # A second disconnected threat that advances is rejected even if the first improves.
    mixed = np.vstack([old, old[[1]] + [0.,-.005,0.]])
    new = np.vstack([retreat, [.020,-.0106,0.]])
    assert not predict_bore_motion_clear(mixed, new, (bore,), .005, separating=True)
    lead = np.vstack([old, [[.021,-.020,0.],[.021,-.030,0.]]])
    shifted = lead + [[0.,-.001,0.],[0.,-.001,0.],[0.,-.001,0.],[0.,.001,0.]]
    assert predict_bore_motion_clear(lead, shifted, (bore,), .005, separating=True)


def test_r77_slow_pinching_creep_and_overload_have_bounded_relief():
    from dh116.rl.routing_handoff import airborne_left_hold_target, pinch_preload_relief

    lead = np.array([.0115,.0039])
    np.testing.assert_array_equal(pinch_preload_relief(.01784,.000005,[1.20,.90],lead),0.)
    np.testing.assert_array_equal(pinch_preload_relief(.01760,0.,[1.10,.85],lead),0.)
    q = np.array([1.13,.880,1.18,1.18,1.18,1.18])
    updated = airborne_left_hold_target(q+.020, q, np.full(6,1.35),palm_n=10.2,total_n=11.8)
    assert 0. < np.max(q+.020-updated) <= .003801
    np.testing.assert_allclose(
        airborne_left_hold_target(q,q,np.full(6,1.35),palm_n=5.3,total_n=8.9)-q, .0018)


def test_r77_whole_wire_lift_motion_requires_supported_cradle_and_caps_wrist_slew():
    from dh116.rl.routing import _rgb_whole_lift_pose

    measured_position = np.zeros((2,3))
    measured_rotation = np.repeat(np.eye(3)[None],2,axis=0)
    target_position = np.full((2,3), .10)
    target_rotation = measured_rotation.copy()
    target_rotation[1] = Rotation.from_rotvec([0.,0.,1.]).as_matrix()
    stopped = _rgb_whole_lift_pose(measured_position, measured_rotation, target_position,
                                   target_rotation, ready=False)
    np.testing.assert_array_equal(stopped[0], measured_position)
    np.testing.assert_array_equal(stopped[1], measured_rotation)
    move, rotated = _rgb_whole_lift_pose(measured_position, measured_rotation, target_position,
                                       target_rotation, ready=True)
    assert np.all(np.linalg.norm(move-measured_position,axis=1) <= .000901)
    assert np.max(Rotation.from_matrix(rotated).magnitude()) <= .006001


def test_r77_inline_ei_discards_suspension_accumulated_under_active_grasp():
    from dh116.physics.routing_perception import RoutingEIProbe

    probe = RoutingEIProbe(0., .0125, settle_windows=0, inline_temporal=True)
    probe.samples.append((.5,.004,.25))
    probe.span_frames.append((50,np.array([.5]),np.array([.004])))
    assert probe.observe(None,None,None,tick=51,grasp_settled=False) is None
    assert probe.reason == 'suspension_grasp_not_settled'
    assert not probe.samples and not probe.span_frames


def test_r77_terminal_and_lift_relief_spares_opposing_jaw_under_index_overload():
    from dh116.rl.routing import _rgb_terminal_lift_pinch

    previous = np.array([.26,.27,.85,.02,.02,.02])
    measured = previous - .015
    result = _rgb_terminal_lift_pinch(previous,previous,measured,(1.2,6.78))
    assert previous[2] - result[2] == pytest.approx(.006)
    np.testing.assert_array_equal(result[[0,1,3,4,5]],previous[[0,1,3,4,5]])



def test_r77_inline_ei_precollects_stable_frames_without_early_lock(monkeypatch):
    from dh116.physics.routing_perception import RoutingEIProbe

    probe = RoutingEIProbe(0., .0125, settle_windows=125, inline_temporal=True)
    monkeypatch.setattr(probe, '_bimanual_sample', lambda *args: (.42,.004,.23))
    for tick in range(107,125):
        assert probe.observe(None,72,None,tick=tick,left_index=38) is None
    assert len(probe.samples) >= 12
    assert probe.observe(None,72,None,tick=125,left_index=38) is not None



def test_r77_first_palm_touch_limits_joint_command_lead_before_force_spike():
    from dh116.rl.routing_handoff import PowerEntry

    measured = np.array([.82,.70,.88,.87,.87,.87])
    requested = np.array([1.22,.96,1.32,1.32,1.32,1.32])
    entry = PowerEntry()
    np.testing.assert_array_equal(
        entry.limit_wrap_preload(requested,measured,.03,opposing=False,palm=.03),requested)
    guarded = entry.limit_wrap_preload(requested,measured,.32,opposing=False,palm=.147)
    np.testing.assert_allclose(guarded[1:],measured[1:]+.024)
    assert guarded[0] == requested[0]



def test_r78_no_pad_lead_unwind_once_the_receiving_palm_is_loaded():
    from dh116.rl.routing_handoff import pinch_preload_relief

    lead = np.array([.012,.010])
    np.testing.assert_allclose(pinch_preload_relief(.01770,.000020,[1.57,1.46],lead),.00035)
    np.testing.assert_array_equal(pinch_preload_relief(.01770,.000020,[1.28,.91],lead),0.)
    np.testing.assert_array_equal(
        pinch_preload_relief(.01750,.000200,[1.60,1.32],lead,after_palm_contact=True),0.)


def test_r78_terminal_lift_can_recover_weak_thumb_without_opening_loaded_index():
    from dh116.rl.routing import _rgb_terminal_lift_pinch

    q = np.array([.42,.27,.85,.02,.02,.02])
    recovered = _rgb_terminal_lift_pinch(q,q,q,(.13,2.22))
    assert recovered[0] < q[0]
    assert recovered[1] == pytest.approx(q[1]+.0018)
    assert recovered[2] == q[2]
    measured = q.copy()
    measured[1] = q[1]-.0218
    assert _rgb_terminal_lift_pinch(q,q,measured,(.13,2.22))[1] <= measured[1]+.022


def test_r78_suspension_unload_is_bounded_and_restores_before_routing():
    from dh116.rl.routing import _rgb_inline_ei_unload_step

    offset = 0.
    for _ in range(80):
        offset = _rgb_inline_ei_unload_step(offset, 1.5, None, supported=True, locked=False)
    assert 0. < offset <= .005
    assert _rgb_inline_ei_unload_step(offset, 2.8, -.001, supported=False, locked=False) == offset
    for _ in range(80):
        offset = _rgb_inline_ei_unload_step(offset, 3.0, .002, supported=True, locked=True)
    assert offset == pytest.approx(0.)


def test_r78_inline_measurement_requires_positive_settled_midspan():
    from dh116.physics.routing_perception import _routing_midspan_is_settled

    assert not _routing_midspan_is_settled([-0.0002]*8, positive=True)
    assert not _routing_midspan_is_settled([.0003]*4+[.0025]*4, positive=True)
    assert _routing_midspan_is_settled([.0011]*4+[.0013]*4, positive=True)


def test_r78_caught_power_wrap_can_finish_thumb_seating_under_tactile_ceiling():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    measured = np.array([1.23,.84,1.,1.,1.,1.])
    target = np.array([1.24,.95,1.25,1.25,1.25,1.25])
    entry.wrap_preload_ceiling = measured.copy()
    recovered = entry.limit_wrap_preload(target, measured, .58, opposing=True,
                                         palm=.21, thumb_reseat=True)
    assert measured[1] < recovered[1] <= measured[1]+.024
    np.testing.assert_array_equal(recovered[2:],measured[2:])
    safe = entry.limit_wrap_preload(target, measured, 6., opposing=True,
                                    palm=3.9, thumb_reseat=True)
    assert safe[1] < recovered[1]


def test_r79_handoff_filters_normal_force_but_not_loss_and_overload():
    from dh116.rl.routing_handoff import handoff_pinch_feedback, pinch_preload_relief

    np.testing.assert_allclose(handoff_pinch_feedback([1.2, 1.2], [1.0, 1.4]), [1.11, 1.29])
    np.testing.assert_allclose(handoff_pinch_feedback([1.2, 1.2], [.34, 1.4]), [.34, 1.4])
    np.testing.assert_allclose(handoff_pinch_feedback([1.2, 1.2], [1.0, 2.56]), [1.0, 2.56])
    lead = np.array([.0056, .012])
    np.testing.assert_allclose(pinch_preload_relief(.01755, 0., [1.45, 1.6], lead), [.0001, .00035])
    np.testing.assert_array_equal(pinch_preload_relief(.01755, 0., [1.44, 1.6], lead), 0.)
    np.testing.assert_array_equal(
        pinch_preload_relief(.01755, 0., [1.6, 1.6], lead, after_palm_contact=True), 0.)


def test_r79_signed_tabletop_load_preserves_net_gravity_and_rejects_opposed_spikes():
    from dh116.physics.routing_perception import _suspension_vertical_load

    measured = np.array([.58, -.04])
    assert _suspension_vertical_load(measured, signed_support=False) is None
    assert _suspension_vertical_load(measured, signed_support=True) == pytest.approx(.54)
    assert _suspension_vertical_load([.85, -.31], signed_support=True) is None
    assert _suspension_vertical_load([.52, float('nan')], signed_support=True) is None


def test_r79_bore_recovery_starts_immediately_before_crossing_and_sliding_requires_proof():
    from dh116.rl.routing import _rgb_send_rim_limit
    from dh116.rl.routing_mpc import Route1RimRecovery

    start, axis = np.zeros(3), np.array([0., 1., 0.])
    for rejected, force in [(True, .0), (False, .12)]:
        recovery = Route1RimRecovery()
        shift = recovery.step(start, axis, rejected=rejected, rim_n=force, supported=True, pre_entry=True)
        assert shift @ axis < 0.
    assert _rgb_send_rim_limit(True, True) == .40
    assert _rgb_send_rim_limit(True, False) == .15
    assert _rgb_send_rim_limit(False, True) == .15


def test_r79_caged_left_fingers_take_preload_without_extra_thumb_pressure():
    from dh116.rl.routing_handoff import airborne_left_hold_target

    measured = np.ones(6)
    target = measured + .010
    limit = np.full(6, 1.22)
    update = airborne_left_hold_target(target, measured, limit, palm_n=6.0, total_n=10.,
                                      digit_loads=(5., 0., 0., 0., 0.))
    np.testing.assert_array_equal(update[:2], target[:2])
    np.testing.assert_allclose(update[2:] - target[2:], .0015)


def test_r79_shallow_span_relaxes_farther_without_changing_a_settled_span():
    from dh116.rl.routing import _rgb_inline_ei_unload_step

    offset = 0.
    for _ in range(50):
        offset = _rgb_inline_ei_unload_step(offset, 3., .001, supported=True, locked=False)
    assert offset == pytest.approx(.0040)
    assert _rgb_inline_ei_unload_step(offset, 3.01, .002, supported=True, locked=False) == offset


def test_r79_resumed_retreat_does_not_reset_the_clearance_target():
    from dh116.rl.routing_mpc import Route1RimRecovery

    recovery = Route1RimRecovery()
    start, axis = np.zeros(3), np.array([0., 1., 0.])
    recovery.step(start, axis, rejected=True, rim_n=.25, supported=True, prestage=True)
    partially_retracted = start - .004*axis
    assert recovery.step(partially_retracted, axis, rejected=True, rim_n=.25, supported=False,
                         pre_entry=True, pause=True) is None
    np.testing.assert_array_equal(recovery.origin, start)
    assert recovery.attempts == 1
    assert recovery.step(start-.008*axis, axis, rejected=True, rim_n=.05, supported=True, pre_entry=True)[2] > 0.
    assert recovery.phase == 'recenter'


def test_r79_impedance_uses_the_certified_sliding_threshold():
    from types import SimpleNamespace
    from dh116.rl.routing import _rgb_impedance_feed, _rgb_send_rim_limit

    bore = SimpleNamespace(frame=np.eye(3), center_m=np.zeros(3))
    grip, tip = np.array([0., -.04, 0.]), np.zeros(3)
    default = _rgb_send_rim_limit(False, True)
    sliding = _rgb_send_rim_limit(True, True)
    assert _rgb_impedance_feed(grip, tip, bore, (1.2, 1.2), .33, False, rim_limit_n=default)[1] < 0.
    assert _rgb_impedance_feed(grip, tip, bore, (1.2, 1.2), .33, False, rim_limit_n=sliding)[1] > 0.



def test_r80_left_admittance_relieves_loaded_thumb_without_opening_opposing_fingers():
    from dh116.rl.routing_handoff import AdmittanceFingerController

    controller = AdmittanceFingerController()
    q = np.array([1.35, .98, 1.19, 1.2, 1.2, 1.2])
    limits = np.array([1.35, 1.01, 1.215, 1.215, 1.215, 1.215])
    opened = controller.power_grasp(q, q, limits, 10.2, 13.6, [3.4, 0., 0., 0., 0.])
    assert opened[1] < q[1]
    np.testing.assert_array_equal(opened[2:], q[2:])
    seated = controller.power_grasp(q, q, limits, 6.5, 10., [3.5, 0., 0., 0., 0.])
    assert np.all(seated[2:] > q[2:])
    assert np.all(seated[2:] <= limits[2:])


def test_r80_right_admittance_damps_a_load_rise_and_trims_unloaded_thumb():
    from dh116.rl.routing_handoff import AdmittanceFingerController

    q = np.array([.28, .26, .81, .026, .026, .026])
    controller = AdmittanceFingerController()
    controller.pinch(q, q, [1.1, 1.1])
    damped = controller.pinch(q, q, [1.5, 1.5])
    steady = AdmittanceFingerController().pinch(q, q, [1.26, 1.26])
    assert damped[1] < steady[1]
    response = controller.pinch(q+.018, q, [.2, 3.1])
    assert response[0] < q[0]+.018
    assert q[1]+.018 < response[1] <= q[1]+.024
    assert response[2] < q[2]+.018


def test_r80_pre_entry_holds_axial_in_clearance_zone_until_radially_aligned():
    from dh116.rl.routing_mpc import ContinuousBoreInsertion

    insert = ContinuousBoreInsertion()
    args = dict(axis=np.array([0., 1., 0.]), threaded=False, sweep_certified=True)
    step = insert.step(np.array([.006, -.014, 0.]), rim_n=0., rejected=True, **args)
    assert step[0] < 0. and step[1] == 0.
    step = insert.step(np.array([.002, -.014, 0.]), rim_n=0., rejected=False, **args)
    assert .00065 <= step[1] <= .00085
    step = insert.step(np.array([.002, -.004, 0.]), rim_n=.08, rejected=False, **args)
    assert step[1] < 0. and step[0] == 0.


def test_r80_tangent_projection_keeps_highest_progress_certified_by_fp64_bore_guard():
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing_mpc import predict_bore_motion_clear, project_bore_feed

    bore = preset_routing_boards()['one_peg_one_bore'].bores[0].bore
    axis = bore.frame[:, 1]
    inward = -bore.frame[:, 0]
    aperture = bore.inner_radius_m - .005
    offsets = np.array([aperture - .00035, -(.5*bore.axial_thickness_m + .013), 0.])
    nodes = np.asarray(bore.center_m) + np.array([offsets, offsets+[0., .024, 0.]])@bore.frame.T
    command = np.zeros(24)
    command[15:18] = .0008*axis - .0008*inward

    def certify(candidate):
        return predict_bore_motion_clear(nodes, nodes+candidate[15:18], (bore,), .005,
                                         penetration_limit_m=.00015)

    assert not certify(command)
    best = project_bore_feed(command, axis, .0006*inward, certify)
    assert best is not None and certify(best)
    assert float(best[15:18]@axis) == pytest.approx(.0006)
    assert best[15:18]@inward > 0.



def test_r80_inline_ei_sampling_defers_force_admittance_until_span_is_restored():
    from types import SimpleNamespace
    from dh116.rl.routing import SingleLaneRoutingExpert

    eligible = SingleLaneRoutingExpert.rgb_admittance_active.fget
    lane = SimpleNamespace(rgb_airborne_insertion=True, stage='airborne_stabilize',
                           rgb_requires_ei=True, rgb_ei_nm2=None, rgb_inline_ei_unload_m=.004)
    assert not eligible(lane)
    lane.rgb_ei_nm2 = .009
    assert not eligible(lane)
    lane.rgb_inline_ei_unload_m = 0.
    assert eligible(lane)
    lane.stage = 'route_peg'
    assert eligible(lane)


def test_r81_receive_corridor_uses_bounded_droop_and_tactile_probes():
    from dh116.rl.routing import _rgb_exit_receive_target, _rgb_exit_receive_probe

    tail = np.array([[0., .002, 0.], [.004, .037, -.006]])
    target = _rgb_exit_receive_target(tail)
    assert .0240 <= target[1] <= .0300
    assert -.008 <= target[2] < -.003
    assert np.all(_rgb_exit_receive_probe(0, 0.)[0] == 0)
    point, closed = _rgb_exit_receive_probe(1, .40)
    assert point[0] < 0 and point[2] < 0 and closed
    assert _rgb_exit_receive_probe(1, .1)[1] is False


def test_r81_bilateral_reacquisition_needs_recent_measured_length_and_registered_station():
    from dh116.rl.routing import _rgb_reacquired_overhang

    fresh = {'window': 306, 'span_m': .10076, 'tip_confidence': .99}
    assert _rgb_reacquired_overhang(fresh, 320, .899, 1., (.72, 1.28)) == pytest.approx(.10076)
    assert _rgb_reacquired_overhang(fresh, 320, .899, 1., (.10, 1.28)) is None
    assert _rgb_reacquired_overhang(fresh, 325, .899, 1., (.72, 1.28)) is None
    assert _rgb_reacquired_overhang(fresh, 320, .925, 1., (.72, 1.28)) is None


def test_r82_exit_handoff_keeps_registered_station_under_stereo_occlusion():
    from dh116.rl.routing import _rgb_exit_capture_station

    assert _rgb_exit_capture_station((1.682, 1.496), .0298, 8., None, .978, 1.) == pytest.approx(.978)
    assert _rgb_exit_capture_station((1.682, 1.496), .0298, 8., .998, None, 1.) == pytest.approx(.995)
    assert _rgb_exit_capture_station((1.682, 1.496), .0298, 8., None, None, 1.) is None
    for loads, axial, support in [((.14, 1.496), .0298, 8.), ((1.682, 1.496), .005, 8.),
                                  ((1.682, 1.496), .0298, 4.49)]:
        assert _rgb_exit_capture_station(loads, axial, support, None, .978, 1.) is None


def test_r82_pull_inference_requires_retained_support():
    from dh116.rl.routing import _rgb_pull_progress

    assert _rgb_pull_progress(False, .0, .028, True) == (True, .028)
    assert _rgb_pull_progress(False, .0, .028, False) == (False, .0)
    assert _rgb_pull_progress(True, .029, .025, True) == (True, .029)


def test_r83_exit_uses_registered_material_station_after_optical_lock_reacquisition():
    from dh116.rl.routing import _rgb_airborne_exit_stub

    assert _rgb_airborne_exit_stub(.090, 1., .899) == .090
    assert _rgb_airborne_exit_stub(None, 1., .899) == pytest.approx(.101)
    assert _rgb_airborne_exit_stub(None, 1., .970) == .060
    assert _rgb_airborne_exit_stub(None, 1., .730) == .200
    assert _rgb_airborne_exit_stub(None, 1., None) is None
    assert _rgb_airborne_exit_stub(None, 1., float('nan')) is None


def test_r83_threaded_exit_optical_correction_is_bounded_and_requires_crossing():
    from dh116.rl.routing import _rgb_airborne_exit_exposure

    assert _rgb_airborne_exit_exposure(.0198, .031, .012, .017, True) == pytest.approx(.027)
    assert _rgb_airborne_exit_exposure(.0198, .0299, .012, .017, True) == pytest.approx(.0259)
    assert _rgb_airborne_exit_exposure(.0198, .049, .012, .017, True) == pytest.approx(.0298)
    assert _rgb_airborne_exit_exposure(.0198, .031, .012, .017, False) is None
    assert _rgb_airborne_exit_exposure(.0179, .031, .012, .017, True) is None
    assert _rgb_airborne_exit_exposure(.0198, .031, .021, .017, True) is None
    assert _rgb_airborne_exit_exposure(.0198, .031, .012, .019, True) is None


def test_r83_threaded_high_rim_recentering_has_no_axial_rollback():
    from dh116.rl.routing import _rgb_airborne_exit_recenter

    axis = np.array([0., 1., 0.])
    grip = np.array([.012, -.060, -.012])
    step = _rgb_airborne_exit_recenter(axis, grip, .029, .65, True)
    assert step @ axis == pytest.approx(0.)
    assert step @ grip < 0.
    assert np.linalg.norm(step) <= .00060 + 1e-12
    assert _rgb_airborne_exit_recenter(axis, grip, .029, .65, False) is None
    assert _rgb_airborne_exit_recenter(axis, grip, .027, .65, True) is None
    assert _rgb_airborne_exit_recenter(axis, grip, .029, .85, True) is None


def test_r83_receive_sdf_recovery_separates_actions_and_keeps_left_wrist_fixed():
    from dh116.rl.routing import _rgb_receive_fixture_recovery

    nominal = np.full(24, .5)
    axis = np.array([0., 1., 0.])
    up = np.array([0., 0., 1.])
    for axial, expected in ((.0314, axis), (.0315, up), (.035, up)):
        slow, radial, away, seat = _rgb_receive_fixture_recovery(nominal, axis, up, axial, .004)
        for action in (slow, radial, away, seat):
            assert np.all(action[12:15] == 0.)
            assert np.all(action[18:21] == 0.)
            assert np.max(np.abs(action[6:12])) <= .06
        np.testing.assert_allclose(slow[15:18], .5 * nominal[15:18])
        assert radial[15:18] @ axis == pytest.approx(0.)
        np.testing.assert_allclose(away[15:18], .0005 / .004 * expected)
        assert np.all(seat[12:] == 0.)
        assert np.all(seat[6:9] > 0.)


def test_r83_airborne_pull_preserves_opposition_and_reseats_weak_thumb():
    from dh116.rl.routing import _rgb_exit_pull_pinch

    measured = np.array([.410, .274, .833, .90, .96, 1.14])
    previous = measured.copy()
    previous[1] += .002
    held = _rgb_exit_pull_pinch(previous, measured, (.9, 1.2))
    assert held[0] == measured[0]
    np.testing.assert_array_equal(held[3:], measured[3:])
    assert np.all(held[1:3] > measured[1:3])
    reseat = _rgb_exit_pull_pinch(previous, measured, (.10, 2.6))
    assert .260 <= reseat[0] < measured[0]
    assert reseat[1] > measured[1]
    assert reseat[2] == measured[2]
    assert np.max(np.abs(reseat - measured)) <= .0040000001


def test_r83_airborne_pull_freezes_axial_setpoint_until_grasp_is_settled():
    from dh116.rl.routing import _rgb_exit_pull_step

    assert _rgb_exit_pull_step(.0, .0, 8) == .0
    assert _rgb_exit_pull_step(.0, .0, 9) == pytest.approx(.00020)
    assert _rgb_exit_pull_step(.012, .0101, 9) == pytest.approx(.0125)
    assert _rgb_exit_pull_step(.012, .007, 9) == .012
    assert _rgb_exit_pull_step(.029, .028, 9) == pytest.approx(.0295)
    assert _rgb_exit_pull_step(.0364, .0349, 9) == pytest.approx(.0365)
    assert _rgb_exit_pull_step(.0361, .035, 9) == .0361


def test_r84_exit_weak_jaw_closes_without_moving_the_supporting_jaw():
    from dh116.rl.routing import _rgb_receive_unilateral_q

    measured = np.array([.450, .255, .850, 1.15, 1.15, 1.15])
    np.testing.assert_allclose(_rgb_receive_unilateral_q(measured, (0., .69))[:3],
                               [.440, .263, .846])
    np.testing.assert_allclose(_rgb_receive_unilateral_q(measured, (0., .30))[:3],
                               [.440, .263, .850])
    measured[0] = .400
    np.testing.assert_allclose(_rgb_receive_unilateral_q(measured, (.69, 0.))[:3],
                               [.406, .255, .860])
    measured[:3] = [.253, .300, .877]
    np.testing.assert_allclose(_rgb_receive_unilateral_q(measured, (0., .4))[:3],
                               [.250, .303, .877])
    np.testing.assert_allclose(_rgb_receive_unilateral_q(measured, (.4, 0.))[:3],
                               [.259, .300, .880])


def test_r84_receive_rotation_preserves_the_axial_exit_clearance():
    from dh116.rl.routing import _rgb_receive_rotating_pose

    axis, up = np.eye(3)[1:]
    base = np.array([0., .050, .060])
    pinch = base + np.array([.080, 0., 0.])
    target = np.array([0., .030, 0.])
    goal = Rotation.from_rotvec([0., 0., -.6]).as_matrix()
    delta, actual_rot = _rgb_receive_rotating_pose(base, pinch, np.eye(3), goal, target, np.zeros(3), axis, up)
    realized_rot = Rotation.from_rotvec([0., 0., -.014]).as_matrix()
    predicted = base + delta + realized_rot @ (pinch - base)
    assert predicted @ axis >= .034
    assert Rotation.from_matrix(actual_rot).magnitude() <= .060000001
    base[1] = pinch[1] = .030
    delta, actual_rot = _rgb_receive_rotating_pose(base, pinch, np.eye(3), goal, target, np.zeros(3), axis, up)
    assert (base + delta + realized_rot @ (pinch-base)) @ axis >= .030


def test_r84_bypass_separates_against_the_measured_normal_and_uncurls_loaded_digits():
    from dh116.rl.routing import _rgb_bypass_residual_direction, _rgb_bypass_uncurl_target

    across, forward, up = np.eye(3)
    np.testing.assert_allclose(_rgb_bypass_residual_direction([-.18, .06, -.98], across, up), up)
    np.testing.assert_allclose(_rgb_bypass_residual_direction([.18, -.06, .98], across, up), -up)
    lateral = _rgb_bypass_residual_direction([-.95, .1, .1], across, up)
    assert abs(lateral @ forward) < 1.e-9 and lateral @ across > 0.
    np.testing.assert_allclose(_rgb_bypass_residual_direction(None, across, up), np.zeros(3))
    np.testing.assert_allclose(_rgb_bypass_uncurl_target(np.full(3, 1.15), [.014, .015, .10], [False, False, False]),
                               [1.15, 1.138, 1.138])
    np.testing.assert_allclose(_rgb_bypass_uncurl_target([1.1, .654, .640], [0., 0., 0.], [False, True, True]),
                               [1.1, .650, .640])


def test_r84_registered_stub_fallback_requires_a_loaded_grasp_and_no_confirmed_release():
    from dh116.rl.routing import _rgb_registered_peg_stub

    assert _rgb_registered_peg_stub(None, 1., .899, (.397, 1.30), False) == pytest.approx(.101)
    assert _rgb_registered_peg_stub(None, 1., .899, (.34, 1.30), False) is None
    assert _rgb_registered_peg_stub(None, 1., .899, (.397, 1.30), True) is None
    assert _rgb_registered_peg_stub(.088, 1., .899, (.397, 1.30), False) == .088
    assert _rgb_registered_peg_stub(None, 1., .970, (.397, 1.30), False) == .060


def test_r84_unloaded_bypass_can_separate_from_an_existing_optical_overlap(monkeypatch):
    from dh116.rl import routing

    calls = []

    def wire_clearance(nodes, radius, meshes, poses, offsets, *, separating=False):
        calls.append(separating)
        clearances = np.full(len(offsets), -.001)
        if separating:
            clearances[np.flatnonzero(np.isclose(offsets[:, 2], .014))[0]] = .002
        return clearances

    monkeypatch.setattr(routing, '_bypass_wire_clearance', wire_clearance)
    args = (np.zeros((2, 3)), np.eye(3), .005, (), ())
    assert routing._select_bypass_offset(*args) is None
    clearance = lambda delta: .002 if delta[2] > 0. else -1.
    offset = routing._select_bypass_offset(*args, fixture_clearance=clearance, allow_separation=True)
    np.testing.assert_allclose(offset, [0., 0., .014])
    assert calls == [False, False, True]
    assert routing._select_bypass_offset(*args, fixture_clearance=lambda _: -.002,
                                         allow_separation=True) is None


def test_r84_rotating_exit_approach_does_not_walk_out_when_orientation_lags():
    from dh116.rl.routing import _rgb_receive_rotating_pose

    axis, up = np.eye(3)[1:]
    base = np.array([0., .038, .045])
    lever = np.array([.080, 0., 0.])
    target = np.array([.080, .030, .010])
    goal = Rotation.from_rotvec([0., 0., -.6]).as_matrix()
    for tick in range(100):
        measured = Rotation.from_rotvec([0., 0., -.001*tick]).as_matrix()
        pinch = base + measured @ lever
        delta, _ = _rgb_receive_rotating_pose(base, pinch, measured, goal, target, np.zeros(3), axis, up)
        base += .8*delta
        actual = base + Rotation.from_rotvec([0., 0., -.001*(tick+1)]).apply(lever)
        assert .034 <= actual @ axis <= .042


def test_r85_receive_rotation_leads_without_overdriving_the_axial_pivot():
    from dh116.rl.routing import _rgb_receive_rotating_pose

    axis, up = np.eye(3)[1:]
    base = np.array([0., .038, .045])
    lever = np.array([.080, 0., 0.])
    target = np.array([.080, .030, .010])
    goal = Rotation.from_rotvec([0., 0., -.6]).as_matrix()
    delta, rot_target = _rgb_receive_rotating_pose(
        base, base + lever, np.eye(3), goal, target, np.zeros(3), axis, up)
    assert Rotation.from_matrix(rot_target).magnitude() == pytest.approx(.060)
    # Translation may arrive before rotation. The lead on orientation must
    # not apply a 60 mrad open-loop pivot translation to the hand.
    assert 0. <= delta @ axis < .0013


def test_r85_bypass_ranks_the_combined_wire_and_fixture_clearance(monkeypatch):
    from dh116.rl import routing

    def wire_clearance(nodes, radius, meshes, poses, offsets, **kwargs):
        return np.array([.006, .004, .002] + [-.001] * (len(offsets) - 3))

    def fixture_clearance(offset):
        return .00134 if np.allclose(offset, [.064, 0., -.010]) else .0035

    monkeypatch.setattr(routing, '_bypass_wire_clearance', wire_clearance)
    offset = routing._select_bypass_offset(np.zeros((2, 3)), np.eye(3), .005, (), (),
                                           fixture_clearance=fixture_clearance)
    np.testing.assert_allclose(offset, [-.064, 0., -.010])


def test_r85_bypass_stops_on_either_contact_and_uses_hysteresis():
    from dh116.rl.routing import _rgb_bypass_contact_hold, _rgb_bypass_backoff_offsets

    assert _rgb_bypass_contact_hold(False, .35, .02)
    assert _rgb_bypass_contact_hold(False, .00, .45)
    assert _rgb_bypass_contact_hold(True, .04, .30)
    assert _rgb_bypass_contact_hold(True, .05, .29)
    assert not _rgb_bypass_contact_hold(True, .04, .29)
    axis, up = np.eye(3)[1:]
    normal = np.array([0., 0., -1.])
    offsets = _rgb_bypass_backoff_offsets(axis, up, np.array([.060, 0., -.030]), normal)
    assert offsets[0] @ up > 0.
    assert all(np.linalg.norm(step) <= .0005000001 and step @ normal <= 1.e-10
               and step @ axis <= 1.e-10 for step in offsets)


def test_r85_pull_load_hysteresis_retains_a_settled_light_bilateral_grasp():
    from dh116.rl.routing import _rgb_exit_pull_support_windows

    assert _rgb_exit_pull_support_windows(8, (.43, .69), 9.) == 9
    assert _rgb_exit_pull_support_windows(9, (.32, .52), 9.) == 10
    assert _rgb_exit_pull_support_windows(0, (.24, .52), 9.) == 1
    assert _rgb_exit_pull_support_windows(8, (.23, .52), 9.) == 8
    assert _rgb_exit_pull_support_windows(9, (.18, .75), 9.) == 10
    assert _rgb_exit_pull_support_windows(11, (.17, .75), 9.) == 10
    assert _rgb_exit_pull_support_windows(11, (.149, .75), 9.) == 0
    assert _rgb_exit_pull_support_windows(9, (.65, .75), 4.49) == 0


def test_r85_pull_load_and_weak_exit_touch_keep_the_resting_wrist_still():
    from dh116.rl.routing import _rgb_receive_unilateral_q

    q = np.array([.450, .255, .850, 1.15, 1.15, 1.15])
    np.testing.assert_allclose(_rgb_receive_unilateral_q(q, (0., .156))[:3],
                               [.445, .259, .850])
    np.testing.assert_allclose(_rgb_receive_unilateral_q(q, (.156, 0.))[:3],
                               [.450, .255, .855])
    np.testing.assert_array_equal(_rgb_receive_unilateral_q(q, (0., .14)), q)


def test_r86_receive_reseats_either_saturated_jaw_and_leads_opposition():
    from dh116.rl.routing import _rgb_receive_reseat_joint, _rgb_receive_unilateral_q

    q = np.array([.450, .255, .869, 1.15, 1.15, 1.15])
    assert _rgb_receive_reseat_joint(q, (.10, 0.)) == 1
    assert _rgb_receive_reseat_joint(q, (.10, .15)) is None
    assert _rgb_receive_reseat_joint(q, (0., .63)) is None
    assert _rgb_receive_unilateral_q(q, (0., .63), fast_opposition=True)[0] == pytest.approx(.434)
    q[:3] = [.302, .287, .865]
    assert _rgb_receive_reseat_joint(q, (0., .63)) == 2


def test_r86_bypass_light_graze_is_recovered_only_on_a_blocked_retreat():
    from dh116.rl.routing import _rgb_bypass_light_graze

    assert _rgb_bypass_light_graze('native_bore_sweep', .084, .11)
    assert not _rgb_bypass_light_graze(None, .084, .11)
    assert not _rgb_bypass_light_graze('native_bore_sweep', .02, .11)
    assert not _rgb_bypass_light_graze('native_bore_sweep', .084, .31)


def test_r86_send_fixture_escape_has_no_forward_motion_or_wrist_rotation():
    from dh116.rl.routing import _rgb_send_fixture_withdrawals

    axis = np.array([0., 1., 0.])
    normal = [0., -.001, 0.]
    nominal = np.full(24, .5)
    for action in _rgb_send_fixture_withdrawals(nominal, axis, normal, .004):
        assert action[15:18] @ axis < 0.
        assert action[15:18] @ normal > 0.
        assert action[12:15] @ axis <= 0.
        assert np.all(action[18:] == 0.)
        assert np.max(np.abs(action[6:12])) <= .06
    assert _rgb_send_fixture_withdrawals(nominal, axis, [0., .001, 0.], .004) == ()


def test_r86_pull_calms_joint_budget_and_moves_out_only_when_fixture_normal_allows():
    from dh116.rl.routing import _rgb_pull_fixture_candidates

    axis = np.array([0., 1., 0.])
    nominal = np.full(24, .5)
    calm, axial = _rgb_pull_fixture_candidates(nominal, axis, [0., .001, 0.], .004)
    assert np.max(np.abs(calm[6:12])) <= .06
    assert 0. < axial[15:18] @ axis <= .1
    np.testing.assert_allclose(axial[12:15], axial[15:18])
    assert np.all(axial[6:12] == 0.) and np.all(axial[18:] == 0.)
    assert len(_rgb_pull_fixture_candidates(nominal, axis, [0., -.001, 0.], .004)) == 1
    nominal[15:18] *= -1.
    _, axial = _rgb_pull_fixture_candidates(nominal, axis, [0., .001, 0.], .004)
    assert axial[15:18] @ axis == pytest.approx(.00025 / .004)
    np.testing.assert_allclose(axial[12:15], axial[15:18])


def test_r87_receive_reseats_index_before_walking_off_the_cut_tip():
    from dh116.rl.routing import _rgb_receive_reseat_joint

    measured = np.array([.365, .270, .720])
    assert _rgb_receive_reseat_joint(measured, (0., .083)) == 2
    measured[:2] = [.430, .260]
    assert _rgb_receive_reseat_joint(measured, (0., .060), index_only_windows=13) is None
    assert _rgb_receive_reseat_joint(measured, (0., .060), index_only_windows=14) == 2
    assert _rgb_receive_reseat_joint(measured, (.050, .060), index_only_windows=14) is None


def test_r87_receive_index_reseat_waits_for_tactile_unload():
    from dh116.rl.routing import _rgb_receive_reseat_unloaded

    assert not _rgb_receive_reseat_unloaded(2, .622, .144, 14)
    assert not _rgb_receive_reseat_unloaded(2, .636, .029, 14)
    assert _rgb_receive_reseat_unloaded(2, .630, .029, 14)
    assert _rgb_receive_reseat_unloaded(2, .635, .031, 15)
    assert not _rgb_receive_reseat_unloaded(1, .186, .0, 14)


@pytest.mark.parametrize('mode', ['stationary', 'reseat_unload'])
def test_r87_receive_sdf_tries_fastest_static_jaw_step_first(mode):
    from dh116.rl.routing import _rgb_receive_fixture_recovery

    nominal = np.full(24, .53)
    axis = np.array([0., 1., 0.])
    up = np.array([0., 0., 1.])
    seats = _rgb_receive_fixture_recovery(nominal, axis, up, .031, .004, receive_mode=mode)
    assert [np.max(np.abs(seat[6:9])) for seat in seats] == [.12, .09, .06, .04]
    for seat in seats:
        np.testing.assert_allclose(seat[:6], nominal[:6])
        assert not np.any(seat[9:])


def test_r88_pre_release_pauses_at_rim_pulse_and_requires_certification_to_advance():
    from dh116.rl.routing import DT_CTRL, _rgb_pre_release_time, _rgb_pre_release_pause_exposure

    armed = _rgb_pre_release_time(0., .265, False, causal_airborne=True)
    assert 0. < armed < DT_CTRL
    assert _rgb_pre_release_pause_exposure(0., .030, .835, False) is None
    assert _rgb_pre_release_pause_exposure(armed, .030, .835, False) == .030
    assert _rgb_pre_release_pause_exposure(armed, .030, .835, True) is None
    assert _rgb_pre_release_pause_exposure(armed, .030, .90, False) is None
    assert _rgb_pre_release_pause_exposure(armed, None, .835, False) is None
    assert _rgb_pre_release_time(armed, .835, True, causal_airborne=True) == armed
    assert _rgb_pre_release_time(armed, .226, False, causal_airborne=True) == armed
    assert _rgb_pre_release_time(armed, .226, True, causal_airborne=True) == pytest.approx(armed + DT_CTRL)


def test_r88_replanned_bypass_requires_a_backoff_with_no_hand_load():
    from dh116.rl.routing import _rgb_unloaded_bypass_backoff

    contacts = dict(right_thumb_n=.01, right_index_n=.01, right_digit_loads_n=(.01, .01, .02),
                    right_palm_n=0.)
    assert _rgb_unloaded_bypass_backoff(0., contacts, -.001)
    assert not _rgb_unloaded_bypass_backoff(None, contacts, -.001)
    assert not _rgb_unloaded_bypass_backoff(0., contacts, .0001)
    assert not _rgb_unloaded_bypass_backoff(0., dict(contacts, right_index_n=.04), -.001)
    assert not _rgb_unloaded_bypass_backoff(0., dict(contacts, right_palm_n=.02), -.001)
    assert not _rgb_unloaded_bypass_backoff(0., dict(contacts, right_digit_loads_n=(0., 0., .06)), -.001)


@pytest.mark.parametrize(('joint', 'measured'), [(1, [.450, .130, .720]), (2, [.430, .260, .720])])
def test_r89_receive_unilateral_counters_hold_through_weak_contact(joint, measured):
    from dh116.rl.routing import _rgb_receive_reseat_joint, _rgb_receive_unilateral_windows

    counts = (0, 0)
    loads = [0., 0.]
    for i in range(14):
        loads[joint - 1] = .048 if i % 2 else .065
        counts = _rgb_receive_unilateral_windows(counts, loads, True, False)
        assert counts[joint - 1] == i + 1
        assert counts[2 - joint] == 0
    assert _rgb_receive_reseat_joint(
        measured, loads, thumb_only_windows=counts[0], index_only_windows=counts[1]) == joint
    assert _rgb_receive_reseat_joint(
        measured, loads, thumb_only_windows=13, index_only_windows=13) is None
    assert _rgb_receive_unilateral_windows(counts, (.041, .042), True, False) == counts
    assert _rgb_receive_unilateral_windows(counts, (.0, .014), True, False)[joint - 1] == 13
    for bilateral, seam, reseating in [((.08, .08), True, False), (loads, False, False), (loads, True, True)]:
        assert _rgb_receive_unilateral_windows(counts, bilateral, seam, reseating) == (0, 0)


def test_r89_receive_thumb_reseat_waits_for_tactile_unload():
    from dh116.rl.routing import _rgb_receive_reseat_unloaded

    assert not _rgb_receive_reseat_unloaded(1, .090, .086, 14)
    assert not _rgb_receive_reseat_unloaded(1, .096, .029, 14)
    assert _rgb_receive_reseat_unloaded(1, .095, .029, 14)
    assert _rgb_receive_reseat_unloaded(1, .096, .031, 15)


def test_r89_receive_post_reseat_closes_both_jaws_inside_the_calibrated_envelope():
    from dh116.rl.routing import _rgb_receive_close_target

    np.testing.assert_allclose(_rgb_receive_close_target(0)[1:3], [.255, .804])
    np.testing.assert_allclose(_rgb_receive_close_target(1)[1:3], [.285, .855])
    np.testing.assert_allclose(_rgb_receive_close_target(4)[1:3], [.285, .855])


def test_r90_tactile_microstep_ceiling_requires_supported_airborne_pull():
    from dh116.rl.routing import _rgb_tactile_microstep_limits

    assert _rgb_tactile_microstep_limits('thread_pull', True, (.15, 1.), 4.5) == (3., .00050)
    assert _rgb_tactile_microstep_limits('thread_pull', True, (.149, 1.), 4.5) == (.90, .00050)
    assert _rgb_tactile_microstep_limits('thread_pull', True, (1., 1.), 4.49) == (.90, .00050)
    assert _rgb_tactile_microstep_limits('thread_pull', False, (1., 1.), 5.) == (.90, .00050)
    assert _rgb_tactile_microstep_limits('thread_receive', True, (1., 1.), 5.) == (.15, .00023)


def test_r90_bypass_uncurls_idle_fingers_only_before_unloaded_retreat():
    from dh116.rl.routing import _rgb_bypass_idle_finger_target

    assert _rgb_bypass_idle_finger_target(True, None, True, .015) == .18
    assert _rgb_bypass_idle_finger_target(True, None, True, .0149) is None
    assert _rgb_bypass_idle_finger_target(True, 0., True, .20) is None
    assert _rgb_bypass_idle_finger_target(True, None, False, .20) is None
    assert _rgb_bypass_idle_finger_target(False, None, True, .20) is None


def test_r98_airborne_pull_preserves_pd_preload_and_relieves_overload():
    from dh116.rl.routing import _rgb_exit_pull_pinch

    measured = np.array([.380, .270, .830, .90, .96, 1.14])
    previous = measured.copy()
    previous[1:3] += .012
    # Active pull maintains >=1.35 N preload without dropping to +0.005.
    pull_hold = _rgb_exit_pull_pinch(previous, measured, (2.45, 2.55))
    np.testing.assert_allclose(pull_hold[1:3], previous[1:3])
    pull_boost = _rgb_exit_pull_pinch(previous, measured, (1.05, 1.25))
    np.testing.assert_allclose(pull_boost[1:3], previous[1:3] + .002)
    # Static hold deadband [0.85, 2.60] N holds preload without ratcheting.
    static_hold = _rgb_exit_pull_pinch(previous, measured, (1.05, 1.25), holding=True)
    np.testing.assert_allclose(static_hold[1:3], previous[1:3])
    static_boost = _rgb_exit_pull_pinch(previous, measured, (0.60, 0.70), holding=True)
    np.testing.assert_allclose(static_boost[1:3], previous[1:3] + .0015)
    static_relief = _rgb_exit_pull_pinch(previous, measured, (2.80, 2.90), holding=True)
    np.testing.assert_allclose(static_relief[1:3], previous[1:3] - .0015)


def test_r101_pull_setpoint_uses_wrist_lag_with_a_separate_pinch_endpoint():
    from dh116.rl.routing import _rgb_exit_pull_step

    assert _rgb_exit_pull_step(.025, .022, 12, wrist_extension=.024) == pytest.approx(.0255)
    assert _rgb_exit_pull_step(.025, .024, 12, wrist_extension=.020) == .025
    assert _rgb_exit_pull_step(.035, .035, 12, wrist_extension=.035) == .035


def test_r101_unloaded_bypass_uses_lateral_component_of_residual_normal():
    from dh116.rl.routing import _rgb_bypass_residual_direction, _rgb_bypass_idle_finger_target

    across, up = np.eye(3)[[0, 2]]
    normal = [-.810, -.099, -.578]
    escape = _rgb_bypass_residual_direction(normal, across, up)
    assert escape @ across > .7 and escape @ up > .45
    assert _rgb_bypass_idle_finger_target(True, None, True, .10, latched=False) == .18
    assert _rgb_bypass_idle_finger_target(True, None, True, .00, latched=True) == .18
    assert _rgb_bypass_idle_finger_target(True, None, False, .00, latched=True) is None


def test_r101_peg_seating_preserves_a_weak_jaw_and_its_supporting_span():
    from dh116.rl.routing import _rgb_peg_loaded_poses

    measured = np.zeros((2, 3))
    target = np.array([[.05, 0., 0.], [.07, 0., -.04]])
    capped = _rgb_peg_loaded_poses(measured, target, (.34, 1.81), seating=True)
    assert np.linalg.norm(capped - measured, axis=1).max() <= .00035000001
    np.testing.assert_array_equal(_rgb_peg_loaded_poses(measured, target, (.73, 1.81), seating=True), target)


def test_r101_unplanned_recovery_enters_clearance_without_rotating_or_dragging_held_wire():
    from dh116.rl.routing import _rgb_recovery_departure

    start, axis = np.zeros(3), np.array([0., 1., 0.])
    pose = np.array([.01, 0., .02])
    target, ready = _rgb_recovery_departure(start, pose, axis, (.052, 0.))
    np.testing.assert_array_equal(target, pose)
    assert not ready
    target, ready = _rgb_recovery_departure(start, pose, axis, (0., 0.))
    assert not ready
    assert target[0] > pose[0] and target[2] > pose[2] and target @ axis < 0.
    assert np.linalg.norm(target - pose) <= .002000001
    _, ready = _rgb_recovery_departure(start, [.045, -.030, .030], axis, (0., 0.))
    assert ready


def test_r101b_hold_keeps_supported_endpoint_through_pinch_compliance():
    from dh116.rl.routing import _rgb_pull_endpoint_ready

    assert _rgb_pull_endpoint_ready(.03301, .035, False)
    assert _rgb_pull_endpoint_ready(.03152, .0365, True)
    assert not _rgb_pull_endpoint_ready(.03152, .0365, False)
    assert not _rgb_pull_endpoint_ready(.03152, .03299, True)
    assert not _rgb_pull_endpoint_ready(.02999, .0365, True)


def test_r101b_bypass_deep_opening_requires_only_a_light_index_graze():
    from dh116.rl.routing import _rgb_index_release_only

    assert _rgb_index_release_only((0., .096), 0.)
    assert _rgb_index_release_only((0., 0.), .01)
    assert not _rgb_index_release_only((.052, .096), 0.)
    assert not _rgb_index_release_only((0., .25), 0.)
    assert not _rgb_index_release_only((0., .096), .06)


def test_r102_recovery_departure_continues_through_light_index_graze():
    from dh116.rl.routing import _rgb_recovery_departure

    origin, axis = np.array([.2, 0., .4]), np.array([0., 1., 0.])
    measured = origin.copy()
    for loads in [(0., 0.), (0., .184)] * 4:
        target, _ = _rgb_recovery_departure(origin, measured, axis, loads)
        assert target @ axis < measured @ axis
        assert np.linalg.norm(target - measured) <= .002000001
        measured = target
    for loads in ((.05, 0.), (0., .45), (.08, .18)):
        target, departed = _rgb_recovery_departure(origin, measured, axis, loads)
        np.testing.assert_array_equal(target, measured)
        assert not departed


def test_r102_pull_weak_thumb_reseats_without_opening_supporting_index():
    from dh116.rl.routing import _rgb_exit_pull_pinch, _rgb_exit_pull_trim

    measured = np.array([.249, .270, .85, 1.15, 1.15, 1.15])
    previous = measured.copy()
    previous[1] += .018
    recovered = _rgb_exit_pull_pinch(previous, measured, (0., 1.36))
    assert .235 <= recovered[0] < measured[0]
    assert measured[1] + .018 < recovered[1] <= measured[1] + .022
    assert recovered[2] == measured[2]
    for loads in ((.15, 1.36), (0., .39)):
        target = _rgb_exit_pull_pinch(previous, measured, loads)
        assert target[0] == measured[0] and target[1] <= measured[1] + .018
    axis, jaw = np.array([0., 1., 0.]), np.array([1., .3, 0.])
    trim = np.zeros(3)
    for _ in range(24):
        advanced = _rgb_exit_pull_trim(trim, jaw, axis)
        assert np.linalg.norm(advanced - trim) <= .000250000001
        assert advanced @ axis == pytest.approx(0.)
        trim = advanced
    assert np.linalg.norm(trim) == pytest.approx(.005)


def test_r102_bypass_backoff_latches_certified_axial_position_without_chasing_old_target():
    from dh116.rl.routing import _rgb_bypass_release_limit, _rgb_bypass_release_pose

    axis = np.array([0., 1., 0.])
    limit = _rgb_bypass_release_limit(None, -.061, -.0005)
    assert limit == pytest.approx(-.0615)
    nominal = np.array([.1, -.059, .35])
    np.testing.assert_allclose(_rgb_bypass_release_pose(nominal, axis, limit), [.1, -.0615, .35])
    assert _rgb_bypass_release_limit(limit, -.062, -.0005) == pytest.approx(-.0625)
    assert _rgb_bypass_release_limit(limit, -.061, 0.) == pytest.approx(limit)
    past_limit = np.array([.1, -.068, .35])
    np.testing.assert_array_equal(_rgb_bypass_release_pose(past_limit, axis, limit), past_limit)


def test_r102b_fixture_separation_can_uncurl_without_surrendering_wrist_progress():
    from dh116.rl.routing import _rgb_bypass_separation_actions

    nominal = np.full(24, .8)
    nominal[7:12] = [-.2, .3, -.25, -.1, -.05]
    offset = np.array([.0002, -.0004, .0002])
    opening, move_only = _rgb_bypass_separation_actions(nominal, offset, .004)
    np.testing.assert_allclose(opening[6:12], [.06, -.06, 0., -.06, -.06, -.05])
    for action in (opening, move_only):
        np.testing.assert_allclose(action[:6], nominal[:6])
        np.testing.assert_allclose(action[15:18], offset / .004)
        assert not np.any(action[12:15]) and not np.any(action[18:])
    assert not np.any(move_only[6:12])


def test_r103_bypass_lifts_then_moves_radially_before_axial_backoff():
    from dh116.rl.routing import _rgb_bypass_backoff_offsets, _rgb_bypass_backoff_open_target

    across, axis, up = np.eye(3)
    offsets = _rgb_bypass_backoff_offsets(axis, up, across + .5 * axis, None)
    np.testing.assert_allclose(offsets, .00050 * np.stack((up, across, -axis)))
    normal = -up - .2 * across
    offsets = _rgb_bypass_backoff_offsets(axis, up, across, normal)
    np.testing.assert_allclose(offsets[0], .00050 * up)
    assert all(step @ normal <= 1.e-10 for step in offsets)
    measured = np.array([.56, .2, .55, 1.1, .10, .53])
    np.testing.assert_allclose(_rgb_bypass_backoff_open_target(measured, blocked=True)[2:],
                               [.12, .18, .10, .18])


def test_r103_recovery_requires_bore_protection_for_near_segment_or_tactile_rim():
    from dh116.rl.routing import _rgb_recovery_near_bore

    center = np.zeros(3)
    crossing = np.array([[.001, -.04, 0.], [.001, .04, 0.]])
    assert _rgb_recovery_near_bore(crossing, center, 0.)
    far = crossing + [.06, 0., 0.]
    assert not _rgb_recovery_near_bore(far, center, .249)
    assert _rgb_recovery_near_bore(far, center, .25)


def test_r103_recovery_retracts_on_contact_without_closing_or_moving_left_anchor():
    from dh116.rl.routing import _rgb_recovery_braked, _rgb_recovery_protected_actions

    axis, up = np.eye(3)[1:]
    nominal = np.full(24, .8)
    nominal[8] = -.7
    assert _rgb_recovery_braked((0., 14.327), 6.436, 0.)
    assert _rgb_recovery_braked((0., 2.5), 0., 0.)
    assert _rgb_recovery_braked((0., .10), .45, 0.)
    assert not _rgb_recovery_braked((0., 0.), .58, 0.)
    assert _rgb_recovery_braked((0., .50), 0., .0075)
    assert not _rgb_recovery_braked((.10, .12), .08, .0075)
    assert not _rgb_recovery_braked((.2, 2.49), .449, .0074)
    for action in _rgb_recovery_protected_actions(nominal, axis, up, .004, braking=True, retreat=True):
        assert np.linalg.norm(action[15:18]) * .004 <= .000250001
        assert action[15:18] @ axis <= 0.
        assert 0. <= action[6] <= .36 and np.all(action[7:12] <= 0.)
        assert not np.any(action[12:15]) and not np.any(action[18:])
    (hold,) = _rgb_recovery_protected_actions(nominal, axis, up, .004, braking=True, retreat=False)
    assert not np.any(hold[12:])
    (approach,) = _rgb_recovery_protected_actions(nominal, axis, up, .004, braking=False, retreat=False)
    assert np.linalg.norm(approach[15:18]) * .004 <= .000500001
    assert np.max(np.abs(approach[21:24])) <= .36
    assert max(approach[6:12]) <= .12


def test_r104_pull_pauses_on_weak_bilateral_load_and_avoids_premature_thumb_sweep():
    from dh116.rl.routing import _rgb_exit_pull_pinch, _rgb_exit_pull_step

    # Weak bilateral load (<0.35 N) pauses axial advance without yanking backward.
    assert _rgb_exit_pull_step(.015, .015, 20, wrist_extension=.015, bilateral_load_n=.25) == .015
    assert _rgb_exit_pull_step(.015, .015, 20, wrist_extension=.015, bilateral_load_n=.40) == pytest.approx(.0155)
    # Weak symmetric jaws (.20, .31) must not rotate thumb opposition off wire,
    # and flex stays bounded by DH116 non-crossing ceiling (.303, .885).
    measured = np.array([.380, .303, .885, .90, .96, 1.14])
    res = _rgb_exit_pull_pinch(measured, measured, (.20, .31))
    assert res[0] == measured[0]
    assert res[1] <= .303 and res[2] <= .885


def test_r114_stage_b_optimal_pinch_and_fast_unloaded_wrap_transit():
    from types import SimpleNamespace
    from dh116.rl.routing import SingleLaneRoutingExpert, _rgb_tactile_lift_step
    from dh116.rl.routing_handoff import AdmittanceFingerController, PowerEntry

    verified = np.array([.397, .034, .713, .026, .026, .026])
    lane = SimpleNamespace(
        rgb_carry_started_s=0.,
        rgb_right_admittance=AdmittanceFingerController(),
        rgb_verified_carry=verified.copy(),
        right_pinch_close_rad=verified.copy(),
        cmd_q=np.zeros((2, 6)),
    )
    pads = {'active_q_rad': verified.copy()}
    # Optimal 1.35 N band relieves >2.15 N overforce while staying tightly anchored to verified carry.
    SingleLaneRoutingExpert._route1_hold_for_handoff(
        lane, .25, {'right_thumb_n': 2.30, 'right_index_n': 2.25}, pads,
    )
    assert lane.cmd_q[1, 0] == verified[0]
    assert np.all(lane.cmd_q[1, 1:3] < verified[1:3])
    assert np.all(lane.cmd_q[1, 1:3] >= verified[1:3] - np.array([.004, .006]) - 1.e-9)
    assert not lane.rgb_grip_motion_inhibit
    # Below 0.30 N inhibits left wrap motion.
    SingleLaneRoutingExpert._route1_hold_for_handoff(
        lane, .30, {'right_thumb_n': .25, 'right_index_n': 1.25}, pads,
    )
    assert lane.rgb_grip_motion_inhibit

    # Fast standby moves y & z simultaneously once outboard at step_m=0.007.
    entry = PowerEntry()
    step = entry.standby_step(np.array([.80, -.10, .42]), np.array([.68, -.03, .39]), .80, step_m=.007)
    np.testing.assert_allclose(step, [.80, -.093, .413])

    # Unloaded fingers closing through air (digits=0, palm=0.10 N) get 0.055 rad lead,
    # tightening immediately to 0.024 rad once any digit loads.
    measured = np.array([.82, .70, .20, .20, .20, .20])
    requested = np.array([1.22, .96, 1.20, 1.20, 1.20, 1.20])
    fast = entry.limit_wrap_preload(requested, measured, .10, opposing=False, palm=.10, loaded_digits=0)
    np.testing.assert_allclose(fast[1:], measured[1:] + .055)
    slow = entry.limit_wrap_preload(requested, measured, .20, opposing=False, palm=.10, loaded_digits=1)
    np.testing.assert_allclose(slow[1:], measured[1:] + .024)

    # Faster Route-1 tactile lift honours max_speed_m_s=0.088 under bilateral load.
    r_fast, _ = _rgb_tactile_lift_step(0., 1.2, .05, (1.2, 1.2), max_speed_m_s=.088)
    assert r_fast > .0014


def test_r115_per_digit_wrap_ceiling_relieves_loaded_index_while_closing_unloaded_digits_without_chatter():
    from dh116.rl.routing_handoff import PowerEntry

    entry = PowerEntry()
    target = np.array([1.24, .96, 1.32, 1.32, 1.32, 1.32])
    measured = np.array([1.03, .75, 1.08, .76, .77, .78])
    overloaded = entry.limit_wrap_preload(
        target, measured, 16.49, opposing=False, palm=8.49, digit_loads=(0., 8., 0., 0., 0.))
    expected = measured.copy()
    expected[2] -= .008
    np.testing.assert_allclose(overloaded, expected)

    command = overloaded
    for _ in range(4):
        previous = command
        command = entry.limit_wrap_preload(
            target, command, .15, opposing=False, palm=.10, digit_loads=(0., .05, 0., 0., 0.))
        assert entry.wrap_preload_ceiling is not None
        np.testing.assert_allclose(command - previous, [.018, .014, .014, .014, .014, .014])
        assert entry.wrap_motion_limited(.10, .15)

    previous = command
    command = entry.limit_wrap_preload(
        target, command, .45, opposing=False, palm=.10, digit_loads=(0., .35, 0., 0., 0.))
    assert command[2] - previous[2] == pytest.approx(.002)
    assert command[1] - previous[1] == pytest.approx(.014)


def test_r116_empty_handoff_outboard_certifies_two_leg_hand_bounds_escape():
    from dh116.env.routing import PegSpec
    from dh116.rl.routing_handoff import (
        EMPTY_HANDOFF_RISE_M, empty_handoff_outboard, empty_handoff_waypoint,
        handoff_clearance, peg_handoff_clearance,
    )

    wrist = np.array([.680, .135, .505])
    moving = np.array([[[.548, .163, .504], [.552, .167, .508]]])
    receiving = np.array([[[.573, .179, .480], [.600, .220, .540]]])
    right_points, left_points = moving.reshape(-1, 3), receiving.reshape(-1, 3)
    pegs = (PegSpec('peg_0', (.550, .125, .578), radius_m=.016, half_length_m=.070),)
    axis = (1., 0., 0.)
    workspace = dict(table_z=.30, front_x=.28, pegs=pegs, peg_axis=axis)

    shift = np.array([.075, .025, 0.])
    assert not handoff_clearance(right_points, left_points, shift,
                                 hand_bounds=(moving, receiving), **workspace)

    goal = empty_handoff_outboard(wrist, wrist, right_points, pegs, axis=axis,
                                 other_points=left_points, table_z=.30, front_x=.28,
                                 hand_bounds=(moving, receiving))
    assert goal is not None
    np.testing.assert_allclose(goal - wrist, shift)
    advance = empty_handoff_waypoint(wrist, goal) - wrist
    assert handoff_clearance(right_points, left_points, advance,
                             hand_bounds=(moving, receiving), **workspace)
    assert handoff_clearance(right_points + advance, left_points, shift - advance,
                             hand_bounds=(moving + advance, receiving), **workspace)
    lift = np.array([0., 0., EMPTY_HANDOFF_RISE_M])
    assert peg_handoff_clearance(right_points + shift, lift, pegs, axis=axis).min() >= .045


def test_r118_terminal_lock_tolerates_sparse_stationary_stereo_and_trims_the_thumb():
    from dh116.rl.routing import _rgb_terminal_lift_pinch
    from dh116.rl.routing_handoff import TerminalRegraspLock

    anchor = np.array([.80, .04, .65])
    point = np.array([.76, .17, .49])
    tangent = np.array([0., .01, -.02])
    lock = TerminalRegraspLock()
    for timestamp in (0., 1. / 60.):
        lock.observe(timestamp, anchor, point, tangent)
    assert lock.target(1. / 60., anchor) is None
    lock.observe(1.45, anchor, point, tangent)
    target = lock.target(1.45, anchor)
    assert target is not None
    np.testing.assert_allclose(target[0], point)
    np.testing.assert_allclose(target[1], tangent / np.linalg.norm(tangent))

    moving = TerminalRegraspLock()
    moving.observe(0., anchor, point, tangent)
    moving.observe(1. / 60., anchor, point, tangent)
    drifted_anchor = anchor + [.006, 0., 0.]
    moving.observe(1.45, drifted_anchor, point, tangent)
    assert moving.target(1.45, drifted_anchor) is None

    q = np.array([.42, .27, .84, 1.15, 1.15, 1.15])
    loads = [.18, 2.2]
    target_q = _rgb_terminal_lift_pinch(q, q, q, loads)
    assert target_q[0] == pytest.approx(q[0] - .0035 * (1. - loads[0] / .45))
    assert target_q[1] == pytest.approx(q[1] + .0018)
    assert target_q[2] == pytest.approx(q[2])


def test_r119_whole_wire_lift_supports_faster_slew_without_breaking_default_cap():
    from dh116.rl.routing import _rgb_whole_lift_pose

    position = np.zeros((2, 3))
    rotation = np.repeat(np.eye(3)[None], 2, axis=0)
    target_position = np.array([[.18, .24, .0], [.0, .24, .18]])
    target_rotation = Rotation.from_rotvec([[.6, .0, .8], [.0, .6, .8]]).as_matrix()

    moved, rotated = _rgb_whole_lift_pose(
        position, rotation, target_position, target_rotation, ready=True,
    )
    np.testing.assert_allclose(np.linalg.norm(moved - position, axis=1), .00090)
    np.testing.assert_allclose(Rotation.from_matrix(rotated).magnitude(), .006)

    moved, rotated = _rgb_whole_lift_pose(
        position, rotation, target_position, target_rotation, ready=True,
        max_step_m=.0018, max_rot_rad=.012,
    )
    np.testing.assert_allclose(np.linalg.norm(moved - position, axis=1), .0018)
    np.testing.assert_allclose(Rotation.from_matrix(rotated).magnitude(), .012)


def test_r120_lockstep_empty_lift_accepts_static_hand_clearance_with_peg_lift_clearance():
    from dh116.env.routing import PegSpec
    from dh116.rl.routing_handoff import handoff_clearance, peg_handoff_clearance

    moving = np.array([[[.70, .11, .45], [.74, .15, .47]]])
    receiving = np.array([[[.70, .11, .49], [.74, .15, .52]]])
    right, left = moving.reshape(-1, 3), receiving.reshape(-1, 3)
    lift = np.array([0., 0., .085])
    axis = (1., 0., 0.)
    pegs = (PegSpec('peg_0', (.49, .13, .53), radius_m=.016, half_length_m=.070),)
    workspace = dict(table_z=.30, front_x=.28, hand_bounds=(moving, receiving))

    assert peg_handoff_clearance(right, lift, pegs, axis=axis).min() >= .040
    assert not handoff_clearance(right, left, lift, pegs=pegs, peg_axis=axis,
                                 peg_margin_m=.040, **workspace)
    assert handoff_clearance(right, left, np.zeros(3), pegs=pegs, peg_axis=axis,
                             peg_margin_m=.040, **workspace)

    from dh116.rl.routing import _rgb_lockstep_handoff_clear

    assert _rgb_lockstep_handoff_clear(right, left, lift, pegs, axis, **workspace)
    near_peg = (PegSpec('peg_0', (.67, .13, .53), radius_m=.016, half_length_m=.070),)
    assert not _rgb_lockstep_handoff_clear(right, left, lift, near_peg, axis, **workspace)


def test_r121_terminal_lock_accepts_255s_stationary_span_and_expires_before_601s():
    from dh116.rl.routing_handoff import TerminalRegraspLock

    lock = TerminalRegraspLock()
    anchor = np.array([.80, .04, .65])
    point = np.array([.76, .17, .49])
    tangent = np.array([0., .01, -.02])
    for timestamp in (0., 2.30, 2.55):
        lock.observe(timestamp, anchor, point, tangent)

    valid = lock.target(2.55 + 5.90, anchor)
    assert valid is not None
    np.testing.assert_allclose(valid[0], point)
    np.testing.assert_allclose(valid[1], tangent / np.linalg.norm(tangent))
    assert lock.target(2.55 + 6.01, anchor) is None


def test_r122_tabletop_ei_arch_straightening_helper_or_reserve():
    from types import SimpleNamespace

    from dh116.rl.routing import SingleLaneRoutingExpert

    rotation = np.stack((np.eye(3), np.eye(3)))
    requested = np.array([[.55, .0, .70], [.55, .45, .70]])
    pads = {side: dict(base_pos=position, base_rot=orientation)
            for side, position, orientation in zip(('left', 'right'), requested, rotation, strict=True)}
    for stage, mode, slip, load, reserve in (
        ('whole_wire_lift', 'tabletop', .0049, 2.0, .002),
        ('whole_wire_lift', 'tabletop', .0750, .50, .002),
        ('whole_wire_lift', 'tabletop', .0750, .49, .032),
        ('route_peg', 'tabletop', .0049, 2.0, .012),
        ('whole_wire_lift', 'airborne', .0049, 2.0, .012),
    ):
        lane = SimpleNamespace(
            stage=stage, start_mode=mode, rgb_route1=True, cmd_rot=rotation, cmd_pos=requested.copy(),
            ledger=SimpleNamespace(left_station_m=.5, right_station_m=.9, current_left_anchor_slip_m=slip),
            pegs_by_id={'peg_0': None}, soft_wire_lift_m=0., material_span_by_stage={},
            board_spec=SimpleNamespace(name='one_peg_one_bore'),
        )
        SingleLaneRoutingExpert._limit_material_span(
            lane, pads, np.zeros((2, 3)), np.zeros((81, 3)), contacts={'left_total_n': load},
        )
        assert np.linalg.norm(lane.cmd_pos[1] - lane.cmd_pos[0]) == pytest.approx(.4 - reserve)



def test_r123_terminal_lift_pinch_trims_thumb_on_light_index_contact():
    from dh116.rl.routing import _rgb_terminal_lift_pinch

    q = np.array([.40, .24, .81, .18, .18, .18])
    adjusted = _rgb_terminal_lift_pinch(q, q, q, (0., .30))
    assert adjusted[0] == pytest.approx(q[0] - .0035)
    assert adjusted[1] == pytest.approx(q[1] + .0018)
    assert _rgb_terminal_lift_pinch(q, q, q, (0., .19))[0] == q[0]


def test_r124_tabletop_left_wrist_levels_about_the_moving_contact():
    from dh116.rl.routing import _rgb_tabletop_left_lift_pose

    origin = np.array([.72, -.03, .52])
    start_rot = Rotation.from_euler('x', -.35).as_matrix()
    level_rot = np.eye(3)
    local_contact = np.array([.06, -.03, .04])
    goal_contact = np.array([.68, .01, .71])
    start_contact = origin + start_rot @ local_contact

    for progress in (0., .5, 1.):
        position, rotation = _rgb_tabletop_left_lift_pose(
            origin, start_rot, local_contact, goal_contact, level_rot, progress,
        )
        np.testing.assert_allclose(
            position + rotation @ local_contact,
            start_contact + progress * (goal_contact - start_contact),
        )
        assert Rotation.from_matrix(rotation.T @ level_rot).magnitude() == pytest.approx(.35 * (1. - progress))


def test_r124_temporal_ei_is_enabled_for_route1_control_without_changing_probe_only():
    from types import SimpleNamespace

    from dh116.rl.routing import _routing_ei_probe

    args = SimpleNamespace(wire_length_m=1., wire_radius_m=.005, nodes=81)
    for start_mode in ('tabletop', 'airborne'):
        expert = SimpleNamespace(table_top_z=.30, rgb_route1=True, start_mode=start_mode, rgb_ei_probe_only=False)
        probe = _routing_ei_probe(expert, args, np.zeros(3))
        assert probe.inline_temporal
        assert probe.settle_windows == (81 if start_mode == 'tabletop' else 125)
        expert.rgb_ei_probe_only = True
        assert not _routing_ei_probe(expert, args, np.zeros(3)).inline_temporal


@pytest.fixture
def tabletop_ei_expert():
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert

    board = preset_routing_boards()['one_peg_one_bore']
    anchors = np.array([[.68, -.03, .71, 1., 0., 0., 0.],
                        [.68, .385, .71, 1., 0., 0., 0.]])
    lane = SingleLaneRoutingExpert(
        0, board, {'subgoals': []}, start_mode='tabletop', wire_length_m=1.,
        wire_radius_m=.005, anchor_poses_wxyz=anchors,
        initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
    )
    lane.rgb_route1 = True
    pads = {name: {'base_pos': anchors[i, :3], 'base_rot': np.eye(3)}
            for i, name in enumerate(('left', 'right'))}
    lane._enter('whole_wire_lift', 0., pads)
    return lane


def test_r130_tabletop_ei_shares_inward_budget_between_unload_and_taut_backoff(tabletop_ei_expert):
    from dh116.rl.routing import RGB_TABLETOP_EI_RELAX_STEP_M, RGB_TABLETOP_EI_RELAX_LIMIT_M

    lane = tabletop_ei_expert
    lane.rgb_tabletop_ei_base_loads = (4., 2.)
    lane.rgb_tabletop_ei_baseline_frozen = True
    lane.rgb_tabletop_ei_pull_m = .003
    inward_budget = .014
    assert RGB_TABLETOP_EI_RELAX_LIMIT_M == inward_budget
    lane.rgb_tabletop_ei_unbuckled_pull_m = lane.rgb_tabletop_ei_pull_m
    step_m = RGB_TABLETOP_EI_RELAX_STEP_M
    lane.rgb_tabletop_ei_unload_m = inward_budget - 1.5 * step_m
    contacts = dict(left_total_n=12.1, left_palm_n=9.1, right_thumb_n=.5, right_index_n=.6)
    step = lane._rgb_tabletop_ei_pull_step
    assert step(contacts, midspan_sag_m=.004, sag_m=.003, dwell_age_s=1.25) == pytest.approx(-step_m)
    assert lane.rgb_tabletop_ei_taut
    contacts.update(left_total_n=4., left_palm_n=2.)
    assert step(contacts, midspan_sag_m=.004, sag_m=.003, dwell_age_s=1.25) == pytest.approx(-.5 * step_m)
    lane.rgb_tabletop_ei_pull_m += .004
    assert step(contacts, midspan_sag_m=.004, sag_m=.003, dwell_age_s=1.25) == 0.
    assert lane.rgb_tabletop_ei_backoff_m + lane.rgb_tabletop_ei_unload_m == pytest.approx(inward_budget)


def test_r124_lockstep_handoff_allows_a_low_finger_to_rise_but_keeps_clearance():
    from dh116.env.routing import PegSpec
    from dh116.rl.routing import _rgb_lockstep_handoff_clear

    moving = np.array([[[.70, .11, .301], [.74, .15, .34]]])
    receiving = moving + np.array([.0, .0, .05])
    right, left = moving.reshape(-1, 3), receiving.reshape(-1, 3)
    peg = PegSpec('peg_0', (.49, .13, .53), radius_m=.016, half_length_m=.070)
    lift = np.array([0., 0., .085])
    axis = (1., 0., 0.)
    workspace = dict(table_z=.30, front_x=.28, hand_bounds=(moving, receiving))
    assert _rgb_lockstep_handoff_clear(right, left, lift, (peg,), axis, **workspace)
    assert not _rgb_lockstep_handoff_clear(right, left, lift * .01, (peg,), axis, **workspace)
    assert not _rgb_lockstep_handoff_clear(right, left, lift, (peg,), axis, **(workspace | {'front_x': .698}))
    unsafe_bounds = (moving, receiving - np.array([0., 0., .005]))
    assert not _rgb_lockstep_handoff_clear(
        right, left, lift, (peg,), axis, **(workspace | {'hand_bounds': unsafe_bounds}),
    )


def test_tabletop_lift_weak_thumb_cannot_outrun_measured_flexion():
    from dh116.rl.routing import _rgb_terminal_lift_pinch

    previous = np.array([.260, .305, .82, .18, .18, .18])
    measured = previous.copy()
    measured[1:3] = [.276, .822]
    result = _rgb_terminal_lift_pinch(previous, previous, measured, (.10, 1.20), whole_lift=True)
    assert result[1] == pytest.approx(measured[1] + .022)
    assert result[2] == pytest.approx(previous[2])


def test_r125_empty_right_uses_longer_outboard_when_the_shortest_lift_is_under_margin():
    from dh116.env.routing import PegSpec
    from dh116.rl.routing_handoff import EMPTY_HANDOFF_RISE_M, empty_handoff_outboard, peg_handoff_clearance

    wrist = np.array([.669, .135, .505])
    right = np.array([[[.554, .135, .505], [.557, .135, .510]]])
    left = np.array([[[.554, -.06, .505], [.557, -.055, .510]]])
    points = right.reshape(-1, 3)
    pegs = (PegSpec('peg_0', (.550, .135, .560), radius_m=.016, half_length_m=.070),)
    lift = np.array([0., 0., EMPTY_HANDOFF_RISE_M])
    assert peg_handoff_clearance(points + [.105, 0., 0.], lift, pegs).min() < .045
    goal = empty_handoff_outboard(
        wrist, wrist, points, pegs, axis=(1., 0., 0.), other_points=left.reshape(-1, 3),
        front_x=.28, hand_bounds=(right, left),
    )
    assert goal[0] - wrist[0] == pytest.approx(.125)
    assert peg_handoff_clearance(points + goal - wrist, lift, pegs).min() >= .045


def test_r125_rejected_lift_pauses_and_only_certified_rigid_escape_moves_both_wrists():
    from types import SimpleNamespace

    from dh116.rl.routing import DT_CTRL, SingleLaneRoutingExpert, _rgb_whole_lift_guard_action

    lane = SimpleNamespace(
        rgb_whole_lift_blocked=False, rgb_whole_lift_motion_s=.30,
        rgb_whole_lift_escape_m=np.zeros(3), rgb_tabletop_ei_pose=None,
    )
    nominal = np.linspace(-.40, .40, 24)
    wrists = np.array([[.67, -.03, .68], [.64, .38, .68]])
    step_scale = .004
    blocker = dict(normal_xyz=[0., .0001, .0002])
    seen = []

    def certify(candidate):
        seen.append(candidate.copy())
        return None if candidate[13] > 0. else 'native_fixture_sdf'

    command, rejected, offset = _rgb_whole_lift_guard_action(
        lane, np.zeros(24), nominal, 'native_fixture_sdf', blocker, step_scale, certify,
    )
    assert rejected is None
    assert len(seen) == 1
    assert np.linalg.norm(seen[0][12:15]) == pytest.approx(.0015 / step_scale)
    assert lane.rgb_whole_lift_blocked
    assert SingleLaneRoutingExpert._advance_rgb_whole_lift_motion(lane) == .30
    np.testing.assert_allclose(offset, .0015 * np.array([0., 1., 2.]) / np.sqrt(5.))
    np.testing.assert_allclose(lane.rgb_whole_lift_escape_m, offset)
    shifted = wrists + command[12:18].reshape(2, 3) * step_scale
    np.testing.assert_allclose(shifted[1] - shifted[0], wrists[1] - wrists[0])
    np.testing.assert_allclose(command[:12], np.minimum(nominal[:12], 0.))
    assert not command[18:].any()

    command, rejected, offset = _rgb_whole_lift_guard_action(
        lane, nominal, nominal, None, None, step_scale, certify,
    )
    assert rejected is None and offset is None
    np.testing.assert_array_equal(command, nominal)
    assert not lane.rgb_whole_lift_blocked
    assert SingleLaneRoutingExpert._advance_rgb_whole_lift_motion(lane) == pytest.approx(.30 + DT_CTRL)

    lane.rgb_whole_lift_escape_m[:] = [.0445, 0., 0.]
    command, rejected, offset = _rgb_whole_lift_guard_action(
        lane, np.zeros(24), nominal, 'left_native_fixture_sdf', dict(normal_xyz=[1., 0., 0.]), step_scale, lambda _: None,
    )
    np.testing.assert_allclose(offset, [.0005, 0., 0.], atol=1.e-12)
    assert np.linalg.norm(lane.rgb_whole_lift_escape_m) == pytest.approx(.045)


def test_r126_tabletop_lift_matches_arc_and_caps_polluted_left_station():
    from types import SimpleNamespace

    from dh116.rl.routing import SingleLaneRoutingExpert, _rgb_tabletop_lift_pockets

    left, right = np.array([.68, -.03, .71]), np.array([.68, .385, .71])
    for registered, pickup, expected_left, expected_chord in (
        (.450, .450, .485, .436),
        (.475, .475, .485, .436),
        (.689, .491, .506, .415),
    ):
        eff_left, target_left, target_right = _rgb_tabletop_lift_pockets(left, right, registered, .924, pickup)
        assert eff_left == pytest.approx(expected_left)
        assert np.linalg.norm(target_right - target_left) == pytest.approx(expected_chord)
        np.testing.assert_allclose((target_left + target_right) / 2., (left + right) / 2.)

    lane = SimpleNamespace(
        stage='whole_wire_lift', start_mode='tabletop', rgb_route1=True,
        cmd_pos=np.stack((target_left, target_right)), cmd_rot=np.stack((np.eye(3), np.eye(3))),
        ledger=SimpleNamespace(left_station_m=.689, right_station_m=.924, current_left_anchor_slip_m=0.),
        pegs_by_id={'peg_0': None}, soft_wire_lift_m=0., material_span_by_stage={},
        board_spec=SimpleNamespace(name='one_peg_one_bore'),
    )
    pads = {side: dict(base_pos=pos, base_rot=np.eye(3))
            for side, pos in zip(('left', 'right'), lane.cmd_pos, strict=True)}
    SingleLaneRoutingExpert._limit_material_span(
        lane, pads, np.zeros((2, 3)), np.zeros((81, 3)),
        contacts={'left_total_n': 4.}, left_station_override=eff_left,
        tabletop_lift_span_m=float(np.linalg.norm(target_right - target_left)),
    )
    assert np.linalg.norm(lane.cmd_pos[1] - lane.cmd_pos[0]) == pytest.approx(expected_chord)
    assert lane.ledger.left_station_m == .689
    # Exercise the default limiter with an oversized chord; it does not
    # lengthen the already-relaxed 415 mm suspension pose.
    lane.cmd_pos[1, 1] += .050
    SingleLaneRoutingExpert._limit_material_span(
        lane, pads, np.zeros((2, 3)), np.zeros((81, 3)),
        contacts={'left_total_n': 4.}, left_station_override=eff_left,
    )
    assert np.linalg.norm(lane.cmd_pos[1] - lane.cmd_pos[0]) == pytest.approx(.416)

    # The calibrated tabletop EI pose retains its geometric floor and final lift bias.
    lane.ledger.right_station_m = .906
    lane.cmd_pos[1, 1] += .010
    SingleLaneRoutingExpert._limit_material_span(
        lane, pads, np.zeros((2, 3)), np.zeros((81, 3)),
        contacts={'left_total_n': 4.}, left_station_override=eff_left,
        tabletop_lift_span_m=.416,
    )
    assert np.linalg.norm(lane.cmd_pos[1] - lane.cmd_pos[0]) == pytest.approx(.416)


@pytest.mark.parametrize(
    'baseline,total,palm',
    [((13.2, 4.5), 13.8, 5.), ((11., 6.8), 11.2, 7.4),
     ((10.5, 4.5), 12.31, 5.), ((10.5, 4.5), 11., 5.71)],
    ids=['absolute-total', 'absolute-palm', 'relative-total', 'relative-palm'],
)
def test_r132_taut_backoff_catches_relative_and_absolute_loads_after_settling(
    tabletop_ei_expert, baseline, total, palm,
):
    from dh116.rl.routing import RGB_TABLETOP_EI_RELAX_STEP_M

    lane = tabletop_ei_expert
    lane.rgb_tabletop_ei_base_loads = baseline
    lane.rgb_tabletop_ei_baseline_frozen = True
    contacts = dict(left_total_n=total, left_palm_n=palm, right_thumb_n=.6, right_index_n=.8)
    geometry = dict(midspan_sag_m=.005, sag_m=.003, dwell_age_s=1.25)
    if total < 13.8 and palm < 7.4:
        lane.rgb_tabletop_ei_pull_m = .002
        lane.rgb_tabletop_ei_base_right_n = 1.4
        contacts['right_index_n'] += 1.0
        for _ in range(3):
            assert lane._rgb_tabletop_ei_pull_step(contacts, **(geometry | {'sag_m': .005})) == 0.
            assert not lane.rgb_tabletop_ei_taut
    assert lane._rgb_tabletop_ei_pull_step(contacts, **geometry) == pytest.approx(-RGB_TABLETOP_EI_RELAX_STEP_M)
    assert lane.rgb_tabletop_ei_taut
    assert lane.rgb_tabletop_ei_base_loads == baseline


def test_r126_lift_tries_a_half_step_along_the_full_3d_fixture_normal():
    from types import SimpleNamespace

    from dh116.rl.routing import _rgb_whole_lift_guard_action

    lane = SimpleNamespace(
        rgb_whole_lift_escape_m=np.zeros(3), rgb_whole_lift_blocked=False, rgb_tabletop_ei_pose=None,
    )
    nominal = np.zeros(24)
    normal = np.array([-.7, .4, -.5])
    expected = .00075 * normal / np.linalg.norm(normal)
    step_scale = .004
    attempts = []

    def certify(candidate):
        movement = candidate[15:18] * step_scale
        attempts.append(movement.copy())
        return None if np.allclose(movement, expected) else 'native_fixture_sdf'

    action, rejected, offset = _rgb_whole_lift_guard_action(
        lane, nominal, nominal, 'native_fixture_sdf', {'normal_xyz': normal}, step_scale, certify,
    )
    assert rejected is None
    np.testing.assert_allclose(attempts[0], expected * 2.)
    np.testing.assert_allclose(offset, expected)
    np.testing.assert_allclose(action[12:15], action[15:18])
    assert not action[18:].any()


def test_r128_terminal_depart_is_lateral_and_in_the_mount_workspace():
    from dh116.rl.routing import _rgb_terminal_departure

    origin = np.array([.68, .16, .51])
    target = origin + [.085, .015, .11]
    anchor = np.array([.55, .09, .50])
    orientation = Rotation.from_euler('z', .14).as_matrix()
    departure = _rgb_terminal_departure(target, origin, .02, anchor, orientation, mount_limit=.20)
    assert departure[1] >= target[1]
    assert np.abs(orientation.T @ (departure - anchor)).max() <= .19 + 1.e-10
    np.testing.assert_allclose(_rgb_terminal_departure(target, origin, .02, origin, np.eye(3)), [.765, .46, .62])


def test_r128_terminal_lock_requires_a_measured_complete_tail():
    from types import SimpleNamespace

    from dh116.rl.routing import _rgb_tabletop_left_station, _rgb_tabletop_terminal_observe
    from dh116.rl.routing_handoff import TerminalRegraspLock

    anchor = np.array([.6, .1, .71])
    points = np.stack([anchor + [0., 0., -.5546*i/40] for i in range(41)])
    fit = SimpleNamespace(nodes_m=points, observed_mask=np.ones(41, dtype=bool))
    raw = SimpleNamespace(tip_m=points[-1], tip_source='measured', valid=True, fov_clipped=False)
    lane = SimpleNamespace(
        wire_length_m=1., rgb_terminal_lock=TerminalRegraspLock(),
        terminal_airborne_pinch=None, rgb_terminal_best_arc_m=0.,
        rgb_terminal_last_tip=None, rgb_terminal_tip_evidence={},
    )
    left_station = _rgb_tabletop_left_station(.51, .261)
    assert left_station == pytest.approx(.455)
    assert _rgb_tabletop_left_station(.6, .52) == pytest.approx(.545)
    assert _rgb_tabletop_left_station(None, .261) is None
    fit.nodes_m = np.stack([anchor + [0., 0., -.380*i/40] for i in range(41)])
    raw.tip_m = fit.nodes_m[-1]
    assert not _rgb_tabletop_terminal_observe(lane, fit, raw, 0, left_station, anchor, .925, 2.05, 2.05)
    assert lane.rgb_terminal_lock.locked is None
    fit.nodes_m, raw.tip_m = points, points[-1]
    raw.tip_source = 'predicted'
    assert not _rgb_tabletop_terminal_observe(lane, fit, raw, 0, left_station, anchor, .925, 2.2, 2.2)
    raw.tip_source = 'measured'
    fit.observed_mask[-4:] = False
    assert not _rgb_tabletop_terminal_observe(lane, fit, raw, 0, left_station, anchor, .925, 2.25, 2.25)
    fit.observed_mask[-4:] = True
    for age in (1.25, 1.30, 1.35, 1.40):
        assert _rgb_tabletop_terminal_observe(lane, fit, raw, 0, left_station, anchor, .925, age, age+2.)
    assert lane.rgb_terminal_lock.locked is None
    _rgb_tabletop_terminal_observe(lane, fit, raw, 0, left_station, anchor, .925, 1.65, 3.65)
    assert lane.rgb_terminal_lock.locked is not None


def test_r128_ei_pinpoint_uses_tabletop_calibration_only_for_terminal_air_pinch():
    from dh116.rl.routing import (
        LEFT_POWER_POCKET_LOCAL_M, RGB_TABLETOP_EI_LEFT_LOCAL_M,
        RGB_TABLETOP_EI_RIGHT_LOCAL_M, RIGHT_PINCH_POCKET_LOCAL_M, _rgb_mechanical_ei_anchors,
    )

    wrists = np.array([[.6, 0., .72], [.58, .44, .71]])
    rotations = np.stack([np.eye(3), Rotation.from_euler('z', .4).as_matrix()])
    tabletop = _rgb_mechanical_ei_anchors(wrists, rotations, tabletop_terminal=True)
    airborne = _rgb_mechanical_ei_anchors(wrists, rotations, tabletop_terminal=False)
    np.testing.assert_allclose(tabletop[0], wrists[0] + rotations[0] @ RGB_TABLETOP_EI_LEFT_LOCAL_M)
    np.testing.assert_allclose(tabletop[1], wrists[1] + rotations[1] @ RGB_TABLETOP_EI_RIGHT_LOCAL_M)
    np.testing.assert_allclose(airborne[0], wrists[0] + rotations[0] @ LEFT_POWER_POCKET_LOCAL_M)
    np.testing.assert_allclose(airborne[1], wrists[1] + rotations[1] @ RIGHT_PINCH_POCKET_LOCAL_M)


def test_r128_ei_gently_unloads_a_shallow_span_only_after_stable_bilateral_dwell(tabletop_ei_expert):
    from dh116.rl.routing import RGB_TABLETOP_EI_RELAX_STEP_M, RGB_TABLETOP_EI_RELAX_LIMIT_M

    lane = tabletop_ei_expert
    contacts = dict(left_total_n=4., left_palm_n=2., right_thumb_n=.5, right_index_n=.6)
    step = lane._rgb_tabletop_ei_pull_step
    shallow = dict(midspan_sag_m=.0025, sag_m=.001)
    assert step(contacts, **shallow, dwell_age_s=.74) == 0.
    contacts['right_thumb_n'] = .1
    assert step(contacts, **shallow, dwell_age_s=.75) == 0.
    contacts['right_thumb_n'] = .5
    assert step(contacts, **shallow, dwell_age_s=.75) == -RGB_TABLETOP_EI_RELAX_STEP_M
    settled = dict(midspan_sag_m=.002, sag_m=.005)
    assert step(contacts, **settled, dwell_age_s=.75) == 0.
    budget = RGB_TABLETOP_EI_RELAX_LIMIT_M
    count = int(np.ceil(budget / RGB_TABLETOP_EI_RELAX_STEP_M))
    strokes = [step(contacts, **shallow, dwell_age_s=.75) for _ in range(count)]
    assert max(strokes) <= 0.
    assert min(strokes) == pytest.approx(-RGB_TABLETOP_EI_RELAX_STEP_M)
    assert lane.rgb_tabletop_ei_unload_m == pytest.approx(budget)
    assert step(contacts, **shallow, dwell_age_s=.75) == 0.


def test_r129_tabletop_latch_keeps_the_best_visible_tail_and_freezes_at_ingress():
    from types import SimpleNamespace

    from dh116.rl.routing import _rgb_tabletop_terminal_observe
    from dh116.rl.routing_handoff import TerminalRegraspLock

    anchor = np.array([.6, .1, .71])
    lane = SimpleNamespace(
        wire_length_m=1., rgb_terminal_lock=TerminalRegraspLock(), terminal_airborne_pinch=None,
        rgb_terminal_best_arc_m=0., rgb_terminal_last_tip=None, rgb_terminal_tip_evidence={},
    )

    def observe(length, now):
        points = anchor + np.linspace(0., -length, 41)[:, None] * [0., 0., 1.]
        fit = SimpleNamespace(nodes_m=points, observed_mask=np.ones(len(points), dtype=bool))
        wire = SimpleNamespace(tip_m=points[-1], tip_source='measured', valid=True, fov_clipped=False)
        return _rgb_tabletop_terminal_observe(lane, fit, wire, 0, .50, anchor, .9125, now, now)

    for now in (2.05, 2.10, 2.15):
        assert observe(.50, now)
    target = lane.rgb_terminal_lock.locked
    assert target is not None
    assert lane.rgb_terminal_best_arc_m == pytest.approx(.50)
    assert not observe(.47, 2.20)
    assert lane.rgb_terminal_lock.locked is target
    lane.terminal_airborne_pinch = True
    assert not observe(.52, 2.70)
    assert lane.rgb_terminal_lock.locked is target
    assert lane.rgb_terminal_best_arc_m == pytest.approx(.50)


def test_r129_whole_lift_support_distinguishes_startup_dip_and_lost_contact():
    from dh116.rl.routing import _rgb_whole_lift_pinch_supported

    assert _rgb_whole_lift_pinch_supported((.12, 1.058), motion_s=0.)
    assert not _rgb_whole_lift_pinch_supported((.10, 1.058), motion_s=0.)
    assert _rgb_whole_lift_pinch_supported((.10, 1.058), motion_s=.3)
    assert not _rgb_whole_lift_pinch_supported((.079, 1.058), motion_s=.3)
    assert not _rgb_whole_lift_pinch_supported((.12, .32), motion_s=.3)
    assert not _rgb_whole_lift_pinch_supported((.12, 6.51), motion_s=0.)
    assert _rgb_whole_lift_pinch_supported((.12, 8.50), motion_s=.3)
    assert not _rgb_whole_lift_pinch_supported((.12, 8.51), motion_s=.3)


def test_r131_terminal_and_early_lift_trim_to_the_vertical_opposition_floor():
    from dh116.rl.routing import _rgb_terminal_lift_pinch

    q = np.array([.262, .301, .812, .18, .18, .18])
    for lifting in (False, True):
        result = _rgb_terminal_lift_pinch(q, q, q, (0., .76), whole_lift=lifting)
        assert result[0] == pytest.approx(.260)
        assert result[1] == pytest.approx(.3028)
        assert result[2] == pytest.approx(.812684)


def test_r130_tabletop_lift_target_matches_the_bounded_natural_span():
    from dh116.rl.routing import _rgb_tabletop_lift_pockets, _rgb_tabletop_left_station

    left, right = np.array([.68, -.03, .71]), np.array([.68, .385, .71])
    for station, pickup, right_station, left_used, span in (
        (.58, .50, .900, .515, .408),
        (.58, .48, .917, .495, .419),
        (.47, .50, .948, .485, .444),
    ):
        used, first, second = _rgb_tabletop_lift_pockets(left, right, station, right_station, pickup)
        assert used == pytest.approx(left_used)
        assert np.linalg.norm(second - first) == pytest.approx(span)
    assert _rgb_tabletop_left_station(.58, .50) == pytest.approx(.535)


def test_r132_ei_freezes_the_settled_grip_baseline_before_wrist_motion(tabletop_ei_expert):
    from dh116.rl.routing import (
        RGB_TABLETOP_EI_DEEP_ARCH_STEP_M, RGB_TABLETOP_EI_RELAX_STEP_M, RGB_TABLETOP_EI_TAUT_BACKOFF_M,
    )

    lane = tabletop_ei_expert
    contacts = dict(left_total_n=8., left_palm_n=4.5, right_thumb_n=.60, right_index_n=.8)
    step = lane._rgb_tabletop_ei_pull_step
    step_m = RGB_TABLETOP_EI_RELAX_STEP_M
    arch = dict(midspan_sag_m=-.020, sag_m=-.025)
    assert step(contacts, **arch, dwell_age_s=.74) == 0.
    contacts.update(left_total_n=11.19, left_palm_n=5.31)
    assert step(contacts, **arch, dwell_age_s=1.10, left_grip_moving=True) == 0.
    assert lane.rgb_tabletop_ei_base_loads == (11.19, 5.31)
    assert step(contacts, **arch, dwell_age_s=1.20, left_grip_moving=True) == RGB_TABLETOP_EI_DEEP_ARCH_STEP_M
    assert lane.rgb_tabletop_ei_unload_m == 0.
    assert not lane.rgb_tabletop_ei_unbuckled
    assert lane.rgb_tabletop_ei_baseline_frozen
    contacts.update(left_total_n=12.5, left_palm_n=6.)
    arch['dwell_age_s'] = 1.25
    assert step(contacts, **arch) == RGB_TABLETOP_EI_DEEP_ARCH_STEP_M
    assert lane.rgb_tabletop_ei_base_loads == (11.19, 5.31)

    shallow = dict(midspan_sag_m=.002, sag_m=.001, dwell_age_s=1.25)
    contacts['left_total_n'] = 14.20
    assert step(contacts, **shallow) == pytest.approx(-step_m)
    assert lane.rgb_tabletop_ei_taut
    contacts['left_total_n'] = 5.
    backoff_limit = RGB_TABLETOP_EI_TAUT_BACKOFF_M
    for _ in range(int(np.ceil(backoff_limit / step_m)) + 2):
        step(contacts, **shallow)
    assert not lane.rgb_tabletop_ei_taut
    assert backoff_limit <= lane.rgb_tabletop_ei_backoff_m < backoff_limit + step_m
    assert lane.rgb_tabletop_ei_unload_m > 0.
    assert lane.rgb_tabletop_ei_base_loads == (11.19, 5.31)
