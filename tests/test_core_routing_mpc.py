import numpy as np
import torch

from dh116.env.routing import preset_routing_boards


class _AnalyticPrediction:
    """Candidate-dependent predictions with controlled disagreement and contact risk."""

    def __init__(self, spread=0.0, danger=0.0):
        self.calls = 0
        self.spread = spread
        self.danger = danger

    def forward_candidates(self, state, action):
        self.calls += 1
        n, v = len(action), state["nodes_xyz"].shape[1]
        future = state["nodes_xyz"].expand(n, v, 3).clone()
        future[..., 0] -= 0.02 * action[:, 15, None]
        positions = future[:, None, None].repeat(1, 4, 10, 1, 1)
        positions[:, 0] += self.spread
        positions[:, 1] -= self.spread
        tangents = torch.zeros_like(positions)
        tangents[..., 1] = 1
        zeros = action.new_zeros((n, 4, 10))
        failure_logits = action.new_full((n, 4, 10, 5), self.danger - 8.)
        return {
            'positions': positions, 'tangents': tangents, 'anchor_drift': zeros, 'exposure': zeros,
            'topology_logits': action.new_zeros((n, 4, 10, 5)), 'failure_logits': failure_logits,
        }


def _state():
    from dh116.rl.routing_mpc import fixture_tensor

    board = preset_routing_boards()['one_peg_one_bore']
    fixtures = torch.from_numpy(fixture_tensor(board))[None]
    nodes = torch.zeros((1, 41, 3))
    nodes[..., 0] = fixtures[0, 4, 0] + 0.006
    nodes[..., 1] = torch.linspace(-0.6, 0.4, 41)
    nodes[..., 2] = fixtures[0, 4, 2]
    return {'nodes_xyz': nodes, 'fixtures': fixtures, 'material': torch.tensor([[0.005, 0.25, 0.009, 0., 0.055]])}


def test_mpc_scores_a_single_batch_and_respects_24d_contract():
    from dh116.rl.routing_mpc import RoutingMPC

    model = _AnalyticPrediction()
    nominal = np.zeros(24)
    nominal[1] = 0.205
    choice = RoutingMPC(model, latency_limit_ms=1000).choose(
        _state(), nominal, bore_index=0, guard=lambda action, future: None,
    )
    assert model.calls == 1
    assert choice.candidates == 32 and choice.applied
    changed = np.flatnonzero(choice.action != nominal)
    assert changed.size and np.isin(changed, [15, 16, 17]).all()
    assert np.linalg.norm(choice.action[15:18] - nominal[15:18]) <= 0.12 + 1e-6
    assert choice.elapsed_ms >= choice.inference_ms > 0.0


def test_mpc_falls_back_on_geometry_calibrated_risk_and_uncertainty():
    from dh116.rl.routing_mpc import RoutingMPC

    data = _state()
    nominal = np.zeros(24)
    for model, guard, reason in (
        (_AnalyticPrediction(), lambda *args: 'native_sdf', 'native_sdf'),
        (_AnalyticPrediction(spread=0.05), lambda *args: None, 'uncertainty'),
        (_AnalyticPrediction(danger=20), lambda *args: None, 'failure_risk'),
    ):
        choice = RoutingMPC(model, latency_limit_ms=1000).choose(data, nominal, bore_index=0, guard=guard)
        assert choice.reason == reason and not choice.applied
        np.testing.assert_array_equal(choice.action, nominal)


def test_mpc_late_command_is_discarded(monkeypatch):
    import dh116.rl.routing_mpc as mpc

    counter = iter(np.arange(30) * 0.010)
    monkeypatch.setattr(mpc, 'perf_counter', lambda: next(counter))
    nominal = np.zeros(24)
    choice = mpc.RoutingMPC(_AnalyticPrediction(), latency_limit_ms=16.7).choose(
        _state(), nominal, bore_index=0, guard=lambda *args: None,
    )
    assert choice.reason == 'deadline' and not choice.applied
    np.testing.assert_array_equal(choice.action, nominal)


def test_fixture_packet_and_measured_normal_layout():
    from dh116.rl.routing_mpc import fixture_tensor, pack_contact_normals

    spec = preset_routing_boards()['up15_single_bore']
    packet = fixture_tensor(spec)
    assert packet.shape == (6, 13) and packet.dtype == np.float32
    assert packet[:, 6].tolist() == [0, -1, -1, -1, 2, -1]
    np.testing.assert_allclose(packet[4, 3:6], spec.bores[0].bore.frame[:, 1], atol=1e-7)
    normals = pack_contact_normals({'left.thumb': [1, 0, 0], 'right.palm': [0, 1, 0]})
    assert normals.shape == (2, 6, 3)
    np.testing.assert_array_equal(normals[0, 0], [1, 0, 0])
    np.testing.assert_array_equal(normals[1, 5], [0, 1, 0])
    np.testing.assert_array_equal(normals[1, 0], [0, 0, 0])


def test_exact_bore_recheck_rejects_thread_predicted_in_solid_ring():
    from dh116.rl.routing_mpc import predict_bore_motion_clear

    bore = preset_routing_boards()['horizontal_single_bore'].bores[0].bore
    center = np.asarray(bore.center_m)
    nodes = center + np.linspace(-0.15, 0.08, 41)[:, None] * bore.frame[:, 1]
    assert predict_bore_motion_clear(nodes, nodes, (bore,), 0.005)
    shift = 0.006 * bore.frame[:, 0]
    assert not predict_bore_motion_clear(nodes, nodes + shift, (bore,), 0.005)
    members = np.stack((nodes + shift, nodes - shift))
    assert predict_bore_motion_clear(nodes, members.mean(0), (bore,), 0.005)
    assert not predict_bore_motion_clear(nodes, members, (bore,), 0.005)


def test_saturated_action_stays_bore_radial_on_an_inclined_fixture():
    from dh116.rl.routing_mpc import RoutingMPC, fixture_tensor

    board = preset_routing_boards()['up30_single_bore']
    state = _state()
    state['fixtures'] = torch.from_numpy(fixture_tensor(board))[None]
    axis = state['fixtures'][0, 4, 3:6]
    nominal = np.zeros(24)
    nominal[16] = 1.0

    class VerifyCandidates(_AnalyticPrediction):
        def forward_candidates(self, features, actions):
            residual = actions[:, 15:18] - actions[0, 15:18]
            assert torch.max(torch.abs(residual @ axis)) < 2e-7
            assert torch.all(torch.abs(actions) <= 1.0)
            return super().forward_candidates(features, actions)

    RoutingMPC(VerifyCandidates(), latency_limit_ms=1000).choose(
        state, nominal, bore_index=0, guard=lambda action, predicted: None,
    )


def test_residual_contact_gate_requires_stable_dual_grip_and_support_mode():
    from dh116.rl.routing_mpc import routing_contact_stable

    load = np.array([2., 0.2, 0.2, 0.])
    assert routing_contact_stable(load, load)
    assert not routing_contact_stable(None, load)
    assert not routing_contact_stable(load, np.array([2., 0.07, 0.2, 0.]))
    assert not routing_contact_stable(load, np.array([3.01, 0.2, 0.2, 0.]))
    assert not routing_contact_stable(load, np.array([2., 0.2, 0.2, 0.01]))
    supported = np.array([2., 0.2, 0.2, 0.01])
    assert routing_contact_stable(supported, supported)


def test_known_release_only_risk_is_not_scored_during_contacted_send():
    from dh116.rl.routing_mpc import RoutingMPC

    class ReleaseRisk(_AnalyticPrediction):
        def forward_candidates(self, model_state, action):
            result = super().forward_candidates(model_state, action)
            result['failure_logits'][..., 0] = 20.0
            return result

    controller = RoutingMPC(ReleaseRisk(), latency_limit_ms=1000)
    nominal = np.zeros(24)
    at_release = controller.choose(_state(), nominal, bore_index=0, guard=lambda *args: None)
    assert at_release.reason == 'failure_risk'
    sending = controller.choose(
        _state(), nominal, bore_index=0, guard=lambda *args: None,
        failure_context=(False, False, False, True, False),
    )
    assert sending.applied and sending.risk < 0.01


def test_learning_evaluation_requires_checked_natural_native_exit(tmp_path):
    import json

    from scripts.evaluate_routing import read_evaluation_attempt

    (tmp_path / "native").mkdir()
    (tmp_path / "process_exit.json").write_text(json.dumps({"returncode": -11}))
    (tmp_path / "native" / "result.json").write_text(
        json.dumps({"acquisition": {"total_episodes": 2, "success_count": 2}})
    )
    row = read_evaluation_attempt(tmp_path)
    assert row["status"] == "process_failed"
    assert row["verified_episodes"] == row["strict_successes"] == 0
    assert row["process_returncode"] == -11


def test_learning_eval_rejects_reused_unseen_board_despite_new_sim_seed():
    import pytest

    from scripts.evaluate_routing import _validate

    base = dict(board="horizontal_single_bore", micro_seed=12, micro_fixtures=1)
    with pytest.raises(ValueError, match="pose also occurs in training"):
        _validate(dict(policies={"expert": None}, cases=[
            dict(base, id="train", seed=14, split="train"),
            dict(base, id="heldout", seed=15, split="unseen_board"),
        ]))


def test_skill_gates_preserve_release_threshold_and_require_live_airborne_send():
    from types import SimpleNamespace

    from dh116.rl.routing import _skill_contact_gate

    expert = SimpleNamespace(done=False, peak_bore_conservative_upper_m=0., start_mode="airborne",
                             send_staged=False, feed_insertion_m=0.0)
    held = dict(left_total_n=0.5, right_thumb_n=0.2, right_index_n=0.2, right_other_n=0.)
    assert not _skill_contact_gate("thread_send", expert, held)
    expert.feed_insertion_m = .001
    assert _skill_contact_gate("thread_send", expert, held)
    assert not _skill_contact_gate("thread_bypass", expert, dict(held, right_thumb_n=0.,
                                                               right_index_n=0., right_other_n=.015))
    assert _skill_contact_gate("thread_bypass", expert, dict(held, right_thumb_n=0.,
                                                           right_index_n=0., right_other_n=.014))
    expert.peak_bore_conservative_upper_m = .000151
    assert not _skill_contact_gate("thread_send", expert, held)


def test_spatial_guard_certifies_shared_wire_once_and_still_checks_left_pose(monkeypatch):
    from functools import partial
    from dh116.rl import routing_mpc
    from dh116.rl.routing import _verify_spatial_routing_action

    guard = object.__new__(routing_mpc.NativeRightWristGuard)
    guard.centers = np.zeros((1, 3))
    guard.radii = np.zeros(1)
    guard.fixture_names = guard.fixtures = ()
    guard.bores = tuple(slot.bore for slot in preset_routing_boards()['horizontal_single_bore'].bores)
    guard.table_top_m, guard.wire_radius_m = 0.3, 0.005
    spec = guard.bores[0]
    center = np.asarray(spec.center_m)
    nodes = center + np.linspace(-0.15, 0.08, 41)[:, None] * spec.frame[:, 1]
    nominal = np.zeros(24)
    kwargs = dict(
        nominal=nominal, nodes=nodes, q=np.ones((2, 6)),
        pos=np.array([[0.5, 0., 0.6], [0.5, 0., 0.6]]), angles=np.zeros((2, 3)),
        q_low=np.zeros(6), q_high=np.full(6, 2.0), anchor_pos=np.array([0.5, 0.0, 0.6]),
        anchor_rot=np.eye(3), mount_limit=0.42, wrist_rate=0.25, angular_limit=1.42,
        bore_axis=np.array([0., 1., 0.]), spatial=True,
    )
    upper_pose = [[0.500, 0.0, 0.600, 1., 0., 0., 0.]]
    lower_pose = [[0.500, 0.0, 0.301, 1., 0., 0., 0.]]
    right = partial(guard.verify, right_mesh_poses=upper_pose, **kwargs)
    left_clear = partial(guard.verify, right_mesh_poses=upper_pose, **kwargs)
    left_blocked = partial(guard.verify, right_mesh_poses=lower_pose, **kwargs)
    real_sweep = routing_mpc.predict_bore_motion_clear
    calls = []

    def count_sweeps(*args):
        calls.append(True)
        return real_sweep(*args)

    monkeypatch.setattr(routing_mpc, 'predict_bore_motion_clear', count_sweeps)
    verify = _verify_spatial_routing_action
    assert verify(nominal, nodes, right=right, left=left_clear, nominal=nominal) is None
    assert len(calls) == 1
    assert verify(nominal, nodes, right=right, left=left_blocked, nominal=nominal) == 'left_native_table_sdf'
    assert len(calls) == 2
    danger = nodes + 0.006 * spec.frame[:, 0]
    assert verify(nominal, danger, right=right, left=left_clear, nominal=nominal) == 'native_bore_sweep'
    assert len(calls) == 3


def test_counterfactual_probe_has_a_bounded_causal_burst_and_stops_on_stage_change():
    from dh116.rl.routing_mpc import RoutingActionProbe

    probe = RoutingActionProbe(seed=19, probability=1.)
    nominal = np.zeros(24)
    started, choice = probe.propose('route_peg', nominal, np.array([1., 0., 0.]), np.eye(3))
    assert started
    length = probe.remaining + 1
    assert 5 <= length <= 15
    assert 0. < np.linalg.norm(choice[15:18]) <= .12
    assert 0. < np.linalg.norm(choice[21:24]) <= .08
    assert np.array_equal(choice[:15], nominal[:15])
    for _ in range(length - 1):
        new_burst, command = probe.propose('route_peg', nominal, np.array([1., 0., 0.]), np.eye(3))
        assert not new_burst
        np.testing.assert_allclose(command, choice)
    assert probe.remaining == 0
    new_burst, command = probe.propose('thread_pull', nominal, np.array([1., 0., 0.]), np.eye(3))
    assert not new_burst and np.array_equal(command, nominal)


def test_soft_wire_keeps_a_separate_planning_clearance():
    from dh116.rl.routing_mpc import soft_wire_bore_margin_m

    assert soft_wire_bore_margin_m(.005) == .00065
    assert soft_wire_bore_margin_m(.009) == 0.
    assert 0. < soft_wire_bore_margin_m(.009, gravity_length_m=.215) <= .00065
    assert soft_wire_bore_margin_m(.015) == 0.
    assert 0. < soft_wire_bore_margin_m(.006) < .00065


def test_soft_wire_working_lift_is_lg_adaptive_and_bounded():
    from dh116.rl.routing_mpc import soft_wire_working_lift_m

    nominal_lg = (.009 / (.05497787 * 9.81)) ** (1 / 3)
    measured = [(ei / (.05497787 * 9.81)) ** (1 / 3) for ei in (.005, .006, .009, .015)]
    soft, intermediate, nominal, stiff = (
        soft_wire_working_lift_m(lg, reference_lg_m=nominal_lg) for lg in measured
    )
    assert 0.018 <= soft <= 0.025
    assert 0.0 < intermediate < soft
    assert nominal == stiff == 0.0
    assert soft_wire_working_lift_m(nominal_lg * 0.99, reference_lg_m=nominal_lg) == 0.0
    assert soft_wire_working_lift_m(0.10, reference_lg_m=nominal_lg) <= 0.025
