"""Routing demonstrations preserve typed observations and episode-level split identity."""

import numpy as np
import pytest


def _writer(path, episode_id, *, seed=7, env_id=0, board='level', tilt='level', ei=0.009):
    from dh116.rl.routing_data import RoutingEpisodeWriter

    return RoutingEpisodeWriter(
        path, episode_id=episode_id, seed=seed, env_id=env_id, git_sha='a' * 40,
        solver_sha='b' * 64, config_sha='c' * 64, board=board, tilt=tilt,
        wire_spec=f'1m-5mm-{ei:g}', length=1.0, radius=0.005, EI=ei, Lg=0.3,
    )


def _sample(writer, step=0, *, time=None, nodes=None, failure=None, recovery=None):
    xyz = np.zeros((3, 3)) if nodes is None else nodes
    writer.append(
        sim_time=step / 60 if time is None else time, control_step=step,
        nodes_xyz=xyz, nodes_vel=np.zeros_like(xyz),
        rest_material_s=np.array([0.0, 0.5, 1.0]), tangent=np.ones_like(xyz),
        curvature=np.zeros(3), strain=np.zeros(2), wrist_pos=np.zeros((2, 3)),
        wrist_rot=np.broadcast_to(np.eye(3), (2, 3, 3)), active_q=np.zeros((2, 6)),
        pad_poses=np.zeros((2, 4, 7)), action_24d=np.zeros(24),
        per_finger_n=np.zeros((2, 5)), palm_n=np.zeros(2), contact_normal=None,
        contact_link=['left.index', 'right.palm'], contact_mode=['sliding', 'static'],
        fixtures=dict(poses={}, axes={}, peg_side={}, sdf_clearance=None,
                      crossing_events=[], compliance={}),
        stage='thread', subgoal={'slot': 'bore_0'}, expert_action=np.zeros(24),
        failure=failure, recovery=recovery,
    )


def test_routing_episode_keeps_failure_recovery_and_typed_60hz_samples(tmp_path):
    from dh116.rl.routing_data import load_routing_episode

    writer = _writer(tmp_path, 'run:0:1')
    nodes = np.ones((3, 3))
    _sample(writer, 4, nodes=nodes, failure='slide')
    nodes[0] = 12
    with pytest.raises(ValueError, match='60 Hz'):
        _sample(writer, 5, time=5 / 55)
    _sample(writer, 5, recovery='regrasp')
    row = writer.finish(success=False, failure='window_limit')
    meta, samples = load_routing_episode(tmp_path / row['file'], sha256=row['sha256'])

    assert meta['env_id'] == 0 and meta['failure'] == 'window_limit' and not meta['success']
    assert meta['recovery'] == 'regrasp'
    assert samples['control_step'].tolist() == [4, 5]
    assert samples['nodes_xyz'].shape == (2, 3, 3)
    assert samples['nodes_xyz'].dtype == np.float32 and samples['nodes_xyz'][0, 0, 0] == 1
    assert samples['failure'] == ['slide', 'window_limit']
    assert samples['recovery'] == [None, 'regrasp']
    assert samples['fixtures'][0]['sdf_clearance'] is None
    assert samples['contact_normal'] is None
    assert not list(tmp_path.glob('.*.tmp'))


def test_routing_manifest_groups_lanes_and_keeps_hard_holdouts_out_of_training(tmp_path):
    from dh116.rl.routing_data import assemble_routing_manifest, verify_routing_manifest

    capture = tmp_path / 'native'
    for episode_id, settings, success in [
        ('group-a-left', {'seed': 0}, True),
        ('group-a-right', {'seed': 0, 'env_id': 1}, False),
        ('group-b', {'seed': 1}, True),
        ('group-c', {'seed': 2}, True),
        ('ei-test', {'seed': 3, 'ei': 0.03}, False),
        ('fixture-test', {'seed': 4, 'board': 'raised', 'tilt': 12}, False),
        ('fixture-paired', {'seed': 4, 'board': 'raised'}, True),
    ]:
        writer = _writer(capture, episode_id, **settings)
        _sample(writer)
        writer.finish(success=success, failure=None if success else 'window_limit')

    manifest = assemble_routing_manifest(
        [capture], tmp_path / 'dataset', holdout_ei=[0.03], holdout_board_tilt=[('raised', '12')],
    )
    dataset = verify_routing_manifest(manifest)
    rows = {entry['episode_id']: entry for entry in dataset['episodes']}
    assert len(rows) == 7
    assert rows['group-a-left']['split'] == rows['group-a-right']['split']
    assert rows['group-a-right']['success'] is False
    assert {row['split'] for row in rows.values()} == {'train', 'val', 'test'}
    assert all(rows[key]['split'] == 'test' for key in ('ei-test', 'fixture-test', 'fixture-paired'))

    artifact = manifest.parent / rows['fixture-test']['file']
    with artifact.open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='SHA-256'):
        verify_routing_manifest(manifest)


def test_routing_dataset_cli_assembles_and_verifies_existing_capture(tmp_path, monkeypatch, capsys):
    import scripts.collect_routing_demos as cli
    from dh116.env.contracts import ProjectPaths

    monkeypatch.setattr(cli, 'PATHS', ProjectPaths(tmp_path))
    writer = _writer(tmp_path / 'runs' / 'capture', 'episode')
    _sample(writer)
    writer.finish(success=True)

    assert cli.main(['assemble', '--input', 'runs/capture', '--output', 'runs/dataset']) == 0
    assert cli.main(['verify', 'runs/dataset/manifest.json']) == 0
    assert '1' in capsys.readouterr().out



def test_tabletop_micro_board_holdout_keeps_other_material_and_seed_together(tmp_path):
    from dh116.rl.routing_data import assemble_routing_manifest, verify_routing_manifest

    capture = tmp_path / 'native'
    base = 'one_peg_one_bore@micro-2-'
    for board, seed, ei in [(1, 1, .009), (1, 2, .012), (2, 3, .009),
                            (3, 4, .006), (4, 5, .012), (4, 6, .006), (5, 7, .015)]:
        writer = _writer(capture, f'{board}:{seed}', seed=seed, board=base + str(board), ei=ei)
        _sample(writer)
        writer.finish(success=True)
    path = assemble_routing_manifest(
        [capture], tmp_path / 'dataset', holdout_board=[base + '4'], holdout_ei=[.015],
    )
    manifest = verify_routing_manifest(path)
    rows = {row['episode_id']: row for row in manifest['episodes']}
    assert manifest['holdout_board'] == [base + '4']
    assert rows['1:1']['split'] == rows['1:2']['split']
    assert all(rows[name]['hard_holdout'] for name in ('4:5', '4:6', '5:7'))
    assert {row['split'] for row in rows.values()} == {'train', 'val', 'test'}


def test_tabletop_micro_board_samples_pitch_and_yaw_independently():
    import math

    from dh116.env.routing import random_routing_micro_board

    pitches, yaws = [], []
    for seed in range(24):
        board = random_routing_micro_board(seed, fixture_count=2, angle_profile='tabletop_v2')
        x, y, z = board.bores[0].bore.axis_xyz
        pitches.append(math.degrees(math.asin(z)))
        yaws.append(math.degrees(math.atan2(x, y)))
        assert board.pegs and board.name == 'one_peg_one_bore'
    assert 0 <= min(pitches) < max(pitches) <= 25
    assert -25 <= min(yaws) < -15 < 15 < max(yaws) <= 25
