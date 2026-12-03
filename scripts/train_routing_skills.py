#!/usr/bin/env python3
"""Train DH116 fixture-local short routing skills from sealed native episodes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from dh116.env.contracts import PROJECT_ROOT, ProjectPaths
from dh116.rl.routing_data import file_sha256, load_routing_episode, verify_routing_manifest
from dh116.rl.routing_skills import (
    CHUNK_HORIZON,
    DIFFUSION_PARAMETERIZATION,
    LEGACY_ACTION_LAYOUT,
    LOCAL_RESIDUAL_LAYOUT,
    RoutingRecoveryGate,
    SKILL_CHECKPOINT_SCHEMA,
    SKILL_STAGES,
    SKILL_VARIANTS,
    STEREO_FIELDS,
    augment_routing_stereo,
    encode_routing_residual,
    make_routing_skill,
    skill_condition,
    world_to_fixture_action,
    world_to_fixture_frame,
)

EI_HOLDOUT = (0.005, 0.015)
SCHEMA = 'dh116-routing-skill-training-v1'


def _heldout_ei(value):
    return any(np.isclose(float(value), target, rtol=0., atol=1e-9) for target in EI_HOLDOUT)


def _json(path):
    return json.loads(path.read_text())


def _save_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write('\n')


def _base_group(row):
    return tuple(row[key] for key in ('board', 'wire_spec', 'seed'))



def _wrist_matrices(poses):
    poses = np.asarray(poses)
    if poses.shape[1:] == (2, 3, 3):
        return poses
    if poses.shape[1:] != (2, 4):
        raise ValueError('invalid recorded wrist attitude shape')
    values = poses.reshape(-1, 4)[:, [1, 2, 3, 0]]
    return Rotation.from_quat(values).as_matrix().reshape(len(poses), 2, 3, 3)


def _skill_observation_jitter(features, centers, axes, rng):
    """Create bounded pose/material errors and Gaussian wire sensor noise."""
    count = len(centers)

    def directions(shape):
        vectors = rng.normal(size=shape)
        return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True).clip(1e-12)

    noisy = dict(features)
    nodes = np.asarray(features['nodes_xyz'])
    sigma = rng.uniform(0.001, 0.0025, (count, 1, 1))
    jitter = rng.normal(size=nodes.shape) * sigma
    jitter[:, -1] = rng.normal(size=(count, 3)) * rng.uniform(0.002, 0.004, (count, 1))
    noisy['nodes_xyz'] = nodes + jitter
    noisy['wrist_pos'] = features['wrist_pos'] + rng.normal(0., 0.0007, features['wrist_pos'].shape)
    twists = directions((count, 2, 3)) * rng.uniform(0., np.deg2rad(0.5), (count, 2, 1))
    perturbation = Rotation.from_rotvec(twists.reshape(-1, 3)).as_matrix().reshape(count, 2, 3, 3)
    noisy['wrist_rot'] = perturbation @ _wrist_matrices(features['wrist_rot'])
    noisy['active_q'] = features['active_q'] + rng.normal(0., 0.005, features['active_q'].shape)
    noisy['material'] = features['material'].copy()
    noisy['material'][:, 1] *= 1. + rng.choice([-1., 1.], count) * rng.uniform(0.05, 0.10, count)
    observed_center = centers + directions((count, 3)) * rng.uniform(0.0015, 0.0025, (count, 1))
    rotation = Rotation.from_rotvec(directions((count, 3)) * rng.uniform(np.deg2rad(1.), np.deg2rad(2.), (count, 1)))
    return noisy, observed_center, rotation.apply(axes)


def _omega(poses):
    if len(poses) <= 1:
        return np.zeros((len(poses), 2, 3))
    matrices = _wrist_matrices(poses)
    change = matrices[1:] @ matrices[:-1].swapaxes(-1, -2)
    velocity = Rotation.from_matrix(change.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 2, 3) * 60.
    return np.pad(velocity, ((1, 0), (0, 0), (0, 0)))


def prepare_skill_windows(metadata, samples, *, stride=1, online=False, action_layout=LEGACY_ACTION_LAYOUT):
    """Extract causal features and H8 targets, masking stage and fixture boundaries."""
    stages = np.asarray(samples['stage'])
    subgoals = samples['subgoal']
    steps = len(stages)
    fixture = np.array([row.get('fixture_id', '') if isinstance(row, dict) else '' for row in subgoals])
    valid = np.isin(stages, SKILL_STAGES) & np.char.startswith(fixture, 'bore_')
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return None

    selected = candidates[::stride]
    if online:
        deviations = np.abs(samples['action_24d'] - samples['expert_action']).max(axis=1) > 1e-6
        selected = np.union1d(selected, candidates[deviations[candidates]])
    offsets = np.arange(CHUNK_HORIZON)[None, :]
    indices = np.minimum(selected[:, None] + offsets, steps - 1)
    risk_mask = selected[:, None] + offsets < steps
    mask = risk_mask & valid[indices]
    mask &= (stages[indices] == stages[selected, None]) & (fixture[indices] == fixture[selected, None])
    mask = np.logical_and.accumulate(mask, axis=1)

    motion = _omega(np.asarray(samples['wrist_rot']))
    material = np.array([metadata['radius'], metadata['Lg']], dtype=np.float32)

    def condition_at(rows, *, noise=None):
        centers, axes, thickness = [], [], []
        for index in rows:
            info, slot = samples['fixtures'][index], fixture[index]
            subgoal = subgoals[index]
            pose = info['poses'].get(slot)
            centers.append(subgoal['center_xyz_m'] if pose is None else pose[0])
            axes.append(info['axes'].get(slot, subgoal['bore_axis_xyz']))
            thickness.append(info.get('dimensions_m', {}).get(slot, 0.))
        centers, axes = np.asarray(centers), np.asarray(axes)
        features = {key: np.asarray(samples[key])[rows] for key in
                    ('nodes_xyz', 'nodes_vel', 'wrist_pos', 'wrist_rot', 'active_q')}
        features['wrist_angular_vel'] = motion[rows]
        for field, shape in (('per_finger_n', (2, 5)), ('palm_n', (2,))):
            values = samples[field]
            if values is None:
                raise ValueError('privileged baselines require recorded contact channels')
            features[field] = np.asarray(values)[rows].reshape(len(rows), *shape)
        features['material'] = np.broadcast_to(material, (len(rows), 2))
        if noise is not None:
            features, centers, axes = _skill_observation_jitter(features, centers, axes, noise)
        return (skill_condition(features, center_m=centers, axis_xyz=axes, stage=stages[rows],
                                axial_thickness_m=thickness),
                world_to_fixture_frame(centers, axes))

    condition, frame = condition_at(selected)
    expert_actions = samples['expert_action'][indices]
    noisy_fields = {}
    if action_layout == LOCAL_RESIDUAL_LAYOUT:
        wrist = _wrist_matrices(samples['wrist_rot'])[:, 1]
        right_wrist, anchor = wrist[indices], wrist[0]
        actions = encode_routing_residual(expert_actions, frame[:, None], right_wrist, anchor).astype(np.float32)
        seed = int.from_bytes(sha256(str(metadata.get('episode_id', metadata.get('seed', 17))).encode()).digest()[:8], 'big')
        rng = np.random.default_rng(seed)
        previous = np.maximum(selected - 1, 0)
        delay = (selected > 0) & (stages[previous] == stages[selected]) & (fixture[previous] == fixture[selected])
        delay &= rng.random(len(selected)) < 0.5
        noisy_condition, noisy_frame = condition_at(np.where(delay, previous, selected), noise=rng)
        noisy_actions = encode_routing_residual(expert_actions, noisy_frame[:, None], right_wrist, anchor)
        noisy_fields = dict(noisy_condition=noisy_condition, noisy_actions=noisy_actions.astype(np.float32),
                            delayed_observation=delay)
    else:
        actions = world_to_fixture_action(expert_actions, frame[:, None]).astype(np.float32)
    events = np.array([
        (bool(recovery) and (t == 0 or recovery != samples['recovery'][t - 1]))
        or (bool(samples['failure'][t]) and samples['failure'][t] not in (
            'left_anchor_slip_exceeded', 'left_anchor_slip_unverified',
        ))
        for t, recovery in enumerate(samples['recovery'])
    ])
    # Dwell before a recovery or failed/replanned step is directly supervised.
    future = selected[:, None] + offsets + 1
    risk_mask = future < steps
    future = np.minimum(future, steps - 1)
    incident = events[future] | (stages[future] == 'regrasp_and_recover')
    risk = np.logical_or.accumulate(incident & risk_mask, axis=1)
    start = np.r_[True, (np.diff(selected) != 1) | (stages[selected[1:]] != stages[selected[:-1]])
                  | (fixture[selected[1:]] != fixture[selected[:-1]])]
    return dict(condition=condition, actions=actions, mask=mask, risk=risk, risk_mask=risk_mask,
                recovery_sequence_start=start,
                online=np.full(len(selected), online, dtype=bool), stage=np.argmax(
                    stages[selected, None] == np.array(SKILL_STAGES), axis=1), **noisy_fields)


def _find_payload(parent, filename):
    if Path(filename).name != filename:
        raise ValueError('native payload must be a local basename')
    for base in (parent / 'native', parent):
        path = base / filename
        if path.is_file() and not path.is_symlink():
            return path
    raise ValueError(f'native payload missing: {parent / filename}')


def _native_receipt(path, heldout_board_seeds):
    value = _json(path)
    if value['exit_code'] != 0 or not value['process_exit_verified'] or value['ppo_updates'] != 0:
        raise ValueError(f'fit requires a naturally exited native receipt: {path}')
    process_path = path.parent / 'process_exit.json'
    result = path.parent / 'native' / 'result.json'
    if _json(process_path)['returncode'] != 0:
        raise ValueError(f'native receipt has a nonzero recorded process exit: {path}')
    if not result.is_file() or file_sha256(result) != value['native_result_sha256']:
        raise ValueError(f'native result hash mismatch: {path}')
    lifecycle = _json(result)
    if (lifecycle['acquisition'] != value['acquisition'] or lifecycle['failure'] is not None
            or lifecycle['close_mode'] != 'normal' or not lifecycle['lifetime_released_before_close']):
        raise ValueError(f'native receipt does not match the naturally completed acquisition: {path}')
    attempt_path = path.parent / 'attempt.json'
    audit_path = path.parent / 'native' / 'source_freeze_audit.json'
    audit = _json(audit_path)
    if (not audit['admissible'] or audit.get('drift')
            or audit['attempt_sha256'] != file_sha256(attempt_path)
            or value['source_freeze_audit_sha256'] != file_sha256(audit_path)):
        raise ValueError(f'native routing source freeze audit mismatch: {path}')
    attempt = _json(attempt_path)
    if _heldout_ei(value['wire_spec']['bend_stiffness_n_m2']):
        raise ValueError(f'native training receipt includes held-out EI: {path}')
    micro = attempt.get('micro_seed')
    nested = attempt.get('random_board') or {}
    board_seed = nested.get('seed', micro) if isinstance(nested, dict) else micro
    if any(seed in heldout_board_seeds for seed in (board_seed, attempt.get('seed'))):
        raise ValueError(f'native board seed is held out: {path}')
    return value, attempt, board_seed


def _demo_lane_identity(row, attempt, receipt):
    try:
        _, trial_text, lane_text = row['episode_id'].rsplit(':', 2)
        trial, lane = int(trial_text), int(lane_text)
    except (TypeError, ValueError) as error:
        raise ValueError('native episode must identify the exact trial and lane') from error
    if not (0 <= trial < attempt['trials'] and 0 <= lane < attempt['num_envs']):
        raise ValueError('demonstration trial/lane lies outside the native attempt')
    wire = receipt['wire_spec']
    board = receipt['board']
    if attempt.get('micro_seed') is not None:
        board += f"@micro-{attempt['micro_fixtures']}-{attempt['micro_seed']}"
    if (row['env_id'] != lane or row['seed'] != attempt['seed'] + trial or row['board'] != board
            or row['solver_sha'] != receipt['ropesim_binary_sha256'] or row['git_sha'] != attempt['git_head']
            or row['EI'] != wire['bend_stiffness_n_m2'] or row['radius'] != wire['radius_m']
            or row['length'] != wire['length_m']):
        raise ValueError(f"native episode identity/spec mismatch: {row['episode_id']}")
    return trial, lane


def _bound_skill_checkpoint(path, holdout_seeds):
    path = path.resolve()
    report_path = path.parent / 'result.json'
    report = _json(report_path)
    digest = file_sha256(path)
    variant = path.stem
    row = report.get('variants', {}).get(variant)
    if (report.get('schema') != SCHEMA or row is None or row['checkpoint_sha256'] != digest
            or set(report['training_ei_excluded']) != set(EI_HOLDOUT)):
        raise ValueError(f'checkpoint is not bound to eligible routing skill training: {path}')
    groups = row.get('data', {}).get('train', {}).get('groups', [])
    if isinstance(groups, list) and any(group[2] in holdout_seeds for group in groups):
        raise ValueError(f'checkpoint train group overlaps a held-out seed: {path}')
    if any(source.get('board_seed') in holdout_seeds or source.get('seed') in holdout_seeds
           for source in row['sources'] if source.get('split', 'train') == 'train'):
        raise ValueError(f'checkpoint training source overlaps a held-out seed: {path}')
    return dict(checkpoint=str(path), sha256=digest, training_result=str(report_path),
                training_result_sha256=file_sha256(report_path))


def _concatenate(windows, device):
    if not windows:
        return None
    return {key: torch.as_tensor(np.concatenate([table[key] for table in windows]), device=device) for key in windows[0]}


def load_skill_data(manifest, native, dagger, holdout_seeds, *, stride, device, dagger_actor_shas=(),
                    action_layout=LEGACY_ACTION_LAYOUT, extra_validation_seeds=()):
    manifest = manifest.resolve()
    rows = verify_routing_manifest(manifest)['episodes']
    # Move whole source groups before loading labels. Preserve the original test split.
    valid_seeds = {row['seed'] for row in rows if row['split'] == 'train' and not _heldout_ei(row['EI'])}
    if (not set(extra_validation_seeds) <= valid_seeds
            or set(extra_validation_seeds).intersection(holdout_seeds)):
        raise ValueError('recovery calibration seeds must come from eligible training groups')
    holdout_groups = {_base_group(row) for row in rows
                      if row['split'] in ('val', 'test') or row['seed'] in extra_validation_seeds}
    episodes = {'train': [], 'val': [], 'test': []}
    sources = []
    used = set()
    native_rows = {}
    for row in rows:
        split = row['split']
        if split == 'train' and (_heldout_ei(row['EI']) or row['seed'] in holdout_seeds):
            continue
        if split == 'train' and row['seed'] in extra_validation_seeds:
            split = 'val'
        path = manifest.parent / row['file']
        episodes[split].append((path, row['sha256'], False))
        used.add(row['sha256'])

    for receipts, online in ((native, False), (dagger, True)):
        for receipt in receipts:
            value, attempt, board_seed = _native_receipt(receipt, holdout_seeds)
            acquisition = value['acquisition']
            if online:
                policy = acquisition['routing_control']
                parent_sha = attempt.get('routing_checkpoint_sha256')
                if (policy['policy'] not in ('bc', 'dagger', 'chunk', 'physics_guided_diffusion')
                        or policy['applied_windows'] <= 0
                        or parent_sha != value.get('routing_checkpoint_sha256')
                        or parent_sha not in dagger_actor_shas):
                    raise ValueError(f'invalid DAgger parent checkpoint or absent learner intervention: {receipt}')
            if not acquisition.get('demonstrations'):
                raise ValueError(f'no demonstrations sealed in native receipt: {receipt}')
            sources.append(dict(receipt=str(receipt.resolve()), sha256=file_sha256(receipt),
                                seed=attempt['seed'], board_seed=board_seed,
                                board_spec_sha256=attempt.get('board_spec_sha256'), online=online,
                                parent_policy_sha256=attempt.get('routing_checkpoint_sha256')))
            expected_lanes = {(lane['trial_index'], lane['env_id']): lane for lane in acquisition['lane_episodes']}
            observed_lanes = set()
            for row in acquisition['demonstrations']:
                key = _demo_lane_identity(row, attempt, value)
                lane = expected_lanes.get(key)
                if (key in observed_lanes or lane is None or lane['success'] != row['success']
                        or (lane['failure_reason'] or None) != row['failure']):
                    raise ValueError(f'native demonstration terminal identity/qualification mismatch: {receipt}')
                observed_lanes.add(key)
                if row['sha256'] in used:
                    raise ValueError('duplicate native episode in routing training corpus')
                if _base_group(row) in holdout_groups or _heldout_ei(row['EI']) or row['seed'] in holdout_seeds:
                    raise ValueError(f'native train/heldout group overlap: {receipt}')
                if Path(row['file']).name != row['file']:
                    raise ValueError('native demonstration payload must be a local basename')
                path = receipt.parent / 'native' / 'demonstrations' / row['file']
                episodes['train'].append((path, row['sha256'], online))
                used.add(row['sha256'])
                native_rows[row['sha256']] = {k: v for k, v in row.items() if k not in ('file', 'sha256')}
            if observed_lanes != set(expected_lanes) or len(observed_lanes) != attempt['trials'] * attempt['num_envs']:
                raise ValueError(f'native demonstrations do not cover the recorded trials/lanes: {receipt}')

    partitions, audit = {}, {}
    for split, entries in episodes.items():
        windows, groups = [], set()
        learner_interventions = 0
        for path, sha, online in entries:
            metadata, samples = load_routing_episode(path, sha256=sha)
            if sha in native_rows and native_rows[sha] != metadata:
                raise ValueError(f'native demonstration archive metadata differs from its receipt: {path}')
            groups.add(_base_group(metadata))
            selected = prepare_skill_windows(metadata, samples, stride=stride if split == 'train' else 1,
                                             online=online, action_layout=action_layout)
            if selected is not None:
                windows.append(selected)
                if online:
                    learner_interventions += int((np.abs(samples['action_24d'] - samples['expert_action']).max(axis=1)
                                                  > 1e-6).sum())
        partitions[split] = _concatenate(windows, device)
        audit[split] = dict(episode_count=len(entries), reached_skill_episodes=len(windows),
                            origins=sum(len(x['condition']) for x in windows),
                            online_origins=sum(int(x['online'].sum()) for x in windows),
                            learner_interventions=learner_interventions,
                             delayed_observations=sum(int(x['delayed_observation'].sum()) for x in windows
                                                      if 'delayed_observation' in x),
                            recovery_horizon_labels=sum(int(x['risk_mask'].sum()) for x in windows),
                            recovery_positive_labels=sum(int((x['risk'] & x['risk_mask']).sum()) for x in windows),
                            groups=sorted(groups))
    if dagger and not audit['train']['learner_interventions']:
        raise ValueError('DAgger requires learner-visited native state with an executed intervention')
    if not all(partitions.values()):
        raise ValueError('local routing training requires nonempty train, validation, and test skill windows')
    return partitions, audit, sources


def _stereo_source_paths(path, holdout_seeds, *, unqualified=False):
    if unqualified:
        native = path / 'native'
        exit_path = path / 'process_exit.json'
        result_path = native / 'result.json'
        attempt_path = path / 'attempt.json'
        audit_path = native / 'source_freeze_audit.json'
        exit_status, lifecycle, attempt, audit = map(_json, (exit_path, result_path, attempt_path, audit_path))
        close = _json(native / 'app_close_returned.json')
        if (exit_status['returncode'] != -11 or lifecycle.get('failure') is not None
                or lifecycle.get('ppo_updates') != 0 or lifecycle.get('close_mode') != 'normal'
                or not lifecycle.get('lifetime_released_before_close') or not close.get('app_close_returned')
                or not attempt.get('collect_stereo_skills') or not audit.get('startup_checked')
                or not audit.get('admissible') or audit.get('drift')
                or audit.get('attempt_sha256') != file_sha256(attempt_path)):
            raise ValueError(f'only intact stereo data from an otherwise complete Kit -11 run can be admitted: {path}')
        geometry = attempt['board_spec_sha256']
        ei = attempt['bundle_meta']['wire_ei_n_m2']
        board_seed = attempt.get('micro_seed')
        if _heldout_ei(ei) or any(seed in holdout_seeds for seed in (board_seed, attempt['seed'])):
            raise ValueError(f'unqualified camera source overlaps a holdout: {path}')
        result = lifecycle['acquisition']
        origin = dict(run=str(path.resolve()), native_result_sha256=file_sha256(result_path),
                      attempt_sha256=file_sha256(attempt_path), source_freeze_sha256=file_sha256(audit_path),
                      process_exit_sha256=file_sha256(exit_path), process_exit=-11, qualification=False)
    else:
        value, attempt, board_seed = _native_receipt(path, holdout_seeds)
        native = path.parent / 'native'
        geometry = attempt['board_spec_sha256']
        ei = value['wire_spec']['bend_stiffness_n_m2']
        result = value['acquisition']
        origin = dict(receipt=str(path.resolve()), sha256=file_sha256(path), process_exit=0,
                      qualification=True)
    capture = result['routing_control'].get('stereo_skill_captures') or []
    if not capture:
        raise ValueError(f'no actual stereo captures sealed in {path}')
    perception = result['perception']
    frames = native / 'stereo_frames.jsonl'
    digest = file_sha256(frames)
    if digest != perception['frames_sha256']:
        raise ValueError(f'stereo frame audit bytes do not match source result: {path}')
    mapping = {}
    with frames.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record['stage'] not in SKILL_STAGES:
                continue
            physical = record['physical_time_s']
            clock = record['clock']
            matched = (record['trial'], record['env'], record['window'])
            bore_valid = any(bore['valid'] and bore['confidence'] >= 0.60
                             for bore in record['observation']['bores'])
            if (not np.isfinite(physical) or abs(clock['simulation_time'] - physical) > 1e-6
                    or clock['frame_id'] != clock['render_frame_number']
                    or record['observation']['calibration_sha256'] != perception['calibration_sha256']
                    or matched in mapping):
                raise ValueError(f'invalid stereo camera clock/calibration receipt at frame {matched}: {path}')
            mapping[matched] = bore_valid
    keys = set()
    groups = set()
    for row in capture:
        trial, lane = row['trial'], row['env_id']
        if (not (0 <= trial < attempt['trials'] and 0 <= lane < attempt['num_envs'])
                or (trial, lane) in keys or row['seed'] != attempt['seed'] + trial
                or row['board_spec_sha256'] != geometry or row['micro_seed'] != board_seed
                or row['micro_fixtures'] != attempt['micro_fixtures'] or row['ei'] != ei
                or row['calibration_sha256'] != perception['calibration_sha256']
                or row['seed'] in holdout_seeds):
            raise ValueError(f'stereo capture sample identity/geometry/seed mismatch: {path}')
        keys.add((trial, lane))
        groups.add((geometry, row['seed'], float(ei)))
    origin.update(board_seed=board_seed, frame_clock_sha256=digest, groups=sorted(groups))
    return capture, groups, mapping, origin



def _stereo_action_chunks(actions, steps, stages, origins):
    offsets = np.arange(CHUNK_HORIZON)[None, :]
    indices = np.minimum(origins[:, None] + offsets, len(steps) - 1)
    mask = (steps[indices] == steps[origins, None] + offsets) & (stages[indices] == stages[origins, None])
    return actions[indices], np.logical_and.accumulate(mask, axis=1)


def load_stereo_data(train, val, holdout_seeds, *, stride, device, unqualified_train=(), unqualified_val=(),
                     action_layout=LEGACY_ACTION_LAYOUT):
    partitions, audit, sources = {}, {}, []
    groups = {'train': set(), 'val': set()}
    for split, receipts, provisional in (('train', train, unqualified_train), ('val', val, unqualified_val)):
        tables = []
        inputs = [(path, False) for path in receipts] + [(path, True) for path in provisional]
        seen = set()
        for source, unqualified in inputs:
            captures, source_groups, mapping, origin = _stereo_source_paths(source, holdout_seeds, unqualified=unqualified)
            if source.resolve() in seen:
                raise ValueError(f'duplicate stereo camera source: {source}')
            seen.add(source.resolve())
            groups[split].update(source_groups)
            sources.append(dict(origin, split=split))
            for item in captures:
                if item.get('source') != 'native_tiled_reader':
                    raise ValueError(f'stereo capture must come from the native camera reader: {source}')
                path = _find_payload(source if unqualified else source.parent, item['file'])
                if file_sha256(path) != item['sha256']:
                    raise ValueError(f'stereo capture hash mismatch: {path}')
                with np.load(path, allow_pickle=False) as sample:
                    allowed = STEREO_FIELDS | {'expert_local_action', 'contact_target', 'control_step'}
                    if set(sample.files) not in (allowed, allowed | {'expert_local_residual'}):
                        raise ValueError(f'invalid stereo skill archive fields: {path}')
                    pick = slice(None, None, stride if split == 'train' else 1)
                    control_steps = sample['control_step']
                    if (len(control_steps) != item['samples'] or np.any(np.diff(control_steps) <= 0)
                            or not all(mapping.get((item['trial'], item['env_id'], int(step)))
                                       for step in control_steps)):
                        raise ValueError(f'stereo frame count/clock differs from the receipt: {path}')
                    table = {key: sample[key][pick] for key in allowed}
                    n = len(table['control_step'])
                    if (not n or table['left_rgb'].dtype != np.uint8 or table['right_rgb'].dtype != np.uint8
                            or table['left_rgb'].shape != table['right_rgb'].shape
                            or table['image_valid'].shape != (n, 2) or table['image_valid'].dtype != np.bool_):
                        raise ValueError(f'actual stereo byte pairs and per-camera validity required: {path}')
                    if (table['expert_local_action'].shape != (n, 24) or table['contact_target'].shape != (n, 12)
                            or not np.isfinite(table['expert_local_action']).all()
                            or not np.isfinite(table['contact_target']).all()):
                        raise ValueError(f'invalid synchronized stereo skill supervision: {path}')
                    if action_layout == LOCAL_RESIDUAL_LAYOUT:
                        if 'expert_local_residual' not in sample:
                            raise ValueError(f'R18 stereo requires contiguous local 7D action labels: {path}')
                        residual = sample['expert_local_residual']
                        if residual.shape != (len(control_steps), 7) or not np.isfinite(residual).all():
                            raise ValueError(f'invalid local residual stereo labels: {path}')
                        stages = sample['subgoal'][:, :len(SKILL_STAGES)].argmax(axis=1)
                        origin = np.arange(len(control_steps))[pick]
                        table['expert_local_residual'], table['stereo_action_mask'] = _stereo_action_chunks(
                            residual, control_steps, stages, origin,
                        )
                    tables.append(table)
        partitions[split] = _concatenate(tables, device)
        audit[split] = dict(archives=len(tables), origins=sum(len(x['control_step']) for x in tables),
                            groups=len(groups[split]))
    if groups['train'] & groups['val']:
        raise ValueError('stereo validation shares a training initial condition')
    if partitions['train'] is None:
        raise ValueError('stereo model requires actual camera captures')
    return partitions, audit, sources


def _loss(model, variant, data, ids, risk_positive_weight=1.):
    if variant == 'stereo':
        inputs = {key: data[key][ids] for key in STEREO_FIELDS}
        if model.action_layout == LOCAL_RESIDUAL_LAYOUT:
            inputs = augment_routing_stereo(inputs)
        actions, aux = model(inputs)
        if model.action_layout == LOCAL_RESIDUAL_LAYOUT:
            mask = data['stereo_action_mask'][ids]
            step_loss = F.smooth_l1_loss(actions, data['expert_local_residual'][ids],
                                         reduction='none', beta=0.15).mean(dim=-1)
            loss_action = (step_loss * mask).sum() / mask.sum().clamp_min(1)
        else:
            loss_action = F.smooth_l1_loss(actions[:, 0], data['expert_local_action'][ids], beta=0.15)
        loss_force = F.smooth_l1_loss(aux, data['contact_target'][ids].clamp(0, 30).log1p())
        return loss_action + 0.10 * loss_force
    x, target, mask = data['condition'][ids], data['actions'][ids], data['mask'][ids]
    if model.action_layout == LOCAL_RESIDUAL_LAYOUT:
        perturb = torch.rand((len(ids), 1), device=x.device) < 0.75
        x = torch.where(perturb, data['noisy_condition'][ids], x)
        noisy_target = data['noisy_actions'][ids] + 0.015 * torch.randn_like(target)
        target = torch.where(perturb[..., None], noisy_target.clamp(-2., 2.), target)
    if variant == 'diffusion':
        return model.training_loss(x, target, mask)
    actions, logits = model(x)
    horizon = actions.shape[1]
    target, mask = target[:, :horizon], mask[:, :horizon]
    weight = (1. + data['online'][ids].float())[:, None] * mask
    movement = F.smooth_l1_loss(actions, target, reduction='none', beta=0.15).mean(dim=-1)
    total = (movement * weight).sum() / weight.sum().clamp_min(1)
    if variant == 'chunk':
        risk = data['risk'][ids, :horizon].float()
        losses = F.binary_cross_entropy_with_logits(logits, risk, reduction='none')
        if model.action_layout == LOCAL_RESIDUAL_LAYOUT:
            probability = torch.where(risk.bool(), logits.sigmoid(), (-logits).sigmoid())
            losses = (1. - probability).square() * losses
        # Runtime exposes the unweighted sigmoid as a score, not a calibrated probability.
        risk_mask = data['risk_mask'][ids, :horizon]
        weights = (1. + (risk_positive_weight - 1.) * risk) * risk_mask
        total = total + 0.22 * (losses * weights).sum() / weights.sum().clamp_min(1)
    return total


def _best_recovery_threshold(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    positives = np.count_nonzero(labels)
    if not 0 < positives < len(labels):
        return None
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    hits = np.cumsum(labels[order])
    last_tied = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    f1 = 2. * hits / (positives + np.arange(1, len(scores) + 1))
    best = np.argmax(np.where(last_tied, f1, -1.))
    return float(np.clip(sorted_scores[best], 1e-6, 1. - 1e-6))


@torch.inference_mode()
def _recovery_decisions(model, data, batch_size, *, noisy=False):
    if data is None:
        blank = np.zeros(0, dtype=bool)
        return np.zeros(0), blank, blank, blank
    conditions = data.get('noisy_condition', data['condition']) if noisy else data['condition']
    observed = data['risk_mask']
    present = (data['risk'] & observed).any(-1)
    known = present | observed.all(-1)
    scores = torch.cat([model(batch)[1].amax(-1).sigmoid() for batch in conditions.split(batch_size)])
    start = data['recovery_sequence_start']
    return tuple(value.cpu().numpy() for value in (scores, present, known, start))


def _confirmed_recovery_windows(scores, sequence_start, threshold):
    gate = RoutingRecoveryGate()
    selected = np.empty(len(scores), dtype=bool)
    lower = max(1e-6, threshold - .08)
    for step, (score, start) in enumerate(zip(scores, sequence_start, strict=True)):
        if start:
            gate = RoutingRecoveryGate()
        selected[step] = gate.update(step, 'skill', high=score >= threshold, keep=score >= lower)
    return selected


def _best_confirmed_recovery_threshold(scores, labels, known, start):
    immediate = _best_recovery_threshold(scores[known], labels[known])
    if immediate is None:
        return None
    candidates = np.unique(np.clip(
        np.r_[immediate, 1. - 1e-6, np.quantile(scores[known], np.linspace(.5, 1., 51)),
              np.quantile(scores[known & labels], np.linspace(0., 1., 21))], 1e-6, 1. - 1e-6,
    ))
    positive = np.count_nonzero(labels & known)
    negative = np.count_nonzero(known & ~labels)
    best = (-1., 0., 1. - 1e-6)
    for threshold in candidates:
        predicted = _confirmed_recovery_windows(scores, start, threshold) & known
        tp, selected = np.count_nonzero(predicted & labels), np.count_nonzero(predicted)
        if selected - tp <= .10 * negative:
            result = (2. * tp / (positive + selected), tp / selected if selected else 0., threshold)
            best = max(best, result)
    return float(best[-1])


@torch.inference_mode()
def _evaluate(model, variant, data, batch_size, seed, *, noisy=False):
    if data is None:
        return None
    count = len(next(iter(data.values())))
    if noisy and 'noisy_condition' in data:
        data = dict(data, condition=data['noisy_condition'], actions=data['noisy_actions'])
    error, clipped_error, mass = [], [], []
    if variant == 'diffusion':
        device = data['condition'].device
        gen = torch.Generator(device=device).manual_seed(seed)
        # Report best-of-eight accuracy separately, without using the expert target
        # to select actions at runtime.
        for idx in np.linspace(0, count - 1, min(count, 128), dtype=int):
            proposed = model.propose(data['condition'][idx:idx + 1], generator=gen)
            target = data['actions'][idx]
            valid = data['mask'][idx]
            mae = ((proposed - target).abs().mean(-1) * valid).sum(-1) / valid.sum().clamp_min(1)
            error.append(mae.min())
            clipped_error.append((proposed[:, 0] - target[0]).abs().mean(-1).min())
        return dict(origins=len(error), oracle_best8_h8_mae=float(torch.stack(error).mean()),
                    oracle_best8_first_action_mae=float(torch.stack(clipped_error).mean()))
    predicted_risk, measured_risk, stereo_chunk_error = [], [], []
    for ids in torch.arange(count, device=next(iter(data.values())).device).split(batch_size):
        if variant == 'stereo':
            inputs = {key: data[key][ids] for key in STEREO_FIELDS}
            if noisy:
                generator = torch.Generator(device=ids.device).manual_seed(seed + int(ids[0]))
                inputs = augment_routing_stereo(inputs, generator=generator)
            action, aux = model(inputs)
            if model.action_layout == LOCAL_RESIDUAL_LAYOUT:
                mae = (action - data['expert_local_residual'][ids]).abs().mean(-1)
                mask = data['stereo_action_mask'][ids]
                error.append(mae[:, 0])
                mass.append(mask.sum(-1))
                stereo_chunk_error.append((mae * mask).sum(-1))
            else:
                error.append((action[:, 0] - data['expert_local_action'][ids]).abs().mean(-1))
            clipped_error.append((aux - data['contact_target'][ids].clamp(0, 30).log1p()).abs().mean(-1))
        else:
            action, risk = model(data['condition'][ids])
            horizon = action.shape[1]
            mask = data['mask'][ids, :horizon]
            mae = (action - data['actions'][ids, :horizon]).abs().mean(-1)
            error.append(mae[:, 0])
            clipped_error.append((mae * mask).sum(-1))
            mass.append(mask.sum(-1))
            if variant == 'chunk':
                risk_mask = data['risk_mask'][ids, :horizon]
                predicted_risk.append(risk[risk_mask] >= 0.)
                measured_risk.append(data['risk'][ids, :horizon][risk_mask])
    result = dict(origins=count, first_action_mae=float(torch.cat(error).mean()))
    if variant == 'stereo':
        result['supervision_log_load_mae'] = float(torch.cat(clipped_error).mean())
        if stereo_chunk_error:
            result['masked_chunk_mae'] = float(torch.cat(stereo_chunk_error).sum()
                                               / torch.cat(mass).sum().clamp_min(1))
    else:
        result['masked_chunk_mae'] = float(torch.cat(clipped_error).sum() / torch.cat(mass).sum().clamp_min(1))
    if predicted_risk:
        prediction, target = torch.cat(predicted_risk), torch.cat(measured_risk)
        result['recovery_head'] = dict(tuples=len(target), positive=int(target.sum()),
                                       predicted=int(prediction.sum()), true_positive=int((prediction & target).sum()))
        scores, labels, known, start = _recovery_decisions(model, data, batch_size)
        threshold = getattr(model, 'recovery_threshold', .65)
        selected = _confirmed_recovery_windows(scores, start, threshold)[known]
        labels = labels[known]
        tp, predicted, positive = map(int, (np.count_nonzero(selected & labels),
                                            np.count_nonzero(selected), np.count_nonzero(labels)))
        result['recovery_window'] = dict(known=len(labels), threshold=threshold, positive=positive,
            predicted=predicted, true_positive=tp,
            false_positive_rate=(predicted - tp) / (len(labels) - positive) if len(labels) > positive else None,
            recall=tp / positive if positive else None,
            precision=tp / predicted if predicted else None, f1=2 * tp / (positive + predicted) if positive + predicted else None)
    return result


def _train(variant, data, args):
    started = perf_counter()
    model = make_routing_skill(variant, action_layout=args.action_layout).to(args.device)
    if args.warm_start:
        weights = torch.load(args.warm_start, map_location=args.device, weights_only=True)
        allowed = (variant, 'bc') if variant == 'dagger' else (variant,)
        if (weights.get('schema') != SKILL_CHECKPOINT_SCHEMA or weights.get('variant') not in allowed
                or weights.get('action_layout', LEGACY_ACTION_LAYOUT) != args.action_layout):
            raise ValueError('warm-start checkpoint variant is incompatible')
        if variant == 'diffusion' and weights.get('parameterization') != DIFFUSION_PARAMETERIZATION:
            raise ValueError('warm-start DDIM checkpoint requires the current velocity parameterization')
        model.load_state_dict(weights['state_dict'])
    warm_validation = None
    if args.warm_start and getattr(args, 'diffusion_focus_stage', None):
        model.eval()
        warm_validation = {
            'validation': _evaluate(model, variant, data['val'], args.batch_size, args.seed),
            'validation_noisy': _evaluate(model, variant, data['val'], args.batch_size, args.seed, noisy=True),
        }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train = data['train']
    count = len(next(iter(train.values())))
    risk_positive_weight, extra_recovery_origins = 1., 0
    if variant == 'chunk':
        positive = (train['risk'] & train['risk_mask']).sum().clamp_min(1)
        negative = ((~train['risk']) & train['risk_mask']).sum()
        ratio = negative / positive
        risk_positive_weight = float(ratio.clamp(1., 64.))
        if args.action_layout == LOCAL_RESIDUAL_LAYOUT:
            risk_positive_weight = float(ratio.sqrt().clamp(1., 12.))
            recovery_origins = torch.nonzero((train['risk'] & train['risk_mask']).any(dim=1), as_tuple=True)[0]
            extra_recovery_origins = min(count // 3, 3 * len(recovery_origins))
    train_loss = []
    for epoch in range(args.epochs):
        model.train()
        accum = torch.zeros((), device=args.device)
        epoch_ids = torch.randperm(count, device=args.device)
        if extra_recovery_origins:
            extra = recovery_origins[torch.randint(len(recovery_origins), (extra_recovery_origins,), device=args.device)]
            epoch_ids = torch.cat((epoch_ids, extra))
            epoch_ids = epoch_ids[torch.randperm(len(epoch_ids), device=args.device)]
        for ids in epoch_ids.split(args.batch_size):
            loss = _loss(model, variant, train, ids, risk_positive_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            accum += loss.detach() * len(ids)
        train_loss.append(float(accum / len(epoch_ids)))
        if not np.isfinite(train_loss[-1]):
            raise ValueError(f'nonfinite training loss for {variant}')
        print(variant, epoch + 1, round(train_loss[-1], 6), flush=True)
    model.eval()
    if variant == 'chunk':
        clean = _recovery_decisions(model, data.get('val'), args.batch_size)
        noisy = _recovery_decisions(model, data.get('val'), args.batch_size, noisy=True)
        scores, labels, known, start = (np.concatenate(parts) for parts in zip(clean, noisy, strict=True))
        threshold = _best_confirmed_recovery_threshold(scores, labels, known, start)
        model.recovery_threshold = .65 if threshold is None else threshold
    validation = _evaluate(model, variant, data.get('val'), args.batch_size, args.seed)
    test = _evaluate(model, variant, data.get('test'), args.batch_size, args.seed)
    metrics = dict(training_loss=train_loss, validation=validation, test=test, seconds=perf_counter() - started)
    if warm_validation is not None:
        metrics['warm_start_validation'] = warm_validation
    if args.action_layout == LOCAL_RESIDUAL_LAYOUT:
        metrics['validation_noisy'] = _evaluate(model, variant, data.get('val'), args.batch_size, args.seed, noisy=True)
        metrics['test_noisy'] = _evaluate(model, variant, data.get('test'), args.batch_size, args.seed, noisy=True)
    if variant == 'chunk':
        metrics['recovery_calibration'] = dict(
            metric='validation pooled clean/noisy confirmed recovery F1',
            threshold=model.recovery_threshold, calibrated=threshold is not None,
            validation_windows=int(known.sum()), validation_positives=int((labels & known).sum()),
            assert_windows=3, clear_windows=2, max_validation_false_positive_rate=.10,
        )
        metrics['train_only_recovery_positive_weight'] = risk_positive_weight
        metrics['train_only_extra_recovery_origins_per_epoch'] = extra_recovery_origins
    return model, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--variant', default='offline', choices=('offline', 'all', *SKILL_VARIANTS))
    parser.add_argument('--action-layout', choices=(LEGACY_ACTION_LAYOUT, LOCAL_RESIDUAL_LAYOUT),
                        default=LEGACY_ACTION_LAYOUT)
    parser.add_argument('--native-demo', action='append', type=Path, default=[])
    parser.add_argument('--dagger-demo', action='append', type=Path, default=[])
    parser.add_argument('--include-online-diffusion', action='store_true',
                        help='Use verified DAgger expert labels when fitting the shared DDIM proposer.')
    parser.add_argument('--dagger-source-checkpoint', action='append', type=Path, default=[],
                        help='SHA-bind each online data source to its actual roll-in actor.')
    parser.add_argument('--stereo-demo', action='append', type=Path, default=[])
    parser.add_argument('--stereo-val', action='append', type=Path, default=[])
    parser.add_argument('--stereo-unqualified-demo', action='append', type=Path, default=[],
                        help='Admit intact synchronized native camera bytes after Kit -11; training only.')
    parser.add_argument('--stereo-unqualified-val', action='append', type=Path, default=[],
                        help='Validate with intact synchronized camera bytes from a separate Kit -11 run.')
    parser.add_argument('--holdout-board-seed', action='append', type=int, default=[])
    parser.add_argument('--warm-start', type=Path)
    parser.add_argument('--diffusion-focus-stage', choices=SKILL_STAGES,
                        help='Fit and score only the H8 windows of the selected diffusion skill.')
    parser.add_argument('--without-contact-input', action='store_true',
                        help='Zero the legacy force channels before fitting and scoring the skill.')
    parser.add_argument('--extra-validation-seed', action='append', type=int, default=[],
                        help='Move the full seed group into validation before a cold fit.')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--train-stride', type=int, default=3)
    parser.add_argument('--lr', type=float, default=8e-4)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args(argv)
    variants = SKILL_VARIANTS if args.variant == 'all' else (
        ('bc', 'chunk', 'diffusion') if args.variant == 'offline' else (args.variant,))
    if 'dagger' in variants and not args.dagger_demo:
        parser.error('DAgger requires --dagger-demo from a native learner rollout')
    if args.include_online_diffusion and ('diffusion' not in variants or not args.dagger_demo):
        parser.error('--include-online-diffusion requires a diffusion fit and native --dagger-demo')
    parent_paths = args.dagger_source_checkpoint or ([args.warm_start] if args.warm_start else [])
    if args.dagger_demo and not parent_paths:
        parser.error('--dagger-demo requires --dagger-source-checkpoint or --warm-start')
    parent_reports = [_bound_skill_checkpoint(path, args.holdout_board_seed) for path in parent_paths]
    dagger_actor_shas = {entry['sha256'] for entry in parent_reports}
    warm_start = None if args.warm_start is None else _bound_skill_checkpoint(
        args.warm_start, args.holdout_board_seed)
    if min(args.epochs, args.batch_size, args.train_stride) < 1 or not np.isfinite(args.lr) or args.lr <= 0.:
        parser.error('positive fit settings required')
    if args.diffusion_focus_stage and variants != ('diffusion',):
        parser.error('--diffusion-focus-stage requires --variant diffusion')
    if args.warm_start and len(variants) != 1:
        parser.error('warm start requires training one variant')
    if args.warm_start and args.extra_validation_seed:
        parser.error('additional calibration holdouts require a cold fit')
    if args.without_contact_input and 'stereo' in variants:
        parser.error('stereo already uses a separate sensor-only observation')
    if variants != ('stereo',) and args.manifest is None:
        parser.error('local routing skills require --manifest')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    output = ProjectPaths(PROJECT_ROOT).output(args.output)
    if output.exists():
        raise FileExistsError(output)
    checks = {
        'entrypoint': Path(__file__),
        'policy': PROJECT_ROOT / 'src/dh116/rl/routing_skills.py',
        'episode_io': PROJECT_ROOT / 'src/dh116/rl/routing_data.py',
    }
    result = dict(schema=SCHEMA, seed=args.seed, device=args.device, variants={}, action_layout=args.action_layout,
                  training_ei_excluded=list(EI_HOLDOUT), heldout_board_seeds=args.holdout_board_seed,
                  warm_start=warm_start, dagger_parent_reports=parent_reports,
                  diffusion_focus_stage=args.diffusion_focus_stage,
                  include_online_diffusion=args.include_online_diffusion,
                   without_contact_input=args.without_contact_input,
                   extra_validation_seeds=args.extra_validation_seed,
                  manifest_sha256=file_sha256(args.manifest) if args.manifest else None,
                  source_sha256={key: file_sha256(value) for key, value in checks.items()})
    loaded = {}
    output.mkdir(parents=True)
    for variant in variants:
        if variant == 'stereo':
            data, audit, sources = load_stereo_data(args.stereo_demo, args.stereo_val, args.holdout_board_seed,
                                                   stride=args.train_stride, device=args.device,
                                                   unqualified_train=args.stereo_unqualified_demo,
                                                    unqualified_val=args.stereo_unqualified_val,
                                                    action_layout=args.action_layout)
        else:
            use_online = variant in ('dagger', 'chunk') or (variant == 'diffusion' and args.include_online_diffusion)
            if use_online not in loaded:
                loaded[use_online] = load_skill_data(
                    args.manifest, args.native_demo, args.dagger_demo if use_online else [], args.holdout_board_seed,
                    stride=args.train_stride, device=args.device, dagger_actor_shas=dagger_actor_shas,
                    action_layout=args.action_layout, extra_validation_seeds=args.extra_validation_seed)
            data, audit, sources = loaded[use_online]
            if args.diffusion_focus_stage:
                stage_index = SKILL_STAGES.index(args.diffusion_focus_stage)
                filtered = {}
                for split, fields in data.items():
                    select = fields['stage'] == stage_index
                    if not select.any():
                        raise ValueError(f'no {args.diffusion_focus_stage} windows in {split}')
                    filtered[split] = {key: value[select] for key, value in fields.items()}
                    audit[split]['focused_origins'] = int(select.sum())
                    audit[split]['focused_online_origins'] = int(fields['online'][select].sum())
                data = filtered
            if args.without_contact_input:
                for split in data.values():
                    if split is not None:
                        for key in ('condition', 'noisy_condition'):
                            if key in split:
                                # Twelve legacy load channels precede L_g and the four stage bits.
                                split[key][:, -17:-5] = 0.
        print(variant, 'origins', {key: row['origins'] for key, row in audit.items()}, flush=True)
        model, metrics = _train(variant, data, args)
        checkpoint_path = output / f'{variant}.pt'
        torch.save(dict(schema=SKILL_CHECKPOINT_SCHEMA, variant=variant, action_layout=args.action_layout,
                        parameterization=DIFFUSION_PARAMETERIZATION if variant == 'diffusion' else None,
                        **({'recovery_threshold': model.recovery_threshold} if variant == 'chunk' else {}),
                        state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()}),
                   checkpoint_path)
        learner_rounds = sorted({source['parent_policy_sha256'] for source in sources if source.get('online')})
        result['variants'][variant] = dict(**metrics, data=audit, sources=sources,
            online_dagger=bool(learner_rounds), native_dagger_rounds=len(learner_rounds),
            native_dagger_parent_sha256=learner_rounds,
            checkpoint=str(checkpoint_path), checkpoint_sha256=file_sha256(checkpoint_path))
    _save_json(output / 'result.json', result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
