#!/usr/bin/env python3
"""Train DH116 fixture-local short routing skills from sealed native episodes."""

import argparse
import json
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
    SKILL_CHECKPOINT_SCHEMA,
    SKILL_STAGES,
    SKILL_VARIANTS,
    STEREO_FIELDS,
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


def _omega(poses):
    if len(poses) <= 1:
        return np.zeros((len(poses), 2, 3))
    if poses.shape[1:] == (2, 3, 3):
        matrices = poses
    elif poses.shape[1:] == (2, 4):
        matrices = Rotation.from_quat(poses.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix()
        matrices = matrices.reshape(len(poses), 2, 3, 3)
    else:
        raise ValueError('invalid recorded wrist attitude shape')
    change = matrices[1:] @ matrices[:-1].swapaxes(-1, -2)
    velocity = Rotation.from_matrix(change.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 2, 3) * 60.
    return np.pad(velocity, ((1, 0), (0, 0), (0, 0)))


def prepare_skill_windows(metadata, samples, *, stride=1, online=False):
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

    centers, axes = [], []
    for index in selected:
        info, slot = samples['fixtures'][index], fixture[index]
        subgoal = subgoals[index]
        pose = info['poses'].get(slot)
        centers.append(subgoal['center_xyz_m'] if pose is None else pose[0])
        axes.append(info['axes'].get(slot, subgoal['bore_axis_xyz']))
    centers, axes = np.asarray(centers), np.asarray(axes)
    frame = world_to_fixture_frame(centers, axes)
    features = {
        key: np.asarray(samples[key])[selected] for key in
        ('nodes_xyz', 'nodes_vel', 'wrist_pos', 'wrist_rot', 'active_q')
    }
    features['wrist_angular_vel'] = _omega(np.asarray(samples['wrist_rot']))[selected]
    for field, shape in (('per_finger_n', (2, 5)), ('palm_n', (2,))):
        values = samples[field]
        if values is None:
            raise ValueError('privileged baselines require recorded contact channels')
        features[field] = np.asarray(values)[selected].reshape(len(selected), *shape)
    material = np.array([metadata['radius'], metadata['Lg']], dtype=np.float32)
    features['material'] = np.broadcast_to(material, (len(selected), 2))
    condition = skill_condition(features, center_m=centers, axis_xyz=axes, stage=stages[selected])

    actions = world_to_fixture_action(samples['expert_action'][indices], frame[:, None]).astype(np.float32)
    events = np.array([
        (bool(recovery) and (t == 0 or recovery != samples['recovery'][t - 1]))
        or (bool(samples['failure'][t]) and samples['failure'][t] not in (
            'left_anchor_slip_exceeded', 'left_anchor_slip_unverified',
        ))
        for t, recovery in enumerate(samples['recovery'])
    ])
    # Dwell before a recovery or failed/replanned step is directly supervised.
    incident = events[indices] | (stages[indices] == 'regrasp_and_recover')
    risk = np.logical_or.accumulate(incident & risk_mask, axis=1)
    return dict(condition=condition, actions=actions, mask=mask, risk=risk, risk_mask=risk_mask,
                online=np.full(len(selected), online, dtype=bool), stage=np.argmax(
                    stages[selected, None] == np.array(SKILL_STAGES), axis=1))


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


def load_skill_data(manifest, native, dagger, holdout_seeds, *, stride, device, dagger_actor_shas=()):
    manifest = manifest.resolve()
    rows = verify_routing_manifest(manifest)['episodes']
    holdout_groups = {_base_group(row) for row in rows if row['split'] in ('val', 'test')}
    episodes = {'train': [], 'val': [], 'test': []}
    sources = []
    used = set()
    native_rows = {}
    for row in rows:
        split = row['split']
        if split == 'train' and (_heldout_ei(row['EI']) or row['seed'] in holdout_seeds):
            continue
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
                if (policy['policy'] not in ('bc', 'dagger', 'chunk')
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
                                             online=online)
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


def load_stereo_data(train, val, holdout_seeds, *, stride, device, unqualified_train=()):
    partitions, audit, sources = {}, {}, []
    groups = {'train': set(), 'val': set()}
    for split, receipts in (('train', train), ('val', val)):
        tables = []
        inputs = [(path, False) for path in receipts]
        if split == 'train':
            inputs.extend((path, True) for path in unqualified_train)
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
                    if allowed != set(sample.files):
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
        actions, aux = model(inputs)
        loss_action = F.smooth_l1_loss(actions[:, 0], data['expert_local_action'][ids], beta=0.15)
        loss_force = F.smooth_l1_loss(aux, data['contact_target'][ids].clamp(0, 30).log1p())
        return loss_action + 0.10 * loss_force
    x, target, mask = data['condition'][ids], data['actions'][ids], data['mask'][ids]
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
        # Runtime exposes the unweighted sigmoid as a score, not a calibrated probability.
        risk_mask = data['risk_mask'][ids, :horizon]
        weights = (1. + (risk_positive_weight - 1.) * risk) * risk_mask
        total = total + 0.22 * (losses * weights).sum() / weights.sum().clamp_min(1)
    return total


@torch.inference_mode()
def _evaluate(model, variant, data, batch_size, seed):
    if data is None:
        return None
    count = len(next(iter(data.values())))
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
    predicted_risk, measured_risk = [], []
    for ids in torch.arange(count, device=next(iter(data.values())).device).split(batch_size):
        if variant == 'stereo':
            action, aux = model({key: data[key][ids] for key in STEREO_FIELDS})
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
    else:
        result['masked_chunk_mae'] = float(torch.cat(clipped_error).sum() / torch.cat(mass).sum().clamp_min(1))
    if predicted_risk:
        prediction, target = torch.cat(predicted_risk), torch.cat(measured_risk)
        result['recovery_head'] = dict(tuples=len(target), positive=int(target.sum()),
                                       predicted=int(prediction.sum()), true_positive=int((prediction & target).sum()))
    return result


def _train(variant, data, args):
    started = perf_counter()
    model = make_routing_skill(variant).to(args.device)
    if args.warm_start:
        weights = torch.load(args.warm_start, map_location=args.device, weights_only=True)
        allowed = (variant, 'bc') if variant == 'dagger' else (variant,)
        if weights.get('schema') != SKILL_CHECKPOINT_SCHEMA or weights.get('variant') not in allowed:
            raise ValueError('warm-start checkpoint variant is incompatible')
        if variant == 'diffusion' and weights.get('parameterization') != DIFFUSION_PARAMETERIZATION:
            raise ValueError('warm-start DDIM checkpoint requires the current velocity parameterization')
        model.load_state_dict(weights['state_dict'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train = data['train']
    count = len(next(iter(train.values())))
    risk_positive_weight = 1.
    if variant == 'chunk':
        positive = (train['risk'] & train['risk_mask']).sum().clamp_min(1)
        negative = ((~train['risk']) & train['risk_mask']).sum()
        risk_positive_weight = float((negative / positive).clamp(1., 64.))
    train_loss = []
    for epoch in range(args.epochs):
        model.train()
        accum = torch.zeros((), device=args.device)
        for ids in torch.randperm(count, device=args.device).split(args.batch_size):
            loss = _loss(model, variant, train, ids, risk_positive_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            accum += loss.detach() * len(ids)
        train_loss.append(float(accum / count))
        if not np.isfinite(train_loss[-1]):
            raise ValueError(f'nonfinite training loss for {variant}')
        print(variant, epoch + 1, round(train_loss[-1], 6), flush=True)
    model.eval()
    validation = _evaluate(model, variant, data.get('val'), args.batch_size, args.seed)
    test = _evaluate(model, variant, data.get('test'), args.batch_size, args.seed)
    metrics = dict(training_loss=train_loss, validation=validation, test=test, seconds=perf_counter() - started)
    if variant == 'chunk':
        metrics['train_only_recovery_positive_weight'] = risk_positive_weight
    return model, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--variant', default='offline', choices=('offline', 'all', *SKILL_VARIANTS))
    parser.add_argument('--native-demo', action='append', type=Path, default=[])
    parser.add_argument('--dagger-demo', action='append', type=Path, default=[])
    parser.add_argument('--dagger-source-checkpoint', action='append', type=Path, default=[],
                        help='SHA-bind each online data source to its actual roll-in actor.')
    parser.add_argument('--stereo-demo', action='append', type=Path, default=[])
    parser.add_argument('--stereo-val', action='append', type=Path, default=[])
    parser.add_argument('--stereo-unqualified-demo', action='append', type=Path, default=[],
                        help='Admit intact synchronized native camera bytes after Kit -11; training only.')
    parser.add_argument('--holdout-board-seed', action='append', type=int, default=[])
    parser.add_argument('--warm-start', type=Path)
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
    parent_paths = args.dagger_source_checkpoint or ([args.warm_start] if args.warm_start else [])
    if args.dagger_demo and not parent_paths:
        parser.error('--dagger-demo requires --dagger-source-checkpoint or --warm-start')
    parent_reports = [_bound_skill_checkpoint(path, args.holdout_board_seed) for path in parent_paths]
    dagger_actor_shas = {entry['sha256'] for entry in parent_reports}
    warm_start = None if args.warm_start is None else _bound_skill_checkpoint(
        args.warm_start, args.holdout_board_seed)
    if min(args.epochs, args.batch_size, args.train_stride) < 1 or not np.isfinite(args.lr) or args.lr <= 0.:
        parser.error('positive fit settings required')
    if args.warm_start and len(variants) != 1:
        parser.error('warm start requires training one variant')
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
    result = dict(schema=SCHEMA, seed=args.seed, device=args.device, variants={},
                  training_ei_excluded=list(EI_HOLDOUT), heldout_board_seeds=args.holdout_board_seed,
                  warm_start=warm_start, dagger_parent_reports=parent_reports,
                  manifest_sha256=file_sha256(args.manifest) if args.manifest else None,
                  source_sha256={key: file_sha256(value) for key, value in checks.items()})
    loaded = {}
    output.mkdir(parents=True)
    for variant in variants:
        if variant == 'stereo':
            data, audit, sources = load_stereo_data(args.stereo_demo, args.stereo_val, args.holdout_board_seed,
                                                   stride=args.train_stride, device=args.device,
                                                   unqualified_train=args.stereo_unqualified_demo)
        else:
            use_online = variant in ('dagger', 'chunk')
            if use_online not in loaded:
                loaded[use_online] = load_skill_data(
                    args.manifest, args.native_demo, args.dagger_demo if use_online else [], args.holdout_board_seed,
                    stride=args.train_stride, device=args.device, dagger_actor_shas=dagger_actor_shas)
            data, audit, sources = loaded[use_online]
        print(variant, 'origins', {key: row['origins'] for key, row in audit.items()}, flush=True)
        model, metrics = _train(variant, data, args)
        checkpoint_path = output / f'{variant}.pt'
        torch.save(dict(schema=SKILL_CHECKPOINT_SCHEMA, variant=variant,
                        parameterization=DIFFUSION_PARAMETERIZATION if variant == 'diffusion' else None,
                        state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()}),
                   checkpoint_path)
        result['variants'][variant] = dict(**metrics, data=audit, sources=sources,
            online_dagger=variant in ('chunk', 'dagger') and bool(args.dagger_demo),
            checkpoint=str(checkpoint_path), checkpoint_sha256=file_sha256(checkpoint_path))
    _save_json(output / 'result.json', result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
