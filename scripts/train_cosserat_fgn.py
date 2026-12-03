"""Train and evaluate causal 60 Hz Cosserat-FGN forecasts from sealed routing episodes."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
import torch

from dh116.env.contracts import PROJECT_ROOT, ProjectPaths
from dh116.env.routing import preset_routing_boards, random_routing_micro_board
from dh116.rl.routing import (
    LEFT_POWER_POCKET_LOCAL_M, LINK_PAD_OFFSETS_M, RIGHT_PINCH_POCKET_LOCAL_M, _left_anchor_slip_limit_m,
)
from dh116.rl.routing_data import CONTROL_HZ, load_routing_episode, verify_routing_manifest


CHECKPOINT_SCHEMA = 'dh116-cosserat-fgn-checkpoint-v1'
METRICS_SCHEMA = 'dh116-cosserat-fgn-offline-v1'
MODEL_VARIANTS = ('data', 'no_material', 'full')
BASELINES = dict(cv='A', data='B', no_material='C', full='D')
CONTACT_MODES = ('establish', 'hold', 'slip', 'release')
TOPOLOGY_EVENTS = ('peg_0', 'peg_1', 'peg_2', 'bore_0', 'bore_1')
FAILURE_EVENTS = ('finger_residual', 'palm_residual', 'wire_rollback', 'anchor_slip', 'fixture_snag')
REPORT_HORIZONS = (1, 5, 10)
RISK_STAGES = ('route_peg', 'thread_send')
PAD_NAMES = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')
HANDS = ('left', 'right')
ANCHOR_STAGES = {'dual_handoff_lift', 'terminal_regrasp', 'whole_wire_lift', 'route_peg',
                 'thread_send', 'thread_bypass', 'thread_receive', 'thread_pull'}
GRIP_LOAD_N = 0.15
CONTACT_SLIP_M = 0.0005
GRAVITY_M_S2 = 9.81


@dataclass(frozen=True)
class Episode:
    """Per-frame streams after one independent native episode has been verified."""

    state: dict
    action: np.ndarray
    future: dict
    exposure_slot: np.ndarray
    measurements: dict
    stages: np.ndarray | None = None


def _quat_wxyz(rotation):
    return rotation.as_quat()[..., [3, 0, 1, 2]]


def _wrist_motion(wrist_rot):
    count = len(wrist_rot)
    if wrist_rot.ndim == 4:
        rotations = Rotation.from_matrix(wrist_rot.reshape(-1, 3, 3))
    else:
        rotations = Rotation.from_quat(wrist_rot[..., [1, 2, 3, 0]].reshape(-1, 4))
    quats = _quat_wxyz(rotations).astype(np.float32).reshape(count, 2, 4)
    angular = np.zeros((count, 2, 3), dtype=np.float32)
    if count > 1:
        angular[1:] = (
            (rotations[2:] * rotations[:-2].inv()).as_rotvec().reshape(count - 1, 2, 3) * CONTROL_HZ
        )
    return quats, angular, rotations.as_matrix().reshape(count, 2, 3, 3)


def _optional_array(value, count, shape, default=0.0):
    result = np.full((count, *shape), default, dtype=np.float32)
    if value is None or value.shape != result.shape:
        return result, np.zeros((count, *shape), dtype=bool)
    present = np.isfinite(value)
    return np.where(present, value, result), present


def _nearest_material(nodes, rest, query, reference=None):
    segments = np.diff(nodes, axis=1)
    offsets = query[:, None] - nodes[:, :-1]
    norm2 = np.maximum(np.sum(segments * segments, axis=2), 1e-12)
    fraction = np.clip(np.sum(offsets * segments, axis=2) / norm2, 0.0, 1.0)
    stations = rest[:, :-1] + fraction * np.diff(rest, axis=1)
    distances = np.sum((offsets - fraction[..., None] * segments) ** 2, axis=2)
    if reference is not None:
        valid = np.abs(stations - reference) <= 0.075001
        distances = np.where(valid | ~valid.any(axis=1, keepdims=True), distances, np.inf)
    nearest = distances.argmin(axis=1)
    return stations[np.arange(len(nodes)), nearest].astype(np.float32)


def _fixture_frames(defaults, fixtures):
    frames = np.broadcast_to(defaults, (len(fixtures), 6, 13)).copy()
    for t, row in enumerate(fixtures):
        for j, slot in enumerate(TOPOLOGY_EVENTS, start=1):
            if frames[t, j, 6] < 0:
                continue
            pose = (row['poses'] or {}).get(slot)
            if pose is not None:
                frames[t, j, :3] = pose[0]
            axis = (row['axes'] or {}).get(slot)
            if axis is not None:
                frames[t, j, 3:6] = np.asarray(axis) / np.linalg.norm(axis)
            required_side = (row['peg_side'] or {}).get(slot)
            if required_side in ('above', 'below'):
                frames[t, j, 7] = 1 if required_side == 'above' else -1
    return frames


def _bore_exposure(nodes, fixture, wire_radius):
    """Vectorized single outward crossing and physical arc length past the exit face."""
    local = nodes.astype(np.float64) - fixture[:, None, :3]
    axis = fixture[:, None, 3:6]
    axial = np.sum(local * axis, axis=2)
    half_t = fixture[:, 10]
    center_hits = (axial[:, :-1] < 0.0) != (axial[:, 1:] < 0.0)
    exit_hits = (axial[:, :-1] < half_t[:, None]) & (axial[:, 1:] >= half_t[:, None])
    frame = np.arange(len(nodes))
    i, j = center_hits.argmax(axis=1), exit_hits.argmax(axis=1)
    axial_delta = np.diff(axial, axis=1)
    segments = np.diff(local, axis=1)
    center_frac = -axial[frame, i] / np.maximum(axial_delta[frame, i], 1e-12)
    radial = local[frame, i] + center_frac[:, None] * segments[frame, i]
    radial = radial - np.sum(radial * axis[:, 0], axis=1, keepdims=True) * axis[:, 0]
    margin = fixture[:, 8] - (np.linalg.norm(radial, axis=1) + wire_radius)
    threaded = ((center_hits.sum(axis=1) == 1) & (axial_delta[frame, i] > 0.0) & (margin >= -0.0005)
                & (axial[:, -1] > half_t) & (exit_hits.sum(axis=1) == 1))
    exit_frac = (half_t - axial[frame, j]) / np.maximum(axial_delta[frame, j], 1e-12)
    length = np.linalg.norm(segments, axis=2)
    past_exit = np.cumsum(length[:, ::-1], axis=1)[:, ::-1][frame, j] - exit_frac * length[frame, j]
    return np.where(threaded, past_exit, 0.0).astype(np.float32)


def _hand_observations(samples, wrist_rot, wrist_matrix, fixtures):
    count = len(wrist_rot)
    wrist = samples['wrist_pos']
    fingers, finger_seen = _optional_array(samples['per_finger_n'], count, (2, 5))
    palms, palm_seen = _optional_array(samples['palm_n'], count, (2,))
    poses, pose_seen = _optional_array(samples['pad_poses'], count, (2, 6, 7))
    pose_seen = pose_seen.all(axis=-1) & (np.linalg.norm(poses[..., 3:], axis=-1) > 1e-8)
    fallback = np.concatenate((wrist, wrist_rot), axis=2)[:, :, None, :]
    poses = np.where(pose_seen[..., None], poses, fallback)
    normals = np.zeros((count, 2, 6, 3), dtype=np.float32)
    normal_count = 0
    names = {f'{hand}.{pad}': (h, p) for h, hand in enumerate(HANDS) for p, pad in enumerate(PAD_NAMES)}
    for t, contacts in enumerate(samples['contact_normal'] or ()):
        if isinstance(contacts, dict):
            for name, vec in contacts.items():
                if name in names and vec is not None:
                    h, p = names[name]
                    normals[t, h, p] = vec
                    normal_count += 1

    loads = np.concatenate((fingers, palms[..., None]), axis=2)
    load_seen = np.concatenate((finger_seen, palm_seen[..., None]), axis=2)
    known_hand = load_seen.all(axis=2)
    loaded = (loads.sum(axis=2) >= GRIP_LOAD_N) & known_hand
    left_pocket = wrist[:, 0] + wrist_matrix[:, 0] @ LEFT_POWER_POCKET_LOCAL_M
    right_pocket = wrist[:, 1] + wrist_matrix[:, 1] @ RIGHT_PINCH_POCKET_LOCAL_M
    pad_xyz = poses[..., :3].copy()
    pad_xyz_mask = np.zeros_like(pose_seen)
    for h, hand in enumerate(HANDS):
        for p in (0, 1, 5):
            pose = poses[:, h, p]
            off = LINK_PAD_OFFSETS_M[hand][PAD_NAMES[p]][1]
            pad_rot = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
            pad_xyz[:, h, p] += pad_rot.apply(off)
            pad_xyz_mask[:, h, p] = pose_seen[:, h, p] & load_seen[:, h, p]

    both_right_pads = pose_seen[:, 1, :2].all(axis=1)
    pinch_mid = pad_xyz[:, 1, :2].mean(axis=1)
    right_pocket = np.where(both_right_pads[:, None], pinch_mid, right_pocket)
    nodes, rest = samples['nodes_xyz'], samples['rest_material_s']
    stations = np.stack((_nearest_material(nodes, rest, left_pocket),
                         _nearest_material(nodes, rest, right_pocket)), axis=1)
    anchor_xyz = np.zeros((count, 3), dtype=np.float32)
    anchor_seen = np.zeros(count, dtype=bool)
    trusted = np.flatnonzero(loaded[:, 0] & np.isin(samples['stage'], tuple(ANCHOR_STAGES)))
    if len(trusted):
        from dh116.rl.routing_mpc import pocket_anchor

        first = int(trusted[0])
        reference, pocket_local = pocket_anchor(nodes[first], rest[first], wrist[first, 0], wrist_rot[first, 0])
        anchor_xyz[first:] = wrist[first:, 0] + wrist_matrix[first:, 0] @ pocket_local
        anchor_seen[first:] = loaded[first:, 0]
        stations[first:, 0] = _nearest_material(nodes[first:], rest[first:], anchor_xyz[first:], reference)
    anchor_s = np.where(anchor_seen, stations[:, 0], -1.0)
    anchor_xyz[~anchor_seen] = 0.0

    previous = np.vstack((np.zeros((1, 2), dtype=bool), loaded[:-1]))
    stable_station = np.vstack((np.ones((1, 2), dtype=bool), np.abs(np.diff(stations, axis=0)) <= CONTACT_SLIP_M))
    modes = np.where(loaded, np.where(previous, np.where(stable_station, 1, 2), 0), 3)
    motion_known = known_hand & np.vstack((known_hand[:1], known_hand[:-1]))
    state = dict(
        wrist_pos=wrist, wrist_rot=wrist_rot, active_q=samples['active_q'].reshape(count, 2, 6),
        pad_poses=poses, pad_contact_xyz=pad_xyz, per_finger_n=fingers, palm_n=palms, contact_normal=normals,
        anchor_s=anchor_s, anchor_xyz=anchor_xyz,
    )
    future = dict(
        contact_mode=modes, contact_mode_mask=motion_known, anchor_xyz=anchor_xyz,
        anchor_xyz_mask=anchor_seen, pad_xyz=pad_xyz, pad_xyz_mask=pad_xyz_mask, pad_loads=loads,
    )
    measured = dict(digit_load_values=int(finger_seen.sum()), palm_load_values=int(palm_seen.sum()),
                    pad_poses=int(pose_seen.sum()), pad_normal_values=normal_count,
                    trusted_anchor_frames=int(anchor_seen.sum()), fixture_frames=len(fixtures))
    return state, future, measured


def _event_labels(samples, fixtures, anchor_s):
    n = len(fixtures)
    topology = np.zeros((n, len(TOPOLOGY_EVENTS)), dtype=np.float32)
    topology_mask = np.zeros_like(topology, dtype=bool)
    direction = np.zeros_like(topology, dtype=np.int64)
    failure = np.zeros((n, len(FAILURE_EVENTS)), dtype=np.float32)
    failure_mask = np.zeros_like(failure, dtype=bool)
    prev_peg = np.zeros(3, dtype=bool)
    seen_crossings, seen_rollback = set(), set()
    rim_windows = 0
    previous_retry = False
    modes = samples['contact_mode'] or [None] * n
    for t, (row, stage, subgoal, mode, reason, recovery) in enumerate(zip(
        samples['fixtures'], samples['stage'], samples['subgoal'], modes, samples['failure'], samples['recovery'],
    )):
        goal = subgoal.get('fixture_id') if isinstance(subgoal, dict) else None
        for j, slot in enumerate(TOPOLOGY_EVENTS[:3]):
            record = (row['compliance'] or {}).get(slot, {})
            passed = record.get('passed')
            if fixtures[t, j + 1, 6] != 1 or type(passed) is not bool:
                continue
            topology_mask[t, j] = True
            side = (row['peg_side'] or {}).get(slot)
            if stage == 'route_peg' and goal == slot and passed and not prev_peg[j]:
                topology[t, j] = 1.0
                direction[t, j] = int(side == 'above') if side in ('above', 'below') else -1
            prev_peg[j] = passed
        crossings = row['crossing_events']
        if isinstance(crossings, list):
            topology_mask[t, 3:] = fixtures[t, 4:, 6] == 2
            for event in crossings:
                slot = event.get('slot')
                key = (slot, event.get('sim_time_s'))
                if slot in ('bore_0', 'bore_1') and key not in seen_crossings:
                    j = TOPOLOGY_EVENTS.index(slot)
                    if topology_mask[t, j]:
                        topology[t, j], direction[t, j] = 1.0, 1
                    seen_crossings.add(key)

        in_bypass = stage == 'thread_bypass'
        if in_bypass and mode in ('finger_residual', 'palm_residual', 'fixture_snag', 'unloaded'):
            failure_mask[t, [0, 1, 4]] = True
            if mode != 'unloaded':
                failure[t, FAILURE_EVENTS.index(mode)] = 1.0
        failure_mask[t, 2] = in_bypass
        for event in recovery if isinstance(recovery, list) else ():
            key = (event.get('sim_time_s'), event.get('slot'))
            if event.get('cause') == 'wire_rollback' and key not in seen_rollback:
                failure[t, 2] = 1.0
                failure_mask[t, 2] = True
                seen_rollback.add(key)
        loads = row.get('fixture_loads_n')
        if isinstance(loads, dict) and goal in loads and stage in RISK_STAGES:
            load_n = loads[goal]
            j = TOPOLOGY_EVENTS.index(goal) if goal in TOPOLOGY_EVENTS else -1
            if j >= 0 and isinstance(load_n, (float, int)) and math.isfinite(load_n):
                failure_mask[t, 4] = True
                if stage == 'route_peg' and j < 3:
                    passed = (row['compliance'] or {}).get(goal, {}).get('passed')
                    failure[t, 4] = float(load_n >= 0.55 and passed is False)
                elif stage == 'thread_send' and j >= 3:
                    fixture = fixtures[t, j + 1]
                    offset = samples['nodes_xyz'][t, -1] - fixture[:3]
                    axis = fixture[3:6] / max(np.linalg.norm(fixture[3:6]), 1e-12)
                    axial = float(offset @ axis)
                    radial = np.linalg.norm(offset - axial * axis)
                    bound = load_n >= 0.55 and -0.015 <= axial <= -0.002 and radial >= 0.0055
                    rim_windows = rim_windows + 1 if bound else 0
                    retry = row.get('rim_retry')
                    if isinstance(retry, dict):
                        retry = (retry.get('used') or retry.get('active')
                                 or retry.get('target_feed_m') is not None)
                    retry = bool(retry)
                    failure[t, 4] = float(rim_windows == 4 or (retry and not previous_retry))
                    previous_retry = retry
        if stage != 'thread_send':
            rim_windows = 0
            previous_retry = False
        if isinstance(reason, str):
            if stage == 'route_peg' and reason.startswith(('peg_routing_failed', 'right_pinch_lost_during_peg_route')):
                failure[t, 4] = 1.0
                failure_mask[t, 4] = True
            if 'wire_rollback' in reason:
                failure[t, 2] = 1.0
                failure_mask[t, 2] = True
            if reason == 'bypass_no_clear_wrist_path':
                failure[t, 4] = 1.0
                failure_mask[t, 4] = True

    # The archived terminal qualification label is downstream of the physical
    # slip. Timestamp the first observable crossing of the fixed reference
    # instead, and stop assigning negatives after the event has already happened.
    anchor_seen = np.flatnonzero(anchor_s >= 0.0)
    failure_mask[anchor_seen, 3] = True
    if len(anchor_seen):
        onset = anchor_seen[np.abs(anchor_s[anchor_seen] - anchor_s[anchor_seen[0]]) > _left_anchor_slip_limit_m()]
        if len(onset):
            failure[onset[0], 3] = 1.0
            failure_mask[onset[0] + 1:, 3] = False

    return dict(topology_events=topology, topology_events_mask=topology_mask, topology_direction=direction,
                failure_events=failure, failure_events_mask=failure_mask)


def prepare_episode(metadata, samples, fixture_defaults):
    """Convert native v1 channels while preserving per-frame provenance and fixture order."""
    nodes = samples['nodes_xyz']
    n, v, _ = nodes.shape
    fixtures = _fixture_frames(fixture_defaults, samples['fixtures'])
    wrist_rot, angular, matrices = _wrist_motion(samples['wrist_rot'])
    hand, future, measurements = _hand_observations(samples, wrist_rot, matrices, fixtures)

    tangents = samples['tangent']
    if tangents.shape[1] == v - 1:
        interior = 0.5 * (tangents[:, :-1] + tangents[:, 1:])
        tangents = np.concatenate((tangents[:, :1], interior, tangents[:, -1:]), axis=1)
    tangent_norm = np.linalg.norm(tangents, axis=-1, keepdims=True)
    future.update(positions=nodes, tangents=tangents / np.maximum(tangent_norm, 1e-12),
                  tangents_mask=tangent_norm[..., 0] > 1e-8)
    future.update(_event_labels(samples, fixtures, hand['anchor_s']))
    # The v1 manifest identifies EI and gravity length, so the implied line
    # density is recoverable. Unknown GJ is a zero sentinel and twist is masked.
    radius, lg, ei = (metadata[k] for k in ('radius', 'Lg', 'EI'))
    material = np.array([radius, lg, ei, 0.0, ei / (GRAVITY_M_S2 * lg ** 3)], dtype=np.float32)
    state = dict(nodes_xyz=nodes, nodes_vel=samples['nodes_vel'], rest_material_s=samples['rest_material_s'],
                 wrist_angular_vel=angular, fixtures=fixtures,
                 material=np.broadcast_to(material, (n, len(material))), **hand)

    is_bore = fixtures[:, 4:, 6] == 2
    exposure = np.zeros((n, 2), dtype=np.float32)
    unique_slot = np.where(is_bore.sum(axis=1) == 1, is_bore.argmax(axis=1), -1)
    slot_by_goal = {'bore_0': 0, 'bore_1': 1}
    selected_slot = np.asarray([slot_by_goal.get(goal.get('fixture_id'), -1) if isinstance(goal, dict) else -1
                                for goal in samples['subgoal']])
    exposure_slot = np.where(selected_slot >= 0, selected_slot, unique_slot)
    for j in range(2):
        active = is_bore[:, j]
        if np.any(active):
            exposure[active, j] = _bore_exposure(nodes[active], fixtures[active, j + 4], radius)
    future.update(exposure=exposure, exposure_mask=is_bore)
    return Episode(state, samples['action_24d'], future, exposure_slot, measurements, np.asarray(samples['stage']))


class RoutingWindows:
    """Gather causal forecast origins and labels wholly within one episode."""

    def __init__(self, episodes):
        lengths = [len(e.action) for e in episodes]
        self.stops = np.cumsum(lengths)
        self.starts = np.concatenate(([0], self.stops[:-1]))
        self.stop_by_frame = np.repeat(self.stops, lengths)
        self.episode_by_frame = np.repeat(np.arange(len(episodes)), lengths)
        self.state = {key: np.concatenate([e.state[key] for e in episodes]) for key in episodes[0].state}
        self.future = {key: np.concatenate([e.future[key] for e in episodes]) for key in episodes[0].future}
        self.actions = np.concatenate([e.action for e in episodes])
        self.exposure_slot = np.concatenate([e.exposure_slot for e in episodes])
        self.stages = np.concatenate([
            np.full(len(e.action), '') if e.stages is None else e.stages for e in episodes
        ])

    def hard_origins(self, origins, horizon):
        stamps = origins[:, None] + np.arange(1, horizon + 1)
        end = self.stop_by_frame[origins, None]
        hard = self.future['failure_events'][np.minimum(stamps, end - 1), 3:5].any(axis=-1)
        return origins[np.isin(self.stages[origins], RISK_STAGES) & (hard & (stamps < end)).any(axis=1)]

    def indices(self, stride=1, offset=0, *, enrich=False):
        origins = np.concatenate([np.arange(start + offset, stop - 1, stride)
                                  for start, stop in zip(self.starts, self.stops)])
        if enrich:
            topology = self.future['topology_events'].any(axis=1)
            failure = self.future['failure_events']
            palm = failure[:, 1] > 0
            palm_onset = palm & ~np.r_[False, palm[:-1]]
            rare = np.flatnonzero(topology | failure[:, 2:].any(axis=1) | palm_onset)
            dense = (rare[:, None] - np.array([1, 4, 9])).reshape(-1)
            episode_starts = np.repeat(self.starts[self.episode_by_frame[rare]], 3)
            origins = np.unique(np.concatenate((origins, dense[dense >= episode_starts])))
        return origins

    def batch(self, indices, *, horizon, device, action_chunk=False):
        origins = np.asarray(indices, dtype=np.int64)
        if np.any(origins < 0) or np.any(origins >= len(self.actions)):
            raise IndexError('routing forecast origin outside dataset')
        stamps = origins[:, None] + np.arange(1, horizon + 1)
        end = self.stop_by_frame[origins, None]
        valid = stamps < end
        stamps = np.minimum(stamps, end - 1)
        state = {key: value[origins] for key, value in self.state.items()}
        target = {key: value[stamps] for key, value in self.future.items()}
        target['valid'] = valid
        anchor = state['anchor_s']
        target['anchor_drift'] = self.state['anchor_s'][stamps] - anchor[:, None]
        target['anchor_drift_mask'] = target['anchor_xyz_mask'] & (anchor[:, None] >= 0.0)
        target['anchor_xyz_mask'] = target['anchor_drift_mask']
        selected_slot = self.exposure_slot[origins, None]
        batch_row = np.arange(len(origins))[:, None]
        horizon_col = np.arange(horizon)[None]
        for key in ('exposure', 'exposure_mask'):
            target[key] = target[key][batch_row, horizon_col, np.maximum(selected_slot, 0)]
        target['exposure_mask'] &= selected_slot >= 0

        # Event heads forecast occurrence by h. Force residuals and contact modes
        # are measured at h. Distinct signed events within the window are ambiguous.
        hit = target['topology_events'].astype(bool) & valid[..., None]
        signed = target['topology_direction']
        positive = np.logical_or.accumulate(hit & (signed == 1), axis=1)
        negative = np.logical_or.accumulate(hit & (signed == 0), axis=1)
        target['topology_direction'] = positive.astype(np.int64)
        target['topology_direction_mask'] = positive ^ negative
        target['topology_events'] = np.maximum.accumulate(hit, axis=1).astype(np.float32)
        target['topology_events_mask'] = np.logical_or.accumulate(
            target['topology_events_mask'] & valid[..., None], axis=1,
        )
        target['failure_events'][:, :, 2:] = np.maximum.accumulate(
            target['failure_events'][:, :, 2:] * valid[..., None], axis=1,
        )
        target['failure_events_mask'][:, :, 2:] = np.logical_or.accumulate(
            target['failure_events_mask'][:, :, 2:] & valid[..., None], axis=1,
        )

        for name in tuple(target):
            if name.endswith('_mask'):
                ndim = target[name].ndim
                target[name] &= valid.reshape(*valid.shape, *((1,) * (ndim - 2)))
        state_tensor = {key: torch.as_tensor(value, device=device) for key, value in state.items()}
        target_tensor = {key: torch.as_tensor(value, device=device) for key, value in target.items()}
        action_stamps = np.minimum(origins[:, None] + np.arange(horizon), end - 1) if action_chunk else origins
        return state_tensor, torch.as_tensor(self.actions[action_stamps], device=device), target_tensor


def rank_auc(labels, probabilities):
    """Tie-aware Mann-Whitney AUROC or null if a class is absent."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = rankdata(probabilities, method='average')
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _support(labels, mask, names):
    positives = np.sum((labels > 0) & mask, axis=0)
    negatives = np.sum((labels == 0) & mask, axis=0)
    return {name: dict(positive=int(p), negative=int(n)) for name, p, n in zip(names, positives, negatives)}


def _split_audit(rows, data, measurements):
    success = sum(row['success'] for row in rows)
    contact_mask = data.future['contact_mode_mask']
    contacts = data.future['contact_mode']
    contact = {hand: {mode: int(((contacts[:, h] == i) & contact_mask[:, h]).sum())
                      for i, mode in enumerate(CONTACT_MODES)} for h, hand in enumerate(HANDS)}
    labels = {}
    for key, names in (('topology_events', TOPOLOGY_EVENTS), ('failure_events', FAILURE_EVENTS)):
        raw = data.future[key]
        mask = data.future[key + '_mask']
        counts = _support(raw, mask, names)
        for i, name in enumerate(names):
            positive_episodes = data.episode_by_frame[(raw[:, i] > 0) & mask[:, i]]
            counts[name]['positive_episodes'] = int(np.unique(positive_episodes).size)
        labels[key] = counts
    return dict(
        episodes=len(rows), completed_successfully=success, frames=len(data.actions),
        usable_origins_by_horizon={h: sum(max(0, row['sample_count'] - h) for row in rows) for h in REPORT_HORIZONS},
        groups=len({(row['board'], row['wire_spec'], row['seed']) for row in rows}),
        capture_failures=dict(Counter(row['failure'] for row in rows if row['failure'])),
        measurements={key: sum(record[key] for record in measurements) for key in measurements[0]},
        contact_mode=contact, **labels,
        members=[{key: row[key] for key in ('episode_id', 'sha256', 'board', 'EI', 'tilt', 'seed',
                                           'env_id', 'wire_spec', 'hard_holdout', 'sample_count', 'success')}
                 for row in rows],
    )


def _recorded_routing_board(board_name, first_fixture_row, presets):
    if board_name in presets:
        return presets[board_name]
    family, _, random_suffix = board_name.partition('@micro-')
    match = re.fullmatch(r'([12])-(0|[1-9][0-9]*)', random_suffix)
    if match is None:
        raise ValueError(f'unknown routing board {board_name!r}')
    count, seed = map(int, match.groups())
    poses = first_fixture_row['poses'] or {}
    axes = first_fixture_row['axes'] or {}
    recorded_axis = np.asarray(axes.get('bore_0'))
    if recorded_axis.shape != (3,):
        raise ValueError(f'missing recorded bore axis for {board_name!r}')
    for profile in ('compact_v3', 'tabletop_v2', 'legacy'):
        board = random_routing_micro_board(seed, fixture_count=count, angle_profile=profile)
        bore = board.bores[0].bore
        if board.name != family or not np.allclose(recorded_axis, bore.frame[:, 1], atol=1e-6, rtol=0.):
            continue
        centers = {board.bores[0].slot: bore.center_m, **{peg.slot: peg.center_m for peg in board.pegs}}
        if all(slot in poses and np.allclose(poses[slot][0], center, atol=1e-6, rtol=0.)
               for slot, center in centers.items()):
            return board
    raise ValueError(f'recorded fixture geometry does not match routing micro-board {board_name!r}')


def load_corpus(manifest_path, exclude_train_ei=()):
    """Load the verified manifest assignment and optionally filter training EI only."""
    from dh116.rl.routing_mpc import fixture_tensor

    path = Path(manifest_path)
    digest = sha256(path.read_bytes()).hexdigest()
    manifest = verify_routing_manifest(path)
    if digest != sha256(path.read_bytes()).hexdigest():
        raise ValueError('routing manifest changed during verification')

    corpus, audit_splits = {}, {}
    presets = preset_routing_boards()
    canonical_splits = {split: [row for row in manifest['episodes'] if row['split'] == split]
                        for split in ('train', 'val', 'test')}
    retained = [row for row in canonical_splits['train']
                if not any(math.isclose(row['EI'], ei, rel_tol=1e-6) for ei in exclude_train_ei)]
    excluded = [row['episode_id'] for row in canonical_splits['train'] if row not in retained]
    if exclude_train_ei and len(excluded) == 0:
        raise ValueError('no training episodes match --exclude-train-ei')
    for split, canonical_rows in canonical_splits.items():
        rows = retained if split == 'train' else canonical_rows
        if not rows:
            raise ValueError(f'{split} requires at least one complete native episode')
        episodes = []
        for row in rows:
            metadata, samples = load_routing_episode(path.parent / row['file'], sha256=row['sha256'])
            board = _recorded_routing_board(row['board'], samples['fixtures'][0], presets)
            episodes.append(prepare_episode(metadata, samples, fixture_tensor(board)))
        corpus[split] = RoutingWindows(episodes)
        audit_splits[split] = _split_audit(rows, corpus[split], [episode.measurements for episode in episodes])

    audit = dict(
        manifest=str(path.resolve()), manifest_sha256=digest, control_hz=CONTROL_HZ, horizon=max(REPORT_HORIZONS),
        grouping=('board', 'wire_spec', 'seed'), holdout_ei=manifest['holdout_ei'],
        holdout_board_tilt=manifest['holdout_board_tilt'],
        canonical_split_counts={split: len(rows) for split, rows in canonical_splits.items()},
        excluded_train_ei=list(exclude_train_ei), excluded_train_episodes=excluded, splits=audit_splits,
        channels=dict(
            material='manifest radius, Lg, EI, and line density EI/(9.81*Lg**3)',
            GJ='unavailable in v1 snapshots, zero sentinel', material_directors='unavailable in v1 snapshots',
            positions='native centerline', tangents='native unit tangent by rest station',
            action='native canonical action_24d at the current control frame only',
            contact_mode=('proxy: native per-hand wire load threshold 0.15 N; crossing upward establishes, '
                          'loaded with >0.5 mm one-step motion in projected contact station slips, '
                          'other loaded frames hold, and unloaded frames are release/unloaded'),
            anchor_drift=('proxy: initialize a fixed left wrist-local pocket projection at first trusted '
                          'loaded post-wrap stage; signed delta of nearest rest station within ±75 mm'),
            exposure='native geometry definition: outward valid bore crossing and arc length after exit, else zero',
            topology=('bore onset from new native outward crossing records, peg onset from native '
                      'prescribed-side compliance transition on route_peg; forecast occurrence by horizon'),
            failure=('native bypass contact mode for finger/palm residual, archived wire_rollback recovery, '
                     'first 8 mm crossing of the fixed left-wrist material reference proxy, '
                     'and native no-clear-path event; v2 adds wrong-side loaded peg and measured bore rim binding'),
        ),
    )
    return corpus, audit


def _constant_velocity(state, horizon):
    step = torch.arange(1, horizon + 1, dtype=state['nodes_xyz'].dtype, device=state['nodes_xyz'].device)
    positions = state['nodes_xyz'][:, None] + state['nodes_vel'][:, None] * (step[None, :, None, None] / CONTROL_HZ)
    segments = torch.nn.functional.normalize(positions.diff(dim=-2), dim=-1, eps=1e-6)
    interior = torch.nn.functional.normalize(segments[..., :-1, :] + segments[..., 1:, :], dim=-1, eps=1e-6)
    tangents = torch.cat((segments[..., :1, :], interior, segments[..., -1:, :]), dim=-2)
    return dict(positions=positions[:, None], tangents=tangents[:, None])


def _prediction_errors(predicted, target, *, angles):
    positions = predicted['positions'].float()
    distance = (positions.mean(dim=1) - target['positions']).norm(dim=-1)
    arrays = dict(tip_error=distance[..., -1], shape_error=distance.mean(dim=-1),
                  shape_squared_error=distance.square().mean(dim=-1), valid=target['valid'])
    if angles:
        tangent = torch.nn.functional.normalize(predicted['tangents'].float().mean(dim=1), dim=-1, eps=1e-6)
        observed = target['tangents']
        sine = torch.linalg.cross(tangent, observed, dim=-1).norm(dim=-1)
        cosine = (tangent * observed).sum(dim=-1)
        angle = torch.rad2deg(torch.atan2(sine, cosine))
        tangent_valid = target['tangents_mask']
        arrays.update(tip_angle=angle[..., -1], tip_angle_valid=tangent_valid[..., -1],
                      shape_angle=(angle * tangent_valid).sum(dim=-1) / tangent_valid.sum(dim=-1).clamp_min(1),
                      shape_angle_valid=tangent_valid.any(dim=-1))
    return arrays


@torch.inference_mode()
def _predict(model, data, indices, *, batch_size, device, heads=True, noise_seed=None):
    records = {}
    horizon = max(REPORT_HORIZONS)
    generator = None
    if noise_seed is not None:
        from dh116.rl.cosserat_fgn import perturb_routing_observation

        generator = torch.Generator(device=device).manual_seed(noise_seed)
    if model is not None:
        model.eval()
    for start in range(0, len(indices), batch_size):
        origins = indices[start:start + batch_size]
        state, action, target = data.batch(origins, horizon=horizon, device=device)
        if generator is not None:
            use_v2 = getattr(model, 'architecture', 'v1') == 'v2'
            state = perturb_routing_observation(state, generator=generator, clean_probability=0. if use_v2 else None)
        predicted = model(state, action) if model is not None else _constant_velocity(state, horizon)
        arrays = _prediction_errors(predicted, target, angles=heads)
        if heads and model is not None:
            spread = predicted['position_std'].float().norm(dim=-1)
            arrays.update(tip_spread=spread[..., -1], shape_spread=spread.mean(dim=-1))
            for output, label in (
                ('contact_logits', 'contact_mode'), ('topology_logits', 'topology_events'),
                ('failure_logits', 'failure_events'), ('topology_direction_logits', 'topology_direction'),
            ):
                arrays[output] = predicted[output].float().mean(dim=1)
                arrays[label] = target[label]
                arrays[label + '_mask'] = target[label + '_mask']
            for label in ('exposure', 'anchor_drift'):
                arrays[label + '_error'] = (predicted[label].float().mean(dim=1) - target[label]).abs()
                arrays[label + '_mask'] = target[label + '_mask']
        for key, value in arrays.items():
            records.setdefault(key, []).append(value.cpu().numpy())
    return dict(origins=indices, stages=data.stages[indices], **{key: np.concatenate(values) for key, values in records.items()})


def _geometry_metrics(predictions):
    results = {}
    for horizon in REPORT_HORIZONS:
        i = horizon - 1
        valid = predictions['valid'][:, i]

        def mean(key, mask=valid):
            return float(predictions[key][mask, i].mean()) if mask.any() else None

        tip_error = mean('tip_error')
        shape_error = mean('shape_error')
        shape_mse = mean('shape_squared_error')
        tip_rmse = np.sqrt(np.mean(predictions['tip_error'][valid, i] ** 2)) if valid.any() else None
        row = dict(
            origins=int(valid.sum()), tip_mae_mm=None if tip_error is None else 1000 * tip_error,
            tip_rmse_mm=None if tip_rmse is None else 1000 * float(tip_rmse),
            shape_mae_mm=None if shape_error is None else 1000 * shape_error,
            shape_rmse_mm=None if shape_mse is None else 1000 * math.sqrt(shape_mse),
        )
        if 'tip_angle' in predictions:
            row['tip_angle_mae_deg'] = mean('tip_angle', valid & predictions['tip_angle_valid'][:, i])
            row['shape_angle_mae_deg'] = mean('shape_angle', valid & predictions['shape_angle_valid'][:, i])
        for key in ('anchor_drift', 'exposure'):
            if key + '_error' in predictions:
                error = mean(key + '_error', valid & predictions[key + '_mask'][:, i])
                row[key + '_mae_mm'] = None if error is None else 1000 * error
        results[f'H{horizon}'] = row
    return results


def _selection_score(predictions):
    metrics = _geometry_metrics(predictions)
    available = [row['tip_rmse_mm'] + row['shape_rmse_mm'] for row in metrics.values() if row['origins']]
    return sum(available) / len(available) if available else math.inf


def _has_both(stats):
    return stats['positive'] > 0 and stats['negative'] > 0


def _fit_binary(logits, labels, mask, support):
    active = np.flatnonzero(support)
    biases = np.zeros(logits.shape[-1], dtype=np.float64)
    if len(active) == 0:
        return 1.0, biases.tolist()
    mask = mask[..., active]
    y = labels[..., active][mask].astype(np.float64)
    x = logits[..., active][mask].astype(np.float64)
    col = np.nonzero(mask)[-1]

    def objective(parameters):
        scaled = x * np.exp(-parameters[0])
        z = scaled + parameters[1:][col]
        nll = np.mean(np.logaddexp(0.0, z) - y * z)
        error = (expit(z) - y) / len(y)
        grad = np.r_[-np.dot(error, scaled), np.bincount(col, weights=error, minlength=len(active))]
        weight = 1e-6
        return float(nll + weight * np.dot(parameters, parameters)), grad + 2 * weight * parameters

    fitted = minimize(objective, np.zeros(1 + len(active)), method='L-BFGS-B', jac=True,
                      bounds=[(math.log(0.1), math.log(20.0))] + [(-15.0, 15.0)] * len(active))
    if not fitted.success:
        raise RuntimeError(f'validation calibration failed: {fitted.message}')
    biases[active] = fitted.x[1:]
    return float(np.exp(fitted.x[0])), biases.tolist()


def _best_f1_threshold(labels, probabilities):
    order = np.argsort(-probabilities, kind='stable')
    y, prob = labels[order], probabilities[order]
    count = np.flatnonzero(np.r_[prob[1:] < prob[:-1], True]) + 1
    true_positive = np.cumsum(y)[count - 1]
    f1 = (2.0 * true_positive) / (labels.sum() + count)
    return float(prob[count[int(f1.argmax())] - 1])


def _pr_auc(labels, probabilities):
    if not labels.any() or labels.all():
        return None
    order = np.argsort(-probabilities, kind='stable')
    y, p = labels[order], probabilities[order]
    count = np.flatnonzero(np.r_[p[1:] < p[:-1], True]) + 1
    tp = np.cumsum(y)[count - 1]
    return float(np.sum(np.diff(np.r_[0, tp]) * (tp / count)) / y.sum())


def _fit_calibration(validation, audit):
    train, val = audit['splits']['train'], audit['splits']['val']
    fit = {}
    for kind, names in (('topology', TOPOLOGY_EVENTS), ('failure', FAILURE_EVENTS)):
        key = kind + '_events'
        trained = [_has_both(train[key][name]) for name in names]
        # Prefer independent positive episodes to overlapping positive windows.
        support = [trained[j] and _has_both(val[key][name]) and val[key][name]['positive_episodes'] >= 2
                   for j, name in enumerate(names)]
        temperature, bias = _fit_binary(validation[kind + '_logits'], validation[key],
                                        validation[key + '_mask'], support)
        fit.update({kind + '_temperature': temperature, kind + '_bias': bias, kind + '_active': support,
                    kind + '_trained': trained})

    contact_known = validation['contact_mode_mask']
    y = validation['contact_mode'][contact_known]
    if np.unique(y).size >= 2:
        logits = validation['contact_logits'][contact_known].astype(np.float64)

        def nll(log_temperature):
            z = logits * np.exp(-log_temperature)
            return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y]))

        estimate = minimize_scalar(nll, bounds=(math.log(0.1), math.log(20.0)), method='bounded')
        fit['contact_temperature'] = float(np.exp(estimate.x))
    else:
        fit['contact_temperature'] = 1.0

    topology = expit(validation['topology_logits'].astype(np.float64) / fit['topology_temperature']
                     + np.asarray(fit['topology_bias']))
    fit['topology_thresholds'] = {}
    for horizon in REPORT_HORIZONS:
        i = horizon - 1
        thresholds = []
        for j, active in enumerate(fit['topology_active']):
            keep = validation['topology_events_mask'][:, i, j]
            y = validation['topology_events'][keep, i, j] > 0
            thresholds.append(_best_f1_threshold(y, topology[keep, i, j])
                              if active and y.any() and (~y).any() else 0.5)
        fit['topology_thresholds'][f'H{horizon}'] = thresholds

    failure_p = expit(validation['failure_logits'].astype(np.float64) / fit['failure_temperature']
                      + np.asarray(fit['failure_bias']))
    fit['risk_stage_thresholds'] = {}
    for stage in RISK_STAGES:
        thresholds = {}
        for horizon in REPORT_HORIZONS:
            i = horizon - 1
            for j in (3, 4):
                keep = validation['failure_events_mask'][:, i, j] & (validation['stages'] == stage)
                y = validation['failure_events'][keep, i, j] > 0
                thresholds[f'H{horizon}:{FAILURE_EVENTS[j]}'] = (
                    _best_f1_threshold(y, failure_p[keep, i, j]) if y.any() and not y.all() else None
                )
        fit['risk_stage_thresholds'][stage] = thresholds

    valid_h10 = validation['valid'][:, -1]
    errors = validation['tip_error'][valid_h10, -1]
    spread = validation['tip_spread'][valid_h10, -1]
    fit['uncertainty_fitted'] = bool(len(spread) and np.mean(spread ** 2) > 1e-12)
    fit['uncertainty_scale'] = (float(np.sqrt(np.mean(errors ** 2) / np.mean(spread ** 2)))
                                if fit['uncertainty_fitted'] else 1.0)
    fit['uncertainty_limit_m'] = min(0.012, float(np.quantile(errors, 0.95))) if len(errors) else 0.012
    fit['uncertainty_validation_tip_error_p95_m'] = float(np.quantile(errors, 0.95)) if len(errors) else None
    fit['support_rule'] = 'observed train positives and negatives, plus val negatives and at least two positive episodes'
    return fit


def _f1(expected, predicted):
    support = int(expected.sum())
    if not support:
        return None
    return 2 * int((expected & predicted).sum()) / (support + int(predicted.sum()))


def _spearman(left, right):
    if len(left) < 2 or left.min() == left.max() or right.min() == right.max():
        return None
    return float(np.corrcoef(rankdata(left), rankdata(right))[0, 1])


def _binary_metrics(predictions, calibration, horizon, kind, *, stage=None):
    i = horizon - 1
    label = kind + '_events'
    names = TOPOLOGY_EVENTS if kind == 'topology' else FAILURE_EVENTS
    z = (predictions[kind + '_logits'][:, i, :].astype(np.float64) / calibration[kind + '_temperature']
         + np.asarray(calibration[kind + '_bias']))
    scores = expit(z)
    metrics = {}
    for j, name in enumerate(names):
        keep = predictions[label + '_mask'][:, i, j]
        if stage is not None:
            keep = keep & (predictions['stages'] == stage)
        y = predictions[label][keep, i, j] > 0
        p = scores[keep, j]
        trained = calibration[kind + '_trained'][j]
        active = calibration[kind + '_active'][j]
        row = dict(positive=int(y.sum()), negative=int((~y).sum()), trained=trained, calibrated=active,
                   auroc=rank_auc(y, p) if trained else None,
                   brier=float(np.mean((y - p) ** 2)) if trained and len(y) else None)
        if kind == 'topology':
            threshold = calibration['topology_thresholds'][f'H{horizon}'][j]
            classified = p >= threshold
            row.update(
                threshold=threshold, f1=_f1(y, classified) if trained else None,
                accuracy=float((y == classified).mean()) if trained and y.size else None,
                balanced_accuracy=float((classified[y].mean() + (~classified[~y]).mean()) / 2)
                if trained and y.any() and (~y).any() else None,
            )
            known = predictions['topology_direction_mask'][:, i, j]
            signed = predictions['topology_direction'][known, i, j]
            guessed = predictions['topology_direction_logits'][known, i, j].argmax(axis=-1)
            row['signed_support'] = int(len(signed))
            row['signed_accuracy'] = float((signed == guessed).mean()) if trained and len(signed) else None
        elif stage is not None and j in (3, 4):
            threshold = calibration['risk_stage_thresholds'][stage][f'H{horizon}:{name}']
            classified = p >= threshold if threshold is not None else None
            row.update(
                pr_auc=_pr_auc(y, p) if trained else None,
                threshold=threshold,
                f1=_f1(y, classified) if trained and classified is not None else None,
                recall=float(classified[y].mean()) if trained and classified is not None and y.any() else None,
            )
        metrics[name] = row
    return metrics


def _contact_metrics(predictions, calibration, horizon):
    i = horizon - 1
    y = predictions['contact_mode'][:, i]
    known = predictions['contact_mode_mask'][:, i]
    z = predictions['contact_logits'][:, i].astype(np.float64) / calibration['contact_temperature']
    p = np.exp(z - logsumexp(z, axis=-1, keepdims=True))

    def measures(y, p):
        scores = {}
        classes = p.argmax(axis=-1)
        for j, name in enumerate(CONTACT_MODES):
            expected = y == j
            scores[name] = dict(support=int(expected.sum()), f1=_f1(expected, classes == j),
                                auroc=rank_auc(expected, p[:, j]))
        scored = [x['f1'] for x in scores.values() if x['f1'] is not None]
        target = np.eye(len(CONTACT_MODES))[y]
        return dict(windows=int(len(y)), macro_f1=float(np.mean(scored)) if scored else None,
                    brier=float(np.mean(np.sum((p - target) ** 2, axis=1))) if len(y) else None,
                    per_class=scores)

    report = dict(pooled=measures(y[known], p[known]))
    for j, name in enumerate(HANDS):
        report[name] = measures(y[known[:, j], j], p[known[:, j], j])
    return report


def _report(predictions, data, split, calibration):
    report = dict(geometry=_geometry_metrics(predictions))
    if calibration is not None:
        report.update(contact={}, topology={}, failure={}, uncertainty={},
                      risk_by_stage={stage: {} for stage in RISK_STAGES})
        for horizon in REPORT_HORIZONS:
            i = horizon - 1
            h = f'H{horizon}'
            report['contact'][h] = _contact_metrics(predictions, calibration, horizon)
            for kind in ('topology', 'failure'):
                report[kind][h] = _binary_metrics(predictions, calibration, horizon, kind)
            for stage in RISK_STAGES:
                stats = _binary_metrics(predictions, calibration, horizon, 'failure', stage=stage)
                report['risk_by_stage'][stage][h] = {name: stats[name] for name in FAILURE_EVENTS[3:]}
            valid = predictions['valid'][:, i]
            tip = predictions['tip_spread'][valid, i]
            shape = predictions['shape_spread'][valid, i]
            report['uncertainty'][h] = dict(
                tip_error_spearman=_spearman(tip, predictions['tip_error'][valid, i]),
                shape_error_spearman=_spearman(shape, predictions['shape_error'][valid, i]),
                mean_tip_spread_mm=1000.0 * float(tip.mean()) if len(tip) else None,
                mean_shape_spread_mm=1000.0 * float(shape.mean()) if len(shape) else None,
            )
    episode_labels = [f"{row['board']} | EI={row['EI']:g}" for row in split['members']]
    origin_label = np.asarray(episode_labels)[data.episode_by_frame[predictions['origins']]]
    by_condition = {}
    for label in sorted(set(episode_labels)):
        selected = origin_label == label
        geometry_inputs = {key: value[selected] for key, value in predictions.items()
                           if key.startswith(('tip_', 'shape_', 'anchor_drift_', 'exposure_')) or key == 'valid'}
        by_condition[label] = _geometry_metrics(geometry_inputs)
    report['geometry_by_condition'] = by_condition
    return report


def _warm_start_r15(model, checkpoint_path, manifest_sha256, excluded_train_ei):
    if model.position_model != 'cv_residual':
        raise ValueError('R15 initialization requires cv_residual')
    with checkpoint_path.open('rb') as stream:
        digest = sha256(stream.read()).hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=True)
    if (checkpoint.get('schema') != CHECKPOINT_SCHEMA or checkpoint.get('variant') != model.variant
            or checkpoint.get('model_kwargs', {}).get('position_model', 'r15_damped') != 'r15_damped'):
        raise ValueError('R15 initialization requires a matching R15 model variant')
    if (checkpoint.get('manifest_sha256') != manifest_sha256
            or sorted(checkpoint.get('excluded_train_ei', ())) != sorted(excluded_train_ei)):
        raise ValueError('R15 initialization differs in dataset manifest or EI holdout')
    archived = checkpoint['model_state_dict']
    current = model.state_dict()
    # Keep the frozen state encoder and causal risk heads from the original split.
    trainable = ('rod_head.', 'chunk_head.', 'chunk_node_gate.')
    retained = {key: weight for key, weight in archived.items() if not key.startswith('rod_head.')}
    if retained.keys() != current.keys() - {key for key in current if key.startswith(trainable)}:
        raise ValueError('R15 initialization parameter layout mismatch')
    current.update(retained)
    model.load_state_dict(current, strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(trainable))
    return digest


@torch.inference_mode()
def _scale_residual_on_validation(model, data, *, batch_size, device):
    # Select a valid prior/residual blend at each horizon without seeing the test split.
    model.eval()
    indices = data.indices()
    scales = torch.tensor([0., 0.125, 0.25, 0.5, 0.75, 1.], device=device)
    costs = torch.zeros(scales.numel(), model.horizon, device=device)
    for start in range(0, len(indices), batch_size):
        state, action, target = data.batch(indices[start:start + batch_size], horizon=model.horizon, device=device)
        base = _constant_velocity(state, model.horizon)['positions'][:, 0]
        residual = model(state, action)['positions'].mean(dim=1) - base
        candidates = base[:, None] + scales[None, :, None, None, None] * residual[:, None]
        errors = (candidates - target['positions'][:, None]).norm(dim=-1)
        cost = (errors[..., -1] + errors.mean(dim=-1)) * target['valid'][:, None]
        costs += cost.sum(dim=0)
    chosen = scales[costs.argmin(dim=0)]
    geometry_scale = torch.cat((chosen[:, None].expand(-1, 3), torch.ones_like(chosen[:, None])), dim=-1)
    scale = geometry_scale[None].expand(model.ensemble, -1, -1).reshape(-1)
    model.rod_head.weight.mul_(scale[:, None])
    model.rod_head.bias.mul_(scale)
    return chosen.cpu().tolist()


def _train(model, training, validation, args, *, device):
    from dh116.rl.cosserat_fgn import CosseratFGNLoss, perturb_routing_observation

    risk_v2 = args.risk_v2
    positive_weights = None
    if risk_v2:
        labels, known = training.future['failure_events'], training.future['failure_events_mask']
        positive = ((labels > 0) & known).sum(axis=0)
        negative = ((labels == 0) & known).sum(axis=0)
        positive_weights = np.clip(np.sqrt(negative / np.maximum(positive, 1)), 1., 16.).astype(np.float32)
        positive_weights[positive == 0] = 1.
    loss_fn = CosseratFGNLoss(
        variant=model.variant, risk_focal_gamma=args.risk_focal_gamma if risk_v2 else 0.,
        risk_weight=args.risk_loss_weight if risk_v2 else 0.30, positive_weights=positive_weights,
    ).to(device)
    noise = torch.Generator(device=device).manual_seed(args.seed) if risk_v2 else None
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
    use_v2 = model.architecture == 'v2'
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.04) if use_v2 else None
    rng = np.random.default_rng(args.seed)
    val_origins = validation.indices(stride=args.val_stride)
    best_weights = None
    best_epoch, best_score = 0, math.inf
    history = []
    for epoch in range(args.epochs):
        started = perf_counter()
        origins = training.indices(stride=args.train_stride, offset=epoch % args.train_stride, enrich=True)
        hard_origins = training.hard_origins(origins, model.horizon) if risk_v2 else np.empty(0, dtype=np.int64)
        if len(hard_origins):
            origins = np.concatenate((origins, np.repeat(hard_origins, 4)))
        rng.shuffle(origins)
        bootstrap = rng.random((len(training.stops), model.ensemble)) < 0.8
        missing = np.flatnonzero(~bootstrap.any(axis=1))
        bootstrap[missing, rng.integers(model.ensemble, size=len(missing))] = True
        model.train()
        total = torch.zeros((), device=device)
        for start in range(0, len(origins), args.batch_size):
            ids = origins[start:start + args.batch_size]
            action_chunk = model.action_chunk and (start // args.batch_size + epoch) % 2 == 1
            state, action, target = training.batch(ids, horizon=model.horizon, device=device,
                                                   action_chunk=action_chunk)
            mask = torch.as_tensor(bootstrap[training.episode_by_frame[ids]], device=device)
            optimizer.zero_grad(set_to_none=True)
            observation = state if noise is None else perturb_routing_observation(
                state, generator=noise, clean_probability=.35 if use_v2 else None,
            )
            clean = model(state, action) if use_v2 and noise is not None and model.interactions else None
            loss = loss_fn(model(observation, action), state, target, bootstrap_mask=mask,
                           clean_prediction=clean)['total']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ids)

        epoch_lr = optimizer.param_groups[0]['lr']
        if schedule is not None:
            schedule.step()
        val_prediction = _predict(
            model, validation, val_origins, batch_size=args.eval_batch_size, device=device,
            heads=risk_v2, noise_seed=args.seed + 1 if risk_v2 else None,
        )
        geometry_score = _selection_score(val_prediction)
        if use_v2 and risk_v2:
            clean_validation = _predict(model, validation, val_origins, batch_size=args.eval_batch_size,
                                        device=device, heads=False)
            geometry_score = 0.5 * (geometry_score + _selection_score(clean_validation))
        phase_pr_auc = []
        if risk_v2:
            for stage in RISK_STAGES:
                for i in (3, 4):
                    keep = val_prediction['failure_events_mask'][:, -1, i] & (val_prediction['stages'] == stage)
                    auc = _pr_auc(val_prediction['failure_events'][keep, -1, i] > 0,
                                  val_prediction['failure_logits'][keep, -1, i])
                    if auc is not None:
                        phase_pr_auc.append(auc)
        mean_pr_auc = float(np.mean(phase_pr_auc)) if phase_pr_auc else None
        score = geometry_score if mean_pr_auc is None else geometry_score + 5. * (1. - mean_pr_auc)
        if not math.isfinite(score):
            raise RuntimeError('validation did not produce a finite geometry selection score')
        row = dict(epoch=epoch + 1, learning_rate=epoch_lr, training_origins=len(origins), training_loss=float(total) / len(origins),
                   hard_origins=int(len(hard_origins)), hard_sampling_factor=5 if risk_v2 else 1,
                   val_tip_plus_shape_rmse_mm=geometry_score, val_risk_macro_pr_auc=mean_pr_auc,
                   val_selection_score=score, seconds=perf_counter() - started)
        history.append(row)
        print(json.dumps(dict(variant=model.variant, **row), allow_nan=False), flush=True)
        if score < best_score:
            best_epoch, best_score = epoch + 1, score
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= args.patience:
            break
    model.load_state_dict(best_weights)
    return dict(history=history, best_epoch=best_epoch, best_validation_score_mm=best_score,
                selection_metric=('noisy validation geometry RMSE in mm plus 5*(1−macro H10 phase PR-AUC) '
                                  'when both classes exist' if risk_v2 else
                                  'mean H1/H5/H10 of validation tip RMSE + centerline node-wise RMSE'),
                selection_val_stride=args.val_stride, training_stride=args.train_stride,
                 action_conditioning=('alternating current action and recorded action prefixes'
                                      if model.action_chunk else 'current action only'),
                training_sampling=('rotating per-episode stride, plus origins 1, 4 and 9 frames before rare '
                                   'topology, rollback, anchor slip, snag and palm onset labels'),
                bootstrap='independent per-epoch episode inclusion for each of four heads (p=0.8)',
                risk_v2=risk_v2, risk_focal_gamma=loss_fn.risk_focal_gamma,
                risk_loss_weight=loss_fn.risk_weight,
                failure_positive_weights=positive_weights.tolist() if risk_v2 else None)


def _write_json(path, record):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory for audit, metrics and checkpoints.')
    parser.add_argument('--variant', choices=('all', 'risk_comparison', *BASELINES), default='all')
    parser.add_argument('--risk-v2', action='store_true',
                        help='Apply observation-only noise, focal risk supervision and 5x hard-row sampling.')
    parser.add_argument('--risk-focal-gamma', type=float, default=2.0)
    parser.add_argument('--risk-loss-weight', type=float, default=0.75)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--position-model', choices=('cv_residual', 'r15_damped'), default='cv_residual')
    parser.add_argument('--architecture', choices=('v1', 'v2'), default='v1')
    parser.add_argument('--action-chunk', action='store_true', help='Fit prefixes on training episodes only.')
    parser.add_argument('--warm-start-r15', type=Path, help='Copy matching R15 trunk/risk heads and fit zero-initialized residual.')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--train-stride', type=int, default=8)
    parser.add_argument('--val-stride', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--threads', type=int, default=4, help='CPU Torch math threads.')
    parser.add_argument('--exclude-train-ei', type=float, action='append', default=[],
                        help='Auxiliary train-only exclusion in N m². Validation and test remain unchanged.')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args(argv)

    positive_sizes = (args.epochs, args.patience, args.batch_size, args.eval_batch_size,
                      args.train_stride, args.val_stride, args.threads)
    if args.warm_start_r15 and (args.architecture != 'v1' or args.position_model != 'cv_residual' or args.variant not in MODEL_VARIANTS):
        parser.error('--warm-start-r15 requires one explicit variant with cv_residual')
    if min(positive_sizes) <= 0 or not math.isfinite(args.lr) or args.lr <= 0.0 or args.seed < 0:
        parser.error('epochs, patience, sizes, strides, threads and learning rate must be positive; seed nonnegative')
    if (not math.isfinite(args.risk_focal_gamma) or args.risk_focal_gamma < 0.0
            or not math.isfinite(args.risk_loss_weight) or args.risk_loss_weight <= 0.0):
        parser.error('risk focal gamma must be nonnegative and risk loss weight positive')
    if any(not math.isfinite(ei) or ei <= 0.0 for ei in args.exclude_train_ei):
        parser.error('--exclude-train-ei requires positive finite values')
    device = torch.device(args.device)
    if device.type != 'cpu' and (device.type != 'cuda' or not torch.cuda.is_available()):
        parser.error('--device requires CPU or an available CUDA accelerator')
    torch.set_num_threads(args.threads)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    started = perf_counter()
    args.output = ProjectPaths(PROJECT_ROOT).output(args.output)
    source_paths = {
        'entrypoint': Path(__file__).resolve(),
        'model': PROJECT_ROOT / 'src/dh116/rl/cosserat_fgn.py',
        'routing_data': PROJECT_ROOT / 'src/dh116/rl/routing_data.py',
        'routing_mpc': PROJECT_ROOT / 'src/dh116/rl/routing_mpc.py',
        'routing_expert': PROJECT_ROOT / 'src/dh116/rl/routing.py',
    }
    source = {key: sha256(path.read_bytes()).hexdigest() for key, path in source_paths.items()}
    data, audit = load_corpus(args.manifest, args.exclude_train_ei)
    if {key: sha256(path.read_bytes()).hexdigest() for key, path in source_paths.items()} != source:
        raise RuntimeError('routing data preparation source changed during ingestion')
    audit['training_source_sha256'] = source
    args.output.mkdir(parents=True, exist_ok=False)
    _write_json(args.output / 'dataset_audit.json', audit)
    print(json.dumps(dict(dataset_audit=str(args.output / 'dataset_audit.json'),
                          retained={split: row['episodes'] for split, row in audit['splits'].items()},
                          load_seconds=perf_counter() - started), allow_nan=False), flush=True)
    if args.audit_only:
        return 0

    matches = (tuple(BASELINES) if args.variant == 'all' else ('data', 'full') if args.variant == 'risk_comparison'
               else (args.variant,))
    results = dict(
        schema=METRICS_SCHEMA, manifest_sha256=audit['manifest_sha256'], horizons=REPORT_HORIZONS,
        control_hz=CONTROL_HZ, device=str(device), torch_version=str(torch.__version__), seed=args.seed,
        excluded_train_ei=args.exclude_train_ei, training_source_sha256=source, variants={},
        position_model=args.position_model, fit_action_chunks=args.action_chunk, risk_v2=args.risk_v2,
        architecture=args.architecture, evaluation_action_conditioning='current action only',
    )
    for variant in matches:
        clock = perf_counter()
        model, training = None, None
        kwargs = dict(hidden_dim=64, horizon=max(REPORT_HORIZONS), ensemble=4,
                      position_model=args.position_model, action_chunk=args.action_chunk, architecture=args.architecture)
        if variant in MODEL_VARIANTS:
            from dh116.rl.cosserat_fgn import CosseratFGN

            torch.manual_seed(args.seed)
            model = CosseratFGN(variant=variant, **kwargs).to(device)
            prior_sha = (_warm_start_r15(model, args.warm_start_r15, audit['manifest_sha256'], args.exclude_train_ei)
                         if args.warm_start_r15 else None)
            training = _train(model, data['train'], data['val'], args, device=device)
            if prior_sha:
                training['warm_start_checkpoint_sha256'] = prior_sha
                scales = _scale_residual_on_validation(model, data['val'], batch_size=args.eval_batch_size, device=device)
                training['position_residual_validation_scales'] = scales
        validation = _predict(model, data['val'], data['val'].indices(), batch_size=args.eval_batch_size,
                              device=device)
        noisy_validation = None
        if args.risk_v2 and model is not None:
            noisy_validation = _predict(
                model, data['val'], data['val'].indices(), batch_size=args.eval_batch_size,
                device=device, noise_seed=args.seed + 1,
            )
        calibration_rows = validation if noisy_validation is None else noisy_validation
        calibration = _fit_calibration(calibration_rows, audit) if model is not None else None
        checkpoint_sha256 = None
        val_report = _report(validation, data['val'], audit['splits']['val'], calibration)
        if model is not None:
            torch.save(dict(
                schema=CHECKPOINT_SCHEMA, variant=variant, model_kwargs=kwargs,
                model_state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                calibration=calibration, manifest_sha256=audit['manifest_sha256'], risk_v2=args.risk_v2,
                excluded_train_ei=args.exclude_train_ei, training=training, training_source_sha256=source,
            ), args.output / f'{variant}.pt')
            checkpoint_sha256 = sha256((args.output / f'{variant}.pt').read_bytes()).hexdigest()

        test = _predict(model, data['test'], data['test'].indices(), batch_size=args.eval_batch_size,
                        device=device)
        results['variants'][variant] = dict(
            baseline=BASELINES[variant], training=training, calibration=calibration,
            checkpoint_sha256=checkpoint_sha256,
            validation=val_report, test=_report(test, data['test'], audit['splits']['test'], calibration),
            seconds=perf_counter() - clock,
        )
        if noisy_validation is not None:
            results['variants'][variant]['validation_observation_noise'] = _report(
                noisy_validation, data['val'], audit['splits']['val'], calibration,
            )
            noisy_test = _predict(
                model, data['test'], data['test'].indices(), batch_size=args.eval_batch_size,
                device=device, noise_seed=args.seed + 1,
            )
            results['variants'][variant]['test_observation_noise'] = _report(
                noisy_test, data['test'], audit['splits']['test'], calibration,
            )
        print(json.dumps(dict(variant=variant, test_geometry=results['variants'][variant]['test']['geometry'],
                              seconds=perf_counter() - clock), allow_nan=False), flush=True)
    for key in ('entrypoint', 'model'):
        if sha256(source_paths[key].read_bytes()).hexdigest() != source[key]:
            raise RuntimeError('routing training source changed during the fit')
    results['seconds'] = perf_counter() - started
    _write_json(args.output / 'metrics.json', results)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
