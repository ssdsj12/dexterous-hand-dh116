"""Typed 60 Hz routing demonstrations and reproducible, episode-grouped manifests."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from numpy.typing import ArrayLike

from dh116.env.contracts import canonical_json, require_sha, runti_io__file_sha256 as file_sha256

EPISODE_SCHEMA = 'dh116-routing-demo-episode-v1'
MANIFEST_SCHEMA = 'dh116-routing-demo-manifest-v1'
CONTROL_HZ = 60
_TIME_TOLERANCE_S = 5e-6
_ARRAY_FIELDS = (
    'nodes_xyz', 'nodes_vel', 'rest_material_s', 'tangent', 'curvature', 'strain',
    'wrist_pos', 'wrist_rot', 'active_q', 'pad_poses', 'action_24d',
    'per_finger_n', 'palm_n', 'expert_action',
)
_JSON_FIELDS = (
    'contact_normal', 'contact_link', 'contact_mode', 'fixtures', 'stage', 'subgoal', 'failure', 'recovery',
)
_FIXTURE_FIELDS = {'poses', 'axes', 'peg_side', 'sdf_clearance', 'crossing_events', 'compliance'}
_OPTIONAL_ARRAYS = {'pad_poses', 'per_finger_n', 'palm_n'}


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def _tilt_key(value):
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ValueError('tilt must be finite')
        return str(float(value) if value else 0.0)
    label = _text(value, 'tilt')
    try:
        angle = float(label)
    except ValueError:
        return label
    return _tilt_key(angle)


def _artifact_name(episode_id):
    return f"episode-{hashlib.sha256(episode_id.encode('utf-8')).hexdigest()}.npz"


def _atomic_new(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink()


def _write_json_new(path, value):
    _atomic_new(path, lambda stream: stream.write((canonical_json(value) + '\n').encode('utf-8')))


def _read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def _valid_identity(metadata):
    if not isinstance(metadata, dict) or metadata.get('schema') != EPISODE_SCHEMA or metadata.get('control_hz') != CONTROL_HZ:
        raise ValueError('incompatible routing episode schema')
    for key in ('episode_id', 'board', 'wire_spec'):
        _text(metadata.get(key), key)
    if metadata.get('tilt') != _tilt_key(metadata.get('tilt')):
        raise ValueError('routing tilt identity must be canonical')
    for key in ('seed', 'env_id'):
        if type(metadata.get(key)) is not int or metadata[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    git_sha = metadata.get('git_sha')
    if not isinstance(git_sha, str) or re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', git_sha) is None:
        raise ValueError('git_sha must be a complete lowercase Git object ID')
    for key in ('solver_sha', 'config_sha'):
        require_sha(metadata.get(key), key)
    for key in ('length', 'radius', 'EI', 'Lg'):
        value = metadata.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f'{key} must be finite and positive')


def _frame_shapes(node_count):
    return {
        'nodes_xyz': ((node_count, 3),),
        'nodes_vel': ((node_count, 3),),
        'rest_material_s': ((node_count,),),
        'tangent': ((node_count, 3), (node_count - 1, 3)),
        'curvature': ((node_count,), (node_count - 1,), (node_count - 2,)),
        'strain': ((node_count - 1,), (node_count,)),
        'wrist_pos': ((2, 3),),
        'wrist_rot': ((2, 3, 3), (2, 4)),
        'active_q': ((2, 6), (12,)),
        'action_24d': ((24,),),
        'expert_action': ((24,),),
    }


class RoutingEpisodeWriter:
    """Buffer one lane on its control clock and seal it once with its terminal outcome.

    Sample inputs stay in the caller's lane-local frame and hand order. Numeric
    channels are float32 arrays, times are float64, and structured labels use
    JSON within the same compressed archive. Missing measurements are explicit.
    """

    def __init__(
        self, output_dir: Path, *, episode_id: str, seed: int, env_id: int, git_sha: str,
        solver_sha: str, config_sha: str, board: str, wire_spec: str, length: float,
        radius: float, EI: float, Lg: float, tilt: str | float = 'nominal',
    ):
        self.output_dir = Path(output_dir)
        self.metadata = dict(
            schema=EPISODE_SCHEMA, control_hz=CONTROL_HZ, episode_id=episode_id,
            seed=seed, env_id=env_id, git_sha=git_sha, solver_sha=solver_sha,
            config_sha=config_sha, board=board, tilt=_tilt_key(tilt), wire_spec=wire_spec,
            length=float(length), radius=float(radius), EI=float(EI), Lg=float(Lg),
        )
        _valid_identity(self.metadata)
        self._control_steps = []
        self._times = []
        self._arrays = {field: [] for field in _ARRAY_FIELDS}
        self._shapes = {}
        self._labels = {field: [] for field in _JSON_FIELDS}
        self._sealed = False

    def append(
        self, *, sim_time: float, control_step: int, nodes_xyz: ArrayLike, nodes_vel: ArrayLike,
        rest_material_s: ArrayLike, tangent: ArrayLike, curvature: ArrayLike, strain: ArrayLike,
        wrist_pos: ArrayLike, wrist_rot: ArrayLike, active_q: ArrayLike, pad_poses: ArrayLike | None,
        action_24d: ArrayLike, per_finger_n: ArrayLike | None, palm_n: ArrayLike | None,
        contact_normal: ArrayLike | Mapping | None, contact_link, contact_mode,
        fixtures: Mapping, stage: str, subgoal: Mapping | str | None, expert_action: ArrayLike,
        failure: str | None = None, recovery: str | None = None,
    ) -> None:
        if self._sealed:
            raise ValueError('routing episode is already sealed')
        if type(control_step) is not int or control_step < 0 or not math.isfinite(sim_time) or sim_time < 0:
            raise ValueError('nonnegative routing sample step and time required')
        if self._times:
            elapsed = sim_time - self._times[0]
            expected = (control_step - self._control_steps[0]) / CONTROL_HZ
            if control_step != self._control_steps[-1] + 1 or abs(elapsed - expected) > _TIME_TOLERANCE_S:
                raise ValueError('routing frames must be consecutive at 60 Hz')
        if not isinstance(fixtures, Mapping) or not _FIXTURE_FIELDS.issubset(fixtures):
            raise ValueError('routing fixture sample fields are incomplete')
        _text(stage, 'stage')

        arrays = dict(
            nodes_xyz=nodes_xyz, nodes_vel=nodes_vel, rest_material_s=rest_material_s,
            tangent=tangent, curvature=curvature, strain=strain, wrist_pos=wrist_pos,
            wrist_rot=wrist_rot, active_q=active_q, pad_poses=pad_poses,
            action_24d=action_24d, per_finger_n=per_finger_n, palm_n=palm_n,
            expert_action=expert_action,
        )
        positions = np.asarray(nodes_xyz)
        if positions.ndim != 2 or positions.shape[0] < 3:
            raise ValueError('nodes_xyz requires at least three 3D wire nodes')
        shapes = _frame_shapes(len(positions))
        for field, value in arrays.items():
            if value is None and field in _OPTIONAL_ARRAYS:
                continue
            row = np.array(value, dtype=np.float32, copy=True)
            allowed = (self._shapes[field],) if field in self._shapes else shapes.get(field)
            if (allowed is not None and row.shape not in allowed) or not np.isfinite(row).all():
                raise ValueError(f'invalid routing sample shape or value for {field}: {row.shape}')
            arrays[field] = row
        if np.any(np.diff(arrays['rest_material_s']) <= 0.0):
            raise ValueError('rest_material_s must be strictly increasing')

        labels = dict(
            contact_normal=contact_normal, contact_link=contact_link, contact_mode=contact_mode,
            fixtures=fixtures, stage=stage, subgoal=subgoal, failure=failure, recovery=recovery,
        )
        labels = {field: _json_value(value) for field, value in labels.items()}
        canonical_json(labels)
        self._times.append(sim_time)
        self._control_steps.append(control_step)
        for field, row in arrays.items():
            self._arrays[field].append(row)
            if row is not None:
                self._shapes[field] = row.shape
        for field, value in labels.items():
            self._labels[field].append(value)

    def finish(self, *, success: bool, failure: str | None = None, recovery: str | None = None) -> dict:
        if self._sealed or not self._times or type(success) is not bool:
            raise ValueError('finish requires a nonempty, unsealed routing episode and a boolean outcome')
        labels = {field: rows.copy() for field, rows in self._labels.items()}
        for field, terminal_value in (('failure', failure), ('recovery', recovery)):
            if terminal_value is not None:
                labels[field][-1] = _json_value(terminal_value)

        metadata = dict(self.metadata, success=success, sample_count=len(self._times),
                        first_control_step=self._control_steps[0], last_control_step=self._control_steps[-1])
        for field in ('failure', 'recovery'):
            metadata[field] = next((value for value in reversed(labels[field]) if value is not None), None)

        payload = dict(
            metadata=np.asarray(canonical_json(metadata)),
            labels=np.asarray(canonical_json(labels)),
            sim_time=np.asarray(self._times, dtype=np.float64),
            control_step=np.asarray(self._control_steps, dtype=np.int64),
        )
        for field, rows in self._arrays.items():
            if field in self._shapes:
                shape = self._shapes[field]
                payload[field] = np.stack([np.full(shape, np.nan, dtype=np.float32) if row is None else row
                                           for row in rows])

        self.output_dir.mkdir(parents=True, exist_ok=True)
        artifact = self.output_dir / _artifact_name(metadata['episode_id'])
        sidecar = artifact.with_suffix('.episode.json')
        _atomic_new(artifact, lambda stream: np.savez_compressed(stream, **payload))
        try:
            row = dict(metadata, file=artifact.name, sha256=file_sha256(artifact))
            _write_json_new(sidecar, row)
        except Exception:
            artifact.unlink()
            raise
        self._sealed = True
        return row


def load_routing_episode(path: Path, *, sha256: str) -> tuple[dict, dict]:
    """Check a content-addressed compressed episode before exposing any observations."""
    path = Path(path)
    require_sha(sha256, 'episode SHA-256')
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        if digest.hexdigest() != sha256:
            raise ValueError(f'routing episode SHA-256 mismatch: {path}')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if set(archive.files) - {'metadata', 'labels', 'sim_time', 'control_step', *_ARRAY_FIELDS}:
                raise ValueError('unexpected routing episode fields')
            metadata = json.loads(archive['metadata'].item())
            labels = json.loads(archive['labels'].item())
            arrays = {field: archive[field] for field in archive.files if field not in ('metadata', 'labels')}

    _valid_identity(metadata)
    steps = arrays['control_step']
    times = arrays['sim_time']
    count = metadata.get('sample_count')
    if (type(count) is not int or count < 1 or steps.dtype != np.int64 or times.dtype != np.float64
            or steps.shape != (count,) or times.shape != (count,) or steps[0] < 0 or times[0] < 0.0
            or not np.isfinite(times).all() or not np.all(np.diff(steps) == 1)
            or np.any(np.abs((times - times[0]) - (steps - steps[0]) / CONTROL_HZ) > _TIME_TOLERANCE_S)
            or metadata.get('first_control_step') != int(steps[0])
            or metadata.get('last_control_step') != int(steps[-1])):
        raise ValueError('invalid routing episode 60 Hz control clock')
    if (not isinstance(labels, dict) or set(labels) != set(_JSON_FIELDS)
            or any(not isinstance(rows, list) or len(rows) != count for rows in labels.values())):
        raise ValueError('routing episode labels disagree with its control clock')
    if type(metadata.get('success')) is not bool:
        raise ValueError('routing episode outcome is missing')
    for field in ('failure', 'recovery'):
        if metadata.get(field) != next((value for value in reversed(labels[field]) if value is not None), None):
            raise ValueError('routing episode outcome disagrees with its labels')
    if not all(isinstance(row, dict) and _FIXTURE_FIELDS.issubset(row) for row in labels['fixtures']):
        raise ValueError('routing episode fixture sample fields are incomplete')
    for field in _ARRAY_FIELDS:
        values = arrays.get(field)
        if values is None and field in _OPTIONAL_ARRAYS:
            continue
        if values is None or values.ndim < 1 or len(values) != count or values.dtype != np.float32:
            raise ValueError(f'invalid routing episode array for {field}')
        if field not in _OPTIONAL_ARRAYS and not np.isfinite(values).all():
            raise ValueError(f'invalid routing episode value for {field}')
    positions = arrays['nodes_xyz']
    if positions.ndim != 3 or positions.shape[1] < 3:
        raise ValueError('invalid routing episode node dimensions')
    for field, allowed in _frame_shapes(positions.shape[1]).items():
        if arrays[field].shape[1:] not in allowed:
            raise ValueError(f'invalid routing episode shape for {field}')
    if np.any(np.diff(arrays['rest_material_s'], axis=1) <= 0.0):
        raise ValueError('rest_material_s must be strictly increasing')

    samples = arrays | labels
    for field in ('contact_normal', 'contact_link', 'contact_mode'):
        if all(item is None for item in samples[field]):
            samples[field] = None
    for field in _OPTIONAL_ARRAYS:
        samples.setdefault(field, None)
    return metadata, samples


def _split_rows(rows, holdout_ei, holdout_board_tilt, holdout_board=()):
    """Keep lane/trial replicates and held-out micro-board poses together."""
    members = defaultdict(list)
    for row in rows:
        name = row['board']
        group = (name,) if holdout_board and '@micro-' in name else (name, row['wire_spec'], row['seed'])
        members[group].append(row)

    hard_test = set()
    matched_ei = set()
    matched_board_tilt = set()
    matched_board = set()
    for group, entries in members.items():
        for row in entries:
            ei_keys = {ei for ei in holdout_ei if math.isclose(row['EI'], ei, rel_tol=1e-6)}
            board_key = (row['board'], row['tilt'])
            if ei_keys or board_key in holdout_board_tilt or row['board'] in holdout_board:
                hard_test.add(group)
                if row['board'] in holdout_board:
                    matched_board.add(row['board'])
                matched_ei.update(ei_keys)
                if board_key in holdout_board_tilt:
                    matched_board_tilt.add(board_key)
    if (matched_ei != set(holdout_ei) or matched_board_tilt != set(holdout_board_tilt)
            or matched_board != set(holdout_board)):
        raise ValueError('each requested material or board holdout must have captured episodes')

    # Hash the group identity so the split does not depend on input discovery order.
    nominal = sorted(members.keys() - hard_test, key=lambda key: hashlib.sha256(canonical_json(key).encode()).digest())
    n = len(nominal)
    n_val = max(1, n // 10) if n >= 2 else 0
    n_test = max(1, n // 10) if n >= 3 else 0
    n_train = n - n_val - n_test
    groups = {key: 'train' for key in nominal[:n_train]}
    groups.update({key: 'val' for key in nominal[n_train:n_train + n_val]})
    groups.update({key: 'test' for key in (*nominal[n_train + n_val:], *hard_test)})
    return [
        dict(row, split=groups[group], hard_holdout=(group in hard_test))
        for group, entries in sorted(members.items())
        for row in sorted(entries, key=lambda entry: entry['episode_id'])
    ]


def _holdouts(ei, board_tilt):
    ei = sorted({float(value) for value in ei})
    if any(not math.isfinite(value) or value <= 0 for value in ei):
        raise ValueError('held-out EI values must be finite and positive')
    board_tilt = sorted({(_text(board, 'holdout board'), _tilt_key(tilt)) for board, tilt in board_tilt})
    return ei, board_tilt


def _load_manifest_entry(base, entry, *, relative_file):
    if not isinstance(entry, dict):
        raise ValueError('routing episode metadata object required')
    filename = _artifact_name(_text(entry.get('episode_id'), 'episode_id'))
    expected = f'episodes/{filename}' if relative_file else filename
    if entry.get('file') != expected:
        raise ValueError('routing episode path does not match its identity')
    path = base / expected
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError('routing episode path cannot traverse a symlink')
    metadata, _ = load_routing_episode(path, sha256=entry.get('sha256'))
    if metadata != {key: value for key, value in entry.items() if key not in (
        'file', 'sha256', 'split', 'hard_holdout',
    )}:
        raise ValueError(f'routing episode metadata differs from its indexed metadata: {path}')
    return path


def assemble_routing_manifest(
    inputs: Iterable[Path], output_dir: Path, *, holdout_ei=(), holdout_board_tilt=(), holdout_board=(),
) -> Path:
    """Publish a self-contained dataset from native episode sidecars and verified bytes."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    ei, board_tilt = _holdouts(holdout_ei, holdout_board_tilt)
    boards = sorted({_text(board, 'holdout board') for board in holdout_board})
    sidecars = set()
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            found = set(path.rglob('episode-*.episode.json'))
            if not found:
                raise ValueError(f'no routing episode sidecars under {path}')
            sidecars.update(found)
        elif path.name.endswith('.episode.json') and path.is_file():
            sidecars.add(path)
        else:
            raise ValueError(f'routing episode directory or sidecar required: {path}')

    if not sidecars:
        raise ValueError('no captured routing episodes')
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    ids = set()
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix='.routing-dataset-') as staging:
        staged = Path(staging) / 'dataset'
        (staged / 'episodes').mkdir(parents=True)
        for sidecar in sorted(sidecars):
            row = _read_json(sidecar)
            source = _load_manifest_entry(sidecar.parent, row, relative_file=False)
            if row['episode_id'] in ids:
                raise ValueError(f"duplicate routing episode id: {row['episode_id']}")
            ids.add(row['episode_id'])

            filename = f"episodes/{source.name}"
            copied = staged / filename
            shutil.copyfile(source, copied)
            if file_sha256(copied) != row['sha256']:
                raise ValueError(f'routing episode SHA-256 changed during assembly: {source}')
            entries.append(dict(row, file=filename))

        rows = _split_rows(entries, ei, board_tilt, boards)
        manifest = dict(
            schema=MANIFEST_SCHEMA, control_hz=CONTROL_HZ, holdout_ei=ei,
            holdout_board_tilt=board_tilt, episodes=rows,
        )
        if boards:
            manifest['holdout_board'] = boards
        _write_json_new(staged / 'manifest.json', manifest)
        staged.rename(output_dir)
    return output_dir / 'manifest.json'


def verify_routing_manifest(path: Path) -> dict:
    """Verify payload SHAs, indexed outcomes and reproducible group/holdout assignment."""
    path = Path(path)
    manifest = _read_json(path)
    if not isinstance(manifest, dict) or manifest.get('schema') != MANIFEST_SCHEMA or manifest.get('control_hz') != CONTROL_HZ:
        raise ValueError('incompatible routing demonstration manifest')
    rows = manifest.get('episodes')
    if not isinstance(rows, list) or not rows:
        raise ValueError('routing manifest has no episodes')
    ei, board_tilt = _holdouts(manifest['holdout_ei'], manifest['holdout_board_tilt'])
    identities = set()
    for row in rows:
        _load_manifest_entry(path.parent, row, relative_file=True)
        if row['episode_id'] in identities:
            raise ValueError('routing manifest contains duplicate episode ids')
        identities.add(row['episode_id'])
    boards = manifest.get('holdout_board', [])
    if (not isinstance(boards, list) or any(not isinstance(board, str) or not board for board in boards)
            or boards != sorted(set(boards))):
        raise ValueError('invalid board holdout identities')
    if rows != _split_rows(rows, ei, board_tilt, boards):
        raise ValueError('routing manifest contains inconsistent group or holdout assignments')
    return manifest
