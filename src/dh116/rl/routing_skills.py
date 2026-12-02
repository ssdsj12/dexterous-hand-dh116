"""Local routing skills and the deployment-only stereo observation contract."""

from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from dh116.rl.cosserat_fgn import fixture_signed_distance
from dh116.rl.routing_mpc import RoutingChoice
from dh116.rl.student_model import StereoEncoder

SKILL_STAGES = ('thread_send', 'thread_bypass', 'thread_receive', 'thread_pull')
SKILL_VARIANTS = ('bc', 'dagger', 'chunk', 'diffusion', 'stereo')
SKILL_CONDITION_SIZE = 155
SKILL_CHECKPOINT_SCHEMA = 'dh116-routing-skill-v1'
CHUNK_HORIZON = 8
DIFFUSION_CANDIDATES = 8
STEREO_SIZE = (64, 96)
DIFFUSION_PARAMETERIZATION = 'velocity_ddim_v1'
STEREO_FIELDS = frozenset((
    'left_rgb', 'right_rgb', 'image_valid', 'intrinsics', 'world_from_camera',
    'proprio', 'subgoal', 'wire',
))


def world_to_fixture_frame(center_m, axis_xyz):
    """Return world-from-fixture rotation with +Y along the fixture's directed axis."""
    center = np.asarray(center_m, dtype=np.float64)
    axis = np.asarray(axis_xyz, dtype=np.float64)
    if (center.shape != axis.shape or center.ndim == 0 or center.shape[-1] != 3
            or not np.isfinite(center).all() or not np.isfinite(axis).all()):
        raise ValueError('finite fixture center and axis [..., 3] are required')
    length = np.linalg.norm(axis, axis=-1, keepdims=True)
    if np.any(length < 1e-10):
        raise ValueError('fixture axis must be nonzero')
    forward = axis / length
    up = np.where(np.abs(forward[..., 2:3]) > 0.9999, [1., 0., 0.], [0., 0., 1.])
    across = np.cross(forward, up)
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    return np.stack((across, forward, np.cross(across, forward)), axis=-1)


def _rotate_action(action, frame, *, to_world):
    # Canonical wrist translations are world-axis offsets. The last six values
    # are intrinsic mount Euler joint rates, like the twelve finger joint rates.
    if action.shape[-1] != 24 or frame.shape[-2:] != (3, 3):
        raise ValueError('canonical [..., 24] action and [..., 3, 3] fixture frame required')
    if torch.is_tensor(action):
        frame = torch.as_tensor(frame, dtype=action.dtype, device=action.device)
        rotated = action.clone()
    else:
        action = np.asarray(action)
        frame = np.asarray(frame, dtype=action.dtype)
        rotated = action.copy()
    if to_world:
        frame = frame.swapaxes(-1, -2)
    translated = action[..., 12:18].reshape(*action.shape[:-1], 2, 3) @ frame
    rotated[..., 12:18] = translated.reshape(*action.shape[:-1], 6)
    return rotated


def world_to_fixture_action(action, frame):
    """Encode the two wrist translation vectors in fixture coordinates."""
    return _rotate_action(action, frame, to_world=False)


def fixture_to_world_action(action, frame):
    """Decode canonical control with world-frame translations and intrinsic joint rates."""
    return _rotate_action(action, frame, to_world=True)


def _proprioception(wrist_pos, wrist_rot, active_q, center, frame):
    wrist_pos = np.asarray(wrist_pos)
    q = np.asarray(wrist_rot)
    joints = np.asarray(active_q)
    if q.shape[-2:] == (2, 4):
        axes = Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix()
        axes = axes.reshape(*q.shape[:-2], 2, 3, 3)
    elif q.shape[-3:] == (2, 3, 3):
        axes = q
    else:
        raise ValueError('wrist rotations require two WXYZ quaternions or rotation matrices')
    pos = (wrist_pos - center[..., None, :]) @ frame
    orientations = (frame.swapaxes(-1, -2)[..., None, :, :] @ axes)[..., :2]
    prefix = wrist_pos.shape[:-2]
    return np.concatenate((5. * pos.reshape(*prefix, 6), orientations.reshape(*prefix, 12),
                           joints.reshape(*prefix, 12) / np.pi), axis=-1)


def _stage_features(stage):
    labels = np.asarray(stage)
    features = labels[..., None] == np.asarray(SKILL_STAGES)
    if not features.any(axis=-1).all():
        raise ValueError('unknown routing skill stage')
    return features


def skill_condition(state, *, center_m, axis_xyz, stage):
    """Pack known simulator state for the privileged training and control baselines."""
    center = np.asarray(center_m)
    frame = world_to_fixture_frame(center, axis_xyz)
    nodes = np.asarray(state['nodes_xyz'])
    xyz_indices = np.round(np.linspace(0, nodes.shape[-2] - 1, 17)).astype(np.intp)
    spatial = np.take(nodes, xyz_indices, axis=-2)
    velocities = np.take(np.asarray(state['nodes_vel']), xyz_indices, axis=-2)
    positions = (spatial - center[..., None, :]) @ frame
    velocities = velocities @ frame
    proprio = _proprioception(state['wrist_pos'], state['wrist_rot'], state['active_q'], center, frame)
    prefix = nodes.shape[:-2]
    omega = (np.asarray(state['wrist_angular_vel']) @ frame).reshape(*prefix, 6)
    contacts = np.concatenate((np.asarray(state['per_finger_n']).reshape(*prefix, 10),
                               np.asarray(state['palm_n']).reshape(*prefix, 2)), axis=-1)
    gravity_length = np.asarray(state['material'])[..., 1:2]
    values = np.concatenate((5. * positions.reshape(*prefix, 51), 2. * velocities.reshape(*prefix, 51),
                             proprio, 0.05 * omega, np.log1p(np.clip(contacts, 0, 30)),
                             4. * gravity_length, _stage_features(stage)), axis=-1)
    if values.shape[-1] != SKILL_CONDITION_SIZE or not np.isfinite(values).all():
        raise ValueError('invalid routing skill features')
    return np.asarray(values, dtype=np.float32)


def stereo_observation(*, left_rgb, right_rgb, image_valid, intrinsics, world_from_camera,
                       wrist_pos, wrist_rot, active_q, stage, estimate, slot):
    """Build a Student observation from actual cameras, reconstructed geometry, and encoders."""
    bore = next((item for item in estimate.bores if item.slot == slot and item.valid), None)
    if bore is None or bore.center_m is None or bore.axis_xyz is None:
        return None
    center = np.asarray(bore.center_m)
    frame = world_to_fixture_frame(center, bore.axis_xyz)
    h, w = STEREO_SIZE
    views = []
    new_intrinsics = np.array(intrinsics, dtype=np.float32, copy=True)
    for side, rgb in enumerate((left_rgb, right_rgb)):
        rgb = rgb.detach() if torch.is_tensor(rgb) else torch.as_tensor(np.ascontiguousarray(rgb))
        if rgb.ndim == 3 and rgb.shape[0] != 3 and rgb.shape[-1] == 3:
            rgb = rgb.permute(2, 0, 1)
        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError('routing stereo RGB must have three channels')
        height, width = rgb.shape[-2:]
        if rgb.dtype == torch.uint8:
            pixels = rgb.float()
        else:
            if not bool((torch.isfinite(rgb) & (rgb >= 0.) & (rgb <= 1.)).all()):
                raise ValueError('floating routing stereo RGB must be finite in [0, 1]')
            pixels = rgb.float() * 255.
        small = torch.nn.functional.interpolate(pixels[None], size=(h, w), mode='area')[0]
        views.append(small.round().to(torch.uint8).contiguous().cpu().numpy())
        # Normalize by the native camera resolution, equivalent to resizing K
        # and dividing the resized focal/center terms by the new dimensions.
        new_intrinsics[side, 0] /= width
        new_intrinsics[side, 1] /= height
    poses = np.array(world_from_camera, dtype=np.float32, copy=True)
    poses[:, :3, :3] = frame.T @ poses[:, :3, :3]
    poses[:, :3, 3] = 5. * ((poses[:, :3, 3] - center) @ frame)
    wire = estimate.wire
    tip_ok = wire.tip_valid and wire.tip_m is not None and wire.tip_tangent_xyz is not None
    tip = ((wire.tip_m - center) @ frame) * 5. if tip_ok else np.zeros(3)
    tangent = wire.tip_tangent_xyz @ frame if tip_ok else np.zeros(3)
    points = np.asarray(wire.points_m)
    midpoint = ((points.mean(axis=0) - center) @ frame) * 5. if wire.valid and len(points) else np.zeros(3)
    return {
        'left_rgb': views[0], 'right_rgb': views[1], 'image_valid': np.asarray(image_valid, dtype=bool),
        'intrinsics': new_intrinsics, 'world_from_camera': poses,
        'proprio': _proprioception(wrist_pos, wrist_rot, active_q, center, frame).astype(np.float32),
        'subgoal': np.r_[_stage_features(stage), bore.confidence].astype(np.float32),
        'wire': np.r_[tip, tangent, midpoint, wire.visible_length_m, wire.confidence, tip_ok, wire.valid].astype(np.float32),
    }


class RoutingSkillActor(nn.Module):
    """Single-step BC or rolling H8 action prediction with a masked recovery head."""

    def __init__(self, horizon=1, hidden=192):
        super().__init__()
        if horizon not in (1, CHUNK_HORIZON):
            raise ValueError('routing skill horizon must be 1 or 8')
        self.horizon = horizon
        self.encoder = nn.Sequential(nn.Linear(SKILL_CONDITION_SIZE, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU())
        self.action_head = nn.Linear(hidden, horizon * 24)
        self.recovery_head = nn.Linear(hidden, horizon)

    def forward(self, condition):
        hidden = self.encoder(condition)
        actions = 2. * self.action_head(hidden).tanh().reshape(-1, self.horizon, 24)
        return actions, self.recovery_head(hidden)


class RoutingDDIM(nn.Module):
    """Four-step conditional DDIM over horizon-8 normalized action blocks."""

    def __init__(self, hidden=192, steps=4):
        super().__init__()
        if not 4 <= steps <= 8:
            raise ValueError('DDIM requires 4–8 steps')
        self.steps = steps
        self.condition = nn.Sequential(nn.Linear(SKILL_CONDITION_SIZE, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.denoiser = nn.Sequential(nn.Linear(hidden + CHUNK_HORIZON * 24 + 2, hidden), nn.SiLU(),
                                      nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, CHUNK_HORIZON * 24))
        grid = torch.linspace(0., 1., 65)
        alpha = torch.cos(((grid + 0.008) / 1.008) * (torch.pi / 2.)).square()
        self.register_buffer('alpha', (alpha / alpha[0]).clamp(1e-4, 1.0))

    def _predict(self, condition, noisy, t):
        phase = t.to(noisy.dtype)[:, None] * (torch.pi / 64.)
        values = torch.cat((condition, noisy.flatten(1), phase.cos(), phase.sin()), dim=-1)
        return self.denoiser(values).reshape_as(noisy)

    def training_loss(self, condition, actions, mask):
        t = torch.randint(1, 65, (len(condition),), device=condition.device)
        alpha = self.alpha[t, None, None]
        noise = torch.randn_like(actions)
        signal, sigma = alpha.sqrt(), (1. - alpha).sqrt()
        clean = actions / 2.
        noisy = torch.where(mask[..., None], signal * clean + sigma * noise, 0.)
        target = signal * noise - sigma * clean
        velocity = self._predict(self.condition(condition), noisy, t)
        return ((velocity - target).square() * mask[..., None]).sum() / (24 * mask.sum().clamp_min(1))

    @torch.inference_mode()
    def propose(self, condition, *, generator=None):
        if condition.shape != (1, SKILL_CONDITION_SIZE):
            raise ValueError('DDIM requires one fixture observation per eight candidates')
        encoded = self.condition(condition).expand(DIFFUSION_CANDIDATES, -1)
        sample = torch.randn(DIFFUSION_CANDIDATES, CHUNK_HORIZON, 24, dtype=condition.dtype,
                             device=condition.device, generator=generator)
        schedule = np.rint(np.linspace(64, 0, self.steps + 1)).astype(int).tolist()
        for current, previous in zip(schedule, schedule[1:]):
            t = torch.full((DIFFUSION_CANDIDATES,), current, device=sample.device, dtype=torch.long)
            velocity = self._predict(encoded, sample, t)
            alpha, prior = self.alpha[current], self.alpha[previous]
            signal, sigma = alpha.sqrt(), (1. - alpha).sqrt()
            clean = (signal * sample - sigma * velocity).clamp(-1., 1.)
            noise = sigma * sample + signal * velocity
            sample = prior.sqrt() * clean + (1. - prior).sqrt() * noise
        return 2. * sample


class RoutingStereoStudent(nn.Module):
    """Stereo RGB and camera/proprio conditioning with a supervision-only force output."""

    def __init__(self, embed_dim=32, hidden=128):
        super().__init__()
        self.visual = StereoEncoder(embed_dim=embed_dim, num_heads=4)
        self.condition = nn.Sequential(nn.Linear(embed_dim + 18 + 32 + 30 + 5 + 13, hidden),
                                       nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.actor = nn.Linear(hidden, 24)
        self.contact = nn.Linear(hidden, 12)

    def forward(self, observation):
        if not isinstance(observation, dict) or observation.keys() != STEREO_FIELDS:
            raise ValueError('routing Stereo Student expects the deployment sensor fields; privileged inputs are forbidden')
        left, right = (observation[key] for key in ('left_rgb', 'right_rgb'))
        if left.dtype != torch.uint8 or right.dtype != torch.uint8:
            raise ValueError('routing stereo image observations must be uint8')
        tokens, keep = self.visual(left.float() / 255., right.float() / 255., observation['image_valid'])
        pooled = (tokens * keep[..., None]).sum(dim=1) / keep.sum(dim=1, keepdim=True).clamp_min(1)
        fields = ('intrinsics', 'world_from_camera', 'proprio', 'subgoal', 'wire')
        condition = self.condition(torch.cat((pooled, *(observation[key].flatten(1) for key in fields)), dim=-1))
        return 2. * self.actor(condition).tanh()[:, None], self.contact(condition)


def make_routing_skill(variant):
    if variant == 'stereo':
        return RoutingStereoStudent()
    if variant == 'diffusion':
        return RoutingDDIM()
    if variant in ('bc', 'dagger', 'chunk'):
        return RoutingSkillActor(CHUNK_HORIZON if variant == 'chunk' else 1)
    raise ValueError(f'unknown routing skill variant: {variant}')


def load_routing_skill(path, device, *, variant=None):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('schema') != SKILL_CHECKPOINT_SCHEMA:
        raise ValueError('unknown routing skill checkpoint schema')
    saved_variant = checkpoint['variant']
    if variant is not None and saved_variant != variant:
        raise ValueError(f'routing skill checkpoint is {saved_variant}, expected {variant}')
    if saved_variant == 'diffusion' and checkpoint.get('parameterization') != DIFFUSION_PARAMETERIZATION:
        raise ValueError('routing DDIM checkpoint requires the current velocity parameterization')
    model = make_routing_skill(saved_variant).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()


@torch.inference_mode()
def choose_diffusion(model, condition, frame, fgn_mpc, fgn_state, nominal, *, stage, bore_index,
                     guard, project_chunk=None, active_pegs=(), expect_crossing=False,
                     existing_anchor_drift=0., started_at=None, generator=None, deadline_ms=None):
    """Propose eight action chunks and execute only a guarded first control in receding horizon."""
    started_at = perf_counter() if started_at is None else started_at
    deadline_ms = fgn_mpc.latency_limit_ms if deadline_ms is None else deadline_ms
    if stage not in SKILL_STAGES or bore_index not in (0, 1):
        raise ValueError('an active bore skill is required for diffusion control')
    if guard is None:
        return RoutingChoice(nominal.copy(), 'native_guard_missing', (perf_counter() - started_at) * 1000)
    chunks = fixture_to_world_action(model.propose(condition, generator=generator), frame).clamp(-1., 1.)
    if project_chunk is not None:
        chunks = project_chunk(chunks)
    fixture = fgn_state['fixtures'][0, 4 + bore_index]
    axis = torch.nn.functional.normalize(fixture[3:6], dim=-1)
    delta = chunks[:, 0, 15:18] - chunks.new_tensor(nominal[15:18])
    first = end = None
    if chunks.is_cuda:
        first, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first.record()
    infer_started = perf_counter()
    prediction = fgn_mpc.model.forward_candidates(fgn_state, chunks)
    if end is not None:
        end.record()
    cpu_inference = (perf_counter() - infer_started) * 1000.
    failure_context = (
        stage == 'thread_bypass', stage == 'thread_bypass', stage != 'thread_send',
        abs(existing_anchor_drift) <= 0.008, True,
    )
    shape_reference = fgn_state['nodes_xyz'][0] + (CHUNK_HORIZON / 60.) * fgn_state['nodes_vel'][0]
    score, risk, spread, future = fgn_mpc._scores(
        prediction, fgn_state, axis, fixture[:3], bore_index, delta, delta.new_zeros(3),
        tuple(active_pegs), expect_crossing, existing_anchor_drift, failure_context, shape_reference,
    )
    positions = prediction['positions'].mean(dim=1)
    if stage != 'thread_send':
        exposure = prediction['exposure'].mean(dim=1)
        score += 1.2 * torch.relu(exposure[:, :1] - exposure).amax(-1) / 0.004
    # Horizon SDF estimates improve ranking. The committed first command must
    # pass the separate native continuous sweep on every ensemble prediction.
    fixture_batch = fgn_state['fixtures'].expand(DIFFUSION_CANDIDATES, -1, -1)
    clearance = fixture_signed_distance(positions, fixture_batch)
    intrusion = torch.relu(fgn_state['material'][0, 0] - clearance)
    score += 150.0 * intrusion.amax(dim=(1, 2, 3))
    horizon_clear = intrusion[..., 4 + bore_index].amax(dim=(1, 2)) <= 0.00015
    changes = torch.diff(chunks, dim=1, prepend=chunks.new_tensor(nominal)[None,None].expand(len(chunks),1,-1))
    score += 0.08 * changes.square().mean(dim=(1, 2))
    finite = torch.isfinite(score) & torch.isfinite(risk) & torch.isfinite(spread)
    eligible = finite & horizon_clear
    ordered = torch.where(eligible, score, torch.inf).argsort()
    payload = torch.cat((finite[:, None], horizon_clear[:, None], risk[:, None], spread[:, None],
                         chunks[:, 0], future.flatten(1)), dim=1)
    payload = payload.index_select(0, ordered).cpu().numpy()
    model_ms = first.elapsed_time(end) if first is not None else cpu_inference
    reason = 'nonfinite_prediction'
    risk_value = spread_value = None
    uncertainty_limit = min(0.012, max(0.001, float(fgn_mpc.calibration.get('uncertainty_limit_m', 0.012))))
    command = nominal
    for valid, clear, risk_score, spread_score, *row in payload:
        if (perf_counter() - started_at) * 1000. >= deadline_ms:
            reason = 'deadline'
            break
        if not valid:
            continue
        if not clear:
            if reason == 'nonfinite_prediction':
                reason = 'predicted_bore_horizon'
            continue
        risk_value, spread_value = float(risk_score), float(spread_score)
        if fgn_mpc.risk_aware and spread_value > uncertainty_limit:
            reason = 'uncertainty'
        elif fgn_mpc.risk_aware and risk_value > 0.70:
            reason = 'failure_risk'
        else:
            proposed = np.asarray(row[:24], dtype=np.float64)
            reason = guard(proposed, np.asarray(row[24:]).reshape(future.shape[1:])) or 'applied'
            if reason == 'applied':
                command = proposed
                break
    elapsed = (perf_counter() - started_at) * 1000.
    if elapsed >= deadline_ms:
        command, reason = nominal, 'deadline'
    return RoutingChoice(command.copy(), reason, elapsed, model_ms, DIFFUSION_CANDIDATES, risk_value, spread_value)
