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
LEGACY_ACTION_LAYOUT = 'canonical24_v1'
LOCAL_RESIDUAL_LAYOUT = 'fixture_wrist_rotvec_feed_v2'
ACTION_DIMS = {LEGACY_ACTION_LAYOUT: 24, LOCAL_RESIDUAL_LAYOUT: 7}
CHUNK_HORIZON = 8
DIFFUSION_CANDIDATES = 8
STEREO_SIZE = (64, 96)
DIFFUSION_PARAMETERIZATION = 'velocity_ddim_v1'
STEREO_FIELDS = frozenset((
    'left_rgb', 'right_rgb', 'image_valid', 'intrinsics', 'world_from_camera',
    'proprio', 'subgoal', 'wire',
))


class RoutingRecoveryGate:
    """Debounce recoveries independently of one-window safety rejection."""

    def __init__(self):
        self.stage = None
        self.window = -2
        self.high_windows = 0
        self.clear_windows = 0
        self.active = False

    def update(self, window, stage, *, high, keep):
        if stage != self.stage or window != self.window + 1:
            self.high_windows = self.clear_windows = 0
            self.active = False
        self.stage, self.window = stage, window
        self.high_windows = self.high_windows + 1 if high else 0
        self.clear_windows = 0 if keep else self.clear_windows + 1
        if self.active:
            self.active = self.clear_windows < 2
        else:
            self.active = self.high_windows >= 3
        return self.active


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



def _intrinsic_xyz(matrix):
    if torch.is_tensor(matrix):
        pitch = torch.atan2(matrix[..., 0, 2], torch.hypot(matrix[..., 0, 0], matrix[..., 0, 1]))
        return torch.stack((torch.atan2(-matrix[..., 1, 2], matrix[..., 2, 2]),
                            pitch, torch.atan2(-matrix[..., 0, 1], matrix[..., 0, 0])), dim=-1)
    pitch = np.arctan2(matrix[..., 0, 2], np.hypot(matrix[..., 0, 0], matrix[..., 0, 1]))
    return np.stack((np.arctan2(-matrix[..., 1, 2], matrix[..., 2, 2]),
                     pitch, np.arctan2(-matrix[..., 0, 1], matrix[..., 0, 0])), axis=-1)


def _increment_rotation(rotvec):
    if not torch.is_tensor(rotvec):
        return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(*rotvec.shape[:-1], 3, 3)
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*x.shape, 3, 3)
    theta = torch.linalg.vector_norm(rotvec, dim=-1)[..., None, None]
    identity = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    return identity + torch.sinc(theta / torch.pi) * skew + 0.5 * torch.sinc(theta / (2. * torch.pi)).square() * (skew @ skew)


def encode_routing_residual(canonical_action, frame, right_wrist_rot, right_anchor_rot, *, rotation_increment_rad=1. / 60.):
    """Encode one control tick in fixture XYZ, local rotvec, and common axial feed."""
    action = np.asarray(canonical_action, dtype=np.float64)
    frame = np.asarray(frame)
    wrist = np.asarray(right_wrist_rot)
    anchor = np.asarray(right_anchor_rot)
    if action.shape[-1] != 24 or any(m.shape[-2:] != (3, 3) for m in (frame, wrist, anchor)):
        raise ValueError('expected canonical controls and 3×3 wrist/anchor/fixture rotations')
    if not np.isfinite(rotation_increment_rad) or not rotation_increment_rad > 0.:
        raise ValueError('rotation increment scale must be positive')
    local = world_to_fixture_action(action, frame)[..., 12:18].reshape(*action.shape[:-1], 2, 3)
    result = np.empty((*action.shape[:-1], 7), dtype=np.float64)
    result[..., :3] = local[..., 1, :]
    result[..., 1] = 0.5 * (local[..., 1, 1] - local[..., 0, 1])
    result[..., 6] = 0.5 * (local[..., 1, 1] + local[..., 0, 1])
    local_angles = _intrinsic_xyz(anchor.swapaxes(-1, -2) @ wrist)
    target = local_angles + rotation_increment_rad * action[..., 21:24]
    new_wrist = anchor @ Rotation.from_euler('XYZ', target.reshape(-1, 3)).as_matrix().reshape(*target.shape[:-1], 3, 3)
    change = (new_wrist @ wrist.swapaxes(-1, -2)).reshape(-1, 3, 3)
    rotvec = Rotation.from_matrix(change).as_rotvec().reshape(*target.shape)
    result[..., 3:6] = ((rotvec[..., None, :] @ frame)[..., 0, :] / rotation_increment_rad)
    return result


def apply_routing_residual(residual, nominal, frame, right_wrist_rot, right_anchor_rot, *,
                           rotation_increment_rad=1. / 60.):
    """Decode fixture increments into the existing 24D control and retain expert-owned axes."""
    if torch.is_tensor(residual):
        def array(value):
            return torch.as_tensor(value, dtype=residual.dtype, device=residual.device)
        control = array(nominal).expand(*residual.shape[:-1], 24).clone()
        sine, cosine, angle = torch.sin, torch.cos, torch.atan2
    else:
        residual = np.asarray(residual)
        array = np.asarray
        control = np.broadcast_to(nominal, (*residual.shape[:-1], 24)).copy()
        sine, cosine, angle = np.sin, np.cos, np.arctan2
    frame, wrist, anchor = (array(value) for value in (frame, right_wrist_rot, right_anchor_rot))
    if residual.shape[-1] != 7 or any(m.shape[-2:] != (3, 3) for m in (frame, wrist, anchor)):
        raise ValueError('expected seven residual channels and 3×3 wrist/anchor/fixture rotations')
    if not np.isfinite(rotation_increment_rad) or not rotation_increment_rad > 0.:
        raise ValueError('rotation increment scale must be positive')
    local = world_to_fixture_action(control, frame)
    local[..., 13] = residual[..., 6] - residual[..., 1]
    local[..., 15] = residual[..., 0]
    local[..., 16] = residual[..., 6] + residual[..., 1]
    local[..., 17] = residual[..., 2]
    control = fixture_to_world_action(local, frame)
    world_rotvec = (residual[..., None, 3:6] @ frame.swapaxes(-1, -2))[..., 0, :] * rotation_increment_rad
    target = _increment_rotation(world_rotvec) @ wrist
    local_anchor = anchor.swapaxes(-1, -2)
    delta = _intrinsic_xyz(local_anchor @ target) - _intrinsic_xyz(local_anchor @ wrist)
    control[..., 21:24] = angle(sine(delta), cosine(delta)) / rotation_increment_rad
    return control


def augment_routing_stereo(observation, *, generator=None):
    """Vary appearance with shared bench texture and lighting, and independent camera noise."""
    if observation.keys() != STEREO_FIELDS:
        raise ValueError('stereo appearance augmentation accepts only deployment sensor fields')
    pair = torch.stack((observation['left_rgb'], observation['right_rgb']), dim=1)
    if pair.dtype != torch.uint8 or pair.ndim != 5:
        raise ValueError('paired uint8 [batch, camera, channel, height, width] RGB required')
    n, _, _, h, w = pair.shape
    device = pair.device

    def random(shape):
        return torch.rand(shape, device=device, generator=generator)

    pixels = pair.float() / 255.
    shared = (n, 1, 1, 1, 1)
    # Mix only into smooth neutral areas, preserving high-frequency hand/fixture
    # edges and the orange cable from the original sensor pair.
    base = pixels.mean(dim=2, keepdim=True)
    avg = torch.nn.functional.avg_pool2d(base.flatten(0, 1), 3, stride=1, padding=1,
                                         count_include_pad=False).reshape_as(base)
    saturation = (pixels.amax(dim=2, keepdim=True) - pixels.amin(dim=2, keepdim=True))
    bench = (saturation < 0.07) & ((base - avg).abs() < 0.035) & (base > 0.19) & (base < 0.84)
    coarse = random((n, 1, 4, 6))
    smooth = torch.nn.functional.interpolate(coarse, (h, w), mode='bilinear', align_corners=False)
    texture = (0.32 + 0.38 * smooth + 0.09 * (random((n, 1, h, w)) - 0.5))[:, None]
    tint = 0.86 + 0.28 * random((n, 1, 3, 1, 1))
    pixels = torch.lerp(pixels, (texture * tint), bench * (0.15 + 0.40 * random(shared)))
    temperature = 0.19 * (random(shared) - 0.5) * pixels.new_tensor([-1., 0., 1.])[None, None, :, None, None]
    gain = 0.78 + 0.40 * random(shared)
    contrast = 0.75 + 0.50 * random(shared)
    pixels = (0.5 + (pixels - 0.5) * contrast) * gain + temperature + 0.14 * (random(shared) - 0.5)
    blurred = torch.nn.functional.avg_pool2d(pixels.flatten(0, 1), 3, stride=1, padding=1,
                                             count_include_pad=False).reshape_as(pixels)
    pixels = torch.lerp(pixels, blurred, 0.65 * random(shared))
    pixels += (random(pixels.shape) - 0.5) * 0.075 * random(shared)
    py, px = torch.meshgrid(torch.arange(h, device=device) / h, torch.arange(w, device=device) / w, indexing='ij')
    occluder = ((py - random(shared)).abs() <= 0.025 + 0.065 * random(shared)) & (
        (px - random(shared)).abs() <= 0.025 + 0.070 * random(shared))
    occluder &= random(shared) < 0.45
    pixels = torch.where(occluder, 0.15 + 0.60 * random((n, 1, 3, 1, 1)), pixels)
    edited = (255. * pixels.clamp(0., 1.)).round().to(torch.uint8)
    return dict(observation, left_rgb=edited[:, 0], right_rgb=edited[:, 1])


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


def skill_condition(state, *, center_m, axis_xyz, stage, axial_thickness_m=0.):
    """Pack known simulator state for the privileged training and control baselines."""
    center = np.asarray(center_m)
    frame = world_to_fixture_frame(center, axis_xyz)
    nodes = np.asarray(state['nodes_xyz'])
    xyz_indices = np.round(np.linspace(0, nodes.shape[-2] - 1, 17)).astype(np.intp)
    spatial = np.take(nodes, xyz_indices, axis=-2)
    velocities = np.take(np.asarray(state['nodes_vel']), xyz_indices, axis=-2)
    positions = (spatial - center[..., None, :]) @ frame
    velocities = velocities @ frame
    # Compact inputs measure axial positions from the bore entry plane.
    half_thickness = 0.5 * np.asarray(axial_thickness_m, dtype=float)
    positions[..., 1] += half_thickness[..., None]
    origin = center - half_thickness[..., None] * frame[..., :, 1]
    proprio = _proprioception(state['wrist_pos'], state['wrist_rot'], state['active_q'], origin, frame)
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

    def __init__(self, horizon=1, hidden=192, *, action_layout=LEGACY_ACTION_LAYOUT):
        super().__init__()
        if horizon not in (1, CHUNK_HORIZON):
            raise ValueError('routing skill horizon must be 1 or 8')
        self.horizon = horizon
        self.action_layout = action_layout
        self.action_dim = ACTION_DIMS[action_layout]
        self.encoder = nn.Sequential(nn.Linear(SKILL_CONDITION_SIZE, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU())
        self.action_head = nn.Linear(hidden, horizon * self.action_dim)
        self.recovery_head = nn.Linear(hidden, horizon)

    def forward(self, condition):
        hidden = self.encoder(condition)
        actions = 2. * self.action_head(hidden).tanh().reshape(-1, self.horizon, self.action_dim)
        return actions, self.recovery_head(hidden)


class RoutingDDIM(nn.Module):
    """Four-step conditional DDIM over horizon-8 normalized action blocks."""

    def __init__(self, hidden=192, steps=4, *, action_layout=LEGACY_ACTION_LAYOUT):
        super().__init__()
        if not 4 <= steps <= 8:
            raise ValueError('DDIM requires 4–8 steps')
        self.steps = steps
        self.schedule = tuple(np.rint(np.linspace(64, 0, steps + 1)).astype(int).tolist())
        self.action_layout = action_layout
        self.action_dim = ACTION_DIMS[action_layout]
        self.condition = nn.Sequential(nn.Linear(SKILL_CONDITION_SIZE, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.denoiser = nn.Sequential(nn.Linear(hidden + CHUNK_HORIZON * self.action_dim + 2, hidden), nn.SiLU(),
                                      nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, CHUNK_HORIZON * self.action_dim))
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
        return ((velocity - target).square() * mask[..., None]).sum() / (self.action_dim * mask.sum().clamp_min(1))

    @torch.inference_mode()
    def propose(self, condition, *, generator=None, candidates=DIFFUSION_CANDIDATES):
        if condition.shape != (1, SKILL_CONDITION_SIZE) or not 1 <= candidates <= DIFFUSION_CANDIDATES:
            raise ValueError('DDIM requires one fixture observation and a bounded candidate count')
        encoded = self.condition(condition).expand(candidates, -1)
        sample = torch.randn(candidates, CHUNK_HORIZON, self.action_dim, dtype=condition.dtype,
                             device=condition.device, generator=generator)
        for current, previous in zip(self.schedule, self.schedule[1:]):
            t = torch.full((candidates,), current, device=sample.device, dtype=torch.long)
            velocity = self._predict(encoded, sample, t)
            alpha, prior = self.alpha[current], self.alpha[previous]
            signal, sigma = alpha.sqrt(), (1. - alpha).sqrt()
            clean = (signal * sample - sigma * velocity).clamp(-1., 1.)
            noise = sigma * sample + signal * velocity
            sample = prior.sqrt() * clean + (1. - prior).sqrt() * noise
        return 2. * sample


class RoutingStereoStudent(nn.Module):
    """Stereo RGB and camera/proprio conditioning with a supervision-only force output."""

    def __init__(self, embed_dim=32, hidden=128, *, action_layout=LEGACY_ACTION_LAYOUT):
        super().__init__()
        self.action_layout = action_layout
        self.action_dim = ACTION_DIMS[action_layout]
        self.horizon = CHUNK_HORIZON if action_layout == LOCAL_RESIDUAL_LAYOUT else 1
        self.visual = StereoEncoder(embed_dim=embed_dim, num_heads=4)
        self.condition = nn.Sequential(nn.Linear(embed_dim + 18 + 32 + 30 + 5 + 13, hidden),
                                       nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.actor = nn.Linear(hidden, self.horizon * self.action_dim)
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
        return 2. * self.actor(condition).tanh().reshape(-1, self.horizon, self.action_dim), self.contact(condition)


def make_routing_skill(variant, *, action_layout=LEGACY_ACTION_LAYOUT):
    if action_layout not in ACTION_DIMS:
        raise ValueError(f'unknown routing action layout: {action_layout}')
    if variant == 'stereo':
        return RoutingStereoStudent(action_layout=action_layout)
    if variant == 'diffusion':
        return RoutingDDIM(action_layout=action_layout)
    if variant in ('bc', 'dagger', 'chunk'):
        return RoutingSkillActor(CHUNK_HORIZON if variant == 'chunk' else 1, action_layout=action_layout)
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
    model = make_routing_skill(saved_variant, action_layout=checkpoint.get('action_layout', LEGACY_ACTION_LAYOUT)).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    if saved_variant == 'chunk':
        threshold = float(checkpoint.get('recovery_threshold', .65))
        if not 0. < threshold < 1.:
            raise ValueError('routing recovery threshold must be in (0,1)')
        model.recovery_threshold = threshold
    return model.eval()


@torch.inference_mode()
def choose_diffusion(model, condition, frame, fgn_mpc, fgn_state, nominal, *, stage, bore_index,
                     guard, project_chunk=None, decode_chunk=None, active_pegs=(), expect_crossing=False,
                     existing_anchor_drift=0., started_at=None, generator=None, deadline_ms=None,
                     nominal_tensor=None):
    """Propose eight action chunks and execute only a guarded first control in receding horizon."""
    started_at = perf_counter() if started_at is None else started_at
    deadline_ms = fgn_mpc.latency_limit_ms if deadline_ms is None else deadline_ms
    if stage not in SKILL_STAGES or bore_index not in (0, 1):
        raise ValueError('an active bore skill is required for diffusion control')
    if guard is None:
        return RoutingChoice(nominal.copy(), 'native_guard_missing', (perf_counter() - started_at) * 1000)
    compare_to_expert = getattr(fgn_mpc.model, 'architecture', 'v1') == 'v2'
    count = 6 if compare_to_expert else DIFFUSION_CANDIDATES
    sampling = {'candidates': count} if count != DIFFUSION_CANDIDATES else {}
    proposals = model.propose(condition, generator=generator, **sampling)
    if model.action_layout == LOCAL_RESIDUAL_LAYOUT and decode_chunk is None:
        raise ValueError('7D diffusion requires a native canonical action decoder')
    chunks = (fixture_to_world_action(proposals, frame) if decode_chunk is None else decode_chunk(proposals)).clamp(-1., 1.)
    if chunks.shape != (count, CHUNK_HORIZON, 24):
        raise ValueError('decoded diffusion candidates must be canonical 24D action chunks')
    if project_chunk is not None:
        chunks = project_chunk(chunks)
    fixture = fgn_state['fixtures'][0, 4 + bore_index]
    axis = torch.nn.functional.normalize(fixture[3:6], dim=-1)
    nominal_tensor = chunks.new_tensor(nominal) if nominal_tensor is None else nominal_tensor
    if compare_to_expert:
        chunks = torch.cat((chunks, nominal_tensor[None, None].expand(1, CHUNK_HORIZON, -1)))
    delta = chunks[:, 0, 15:18] - nominal_tensor[15:18]
    first = end = None
    if chunks.is_cuda:
        first, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first.record()
    infer_started = perf_counter()
    prediction = fgn_mpc.forecast(fgn_state, chunks)
    if end is not None:
        end.record()
    cpu_inference = (perf_counter() - infer_started) * 1000.
    failure_context = (
        stage == 'thread_bypass', stage == 'thread_bypass', stage != 'thread_send',
        abs(existing_anchor_drift) <= 0.008, True,
    )
    shape_reference = fgn_state['nodes_xyz'][0] + (CHUNK_HORIZON / 60.) * fgn_state['nodes_vel'][0]
    positions = prediction['positions'].mean(dim=1)
    fixture_batch = fgn_state['fixtures'].expand(len(chunks), -1, -1)
    clearance = fixture_signed_distance(positions, fixture_batch)
    score, risk, spread, future = fgn_mpc._scores(
        prediction, fgn_state, axis, fixture[:3], bore_index, delta, delta.new_zeros(3),
        tuple(active_pegs), expect_crossing, existing_anchor_drift, failure_context, shape_reference,
        horizon_mean=positions, horizon_sdf=clearance,
    )
    if stage != 'thread_send':
        exposure = prediction['exposure'].mean(dim=1)
        score += 1.2 * torch.relu(exposure[:, :1] - exposure).amax(-1) / 0.004
    # Horizon SDF estimates improve ranking. The committed first command must
    # pass the separate native continuous sweep on every ensemble prediction.
    intrusion = torch.relu(fgn_state['material'][0, 0] - clearance)
    score += 150.0 * intrusion.amax(dim=(1, 2, 3))
    horizon_clear = intrusion[..., 4 + bore_index].amax(dim=(1, 2)) <= 0.00015
    changes = torch.diff(chunks, dim=1, prepend=nominal_tensor[None, None].expand(len(chunks), 1, -1))
    score += 0.08 * changes.square().mean(dim=(1, 2))
    finite = torch.isfinite(score) & torch.isfinite(risk) & torch.isfinite(spread)
    eligible = finite & horizon_clear
    if compare_to_expert:
        improves = ~eligible[-1] | (score < score[-1] - 1e-5)
    else:
        improves = torch.ones_like(eligible)
    # Compare to the expert at the same task objective. The shortlist limits
    # native clearance checks; neither score authorizes an action by itself.
    uncertainty_limit = min(0.012, max(0.001, float(fgn_mpc.calibration.get('uncertainty_limit_m', 0.012))))
    shortlist = eligible & improves
    if compare_to_expert and fgn_mpc.risk_aware:
        shortlist = shortlist & (risk <= 0.70) & (spread <= uncertainty_limit)
    # A risky low-cost proposal must not crowd a safe alternative out of the shortlist.
    ordered_score = torch.where(shortlist, score, torch.inf)
    ranked = ordered_score[:count].argsort(stable=True)
    ordered = ranked[:2] if compare_to_expert else ranked
    payload = torch.cat((finite[:, None], horizon_clear[:, None], improves[:, None],
                         risk[:, None], spread[:, None], chunks[:, 0], future.flatten(1)), dim=1)
    payload = payload.index_select(0, ordered).cpu().numpy()
    model_ms = first.elapsed_time(end) if first is not None else cpu_inference
    reason = 'nonfinite_prediction'
    risk_value = spread_value = None
    command = nominal
    guard_reserve_ms = 2.0 if compare_to_expert else 0.0
    for row in payload:
        if (perf_counter() - started_at) * 1000. >= deadline_ms - guard_reserve_ms:
            reason = 'deadline'
            break
        valid, clear, beats_nominal, risk_score, spread_score = row[:5]
        if not valid:
            continue
        if not clear:
            if reason == 'nonfinite_prediction':
                reason = 'predicted_bore_horizon'
            continue
        if not beats_nominal:
            if reason == 'nonfinite_prediction':
                reason = 'expert_lower_cost'
            continue
        risk_value, spread_value = float(risk_score), float(spread_score)
        if fgn_mpc.risk_aware and spread_value > uncertainty_limit:
            reason = 'uncertainty'
        elif fgn_mpc.risk_aware and risk_value > 0.70:
            reason = 'failure_risk'
        else:
            proposed = row[5:29].astype(np.float64)
            reason = guard(proposed, row[29:].reshape(future.shape[1:])) or 'applied'
            if reason == 'applied':
                command = proposed
                break
    elapsed = (perf_counter() - started_at) * 1000.
    if elapsed >= deadline_ms:
        command, reason = nominal, 'deadline'
    return RoutingChoice(command.copy(), reason, elapsed, model_ms, count, risk_value, spread_value)
