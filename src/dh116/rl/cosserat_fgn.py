"""Fixture-aware, action-conditioned world model for the 60 Hz routing loop.

The state is measured at the current control boundary. Predictions have
leading [batch, ensemble, horizon] dimensions and use the same 3D frame as
the input. The model's geometry features and uncertainty are for candidate
scoring. Native segment sweeps and hand guards own action admission.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


_VARIANTS = ('full', 'data', 'no_material')


def _validate_variant(variant: str) -> None:
    if variant not in _VARIANTS:
        raise ValueError(f'unknown CosseratFGN variant {variant!r}; expected one of {_VARIANTS}')


def _peg_distance(
    axial: Tensor, radial: Tensor, fixtures: Tensor, normals: bool,
) -> tuple[Tensor, Tensor | None]:
    gaps = torch.stack((radial - fixtures[:, None, :, 9],
                        axial.abs() - fixtures[:, None, :, 10]), dim=-1)
    outside = gaps.clamp_min(0.)
    distance = outside.norm(dim=-1) + gaps.amax(dim=-1).clamp_max(0.)
    if not normals:
        return distance, None

    # Meridian normal coordinates are (axial, radial).
    axial_side = axial.sign()
    cap_nearer = gaps[..., 1] > gaps[..., 0]
    inside_normal = torch.stack((axial_side * cap_nearer, (~cap_nearer).to(axial.dtype)), dim=-1)
    outside_normal = F.normalize(outside.flip(-1), dim=-1)
    outside_normal = outside_normal * torch.stack((axial_side, torch.ones_like(axial_side)), dim=-1)
    normal = torch.where((distance > 0.)[..., None], outside_normal, inside_normal)
    return distance, normal


def _bore_distance(
    axial: Tensor, radial: Tensor, fixtures: Tensor, normals: bool,
) -> tuple[Tensor, Tensor | None]:
    """Distance to the six edges of a chamfered bushing's meridian profile."""
    inner, outer, half, entrance, exit = fixtures[..., 8:13].unbind(dim=-1)
    throat = (half * 0.65).clamp_max(0.0007)
    meridian = torch.stack((
        torch.stack((-half, inner + entrance), dim=-1),
        torch.stack((-throat, inner), dim=-1),
        torch.stack((throat, inner), dim=-1),
        torch.stack((half, inner + exit), dim=-1),
        torch.stack((half, outer), dim=-1),
        torch.stack((-half, outer), dim=-1),
    ), dim=-2)
    edges = (meridian.roll(-1, dims=-2) - meridian)[:, None]
    edge_length_sq = edges.square().sum(dim=-1).clamp_min(1e-16)
    query = torch.stack((axial, radial), dim=-1)[..., None, :]
    relative = query - meridian[:, None]
    along = ((relative * edges).sum(dim=-1) / edge_length_sq).clamp(0., 1.)
    displacement = relative - along[..., None] * edges
    margin, nearest = displacement.norm(dim=-1).min(dim=-1)

    half, throat = half[:, None], throat[:, None]
    chamfer_axial = (half - throat).clamp_min(1e-8)
    local_inner = (inner[:, None]
                   + entrance[:, None] * ((-axial - throat) / chamfer_axial).clamp(0., 1.)
                   + exit[:, None] * ((axial - throat) / chamfer_axial).clamp(0., 1.))
    inside = (axial.abs() <= half) & (radial >= local_inner) & (radial <= outer[:, None])
    signed = torch.where(inside, -margin, margin)
    if not normals:
        return signed, None

    pick = nearest[..., None, None].expand(*nearest.shape, 1, 2)
    closest = displacement.gather(dim=-2, index=pick).squeeze(-2)
    outward = F.normalize(closest, dim=-1) * torch.where(inside, -1., 1.)[..., None]
    edge = edges.expand(-1, axial.shape[1], -1, -1, -1).gather(dim=-2, index=pick).squeeze(-2)
    on_surface = F.normalize(torch.stack((edge[..., 1], -edge[..., 0]), dim=-1), dim=-1)
    return signed, torch.where((margin > 0.)[..., None], outward, on_surface)


def _fixture_distance(
    points: Tensor, fixtures: Tensor, *, normals: bool,
) -> tuple[Tensor, Tensor | None]:
    if points.ndim < 2 or points.shape[-1] != 3 or fixtures.shape != (points.shape[0], 6, 13):
        raise ValueError('fixture queries require points [B,...,3] and fixtures [B,6,13]')

    locations = points.reshape(points.shape[0], -1, 3)
    axis = F.normalize(fixtures[..., 3:6], dim=-1)
    to_point = locations[:, :, None] - fixtures[:, None, :, :3]
    axial = (to_point * axis[:, None]).sum(dim=-1)
    radial_vector = to_point[..., 1:, :] - axial[..., 1:, None] * axis[:, None, 1:, :]
    radial = radial_vector.norm(dim=-1)
    peg, peg_normal = _peg_distance(axial[..., 1:4], radial[..., :3], fixtures[:, 1:4], normals)
    bore, bore_normal = _bore_distance(axial[..., 4:], radial[..., 3:], fixtures[:, 4:], normals)

    active = fixtures[:, None, :, 6] >= 0.
    distance = torch.cat((axial[..., :1], peg, bore), dim=-1).masked_fill(~active, torch.inf)
    distance = distance.reshape(*points.shape[:-1], 6)
    if not normals:
        return distance, None

    meridian_normal = torch.cat((peg_normal, bore_normal), dim=-2)
    radial_unit = F.normalize(radial_vector, dim=-1)
    normal = (meridian_normal[..., :1] * axis[:, None, 1:, :]
              + meridian_normal[..., 1:] * radial_unit)
    plane_normal = axis[:, None, :1, :].expand(-1, locations.shape[1], -1, -1)
    normal = torch.cat((plane_normal, normal), dim=-2).masked_fill(~active[..., None], 0.)
    return distance, normal.reshape(*points.shape[:-1], 6, 3)


def fixture_signed_distance(points: Tensor, fixtures: Tensor) -> Tensor:
    """Signed point SDF in meters with shape [B,...,6] and +inf for empty slots.

    Slots are the table plane, three capped pegs, and two oriented bore
    bushings with the default 0.7 mm throat half-length. The rows are XYZ,
    axis XYZ, kind, pass side, inner radius, outer radius, axial half-length,
    entrance lead-in, and exit lead-out. Subtract wire radius for surface gap.
    """
    return _fixture_distance(points, fixtures, normals=False)[0]


def fixture_signed_distance_and_normal(points: Tensor, fixtures: Tensor) -> tuple[Tensor, Tensor]:
    """Return point SDF and outward 3D unit normals [B,...,6,3] on smooth faces."""
    return _fixture_distance(points, fixtures, normals=True)


def _rod_tangents(positions: Tensor) -> tuple[Tensor, Tensor]:
    edge = F.normalize(positions.diff(dim=-2), dim=-1, eps=1e-6)
    bisector = edge[..., :-1, :] + edge[..., 1:, :]
    interior = torch.where(bisector.norm(dim=-1, keepdim=True) > 1e-6,
                           F.normalize(bisector, dim=-1, eps=1e-6), edge[..., :-1, :])
    return torch.cat((edge[..., :1, :], interior, edge[..., -1:, :]), dim=-2), edge


def _canonical_rotation(rotation: Tensor) -> Tensor:
    largest = rotation.abs().argmax(dim=-1, keepdim=True)
    return F.normalize(rotation, dim=-1) * torch.where(rotation.gather(-1, largest) < 0., -1., 1.)


def _normalize_edges(weights: Tensor) -> Tensor:
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.)



def _ensemble_spread(value: Tensor) -> Tensor:
    # A centered two-pass reduction is faster for the small ensemble axis.
    original_dtype = value.dtype
    if original_dtype in (torch.float16, torch.bfloat16):
        value = value.float()
    variance = (value - value.mean(dim=1, keepdim=True)).square().mean(dim=1)
    zero = variance == 0.
    return variance.masked_fill(zero, 1.).sqrt().masked_fill(zero, 0.).to(original_dtype)


@dataclass
class _InteractionEdges:
    pads_to_rod: Tensor
    rod_to_pads: Tensor
    fixtures_to_rod: Tensor
    rod_to_fixtures: Tensor


class _MessageBlock(nn.Module):
    """A directed rod chain coupled to typed wrist, pad, and fixture nodes."""

    def __init__(self, width: int, interactions: bool):
        super().__init__()
        self.rod = nn.Linear(width * (5 if interactions else 3), width)
        if interactions:
            self.pad = nn.Linear(width * 3, width)
            self.wrist = nn.Linear(width * 2, width)
            self.fixture = nn.Linear(width * 2, width)

    def forward(
        self, rod: Tensor, wrist: Tensor, pad: Tensor, fixture: Tensor,
        edges: _InteractionEdges | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        previous = F.pad(rod[:, :-1], (0, 0, 1, 0))
        following = F.pad(rod[:, 1:], (0, 0, 0, 1))
        rod_inputs = [rod, previous, following]
        if edges is not None:
            rod_inputs.extend((edges.pads_to_rod @ pad.flatten(1, 2), edges.fixtures_to_rod @ fixture))
            pad_neighbors = (edges.rod_to_pads @ rod).reshape_as(pad)
            wrist_neighbors = wrist[:, :, None].expand_as(pad)
            pad_next = pad + F.silu(self.pad(torch.cat((pad, pad_neighbors, wrist_neighbors), dim=-1)))
            wrist = wrist + F.silu(self.wrist(torch.cat((wrist, pad.mean(dim=2)), dim=-1)))
            fixture = fixture + F.silu(self.fixture(torch.cat((fixture, edges.rod_to_fixtures @ rod), dim=-1)))
            pad = pad_next
        return rod + F.silu(self.rod(torch.cat(rod_inputs, dim=-1))), wrist, pad, fixture


@dataclass
class _EncodedScene:
    rod: Tensor
    wrist: Tensor
    fixture: Tensor
    scene: Tensor
    hand_to_rod: Tensor | None


class CosseratFGN(nn.Module):
    """Three typed message-passing layers with independent bootstrapped readouts.

    Rod vertices follow the centerline order and receive material stations in
    the full variant. Pad/rod edges are geometric affinities and fixture/rod
    edges carry point SDF and normal features. Quaternions use WXYZ order.
    The data variant uses the rod chain and global observations with no
    interaction edges or material inputs. The no_material variant drops the
    station coordinates and keeps material properties and physical losses.

    The shared scene encoder sees current state only. A single action conditions
    all horizons as in R15. Optional action chunks condition each horizon on
    the proposed command prefix ending at that horizon. Separate member weights
    and bootstrap masks during training give raw ensemble disagreement.
    Any predictive calibration is fit on held-out episodes by the caller.
    """

    def __init__(
        self, variant: str = 'full', hidden_dim: int = 64, horizon: int = 10, ensemble: int = 4,
        *, position_model: str = 'r15_damped', action_chunk: bool = False,
    ):
        super().__init__()
        _validate_variant(variant)
        if min(hidden_dim, horizon, ensemble) < 1:
            raise ValueError('hidden width, prediction horizon, and ensemble size must be positive')
        if position_model not in ('r15_damped', 'cv_residual'):
            raise ValueError(f'unknown position model {position_model!r}')
        self.position_model = position_model
        self.action_chunk = bool(action_chunk)
        self.variant = variant
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.ensemble = ensemble
        self.interactions = variant != 'data'
        self.material_station = variant == 'full'

        rod_channels = 12 + 27 * self.interactions + 2 * self.material_station
        self.rod_encoder = nn.Linear(rod_channels, hidden_dim)
        self.wrist_encoder = nn.Linear(17, hidden_dim)
        self.pad_encoder = nn.Linear(17, hidden_dim)
        self.fixture_encoder = nn.Linear(19, hidden_dim)
        self.blocks = nn.ModuleList(_MessageBlock(hidden_dim, self.interactions) for _ in range(3))
        self.scene_encoder = nn.Linear(6 * hidden_dim + 4 + 5 * self.interactions, hidden_dim)
        self.action_encoder = nn.Linear(24, hidden_dim)
        self.hand_action_encoder = nn.Linear(12, hidden_dim)
        # Separate affine weights per member and step, drawn in one batched matmul.
        self.rod_head = nn.Linear(hidden_dim, ensemble * horizon * 4)
        self.scene_head = nn.Linear(hidden_dim, ensemble * horizon * 7)
        self.contact_head = nn.Linear(hidden_dim, ensemble * horizon * 4)
        self.topology_head = nn.Linear(hidden_dim, ensemble * horizon * 3)
        if self.position_model == 'cv_residual':
            nn.init.zeros_(self.rod_head.weight)
            nn.init.zeros_(self.rod_head.bias)
        if self.action_chunk:
            self.chunk_head = nn.Linear(48, ensemble * (4 + 7 + 8 + 15), bias=False)
            nn.init.zeros_(self.chunk_head.weight)
            self.chunk_node_gate = nn.Linear(hidden_dim, 4)
        self.register_buffer('_steps', torch.arange(1, horizon + 1, dtype=torch.float32), persistent=False)
        self.register_buffer('_slots', torch.eye(6), persistent=False)
        self.register_buffer('_side', torch.tensor(((-1.,), (1.,))), persistent=False)
        self.register_buffer('_material_scale', torch.tensor((0.005, 0.08, 0.009, 0.006, 0.055)), persistent=False)

    def _encode(self, state: Mapping[str, Tensor]) -> _EncodedScene:
        nodes, vel = state['nodes_xyz'], state['nodes_vel']
        wrist_xyz, fixtures = state['wrist_pos'], state['fixtures']
        origin = wrist_xyz.mean(dim=1, keepdim=True)
        batch, count = nodes.shape[:2]
        tangent, edge = _rod_tangents(nodes)
        turn = F.pad(edge.diff(dim=1), (0, 0, 1, 1))
        rod_features = [(nodes - origin) * 4., vel.clamp(-2., 2.) * 2., tangent, turn]

        wrist = F.silu(self.wrist_encoder(torch.cat((
            (wrist_xyz - origin) * 4., _canonical_rotation(state['wrist_rot']),
            state['wrist_angular_vel'].clamp(-6., 6.) / 3., state['active_q'],
            self._side[None].expand(batch, -1, -1),
        ), dim=-1)))
        pads = state['pad_poses']
        pad_seen = pads[..., 3:].abs().sum(dim=-1, keepdim=True) > 0.
        pad_xyz = torch.where(pad_seen, pads[..., :3] - wrist_xyz[:, :, None], 0.)
        loads = torch.cat((state['per_finger_n'], state['palm_n'][..., None]), dim=-1)
        pad = F.silu(self.pad_encoder(torch.cat((
            pad_xyz * 20., _canonical_rotation(pads[..., 3:]),
            torch.log1p(loads.clamp_min(0.) * 10.)[..., None], state['contact_normal'],
            self._slots[None, None].expand(batch, 2, -1, -1),
        ), dim=-1)))
        fixture_seen = fixtures[..., 6:7] >= 0.
        fixture_features = torch.cat((
            (fixtures[..., :3] - origin) * 4., fixtures[..., 3:8], 10. * fixtures[..., 8:],
            self._slots[None].expand(batch, -1, -1),
        ), dim=-1)
        fixture = F.silu(self.fixture_encoder(fixture_features)).masked_fill(~fixture_seen, 0.)

        edges, hand_to_rod = None, None
        material = state['material'] if self.interactions else None
        if self.interactions:
            signed, normals = fixture_signed_distance_and_normal(nodes, fixtures)
            gap = signed - material[:, None, :1]
            fixture_affinity = torch.exp(-(gap.clamp_min(0.) / 0.08).square())
            rod_features.extend((gap.clamp(-0.05, 0.15).masked_fill(~fixture_seen.transpose(1, 2), 0.) * 20.,
                                 (normals * fixture_affinity[..., None]).flatten(2)))
            if 'material_twist' in state and 'material_twist_mask' in state:
                angle = torch.where(state['material_twist_mask'], state['material_twist'], 0.)
                measured = state['material_twist_mask'].to(nodes.dtype)
                twist_features = torch.stack((angle.sin(), angle.cos() * measured, measured), dim=-1)
            else:
                twist_features = nodes.new_zeros((batch, count, 3))
            rod_features.append(twist_features)

            to_pad = nodes[:, :, None] - pads[..., :3].flatten(1, 2)[:, None]
            pad_affinity = torch.exp(-to_pad.square().sum(dim=-1) / 0.035 ** 2)
            pad_affinity = pad_affinity.masked_fill(~pad_seen.flatten(1, 2).transpose(1, 2), 0.)
            pads_to_rod = _normalize_edges(pad_affinity)
            hand_to_rod = pads_to_rod.reshape(batch, count, 2, 6).sum(dim=-1)
            edges = _InteractionEdges(
                pads_to_rod, _normalize_edges(pad_affinity.transpose(1, 2)),
                _normalize_edges(fixture_affinity), _normalize_edges(fixture_affinity.transpose(1, 2)),
            )

        anchor_seen = state['anchor_s'] >= 0.
        if self.material_station:
            s = state['rest_material_s']
            relative_s = torch.where(anchor_seen[:, None], s - state['anchor_s'][:, None], 0.)
            rod_features.extend((s[..., None], relative_s[..., None]))

        rod = F.silu(self.rod_encoder(torch.cat(rod_features, dim=-1)))
        for block in self.blocks:
            rod, wrist, pad, fixture = block(rod, wrist, pad, fixture, edges)

        anchor = torch.where(anchor_seen[:, None], (state['anchor_xyz'] - origin[:, 0]) * 4., 0.)
        scene_inputs = [
            rod.mean(dim=1), wrist.flatten(1), pad.mean(dim=2).flatten(1),
            fixture.masked_fill(~fixture_seen, 0.).mean(dim=1), anchor, anchor_seen[:, None],
        ]
        if self.interactions:
            scene_inputs.append(torch.log1p(material.clamp_min(0.) / self._material_scale))
        scene = F.silu(self.scene_encoder(torch.cat(scene_inputs, dim=-1)))
        return _EncodedScene(rod, wrist, fixture, scene, hand_to_rod)

    def _decode(self, encoded: _EncodedScene, state: Mapping[str, Tensor], action: Tensor) -> dict[str, Tensor]:
        batch = action.shape[0]
        members, trained_steps = self.ensemble, self.horizon
        steps = action.shape[1] if action.ndim == 3 else trained_steps
        chunk = None
        if action.ndim == 3:
            delta = action - action[:, :1]
            mean_delta = delta.cumsum(dim=1) / self._steps[None, :steps, None]
            chunk = self.chunk_head(torch.cat((delta, mean_delta), dim=-1))
            chunk = chunk.reshape(batch, steps, members, -1).transpose(1, 2)
            action = action[:, 0]
        scene = F.silu(encoded.scene + self.action_encoder(action))
        hand_action = torch.cat((action[:, :12].reshape(batch, 2, 6),
                                 action[:, 12:18].reshape(batch, 2, 3),
                                 action[:, 18:24].reshape(batch, 2, 3)), dim=-1)
        hand = F.silu(encoded.wrist + self.hand_action_encoder(hand_action) + scene[:, None])
        node_context = encoded.rod + scene[:, None]
        if encoded.hand_to_rod is not None:
            node_context = node_context + encoded.hand_to_rod @ hand

        activated_nodes = F.silu(node_context)
        geometry = self.rod_head(activated_nodes).reshape(batch, -1, members, trained_steps, 4)
        geometry = geometry.permute(0, 2, 3, 1, 4)[:, :, :steps]
        if chunk is not None:
            # Apply a scene-conditioned gain to localize each prefix's response.
            gain = self.chunk_node_gate(activated_nodes).sigmoid()
            geometry = geometry + gain[:, None, None] * chunk[..., None, :4]
        step = self._steps[None, None, :steps, None, None]
        dt = step / 60. if self.position_model == 'cv_residual' else step / (60. * (1. + step / 3.))
        ramp = step / trained_steps
        positions = (state['nodes_xyz'][:, None, None] + state['nodes_vel'][:, None, None] * dt
                     + 0.045 * ramp * geometry[..., :3])
        tangents, _ = _rod_tangents(positions)
        twist = torch.pi * ramp[..., 0] * geometry[..., 3].tanh()
        if self.interactions and 'material_twist' in state and 'material_twist_mask' in state:
            twist = twist + torch.where(state['material_twist_mask'], state['material_twist'], 0.)[:, None, None]

        outcome = self.scene_head(scene).reshape(batch, members, trained_steps, 7)[:, :, :steps]
        contact = self.contact_head(hand).reshape(batch, 2, members, trained_steps, 4)
        contact = contact.permute(0, 2, 3, 1, 4)[:, :, :steps]
        topology = self.topology_head(F.silu(encoded.fixture[:, 1:] + scene[:, None]))
        topology = topology.reshape(batch, 5, members, trained_steps, 3).permute(0, 2, 3, 1, 4)[:, :, :steps]
        if chunk is not None:
            outcome = outcome + chunk[..., 4:11]
            contact = contact + chunk[..., 11:19].reshape(batch, members, steps, 2, 4)
            topology = topology + chunk[..., 19:34].reshape(batch, members, steps, 5, 3)
        anchor_drift = 0.012 * ramp[..., 0, 0] * outcome[..., 0]
        exposure = 0.04 * F.softplus(outcome[..., 1] - 2.)
        active = state['fixtures'][:, None, None, 1:, 6] >= 0.
        return dict(
            positions=positions, tangents=tangents, anchor_drift=anchor_drift, exposure=exposure,
            twist=twist, contact_logits=contact,
            topology_logits=topology[..., 0].masked_fill(~active, -20.),
            topology_direction_logits=topology[..., 1:].masked_fill(~active[..., None], 0.),
            failure_logits=outcome[..., 2:],
            position_std=_ensemble_spread(positions),
            anchor_std=_ensemble_spread(anchor_drift),
            exposure_std=_ensemble_spread(exposure),
        )

    def _valid_action(self, action: Tensor) -> bool:
        is_single = action.ndim == 2
        is_chunk = self.action_chunk and action.ndim == 3 and 1 <= action.shape[1] <= self.horizon
        return (is_single or is_chunk) and action.shape[-1] == 24 and action.shape[0] > 0

    def forward(self, state: Mapping[str, Tensor], action: Tensor) -> dict[str, Tensor]:
        """Forecast from current state and one action or optional action prefix per row."""
        nodes = state['nodes_xyz']
        if nodes.ndim != 3 or nodes.shape[-1] != 3 or nodes.shape[1] < 3:
            raise ValueError('nodes_xyz must be [B,V,3] with V >= 3')
        if not self._valid_action(action) or action.shape[0] != nodes.shape[0]:
            raise ValueError('one Canonical24 action or supported chunk is required per batch row')
        return self._decode(self._encode(state), state, action)

    def forward_candidates(self, state: Mapping[str, Tensor], actions: Tensor) -> dict[str, Tensor]:
        """Encode one live scene once and decode all [C,24] or [C,H,24] candidates."""
        nodes = state['nodes_xyz']
        if nodes.ndim != 3 or nodes.shape[0] != 1 or nodes.shape[-1] != 3 or nodes.shape[1] < 3:
            raise ValueError('candidate inference requires one scene [1,V,3] with V >= 3')
        if not self._valid_action(actions):
            raise ValueError('candidate inference requires Canonical24 actions or supported chunks')
        return self._decode(self._encode(state), state, actions)


def _target_mask(target: Mapping[str, Tensor], key: str, value: Tensor) -> Tensor:
    known = torch.isfinite(value)
    if f'{key}_mask' in target:
        mask = target[f'{key}_mask'].bool()
        shape = (*mask.shape, *([1] * (value.ndim - mask.ndim)))
        known = known & mask.reshape(shape)
    return known


def _apply_frame_mask(mask: Tensor, frames: Tensor) -> Tensor:
    return mask.unsqueeze(1) & frames.reshape(*frames.shape, *([1] * (mask.ndim - 2)))


def _masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    valid = mask.expand_as(value)
    return value.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


def _huber(error: Tensor) -> Tensor:
    return F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none')



def _ensemble_energy_score(
    prediction: Tensor, expected: Tensor, known: Tensor, frames: Tensor,
) -> Tensor:
    """Empirical multivariate CRPS for the selected bootstrap ensemble."""
    batch, members, horizon = frames.shape
    # One vector-valued score per rod node, or one scalar score per frame.
    coordinates = prediction.shape[-1] if prediction.ndim == 5 else 1
    samples = prediction.reshape(batch, members, horizon, -1, coordinates)
    observed = expected.reshape(batch, 1, horizon, -1, coordinates)
    labeled = known.reshape(batch, horizon, -1, coordinates).all(dim=-1)
    count = frames.sum(dim=1)[..., None]
    normalizer = count.clamp_min(1)
    errors = (samples - observed).norm(dim=-1)
    accuracy = errors.masked_fill(~frames[..., None], 0.).sum(dim=1) / normalizer
    differences = (samples.unsqueeze(2) - samples.unsqueeze(1)).norm(dim=-1)
    pairs = frames[:, :, None, :, None] & frames[:, None, :, :, None]
    diversity = differences.masked_fill(~pairs, 0.).sum(dim=(1, 2)) / normalizer.square()
    return _masked_mean(accuracy - 0.5 * diversity, labeled & (count > 1))


def _curvature_3d(segment: Tensor, center_spacing: Tensor) -> Tensor:
    return F.normalize(segment, dim=-1, eps=1e-6).diff(dim=-2) / center_spacing[..., None]


def _position_at_station(positions: Tensor, stations: Tensor, query: Tensor) -> Tensor:
    batch = stations.shape[0]
    index = torch.searchsorted(stations.contiguous(), query.reshape(batch, -1).contiguous(), right=True) - 1
    index = index.clamp(0, stations.shape[1] - 2)
    low = stations.gather(1, index).reshape_as(query)
    high = stations.gather(1, index + 1).reshape_as(query)
    fraction = ((query - low) / (high - low).clamp_min(1e-6)).clamp(0., 1.)
    gather = index.reshape(*query.shape, 1, 1).expand(*query.shape, 1, 3)
    start = positions.gather(dim=-2, index=gather).squeeze(-2)
    end = positions.gather(dim=-2, index=gather + 1).squeeze(-2)
    return torch.lerp(start, end, fraction[..., None])


def _pad_centerline_distance(positions: Tensor, pad_xyz: Tensor) -> Tensor:
    segments = positions.diff(dim=-2)[..., None, None, :, :]
    relative = pad_xyz[:, None, :, :, :, None, :] - positions[..., None, None, :-1, :]
    denominator = segments.square().sum(dim=-1).clamp_min(1e-12)
    along = ((relative * segments).sum(dim=-1) / denominator).clamp(0., 1.)
    return (relative - along[..., None] * segments).norm(dim=-1).amin(dim=-1)


class CosseratFGNLoss(nn.Module):
    """Supervised rollout loss, optionally regularized by 3D rod geometry.

    Targets omit the ensemble axis. Optional 'valid' [B,H], per-target
    '<key>_mask', and 'bootstrap_mask' [B,K] gate reported means. Masks may
    omit trailing coordinate axes. Negative class labels mark unknowns.

    'twist' uses measured sectional angles in a transported material frame.
    Both twist angles and their explicit mask are required. A calibrated GJ
    is required for torsional energy. V1 centerline-only demos cannot
    supervise either twist term. The empirical energy score trains ensemble
    uncertainty alongside the individual heads. Calibration still uses a
    separate validation split. The data variant disables physical terms,
    while no_material keeps them and only ablates explicit station inputs.
    """

    _SUPERVISED_WEIGHTS = {
        'position': 1., 'tangent': 0.15, 'anchor_drift': 0.30, 'exposure': 0.35,
        'contact': 0.30, 'topology': 0.25, 'topology_direction': 0.10,
        'failure': 0.30, 'twist_supervision': 0.10, 'uncertainty': 0.10,
    }
    _PHYSICS_WEIGHTS = {
        'stretch': 0.22, 'curvature_3d': 0.05, 'cosserat_energy': 0.025,
        'twist_energy': 0.025, 'fixture': 0.12,
        'anchor_constraint': 0.08, 'pad_constraint': 0.08,
    }

    def __init__(self, variant: str = 'full'):
        super().__init__()
        _validate_variant(variant)
        self.variant = variant

    def _supervised(
        self, prediction: Mapping[str, Tensor], target: Mapping[str, Tensor], frames: Tensor,
    ) -> dict[str, Tensor]:
        zero = prediction['positions'].new_zeros(())
        losses = dict.fromkeys(self._SUPERVISED_WEIGHTS, zero)
        for metric, key, unit, uncertainty_weight in (
            ('position', 'positions', 0.01, 1.), ('anchor_drift', 'anchor_drift', 0.004, 0.5),
            ('exposure', 'exposure', 0.01, 0.5),
        ):
            if key in target:
                labeled = _target_mask(target, key, target[key])
                expected = torch.where(labeled, target[key], 0.).unsqueeze(1)
                losses[metric] = _masked_mean(_huber((prediction[key] - expected) / unit),
                                              _apply_frame_mask(labeled, frames))
                if frames.shape[1] > 1:
                    score = _ensemble_energy_score(prediction[key], expected, labeled, frames)
                    losses['uncertainty'] = losses['uncertainty'] + uncertainty_weight * score / unit

        reference_tangent = target.get('tangents')
        if reference_tangent is not None:
            tangent_known = _target_mask(target, 'tangents', reference_tangent).all(dim=-1)
            reference_tangent = torch.where(tangent_known[..., None], reference_tangent, 0.)
            tangent_known = tangent_known & (reference_tangent.norm(dim=-1) > 1e-6)
            reference_tangent = F.normalize(reference_tangent, dim=-1, eps=1e-6)
        elif 'positions' in target:
            labeled = _target_mask(target, 'positions', target['positions']).all(dim=-1)
            track = torch.where(labeled[..., None], target['positions'], 0.)
            reference_tangent, _ = _rod_tangents(track)
            edge_known = labeled[..., :-1] & labeled[..., 1:]
            tangent_known = torch.cat((edge_known[..., :1], edge_known[..., :-1] & edge_known[..., 1:],
                                       edge_known[..., -1:]), dim=-1)
        if reference_tangent is not None:
            cosine = (prediction['tangents'] * reference_tangent.unsqueeze(1)).sum(dim=-1)
            losses['tangent'] = _masked_mean(1. - cosine.clamp(-1., 1.), _apply_frame_mask(tangent_known, frames))

        for metric, key, output in (
            ('contact', 'contact_mode', 'contact_logits'),
            ('topology_direction', 'topology_direction', 'topology_direction_logits'),
        ):
            if key in target:
                logits = prediction[output]
                classes = logits.shape[-1]
                labels = target[key]
                labeled = _target_mask(target, key, labels) & (labels >= 0) & (labels < classes)
                safe = torch.where(labeled, labels, 0).long().unsqueeze(1).expand(logits.shape[:-1])
                cross_entropy = F.cross_entropy(logits.reshape(-1, classes), safe.reshape(-1), reduction='none')
                losses[metric] = _masked_mean(cross_entropy.reshape_as(safe), _apply_frame_mask(labeled, frames))

        for metric, key, output in (
            ('topology', 'topology_events', 'topology_logits'),
            ('failure', 'failure_events', 'failure_logits'),
        ):
            if key in target:
                logits = prediction[output]
                labels = target[key]
                labeled = _target_mask(target, key, labels) & (labels >= 0.) & (labels <= 1.)
                safe = torch.where(labeled, labels, 0.).to(logits.dtype).unsqueeze(1).expand_as(logits)
                bce = F.binary_cross_entropy_with_logits(logits, safe, reduction='none')
                losses[metric] = _masked_mean(bce, _apply_frame_mask(labeled, frames))

        if self.variant != 'data' and 'twist' in target and 'twist_mask' in target:
            labeled = _target_mask(target, 'twist', target['twist'])
            expected = torch.where(labeled, target['twist'], 0.).unsqueeze(1)
            angle_error = 1. - (prediction['twist'] - expected).cos()
            losses['twist_supervision'] = _masked_mean(angle_error, _apply_frame_mask(labeled, frames))
        return losses

    def _physical(
        self, prediction: Mapping[str, Tensor], state: Mapping[str, Tensor],
        target: Mapping[str, Tensor], frames: Tensor,
    ) -> dict[str, Tensor]:
        positions = prediction['positions']
        zero = positions.new_zeros(())
        losses = dict.fromkeys(self._PHYSICS_WEIGHTS, zero)
        if self.variant == 'data':
            return losses

        stations, material = state['rest_material_s'], state['material']
        rest = stations.diff(dim=-1)[:, None, None].clamp_min(1e-6)
        segment = positions.diff(dim=-2)
        length = segment.norm(dim=-1)
        strain = (length / rest - 1.) / 0.05
        # Average over rest arc so 41- and 81-node rods share the same units.
        stretch = (_huber(strain) * rest).sum(dim=-1) / rest.sum(dim=-1)
        losses['stretch'] = _masked_mean(stretch, frames)

        if 'positions' in target:
            known = _target_mask(target, 'positions', target['positions']).all(dim=-1)
            observed = torch.where(known[..., None], target['positions'], 0.)[:, None]
            center_spacing = 0.5 * (rest[..., 1:] + rest[..., :-1])
            curvature = _curvature_3d(segment, center_spacing)
            measured_curvature = _curvature_3d(observed.diff(dim=-2), center_spacing)
            known_curvature = known[..., :-2] & known[..., 1:-1] & known[..., 2:]
            curvature_error = (curvature - measured_curvature).norm(dim=-1)
            losses['curvature_3d'] = _masked_mean(_huber(0.08 * curvature_error),
                                                  _apply_frame_mask(known_curvature, frames))

            ei, density = material[:, 2], material[:, 4]
            ei, density = ei[:, None, None], density[:, None, None]
            change_squared = curvature.square().sum(dim=-1) - measured_curvature.square().sum(dim=-1)
            bend_residual = 0.5 * ei * (change_squared * center_spacing).sum(dim=-1)
            height_error = positions[..., 2] - observed[..., 2]
            mid_height_error = 0.5 * (height_error[..., :-1] + height_error[..., 1:])
            gravity_residual = 9.81 * density * (mid_height_error * rest).sum(dim=-1)
            # Positions share the gravity-aligned control frame. Compare each
            # forecast to its measurement, including during contact work.
            residual = (bend_residual + gravity_residual) / (0.009 / 0.08)
            known_energy = _apply_frame_mask(known.all(dim=-1), frames) & (ei > 0.) & (density > 0.)
            losses['cosserat_energy'] = _masked_mean(_huber(residual), known_energy)

        if 'twist' in target and 'twist_mask' in target:
            known = _target_mask(target, 'twist', target['twist'])
            measured_edges = _apply_frame_mask(known[..., :-1] & known[..., 1:], frames)
            gj = material[:, None, None, 3:4].clamp_min(0.)
            difference = prediction['twist'].diff(dim=-1)
            twist_strain = torch.atan2(difference.sin(), difference.cos()) / rest
            energy_per_length = 0.5 * (gj / 0.006) * (0.08 * twist_strain).square()
            losses['twist_energy'] = _masked_mean(energy_per_length, measured_edges & (gj > 0.))

        midpoints = (positions[..., :-1, :] + positions[..., 1:, :]) * 0.5
        surfaces = fixture_signed_distance(torch.cat((positions, midpoints), dim=-2), state['fixtures'])
        radius = material[:, None, None, 0].clamp_min(0.)
        overlap = (radius[..., None, None] - surfaces).clamp_min(0.).amax(dim=-1)
        losses['fixture'] = _masked_mean(_huber(overlap / 0.003), frames[..., None])

        if 'anchor_xyz' in target:
            xyz = target['anchor_xyz']
            known = _target_mask(target, 'anchor_xyz', xyz).all(dim=-1) & (state['anchor_s'][:, None] >= 0.)
            anchor_xyz = torch.where(known[..., None], xyz, 0.)
            query = state['anchor_s'][:, None, None] + prediction['anchor_drift']
            on_rod = _position_at_station(positions, stations, query)
            error = (on_rod - anchor_xyz[:, None]).norm(dim=-1)
            over_end = (query - stations[:, None, -1:]).clamp_min(0.)
            under_start = (stations[:, None, :1] - query).clamp_min(0.)
            losses['anchor_constraint'] = _masked_mean(_huber((error + over_end + under_start) / 0.004),
                                                       _apply_frame_mask(known, frames))

        if 'pad_xyz' in target:
            xyz = target['pad_xyz']
            known = _target_mask(target, 'pad_xyz', xyz).all(dim=-1)
            if 'pad_loads' in target:
                known = known & (target['pad_loads'] >= 0.015)
            pad_xyz = torch.where(known[..., None], xyz, 0.)
            distance = _pad_centerline_distance(positions, pad_xyz)
            # Pad poses locate a contact site with finite mesh and sampling
            # uncertainty. Use the relation as a soft proximity term.
            gap = (distance - radius[..., None, None] - 0.003).clamp_min(0.)
            losses['pad_constraint'] = _masked_mean(_huber(gap / 0.01), _apply_frame_mask(known, frames))
        return losses

    def forward(
        self, prediction: Mapping[str, Tensor], state: Mapping[str, Tensor],
        target: Mapping[str, Tensor], bootstrap_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        reference = prediction['positions']
        batch, ensemble, horizon = reference.shape[:3]
        frames = torch.ones((batch, ensemble, horizon), dtype=torch.bool, device=reference.device)
        if 'valid' in target:
            frames = frames & target['valid'].bool()[:, None]
        if bootstrap_mask is None:
            bootstrap_mask = target.get('bootstrap_mask')
        if bootstrap_mask is not None:
            if bootstrap_mask.shape != (batch, ensemble):
                raise ValueError('bootstrap mask must be [B,K]')
            frames = frames & bootstrap_mask.bool()[..., None]

        weights = self._SUPERVISED_WEIGHTS | self._PHYSICS_WEIGHTS
        terms = self._supervised(prediction, target, frames) | self._physical(prediction, state, target, frames)
        return {'total': sum(terms[key] * weight for key, weight in weights.items()), **terms}
