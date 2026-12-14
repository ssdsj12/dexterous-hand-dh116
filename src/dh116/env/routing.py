"""Versioned routing scene contract, typed fixture slots, convex-sector USD authoring and reachability audit."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from dh116.env.contracts import PROJECT_ROOT, linea_coupl__ACTIVE as ACTIVE_JOINTS
from dh116.hand.kinematics import ROUTING_MOUNT_CONTRACT, palm_mount__CONTRACT
from dh116.physics.bore import (
    BoreSpec,
    bake_verified_bore_sdf,
    build_convex_bore_sectors,
    load_verified_sdf,
    rotation_matrix_to_xyzw,
)


ROUTING_SCENE_VERSION = 'dh116-routing-scene-v1'
ROUTING_FIXTURES_VERSION = 'dh116-routing-fixtures-v1'
ROUTING_NODE_COUNT = 81
ROUTING_WIRE_RADIUS_M = 0.005
ROUTING_WIRE_MATERIAL_DENSITY_KG_M3 = 700.0
FIXTURE_SLOT_ORDER = ('pegboard', 'peg_0', 'peg_1', 'peg_2', 'bore_0', 'bore_1')

# Exact translation mapping MuJoCo routing world (wire_x=-0.00262104, table_top_z=0.0)
# to Isaac canonical table world (wire_x=0.430, table_top_z=0.300).
MUJOCO_TO_ISAAC_TRANSLATION_M = (0.43262104187302905, 0.0, 0.300)

ROUTING_ENCLOSURE_LINKS = (
    'finger21_link', 'finger22_link',
    'finger31_link', 'finger32_link',
    'finger41_link', 'finger42_link',
    'finger51_link',
)
EXTRA_ENCLOSING_HAND_LINKS = {
    'left': ROUTING_ENCLOSURE_LINKS,
    'right': ROUTING_ENCLOSURE_LINKS,
}


@dataclass(frozen=True)
class PegSpec:
    """Horizontal cylindrical routing peg protruding along +X from the board."""

    slot: str
    center_m: tuple[float, float, float]
    radius_m: float = 0.016
    half_length_m: float = 0.085
    pass_side: str = 'above'

    def __post_init__(self):
        if self.slot not in ('peg_0', 'peg_1', 'peg_2'):
            raise ValueError(f'invalid peg fixture slot: {self.slot!r}')
        c = np.asarray(self.center_m, dtype=np.float64)
        if c.shape != (3,) or not np.isfinite(c).all():
            raise ValueError('finite 3D peg center required')
        if self.radius_m <= 0.0 or self.half_length_m <= 0.0:
            raise ValueError('positive peg radius and half_length required')
        if self.pass_side not in ('above', 'below'):
            raise ValueError('peg pass_side must be above or below')


@dataclass(frozen=True)
class BoreSlotSpec:
    """Typed bore fixture slot wrapping BoreSpec."""

    slot: str
    bore: BoreSpec

    def __post_init__(self):
        if self.slot not in ('bore_0', 'bore_1'):
            raise ValueError(f'invalid bore fixture slot: {self.slot!r}')


@dataclass(frozen=True)
class RoutingBoardSpec:
    """Fixed-board routing layout with typed, optional fixture slots."""

    name: str
    board_center_m: tuple[float, float, float] | None = (0.247, 0.15, 0.56)
    board_size_m: tuple[float, float, float] = (0.024, 1.08, 0.46)
    pegs: tuple[PegSpec, ...] = ()
    bores: tuple[BoreSlotSpec, ...] = ()
    tabletop_x_shift_m: float = 0.0

    def __post_init__(self):
        used = []
        if self.board_center_m is not None:
            used.append('pegboard')
        for p in self.pegs:
            used.append(p.slot)
        for b in self.bores:
            used.append(b.slot)
        if len(set(used)) != len(used):
            raise ValueError(f'duplicate fixture slots in board {self.name!r}: {used}')
        for s in used:
            if s not in FIXTURE_SLOT_ORDER:
                raise ValueError(f'unknown fixture slot {s!r}')

    @property
    def active_slots(self) -> tuple[str, ...]:
        present = set()
        if self.board_center_m is not None:
            present.add('pegboard')
        present.update(p.slot for p in self.pegs)
        present.update(b.slot for b in self.bores)
        return tuple(s for s in FIXTURE_SLOT_ORDER if s in present)

    @property
    def unused_slots(self) -> tuple[str, ...]:
        active = set(self.active_slots)
        return tuple(s for s in FIXTURE_SLOT_ORDER if s not in active)

    def to_support_scene_dict(self) -> dict:
        """Serialize for USD authoring inside _finish_original_scene."""
        return {
            'version': ROUTING_FIXTURES_VERSION,
            'name': self.name,
            'active_slots': list(self.active_slots),
            'unused_slots': list(self.unused_slots),
            'pegboard': None if self.board_center_m is None else {
                'slot': 'pegboard',
                'center_m': list(self.board_center_m),
                'size_m': list(self.board_size_m),
            },
            'pegs': [asdict(p) for p in self.pegs],
            'bores': [{'slot': b.slot, 'spec': asdict(b.bore)} for b in self.bores],
        }


COMPACT_ROUTING_BOARD = 'one_peg_one_bore_compact'


def _compact_board(base: RoutingBoardSpec, fixture_count: int, rng=None) -> RoutingBoardSpec:
    # The support starts at the board face and ends at the rotated ring shoulder.
    front = 0.420 if rng is None else float(rng.uniform(0.405, 0.425))
    peg_length, radius = (0.100, 0.016) if rng is None else rng.uniform((.085, .012), (.100, .018))
    strut_length, thickness = (.070, .006) if rng is None else rng.uniform((.070, .004), (.090, .012))
    bore = base.bores[0].bore
    peg = base.pegs[0]
    if rng is not None:
        pitch, yaw = np.deg2rad(rng.uniform((0., -25.), (25., 25.)))
        axis = (math.cos(pitch)*math.sin(yaw), math.cos(pitch)*math.cos(yaw), math.sin(pitch))
        bore_y, bore_z = np.asarray(bore.center_m[1:]) + rng.uniform((-.027, -.018), (.027, .018))
        peg_y, peg_z = np.asarray(peg.center_m[1:]) + rng.uniform((-.035, -.018), (.035, .018))
    else:
        axis = bore.axis_xyz
        bore_y, bore_z = bore.center_m[1:]
        peg_y, peg_z = peg.center_m[1:]
    probe = replace(bore, center_m=(front, float(bore_y), float(bore_z)), axis_xyz=axis,
                    axial_thickness_m=float(thickness), board_front_x_m=front)
    shoulder_x = build_convex_bore_sectors(probe)['strut_world']['end_m'][0]
    if fixture_count == 2:
        # Keep the bore channel and the first 10 mm of its receive region inboard
        # of the free peg end. Couple the support lengths while preserving their bounds.
        overhang = front - shoulder_x + (.010 + .5 * float(thickness)) * max(0., axis[0])
        required_length = .015 + overhang
        strut_length = min(strut_length, max(.070, .100 - required_length))
        peg_length = min(.100, max(peg_length, strut_length + required_length))
    bore = replace(probe, center_m=(float(2.*front + strut_length - shoulder_x), float(bore_y), float(bore_z)))
    peg = replace(peg, center_m=(float(front + .5*peg_length), float(peg_y), float(peg_z)),
                  radius_m=float(radius), half_length_m=float(.5*peg_length))
    return replace(
        base, name=COMPACT_ROUTING_BOARD, board_center_m=(front - .5*base.board_size_m[0], *base.board_center_m[1:]),
        pegs=(peg,) if fixture_count == 2 else (), bores=(replace(base.bores[0], bore=bore),),
    )


def preset_routing_boards() -> dict[str, RoutingBoardSpec]:
    """Canonical board presets aligned to MuJoCo reference coordinates (+Isaac offset)."""
    ox, oy, oz = MUJOCO_TO_ISAAC_TRANSLATION_M
    # Reference bore center in MuJoCo axial-native: (0.082, 0.48, 0.293) -> Isaac (0.514621, 0.48, 0.593)
    bore_xyz = (round(ox + 0.082, 6), round(oy + 0.480, 6), round(oz + 0.293, 6))
    board_front_x = round(ox - 0.173, 6)
    board_center = (round(board_front_x - 0.012, 6), 0.18, round(oz + 0.28, 6))

    def single_bore(name: str, axis: tuple[float, float, float]) -> RoutingBoardSpec:
        return RoutingBoardSpec(
            name=name,
            board_center_m=board_center,
            bores=(
                BoreSlotSpec(
                    slot='bore_0',
                    bore=BoreSpec(
                        center_m=bore_xyz,
                        axis_xyz=axis,
                        inner_radius_m=0.008,
                        axial_thickness_m=0.004,
                        board_front_x_m=board_front_x,
                    ),
                ),
            ),
        )

    c15, s15 = math.cos(math.radians(15.0)), math.sin(math.radians(15.0))
    c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    c45, s45 = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))

    # First-edition target: Fixed Board One-Peg-One-Bore.
    # Left Power anchors near (0.54, -0.06, 0.574). Peg_0 at Y=+0.175, Z=0.582 (pass_side='above', top Z=0.603)
    # deflects the span upward before Bore_0 at Y=+0.480, Z=0.575, keeping continuous downward bearing on Peg_0!
    one_peg_one_bore = RoutingBoardSpec(
        name='one_peg_one_bore',
        board_center_m=board_center,
        tabletop_x_shift_m=0.155,
        pegs=(
            PegSpec(
                slot='peg_0',
                center_m=(round(board_front_x + 0.155, 6), 0.175, round(oz + 0.278, 6)),
                radius_m=0.016,
                half_length_m=0.155,
                pass_side='above',
            ),
        ),
        bores=(
            BoreSlotSpec(
                slot='bore_0',
                bore=BoreSpec(
                    center_m=(round(ox + 0.082, 6), 0.480, round(oz + 0.275, 6)),
                    axis_xyz=(0.0, 1.0, 0.0),
                    inner_radius_m=0.008,
                    axial_thickness_m=0.004,
                    board_front_x_m=board_front_x,
                ),
            ),
        ),
    )

    # Separate the fixtures by 112–118 mm so the right hand can turn
    # between groups while the left hand stays within its upstream carriage.
    # A 1.20 m tabletop cable leaves material reserve for both groups.
    two_peg_two_bore = RoutingBoardSpec(
        name='two_peg_two_bore',
        board_center_m=board_center,
        tabletop_x_shift_m=0.175,
        pegs=(
            PegSpec('peg_0', (round(board_front_x + 0.160, 6), 0.040, 0.578), 0.016, 0.160),
            PegSpec('peg_1', (round(board_front_x + 0.160, 6), 0.265, 0.578), 0.016, 0.160),
        ),
        bores=(
            BoreSlotSpec('bore_0', replace(one_peg_one_bore.bores[0].bore, center_m=(bore_xyz[0], 0.153, 0.575))),
            BoreSlotSpec('bore_1', replace(one_peg_one_bore.bores[0].bore, center_m=(bore_xyz[0], 0.383, 0.575))),
        ),
    )

    slalom_three_guided = RoutingBoardSpec(
        name='slalom_three_guided',
        board_center_m=board_center,
        tabletop_x_shift_m=0.155,
        pegs=(
            PegSpec('peg_0', (round(board_front_x + 0.145, 6), -0.150, round(oz + 0.260, 6)), 0.018, 0.145, 'below'),
            PegSpec('peg_1', (round(board_front_x + 0.145, 6), 0.000, round(oz + 0.260, 6)), 0.018, 0.145, 'above'),
            PegSpec('peg_2', (round(board_front_x + 0.145, 6), 0.150, round(oz + 0.260, 6)), 0.018, 0.145, 'below'),
        ),
        bores=(
            BoreSlotSpec('bore_0', BoreSpec((round(ox + 0.060, 6), -0.075, round(oz + 0.260, 6)), (0.0, 1.0, 0.0), 0.008, 0.004, board_front_x_m=board_front_x)),
            BoreSlotSpec('bore_1', BoreSpec((round(ox + 0.082, 6), 0.360, round(oz + 0.275, 6)), (0.0, 1.0, 0.0), 0.008, 0.004, board_front_x_m=board_front_x)),
        ),
    )

    return {
        'horizontal_single_bore': single_bore('horizontal_single_bore', (0.0, 1.0, 0.0)),
        'up15_single_bore': single_bore('up15_single_bore', (0.0, c15, s15)),
        'up30_single_bore': single_bore('up30_single_bore', (0.0, c30, s30)),
        'up45_single_bore': single_bore('up45_single_bore', (0.0, c45, s45)),
        'down15_single_bore': single_bore('down15_single_bore', (0.0, c15, -s15)),
        'outward15_single_bore': single_bore('outward15_single_bore', (s15, c15, 0.0)),
        'one_peg_one_bore': one_peg_one_bore,
        COMPACT_ROUTING_BOARD: _compact_board(one_peg_one_bore, 2),
        'slalom_three_guided': slalom_three_guided,
        'two_peg_two_bore': two_peg_two_bore,
    }


def random_routing_micro_board(
    seed: int, *, fixture_count: int, angle_profile: str = 'legacy', randomize_board_size: bool = False,
) -> RoutingBoardSpec:
    """Sample supported fixture poses around a tested tabletop setup.

    The canonical name selects the expert's motion family. The seed and the
    full serialized board geometry identify the individual arrangement.
    The optional plate dimensions are sampled after the fixture poses to
    preserve the meaning of existing seeds and the peg and strut mounts.
    """
    if fixture_count not in (1, 2):
        raise ValueError('routing micro boards require one bore, optionally with one peg')
    generator = np.random.default_rng(seed)
    family = ('horizontal_single_bore', 'one_peg_one_bore')[fixture_count - 1]
    presets = preset_routing_boards()
    if angle_profile == 'compact_v3':
        board = _compact_board(presets['one_peg_one_bore'], fixture_count, generator)
    else:
        board = _shift_routing_micro_fixtures(presets[family], generator, angle_profile)
    if not randomize_board_size:
        return board
    # Keep the X thickness and face fixed. Even the smallest face leaves room
    # for the full projected peg and bore-strut mount footprints.
    width, height = generator.uniform((.84, .38), (1.22, .50))
    return replace(board, board_size_m=(board.board_size_m[0], float(width), float(height)))


def _shift_routing_micro_fixtures(base, generator, angle_profile):
    slot = base.bores[0]
    bore_position = np.asarray(slot.bore.center_m) + generator.uniform(
        (-0.008, -0.012, -0.006), (0.008, 0.012, 0.006),
    )
    pitch = np.deg2rad(generator.uniform(0.0, 25.0))
    if angle_profile == 'tabletop_v2':
        yaw = np.deg2rad(generator.uniform(-25.0, 25.0))
        bore_axis = (math.cos(pitch) * math.sin(yaw), math.cos(pitch) * math.cos(yaw), math.sin(pitch))
    elif angle_profile == 'legacy':
        azimuth = generator.uniform(-0.4, 0.4)
        bore_axis = (math.sin(pitch) * math.sin(azimuth), math.cos(pitch), math.sin(pitch) * math.cos(azimuth))
    else:
        raise ValueError('unknown routing micro-board angle profile')
    bore = replace(slot.bore, center_m=tuple(map(float, bore_position)), axis_xyz=bore_axis)
    pegs = base.pegs
    if pegs:
        peg = pegs[0]
        delta = generator.uniform((-0.006, -0.012, -0.006), (0.006, 0.012, 0.006))
        position = tuple(map(float, np.asarray(peg.center_m) + delta))
        # Preserve the face of the peg that mates to the supporting plate.
        pegs = (replace(peg, center_m=position, half_length_m=float(peg.half_length_m + delta[0])),)
    return replace(base, pegs=pegs, bores=(replace(slot, bore=bore),))


def author_routing_fixtures_usd(stage, env_prefix: str, fixtures_cfg: dict, origin, table_material_cfg: dict) -> list[str]:
    """Author active typed routing fixtures in USD with open-bore convex-sector PhysX colliders."""
    from pxr import Gf, UsdGeom, UsdPhysics
    from dh116.env.scene import _bind_support_material

    if fixtures_cfg.get('version') != ROUTING_FIXTURES_VERSION:
        raise ValueError('explicit dh116-routing-fixtures-v1 config required')
    off = np.asarray(origin, dtype=np.float64)
    root_path = f'{env_prefix}/RoutingFixtures'
    xf_root = UsdGeom.Xform.Define(stage, root_path)
    xf_root.AddTranslateOp().Set(Gf.Vec3d(*off.tolist()))
    collider_paths = []

    board = fixtures_cfg.get('pegboard')
    if board is not None:
        p_path = f"{root_path}/{board['slot']}"
        cube = UsdGeom.Cube.Define(stage, p_path)
        cube.CreateSizeAttr(1.0)
        c = np.asarray(board['center_m'], dtype=np.float64)
        sz = np.asarray(board['size_m'], dtype=np.float64)
        cube.AddTranslateOp().Set(Gf.Vec3d(*c.tolist()))
        cube.AddScaleOp().Set(Gf.Vec3d(*sz.tolist()))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        collider_paths.append(p_path)

    for peg in fixtures_cfg.get('pegs', ()):
        p_path = f"{root_path}/{peg['slot']}"
        cyl = UsdGeom.Cylinder.Define(stage, p_path)
        cyl.CreateAxisAttr('X')
        cyl.CreateRadiusAttr(float(peg['radius_m']))
        cyl.CreateHeightAttr(float(2.0 * peg['half_length_m']))
        c = np.asarray(peg['center_m'], dtype=np.float64)
        cyl.AddTranslateOp().Set(Gf.Vec3d(*c.tolist()))
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        collider_paths.append(p_path)

    for b_row in fixtures_cfg.get('bores', ()):
        slot = b_row['slot']
        spec = BoreSpec(**b_row['spec'])
        b_group = f'{root_path}/{slot}'
        UsdGeom.Xform.Define(stage, b_group)
        decomp = build_convex_bore_sectors(spec)
        center = np.asarray(spec.center_m, dtype=np.float64)
        frame = spec.frame
        count = int(spec.physx_sectors)
        r_in = float(spec.inner_radius_m)
        r_out = float(spec.inner_radius_m + spec.outer_wall_offset_m)
        radial_thick = r_out - r_in
        r_mid = 0.5 * (r_in + r_out)
        tangential_width = 2.0 * r_in * math.tan(math.pi / count)
        brick_size = (radial_thick, float(spec.axial_thickness_m), tangential_width)

        for s_idx in range(count):
            theta = (2.0 * math.pi * s_idx) / count
            ca, sa = math.cos(theta), math.sin(theta)
            # Local brick axes in bore frame: x_brick = radial outward, y_brick = bore forward, z_brick = tangential
            r_local = np.array([
                [ca, 0.0, -sa],
                [0.0, 1.0, 0.0],
                [sa, 0.0, ca],
            ], dtype=np.float64)
            r_world = frame @ r_local
            q_xyzw = rotation_matrix_to_xyzw(r_world)
            pos_local = np.array([r_mid * ca, 0.0, r_mid * sa], dtype=np.float64)
            pos_world = center + frame @ pos_local

            s_path = f'{b_group}/sector_{s_idx:02d}'
            cube = UsdGeom.Cube.Define(stage, s_path)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(*pos_world.tolist()))
            cube.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Quatd(float(q_xyzw[3]), Gf.Vec3d(*map(float, q_xyzw[:3])))
            )
            cube.AddScaleOp().Set(Gf.Vec3d(*brick_size))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            collider_paths.append(s_path)

        strut = decomp['strut_world']
        if strut is not None:
            p0 = np.asarray(strut['start_m'], dtype=np.float64)
            p1 = np.asarray(strut['end_m'], dtype=np.float64)
            vec = p1 - p0
            seg_len = float(np.linalg.norm(vec))
            if seg_len > 1e-5:
                mid = 0.5 * (p0 + p1)
                z_axis = vec / seg_len
                ref = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
                x_axis = np.cross(ref, z_axis)
                x_axis /= np.linalg.norm(x_axis)
                y_axis = np.cross(z_axis, x_axis)
                xyzw = rotation_matrix_to_xyzw(np.column_stack((x_axis, y_axis, z_axis)))
                st_path = f'{b_group}/strut'
                cap = UsdGeom.Capsule.Define(stage, st_path)
                cap.CreateAxisAttr('Z')
                cap.CreateRadiusAttr(float(strut['radius_m']))
                cap.CreateHeightAttr(seg_len)
                cap.AddTranslateOp().Set(Gf.Vec3d(*mid.tolist()))
                cap.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Quatd(float(xyzw[3]), Gf.Vec3d(*map(float, xyzw[:3])))
                )
                UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
                collider_paths.append(st_path)

    if collider_paths:
        _bind_support_material(stage, env_prefix, collider_paths, table_material_cfg['mu_s'], table_material_cfg['mu_k'])
    return collider_paths


def configure_routing_realistic_renderer(settings, cleanup, *, no_history=False):
    """Apply scoped camera-render settings without editing the USD scene."""
    # The installed Isaac Sim 4.5 RTX settings use operator 6 for ACES.
    overrides = {'/rtx/post/tonemap/op': 6}
    if no_history:
        # Path tracing can sample a frozen pose spatially before it is exported.
        overrides.update({
            '/rtx/rendermode': 'PathTracing',
            '/rtx/post/aa/op': 0,
            '/rtx/post/motionblur/enabled': False,
            '/rtx/resetPtAccumOnAnimTimeChange': True,
            '/rtx/pathtracing/spp': 8,
            '/rtx/pathtracing/totalSpp': 8,
            '/rtx/pathtracing/adaptiveSampling/enabled': False,
            '/rtx/pathtracing/cached/enabled': False,
            '/rtx/pathtracing/lightcache/cached/enabled': False,
            '/rtx/pathtracing/optixDenoiser/enabled': True,
            '/rtx/pathtracing/optixDenoiser/temporalMode/enabled': False,
        })
    for path, value in overrides.items():
        previous = settings.get(path)
        if previous is None:
            cleanup.callback(settings.destroy_item, path)
        else:
            cleanup.callback(settings.set, path, previous)
        settings.set(path, value)
    return overrides


class RoutingRealisticClip:
    """Encode selected lane-zero control windows at their original cadence."""

    fps = 30

    def __init__(self, output, *, start_s, duration_s, control_dt_s):
        self.first = math.ceil(start_s / control_dt_s - 1e-9)
        self.stride = round(1 / (control_dt_s * self.fps))
        self.requested_frames = math.ceil(duration_s * self.fps - 1e-9)
        self.path = output / 'realistic_capture.mp4'
        self.partial = self.path.with_suffix('.partial.mp4')
        self.frame_count = 0
        self.encoder = None

    def wants_frame(self, trial, window):
        offset = window - self.first
        return (trial == 0 and 0 <= offset < self.stride * self.requested_frames
                and offset % self.stride == 0)

    def write(self, rgb):
        if self.encoder is None:
            import subprocess
            import imageio_ffmpeg

            height, width, _ = rgb.shape
            command = [
                imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-n',
                '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
                '-framerate', str(self.fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                '-threads', '2', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(self.partial),
            ]
            self.encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.encoder.stdin.write(np.ascontiguousarray(rgb).tobytes())
        self.frame_count += 1

    def finish(self, *, publish=True):
        report = {'frames': self.frame_count, 'requested_frames': self.requested_frames,
                  'fps': self.fps, 'complete': self.frame_count == self.requested_frames}
        if self.encoder is not None:
            encoder, self.encoder = self.encoder, None
            try:
                encoder.stdin.close()
            finally:
                exit_code = encoder.wait()
            if publish:
                if exit_code:
                    raise RuntimeError(f'realistic video encoder exited with {exit_code}')
                self.partial.replace(self.path)
                report.update(filename=self.path.name, duration_s=self.frame_count / self.fps,
                              sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())
        return report


def routing_studio_profile(config=None):
    """Identify the photometric domain independently of camera calibration."""
    if config is None:
        config = json.loads((PROJECT_ROOT / 'configs/cameras/routing_studio.json').read_bytes())
    encoded = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return config, hashlib.sha256(encoded).hexdigest()


ROUTING_STUDIO_LANE_SPACING_M = 6.0
ROUTING_STUDIO_CLIP_M = (.08, 15.)


def configure_routing_studio_renderer(settings, cleanup=None):
    """Apply the shared real-time RGB recipe and record active renderer readback."""
    recipe = {
        '/rtx/rendermode': 'RayTracedLighting',
        '/rtx/post/aa/op': 0,
        '/rtx/post/motionblur/enabled': False,
        '/rtx/raytracing/cached/enabled': False,
        '/rtx-transient/dlssg/enabled': False,
        '/rtx-transient/dldenoiser/enabled': True,
        '/rtx/post/tonemap/op': 6,
        '/rtx/post/dlss/execMode': 0,
        '/rtx/directLighting/sampledLighting/enabled': True,
        '/rtx/directLighting/sampledLighting/samplesPerPixel': 2,
        '/rtx/reflections/enabled': True,
        '/rtx/indirectDiffuse/enabled': True,
        '/rtx/indirectDiffuse/denoiser/enabled': True,
        '/rtx/transient/resourcemanager/texturestreaming/enabled': True,
    }
    diagnostic_paths = (
        '/rtx/post/tonemap/op', '/rtx/post/dlss/execMode', '/rtx/denoising/enabled',
        '/rtx/denoiser/enabled', '/rtx/denoiser/temporalMode/enabled',
        '/rtx/directLighting/sampledLighting/enabled', '/rtx/directLighting/sampledLighting/samplesPerPixel',
        '/rtx/reflections/enabled', '/rtx/indirectDiffuse/enabled',
    )
    for path, requested in recipe.items():
        previous = settings.get(path)
        if cleanup is not None:
            if previous is None:
                cleanup.callback(settings.destroy_item, path)
            else:
                cleanup.callback(settings.set, path, previous)
        settings.set(path, requested)
    active = {path: settings.get(path) for path in (*recipe, *diagnostic_paths)}
    if any(active[path] != value for path, value in recipe.items()):
        raise RuntimeError(f'studio renderer readback differs from requested settings: {active}')
    return {'settings': active, 'clip_m': list(ROUTING_STUDIO_CLIP_M)}


def _author_routing_studio_set(stage, base, origins, wall, bench, bind, config, *, lane_targets=()):
    from pxr import Gf, UsdGeom, UsdLux

    props = (
        ('EnclosureBack', (-.35, .15, 1.40), (.035, 8., 3.4), wall),
        ('EnclosureReturn', (1.35, 2.35, 1.40), (3.40, .035, 3.4), wall),
        ('LabFloor', (.75, .15, -.032), (4., 3.8, .060), bench),
    )
    for lane, origin in enumerate(origins):
        lane_scope = f'{base}/Studio{lane}'
        UsdGeom.Scope.Define(stage, lane_scope)
        for name, center, size, material in props:
            cube = UsdGeom.Cube.Define(stage, f'{lane_scope}/{name}')
            cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, np.asarray(origin) + center)))
            cube.AddScaleOp().Set(Gf.Vec3d(*size))
            bind(cube.GetPrim(), material)
        key = UsdLux.RectLight.Define(stage, f'{lane_scope}/OverheadSoftbox')
        key.CreateWidthAttr(1.35)
        key.CreateHeightAttr(.95)
        key.CreateIntensityAttr(config['key_intensity'])
        key.CreateColorAttr(Gf.Vec3f(.96, .98, 1.))
        key.AddTranslateOp().Set(Gf.Vec3d(*map(float, np.asarray(origin) + [.57, .08, 1.65])))
        if lane_targets:
            light_api = UsdLux.LightAPI(key.GetPrim())
            for collection in (light_api.GetLightLinkCollectionAPI(), light_api.GetShadowLinkCollectionAPI()):
                collection.CreateIncludeRootAttr(False)
                collection.CreateIncludesRel().SetTargets([lane_scope, *lane_targets[lane]])
    fill = UsdLux.DomeLight.Define(stage, f'{base}/StudioFill')
    fill.CreateIntensityAttr(config['fill_intensity'])


def _routing_physics_visual_guard(stage, env_prefixes):
    # Resolve instance proxies too: expanding a render-only subtree must leave
    # every rigid body, collision setting and physics material relationship intact.
    from pxr import Usd, UsdPhysics

    result = {}
    for prefix in env_prefixes:
        root = stage.GetPrimAtPath(prefix)
        if not root:
            continue
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not (prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI)):
                continue
            key = str(prim.GetPath())
            attributes = tuple(sorted((a.GetName(), str(a.Get())) for a in prim.GetAttributes()
                                      if a.GetName().startswith(('physics:', 'physx'))))
            bindings = tuple(sorted((r.GetName(), tuple(str(t) for t in r.GetTargets()))
                                    for r in prim.GetRelationships()
                                    if r.GetName().startswith(('physics:', 'physx', 'material:binding:physics'))))
            physical_schemas = tuple(name for name in prim.GetAppliedSchemas()
                                     if name.lower().startswith(('physics','physx')))
            result[key] = (physical_schemas, attributes, bindings)
    return result


def author_routing_stereo_dataset_visuals(stage, env_prefixes, origins, scope, profile, seed, *,
                                          studio=False, board=None, fixture_offset=None):
    """Change visible appearance for supervised native RGB capture without altering physics."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    rng = np.random.default_rng(seed)
    base = f'{scope}/DatasetAppearance'
    UsdGeom.Scope.Define(stage, base)

    def surface(name, rgb, roughness):
        material = UsdShade.Material.Define(stage, f'{base}/{name}')
        shader = UsdShade.Shader.Define(stage, f'{base}/{name}/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        return material

    def bind(prim, material):
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        for purpose in (UsdShade.Tokens.full, UsdShade.Tokens.preview):
            api.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose=purpose)

    if profile == 'orange':
        cable = np.array([.58, .154, .021]) * rng.uniform(.85, 1.2)
        bench = np.array([.13, .16, .19]) * rng.uniform(.8, 1.2)
    elif profile == 'black_on_dark':
        bench = np.array([.032, .034, .036]) * rng.uniform(.85, 1.16)
        cable = bench * rng.uniform(.68, .96)
    else:
        palette = np.array([[.055, .073, .102], [.19, .23, .26], [.34, .29, .19], [.48, .24, .08]])
        cable = palette[int(rng.integers(len(palette)))] * rng.uniform(.80, 1.2)
        bench = np.array([.075, .084, .092]) * rng.uniform(.65, 1.45)

    config, studio_sha = routing_studio_profile() if studio else ({}, None)
    if studio:
        if board is None:
            raise ValueError('studio dressing needs the routed fixture layout')
        bench = np.asarray(config['table_rgb'])
        if profile == 'black_on_dark':
            cable = np.asarray(config['dark_cable_rgb'])
        elif profile in ('orange', 'compact_markerless'):
            cable = np.asarray(config['orange_cable_rgb'])
        original_physics = _routing_physics_visual_guard(stage, env_prefixes)
        wall = surface('StudioWall', config['wall_rgb'], config['wall_roughness'])
        floor = surface('StudioFloor', [.09, .11, .13], .86)
        lane_targets = tuple((prefix, f'{base}/Lane{lane}', f'{scope}/Wire_{lane}')
                             for lane, prefix in enumerate(env_prefixes)) if len(env_prefixes) > 1 else ()
        _author_routing_studio_set(stage, base, origins, wall, floor, bind, config, lane_targets=lane_targets)
    else:
        table_material = surface('MatteTable', bench, .84)
        fixture_material = surface('NeutralFixture', [.22, .235, .248], .48)
    props = [surface(f'Prop{i}', rng.uniform(.055, .35, 3), .84) for i in range(6)] if profile == 'unseen_background' else ()
    for lane, (prefix, origin) in enumerate(zip(env_prefixes, origins, strict=True)):
        if studio:
            lane_scope = f'{base}/Lane{lane}'
            UsdGeom.Scope.Define(stage, lane_scope)
            author_routing_realistic_visuals(
                stage, prefix, origin, board, lane_scope, studio_config=config, fixture_offset=fixture_offset)
        else:
            for suffix, material in (('Table', table_material), ('RoutingFixtures', fixture_material)):
                prim = stage.GetPrimAtPath(f'{prefix}/{suffix}')
                if prim:
                    bind(prim, material)
        for i in range(12 if props else 0):
            # Place props beyond the working table on the rear and lateral sides of the camera view.
            offset = np.array([rng.uniform(-.32, .08), rng.uniform(-.9, .9), rng.uniform(.08, .55)])
            prop_path = f'{lane_scope}/Prop{i}' if studio else f'{base}/Lane{lane}Prop{i}'
            prop = UsdGeom.Cube.Define(stage, prop_path)
            prop.CreateSizeAttr(1.)
            prop.AddTranslateOp().Set(Gf.Vec3d(*map(float, origin + offset)))
            prop.AddScaleOp().Set(Gf.Vec3d(*rng.uniform([.03, .035, .06], [.14, .16, .29])))
            bind(prop.GetPrim(), props[i % len(props)])
    if studio:
        if _routing_physics_visual_guard(stage, env_prefixes) != original_physics:
            raise RuntimeError('full studio dressing changed physical USD properties')
        return dict(cable_rgb=cable.tolist(), bench_rgb=bench.tolist(), studio_sha256=studio_sha,
                    dressed_lanes=len(env_prefixes), preserved_physics_prims=len(original_physics),
                    background_props_per_lane=12 if props else 0, colored_markers=False, seed=seed,
                    wire_material=surface('StudioCable', cable, .67 if profile == 'black_on_dark' else .59))
    key = UsdLux.DistantLight.Define(stage, f'{base}/AngledKey')
    light_rotation = rng.uniform([-53., -25., -35.], [-12., 25., 35.])
    key.AddRotateXYZOp().Set(Gf.Vec3f(*light_rotation))
    intensity = float(rng.uniform(650., 1600.))
    key.CreateIntensityAttr(intensity)
    key.CreateAngleAttr(float(rng.uniform(2., 12.)))
    return {'cable_rgb': cable.tolist(), 'bench_rgb': bench.tolist(), 'key_intensity': intensity,
            'key_rotation_xyz_deg': light_rotation.tolist(), 'background_props_per_lane': 12 if props else 0,
            'colored_markers': False, 'seed': seed}


def author_routing_realistic_visuals(stage, env_prefix, origin, board: RoutingBoardSpec, scope, *,
                                     studio_config=None, fixture_offset=None):
    # Shared hero and stereo dressing. Only the legacy hero owns its lighting here.
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
    from dh116.physics.geometry import DISTAL_PAD_LINKS

    origin = np.asarray(origin, dtype=float)
    config = studio_config or {}
    fixture_origin = origin if fixture_offset is None else origin + np.asarray(fixture_offset,dtype=float)
    base = f'{scope}/Realistic'
    UsdGeom.Scope.Define(stage, base)

    def material(name, rgb, roughness, metallic=0.0):
        mat = UsdShade.Material.Define(stage, f'{base}/{name}')
        shader = UsdShade.Shader.Define(stage, f'{base}/{name}/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        return mat

    def bind(prim, mat, *, strong=False):
        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        purposes = (UsdShade.Tokens.full, UsdShade.Tokens.preview)
        if strong:
            # Hydra can resolve allPurpose on an instanced hand visual. Its
            # collision meshes are sibling prims with separate physics bindings.
            purposes = (*purposes, UsdShade.Tokens.allPurpose)
        for purpose in purposes:
            binding.Bind(mat,
                         bindingStrength=(UsdShade.Tokens.strongerThanDescendants if strong
                                          else UsdShade.Tokens.weakerThanDescendants),
                         materialPurpose=purpose)

    def mesh(name, points, faces, mat):
        item = UsdGeom.Mesh.Define(stage, f'{base}/{name}')
        item.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        item.CreateDoubleSidedAttr(True)
        item.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))
        item.CreateFaceVertexCountsAttr([len(face) for face in faces])
        item.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        bind(item.GetPrim(), mat)

    bench = material('AntistaticBench',config.get('table_rgb',(.044,.060,.072)),
                     config.get('table_roughness',.76))
    steel = material('SatinSteel', (0.44, 0.49, 0.52), 0.33, 0.87)
    wall = material('LabWall', (0.39, 0.42, 0.45), 0.87)
    hand_shell = material('SatinAnodizedHand', (0.32, 0.35, 0.38), 0.44, 0.58)
    aluminum = material('AnodizedFrame',config.get('board_finish_rgb',(.21,.28,.34)),
                        config.get('board_finish_roughness',.38),.68)
    recess = material('PerforationShadow', (0.011, 0.016, 0.020), 0.85)
    scale = material('GridEtching', (0.50, 0.63, 0.67), 0.48, 0.25)
    nylon = material('Nylon', (0.085, 0.095, 0.102), 0.58)
    rubber = material('Silicone', (0.020, 0.025, 0.027), 0.82)
    pvc = material('OrangePVC', (0.64, 0.18, 0.037), 0.59)

    for path, surface in ((f'{env_prefix}/Table', bench), (f'{env_prefix}/leftHand', hand_shell),
                          (f'{env_prefix}/rightHand', hand_shell)):
        root = stage.GetPrimAtPath(path)
        if not root:
            continue
        if surface == hand_shell:
            # Hydra batches instanced renders with the prototype's original
            # material. Expand only the separate visual references in play mode.
            from pxr import UsdPhysics

            for prim in tuple(Usd.PrimRange(root)):
                if prim.IsInstance() and prim.GetName() == 'visuals':
                    subtree = Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                    if not any(item.HasAPI(UsdPhysics.CollisionAPI) or item.HasAPI(UsdPhysics.RigidBodyAPI)
                               for item in subtree):
                        prim.SetInstanceable(False)
                        parts = set(prim.GetPath().pathString.split('/'))
                        bind(prim, rubber if parts.intersection(DISTAL_PAD_LINKS) else surface, strong=True)
        for prim in Usd.PrimRange(root):
            visible_surface = prim.IsA(UsdGeom.Gprim) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
            if visible_surface:
                parts = set(prim.GetPath().pathString.split('/'))
                visual_only = surface == hand_shell and 'visuals' in parts
                if surface != hand_shell or visual_only or studio_config is None:
                    bind(prim, rubber if parts.intersection(DISTAL_PAD_LINKS) else surface, strong=visual_only)

    fixtures = f'{env_prefix}/RoutingFixtures'
    if board.board_center_m is not None:
        board_prim = stage.GetPrimAtPath(f'{fixtures}/pegboard')
        if board_prim:
            bind(board_prim, aluminum)
        bx, by, bz = board.board_center_m
        sx, sy, sz = board.board_size_m
        front = bx + 0.5 * sx
        lower_z = bz - 0.5 * sz
        y_cells = np.arange(-0.5 * sy + 0.025, 0.5 * sy, 0.050) + by
        z_cells = np.arange(-0.5 * sz + 0.025, 0.5 * sz, 0.050) + bz
        angles = np.arange(16) * (2 * np.pi / 16)
        discs = [
            np.column_stack((np.full(16, front + 0.0003),
                             y + 0.0042 * np.cos(angles), z + 0.0042 * np.sin(angles))) + fixture_origin
            for y in y_cells for z in z_cells
        ]
        mesh('RecessedPerforations', np.concatenate(discs), [tuple(range(16 * i, 16 * (i + 1)))
             for i in range(len(discs))], recess)
        etch = np.array(((0, -0.001, 0), (0, 0.001, 0), (0, 0.001, 0.007), (0, -0.001, 0.007)))
        mesh('Etched50mmTicks', np.concatenate([
            etch + fixture_origin + [front + 0.0004, y, lower_z + 0.011] for y in y_cells
        ]), [tuple(range(4 * i, 4 * (i + 1))) for i in range(len(y_cells))], scale)
        # Two beveled feet support the board visually, outside the fixture namespace.
        outline = np.array(((-.050, -.028), (.062, -.028), (.072, -.018), (.072, .018),
                            (.062, .028), (-.050, .028), (-.060, .018), (-.060, -.018)))
        for i, y in enumerate((by - 0.38 * sy, by + 0.38 * sy)):
            height = max(0.018, lower_z - 0.300 + 0.015)
            xy = outline + [bx, y]
            points = np.vstack((np.c_[xy, np.full(8, .300)], np.c_[xy, np.full(8, .300 + height)])) + fixture_origin
            faces = [(j, (j + 1) % 8, (j + 1) % 8 + 8, j + 8) for j in range(8)]
            mesh(f'BeveledFoot_{i}', points, faces + [tuple(range(8)), tuple(range(8, 16))], steel)

    for peg in board.pegs:
        peg_prim = stage.GetPrimAtPath(f'{fixtures}/{peg.slot}')
        if peg_prim:
            bind(peg_prim, steel)
        flange = UsdGeom.Cylinder.Define(stage, f'{base}/{peg.slot}_Flange')
        flange.CreateAxisAttr('X')
        flange.CreateRadiusAttr(peg.radius_m + 0.008)
        flange.CreateHeightAttr(0.012)
        flange.AddTranslateOp().Set(Gf.Vec3d(*map(float, fixture_origin + peg.center_m
                                                + [-peg.half_length_m + 0.006, 0., 0.])))
        bind(flange.GetPrim(), steel)

    for item in board.bores:
        bore = item.bore
        group = stage.GetPrimAtPath(f'{fixtures}/{item.slot}')
        if group:
            for prim in group.GetChildren():
                if prim.GetName().startswith('sector_'):
                    UsdGeom.Imageable(prim).MakeInvisible()
                elif prim.GetName() == 'strut':
                    bind(prim, steel)
        inner = bore.profile_stations()
        half = 0.5 * bore.axial_thickness_m
        outer = bore.outer_radius_m()
        radial = tuple(inner) + ((half, outer - .001), (half - .001, outer),
                                 (-half + .001, outer), (-half, outer - .001))
        sides = 96
        angle = np.arange(sides) * (2 * np.pi / sides)
        rings = np.concatenate([np.column_stack((r * np.cos(angle), np.full(sides, y), r * np.sin(angle)))
                                for y, r in radial])
        faces = [(i * sides + j, i * sides + (j + 1) % sides,
                  ((i + 1) % len(radial)) * sides + (j + 1) % sides, ((i + 1) % len(radial)) * sides + j)
                 for i in range(len(radial)) for j in range(sides)]
        mesh(f'{item.slot}_NylonBushing', rings @ bore.frame.T + fixture_origin + bore.center_m, faces, nylon)

    if studio_config is None:
        _author_routing_studio_set(stage, base, (origin,), wall, bench, bind,
                                   {'key_intensity': 3900., 'fill_intensity': 450.})
    return pvc


def verify_unused_fixture_slots_absent(stage, env_prefix: str, board_spec: RoutingBoardSpec, mesh_names: tuple[str, ...]) -> dict:
    """Verify unused typed fixture slots do not exist in USD or in DeformX SdfStore."""
    root_path = f'{env_prefix}/RoutingFixtures'
    usd_present = []
    for slot in FIXTURE_SLOT_ORDER:
        prim = stage.GetPrimAtPath(f'{root_path}/{slot}')
        if prim and prim.IsValid():
            usd_present.append(slot)
    sdf_present = [s for s in FIXTURE_SLOT_ORDER if s in mesh_names]
    for unused in board_spec.unused_slots:
        if unused in usd_present or unused in sdf_present:
            raise ValueError(f'unused fixture slot {unused!r} leaked into USD ({usd_present}) or SDF ({sdf_present})')
    return {
        'active_slots': list(board_spec.active_slots),
        'unused_slots': list(board_spec.unused_slots),
        'usd_present': usd_present,
        'sdf_present': sdf_present,
        'isolated': True,
    }


def _bake_or_load_extra_hand_sdfs(root: Path, base_archive, base_reset) -> dict:
    """Bake once and cache the missing enclosing finger phalanx SDFs for full Power/Pinch enclosure."""
    cache_dir = root / 'build/scene_bundle/routing'
    cache_path = cache_dir / 'extra_hand_phalanges_v2.npz'
    meta_path = cache_dir / 'extra_hand_phalanges_v2.json'
    if cache_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        actual_sha = hashlib.sha256(cache_path.read_bytes()).hexdigest()
        if actual_sha == meta.get('npz_sha256'):
            with np.load(cache_path, allow_pickle=False) as data:
                arrays = dict(data)
            return {'meta': meta, 'arrays': arrays}

    from pxr import Usd
    from scipy.spatial import ConvexHull
    import torch
    from dh116.env.scene import read_surface

    sdf_mod = load_verified_sdf(root)
    bake_mesh = sdf_mod.bake_mesh
    bake_dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    plan = base_archive.mesh_plan
    margin = float(plan['cfg']['table']['sdf_margin_m'])
    spacing = 0.001
    assets = base_archive.scene_inputs['assets']

    arrays = {}
    items = {}
    for side, links in EXTRA_ENCLOSING_HAND_LINKS.items():
        stage = Usd.Stage.Open(str(root / assets[side]))
        root_prim = stage.GetDefaultPrim().GetPath()
        thumb_pad = plan['bindings'][f'{side}.finger14_link']
        for link in links:
            label = f'{side}.{link}'
            if label in plan['bindings']:
                continue
            surface = read_surface(stage, str(root_prim.AppendChild(link)))
            shape = np.asarray(surface['points_body'], dtype=np.float32)
            hull = ConvexHull(shape)
            tris = hull.simplices.copy()
            a, b, c = shape[tris].transpose((1, 0, 2))
            reverse = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
            tris[reverse] = tris[reverse][:, (0, 2, 1)]
            grid = bake_mesh(shape, tris, spacing, margin, device=bake_dev)
            vals = np.asarray(grid.values, dtype=np.float32)
            orig = np.asarray(grid.origin, dtype=np.float32)
            arrays[f'{label}.values'] = vals
            arrays[f'{label}.origin'] = orig
            sdf_sha = hashlib.sha256(orig.tobytes() + vals.tobytes()).hexdigest()
            items[label] = {
                'side': side,
                'body_name': link,
                'spacing': float(grid.spacing),
                'source_usd_sha256': thumb_pad['source_usd_sha256'],
                'frame': thumb_pad['frame'],
                'unit': thumb_pad['unit'],
                'source_geometry_sha256': surface['geometry_sha256'],
                'sdf_sha256': sdf_sha,
            }

    cache_dir.mkdir(parents=True, exist_ok=True)
    with cache_path.open('wb') as f:
        np.savez_compressed(f, **arrays)
    npz_sha = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    meta = {'schema': 'dh116-routing-hand-enclosure-v1', 'npz_sha256': npz_sha, 'items': items}
    meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return {'meta': meta, 'arrays': arrays}


def _bake_peg_sdf(peg: PegSpec, *, spacing_m: float = 0.0015, margin_m: float = 0.015) -> dict:
    """Bake a horizontal X-axis cylinder SDF with rounded end-caps for smooth peg routing."""
    sdf_mod = load_verified_sdf()
    r = float(peg.radius_m)
    hl = float(peg.half_length_m)
    bevel = min(0.003, 0.25 * r)

    def phi(pts):
        x = np.abs(pts[:, 0]) - (hl - bevel)
        rad = np.hypot(pts[:, 1], pts[:, 2]) - (r - bevel)
        d = np.column_stack((x, rad))
        return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(np.max(d, axis=1), 0.0) - bevel

    lo = np.array([-hl - margin_m, -r - margin_m, -r - margin_m], dtype=np.float64)
    hi = -lo
    grid = sdf_mod.from_function(phi, lo, hi, spacing_m)
    vals = np.asarray(grid.values, dtype=np.float32)
    orig = np.asarray(grid.origin, dtype=np.float32)
    return {
        'values': vals,
        'origin': orig,
        'spacing_m': float(grid.spacing),
        'sdf_sha256': hashlib.sha256(orig.tobytes() + vals.tobytes()).hexdigest(),
    }


def routing_board_sdf(size_m):
    """Use the physical pegboard's rounded-box distance in its local frame."""
    return load_verified_sdf().sdf_box(0.5 * np.asarray(size_m, dtype=np.float64), round=0.003)


def _bake_board_sdf(size_m: tuple[float, float, float], *, spacing_m: float = 0.005, margin_m: float = 0.020) -> dict:
    sdf_mod = load_verified_sdf()
    half = 0.5 * np.asarray(size_m, dtype=np.float64)
    grid = sdf_mod.from_function(routing_board_sdf(size_m), -half - margin_m, half + margin_m, spacing_m)
    vals = np.asarray(grid.values, dtype=np.float32)
    orig = np.asarray(grid.origin, dtype=np.float32)
    return {
        'values': vals,
        'origin': orig,
        'spacing_m': float(grid.spacing),
        'sdf_sha256': hashlib.sha256(orig.tobytes() + vals.tobytes()).hexdigest(),
    }


def airborne_reference_grip(reference, nodes, length_m, ei_nm2):
    """Translate the reset wrist along the authored rod, preserving its pinch geometry."""
    profile = reference['upstream_grasp']
    old_station_m = length_m - reference['right_inset_m']
    if ei_nm2 < profile['fallback_ei_below_nm2']:
        overhang_m = profile['fallback_overhang_m']
    elif ei_nm2 < profile['soft_ei_below_nm2']:
        overhang_m = profile['soft_overhang_m']
    else:
        overhang_m = profile['standard_overhang_m']
    stations = np.linspace(0., length_m, len(nodes))
    if length_m <= overhang_m:
        raise ValueError('airborne cable is shorter than the configured overhang')
    station_m = float(stations[np.argmin(abs(stations - (length_m - overhang_m)))])
    original = np.array([np.interp(old_station_m, stations, col) for col in nodes.T])
    target = np.array([np.interp(station_m, stations, col) for col in nodes.T])
    return target - original, station_m


def _airborne_reset_grip_rotation(nodes, length_m, old_station, new_station):
    """Transport the wrist frame between two material tangents in the reset."""
    from scipy.spatial.transform import Rotation

    stations = np.linspace(0., length_m, len(nodes))
    step = stations[1]
    def tangent(station):
        points = np.array([np.interp([station-step, station+step], stations, col)
                           for col in nodes.T])
        direction = points[:, 1] - points[:, 0]
        return direction / np.linalg.norm(direction)
    return Rotation.align_vectors(tangent(new_station)[None], tangent(old_station)[None])[0]


def build_routing_task_bundle(
    board_spec: RoutingBoardSpec,
    *,
    root: Path = PROJECT_ROOT,
    wire_length_m: float = 1.0,
    wire_radius_m: float = ROUTING_WIRE_RADIUS_M,
    wire_ei_n_m2: float = 0.009,
    linear_density_kg_m: float | None = None,
    node_count: int = ROUTING_NODE_COUNT,
    start_mode: str = 'airborne',
    routing_cfg: dict | None = None,
    free_suspension_reset: bool = False,
    airborne_force_servo_reset: bool = False,
) -> tuple[SimpleNamespace, dict, dict]:
    """Assemble a support-free routing bundle for Isaac.

    Unless supplied explicitly, line density follows the cross-sectional area at
    the nominal material density. The solver takes EA and EI independently.
    """
    from dh116.env.contracts import expand
    from dh116.env.scene import BUILDER_OFFSET_M, load_task_scene, prepare_reset_state

    if start_mode not in ('airborne', 'tabletop'):
        raise ValueError('start_mode must be airborne or tabletop')
    if any(not math.isfinite(value) or value <= 0.0 for value in (wire_length_m, wire_radius_m, wire_ei_n_m2)):
        raise ValueError('wire length, radius and EI must be finite and positive')
    if node_count < 3:
        raise ValueError('at least three routing nodes are required')
    cross_section_m2 = math.pi * wire_radius_m**2
    if linear_density_kg_m is None:
        linear_density_kg_m = ROUTING_WIRE_MATERIAL_DENSITY_KG_M3 * cross_section_m2
    if not math.isfinite(linear_density_kg_m) or linear_density_kg_m <= 0.0:
        raise ValueError('wire line density must be finite and positive')
    if routing_cfg is None:
        routing_cfg = json.loads((Path(root) / 'configs/tasks/routing.json').read_text(encoding='utf-8'))

    base_archive, base_reset = load_task_scene('power', full_grasp=True, root=root)
    extra_hand = _bake_or_load_extra_hand_sdfs(Path(root), base_archive, base_reset)

    # Clone mesh_plan without end supports ('support_0', 'support_1')
    old_plan = base_archive.mesh_plan
    entries = [deepcopy(e) for e in old_plan['entries'] if e['name'] not in ('support_0', 'support_1')]
    bindings = deepcopy(old_plan['bindings'])
    pad_poses = deepcopy(base_reset['pad_poses_xyzw'])

    template_entry = next(e for e in entries if e['name'] == 'left.finger14_link')
    mounted_body_names = (
        'wrist_anchor', 'wrist_slide_x', 'wrist_slide_y', 'wrist_slide_z', 'wrist_rotate_x', 'wrist_rotate_y',
        'base_link', 'finger11_link', 'finger21_link', 'finger31_link', 'finger41_link', 'finger51_link',
        'finger12_link', 'finger22_link', 'finger32_link', 'finger42_link', 'finger52_link',
        'finger13_link', 'finger23_link', 'finger33_link', 'finger43_link', 'finger53_link', 'finger14_link',
    )
    for label, info in extra_hand['meta']['items'].items():
        if label in bindings:
            continue
        side = info['side']
        link = info['body_name']
        b_idx = mounted_body_names.index(link)
        vals = extra_hand['arrays'][f'{label}.values']
        orig = extra_hand['arrays'][f'{label}.origin']
        bindings[label] = {
            'source_usd_sha256': info['source_usd_sha256'],
            'frame': info['frame'],
            'unit': info['unit'],
            'side': side,
            'body_name': link,
            'body_index': b_idx,
            'prim_path': f'/World/envs/env_0/{side}Hand/{link}',
            'source_geometry_sha256': info['source_geometry_sha256'],
            'capture_sha256': info['source_geometry_sha256'],
            'sdf_sha256': info['sdf_sha256'],
        }
        pad_poses[label] = [np.zeros(3, dtype=np.float32), np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)]
        entries.append(dict(
            template_entry,
            name=label,
            values=vals,
            origin=orig,
            spacing=info['spacing'],
            mu_s=0.85,
            mu_k=0.75,
        ))

    # Boost hand grip friction to match MuJoCo high-retention rubber pads during routing tension
    for e in entries:
        if e['name'].startswith(('left.', 'right.')):
            e['mu_s'] = 0.85
            e['mu_k'] = 0.75

    # Append ONLY active typed fixture slots to SdfStore!
    fixture_sdfs = {}
    quat_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if board_spec.board_center_m is not None:
        b_sdf = _bake_board_sdf(board_spec.board_size_m)
        b_pos = np.asarray(board_spec.board_center_m, dtype=np.float32)
        entries.append({
            'name': 'pegboard',
            'values': b_sdf['values'],
            'origin': b_sdf['origin'],
            'spacing': b_sdf['spacing_m'],
            'mu_s': 0.35,
            'mu_k': 0.25,
            'static_pose': [b_pos, quat_id],
        })
        fixture_sdfs['pegboard'] = b_sdf['sdf_sha256']

    for peg in board_spec.pegs:
        p_sdf = _bake_peg_sdf(peg)
        p_pos = np.asarray(peg.center_m, dtype=np.float32)
        entries.append({
            'name': peg.slot,
            'values': p_sdf['values'],
            'origin': p_sdf['origin'],
            'spacing': p_sdf['spacing_m'],
            'mu_s': 0.45,
            'mu_k': 0.35,
            'static_pose': [p_pos, quat_id],
        })
        fixture_sdfs[peg.slot] = p_sdf['sdf_sha256']

    bore_audits = {}
    for b_slot in board_spec.bores:
        baked = bake_verified_bore_sdf(b_slot.bore, spacing_m=0.0005, round_m=0.0, wire_radius_m=wire_radius_m)
        b_pos = np.asarray(b_slot.bore.center_m, dtype=np.float32)
        b_quat = b_slot.bore.quaternion_xyzw.astype(np.float32)
        entries.append({
            'name': b_slot.slot,
            'values': baked['values'],
            'origin': baked['origin'],
            'spacing': baked['spacing_m'],
            'mu_s': 0.30,
            'mu_k': 0.22,
            'static_pose': [b_pos, b_quat],
        })
        fixture_sdfs[b_slot.slot] = baked['sdf_sha256']
        bore_audits[b_slot.slot] = baked['clearance_audit']

    if len(entries) > 64:
        raise ValueError(f'total SDF meshes ({len(entries)}) exceeds YarnBall kMaxSdf=64')

    # Configure rod physics & initial nodes + hand poses for start_mode
    ox, oy, oz = MUJOCO_TO_ISAAC_TRANSLATION_M
    offset_vec = np.array([ox, oy, oz], dtype=np.float64)

    airborne_right_station_m = None
    if start_mode == 'airborne':
        ref_state = routing_cfg['airborne_ready_reference']
        by_res = ref_state.get('wire_nodes_by_resolution_mujoco', {})
        if str(node_count) in by_res:
            rod_nodes = np.asarray(by_res[str(node_count)], dtype=np.float64) + offset_vec
        else:
            nodes_41 = np.asarray(ref_state['wire_nodes_41_mujoco'], dtype=np.float64) + offset_vec
            if node_count == 41:
                rod_nodes = nodes_41
            else:
                s_old = np.linspace(0.0, 1.0, 41)
                s_new = np.linspace(0.0, 1.0, node_count)
                rod_nodes = np.column_stack([np.interp(s_new, s_old, nodes_41[:, d]) for d in range(3)])
        left_ref = ref_state['hands']['left']
        right_ref = ref_state['hands']['right']
        # Anchor roots centered so full bore send/bypass/receive/pull stays well inside ±0.20 m!
        left_pos = np.asarray(left_ref['base_pos_mujoco'], dtype=np.float64) + offset_vec
        right_pos = np.asarray(right_ref['base_pos_mujoco'], dtype=np.float64) + offset_vec
        if board_spec.name in ('one_peg_one_bore', 'one_peg_one_bore_compact'):
            shift, airborne_right_station_m = airborne_reference_grip(
                ref_state, rod_nodes, wire_length_m, wire_ei_n_m2,
            )
            right_pos += shift
        left_quat = np.asarray(left_ref['base_quat_wxyz'], dtype=np.float64)
        right_quat = np.asarray(right_ref['base_quat_wxyz'], dtype=np.float64)
        if free_suspension_reset and airborne_right_station_m is not None:
            from scipy.spatial.transform import Rotation

            old_station = wire_length_m - ref_state['right_inset_m']
            twist = _airborne_reset_grip_rotation(rod_nodes, wire_length_m, old_station, airborne_right_station_m)
            stations = np.linspace(0., wire_length_m, len(rod_nodes))
            pivot = np.array([np.interp(airborne_right_station_m, stations, col) for col in rod_nodes.T])
            right_pos = pivot + twist.apply(right_pos-pivot)
            right_quat = np.roll((twist * Rotation.from_quat(np.roll(right_quat, -1))).as_quat(), 1)
            # The authored pre-routing curve may already overlap the peg.
            # Lift the entire reset together, keeping hand-to-wire contact.
            clearance = 0.
            for peg in board_spec.pegs:
                center = np.asarray(peg.center_m)
                near = (abs(rod_nodes[:, 0]-center[0]) <= peg.half_length_m + wire_radius_m
                        ) & (abs(rod_nodes[:, 1]-center[1]) <= peg.radius_m + 2.*wire_radius_m)
                if near.any():
                    clearance = max(clearance, center[2]+peg.radius_m+wire_radius_m+.018-rod_nodes[near, 2].min())
            rod_nodes[:, 2] += clearance
            left_pos[2] += clearance
            right_pos[2] += clearance
        left_active = np.minimum(np.asarray(left_ref['active_fingers_rad'], dtype=np.float64), [1.55, 1.00, 1.20, 1.20, 1.20, 1.20])
        if airborne_force_servo_reset:
            # Avoid an impulse from starting the compliant cable inside a
            # fully preloaded grasp before the first tactile control sample.
            left_active[1:] -= .045
        right_active = np.asarray(right_ref['active_fingers_rad'], dtype=np.float64)
        left_anchor = left_pos.copy()
        right_anchor = right_pos.copy()
    else:
        ref_state = routing_cfg['tabletop_reset_reference']
        y_vals = np.linspace(-0.5 * wire_length_m, 0.5 * wire_length_m, node_count, dtype=np.float64)
        rod_nodes = np.column_stack([
            np.full_like(y_vals, 0.430 + board_spec.tabletop_x_shift_m),
            y_vals,
            np.full_like(y_vals, 0.300 + wire_radius_m + 0.0005),
        ])
        left_ref = ref_state['hands']['left']
        right_ref = ref_state['hands']['right']
        left_pos = np.asarray(left_ref['base_pos_mujoco'], dtype=np.float64) + offset_vec
        right_pos = np.asarray(right_ref['base_pos_mujoco'], dtype=np.float64) + offset_vec
        left_quat = np.asarray(left_ref['base_quat_wxyz'], dtype=np.float64)
        right_quat = np.asarray(right_ref['base_quat_wxyz'], dtype=np.float64)
        left_active = np.asarray(left_ref['active_fingers_rad'], dtype=np.float64)
        right_active = np.asarray(right_ref['active_fingers_rad'], dtype=np.float64)
        left_pos[0] += board_spec.tabletop_x_shift_m
        right_pos[0] += board_spec.tabletop_x_shift_m
        # RegexArticulationSide.reset zeroes mount joints at reset_root_pose_w, so anchor == reset_pos.
        left_anchor = left_pos.copy()
        right_anchor = right_pos.copy()

    left_quat = left_quat / np.linalg.norm(left_quat)
    right_quat = right_quat / np.linalg.norm(right_quat)
    authored_roots = [
        [*left_anchor.tolist(), *left_quat.tolist()],
        [*right_anchor.tolist(), *right_quat.tolist()],
    ]
    reset_roots = [
        [*left_pos.tolist(), *left_quat.tolist()],
        [*right_pos.tolist(), *right_quat.tolist()],
    ]
    left_q11 = [float(x) for x in expand(left_active)]
    right_q11 = [float(x) for x in expand(right_active)]

    cfg = deepcopy(old_plan['cfg'])
    cfg['rod'] = dict(
        cfg['rod'],
        linear_density_kg_m=float(linear_density_kg_m),
        bend_stiffness_n_m2=float(wire_ei_n_m2),
        radius_m=float(wire_radius_m),
        mu_s=0.55,
        mu_k=0.45,
        self_collision=False,
    )
    new_plan = dict(old_plan, entries=entries, bindings=bindings, cfg=cfg)

    scene_inputs = deepcopy(base_archive.scene_inputs)
    seed = prepare_reset_state(
        hand_roots={'left': authored_roots[0], 'right': authored_roots[1]},
        origin=[0.0, 0.0, 0.0],
        root_xy=[[0.0, 0.0], [0.0, 0.0]],
        initial_offset_m=0.0,
        joint_positions=[left_q11, right_q11],
        joint_velocities=[[0.0] * 11, [0.0] * 11],
        source_description=f'{ROUTING_SCENE_VERSION}:{board_spec.name}:{start_mode}:n{int(node_count)}',
    )
    layout_left = np.array(authored_roots[0], dtype=np.float64)
    layout_right = np.array(authored_roots[1], dtype=np.float64)
    layout_left[2] -= BUILDER_OFFSET_M
    layout_right[2] -= BUILDER_OFFSET_M
    routing_load = dict(
        scene_inputs['author_args']['load_parameters'],
        max_force_n=8.0,
        stiffness_max=20.0,
        effort_limit_nm=0.65,
    )
    scene_inputs['author_args'] = dict(
        scene_inputs['author_args'],
        mount_contract=dict(ROUTING_MOUNT_CONTRACT),
        expected_rod_nodes=int(node_count),
        load_parameters=routing_load,
        active_stiffness=10.0,
        mimic_frequency=120.0,
    )
    scene_inputs['prepared']['candidate_physics']['hand'] = dict(
        scene_inputs['prepared']['candidate_physics']['hand'],
        active_effort_limit_nm=0.65,
        active_stiffness=10.0,
        mimic_stiffness=120.0,
    )
    scene_inputs['author_layout'] = dict(
        scene_inputs['author_layout'],
        wire_points=rod_nodes.copy(),
        wire_center=rod_nodes[len(rod_nodes) // 2].copy(),
        wire_length_m=float(wire_length_m),
        wire_radius_m=float(wire_radius_m),
        hand_roots={'left': layout_left, 'right': layout_right},
        active_joints={
            'left': np.asarray(left_active, dtype=np.float64),
            'right': np.asarray(right_active, dtype=np.float64),
        },
    )
    scene_inputs['authored_seed'] = seed
    scene_inputs['authored_rod_nodes'] = rod_nodes.copy()

    solver_nodes = rod_nodes.astype(np.float32)
    rest_lengths = np.linalg.norm(np.diff(solver_nodes.astype(np.float64), axis=0), axis=1)
    initial_centerline_length_m = float(rest_lengths.sum())
    new_reset = {
        'rod_reset': {'node_positions': solver_nodes[None, :, :]},
        'pad_poses_xyzw': pad_poses,
        'seed': seed,
        'kind': f'routing_{start_mode}',
        'native_qualification': False,
    }
    archive = SimpleNamespace(
        style='power',
        mesh_plan=new_plan,
        task={'support_scene': board_spec.to_support_scene_dict()},
        pair=base_archive.pair,
        experience=base_archive.experience,
        reset_receipt_sha256=seed['sha256'],
        task_seed_sha256=seed['sha256'],
        scene_inputs=scene_inputs,
    )
    meta = {
        'schema': ROUTING_SCENE_VERSION,
        'board': board_spec.name,
        'start_mode': start_mode,
        'node_count': int(node_count),
        'wire_length_m': float(wire_length_m),
        'wire_radius_m': float(wire_radius_m),
        'wire_ei_n_m2': float(wire_ei_n_m2),
        'linear_density_kg_m': float(linear_density_kg_m),
        'material_density_kg_m3': float(linear_density_kg_m / cross_section_m2),
        'nominal_segment_spacing_m': float(wire_length_m / (node_count - 1)),
        'initial_centerline_length_m': initial_centerline_length_m,
        **({'airborne_reset_right_station_m': airborne_right_station_m,
            'airborne_reset_right_overhang_m': wire_length_m-airborne_right_station_m}
           if airborne_right_station_m is not None else {}),
        'initial_segment_spacing_min_m': float(rest_lengths.min()),
        'initial_segment_spacing_max_m': float(rest_lengths.max()),
        'initial_rod_mass_kg': float(linear_density_kg_m * initial_centerline_length_m),
        'total_sdf_meshes': len(entries),
        'active_fixture_slots': list(board_spec.active_slots),
        'unused_fixture_slots': list(board_spec.unused_slots),
        'fixture_sdf_sha256': fixture_sdfs,
        'bore_clearance_audits': bore_audits,
        'seed_sha256': seed['sha256'],
    }
    return archive, new_reset, meta


def measure_routing_reachability(
    wrist_world_trajectories: dict[str, np.ndarray],
    anchor_world_poses_wxyz: dict[str, np.ndarray],
) -> dict:
    """Measure local wrist carriage displacement and margins under legacy vs routing contracts."""
    import torch
    from dh116.hand.kinematics import local_translation

    report = {}
    for side in ('left', 'right'):
        traj = torch.as_tensor(wrist_world_trajectories[side], dtype=torch.float64)
        anchor = torch.as_tensor(anchor_world_poses_wxyz[side], dtype=torch.float64)[None].expand(len(traj), -1)
        local = local_translation(traj[:, :3], anchor).numpy()
        max_abs = np.max(np.abs(local), axis=0)
        peak_scalar = float(np.max(max_abs))
        legacy_lim = float(palm_mount__CONTRACT['limit_m'])
        routing_lim = float(ROUTING_MOUNT_CONTRACT['limit_m'])
        report[side] = {
            'local_min_m': np.min(local, axis=0).round(5).tolist(),
            'local_max_m': np.max(local, axis=0).round(5).tolist(),
            'peak_abs_axis_m': round(peak_scalar, 5),
            'legacy_100mm_margin_m': round(legacy_lim - peak_scalar, 5),
            'legacy_100mm_reachable': bool(peak_scalar <= legacy_lim),
            'routing_contract_limit_m': routing_lim,
            'routing_contract_margin_m': round(routing_lim - peak_scalar, 5),
            'routing_contract_reachable': bool(peak_scalar <= routing_lim),
        }
    return report
