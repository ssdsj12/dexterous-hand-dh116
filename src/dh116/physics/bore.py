"""True 16 mm / 4 mm chamfered bore SDF, convex PhysX sectors, segment sweep and resolution audit."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import numpy as np

from dh116.env.contracts import PROJECT_ROOT
from dh116.physics.solver import verify_source


BORE_SCHEMA_VERSION = 'dh116-industrial-bore-v1'


def load_verified_ropesim(root: Path = PROJECT_ROOT):
    """Load the SHA-bound _ropesim extension and verified vendor ropesim.sdf module."""
    root = Path(root)
    sdf_mod = load_verified_sdf(root)
    backend_cfg = json.loads((root / 'configs/runtime/backend.json').read_text(encoding='utf-8'))
    binary = (root / backend_cfg['binary_path']).resolve(strict=True)
    actual_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    if actual_sha != backend_cfg['binary_sha256']:
        raise ValueError(f'ropesim binary SHA mismatch: {actual_sha} != {backend_cfg["binary_sha256"]}')
    ext_name = 'ropesim._ropesim'
    ext = sys.modules.get(ext_name)
    if ext is not None:
        if Path(ext.__file__).resolve() != binary:
            raise RuntimeError('another native ropesim binary already loaded')
    else:
        spec = importlib.util.spec_from_file_location(ext_name, binary)
        ext = importlib.util.module_from_spec(spec)
        sys.modules[ext_name] = ext
        try:
            spec.loader.exec_module(ext)
        except BaseException:
            sys.modules.pop(ext_name, None)
            raise

    return ext, sdf_mod


def load_verified_sdf(root: Path = PROJECT_ROOT):
    """Load the vendor SDF utilities without choosing a native solver binary."""
    root = Path(root)
    verify_source(root)
    name = 'ropesim.sdf'
    path = (root / 'vendor/ropesim/ropesim/sdf.py').resolve(strict=True)
    module = sys.modules.get(name)
    if module is not None:
        if Path(module.__file__).resolve() != path:
            raise RuntimeError('another ropesim SDF utility module is already loaded')
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@dataclass(frozen=True)
class BoreSpec:
    """Reference 16 mm clear-opening, 4 mm thick chamfered industrial thread guide."""

    center_m: tuple[float, float, float]
    axis_xyz: tuple[float, float, float] = (0.0, 1.0, 0.0)
    inner_radius_m: float = 0.008
    axial_thickness_m: float = 0.004
    entrance_lead_in_m: float = 0.0015
    exit_lead_out_m: float = 0.0010
    throat_half_length_m: float = 0.0007
    outer_wall_offset_m: float = 0.0070
    tube_radius_m: float = 0.0045
    board_front_x_m: float | None = None
    circumferential_segments: int = 48
    physx_sectors: int = 24

    def __post_init__(self):
        c = np.asarray(self.center_m, dtype=np.float64)
        a = np.asarray(self.axis_xyz, dtype=np.float64)
        if c.shape != (3,) or a.shape != (3,) or not np.isfinite(c).all() or not np.isfinite(a).all():
            raise ValueError('finite 3D bore center and axis required')
        if float(np.linalg.norm(a)) < 1e-9:
            raise ValueError('nonzero bore axis required')
        if (self.inner_radius_m <= 0.0 or self.axial_thickness_m <= 0.0
                or self.outer_wall_offset_m <= max(self.entrance_lead_in_m, self.exit_lead_out_m)
                or self.throat_half_length_m <= 0.0
                or self.throat_half_length_m >= self.axial_thickness_m * 0.5):
            raise ValueError('consistent positive bore dimensions required')
        if self.circumferential_segments < 16 or self.physx_sectors < 8:
            raise ValueError('sufficient angular discretization required')

    @property
    def frame(self) -> np.ndarray:
        """Columns (across, forward, up_radial); forward points entrance -> exit."""
        forward = np.asarray(self.axis_xyz, dtype=np.float64)
        forward = forward / np.linalg.norm(forward)
        board_front = np.array([1.0, 0.0, 0.0]) if abs(forward[0]) < 0.99 else np.array([0.0, 1.0, 0.0])
        across = board_front - float(board_front @ forward) * forward
        across = across / np.linalg.norm(across)
        up_radial = np.cross(across, forward)
        return np.column_stack((across, forward, up_radial))

    @property
    def quaternion_xyzw(self) -> np.ndarray:
        return rotation_matrix_to_xyzw(self.frame)

    @property
    def quaternion_wxyz(self) -> np.ndarray:
        xyzw = self.quaternion_xyzw
        return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)

    def profile_stations(self, *, pre_offset_m: float = 0.0) -> tuple[tuple[float, float], ...]:
        """Axisymmetric inner-wall stations (y_local, r_inner) from entrance to exit."""
        half_t = 0.5 * self.axial_thickness_m - pre_offset_m
        throat = min(self.throat_half_length_m, half_t * 0.65)
        r0 = self.inner_radius_m + pre_offset_m
        return (
            (-half_t, r0 + self.entrance_lead_in_m),
            (-throat, r0),
            (throat, r0),
            (half_t, r0 + self.exit_lead_out_m),
        )

    def outer_radius_m(self, *, pre_offset_m: float = 0.0) -> float:
        return self.inner_radius_m + self.outer_wall_offset_m - pre_offset_m


def rotation_matrix_to_xyzw(mat: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    m = np.asarray(mat, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def build_watertight_bore_mesh(spec: BoreSpec, *, pre_offset_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, welded, outward-oriented local-frame triangle mesh of the chamfered bore.

    Local frame matches BoreSpec.frame: y is the bore axis (entrance -y -> exit +y),
    (x, z) span the radial plane. Every mesh edge is shared by exactly two triangles.
    """
    n = spec.circumferential_segments
    inner = spec.profile_stations(pre_offset_m=pre_offset_m)
    half_t = abs(inner[0][0])
    r_out = spec.outer_radius_m(pre_offset_m=pre_offset_m)
    if r_out <= max(r for _, r in inner) + 0.001:
        raise ValueError('pre_offset_m leaves insufficient annular wall thickness')

    loop_yr = list(inner) + [(half_t, r_out), (-half_t, r_out)]
    m = len(loop_yr)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = np.empty((m * n, 3), dtype=np.float32)
    for s_idx, (y_val, r_val) in enumerate(loop_yr):
        base = s_idx * n
        scale = 1.0 / math.cos(math.pi / n) if s_idx < 4 else 1.0
        rr = r_val * scale
        verts[base:base + n, 0] = rr * cos_a
        verts[base:base + n, 1] = y_val
        verts[base:base + n, 2] = rr * sin_a

    tris = []
    for s_idx in range(m):
        s_next = (s_idx + 1) % m
        b0 = s_idx * n
        b1 = s_next * n
        for k in range(n):
            k_next = (k + 1) % n
            v00 = b0 + k
            v01 = b0 + k_next
            v10 = b1 + k
            v11 = b1 + k_next
            tris.append((v00, v10, v11))
            tris.append((v00, v11, v01))
    triangles = np.asarray(tris, dtype=np.int32)

    v0 = verts[triangles[:, 0]].astype(np.float64)
    v1 = verts[triangles[:, 1]].astype(np.float64)
    v2 = verts[triangles[:, 2]].astype(np.float64)
    signed_vol6 = float(np.einsum('ij,ij->', v0, np.cross(v1, v2)))
    if signed_vol6 < 0.0:
        triangles = triangles[:, [0, 2, 1]]
    verify_watertight_manifold(verts, triangles)
    return verts, triangles


def verify_watertight_manifold(vertices: np.ndarray, triangles: np.ndarray) -> dict:
    """Verify every undirected edge has degree 2 with opposite half-edge orientations."""
    directed = {}
    for tri in triangles:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if len({a, b, c}) != 3:
            raise ValueError('degenerate triangle in bore mesh')
        for u, v in ((a, b), (b, c), (c, a)):
            if (u, v) in directed:
                raise ValueError('duplicate directed half-edge in bore mesh')
            directed[(u, v)] = 1
    for u, v in list(directed):
        if (v, u) not in directed:
            raise ValueError('open boundary edge in bore mesh')
    return {'vertices': int(len(vertices)), 'triangles': int(len(triangles)), 'edges': len(directed) // 2}


def build_convex_bore_sectors(spec: BoreSpec) -> dict:
    """Build 24 convex sector hulls in local frame + optional support strut in world frame."""
    count = spec.physx_sectors
    half = math.pi / count
    radial = np.array([[math.cos(half), -math.sin(half)], [math.cos(half), math.sin(half)]], dtype=np.float64)
    half_t = 0.5 * spec.axial_thickness_m
    throat = spec.throat_half_length_m
    base_points = []
    for y_val, lead in (
        (-half_t, spec.entrance_lead_in_m),
        (-throat, 0.0),
        (throat, 0.0),
        (half_t, spec.exit_lead_out_m),
    ):
        for ring_r in (spec.inner_radius_m + lead, spec.inner_radius_m + spec.outer_wall_offset_m):
            scaled = radial * (ring_r / math.cos(half))
            for x_val, z_val in scaled:
                base_points.append((x_val, y_val, z_val))
    wedge = np.asarray(base_points, dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    sectors = []
    for angle in angles:
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)
        sectors.append((wedge @ rot.T).astype(np.float32))

    strut = None
    if spec.board_front_x_m is not None:
        frame = spec.frame
        center = np.asarray(spec.center_m, dtype=np.float64)
        ring_outer = (spec.inner_radius_m + spec.tube_radius_m) / math.cos(math.pi / count)
        ring_vertices = center + ring_outer * np.column_stack((np.cos(angles), np.zeros(count), np.sin(angles))) @ frame.T
        idx = (3 * count // 4) if (spec.inner_radius_m < 0.06 and frame[2, 1] > 0.4) else (count // 3)
        shoulder = ring_vertices[idx].copy()
        mount = shoulder.copy()
        mount[0] = float(spec.board_front_x_m)
        strut = {'start_m': mount.tolist(), 'end_m': shoulder.tolist(), 'radius_m': float(spec.tube_radius_m)}
    return {'sectors_local': sectors, 'strut_world': strut}


def trilinear_sdf_sample(values: np.ndarray, origin: np.ndarray, spacing: float, points_local: np.ndarray) -> np.ndarray:
    """Exact CPU trilinear interpolation of an SDF grid [nx, ny, nz] at local-frame points [M, 3]."""
    pts = np.asarray(points_local, dtype=np.float64)
    org = np.asarray(origin, dtype=np.float64)
    coords = (pts - org) / float(spacing)
    nx, ny, nz = values.shape
    in_bounds = (
        (coords[:, 0] >= 0.0) & (coords[:, 0] <= nx - 1.000001)
        & (coords[:, 1] >= 0.0) & (coords[:, 1] <= ny - 1.000001)
        & (coords[:, 2] >= 0.0) & (coords[:, 2] <= nz - 1.000001)
    )
    clamped = np.clip(coords, [0.0, 0.0, 0.0], [nx - 1.000001, ny - 1.000001, nz - 1.000001])
    i0 = np.floor(clamped).astype(np.int64)
    f = clamped - i0
    ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    c000 = values[ix, iy, iz]
    c100 = values[ix + 1, iy, iz]
    c010 = values[ix, iy + 1, iz]
    c110 = values[ix + 1, iy + 1, iz]
    c001 = values[ix, iy, iz + 1]
    c101 = values[ix + 1, iy, iz + 1]
    c011 = values[ix, iy + 1, iz + 1]
    c111 = values[ix + 1, iy + 1, iz + 1]
    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    interp = c0 * (1.0 - fz) + c1 * fz
    return np.where(in_bounds, interp, np.inf)


def measure_baked_bore_clearance(
    values: np.ndarray, origin: np.ndarray, spacing: float, spec: BoreSpec, *, wire_radius_m: float = 0.005,
) -> dict:
    """Re-measure actual zero-isosurface opening at entrance, throat and exit after SDF baking."""
    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    radii = np.linspace(0.0, spec.inner_radius_m + spec.outer_wall_offset_m, 601)
    half_t = 0.5 * spec.axial_thickness_m

    def effective_inner_radius_at_y(y_val: float) -> float:
        min_zero_r = float('inf')
        for theta in angles:
            pts = np.column_stack((radii * math.cos(theta), np.full_like(radii, y_val), radii * math.sin(theta)))
            sdf = trilinear_sdf_sample(values, origin, spacing, pts)
            neg = np.flatnonzero(sdf <= 0.0)
            if len(neg) == 0:
                raise ValueError(f'baked bore SDF has missing wall at y={y_val}, theta={theta}')
            idx = int(neg[0])
            if idx == 0:
                zero_r = 0.0
            else:
                s0, s1 = float(sdf[idx - 1]), float(sdf[idx])
                frac = s0 / max(s0 - s1, 1e-12)
                zero_r = float(radii[idx - 1] + frac * (radii[idx] - radii[idx - 1]))
            min_zero_r = min(min_zero_r, zero_r)
        return min_zero_r

    axis_y = np.linspace(-half_t - 0.004, half_t + 0.004, 81)
    axis_pts = np.column_stack((np.zeros_like(axis_y), axis_y, np.zeros_like(axis_y)))
    axis_sdf = trilinear_sdf_sample(values, origin, spacing, axis_pts)

    throat_r = effective_inner_radius_at_y(0.0)
    entrance_r = effective_inner_radius_at_y(-half_t + 0.0004)
    exit_r = effective_inner_radius_at_y(half_t - 0.0004)
    min_axis_sdf = float(np.min(axis_sdf))
    single_side_clearance = throat_r - wire_radius_m
    if min_axis_sdf <= wire_radius_m or single_side_clearance <= 0.0:
        raise ValueError(f'baked bore SDF blocked or undersized: axis_sdf={min_axis_sdf}, throat_r={throat_r}')
    return {
        'measured_throat_radius_m': throat_r,
        'measured_throat_diameter_mm': 2000.0 * throat_r,
        'measured_entrance_radius_m': entrance_r,
        'measured_exit_radius_m': exit_r,
        'min_centerline_sdf_m': min_axis_sdf,
        'wire_radius_m': float(wire_radius_m),
        'single_side_radial_clearance_mm': 1000.0 * single_side_clearance,
    }


def bake_verified_bore_sdf(
    spec: BoreSpec,
    *,
    spacing_m: float = 0.0005,
    margin_m: float = 0.012,
    round_m: float = 0.0,
    compensate_round: bool = True,
    wire_radius_m: float = 0.005,
    device: str | None = None,
    use_cache: bool = True,
) -> dict:
    """Bake watertight true-bore SDF via ropesim.sdf.bake_mesh and verify clear bore opening."""
    cache_key_payload = {
        'schema': BORE_SCHEMA_VERSION,
        'spec': asdict(spec),
        'spacing_m': float(spacing_m),
        'margin_m': float(margin_m),
        'round_m': float(round_m),
        'compensate_round': bool(compensate_round),
        'wire_radius_m': float(wire_radius_m),
    }
    cache_key = hashlib.sha256(json.dumps(cache_key_payload, sort_keys=True).encode('utf-8')).hexdigest()[:24]
    cache_dir = PROJECT_ROOT / 'build/scene_bundle/routing/bores'
    npz_path = cache_dir / f'{cache_key}.npz'
    meta_path = cache_dir / f'{cache_key}.json'

    if use_cache and npz_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        with np.load(npz_path, allow_pickle=False) as store:
            values = np.array(store['values'], dtype=np.float32, copy=True)
            origin = np.array(store['origin'], dtype=np.float32, copy=True)
        actual_sha = hashlib.sha256(origin.tobytes() + values.tobytes()).hexdigest()
        if actual_sha == meta.get('sdf_sha256'):
            return {
                **meta,
                'values': values,
                'origin': origin,
            }

    sdf_mod = load_verified_sdf()
    bake_mesh = sdf_mod.bake_mesh
    if device is None:
        device = 'cpu'

    pre_offset = float(round_m) if (round_m > 0.0 and compensate_round) else 0.0
    verts, tris = build_watertight_bore_mesh(spec, pre_offset_m=pre_offset)
    grid = bake_mesh(verts, tris, float(spacing_m), float(margin_m), round=float(round_m), device=device)
    values = np.asarray(grid.values, dtype=np.float32)
    origin = np.asarray(grid.origin, dtype=np.float32)
    clearance = measure_baked_bore_clearance(values, origin, float(spacing_m), spec, wire_radius_m=wire_radius_m)
    sdf_sha256 = hashlib.sha256(origin.tobytes() + values.tobytes()).hexdigest()
    meta = {
        'schema': BORE_SCHEMA_VERSION,
        'spec': asdict(spec),
        'spacing_m': float(spacing_m),
        'margin_m': float(margin_m),
        'round_m': float(round_m),
        'compensate_round': bool(compensate_round),
        'grid_shape': list(values.shape),
        'origin_m': origin.tolist(),
        'sdf_sha256': sdf_sha256,
        'clearance_audit': clearance,
    }
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with npz_path.open('wb') as f:
            np.savez_compressed(f, values=values, origin=origin)
        meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return {
        **meta,
        'values': values,
        'origin': origin,
    }


@lru_cache(maxsize=64)
def _bore_meridian_edges(stations, half_thickness, outer_radius):
    polygon = np.array(stations + ((half_thickness, outer_radius), (-half_thickness, outer_radius)),
                       dtype=np.float64)
    y, radius = polygon.T
    end_y, end_radius = np.roll(y, -1), np.roll(radius, -1)
    dy, dr = end_y - y, end_radius - radius
    return y, radius, end_radius, dy, dr, dy * dy + dr * dr


def axisymmetric_bushing_signed_distance(points_local: np.ndarray, spec: BoreSpec) -> np.ndarray:
    """Exact analytical signed distance in the (r, y) meridian plane to the chamfered bushing."""
    points = np.asarray(points_local, dtype=np.float64)
    radius = np.hypot(points[..., 0], points[..., 2])[..., None]
    axial = points[..., 1, None]
    y, r, end_r, dy, dr, length_sq = _bore_meridian_edges(
        spec.profile_stations(), 0.5 * spec.axial_thickness_m, spec.outer_radius_m(),
    )
    from_y, from_r = axial - y, radius - r
    fraction = np.clip((from_y * dy + from_r * dr) / length_sq, 0.0, 1.0)
    distance_sq = (axial - (y + fraction * dy)) ** 2 + (radius - (r + fraction * dr)) ** 2
    crosses = (r > radius) != (end_r > radius)
    intersection_y = dy * from_r / np.where(crosses, dr, 1.0) + y
    inside = np.logical_xor.reduce(crosses & (axial < intersection_y), axis=-1)
    distance = np.sqrt(distance_sq.min(axis=-1))
    return np.where(inside, -distance, distance)


def _sweep_nodes(nodes_world: np.ndarray) -> np.ndarray:
    nodes = np.asarray(nodes_world, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < 2:
        raise ValueError('rod nodes [V, 3] with V >= 2 required')
    if not np.isfinite(nodes).all():
        raise ValueError('finite rod nodes required for bore sweep')
    return nodes


def _bore_patch_upper_bounds(
    corners: np.ndarray, envelope: tuple[float, float, float], wire_radius_m: float, roundoff_m: float,
) -> np.ndarray:
    # Every bilinear point is a convex combination of these four corners.
    low = corners.min(axis=1)
    high = corners.max(axis=1)
    radial_far = np.hypot(corners[..., 0], corners[..., 2]).max(axis=1)
    radial_near = np.hypot(
        np.maximum(0.0, np.maximum(low[:, 0], -high[:, 0])),
        np.maximum(0.0, np.maximum(low[:, 2], -high[:, 2])),
    )
    # The bore is contained in this meridian rectangle. Its signed
    # distance is therefore bounded below by that of the rectangle.
    half_t, inner, outer = envelope
    axial_gap = np.maximum(np.maximum(-half_t - high[:, 1], low[:, 1] - half_t), -half_t)
    radial_gap = np.maximum(np.maximum(inner - radial_far, radial_near - outer), 0.5 * (inner - outer))
    lower_sd = np.hypot(np.maximum(axial_gap, 0.0), np.maximum(radial_gap, 0.0))
    lower_sd += np.minimum(np.maximum(axial_gap, radial_gap), 0.0)
    return np.maximum(0.0, wire_radius_m - lower_sd + roundoff_m)


def _split_bore_patch_corners(corners: np.ndarray) -> np.ndarray:
    """Bisect each patch along its longer parameter direction."""
    u = np.sum((corners[:, 1::2] - corners[:, ::2]) ** 2, axis=2).max(axis=1)
    v = np.sum((corners[:, 2:] - corners[:, :2]) ** 2, axis=2).max(axis=1)
    swap = v > u
    corners[swap] = corners[swap][:, (0, 2, 1, 3)]
    edge_mid = 0.5 * corners[:, ::2] + 0.5 * corners[:, 1::2]
    children = np.empty((2, len(corners), 4, 3), dtype=np.float64)
    children[0, :, ::2], children[0, :, 1::2] = corners[:, ::2], edge_mid
    children[1, :, ::2], children[1, :, 1::2] = edge_mid, corners[:, 1::2]
    return children.reshape(-1, 4, 3)


def _bore_sweep_bounds(
    current: np.ndarray, previous: np.ndarray, spec: BoreSpec, wire_radius_m: float,
    penetration_limit_m: float, roundoff_m: float, envelope: tuple[float, float, float], *,
    threshold_only: bool = False,
) -> tuple[float, float]:
    corners = np.stack((previous[:-1], previous[1:], current[:-1], current[1:]), axis=1)
    upper = _bore_patch_upper_bounds(corners, envelope, wire_radius_m, roundoff_m)
    if threshold_only and np.all(upper <= penetration_limit_m):
        return 0.0, float(upper.max())
    possible = upper > 0.0
    if not np.any(possible):
        return 0.0, 0.0

    corners, upper = corners[possible], upper[possible]
    mid = corners.mean(axis=1)
    initial_points = np.concatenate((corners, mid[:, None]), axis=1)
    initial_penetration = wire_radius_m - axisymmetric_bushing_signed_distance(initial_points, spec)
    sampled = max(0.0, float(initial_penetration.max()))
    mid_penetration = initial_penetration[:, -1]
    settled_upper = 0.0
    remaining_centers = 4096
    for remaining_splits in range(23, -1, -1):
        sampled = max(sampled, float(mid_penetration.max()))
        if threshold_only and sampled > penetration_limit_m:
            break
        remaining_centers -= len(mid)

        # Signed distance is 1-Lipschitz in the meridian plane, and
        # mapping (x, y, z) to (hypot(x, z), y) is nonexpansive.
        reach = np.linalg.norm(corners - mid[:, None], axis=2).max(axis=1)
        upper = np.minimum(upper, mid_penetration + reach + roundoff_m)
        upper = np.maximum(upper, 0.0)
        # Once a sample proves a violation, resolve the size of the peak
        # to a micrometre where possible.
        goal = sampled + 1e-6 if sampled > penetration_limit_m else penetration_limit_m
        refine = upper > goal
        settled_upper = max(settled_upper, float(np.max(upper[~refine], initial=0.0)))
        if not np.any(refine):
            break
        corners, upper = corners[refine], upper[refine]
        if remaining_splits == 0 or 2 * len(corners) > remaining_centers:
            break

        # Split the longer parameter direction, using the longer of its
        # two opposing edges. The same rule covers a stationary segment.
        corners = _split_bore_patch_corners(corners)
        upper = np.minimum(np.tile(upper, 2), _bore_patch_upper_bounds(corners, envelope, wire_radius_m, roundoff_m))
        mid = corners.mean(axis=1)
        mid_penetration = wire_radius_m - axisymmetric_bushing_signed_distance(mid, spec)

    # At the work cap, keep every unresolved cell's bound.
    return sampled, max(sampled, settled_upper, float(upper.max()))


def _bore_sweep_geometry(spec: BoreSpec, wire_radius_m: float) -> tuple[np.ndarray, tuple[float, float, float], float]:
    center = np.asarray(spec.center_m, dtype=np.float64)
    half_t = 0.5 * spec.axial_thickness_m
    stations = spec.profile_stations()
    radii = [radius for _, radius in stations] + [spec.outer_radius_m()]
    if not all(map(math.isfinite, radii)) or not all(math.isfinite(y) for y, _ in stations):
        raise ValueError('finite bore profile required')
    envelope = (half_t, min(radii), max(radii))
    bound_radius = math.hypot(half_t, max(map(abs, radii))) + wire_radius_m
    return center, envelope, bound_radius


def certify_bore_sweep(
    nodes_world: np.ndarray, spec: BoreSpec, *, previous_nodes_world: np.ndarray | None = None,
    wire_radius_m: float = 0.005, penetration_limit_m: float = 0.00015,
    threshold_only: bool = False,
) -> dict:
    """Bound peak penetration of the capsule chain against the stationary analytic bore.

    Each pair of adjacent nodes spans a straight segment. With a previous
    frame, corresponding nodes travel linearly over the interval, sweeping
    a bilinear patch per segment. The sampled peak is a lower estimate.
    The upper bound covers the entire modeled interval, including any
    unresolved region after refinement reaches its work cap. With threshold_only, stop
    when the initial upper bound proves clearance or a sample proves a violation.
    """
    current = _sweep_nodes(nodes_world)
    previous = current if previous_nodes_world is None else _sweep_nodes(previous_nodes_world)
    if previous.shape != current.shape:
        raise ValueError('bore sweep frames must have matching rod nodes')
    if not math.isfinite(wire_radius_m) or wire_radius_m < 0.0:
        raise ValueError('nonnegative finite wire radius required')
    if not math.isfinite(penetration_limit_m) or penetration_limit_m < 0.0:
        raise ValueError('nonnegative finite bore penetration limit required')

    center, envelope, bound_radius = _bore_sweep_geometry(spec, wire_radius_m)
    low, high = current.min(axis=0), current.max(axis=0)
    if previous is not current:
        low = np.minimum(low, previous.min(axis=0))
        high = np.maximum(high, previous.max(axis=0))
    scale = max(1.0, np.abs(low).max(), np.abs(high).max(), np.abs(center).max(), bound_radius)
    roundoff_m = 64 * np.finfo(np.float64).eps * scale

    # The endpoint AABB contains all capsule centerline positions in time.
    reach = bound_radius + roundoff_m
    if math.hypot(*np.maximum(0.0, np.maximum(low - center, center - high))) > reach:
        sampled, upper = 0.0, 0.0
    else:
        frame = spec.frame
        local = (current - center) @ frame
        prior_local = local if previous is current else (previous - center) @ frame
        sampled, upper = _bore_sweep_bounds(
            local, prior_local, spec, wire_radius_m, penetration_limit_m, roundoff_m, envelope,
            threshold_only=threshold_only,
        )
    return {'sampled_max_penetration_m': sampled, 'max_penetration_upper_bound_m': upper}


def certify_bore_ensemble_clear(
    previous: np.ndarray, predicted: np.ndarray, spec: BoreSpec, wire_radius_m: float,
    penetration_limit_m: float = 0.00015,
) -> bool:
    """Apply the existing boolean gate independently to every ensemble member.

    Each member keeps its own 4096-center and 24-layer caps. Only the operations
    within one layer run on a combined, ragged candidate-cell array.
    """
    previous = _sweep_nodes(previous)
    predicted = np.asarray(predicted, dtype=np.float64)
    if (predicted.ndim != 3 or not len(predicted) or predicted.shape[1:] != previous.shape
            or not np.isfinite(predicted).all()):
        return False
    if not math.isfinite(wire_radius_m) or wire_radius_m < 0.0:
        raise ValueError('nonnegative finite wire radius required')
    if not math.isfinite(penetration_limit_m) or penetration_limit_m < 0.0:
        raise ValueError('nonnegative finite bore penetration limit required')

    center, envelope, bound_radius = _bore_sweep_geometry(spec, wire_radius_m)
    low = np.minimum(predicted.min(axis=1), previous.min(axis=0))
    high = np.maximum(predicted.max(axis=1), previous.max(axis=0))
    common_scale = max(1.0, np.abs(center).max(), bound_radius)
    scale = np.maximum(common_scale, np.maximum(np.abs(low).max(axis=1), np.abs(high).max(axis=1)))
    roundoff = 64 * np.finfo(np.float64).eps * scale
    local_aabb_gap = np.maximum(0.0, np.maximum(low - center, center - high))
    active = np.flatnonzero(
        [math.hypot(*gap) <= bound_radius + eps for gap, eps in zip(local_aabb_gap, roundoff)]
    )
    if not len(active):
        return True

    frame = spec.frame
    current = (predicted[active] - center) @ frame
    prior = np.broadcast_to((previous - center) @ frame, current.shape)
    corners = np.stack((prior[:, :-1], prior[:, 1:], current[:, :-1], current[:, 1:]), axis=2)
    members = np.repeat(active, corners.shape[1])
    corners = corners.reshape(-1, 4, 3)
    upper = _bore_patch_upper_bounds(corners, envelope, wire_radius_m, roundoff[members])

    # Keep the same initial patch accounting as the single-member certificate.
    member_may_violate = upper.reshape(len(active), -1).max(axis=1) > penetration_limit_m
    possible = (upper > 0.0) & np.repeat(member_may_violate, len(previous) - 1)
    if not np.any(possible):
        return True

    corners, upper, members = corners[possible], upper[possible], members[possible]
    mid = corners.mean(axis=1)
    samples = np.concatenate((corners, mid[:, None]), axis=1)
    initial_penetration = wire_radius_m - axisymmetric_bushing_signed_distance(samples, spec)
    if np.any(initial_penetration > penetration_limit_m):
        return False
    mid_penetration = initial_penetration[:, -1]
    remaining_centers = np.full(len(predicted), 4096)

    for remaining_splits in range(23, -1, -1):
        if np.any(mid_penetration > penetration_limit_m):
            return False
        remaining_centers -= np.bincount(members, minlength=len(predicted))
        reach = np.linalg.norm(corners - mid[:, None], axis=2).max(axis=1)
        upper = np.minimum(upper, mid_penetration + reach + roundoff[members])
        refine = upper > penetration_limit_m
        if not np.any(refine):
            return True
        corners, upper, members = corners[refine], upper[refine], members[refine]
        active_counts = np.bincount(members, minlength=len(predicted))
        # Any unresolved member keeps the full candidate outside the guard.
        if remaining_splits == 0 or np.any(2 * active_counts > remaining_centers):
            return False

        corners = _split_bore_patch_corners(corners)
        members = np.tile(members, 2)
        envelope_bound = _bore_patch_upper_bounds(corners, envelope, wire_radius_m, roundoff[members])
        upper = np.minimum(np.tile(upper, 2), envelope_bound)
        mid = corners.mean(axis=1)
        mid_penetration = wire_radius_m - axisymmetric_bushing_signed_distance(mid, spec)
    return False


def sweep_spatiotemporal_against_bore(
    prev_nodes: np.ndarray, curr_nodes: np.ndarray, bore: BoreSpec, *,
    wire_radius_m: float = 0.005, penetration_limit_m: float = 0.00015,
) -> dict:
    """Certify the continuous capsule chain between adjacent native SDK readbacks."""
    return certify_bore_sweep(
        curr_nodes, bore, previous_nodes_world=prev_nodes, wire_radius_m=wire_radius_m,
        penetration_limit_m=penetration_limit_m,
    )


def sweep_segments_against_bore(
    nodes_world: np.ndarray, spec: BoreSpec, *, wire_radius_m: float = 0.005, samples_per_segment: int = 65,
) -> dict:
    """Report legacy fixed samples and a conservative continuous upper bound."""
    pts_w = _sweep_nodes(nodes_world)
    local = (pts_w - np.asarray(spec.center_m, dtype=np.float64)) @ spec.frame

    node_sd = axisymmetric_bushing_signed_distance(local, spec) - wire_radius_m
    node_max_pen = float(max(0.0, -np.min(node_sd)))

    alphas = np.linspace(0.0, 1.0, samples_per_segment, dtype=np.float64)[None, :, None]
    seg_pts = local[:-1, None, :] * (1.0 - alphas) + local[1:, None, :] * alphas
    seg_sd = axisymmetric_bushing_signed_distance(seg_pts, spec) - wire_radius_m
    seg_min_sd = np.min(seg_sd, axis=1)
    sweep_max_pen = float(max(0.0, -np.min(seg_min_sd)))

    endpoint_min_sd = np.minimum(node_sd[:-1], node_sd[1:])
    missed_mask = (seg_min_sd < -1e-6) & (endpoint_min_sd >= 0.0)

    half_t = 0.5 * spec.axial_thickness_m
    in_bore_mask = np.abs(seg_pts[..., 1]) <= half_t
    if np.any(in_bore_mask):
        in_bore_sd = seg_sd[in_bore_mask]
        min_bore_clearance = float(np.min(in_bore_sd))
    else:
        min_bore_clearance = float(np.min(seg_sd))

    certified = certify_bore_sweep(pts_w, spec, wire_radius_m=wire_radius_m)
    return {
        'node_count': int(len(pts_w)),
        'node_only_max_penetration_m': node_max_pen,
        'segment_sweep_max_penetration_m': sweep_max_pen,
        'segment_sweep_max_penetration_upper_bound_m': max(sweep_max_pen, certified['max_penetration_upper_bound_m']),
        'sweep_minus_node_penetration_m': float(max(0.0, sweep_max_pen - node_max_pen)),
        'missed_thin_wall_segments': int(np.sum(missed_mask)),
        'min_surface_clearance_m': min_bore_clearance,
    }


def measure_bore_threading(nodes_world: np.ndarray, spec: BoreSpec, *, wire_radius_m: float = 0.005) -> dict:
    """Compute material arc-length stations, single outward aperture crossing and exposed tail length."""
    pts_w = np.asarray(nodes_world, dtype=np.float64)
    seg_lens = np.linalg.norm(np.diff(pts_w, axis=0), axis=1)
    stations = np.concatenate(([0.0], np.cumsum(seg_lens)))
    end_station = float(stations[-1])

    local = (pts_w - np.asarray(spec.center_m, dtype=np.float64)) @ spec.frame
    crossings = np.flatnonzero((local[:-1, 1] < 0.0) != (local[1:, 1] < 0.0))
    half_t = 0.5 * spec.axial_thickness_m
    exit_face = half_t

    tip_local = local[-1]
    if len(crossings) != 1:
        return {
            'threaded': False,
            'crossing_count': int(len(crossings)),
            'exposed_length_m': None,
            'crossing_station_m': None,
            'bore_material_arc_m': 0.0,
            'radial_margin_at_center_m': None,
            'tip_local_xyz_m': tip_local.tolist(),
            'end_station_m': end_station,
        }

    i = int(crossings[0])
    dy = float(local[i + 1, 1] - local[i, 1])
    if dy <= 0.0:
        return {
            'threaded': False,
            'crossing_count': 1,
            'exposed_length_m': None,
            'crossing_station_m': None,
            'bore_material_arc_m': 0.0,
            'radial_margin_at_center_m': None,
            'tip_local_xyz_m': tip_local.tolist(),
            'end_station_m': end_station,
        }

    frac_center = float(-local[i, 1] / dy)
    radial_pt = local[i] + frac_center * (local[i + 1] - local[i])
    radial_dist = float(math.hypot(radial_pt[0], radial_pt[2]))
    radial_margin = float(spec.inner_radius_m - (radial_dist + wire_radius_m))
    crossing_station = float(stations[i] + frac_center * (stations[i + 1] - stations[i]))

    exit_cross = np.flatnonzero((local[:-1, 1] < exit_face) & (local[1:, 1] >= exit_face))
    if radial_margin < -0.0005 or tip_local[1] <= exit_face or len(exit_cross) != 1:
        return {
            'threaded': False,
            'crossing_count': 1,
            'exposed_length_m': None,
            'crossing_station_m': crossing_station,
            'bore_material_arc_m': 0.0,
            'radial_margin_at_center_m': radial_margin,
            'tip_local_xyz_m': tip_local.tolist(),
            'end_station_m': end_station,
        }

    j = int(exit_cross[0])
    frac_exit = float((exit_face - local[j, 1]) / (local[j + 1, 1] - local[j, 1]))
    exit_station = float(stations[j] + frac_exit * (stations[j + 1] - stations[j]))

    ent_cross = np.flatnonzero((local[:-1, 1] < -half_t) & (local[1:, 1] >= -half_t))
    if len(ent_cross) == 1:
        k = int(ent_cross[0])
        frac_ent = float((-half_t - local[k, 1]) / (local[k + 1, 1] - local[k, 1]))
        ent_station = float(stations[k] + frac_ent * (stations[k + 1] - stations[k]))
        bore_arc = max(0.0, exit_station - ent_station)
    else:
        bore_arc = 0.0

    exposed_from_center = float(end_station - crossing_station)
    exposed_past_exit = float(end_station - exit_station)
    return {
        'threaded': True,
        'crossing_count': 1,
        'exposed_length_m': exposed_from_center,
        'exposed_past_exit_face_m': exposed_past_exit,
        'crossing_station_m': crossing_station,
        'exit_station_m': exit_station,
        'bore_material_arc_m': bore_arc,
        'radial_margin_at_center_m': radial_margin,
        'tip_local_xyz_m': tip_local.tolist(),
        'end_station_m': end_station,
    }


def compare_bore_resolutions_deformx(
    *,
    node_counts: tuple[int, ...] = (41, 81, 121),
    wire_length_m: float = 1.0,
    wire_radius_m: float = 0.005,
    bend_stiffness_n_m2: float = 0.009,
    linear_density_kg_m: float = 0.05497787143782138,
    spacing_m: float = 0.0005,
    round_m: float = 0.0,
) -> dict:
    """Native DeformX RopeBatch step_free comparison across axial, chamfer and thin-wall rim tests."""
    import torch
    ropesim, sdf_mod = load_verified_ropesim()

    spec = BoreSpec(center_m=(0.0, 0.0, 0.30))
    baked = bake_verified_bore_sdf(spec, spacing_m=spacing_m, round_m=round_m, wire_radius_m=wire_radius_m)
    # Opposing pinch-pad SDFs (half-extents 8x18x12 mm, rounded 2 mm) + support shelf for tail.
    pad_half = np.array([0.008, 0.018, 0.012], dtype=np.float64)
    pad_grid = sdf_mod.from_function(sdf_mod.sdf_box(pad_half, round=0.002), -pad_half - 0.012, pad_half + 0.012, 0.001)
    shelf_half = np.array([0.15, 0.55, 0.02], dtype=np.float64)
    shelf_grid = sdf_mod.from_function(sdf_mod.sdf_box(shelf_half, round=0.002), -shelf_half - 0.015, shelf_half + 0.015, 0.004)

    quat_bore = spec.quaternion_xyzw.astype(np.float32)
    pos_bore = np.asarray(spec.center_m, dtype=np.float32)
    quat_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    results = {}
    for n_nodes in node_counts:
        seg_m = wire_length_m / (n_nodes - 1)
        # 3 free-rod lanes in one RopeBatch:
        # lane 0: centered axial feed along +Y through bore
        # lane 1: +2.6 mm radial offset hitting entrance chamfer / throat wall
        # lane 2: oblique wire pressed down across the 4 mm thin flange at 35 deg yaw
        s = np.linspace(-wire_length_m, 0.0, n_nodes, dtype=np.float32)
        init = np.zeros((3, n_nodes, 3), dtype=np.float32)
        init[0, :, 1] = s - 0.018
        init[0, :, 2] = 0.30
        init[1, :, 0] = 0.0026
        init[1, :, 1] = s - 0.018
        init[1, :, 2] = 0.30
        s_mid = np.linspace(-0.5 * wire_length_m, 0.5 * wire_length_m, n_nodes, dtype=np.float32)
        yaw = math.radians(35.0)
        init[2, :, 0] = s_mid * math.sin(yaw)
        init[2, :, 1] = s_mid * math.cos(yaw)
        init[2, :, 2] = 0.321

        pinned = np.zeros((3, n_nodes), dtype=bool)
        max_h = 1.0 / (480.0 * 12)
        solver = ropesim.RopeBatch.from_positions(
            init,
            float(linear_density_kg_m),
            800.0,
            float(bend_stiffness_n_m2),
            float(max_h),
            8,
            fix_root_orientation=False,
            pinned=pinned,
            straight_rest=True,
            deterministic=True,
        )
        solver.set_gravity(np.array([0.0, 0.0, -9.81], dtype=np.float32))
        solver.set_contact(radius=wire_radius_m, mu_s=0.85, mu_k=0.75, v_slip=0.001, kappa=2.0)
        solver.set_rope_contact(False)
        solver.damping = 1e-6
        solver.drag = 0.2

        # Slot 0: 16mm/4mm bore
        solver.add_mesh(
            baked['values'], baked['origin'], baked['spacing_m'],
            pos=np.repeat(pos_bore[None, :], 3, axis=0),
            quat=np.repeat(quat_bore[None, :], 3, axis=0),
            mu_s=0.5, mu_k=0.4,
        )
        # Slot 1: tail support shelf (under lanes 0 & 1 so tail stays level; parked far below for lane 2)
        shelf_pos = np.array([
            [0.0, -0.60, 0.30 - wire_radius_m - 0.02],
            [0.0, -0.60, 0.30 - wire_radius_m - 0.02],
            [0.0, 0.0, 0.05],
        ], dtype=np.float32)
        solver.add_mesh(
            shelf_grid.values, shelf_grid.origin, shelf_grid.spacing,
            pos=shelf_pos, quat=np.repeat(quat_id[None, :], 3, axis=0), mu_s=0.2, mu_k=0.15,
        )
        # Slots 2 & 3: left/right opposing clamp pads (lanes 0 & 1 pinch at y=-0.075m; lane 2 presses down at y=±0.055m)
        squeeze_x = wire_radius_m + 0.008 - 0.0006  # 0.6 mm preload squeeze for firm friction grip
        pad_l = np.array([
            [-squeeze_x, -0.075, 0.30],
            [0.0026 - squeeze_x, -0.075, 0.30],
            [-0.055 * math.sin(yaw), -0.055 * math.cos(yaw), 0.321 + wire_radius_m + 0.012],
        ], dtype=np.float32)
        pad_r = np.array([
            [+squeeze_x, -0.075, 0.30],
            [0.0026 + squeeze_x, -0.075, 0.30],
            [+0.055 * math.sin(yaw), +0.055 * math.cos(yaw), 0.321 + wire_radius_m + 0.012],
        ], dtype=np.float32)
        solver.add_mesh(
            pad_grid.values, pad_grid.origin, pad_grid.spacing,
            pos=pad_l, quat=np.repeat(quat_id[None, :], 3, axis=0), mu_s=0.95, mu_k=0.85,
        )
        solver.add_mesh(
            pad_grid.values, pad_grid.origin, pad_grid.spacing,
            pos=pad_r, quat=np.repeat(quat_id[None, :], 3, axis=0), mu_s=0.95, mu_k=0.85,
        )
        solver.enable_contact_forces(True)
        solver.enable_batched_contact_pair_capture(n_nodes * 4 * 12)

        steps = 200
        dy_step = 0.055 / steps
        dz_step = -0.014 / steps
        peak_node_pen = [0.0, 0.0, 0.0]
        peak_sweep_pen = [0.0, 0.0, 0.0]
        missed_counts = [0, 0, 0]
        peak_bore_force_n = [0.0, 0.0, 0.0]

        all_pos = np.stack([np.repeat(pos_bore[None, :], 3, axis=0), shelf_pos, pad_l, pad_r], axis=1)
        all_quat = np.broadcast_to(quat_id, (3, 4, 4)).copy()
        all_quat[:, 0, :] = quat_bore

        for _ in range(steps):
            all_pos[0, 2:4, 1] += dy_step
            all_pos[1, 2:4, 1] += dy_step
            all_pos[2, 2:4, 2] += dz_step
            solver.set_mesh_poses_all(all_pos, all_quat)
            solver.step_free(1.0 / 480.0, 12)
            if solver.last_error != 0:
                raise RuntimeError(f'ropesim solver error {solver.last_error} at n_nodes={n_nodes}')
            live = torch.as_tensor(solver.positions(), device='cuda').double().cpu().numpy()
            wrenches = np.asarray(solver.mesh_wrenches(), dtype=np.float64)  # [3, 4, 6]
            for e_idx in range(3):
                sw = sweep_segments_against_bore(live[e_idx], spec, wire_radius_m=wire_radius_m)
                peak_node_pen[e_idx] = max(peak_node_pen[e_idx], sw['node_only_max_penetration_m'])
                peak_sweep_pen[e_idx] = max(peak_sweep_pen[e_idx], sw['segment_sweep_max_penetration_m'])
                missed_counts[e_idx] = max(missed_counts[e_idx], sw['missed_thin_wall_segments'])
                peak_bore_force_n[e_idx] = max(peak_bore_force_n[e_idx], float(np.linalg.norm(wrenches[e_idx, 0, :3])))

        final_pos = torch.as_tensor(solver.positions(), device='cuda').double().cpu().numpy()
        results[str(n_nodes)] = {
            'node_count': n_nodes,
            'segment_length_mm': 1000.0 * seg_m,
            'axial_center_feed': {
                **measure_bore_threading(final_pos[0], spec, wire_radius_m=wire_radius_m),
                'peak_node_penetration_mm': 1000.0 * peak_node_pen[0],
                'peak_segment_sweep_penetration_mm': 1000.0 * peak_sweep_pen[0],
                'peak_bore_wrench_force_n': peak_bore_force_n[0],
            },
            'chamfer_offset_feed': {
                **measure_bore_threading(final_pos[1], spec, wire_radius_m=wire_radius_m),
                'peak_node_penetration_mm': 1000.0 * peak_node_pen[1],
                'peak_segment_sweep_penetration_mm': 1000.0 * peak_sweep_pen[1],
                'peak_bore_wrench_force_n': peak_bore_force_n[1],
            },
            'oblique_rim_press': {
                'peak_node_penetration_mm': 1000.0 * peak_node_pen[2],
                'peak_segment_sweep_penetration_mm': 1000.0 * peak_sweep_pen[2],
                'max_missed_thin_wall_segments': missed_counts[2],
                'peak_bore_wrench_force_n': peak_bore_force_n[2],
            },
        }

    return {
        'schema': 'dh116-bore-resolution-comparison-v1',
        'sdf_sha256': baked['sdf_sha256'],
        'clearance_audit': baked['clearance_audit'],
        'grid_shape': baked['grid_shape'],
        'resolutions': results,
    }
