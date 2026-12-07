"""Prepare calibrated native or procedural stereo, train markerless DLO heads, and evaluate held-out scenes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import os
import subprocess
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

WIDTH, HEIGHT, FOCAL, BASELINE = 128, 96, 68.63159744158, .08
STAGES = ('orange', 'black_on_dark', 'unseen_background', 'compact_markerless')
_STUDIO_VALIDATION_PHASE = {'pickup_raise_for_power': 1, 'airborne_power_wrap': 1,
                            'dual_handoff_lift': 1, 'thread_bypass': 2, 'thread_receive': 2,
                            'thread_pull': 2}
SEQ = 12


def sha(path):
    with path.open('rb') as source:
        digest = sha256()
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def calibration():
    from dh116.physics.vision import StereoCalibration

    # Calibration uses pixel centers in continuous image coordinates. Raster indices are .5 smaller.
    k = [[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]]
    transforms = np.repeat(np.eye(4)[None], 2, axis=0)
    transforms[:, 0, 3] = [-BASELINE / 2, BASELINE / 2]
    return StereoCalibration(k, k, *transforms, WIDTH, HEIGHT, BASELINE)


def project(points, camera_x):
    optical = points - [camera_x, 0., 0.]
    return optical[:, :2] * (FOCAL / optical[:, 2:]) + [WIDTH / 2 - .5, HEIGHT / 2 - .5]


def normalized(v):
    return v / max(np.linalg.norm(v), 1e-8)


def profile(seed, stage):
    rng = np.random.default_rng(seed)
    if stage == 'train':
        stage = rng.choice(('orange', 'black_on_dark', 'compact_markerless', 'other'),
                           p=(.22, .38, .20, .20))
    base = rng.uniform(.09, .35, 3)
    base = np.repeat(base.mean(), 3) + (base - base.mean()) * rng.uniform(.04, .4)
    if stage == 'black_on_dark':
        base = rng.uniform(.112, .185) * np.array([1., .99, 1.025])
        color = base + rng.uniform(-.025, .006) + rng.normal(0., .002, 3)
    elif stage == 'orange':
        color = rng.uniform(.69, .91) * np.array([1., .43, .07])
    else:
        palette = ([.13, .15, .165], [.27, .28, .29], [.21, .52, .84], [.84, .77, .18],
                   [.72, .37, .08])
        color = np.asarray(palette[rng.integers(len(palette))]) * rng.uniform(.80, 1.15)
    width = rng.uniform(.49, .69)
    center = rng.uniform(-.025, .025)
    t = np.linspace(0., 1., 97)
    angle, amplitude, wiggle = rng.uniform(-np.pi, np.pi), rng.uniform(.021, .093), rng.uniform(0., .038)
    z = rng.uniform(.51, .69)
    wire = np.stack((
        center + width * (t - .5), rng.uniform(-.053, .082) + amplitude * np.sin(2 * np.pi * t + angle)
        + wiggle * np.sin(4 * np.pi * t) + rng.uniform(-.17, .17) * (t - .5),
        z + rng.uniform(.065, .13) * np.sin(np.pi * t + rng.uniform(-.5, .5))
        + rng.uniform(-.16, .16) * (t - .5),
    ), axis=-1)
    peg_dir = normalized(np.array([1., rng.uniform(-.7, .7), rng.uniform(-.7, .75)]))
    compact = stage == 'compact_markerless'
    peg_start = np.array([rng.uniform(-.32, -.18), rng.uniform(-.22, .20), rng.uniform(.57, .78)])
    peg_end = peg_start + rng.uniform(.059, .108 if compact else .159) * peg_dir
    peg_radius = rng.uniform(.011, .018)
    bore_axis = normalized(np.array([rng.uniform(-1.1, 1.1), rng.uniform(-.85, .85), 1.]))
    bore_entry = np.array([rng.uniform(.10, .29), rng.uniform(-.24, .18), rng.uniform(.54, .78)])
    bore_exit = bore_entry + rng.uniform(.004, .012 if compact else .022) * bore_axis
    metal = rng.uniform(.26, .64) * np.array([.98, 1., 1.02])
    nylon = rng.uniform(.10, .25) * np.array([1., .985, .96])
    clutter = [np.array([rng.uniform(-.42, .42), rng.uniform(-.34, .34), rng.uniform(.77, .96)]) for _ in
               range(10 if stage == 'unseen_background' else rng.integers(2, 7))]
    occluders = []
    for p in rng.choice(np.arange(10, len(wire) - 5), size=rng.integers(0, 4), replace=False):
        s = wire[p].copy()
        s += [rng.uniform(-.022, .022), rng.uniform(-.02, .02), -rng.uniform(.025, .085)]
        occluders.append((s, rng.uniform(.012, .037), rng.uniform(.17, .36)))
    return dict(stage=stage, base=base, color=color, wire=wire, wire_radius=rng.uniform(.0045, .0055),
                peg_start=peg_start, peg_end=peg_end, peg_radius=peg_radius,
                bore_entry=bore_entry, bore_exit=bore_exit, metal=metal, nylon=nylon,
                clutter=clutter, occluders=occluders,
                phase=rng.uniform(-3., 3., 9), illumination=rng.uniform(.79, 1.20),
                lens_noise=rng.uniform(.003, .013), family=rng.integers(3), t=t)


def polygon(layer, depth, color_map, points, camera_x, color, label):
    poly = project(points, camera_x)
    lo = np.maximum(0, np.floor(poly.min(axis=0)).astype(int) - 1)
    hi = np.minimum([WIDTH, HEIGHT], np.ceil(poly.max(axis=0)).astype(int) + 2)
    if np.any(hi <= lo):
        return
    sl = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    region = np.zeros(tuple((hi - lo)[::-1]), dtype=np.uint8)
    cv2.fillConvexPoly(region, np.rint(16 * (poly - lo)).astype(np.int32), 1, shift=4)
    z = float(np.mean(points[:, 2]))
    update = (region > 0) & (z < depth[sl])
    depth[sl][update] = z
    color_map[sl][update] = color
    layer[sl][update] = label


def tube(layer, depth, rgb, start, end, r, camera_x, color, label, inner=0.):
    direction = normalized(end - start)
    u = normalized(np.cross(direction, [0., 1., 0.]))
    v = np.cross(direction, u)
    phase = np.linspace(0, 2 * np.pi, 17)[:-1]
    normals = np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * v
    a, b = start + r * normals, end + r * normals
    a_inner, b_inner = start + inner * normals, end + inner * normals
    for i in range(len(a)):
        j = (i + 1) % len(a)
        n = normalized(normals[i] + normals[j])
        lighting = .67 + .47 * max(0., n @ np.array([-.55, -.64, -.54]))
        glint = .21 * max(0., n @ normalized(np.array([-.3, -.34, -1.]))) ** 9
        polygon(layer, depth, rgb, np.array([a[i], a[j], b[j], b[i]]),
                camera_x, np.minimum(1., color * lighting + glint), label)
        if inner:
            for outer, inside, brightness in ((a, a_inner, 1.25), (b, b_inner, 1.02)):
                polygon(layer, depth, rgb, np.array([outer[i], outer[j], inside[j], inside[i]]),
                        camera_x, color * brightness, label)
            polygon(layer, depth, rgb, np.array([a_inner[i], b_inner[i], b_inner[j], a_inner[j]]),
                    camera_x, color * .57, label)
    if not inner:
        polygon(layer, depth, rgb, a, camera_x, color * 1.12, label)
        polygon(layer, depth, rgb, b, camera_x, color * .92, label)


def cable(xyz, r, camera_x):
    uv = project(xyz, camera_x)
    tangents = np.gradient(uv, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=-1, keepdims=True), 1e-8)
    closest = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float32)
    chosen = np.zeros((HEIGHT, WIDTH), dtype=np.int32)
    for j, (x, y) in enumerate(uv):
        radius = FOCAL * r / xyz[j, 2]
        reach = max(1.4, radius + .7)
        x0, x1 = max(0, math.floor(x - reach)), min(WIDTH, math.ceil(x + reach) + 1)
        y0, y1 = max(0, math.floor(y - reach)), min(HEIGHT, math.ceil(y + reach) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        sl = np.s_[y0:y1, x0:x1]
        rr = np.hypot(np.arange(x0, x1)[None] - x, np.arange(y0, y1)[:, None] - y) / radius
        use = rr < closest[sl]
        closest[sl][use] = rr[use]
        chosen[sl][use] = j
    return uv, tangents[chosen], closest, chosen


def view(scene, wire, camera_x, sensor_seed):
    rng = np.random.default_rng(sensor_seed)
    yy, xx = np.meshgrid(np.arange(HEIGHT), np.arange(WIDTH), indexing='ij')
    phase = scene['phase']
    # Sample the worktop texture at the common 3D plane, preserving stereo parallax.
    floor_z = .91 + .055 * (yy / HEIGHT - .5)
    su = (xx - (WIDTH / 2 - .5)) * floor_z / FOCAL + camera_x
    sv = (yy - (HEIGHT / 2 - .5)) * floor_z / FOCAL
    alpha = (.010 * np.sin(35. * su + phase[0]) * np.cos(29. * sv + phase[1])
             + .012 * np.sin(121. * su + 186. * sv + phase[2])
             + .023 * np.sin(3.5 * su + 6. * sv + phase[3]))
    if scene['stage'] == 'unseen_background':
        alpha += .035 * np.sin(21. * (0.8 * su + sv) + phase[4]) ** 9
        alpha += .041 * np.sin(31. * (su - .6 * sv) + phase[5]) ** 11
    elif scene['family'] == 1:
        alpha += .009 * np.sin(347. * sv + phase[4])
    elif scene['family'] == 2:
        alpha += .012 * np.cos(86. * su + phase[4]) ** 5
    color = (scene['base'][None, None] + alpha[..., None]).astype(np.float32)
    depth = floor_z.astype(np.float32)
    layer = np.zeros((HEIGHT, WIDTH), np.uint8)
    for q, c in enumerate(scene['clutter']):
        w = .024 + .018 * ((q % 3) / 2.)
        corners = c + np.array([[-w, -.027, 0.], [w, -.018, 0.], [w + .045, .016, 0.],
                                [-w + .025, .035, 0.]])
        chip = scene['base'] + .213 * ((q + 2) % 5) / 4 - .040
        polygon(layer, depth, color, corners, camera_x, chip, 1)
    uv, tangent, rr, nearest = cable(wire, scene['wire_radius'], camera_x)
    # Contact shadow follows the projected curve and shifts with the calibrated gaze.
    shadow = np.zeros((HEIGHT, WIDTH), np.uint8)
    xy = np.rint(16. * (uv + [1.8, 2.2])).astype(np.int32)
    cv2.polylines(shadow, [xy], False, 255, 2, cv2.LINE_AA, shift=4)
    color *= (1. - .13 * cv2.GaussianBlur(shadow.astype(np.float32) / 255., (7, 7), 1.)[..., None])
    tube(layer, depth, color, scene['peg_start'], scene['peg_end'], scene['peg_radius'], camera_x,
         scene['metal'], 2)
    tube(layer, depth, color, scene['bore_entry'], scene['bore_exit'], .016, camera_x,
         scene['nylon'], 3, inner=.008)
    wire_z = wire[nearest, 2]
    surface_z = wire_z - scene['wire_radius'] * np.sqrt(np.clip(1. - rr**2, 0., 1.))
    feather = np.clip((1.5 - rr) * 1.03, 0., 1.) * (surface_z < depth)
    shade = .76 + .32 * np.sqrt(np.clip(1. - rr**2, 0., 1.))
    glitter = (.045 if scene['stage'] != 'black_on_dark' else .022) * np.exp(-np.minimum(rr, 3.)**2 * 12.)
    material = shade[..., None] * scene['color'] + glitter[..., None]
    color = color * (1. - feather[..., None]) + material * feather[..., None]
    hit = (rr <= 1.13) & (surface_z < depth)
    layer[hit] = 4
    depth[hit] = surface_z[hit]
    for c, radius, value in scene['occluders']:
        view_xy = project(c[None], camera_x)[0]
        r_px = FOCAL * radius / c[2]
        rx = ((xx - view_xy[0]) / (r_px * .72)) ** 2
        ry = ((yy - view_xy[1]) / (r_px * 1.48)) ** 2
        on = (rx + ry <= 1.) & (c[2] < depth)
        n = np.sqrt(np.clip(1. - rx - ry, 0., 1.))
        fixture = value * (.71 + .54 * n)
        color[on] = fixture[on, None] * np.array([1., .955, .918])
        layer[on] = 5
        depth[on] = c[2]
    wire_mask = layer == 4
    image = np.clip(color * scene['illumination'] + rng.normal(0., scene['lens_noise'], (HEIGHT, WIDTH, 3)), 0., 1.)
    image = np.clip(255. * image + .5, 0., 255.).astype(np.uint8)
    points = np.stack((wire[-1], scene['peg_start'], scene['peg_end'], scene['bore_entry'], scene['bore_exit']))
    uv_points = project(points, camera_x)
    valid = np.all((uv_points >= 0) & (uv_points <= [WIDTH - 1, HEIGHT - 1]), axis=-1)
    for p, (x, y) in enumerate(np.rint(uv_points).astype(int)):
        if valid[p]:
            valid[p] = (layer[y, x] != 5)
            if p == 0:
                valid[p] = wire_mask[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any()
    reliability = wire_mask.astype(np.uint8)
    # Supervision marks only visible and geometrically supported cable pixels.
    disparity = ((FOCAL * BASELINE / wire_z) * wire_mask).astype(np.float16)
    return dict(rgb=image.transpose(2, 0, 1), wire=wire_mask.astype(np.uint8),
                tangent=(127. * tangent * wire_mask[..., None]).round().astype(np.int8).transpose(2, 0, 1),
                reliability=reliability, disparity=disparity, landmarks=uv_points.astype(np.float32),
                landmark_valid=valid)


def sample(item):
    seed, split, frame = item
    scene = profile(seed, split)
    wire = scene['wire'].copy()
    t = scene['t']
    wire += np.stack((.0009 * t, .0018 * np.sin(np.pi * t), -.0014 * t**2), axis=-1) * frame
    eyes = [view(scene, wire, x, seed * 47 + frame * 2 + eye)
            for eye, x in enumerate((-BASELINE / 2, BASELINE / 2))]
    return dict(**{k: np.stack([eye[k] for eye in eyes]) for k in eyes[0]}, wire_truth=wire.astype(np.float32),
                fixture_truth=np.stack([scene[k] for k in ('peg_start', 'peg_end', 'bore_entry', 'bore_exit')]),
                scene_id=np.int64(seed), frame=np.int8(frame))


def generate(args):
    from numpy.lib.format import open_memmap

    base = args.output / 'dataset'
    base.mkdir(parents=True, exist_ok=True)
    counts = {'train': args.train_frames, 'validation': args.validation_frames,
              **{name: args.test_sequences * SEQ for name in STAGES}}
    if (base / 'manifest.json').exists():
        raise FileExistsError(base / 'manifest.json')
    manifest = dict(schema='dh116-synthetic-calibrated-dlo-v1', simulator='procedural CPU projection and rasterizer',
                    array_pixel_coordinates='zero-based raster indices, add 0.5 for camera coordinates',
                    photorealistic=False, width=WIDTH, height=HEIGHT, tests=list(STAGES),
                    calibration=calibration().to_dict(), markerless=True, splits={})
    with ProcessPoolExecutor(max_workers=args.workers, initializer=lambda: cv2.setNumThreads(1)) as pool:
        for split_index, (split, count) in enumerate(counts.items()):
            folder = base / split
            folder.mkdir(exist_ok=True)
            spec = split if split in STAGES else 'train'
            frames_per_seed = SEQ if split in STAGES else (2 if split == 'train' else SEQ)
            first_seed = 200_000 + split_index * 1_000_000 + args.seed * 100
            jobs = [(first_seed + index // frames_per_seed, spec, index % frames_per_seed)
                    for index in range(count)]
            arrays = {}
            for i, row in enumerate(pool.map(sample, jobs, chunksize=8)):
                for k, value in row.items():
                    if k not in arrays:
                        arrays[k] = open_memmap(folder / f'{k}.npy', mode='w+', dtype=value.dtype,
                                                shape=(count, *value.shape))
                    arrays[k][i] = value
            for array in arrays.values():
                array.flush()
            manifest['splits'][split] = dict(frames=count, first_seed=jobs[0][0], last_seed=jobs[-1][0],
                                             arrays={f.name: sha(f) for f in sorted(folder.glob('*.npy'))})
            print(split, count, flush=True)
    (base / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')



NATIVE_SCHEMA = 'dh116-native-calibrated-dlo-v1'
NATIVE_HEIGHT, NATIVE_WIDTH = 240, 320
HD_NATIVE_SHAPE = (720, 1280)
HD_NATIVE_BASELINE_M = .16


def _project_native(points, k, pose):
    optical = (points - pose[:3, 3]) @ pose[:3, :3]
    pixels = (optical @ k.T)[:, :2] / optical[:, 2:3] - .5
    return pixels, optical[:, 2]


def _project_wire_mask(wire_uv, wire_depth, *, shape, focal, radius, observed_depth):
    """Rasterize metric rod capsules with a z-buffer and optional observed-depth occlusion."""
    h, w = shape
    zbuffer = np.full(shape, np.inf, dtype=np.float32)
    center_depth = np.zeros(shape, dtype=np.float32)
    tangent = np.zeros((2, h, w), dtype=np.int8)
    for first, last, d0, d1 in zip(wire_uv[:-1], wire_uv[1:], wire_depth[:-1], wire_depth[1:]):
        if min(d0, d1) <= 0. or not (np.isfinite(first).all() and np.isfinite(last).all()):
            continue
        radius_px = focal * radius / min(d0, d1)
        low = np.maximum(np.floor(np.minimum(first, last) - radius_px - .5).astype(int), 0)
        high = np.minimum(np.ceil(np.maximum(first, last) + radius_px + .5).astype(int) + 1, (w, h))
        if np.any(high <= low):
            continue
        x0, y0 = low
        x1, y1 = high
        yy, xx = np.ogrid[y0:y1, x0:x1]
        direction = last - first
        length2 = direction @ direction
        dx, dy = xx - first[0], yy - first[1]
        t = np.clip((dx * direction[0] + dy * direction[1]) / max(length2, 1e-12), 0., 1.)
        depth = 1. / ((1. - t) / d0 + t / d1)
        px_radius = focal * radius / depth
        distance2 = (dx - t * direction[0])**2 + (dy - t * direction[1])**2
        surface = depth - radius * np.sqrt(np.clip(1. - distance2 / px_radius**2, 0., 1.))
        patch = zbuffer[y0:y1, x0:x1]
        keep = (distance2 <= (px_radius + .35)**2) & (surface < patch)
        if observed_depth is not None:
            real = observed_depth[y0:y1, x0:x1]
            keep &= (~np.isfinite(real)) | (real <= 0.) | (surface <= real + .003)
        patch[keep] = surface[keep]
        center_depth[y0:y1, x0:x1][keep] = depth[keep]
        direction = np.rint(127. * direction / max(math.sqrt(length2), 1e-6)).astype(np.int8)
        tangent[:, y0:y1, x0:x1][:, keep] = direction[:, None]
    return center_depth, tangent


def _peg_visible_surface_depth(endpoints, radius):
    # A projected axial landmark is behind the peg's own cylindrical surface
    # at oblique angles. Compare observed depth to the near side or cap.
    span = endpoints[1] - endpoints[0]
    length = np.linalg.norm(span)
    axis = span / length
    ray = endpoints / endpoints[:, 2:3]
    along = ray @ axis
    radial = ray - along[:, None] * axis
    side = radius / np.maximum(np.linalg.norm(radial, axis=1), 1e-12)
    station = np.array([0., length])
    cap = np.divide(np.where(along > 0., station, station - length), along,
                    out=np.full(2, np.inf), where=np.abs(along) > 1e-12)
    return endpoints[:, 2] - np.minimum(side, cap)


def _native_sample(job):
    file, scene_id, journal, calibration_record, shape, require_native_resolution, peg_radius = job
    with np.load(file, allow_pickle=False) as row:
        rgb = row['rgb']
        wire = row['wire_world'].astype(np.float64)
        landmarks = row['landmarks_world'].astype(np.float64)
        k = row['K'].astype(np.float64)
        poses = row['T_world_optical'].astype(np.float64)
        radius = float(np.asarray(row['radius_m']).reshape(()))
        real_depth = row['depth_m'] if 'depth_m' in row else None
    exact_k = np.asarray([calibration_record['K_left'], calibration_record['K_right']], dtype=np.float64)
    exact_poses = np.asarray([calibration_record['T_world_left'], calibration_record['T_world_right']],
                             dtype=np.float64)
    # The native tiled reader supplies float32 sensor readback in lane coordinates.
    # Check each view against its verified rig, then use the exact rectified calibration.
    if (not np.allclose(k, exact_k, rtol=2 * np.finfo(np.float32).eps, atol=1e-5)
            or not np.allclose(poses, exact_poses, rtol=0., atol=1e-5)):
        raise ValueError(f'actual camera readback differs from the calibrated rig: {file}')
    k, poses = exact_k, exact_poses
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[::3] != (2, 3):
        raise ValueError(f'invalid native RGB pair: {file}')
    if (wire.ndim != 2 or wire.shape[1] != 3 or len(wire) < 2 or not np.isfinite(wire).all()
            or landmarks.shape != (5, 3) or not np.isfinite(landmarks).all() or radius <= 0.):
        raise ValueError(f'invalid native geometry labels: {file}')
    _, src_h, src_w, _ = rgb.shape
    h, w = shape
    if require_native_resolution and (src_h < h or src_w < w):
        raise ValueError(f'cannot upsample native RGB from {src_w}x{src_h} to {w}x{h}: {file}')
    if (src_h, src_w) != (h, w):
        rgb = np.stack([cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) for image in rgb])
        k[:, 0] *= w / src_w
        k[:, 1] *= h / src_h
        if real_depth is not None:
            real_depth = np.stack([cv2.resize(eye, (w, h), interpolation=cv2.INTER_NEAREST)
                                   for eye in real_depth])
    baseline = float(np.linalg.norm(poses[1, :3, 3] - poses[0, :3, 3]))
    relative = np.linalg.solve(poses[0], poses[1])
    expected = np.eye(4)
    expected[0, 3] = baseline
    if baseline <= 0. or not np.allclose(relative, expected, atol=1e-7, rtol=0.) or not np.allclose(k[0], k[1]):
        raise ValueError(f'native stereo must be calibrated and rectified: {file}')
    labels = []
    for eye in range(2):
        wire_uv, wire_depth = _project_native(wire, k[eye], poses[eye])
        point_uv, point_depth = _project_native(landmarks, k[eye], poses[eye])
        depth_eye = real_depth[eye] if real_depth is not None else None
        depth, tangent = _project_wire_mask(wire_uv, wire_depth, shape=(h, w), focal=k[eye, 0, 0],
                                            radius=radius, observed_depth=depth_eye)
        valid = (np.isfinite(point_uv).all(axis=-1) & (point_depth > 0.)
                 & (point_uv >= 0.).all(axis=-1) & (point_uv <= [w - 1, h - 1]).all(axis=-1))
        if depth_eye is not None:
            ix, iy = np.rint(point_uv[valid]).astype(int).T
            sample = depth_eye[iy, ix]
            near_surface = point_depth - radius
            if peg_radius is not None and min(point_depth[1:3]) > 0.:
                peg_camera = (landmarks[1:3] - poses[eye, :3, 3]) @ poses[eye, :3, :3]
                near_surface[1:3] = _peg_visible_surface_depth(peg_camera, peg_radius)
            valid[valid] &= (~np.isfinite(sample)) | (sample <= 0.) | (near_surface[valid] <= sample + .006)
        safe_landmarks = np.where(valid[:, None], point_uv, 0.).astype(np.float32)
        mask = (depth > 0.).astype(np.uint8)
        normalized_disp = np.divide(k[eye, 0, 0] * baseline, depth, where=depth > 0.,
                                    out=np.zeros_like(depth))
        labels.append(dict(wire=mask, tangent=tangent, reliability=mask,
                           disparity=normalized_disp.astype(np.float32), landmarks=safe_landmarks,
                           landmark_valid=valid))
    return dict(rgb=rgb.transpose(0, 3, 1, 2),
                **{name: np.stack([eye[name] for eye in labels]) for name in labels[0]},
                wire_truth=wire.astype(np.float32), fixture_truth=landmarks[1:].astype(np.float32),
                # Fixture depth for optional disparity supervision is frame-specific native calibration.
                landmark_depth_m=((landmarks - poses[0, :3, 3]) @ poses[0, :3, 2]).astype(np.float32),
                source_image_shape=np.asarray((src_h, src_w), dtype=np.int32),
                scene_id=np.int64(scene_id), frame=np.int32(journal.get('window', journal.get('frame', 0))),
                k=k, poses=poses, calibration_baseline_m=np.float64(baseline),
                depth_occlusion_labels=np.bool_(real_depth is not None))


def _native_sources(args):
    sources = []
    for value in args.native_run:
        split, sep, directory = value.partition('=')
        if not sep or split not in ('train', 'validation', *STAGES):
            raise ValueError('use --native-run SPLIT=RUN_PATH with a named split')
        sources.append((split, Path(directory).resolve()))
    if args.native_root:
        for run in sorted(args.native_root.iterdir()):
            if run.name.startswith('train-'):
                split = 'train'
            elif run.name.startswith(('val-', 'validation-')):
                split = 'validation'
            elif run.name.startswith('test-') and run.name[5:].split('-', 1)[0] in STAGES:
                split = run.name[5:].split('-', 1)[0]
            else:
                continue
            if (run / 'native/stereo_dataset/manifest.json').is_file():
                sources.append((split, run.resolve()))
    return sources



def _verify_pose_replay_source(attempt, receipt, rows):
    """Bind a fresh stereo render to original simulated poses without granting a live-run receipt."""
    from dh116.env.routing_stereo_replay import REPLAY_BACKEND, REPLAY_SCHEMA

    if receipt.get('schema') != REPLAY_SCHEMA or receipt.get('backend') != REPLAY_BACKEND:
        raise ValueError('unsupported native pose replay schema')
    if attempt.get('controller_executed') is not False or attempt.get('seed') != receipt.get('seed'):
        raise ValueError('native pose replay must identify its archived seed and control scope')
    for key in ('source_attempt', 'source_manifest', 'source_native_result', 'trajectory'):
        path = Path(attempt[key])
        if not path.is_file() or sha(path) != attempt[f'{key}_sha256']:
            raise ValueError(f'native pose replay source digest mismatch: {key}')
    original = json.loads(Path(attempt['source_manifest']).read_text())
    archive = json.loads(Path(attempt['source_native_result']).read_text())
    if archive.get('acquisition', {}).get('trajectory_lane0_sha256') != attempt['trajectory_sha256']:
        raise ValueError('native pose replay did not use the sealed trajectory')
    if (original.get('source_attempt_sha256') != attempt['source_attempt_sha256']
            or original.get('seed') != receipt['seed']
            or original.get('profile') != receipt['profile']
            or original.get('split') != receipt['split']):
        raise ValueError('native pose replay must preserve the archived seed, appearance, and split')
    for row in rows:
        if (row.get('physical_trajectory_sha256') != attempt['trajectory_sha256']
                or row.get('calibration_sha256') != receipt['calibration_sha256']
                or (receipt['split'] != 'train' and row.get('sample_kind') != 'unaltered_native_pose_replay')):
            raise ValueError('native pose replay frame has foreign provenance or holdout augmentation')


def _capture_completion(run_dir, attempt_file, manifest_file):
    """Admit sealed image data, with native qualification kept independent of capture validity."""
    exit_file = run_dir / 'process_exit.json'
    if exit_file.is_file():
        exit_code = json.loads(exit_file.read_text())['returncode']
        if exit_code not in (0, -11):
            raise ValueError(f'native capture exit does not support image admission: {run_dir}')
        return dict(exit_code=exit_code, exit_sha256=sha(exit_file))

    # Some camera workers finish and seal RGB data before their Kit wrapper times out.
    # Admit only the closed capture artifact. Such a run cannot qualify native lifetime.
    files = {name: run_dir / name for name in ('timeout.json', 'native/app_close_returned.json',
                                                'native/source_freeze_audit.json', 'native/result.json')}
    if not all(path.is_file() for path in files.values()):
        raise ValueError(f'native capture exit evidence missing: {run_dir}')
    states = {name: json.loads(path.read_text()) for name, path in files.items()}
    timeout = states['timeout.json']
    closed = states['native/app_close_returned.json']
    freeze = states['native/source_freeze_audit.json']
    result = states['native/result.json']
    attempt = json.loads(attempt_file.read_text())
    if (timeout.get('natural_exit_verified') is not False or closed.get('app_close_returned') is not True
            or closed.get('qualification_granted') is not False
            or freeze.get('admissible') is not True or freeze.get('startup_checked') is not True
            or freeze.get('drift') != [] or freeze.get('attempt_sha256') != sha(attempt_file)
            or freeze.get('source_sha256') != attempt.get('source_sha256')
            or result.get('process_exit_verified') is not False or result.get('failure') is not None
            or result.get('acquisition', {}).get('perception', {}).get('manifest_sha256') != sha(manifest_file)):
        raise ValueError(f'native capture did not seal all image evidence before wrapper timeout: {run_dir}')
    source_root = next((root for root in run_dir.resolve().parents if (root / 'src/dh116').is_dir()), None)
    if source_root is None or not freeze['source_sha256']:
        raise ValueError(f'native snapshot source unavailable: {run_dir}')
    for name, digest in freeze['source_sha256'].items():
        part = (source_root / name).resolve()
        if not part.is_relative_to(source_root) or not part.is_file() or sha(part) != digest:
            raise ValueError(f'capture snapshot hash disagrees with native freeze audit: {part}')
    return dict(exit_code=None, state='capture_sealed_wrapper_timeout_after_close',
                qualification_granted=False, closure_sha256={name: sha(path) for name, path in files.items()})



def _native_trajectory_key(row, receipt, run_dir):
    scene = (row.get('physical_trajectory_sha256') or row.get('trajectory_sha256')
             or row.get('scene_group') or row.get('episode_uid') or row.get('trajectory_group'))
    if scene is None:
        source = receipt.get('trajectory_sha256', receipt.get('seed', str(run_dir)))
        scene = (str(source), row.get('trial', 0), row.get('lane', 0), row.get('board'))
    return json.dumps(scene, sort_keys=True)


def _verify_native_camera(receipt, size, baseline_m):
    from dh116.physics.vision import StereoCalibration

    calibration = StereoCalibration.from_dict(receipt['calibration'])
    if (calibration.width, calibration.height) != tuple(size):
        raise ValueError('native camera resolution is different from the requested raster')
    if not calibration.rectified or not math.isclose(calibration.baseline_m, baseline_m, abs_tol=1.e-9):
        raise ValueError('native rectified camera baseline is different from the requested baseline')
    if receipt.get('calibration_sha256') != calibration.sha256:
        raise ValueError('native calibration digest mismatch')
    rig_profile = receipt.get('rig_profile') or {}
    if rig_profile.get('profile') == 'routing_hd_wide_candidate_c_v2':
        from dh116.env.cameras import routing_wide_stereo_calibration
        from dh116.rl.qualification import require_routing_stereo_calibration

        _, expected = routing_wide_stereo_calibration()
        require_routing_stereo_calibration(expected, calibration)
        if rig_profile != expected:
            raise ValueError('native Candidate C rig profile metadata mismatch')
    return calibration.sha256


def _verified_reusable_split(source, split, expected):
    """Require the exact fitted capture inventory before reusing immutable arrays."""
    entry = json.loads((source / 'dataset/manifest.json').read_text())['splits'][split]
    if any(entry.get(key) != value for key, value in expected.items()):
        raise ValueError(f'reusable {split} differs from the current native capture inventory')
    folder = source / 'dataset' / split
    if {path.name for path in folder.glob('*.npy')} != set(entry['arrays']):
        raise ValueError(f'reusable {split} array inventory differs from its manifest')
    return folder, entry


def import_native(args):
    """Convert hash-bound Isaac stereo pairs into the shared trainer's calibrated array contract."""
    from numpy.lib.format import open_memmap

    base = args.output / 'dataset'
    target = base / 'manifest.json'
    if args.require_native_resolution:
        from dh116.env.contracts import runti_io__digest
        from dh116.env.routing import preset_routing_boards, random_routing_micro_board

        boards = preset_routing_boards()
    if target.exists():
        raise FileExistsError(target)
    jobs = {split: [] for split in ('train', 'validation', *STAGES)}
    receipts = {split: [] for split in jobs}
    stages = {split: {} for split in jobs}
    scene_splits, scene_ids, capture_seeds, appearance_ids = {}, {}, {}, {}
    frames_seen = set()
    calibration_digests = set()
    studio_digests = set()
    expected_baseline = getattr(args, 'stereo_baseline_m', None)
    reuse_fitted = getattr(args, 'reuse_fitted_from', None)
    w, h = args.native_size
    sources = _native_sources(args)
    sources.sort(key=lambda source: (list(jobs).index(source[0]), source[1]))
    for split, run in sources:
        if args.training_only and split not in ('train', 'validation'):
            continue
        data = run / 'native/stereo_dataset'
        if not data.is_dir():
            data = run
        receipt_file = data / 'manifest.json'
        receipt = json.loads(receipt_file.read_text())
        journal_file = data / 'frames.jsonl'
        journal_digest = sha(journal_file)
        rows = [json.loads(line) for line in journal_file.read_text().splitlines() if line]
        run_dir = data.parent.parent if data.parent.name == 'native' else run
        attempt_file = run_dir / 'attempt.json'
        capture_split = {'train': 'train', 'validation': 'val'}.get(split, 'test')
        replay = receipt.get('schema') == 'dh116-isaac-routing-stereo-replay-v1'
        native = (receipt.get('schema') == 'dh116-native-routing-stereo-v1'
                  and receipt.get('backend') == 'native_tiled_reader')
        if (not (replay or native)
                or receipt.get('split') != capture_split
                or not rows or receipt.get('frames') != len(rows)
                or receipt.get('frames_sha256') != journal_digest
                or not attempt_file.is_file() or receipt.get('source_attempt_sha256') != sha(attempt_file)):
            raise ValueError(f'unverified native capture metadata: {data}')
        if replay:
            _verify_pose_replay_source(json.loads(attempt_file.read_text()), receipt, rows)
        if expected_baseline is not None:
            calibration_digests.add(_verify_native_camera(receipt, (w, h), expected_baseline))
        studio = receipt.get('studio_sha256')
        if studio is not None and (len(studio) != 64 or any(c not in '0123456789abcdef' for c in studio)):
            raise ValueError(f'invalid studio profile binding: {data}')
        studio_digests.add(studio)
        seed = receipt['seed']
        profile = receipt.get('profile')
        if profile not in STAGES:
            raise ValueError(f'unknown native appearance profile: {profile!r}')
        if capture_seeds.setdefault(seed, split) != split:
            raise ValueError(f'native simulation seed appears across splits: {seed}')
        completion = _capture_completion(run_dir, attempt_file, receipt_file)
        peg_radius = None
        if args.require_native_resolution:
            attempt = json.loads(attempt_file.read_text())
            if attempt['micro_seed'] is None:
                board = boards[attempt['board']]
            else:
                board = random_routing_micro_board(
                    attempt['micro_seed'], fixture_count=attempt['micro_fixtures'],
                    angle_profile=attempt['micro_angle_profile'],
                    randomize_board_size=attempt.get('micro_randomize_board_size', False),
                )
            if not board.pegs or runti_io__digest(board.to_support_scene_dict()) != attempt['board_spec_sha256']:
                raise ValueError(f'unverified peg geometry needed for capture labels: {run_dir}')
            peg_radius = board.pegs[0].radius_m
        receipts[split].append(dict(path=str(run_dir), manifest_sha256=sha(receipt_file),
                                    journal_sha256=journal_digest, metadata=receipt, **completion))
        for index, row in enumerate(rows):
            if replay and row.get('sample_kind') == 'long_overhang_pose_replay' and row['stage'] != 'thread_send':
                # Earlier preview captures translated the right wrist during
                # receive. Keep only long-overhang send geometry for training.
                continue
            scene = _native_trajectory_key(row, receipt, run_dir)
            if scene_splits.setdefault(scene, split) != split:
                raise ValueError(f'physical trajectory is shared across splits: {scene}')
            scene_id = scene_ids.setdefault(scene, len(scene_ids) + 1)
            if appearance_ids.setdefault(scene_id, STAGES.index(profile)) != STAGES.index(profile):
                raise ValueError(f'native trajectory has more than one appearance: {scene}')
            filename = row.get('file', row.get('path', f'view_{index:08d}.npz'))
            path = (data / filename).resolve()
            if not path.is_relative_to(data.resolve()) or not path.is_file():
                raise ValueError(f'native journal references a missing or foreign frame: {path}')
            digest = sha(path)
            if row.get('sha256') != digest:
                raise ValueError(f'native sample SHA mismatch: {path}')
            if digest in frames_seen:
                raise ValueError(f'duplicate frame in native input: {path}')
            frames_seen.add(digest)
            jobs[split].append((path, scene_id, row, receipt['calibration'], (h, w),
                                args.require_native_resolution, peg_radius))
            stage = row.get('stage', 'unknown')
            stages[split][stage] = stages[split].get(stage, 0) + 1
    if args.training_only:
        jobs = {split: jobs[split] for split in ('train', 'validation')}
    if any(not values for values in jobs.values()):
        raise ValueError(f'native corpus misses required splits: {[split for split, values in jobs.items() if not values]}')
    if len(studio_digests) > 1:
        raise ValueError('native training requires one sealed photometric domain')
    studio_corpus = None not in studio_digests
    base.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=NATIVE_SCHEMA, simulator='Isaac Sim RTX native stereo RGB',
                    array_pixel_coordinates='zero-based raster indices, continuous camera pixels minus 0.5',
                    markerless=True, width=w, height=h, require_native_resolution=args.require_native_resolution,
                    peg_occlusion_model='cylinder near surface' if args.require_native_resolution else 'point depth',
                    tests=list(STAGES), appearance_profiles=list(STAGES), splits={})
    if expected_baseline is not None:
        manifest.update(stereo_baseline_m=expected_baseline, source_calibration_sha256=sorted(calibration_digests))
    if studio_corpus:
        manifest['source_studio_sha256'] = sorted(studio_digests)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=lambda: cv2.setNumThreads(1)) as pool:
        for split, work in jobs.items():
            work.sort(key=lambda job: (job[1], job[2].get('window', job[2].get('frame', 0))))
            folder = base / split
            ids = sorted({job[1] for job in work})
            if reuse_fitted is not None and split in ('train', 'validation'):
                from os.path import relpath

                expected = dict(frames=len(work), scene_ids=ids, stages=stages[split],
                                native_captures=receipts[split], source_image_shapes_hw=[[h, w]])
                source_folder, entry = _verified_reusable_split(reuse_fitted, split, expected)
                folder.symlink_to(relpath(source_folder.resolve(), folder.parent.resolve()), target_is_directory=True)
                manifest['splits'][split] = entry
                print(split, len(work), len(ids), 'reused immutable arrays', flush=True)
                continue
            folder.mkdir(exist_ok=True)
            arrays = {}
            for i, row in enumerate(pool.map(_native_sample, work, chunksize=4)):
                row['appearance_id'] = np.int8(appearance_ids[int(row['scene_id'])])
                if studio_corpus:
                    row['studio_phase'] = np.int8(_STUDIO_VALIDATION_PHASE.get(work[i][2].get('stage'), 0))
                for name, value in row.items():
                    if name not in arrays:
                        arrays[name] = open_memmap(folder / f'{name}.npy', mode='w+', dtype=value.dtype,
                                                   shape=(len(work), *value.shape))
                    arrays[name][i] = value
            for array in arrays.values():
                array.flush()
            profile_counts = np.bincount(arrays['appearance_id'], minlength=len(STAGES))
            manifest['splits'][split] = dict(frames=len(work), scene_ids=ids,
                first_seed=ids[0], last_seed=ids[-1], stages=stages[split], native_captures=receipts[split],
                appearance_frames=dict(zip(STAGES, profile_counts.tolist(), strict=True)),
                source_image_shapes_hw=np.unique(arrays['source_image_shape'], axis=0).tolist(),
                depth_occlusion_frames=int(arrays['depth_occlusion_labels'].sum()),
                arrays={f.name: sha(f) for f in sorted(folder.glob('*.npy'))})
            print(split, len(work), len(ids), flush=True)
    target.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def load_split(output, split, *, manifest=None, include=None):
    base = output / 'dataset' / split
    paths = sorted(base.glob('*.npy')) if include is None else [base / f'{name}.npy' for name in include]
    if manifest is not None:
        expected = manifest['splits'][split]['arrays']
        verified = (base / name for name in expected) if include is None else paths
        for path in verified:
            if sha(path) != expected[path.name]:
                raise ValueError(f'dataset SHA changed: {path}')
    fields = {path.stem: np.load(path, mmap_mode='r') for path in paths}
    if manifest is not None:
        bounds = manifest['splits'][split]
        if any(len(array) != bounds['frames'] for array in fields.values()):
            raise ValueError(f'dataset frame counts disagree: {split}')
        if 'scene_id' in fields:
            ids = fields['scene_id']
            if (np.min(ids) != bounds['first_seed'] or np.max(ids) != bounds['last_seed']
                    or ('scene_ids' in bounds and list(np.unique(ids)) != bounds['scene_ids'])):
                raise ValueError(f'dataset scene bounds disagree: {split}')
    return fields


def validate_manifest(output):
    info = json.loads((output / 'dataset/manifest.json').read_text())
    if info['schema'] == NATIVE_SCHEMA:
        groups = [set(row['scene_ids']) for row in info['splits'].values()]
        if sum(map(len, groups)) != len(set().union(*groups)):
            raise ValueError('overlapping physical trajectories across native splits')
        return info
    intervals = sorted((r['first_seed'], r['last_seed']) for r in info['splits'].values())
    if any(second[0] <= first[1] for first, second in zip(intervals, intervals[1:])):
        raise ValueError('overlapping scene seeds across splits')
    return info


def _native_fit_scope(manifest):
    """Stable checkpoint proof when independent held-out arrays arrive after fitting began."""
    train = {split: manifest['splits'][split] for split in ('train', 'validation')}
    descriptor = dict(schema=manifest['schema'], width=manifest['width'], height=manifest['height'], splits=train)
    payload = json.dumps(descriptor, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def balanced_appearance_order(profiles, rng, *, multipliers=None):
    """Cover every native frame, adding sampled exposures within each profile."""
    groups = [np.flatnonzero(profiles == i) for i in range(len(STAGES))]
    if not all(len(group) for group in groups):
        raise ValueError('balanced native fit requires training data for every appearance profile')
    count = max(map(len, groups))
    counts = (count,) * len(groups) if multipliers is None else tuple(math.ceil(count * x) for x in multipliers)
    if len(counts) != len(groups) or any(n < len(group) for n, group in zip(counts, groups, strict=True)):
        raise ValueError('appearance exposure must retain every native training frame')
    balanced = [
        np.concatenate((rng.permutation(group), rng.choice(group, n - len(group))))
        for group, n in zip(groups, counts, strict=True)
    ]
    return rng.permutation(np.concatenate(balanced))


def _pair_translation(rgb, targets, offset):
    """Translate both eyes and the calibrated labels on one shared integer grid."""
    import torch

    batch, _, _, height, width = rgb.shape
    source_x = torch.arange(width, device=rgb.device)[None, None, :] - offset[:, 0, None, None]
    source_y = torch.arange(height, device=rgb.device)[None, :, None] - offset[:, 1, None, None]
    valid = ((source_x >= 0) & (source_x < width) & (source_y >= 0) & (source_y < height))
    source = (source_y.clamp(0, height - 1) * width + source_x.clamp(0, width - 1)).flatten(1)

    def shift(tensor):
        shape = tensor.shape
        flat = tensor.reshape(batch, -1, height * width)
        return flat.gather(-1, source[:, None].expand_as(flat)).reshape(shape)

    result = dict(targets)
    result['pixel_valid'] = valid[:, None]
    # A coarse pixel is valid only if the corresponding native 2x2 block
    # contains genuine samples rather than shifted RGB padding.
    result['landmark_map_valid'] = (
        valid[:, None, 0::2, 0::2] & valid[:, None, 1::2, 0::2]
        & valid[:, None, 0::2, 1::2] & valid[:, None, 1::2, 1::2])
    for key in ('wire', 'reliability', 'tangent', 'disparity', 'disparity_valid'):
        if key in targets:
            value = shift(targets[key])
            mask = valid.reshape(batch, *((1,) * (value.ndim - 3)), height, width)
            result[key] = value.masked_fill(~mask, 0)
    result['wire_geometry_xy'] = targets['wire_geometry_xy'] + offset[:, None, None]
    result['k'] = targets['k'].clone()
    result['k'][:, :, :2, 2] += offset[:, None]
    xy = targets['landmark_xy'] + offset[:, None, None]
    upper = xy.new_tensor([width - .5, height - .5])
    result['landmark_xy'] = xy
    result['landmark_valid'] = targets['landmark_valid'] & ((xy >= .5) & (xy <= upper)).all(-1)
    for key, scale, sigma in (('native_landmarks', 1, 1.5), ('landmarks', 2, 1.)):
        coords = xy / scale - .5
        x = torch.arange(width // scale, device=rgb.device) - coords[..., 0, None]
        y = torch.arange(height // scale, device=rgb.device) - coords[..., 1, None]
        mask = result['pixel_valid'] if scale == 1 else result['landmark_map_valid']
        label = torch.exp(-.5 * (x[..., None, :].square() + y[..., :, None].square()) / sigma**2)
        result[key] = label * mask[:, :, None] * result['landmark_valid'][..., None, None]
    return shift(rgb), result


def augment_paired_background(rgb, protected):
    """Blend shared low-frequency colour and illumination outside the annotated foreground."""
    import torch
    from torch.nn import functional as F

    batch, _, _, height, width = rgb.shape
    pattern = torch.rand((batch, 4, 9, 16), device=rgb.device, dtype=rgb.dtype)
    field = F.interpolate(pattern, size=(height, width), mode='bilinear', align_corners=False)
    strength = .52 * (field[:, None, 3:4] - .26).clamp_min(0.)
    return torch.where(protected[:, :, None], rgb, rgb.lerp(field[:, None, :3], strength))


def tensor_batch(data, ids, device, *, fixture_disparity=False, native=False, augment=False,
                 strong_appearance=False, v5_geometry=False, v6_native=False,
                 translate_native=False, translate_native_limit=(28, 18), include_wire_disparity=False,
                 background_clutter=False):
    import torch

    indices = None

    def take(name):
        nonlocal indices
        source = data[name]
        if torch.is_tensor(source):
            if indices is None:
                indices = torch.as_tensor(ids, device=source.device, dtype=torch.long)
            return source.index_select(0, indices).to(device)
        return torch.from_numpy(np.array(source[ids], copy=True)).to(device)

    h, w = data['rgb'].shape[-2:]
    coords = take('landmarks')
    landmark_valid = take('landmark_valid')
    if native:
        intrinsic = take('k').float()
        baseline = take('calibration_baseline_m').float()
        camera_depth = take('landmark_depth_m').float()
    if v5_geometry:
        if not native:
            raise ValueError('V5 requires calibrated native fixture geometry')
        # Project the measured 3D bore center directly. Midpoints of the two
        # image projections do not in general equal this perspective projection.
        pose = take('poses').to(intrinsic)
        center = take('fixture_truth')[:, 2:4].mean(dim=1)
        optical = torch.einsum('bei,beij->bej', center[:, None] - pose[:, :, :3, 3], pose[:, :, :3, :3])
        projected = torch.einsum('beij,bej->bei', intrinsic, optical)
        center_px = projected[..., :2] / projected[..., 2:3].clamp_min(.001) - .5
        inside = (center_px >= 0.).all(dim=-1) & (center_px <= center_px.new_tensor([w - 1, h - 1])).all(dim=-1)
        visible_ring = landmark_valid[:, :, 3:5].any(dim=-1)
        landmark_valid[:, :, 3] = visible_ring & inside & (optical[..., 2] > 0.)
        coords[:, :, 3] = torch.where(landmark_valid[:, :, 3, None], center_px, 0.)
        camera_depth[:, 3] = optical[:, 0, 2]
    landmarks = None
    if not translate_native:
        x = torch.arange(w, device=device) - coords[..., 0, None]
        y = torch.arange(h, device=device) - coords[..., 1, None]
        sigma = 1.5 if native else 1.2
        landmarks = torch.exp(-.5 * (x[..., None, :].square() + y[..., :, None].square()) / sigma**2)
    wire = take('wire').float()
    if not v5_geometry:
        cue, disparity_valid = take('disparity').float(), wire
    if fixture_disparity and not v5_geometry:
        if native:
            focal_baseline = intrinsic[:, 0, 0, 0] * baseline
            landmark_disp = focal_baseline[:, None] / camera_depth.clamp_min(.001)
        else:
            camera_depth = torch.cat((take('wire_truth')[:, -1:, 2], take('fixture_truth')[:, :, 2]), dim=1).float()
            landmark_disp = FOCAL * BASELINE / camera_depth
        weights = landmarks * landmark_valid[..., None, None]
        total_weight = weights.sum(dim=2)
        fixture_disp = (weights * landmark_disp[:, None, :, None, None]).sum(dim=2) / total_weight.clamp_min(1e-5)
        cue = torch.where(wire.bool(), cue, fixture_disp)
        disparity_valid = torch.where(wire.bool(), wire, .75 * total_weight.clamp_max(1.))
    rgb = take('rgb').float().div_(255.)
    if augment and strong_appearance:
        shape = (len(rgb), 1, 1, 1, 1)
        # Pair-shared appearance preserves photometric correspondence. Readout
        # noise varies independently across the two cameras.
        exposure = .70 + .66 * torch.rand(shape, device=device)
        contrast = .64 + .72 * torch.rand(shape, device=device)
        saturation = .28 + 1.04 * torch.rand(shape, device=device)
        gain = 1. + .10 * torch.randn((len(rgb), 1, 3, 1, 1), device=device)
        rgb.lerp_(rgb.mean(dim=2, keepdim=True), 1. - saturation)
        rgb.sub_(.35).mul_(contrast).add_(.35).mul_(gain * exposure)
        rgb.add_(.025 * torch.randn(shape, device=device))
        rgb.add_(.010 * torch.rand(shape, device=device) * torch.randn_like(rgb)).clamp_(0., 1.)
    elif augment:
        strength = torch.rand((len(rgb), 1, 1, 1, 1), device=device)
        color_gain = 1. + .055 * torch.randn((len(rgb), 1, 3, 1, 1), device=device)
        exposure = .85 + .30 * strength
        bias = .025 * torch.randn((len(rgb), 1, 1, 1, 1), device=device)
        rgb.mul_(color_gain * exposure).add_(bias).add_(.008 * strength * torch.randn_like(rgb)).clamp_(0., 1.)
    if augment and background_clutter:
        from torch.nn.functional import max_pool2d

        protected = max_pool2d(wire, 15, stride=1, padding=7).bool()
        xx = torch.arange(w, device=device)
        yy = torch.arange(h, device=device)
        for landmark, visible in zip(coords.unbind(2), landmark_valid.unbind(2), strict=True):
            near_x = (xx - landmark[..., 0, None]).abs() <= 22
            near_y = (yy - landmark[..., 1, None]).abs() <= 22
            protected |= (near_x[..., None, :] & near_y[..., :, None] & visible[..., None, None])
        rgb = augment_paired_background(rgb, protected)
    targets = dict(wire=wire, reliability=take('reliability').float(),
                   tangent=take('tangent').float().div_(127.), landmarks=landmarks,
                   landmark_valid=landmark_valid, landmark_xy=coords + .5)
    if v6_native and not translate_native:
        # Draw each heatmap directly in its pixel-center convention.
        targets['native_landmarks'] = landmarks
        half_coords = .5 * (coords + .5) - .5
        dx = torch.arange(w // 2, device=device) - half_coords[..., 0, None]
        dy = torch.arange(h // 2, device=device) - half_coords[..., 1, None]
        targets['landmarks'] = torch.exp(-.5 * (dx[..., None, :].square() + dy[..., :, None].square()))
    if not v5_geometry:
        targets.update(disparity=cue, disparity_valid=disparity_valid)
    if native:
        targets.update(k=intrinsic, baseline_m=baseline, landmark_depth_m=camera_depth)
    if v5_geometry:
        wire_xyz = take('wire_truth')
        wire_optical = torch.einsum('beni,beij->benj', wire_xyz[:, None] - pose[:, :, None, :3, 3], pose[:, :, :3, :3])
        wire_pixels = torch.einsum('beij,benj->beni', intrinsic, wire_optical)
        targets['wire_geometry_xy'] = wire_pixels[..., :2] / wire_pixels[..., 2:3].clamp_min(.001) - .5
    if include_wire_disparity:
        cue = take('disparity').float()
        valid = (wire > 0.) & torch.isfinite(cue) & (cue > 0.)
        targets.update(disparity=torch.where(valid, cue, 0.), disparity_valid=valid)
    if translate_native:
        limit_x, limit_y = translate_native_limit
        offset = torch.stack((torch.randint(-limit_x, limit_x + 1, (len(rgb),), device=device),
                              torch.randint(-limit_y, limit_y + 1, (len(rgb),), device=device)), dim=1)
        return _pair_translation(rgb, targets, offset)
    return rgb, targets


def metric_landmark_loss(predicted, target, *, located_only=True):
    # Triangulate the calibrated landmark pair in the left camera frame.
    import torch
    from torch.nn.functional import smooth_l1_loss

    xy = predicted.float()
    truth = target['landmark_xy'].float()
    intrinsic = target['k'].float()
    fx = intrinsic[:, 0, 0, 0, None]
    fy = intrinsic[:, 0, 1, 1, None]
    cx, cy = intrinsic[:, :, 0, 2, None], intrinsic[:, :, 1, 2, None]
    fb = fx * target['baseline_m'].float()[:, None]
    true_z = target['landmark_depth_m'].float().clamp_min(.001)
    true_disparity = fb / true_z
    delta = xy - truth
    paired = target['landmark_valid'].all(dim=1)
    # Landmark classification must first locate the mode in both views.
    valid = paired & (delta.detach().abs().amax(dim=(1, 3)) <= 12.) if located_only else paired
    u = xy[..., 0] - cx
    v = xy[..., 1] - cy
    disparity = u[:, 0] - u[:, 1]
    # Direct disparity loss remains active outside the safe triangulation interval.
    z = fb / disparity.clamp(min=.5 * true_disparity, max=2. * true_disparity)
    relative = torch.stack((u[:, 0] * z / fx, v.mean(1) * z / fy, z), dim=-1)
    reference = torch.stack(((truth[:, 0, :, 0] - cx[:, 0]) * true_z / fx,
                             (truth[:, 0, :, 1] - cy[:, 0]) * true_z / fy, true_z), dim=-1)
    geometry = smooth_l1_loss(relative / .020, reference / .020, beta=.5, reduction='none').sum(-1)
    disparity_error = smooth_l1_loss(disparity, true_disparity, beta=.25, reduction='none')
    row_error = smooth_l1_loss(v[:, 0], v[:, 1], beta=.25, reduction='none')
    loss = .20 * geometry + .16 * disparity_error + .12 * row_error
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def metric_wire_depth_loss(disparity, target, *, calibrate_pixels=False):
    # Weight the same pixel error by its calibrated depth consequence on the rod.
    import torch
    from torch.nn.functional import smooth_l1_loss

    support = target['wire']
    truth = torch.where(support.bool(), target['disparity'], 1.).clamp_min(.01)
    fb = target['k'][:, :, 0, 0, None, None] * target['baseline_m'][:, None, None, None]
    estimate = disparity.float().clamp(min=.5 * truth, max=2. * truth)
    error = smooth_l1_loss(fb / estimate / .020, fb / truth / .020, beta=.5, reduction='none')
    if calibrate_pixels:
        # Preserve a gradient outside the stable inverse-depth interval.
        absolute = smooth_l1_loss(disparity.float(), truth, beta=.20, reduction='none')
        metres_per_pixel = (fb / truth.square()).clamp(.005, .08)
        error = error + 2. * absolute * (metres_per_pixel / .020)
    return (error * support).sum() / support.sum().clamp_min(1)


def native_wire_center_loss(prediction, targets):
    """Supervise the subpixel wire centroid on visible unambiguous native scan lines."""
    import torch
    from torch.nn.functional import smooth_l1_loss

    nodes = targets['wire_geometry_xy']

    def crossing_loss(logits, mask, trace):
        r, c = logits.shape[-2:]
        row = torch.arange(r, device=trace.device).view(1, 1, -1, 1)
        start, change = trace[..., :-1, :].unsqueeze(-3), trace.diff(dim=-2).unsqueeze(-3)
        dy = change[..., 1]
        t = (row - start[..., 1]) / torch.where(dy.abs() > .05, dy, 1.)
        crossing = (t >= 0.) & (t < 1.) & (dy.abs() > .05)
        x = (start[..., 0] + t * change[..., 0]).masked_fill(~crossing, 0.).sum(dim=-1)
        column = x.round().long()
        visible = mask.gather(-1, column.clamp(0, c - 1).unsqueeze(-1)).squeeze(-1) > .5
        valid = (crossing.sum(dim=-1) == 1) & visible & (x >= 3.) & (x <= c - 4)
        index = column.unsqueeze(-1) + torch.arange(-3, 4, device=trace.device)
        weights = logits.gather(-1, index.clamp(0, c - 1)).float().sigmoid()
        center = (weights * index).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-6)
        error = smooth_l1_loss(center, x, reduction='none', beta=.25)
        return (error * valid).sum() / valid.sum().clamp_min(1)

    logits, mask = prediction['wire'], targets['wire']
    return .5 * (crossing_loss(logits, mask, nodes)
                 + crossing_loss(logits.transpose(-2, -1), mask.transpose(-2, -1), nodes.flip(-1)))


def landmark_neighborhood_xy(logits, truth):
    # Train the subpixel objective on the labelled local mode, even when
    # another object currently owns the global peak.
    import torch

    height, width = logits.shape[-2:]
    peak = (truth - .5).round().to(torch.long)
    grid = torch.arange(-2, 3, device=logits.device)
    x = peak[..., 0, None, None] + grid
    y = peak[..., 1, None, None] + grid[:, None]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    index = (y.clamp(0, height - 1) * width + x.clamp(0, width - 1)).flatten(-2)
    scores = logits.flatten(-2).gather(-1, index).float()
    weights = scores.masked_fill(~valid.flatten(-2), -torch.inf).softmax(-1).unflatten(-1, (5, 5))
    return torch.stack(((weights * x).sum((-2, -1)), (weights * y).sum((-2, -1))), dim=-1) + .5


def _v6_validation_profiles(output, original, extension):
    """Load all independently captured black and background validation frames."""
    index = json.loads((extension / 'sources.json').read_text())
    expected = {'black_on_dark', 'unseen_background'}
    if set(index) != expected:
        raise ValueError('V6 validation requires independent black and background domains')
    audit = json.loads((output / 'dataset_integrity.json').read_text())
    forbidden = set()
    for run in audit['runs'].values():
        journal = Path(run['path']) / 'native/stereo_dataset/frames.jsonl'
        if sha(journal) != run['journal_sha256']:
            raise ValueError(f'could not verify native validation isolation against {journal}')
        forbidden.update(json.loads(line)['state_sha256'] for line in journal.read_text().splitlines())
    extension_sources = {}
    for profile, record in index.items():
        capture = Path(record['path']) / 'native/stereo_dataset'
        journal = capture / 'frames.jsonl'
        archive = extension / f'{profile}.npz'
        if (sha(capture / 'manifest.json') != record['manifest_sha256']
                or sha(journal) != record['journal_sha256']
                or sha(archive) != record['extension_arrays_sha256']):
            raise ValueError(f'validation capture or arrays changed: {profile}')
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        states = {row['state_sha256'] for row in rows}
        if (len(rows) != record['full_frames'] or record['selected_rows'] != list(range(len(rows)))
                or forbidden & states or any(row.get('state_sha256') is None for row in rows)):
            raise ValueError(f'validation extension is incomplete or overlaps a frozen trajectory: {profile}')
        forbidden.update(states)
        with np.load(archive, allow_pickle=False) as source:
            part = {key: source[key] for key in source.files}
        if len(part['rgb']) != len(rows) or part['rgb'].shape[-2:] != (360, 480):
            raise ValueError(f'invalid validation extension shape: {profile}')
        extension_sources[profile] = part

    profiles = {}
    for i, profile in enumerate(STAGES):
        ids = np.flatnonzero(original['appearance_id'] == i)
        if len(ids):
            profiles[profile] = [(original, ids)]
        else:
            profiles[profile] = []
        if profile in extension_sources:
            part = extension_sources[profile]
            profiles[profile].append((part, np.arange(len(part['rgb']))))
        if not profiles[profile]:
            raise ValueError(f'no independent validation images for {profile}')
    descriptor = dict(source_manifest_sha256=sha(output / 'dataset/manifest.json'),
                      extension_source_sha256=sha(extension / 'sources.json'),
                      profile_counts={key: sum(len(ids) for _, ids in groups) for key, groups in profiles.items()})
    return profiles, descriptor


def _hd_validation_profiles(output, original, *, studio=False):
    profiles = {name: [(original, np.flatnonzero(original['appearance_id'] == index))]
                for index, name in enumerate(STAGES)}
    counts = {name: len(groups[0][1]) for name, groups in profiles.items()}
    if studio:
        phase = original['studio_phase']
        for name, groups in tuple(profiles.items()):
            ids = groups[0][1]
            for code, label in ((1, 'wrap_arc'), (2, 'post_bore_tip')):
                pool = ids[phase[ids] == code]
                if len(pool):
                    profiles[f'{name}/{label}'] = [(original, pool)]
    if not all(counts.values()):
        raise ValueError('V8 validation requires all four native appearance profiles')
    validation = validate_manifest(output)['splits']['validation']
    scope = json.dumps(validation, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return profiles, dict(profile_counts=counts, extension_source_sha256=sha256(scope).hexdigest())


def _v6_landmark_geometry(xy, targets, *, validation=False, emphasize_occlusion=False, studio=False, v84=False):
    """Measure calibrated Euclidean and native-pixel disparity error on visible pairs."""
    import torch
    import torch.nn.functional as F

    xy = xy.float()
    truth = targets['landmark_xy'].float()
    known = targets['landmark_valid']
    intrinsics = targets['k'].float()
    fx, fy = intrinsics[:, 0, 0, 0, None], intrinsics[:, 0, 1, 1, None]
    u = xy[..., 0] - intrinsics[:, :, 0, 2, None]
    v = xy[..., 1] - intrinsics[:, :, 1, 2, None]
    true_u = truth[..., 0] - intrinsics[:, :, 0, 2, None]
    true_v = truth[..., 1] - intrinsics[:, :, 1, 2, None]
    fb = fx * targets['baseline_m'][:, None]
    true_z = targets['landmark_depth_m'].float().clamp_min(.001)
    true_disparity = fb / true_z
    disparity = u[:, 0] - u[:, 1]
    z = fb / disparity.clamp(min=.5 * true_disparity, max=2. * true_disparity)
    predicted = torch.stack((u[:, 0] * z / fx, v.mean(1) * z / fy, z), dim=-1)
    reference = torch.stack((true_u[:, 0] * true_z / fx, true_v[:, 0] * true_z / fy, true_z), dim=-1)
    distance = ((predicted - reference).square().sum(-1) + 1e-8).sqrt() - 1e-4
    pixels = F.smooth_l1_loss(xy, truth, reduction='none', beta=.30).sum(-1)
    paired = known.all(dim=1)
    disparity_loss = F.smooth_l1_loss(disparity, true_disparity, reduction='none', beta=.18)
    if validation:
        disparity_loss = (disparity - true_disparity).abs()
    row_loss = F.smooth_l1_loss(v[:, 0], v[:, 1], reduction='none', beta=.20)
    if emphasize_occlusion:
        landmark_weight = xy.new_tensor([1.50, 1.45, 1.30, 1.0, .85])
        known = known * landmark_weight
        paired = paired * landmark_weight
    localization = (pixels * known).sum() / known.sum().clamp_min(1)
    disparity_weight = xy.new_tensor([1.4 if v84 else 1., 1., 1.7, 1.7, 1.]) if studio else 1.
    spatial = .25 * distance / .020 + .30 * disparity_weight * disparity_loss + .12 * row_loss
    return .40 * localization + (spatial * paired).sum() / paired.sum().clamp_min(1)


def _studio_peg_false_peak(logits, targets):
    import torch
    from torch.nn import functional as F

    peg = logits[:, :, 1:3].flatten(-2)
    height, width = logits.shape[-2:]
    centers = targets['landmark_xy'][:, :, 1:3].round().long()
    offset = centers.new_tensor([-21, -14, -7, 0, 7, 14, 21])
    du, dv = torch.meshgrid(offset, offset, indexing='xy')
    radius_sq = du.square() + dv.square()
    ring = ((radius_sq >= 49) & (radius_sq <= 484)).flatten()
    x = centers[..., 0, None] + du.flatten()[ring]
    y = centers[..., 1, None] + dv.flatten()[ring]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    valid &= targets['landmark_valid'][:, :, 1:3, None]
    index = y.clamp(0, height-1) * width + x.clamp(0, width-1)
    distractor = peg.gather(-1, index).masked_fill(~valid, -100.).amax(-1)
    return F.softplus(distractor).mean()


def _v6_loss(model, prediction, targets, *, validation=False, studio=False, studio_phase=None, v84=False):
    import torch
    import torch.nn.functional as F
    from dh116.physics.stereo_dlo_net import stereo_dlo_loss

    inputs = {key: prediction[key].float()
              for key in ('wire', 'reliability', 'tangent', 'landmarks', 'landmark_xy')}
    base_targets = {key: value for key, value in targets.items() if key != 'disparity'}
    loss = stereo_dlo_loss(inputs, base_targets)
    hd_hard_examples = model.version == 9
    if 'disparity' in prediction and 'disparity' in targets:
        wire_targets = {**targets, 'wire': targets['disparity_valid']}
        depth_weight = .50 if v84 else .38 if hd_hard_examples else .25
        loss = loss + depth_weight * metric_wire_depth_loss(prediction['disparity'], wire_targets, calibrate_pixels=True)
    truth = targets['landmark_xy']
    coarse = inputs['landmark_xy'].detach()
    if not validation:
        # Use the measured coarse mode when local, and teach the refiner a
        # finite recovery neighborhood while global heatmaps are still learning.
        seed_limit = 6.0 if hd_hard_examples else 2.6
        jitter_limit = 4.0 if hd_hard_examples else 2.0
        on_target = ((coarse - truth).abs().amax(dim=(1, 3)) <= seed_limit)[:, None, :, None]
        jitter = (torch.rand_like(truth) * 2. - 1.) * jitter_limit
        nearby = torch.where(on_target, coarse, truth + jitter)
    else:
        nearby = coarse
    refined = model.refine_landmarks(prediction, nearby)
    logits = prediction['native_landmarks'].float()
    target = targets['native_landmarks'] * targets['landmark_valid'][..., None, None]
    positive = (F.softplus(-logits) * target).sum() / target.sum().clamp_min(1.)
    penalty = F.softplus(logits) * (1. - target)
    pixel_valid = targets.get('pixel_valid')
    if pixel_valid is None:
        negative = penalty.mean()
    else:
        support = pixel_valid[:, :, None].expand_as(penalty)
        negative = (penalty * support).sum() / support.sum().clamp_min(1)
    if validation:
        native_classification = .08 * (positive + negative)
    else:
        native_classification = .18 * (positive + negative)
    center_weight = .58 if hd_hard_examples else .45
    center_loss = native_wire_center_loss(inputs, targets)
    geometry = _v6_landmark_geometry(refined, targets, validation=validation,
                                     emphasize_occlusion=hd_hard_examples, studio=studio, v84=v84)
    if studio and not validation:
        geometry = geometry + .18 * _studio_peg_false_peak(logits, targets)
    if studio_phase == 'wrap_arc':
        return .40 * loss + 2. * center_loss
    if studio_phase == 'post_bore_tip':
        only_tip = targets['landmark_valid'].clone()
        only_tip[..., 1:] = False
        return _v6_landmark_geometry(refined, {**targets, 'landmark_valid': only_tip}, validation=True)
    return loss + native_classification + center_weight * center_loss + geometry


def _native_size(value):
    try:
        width, height = (int(dim) for dim in value.lower().split('x'))
    except ValueError:
        raise argparse.ArgumentTypeError('expected WIDTHxHEIGHT') from None
    if min(width, height) < 16 or width % 8 or height % 8:
        raise argparse.ArgumentTypeError('native dimensions must be multiples of eight')
    return width, height


def _transfer_v2_parameters(source, target):
    """Initialize V3 separable epipolar convolutions by per-channel rank-one factorization."""
    import torch

    result = {key: value for key, value in source.items() if key in target and value.shape == target[key].shape}
    folded = 0
    for level in ('quarter_stereo', 'eighth_stereo'):
        prefix = f'{level}.update.'
        for index, previous in enumerate((0, 3)):
            new = f'{prefix}{index}.'
            old_weight = f'{prefix}{previous}.weight'
            depthwise, pointwise = new+'0.weight', new+'1.weight'
            if old_weight not in source or depthwise not in target or pointwise not in target:
                continue
            dense = source[old_weight]
            outputs, inputs, height, width = dense.shape
            u, sigma, vh = torch.linalg.svd(dense.float().flatten(2).transpose(0, 1), full_matrices=False)
            scale = sigma[:, :1].sqrt()
            depth = (vh[:, 0] * scale).reshape(inputs, 1, height, width)
            point = (u[:, :, 0] * scale).T.reshape(outputs, inputs, 1, 1)
            proposed = {depthwise: depth, pointwise: point,
                        **{new+'2.'+part: source[f'{prefix}{previous + 1}.{part}'] for part in ('weight', 'bias')}}
            if any(target[key].shape != value.shape for key, value in proposed.items()):
                raise ValueError(f'V2-to-V3 factorization disagrees with {new} shapes')
            result.update(proposed)
            folded += 1
    return result, folded


def fit(args):
    import torch
    from dh116.physics.stereo_dlo_net import DLO_CHECKPOINT_SCHEMA, StereoDLOFixtureNet, stereo_dlo_loss

    ds_manifest = validate_manifest(args.output)
    native = ds_manifest['schema'] == NATIVE_SCHEMA
    version = args.model_version or (2 if native else 1)
    if native and version in (3, 4, 5, 6, 7, 8, 9):
        from dh116.physics.stereo_dlo_net import (
            DLO_CHECKPOINT_SCHEMA_V3, DLO_CHECKPOINT_SCHEMA_V4, DLO_CHECKPOINT_SCHEMA_V5,
            DLO_CHECKPOINT_SCHEMA_V6, DLO_CHECKPOINT_SCHEMA_V7, DLO_CHECKPOINT_SCHEMA_V8, DLO_CHECKPOINT_SCHEMA_V9,
        )
        model_schema = {3: DLO_CHECKPOINT_SCHEMA_V3, 4: DLO_CHECKPOINT_SCHEMA_V4,
                        5: DLO_CHECKPOINT_SCHEMA_V5, 6: DLO_CHECKPOINT_SCHEMA_V6, 7: DLO_CHECKPOINT_SCHEMA_V7, 8: DLO_CHECKPOINT_SCHEMA_V8, 9: DLO_CHECKPOINT_SCHEMA_V9}[version]
        if not ds_manifest.get('require_native_resolution'):
            raise ValueError('high-resolution training requires an auditable native-resolution dataset import')
    elif native and version == 2:
        from dh116.physics.stereo_dlo_net import DLO_CHECKPOINT_SCHEMA_V2
        model_schema = DLO_CHECKPOINT_SCHEMA_V2
    elif not native and version == 1:
        model_schema = DLO_CHECKPOINT_SCHEMA
    else:
        raise ValueError('native splits require V2–V8.1, and constructed splits require V1')
    shape = [ds_manifest['height'], ds_manifest['width']]
    train_data = load_split(args.output, 'train', manifest=ds_manifest)
    val_data = load_split(args.output, 'validation', manifest=ds_manifest)
    balanced = version in (4, 5, 6, 7, 8, 9)
    v5_geometry = version in (5, 6, 7, 8, 9)
    v6_native = version in (6, 7, 8, 9)
    v7 = version >= 7
    v84 = getattr(args, 'v84', False)
    studio = getattr(args, 'v83', False) or v84
    v82 = getattr(args, 'v82', False) or studio
    if studio and not ds_manifest.get('source_studio_sha256'):
        raise ValueError('V8.3 requires a sealed studio corpus')
    hd_hard_examples = (1., 1.16, 1., 1.23) if version == 9 and not v82 else None
    hd_wide = version in (8, 9)
    translation_limit = (56, 32) if hd_wide else (28, 18)
    validation_profiles = selection = None
    if hd_wide:
        if tuple(shape) != HD_NATIVE_SHAPE or ds_manifest.get('stereo_baseline_m') != HD_NATIVE_BASELINE_M:
            raise ValueError('V8 fit requires verified native 1280x720 RGB at the 0.16 m baseline')
        validation_profiles, selection = _hd_validation_profiles(args.output, val_data, studio=studio)
    elif v6_native:
        if shape != [360, 480] or args.validation_extension is None:
            raise ValueError('V6/V7 fit requires native 480x360 RGB and the independent validation extension')
        validation_profiles, selection = _v6_validation_profiles(args.output, val_data, args.validation_extension)
    appearance = train_data.get('appearance_id')
    if balanced and (appearance is None or np.unique(appearance).size != len(STAGES)):
        raise ValueError('balanced training requires all four native appearance profiles')
    run = []
    cuda = torch.device(args.device).type == 'cuda'
    torch.set_float32_matmul_precision('high')
    for use_epipolar in (False, True):
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        kind = 'stereo' if use_epipolar else 'single_view_heads'
        if args.mode is not None and args.mode != kind:
            continue
        model = StereoDLOFixtureNet(fuse_epipolar=use_epipolar, version=version).to(args.device)
        initialization = None
        if args.warm_checkpoints is not None:
            warm_path = args.warm_checkpoints / f'{kind}.pt'
            warm = torch.load(warm_path, weights_only=True, map_location='cpu')
            if warm['fuse_epipolar'] != use_epipolar:
                raise ValueError(f'incompatible warm checkpoint for {kind}')
            transferred, factorized = warm['model'], 0
            if version == 3 and args.allow_v2_transfer and warm['schema'] == 'dh116-stereo-dlo-fixture-v2':
                transferred, factorized = _transfer_v2_parameters(transferred, model.state_dict())
                if not transferred:
                    raise ValueError(f'no shape-compatible tensors to initialize {kind}')
                model.load_state_dict(transferred, strict=False)
            else:
                compatible = {model_schema}
                if version == 4:
                    compatible.add(DLO_CHECKPOINT_SCHEMA_V3)
                if v5_geometry and not hd_wide:
                    compatible.add(DLO_CHECKPOINT_SCHEMA_V4)
                if v6_native and not hd_wide:
                    compatible.add(DLO_CHECKPOINT_SCHEMA_V5)
                if version == 7:
                    compatible.add(DLO_CHECKPOINT_SCHEMA_V6)
                if warm['schema'] not in compatible:
                    raise ValueError(f'incompatible warm checkpoint for {kind}')
                if v6_native and warm['schema'] != model_schema:
                    loaded = model.load_state_dict(transferred, strict=False)
                    if loaded.unexpected_keys or any(not key.startswith('native_') for key in loaded.missing_keys):
                        raise ValueError(f'incompatible V{version} warm transfer: {loaded}')
                else:
                    model.load_state_dict(transferred, strict=True)
            initialization = dict(schema=warm['schema'], checkpoint_sha256=sha(warm_path),
                                  tensor_count=len(transferred),
                                  parameter_elements=sum(value.numel() for value in transferred.values()),
                                  factorized_epipolar_layers=factorized, current_dataset_only=True)
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=8e-5)
        if studio:
            adaptation_epochs = min(3, args.epochs-1)
            def rate(epoch):
                if epoch < adaptation_epochs:
                    return 1.
                phase = (epoch-adaptation_epochs) / max(1, args.epochs-adaptation_epochs)
                return .10 + .90 * .5 * (1. + math.cos(math.pi * phase))
            schedule = torch.optim.lr_scheduler.LambdaLR(optim, rate)
        else:
            adaptation_epochs = 0
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs, eta_min=args.lr / 12.)
        dense_wire = v7 and use_epipolar
        batch_data = train_data
        if args.cache_train_on_device:
            if not v7 or not cuda:
                raise ValueError('device input cache is available only for V7 or V8 CUDA fit')
            keys = ('rgb', 'wire', 'reliability', 'tangent', 'landmarks', 'landmark_valid', 'poses', 'k',
                    'calibration_baseline_m', 'landmark_depth_m', 'fixture_truth', 'wire_truth')
            if dense_wire:
                keys += ('disparity',)
            batch_data = {key: torch.from_numpy(np.array(train_data[key], copy=True)).to(args.device) for key in keys}
        best = float('inf')
        checkpoint = args.output / f'{kind}.pt'
        begin = perf_counter()
        for epoch in range(args.epochs):
            model.train()
            order = (balanced_appearance_order(appearance, rng, multipliers=hd_hard_examples)
                     if balanced else rng.permutation(len(train_data['rgb'])))
            accumulation = args.batch * getattr(args, 'accumulation_steps', 1)
            optim.zero_grad(set_to_none=True)
            for j in range(0, len(order), args.batch):
                rgb, targets = tensor_batch(batch_data, order[j:j + args.batch], args.device,
                                            fixture_disparity=args.fixture_disparity or native,
                                            native=native, augment=native, strong_appearance=balanced,
                                            v5_geometry=v5_geometry, v6_native=v6_native,
                                            translate_native=v7, translate_native_limit=translation_limit,
                                             include_wire_disparity=dense_wire, background_clutter=v82)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cuda and native and args.amp):
                    prediction = model(rgb)
                if v6_native:
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cuda and args.amp):
                        loss = _v6_loss(model, prediction, targets, studio=studio, v84=v84)
                else:
                    loss = stereo_dlo_loss({key: value.float() for key, value in prediction.items()}, targets)
                    if isinstance(loss, dict):
                        loss = loss['total']
                if version in (3, 4, 5):
                    loss = loss + metric_landmark_loss(prediction['landmark_xy'], targets)
                    if not v5_geometry:
                        loss = loss + .08 * metric_wire_depth_loss(prediction['disparity'], targets,
                                                                   calibrate_pixels=balanced)
                    if v5_geometry:
                        loss = loss + .35 * native_wire_center_loss(prediction, targets)
                    if balanced:
                        local_xy = landmark_neighborhood_xy(prediction['landmarks'], targets['landmark_xy'])
                        loss = loss + .35 * metric_landmark_loss(local_xy, targets, located_only=False)
                elif native and not v6_native:
                    delta = prediction['landmark_xy'] - targets['landmark_xy']
                    usable = targets['landmark_valid'].all(1) & (delta.detach().abs().amax(dim=(1, 3)) <= 5.)
                    epipolar_error = delta[:, 0] - delta[:, 1]
                    paired = torch.nn.functional.smooth_l1_loss(
                        epipolar_error, torch.zeros_like(epipolar_error), reduction='none', beta=.25).sum(-1)
                    loss = loss + .15 * (paired * usable).sum() / usable.sum().clamp_min(1)
                group_start = j - j % accumulation
                group_length = min(accumulation, len(order) - group_start)
                (loss * (len(rgb) / group_length)).backward()
                if min(j + args.batch, len(order)) == group_start + group_length:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    optim.step()
                    optim.zero_grad(set_to_none=True)
            schedule.step()
            model.eval()
            if v6_native:
                validation_scores = []
                with torch.inference_mode():
                    for name, groups in validation_profiles.items():
                        sums = []
                        for corpus, indices in groups:
                            for k in range(0, len(indices), args.batch):
                                rgb, targets = tensor_batch(corpus, indices[k:k + args.batch], args.device,
                                                            native=True, v5_geometry=True, v6_native=True,
                                                            include_wire_disparity=dense_wire)
                                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cuda and args.amp):
                                    score = _v6_loss(model, model(rgb), targets, validation=True, studio=studio,
                                                     studio_phase=name.split('/')[-1] if '/' in name else None, v84=v84)
                                sums.append((float(score), len(rgb)))
                        values, weights = zip(*sums, strict=True)
                        validation_scores.append(float(np.average(values, weights=weights)))
            else:
                validation_groups = [np.arange(len(val_data['rgb']))]
                if balanced:
                    val_appearance = val_data['appearance_id']
                    validation_groups = [np.flatnonzero(val_appearance == profile)
                                         for profile in np.unique(val_appearance)]
                validation_scores = []
                with torch.inference_mode():
                    for indices in validation_groups:
                        sums = []
                        for k in range(0, len(indices), args.batch):
                            rgb, targets = tensor_batch(val_data, indices[k:k + args.batch],
                                                        args.device, fixture_disparity=args.fixture_disparity or native,
                                                        native=native, v5_geometry=v5_geometry)
                            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cuda and native and args.amp):
                                pred = model(rgb)
                            pred = {key: value.float() for key, value in pred.items()}
                            loss_val = stereo_dlo_loss(pred, targets)
                            score = loss_val['total'] if isinstance(loss_val, dict) else loss_val
                            if version in (3, 4):
                                # Validation scores the same visible targets every epoch,
                                # even when a checkpoint has not localized both modes.
                                score = (score + metric_landmark_loss(pred['landmark_xy'], targets, located_only=False)
                                         + .08 * metric_wire_depth_loss(pred['disparity'], targets,
                                                                        calibrate_pixels=balanced))
                            if native:
                                # Validate metric disparity as well as calibrated 2D localization. A <1 px
                                # error can dominate 3D at the native baseline, especially on fixtures.
                                xy, valid = targets['landmark_xy'], targets['landmark_valid'].all(dim=1)
                                disparity = xy[:, 0, :, 0] - xy[:, 1, :, 0]
                                measured = pred['landmark_xy'][:, 0, :, 0] - pred['landmark_xy'][:, 1, :, 0]
                                score = score + .10 * ((measured - disparity).abs() * valid).sum() / valid.sum().clamp_min(1)
                            sums.append((float(score), len(rgb)))
                        values, weights = zip(*sums, strict=True)
                        validation_scores.append(float(np.average(values, weights=weights if balanced else None)))
            score = float(np.mean(validation_scores))
            print(kind, epoch + 1, score, round(perf_counter() - begin, 3),
                  *(validation_scores if v6_native else ()), flush=True)
            if not math.isfinite(score):
                raise ValueError('nonfinite validation loss')
            if studio and epoch + 1 <= adaptation_epochs:
                continue
            if score < best or args.keep_validation_candidates:
                metadata = dict(schema=model_schema, fuse_epipolar=use_epipolar, model=model.state_dict(),
                                input_shape=shape, dataset_sha256=sha(args.output / 'dataset/manifest.json'),
                                initialization=initialization)
                if native:
                    metadata.update(input_height=shape[0], input_width=shape[1],
                                    fit_scope_sha256=_native_fit_scope(ds_manifest),
                                    source_calibration_sha256=ds_manifest.get('source_calibration_sha256', []))
                if version in (3, 4, 5, 6, 7, 8, 9):
                    metadata.update(inference_amp='bfloat16', best_epoch=epoch + 1,
                                    checkpoint_selection=('appearance-macro paired-visible metric validation' if balanced
                                                          else 'fixed paired-visible metric validation'))
                if balanced:
                    metadata.update(training_recipe=('balanced-native-mask-bore-center-v5' if v5_geometry else
                                                     'balanced-native-appearance-pixel-calibration-v4'),
                                    source_appearance_counts=ds_manifest['splits']['train']['appearance_frames'],
                                    training_epoch_exposures=len(order))
                if v6_native:
                    metadata.update(training_recipe=(
                                        'balanced-background-hd-wide-calibrated-v8.2' if v82 else
                                         'hard-appearance-hd-wide-calibrated-v8.1' if version == 9 else
                                        'balanced-native-hd-wide-calibrated-v8' if hd_wide else
                                        'balanced-native-calibrated-translation-and-metric-v7' if v7
                                        else 'balanced-native-wire-and-paired-landmark-v6'),
                                    validation_profiles=selection['profile_counts'],
                                    selection_validation_scope_sha256=selection['extension_source_sha256'],
                                    training_epochs_planned=args.epochs)
                if hd_hard_examples is not None:
                    metadata['appearance_exposure_multipliers'] = dict(zip(STAGES, hd_hard_examples, strict=True))
                if v82:
                    metadata.update(appearance_exposure_multipliers=dict.fromkeys(STAGES, 1.),
                                    paired_background_clutter=True)
                if studio:
                    metadata.update(training_recipe='candidate-c-studio-v8.4' if v84 else 'candidate-c-studio-v8.3',
                                    source_studio_sha256=ds_manifest['source_studio_sha256'],
                                    checkpoint_selection='appearance macro with wrap-arc and post-bore-tip strata',
                                    adaptation_epochs=adaptation_epochs)
                if v7:
                    metadata.update(native_translation_xy_px=list(translation_limit), dense_wire_metric_supervised=dense_wire,
                                    training_device_cache=args.cache_train_on_device)
                if args.keep_validation_candidates:
                    candidates = args.output / 'validation-candidates'
                    candidates.mkdir(exist_ok=True)
                    torch.save(metadata, candidates / f'{kind}-{epoch + 1:02d}.pt')
                if score < best:
                    best = score
                    torch.save(metadata, checkpoint)
        run.append(dict(mode=kind, validation_loss=best, checkpoint=checkpoint.name,
                        checkpoint_sha256=sha(checkpoint), elapsed_s=perf_counter() - begin,
                        train_frames=len(train_data['rgb']),
                        validation_frames=(sum(selection['profile_counts'].values()) if v6_native else len(val_data['rgb'])),
                        initialization=initialization,
                        **(dict(validation_profiles=selection, epochs_completed=args.epochs,
                                cosine_schedule=dict(initial_lr=args.lr, final_lr=args.lr / 12.)) if v6_native else {})))
    receipt = args.output / ('fit.json' if args.mode is None else f'fit-{args.mode}.json')
    receipt.write_text(json.dumps(run, indent=2) + '\n')


def _metric(points_m, truth, *, return_projection=False):
    if points_m is None:
        return None
    segment = np.diff(truth, axis=0)
    length2 = np.maximum((segment * segment).sum(axis=-1), 1e-12)
    delta = points_m[:, None] - truth[None, :-1]
    along = np.clip((delta * segment).sum(-1) / length2, 0., 1.)
    distance = np.linalg.norm(delta - along[..., None] * segment, axis=-1)
    error = float(1000 * distance.min(-1).mean())
    if not return_projection:
        return error
    nearest = distance.argmin(axis=1)
    projection = truth[nearest] + along[np.arange(len(points_m)), nearest, None] * segment[nearest]
    return error, projection


def _percentiles(values):
    return dict(p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                samples=len(values)) if values else dict(p50=None, p95=None, samples=0)


def _record_error(row, observation, truth, points):
    wire, peg = observation.wire, observation.peg
    bore = observation.bores[0] if observation.bores else None
    v7_metrics = 'tip_depth_damped' in row
    projection = None
    if wire.valid:
        centerline = _metric(wire.points_m, truth, return_projection=v7_metrics)
        if v7_metrics:
            centerline, projection = centerline
        row['centerline'].append(centerline)
        row['visible_length_m'].append(wire.visible_length_m)
    if wire.tip_valid:
        row['tip'].append(float(1000 * np.linalg.norm(wire.tip_m - truth[-1])))
        if v7_metrics:
            row['tip_depth_damped'] += int(wire.tip_source == 'measured_depth_damped')
    if peg is not None and peg.valid:
        row['peg'].append(float(1000 * np.linalg.norm(peg.center_m - points[:2].mean(axis=0))))
        row['peg_length'].append(float(1000 * abs(peg.length_m - np.linalg.norm(points[1] - points[0]))))
        if v7_metrics:
            locked = peg.reason == 'locked_markerless_v7' and peg.temporal_samples >= 5
        else:
            v6_lock = peg.reason == 'locked_markerless_v6' and peg.temporal_samples >= 5
            locked = v6_lock or peg.temporal_samples >= 7
        row['peg_locked'] += int(locked)
    if wire.valid and wire.tip_valid and peg is not None and peg.valid and bore is not None and bore.valid:
        row['fully_observed'] += 1
    if bore is not None and bore.valid:
        row['bore'].append(float(1000 * np.linalg.norm(bore.center_m - points[2:].mean(axis=0))))
        if bore.axial_thickness_m is not None:
            row['bore_thickness'].append(float(
                1000 * abs(bore.axial_thickness_m - np.linalg.norm(points[3] - points[2]))))
        center_lock = (getattr(bore, 'axis_source', None) == 'fixture_orientation_prior'
                       and bore.validation in ('locked', 'confirmed', 'occluded')
                       and bore.temporal_samples > 0)
        if v7_metrics:
            locked = (bore.temporal_samples >= 5
                      and bore.validation in ('locked', 'confirmed', 'occluded', 'conflict'))
        else:
            locked = center_lock or bore.temporal_samples >= 7
        row['bore_locked'] += int(locked)
    return projection


def _record_ray_decomposition(rows, observation, wire_truth, fixture_truth, camera_origin, projection=None):
    """Evaluation-only error parallel and perpendicular to the true left RGB ray."""
    peg = observation.peg
    bore = observation.bores[0] if observation.bores else None
    estimates = (
        ('centerline', observation.wire.points_m if projection is not None else None, projection),
        ('tip', observation.wire.tip_m if observation.wire.tip_valid else None, wire_truth[-1]),
        ('peg', peg.center_m if peg is not None and peg.valid else None, fixture_truth[:2].mean(0)),
        ('bore', bore.center_m if bore is not None and bore.valid else None, fixture_truth[2:].mean(0)),
    )
    for name, estimate, truth in estimates:
        if estimate is not None and name in rows:
            true_points = np.atleast_2d(truth)
            ray = true_points - camera_origin
            length = np.linalg.norm(ray, axis=1)
            valid = length > 1.e-9
            if np.any(valid):
                direction = ray[valid] / length[valid, None]
                error = (np.atleast_2d(estimate)[valid] - true_points[valid]) * 1000.
                depth = np.einsum('ij,ij->i', error, direction)
                transverse = np.linalg.norm(error - depth[:, None] * direction, axis=1)
                rows[name].append((float(depth.mean()), float(np.abs(depth).mean()), float(transverse.mean())))


def _ray_decomposition(rows):
    result = {}
    for name, estimates in rows.items():
        if estimates:
            depth, absolute, transverse = np.array(estimates, dtype=float).T
            result[name] = dict(signed_mean_mm=float(depth.mean()), absolute_mae_mm=float(absolute.mean()),
                                transverse_mae_mm=float(transverse.mean()), valid_frames=len(depth))
        else:
            result[name] = dict(signed_mean_mm=None, absolute_mae_mm=None, transverse_mae_mm=None, valid_frames=0)
    return result


def _empty_metrics(*, v7_native=False):
    row = dict(centerline=[], tip=[], peg=[], bore=[], visible_length_m=[],
               peg_length=[], bore_thickness=[], peg_locked=0, bore_locked=0, fully_observed=0)
    if v7_native:
        row['tip_depth_damped'] = 0
    return row


def _means(metrics, frames):
    row = {}
    for key, values in metrics.items():
        if isinstance(values, list):
            suffix = '' if key == 'visible_length_m' else '_mae_mm'
            row[key + suffix] = float(np.mean(values)) if values else None
            row[key + '_valid_frames'] = len(values)
            if key in ('centerline', 'tip', 'peg', 'bore'):
                row[key + '_within_5mm_frames'] = sum(error <= 5. for error in values)
                row[key + '_within_10mm_frames'] = sum(error <= 10. for error in values)
                if key == 'centerline':
                    row[key + '_within_8mm_frames'] = sum(error <= 8. for error in values)
        else:
            row[key + '_frames'] = values
    row['frames'] = frames
    row['fully_observed_rate'] = metrics['fully_observed'] / frames if frames else None
    return row


def _benchmark_cpu_settings(torch):
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    return dict(affinity=affinity, torch_intraop_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(), opencv_threads=cv2.getNumThreads(),
                numeric_thread_env={key: os.environ.get(key) for key in (
                    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS')})


def _gpu_processes():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not device.startswith('GPU-') or ',' in device:
        return []
    query = subprocess.run(['nvidia-smi', '-i', device, '--query-compute-apps=pid,used_gpu_memory',
                            '--format=csv,noheader,nounits'], text=True, capture_output=True, check=False)
    return query.stdout.strip().splitlines() if query.returncode == 0 else []



def _read_r36_lane_zero_trace(path):
    # Load only actuation/proprio/tactile. Wire positions and velocities
    # are labels outside this API.
    fields = (
        'time_s', 'applied_action_24d', 'wrist_poses_wxyz', 'measured_load_fields', 'measured_loads_n',
        'right_pad_sites_m', 'right_mesh_names', 'right_mesh_poses_wxyz',
        'right_active_joint_measured_rad', 'left_active_joint_measured_rad',
    )
    with np.load(path, allow_pickle=False) as source:
        trace = {field: source[field] for field in fields}
    total = len(trace['time_s'])
    sizes = dict(applied_action_24d=(total, 24), wrist_poses_wxyz=(total, 2, 7),
                 measured_loads_n=(total, 8), right_pad_sites_m=(total, 3, 3),
                 right_mesh_poses_wxyz=(total, len(trace['right_mesh_names']), 7),
                 right_active_joint_measured_rad=(total, 6), left_active_joint_measured_rad=(total, 6))
    if total < 2 or not np.allclose(trace['time_s'], np.arange(total) / 60., atol=6.e-6, rtol=0.):
        raise ValueError(f'archived wrist and action data lack a contiguous 60 Hz clock: {path}')
    if any(trace[key].shape != size or not np.isfinite(trace[key]).all() for key, size in sizes.items()):
        raise ValueError(f'archived telemetry shape or finite value mismatch: {path}')
    if not np.allclose(np.linalg.norm(trace['wrist_poses_wxyz'][..., 3:], axis=-1), 1.0, atol=.002, rtol=0.):
        raise ValueError(f'archived wrists do not carry normalized WXYZ rotations: {path}')

    pad_labels = ('finger14_link', 'finger23_link', 'finger33_link', 'finger43_link', 'finger53_link', 'base_link')
    order = [trace['right_mesh_names'].tolist().index('right.' + name) for name in pad_labels]
    right = trace['right_mesh_poses_wxyz'][:, order]
    pads = np.zeros((total, 2, 6, 7), dtype=np.float32)
    pads[:, 0, 5] = trace['wrist_poses_wxyz'][:, 0]
    pads[:, 1] = right
    centers = pads[..., :3].copy()
    centers[:, 1, :2] = trace['right_pad_sites_m'][:, :2]
    measured_labels = trace['measured_load_fields'].tolist()

    forces = np.zeros((total, 2, 5), dtype=np.float32)
    palms = np.zeros((total, 2), dtype=np.float32)
    forces[:, 1, 0] = trace['measured_loads_n'][:, measured_labels.index('right_thumb_n')]
    forces[:, 1, 1] = trace['measured_loads_n'][:, measured_labels.index('right_index_n')]
    palms[:, 0] = trace['measured_loads_n'][:, measured_labels.index('left_palm_n')]

    return dict(total_ticks=total, applied_action_24d=trace['applied_action_24d'],
                wrist=trace['wrist_poses_wxyz'],
                active_q=np.stack((trace['left_active_joint_measured_rad'], trace['right_active_joint_measured_rad']), 1),
                pad_poses=pads, pad_contact_xyz=centers, per_finger_n=forces, palm_n=palms)


def _r36_telemetry_transition(archive, tick):
    """Return inputs measured at tick and the action executed from tick to tick+1."""
    from scipy.spatial.transform import Rotation

    if not 0 <= tick < archive['total_ticks'] - 1:
        raise IndexError('a transition requires a measured source and a following tick')
    wrist = archive['wrist'][tick]
    angular_velocity = np.zeros((2, 3), dtype=np.float32)
    if tick > 0:
        order = [4, 5, 6, 3]
        now = Rotation.from_quat(wrist[:, order])
        prior = Rotation.from_quat(archive['wrist'][tick - 1][:, order])
        angular_velocity[:] = (now * prior.inv()).as_rotvec() * 60.
    proprioception = {key: archive[key][tick].copy() for key in (
        'active_q', 'pad_poses', 'pad_contact_xyz', 'per_finger_n', 'palm_n'
    )}
    proprioception.update(wrist_pos=wrist[:, :3].copy(), wrist_rot=wrist[:, 3:].copy(),
                          wrist_angular_vel=angular_velocity, contact_normal=np.zeros((2, 6, 3), dtype=np.float32))
    return archive['applied_action_24d'][tick].copy(), proprioception


def _r36_replay_telemetry(output, manifest, retained):
    """Bind the lane-zero applied actions and measurements to exact held-out RGB windows."""
    by_scene, scene_ids, evidence, coverage = {}, {}, {}, {}
    routing = 'src/dh116/rl/routing.py'
    lifecycle = 'src/dh116/env/lifecycle.py'
    # These archived implementations prove that lane zero originates at
    # world zero, and the window-n camera capture precedes action n.
    source_bindings = {
        routing: '52de5d413a9a54b0792d84412c9a7ca33d0e333e33f5b260586d5904033a301c',
        lifecycle: '1860cd9643d18a7479eb6e6e13776766a30f9a48a995c0a771d5952e23d5d81f',
    }
    for split, entry in manifest['splits'].items():
        rows = []
        for capture in entry['native_captures']:
            run = Path(capture['path'])
            directory = run / 'native/stereo_dataset'
            journal = directory / 'frames.jsonl'
            digest = sha(journal)
            if digest != capture['journal_sha256']:
                raise ValueError(f'camera journal hash mismatch: {run}')
            scope = [json.loads(line) for line in journal.read_text().splitlines()]
            for row in scope:
                key = _native_trajectory_key(row, capture['metadata'], run)
                scene = scene_ids.setdefault(key, len(scene_ids) + 1)
                rows.append((scene, row['window']))
            if split not in STAGES:
                continue
            attempt_path, native_path = run / 'attempt.json', run / 'native/result.json'
            freeze_path = run / 'native/source_freeze_audit.json'
            attempt_hash, native_hash, freeze_hash = sha(attempt_path), sha(native_path), sha(freeze_path)
            attempt, native, freeze = (json.loads(path.read_text()) for path in (attempt_path, native_path, freeze_path))
            camera_manifest = directory / 'manifest.json'
            camera_hash = sha(camera_manifest)
            camera = json.loads(camera_manifest.read_text())
            if (camera_hash != capture['manifest_sha256'] or camera['frames_sha256'] != digest
                    or camera['source_attempt_sha256'] != attempt_hash
                    or freeze.get('admissible') is not True or freeze['attempt_sha256'] != attempt_hash
                    or attempt['trials'] != 1 or attempt['num_envs'] != 2 or attempt['nodes'] != 81
                    or any(attempt['source_sha256'].get(k) != v or freeze['source_sha256'].get(k) != v
                           for k, v in source_bindings.items())):
                raise ValueError(f'camera and telemetry archives do not share the certified native clock: {run}')
            trace_path = run / 'trajectory_lane0.npz'
            trace_hash = sha(trace_path)
            if native['acquisition']['trajectory_lane0_sha256'] != trace_hash:
                raise ValueError(f'native action-trace hash mismatch: {run}')
            archive = _read_r36_lane_zero_trace(trace_path)
            for row in scope:
                tick = row['window']
                if (row['trial'] != 0 or row['lane'] not in (0, 1) or tick < 0
                        or tick >= archive['total_ticks'] or row['sdk_step'] != 2 + 8 * tick
                        or not math.isclose(row['physical_time_s'], tick / 60., abs_tol=8.e-6)):
                    raise ValueError(f'native camera SDK tick mismatch: {run}, row: {row["file"]}')
                if row['lane'] == 0:
                    key = _native_trajectory_key(row, capture['metadata'], run)
                    by_scene[(split, scene_ids[key])] = archive
            evidence[str(run)] = dict(trajectory_sha256=trace_hash, native_result_sha256=native_hash,
                                      attempt_sha256=attempt_hash, source_freeze_sha256=freeze_hash,
                                      camera_manifest_sha256=camera_hash, frame_journal_sha256=digest,
                                      controls=archive['total_ticks'])
        if split not in STAGES:
            continue
        rows.sort()
        folder = output / 'dataset' / split
        actual_scene = np.load(folder / 'scene_id.npy', allow_pickle=False)
        actual_ticks = np.load(folder / 'frame.npy', allow_pickle=False)
        if (not np.array_equal(actual_scene, [row[0] for row in rows])
                or not np.array_equal(actual_ticks, [row[1] for row in rows])):
            raise ValueError(f'telemetry order does not match the sealed dataset order: {split}')
        usable = sum((split, rows[index][0]) in by_scene for index in retained[split])
        coverage[split] = dict(frames=len(retained[split]), recorded_lane0=usable,
                               unavailable_other_lanes=len(retained[split]) - usable)

    return by_scene, dict(
        source_bindings=source_bindings, recordings=evidence, frames=coverage, rate_hz=60,
        clock='RGB window n is observed before its action; predict window n from executed actions [m, n)',
        measured_tactile={'left': ['palm'], 'right': ['thumb', 'index']},
        measured_tactile_mask=[[False] * 5 + [True], [True, True, False, False, False, False]],
        measured_pad_pose_mask=[[False] * 5 + [True], [True] * 6],
        unobserved='missing force/normal zero fill and missing left digits absent via zero quaternion; no label read',
    )


def _exact_state_holdout_scope(output, manifest, audit):
    """Rebuild hashed capture ordering and exclude exactly the source-bound train/val repeats."""
    receipt = json.loads(audit.read_text())
    declared = receipt['strict_state_disjoint_scope']['excluded_test_rows']
    frames_by_split, scene_ids = {}, {}
    for split, entry in manifest['splits'].items():
        scope = []
        for capture in entry['native_captures']:
            run = Path(capture['path'])
            journal = run / 'native/stereo_dataset/frames.jsonl'
            if sha(journal) != capture['journal_sha256']:
                raise ValueError(f'native capture order cannot be verified: {journal}')
            for line in journal.read_text().splitlines():
                row = json.loads(line)
                if (capture['metadata'].get('schema') == 'dh116-isaac-routing-stereo-replay-v1'
                        and row.get('sample_kind') == 'long_overhang_pose_replay' and row['stage'] != 'thread_send'):
                    continue
                key = _native_trajectory_key(row, capture['metadata'], run)
                scene_id = scene_ids.setdefault(key, len(scene_ids) + 1)
                scope.append((scene_id, int(row.get('window', row.get('frame', 0))), run.name, row))
        scope.sort(key=lambda item: (item[0], item[1]))
        folder = output / 'dataset' / split
        actual_ids = np.load(folder / 'scene_id.npy', allow_pickle=False)
        actual_frames = np.load(folder / 'frame.npy', allow_pickle=False)
        if not (np.array_equal(actual_ids, [item[0] for item in scope])
                and np.array_equal(actual_frames, [item[1] for item in scope])):
            raise ValueError(f'capture-to-dataset order unverifiable: {split}')
        frames_by_split[split] = scope
    fitted_states = {item[3]['state_sha256'] for split in ('train', 'validation') for item in frames_by_split[split]}
    applied, retained = [], {}
    for split in STAGES:
        retained[split] = []
        for index, (_, window, run, row) in enumerate(frames_by_split[split]):
            if row['state_sha256'] in fitted_states:
                applied.append(dict(run=run, file=row['file'], state_sha256=row['state_sha256'],
                                    stage=row['stage'], window=window, lane=row['lane']))
            else:
                retained[split].append(index)
    if sorted(applied, key=lambda row: (row['run'], row['file'])) != sorted(
            declared, key=lambda row: (row['run'], row['file'])):
        raise ValueError('heldout state overlap disagrees with bound native capture audit')
    return retained, dict(audit_sha256=sha(audit), excluded_rows=applied,
                          raw_frames={split: len(frames_by_split[split]) for split in STAGES},
                          evaluated_frames={split: len(retained[split]) for split in STAGES})


def _deployed_forward(model, views):
    if model.version not in (3, 4, 5, 6, 7, 8, 9):
        return model(views)
    import torch

    with torch.autocast(device_type=views.device.type, dtype=torch.bfloat16, enabled=views.is_cuda):
        return model.forward_half(views, with_landmark_coordinates=(model.version not in (5, 6, 7, 8, 9)))


def _verified_artifact(reference):
    path = Path(reference['path'])
    if sha(path) != reference['sha256']:
        raise ValueError(f'archive digest changed: {path}')
    return path


def _r36_frozen_predictor(registry, device):
    from dh116.physics.routing_perception import CosseratBeliefPredictor

    release = json.loads(_verified_artifact(registry['routing_release_r31']['core_innovations']).read_text())
    ref = release['innovation_1']['reference']
    evidence = json.loads(_verified_artifact(ref).read_text())
    row, = (row for row in evidence['architecture_comparison']['rows']
            if row['method'] == 'v2_full_R19_same_R18_data')
    tip = row['clean_tip_mae_mm'][0]
    metrics_ref = row['checkpoint']['source']
    metrics = _verified_artifact(metrics_ref)
    if _verified_artifact(tip['source']) != metrics:
        raise ValueError('frozen checkpoint and H1 metric have different provenance')
    result = json.loads(metrics.read_text())['variants']['full']
    if result['test']['geometry']['H1']['tip_mae_mm'] != tip['value']:
        raise ValueError('registered H1 metric differs from the archived result')
    checkpoint_ref = dict(path=str(metrics.with_name('full.pt')), sha256=row['checkpoint']['value'])
    checkpoint = _verified_artifact(checkpoint_ref)
    if result['checkpoint_sha256'] != checkpoint_ref['sha256']:
        raise ValueError('registered and archived Cosserat-FGN checkpoints disagree')
    material_path = Path('configs/tasks/routing.json')
    rod = json.loads(material_path.read_text())['nominal_wire']
    radius, ei, density = rod['radius_m'], rod['bend_stiffness_n_m2'], rod['linear_density_kg_m']
    length = rod['length_m']
    material = np.array([radius, (ei / (9.81 * density)) ** (1. / 3.), ei, 0., density], dtype=np.float32)
    predictor = CosseratBeliefPredictor.from_checkpoint(checkpoint, np.linspace(0., length, 81), device=device)
    return predictor, material, dict(checkpoint=checkpoint_ref, metric_source=ref, history_h1_tip_mae_mm=tip['value'],
                                     nominal_material_config=dict(path=str(material_path), sha256=sha(material_path)))


def _r36_visual_fixtures(observation):
    fixtures = np.zeros((6, 13), dtype=np.float32)
    fixtures[:, 6] = -1.
    fixtures[0, 2] = .300
    fixtures[0, 5:7] = (1., 0.)
    peg = observation.peg
    if peg is not None and peg.valid:
        fixtures[1] = (*peg.center_m, *peg.axis_xyz, 1., 1., 0., .016, .5 * peg.length_m, 0., 0.)
    bore = observation.bores[0] if observation.bores else None
    if bore is not None and bore.valid:
        axis = (0., 1., 0.) if bore.axis_xyz is None else bore.axis_xyz
        fixtures[4] = (*bore.center_m, *axis, 2., 0., .008, .020,
                       .5 * (bore.axial_thickness_m or .004), 0., 0.)
    return fixtures


class _R36BeliefReplay:
    def __init__(self, predictor, material, telemetry, transition_type):
        self.predictor = predictor
        self.material = material
        self.telemetry = telemetry
        self.transition_type = transition_type
        self.trackers = {}
        self.initialization_ticks = {}
        self.fixtures = {}
        self.frame_ms, self.step_ms, self.final_step_ms, self.serial_ms = [], [], [], []
        self.eligible_frames = 0

    def forecast(self, estimate, transition):
        start = perf_counter()
        result = self.predictor(estimate, transition)
        self.step_ms.append(1000 * (perf_counter() - start))
        return result

    def update(self, domain, scene_id, tick, observation, *, observation_ms=None):
        from dh116.physics.routing_perception import RoutingWireBeliefFilter

        key = (domain, scene_id)
        archive = self.telemetry.get(key)
        if archive is None:
            return None
        self.eligible_frames += 1
        start = perf_counter()
        if key not in self.trackers:
            self.trackers[key] = RoutingWireBeliefFilter(
                self.forecast, wire_length_m=float(self.predictor.material_s[-1]), node_count=81,
                workspace_bounds_m=((.15, -.78, .24), (.96, .80, 1.05)))
        tracker = self.trackers[key]
        transitions = []
        if tracker.belief is not None:
            for previous in range(tracker.belief.tick, tick):
                action, proprio = _r36_telemetry_transition(archive, previous)
                proprio.update(fixtures=self.fixtures[key], material=self.material)
                transitions.append(self.transition_type(previous + 1, action, proprio))
        update_start = perf_counter()
        step_count = len(self.step_ms)
        posterior = tracker.update(observation.wire, tick=tick, transitions=tuple(transitions))
        if posterior is not None:
            self.initialization_ticks.setdefault(scene_id, tick)
        update_ms = 1000. * (perf_counter() - update_start)
        # Previous transitions would run as their commands arrive with a live 60 Hz telemetry stream.
        earlier_steps_ms = sum(self.step_ms[step_count:-1])
        last_update_ms = max(0., update_ms - earlier_steps_ms)
        self.final_step_ms.append(last_update_ms)
        if observation_ms is not None:
            self.serial_ms.append(observation_ms + last_update_ms)
        # The frame-n fixture estimate may condition only transitions starting at n.
        self.fixtures[key] = _r36_visual_fixtures(observation)
        self.frame_ms.append(1000 * (perf_counter() - start))
        return posterior


def _r36_score_visibility(truth, k, poses, disparity, baseline):
    """Apply capture-generated occlusion labels exclusively in the scoring pass."""
    h, w = disparity.shape[-2:]
    visible = np.ones(len(truth), dtype=bool)
    samples = np.stack(np.meshgrid(np.arange(-1, 2), np.arange(-1, 2)), axis=-1).reshape(-1, 2)
    for eye in range(2):
        uv, depth = _project_native(truth, k[eye], poses[eye])
        xy = np.rint(uv).astype(int)
        active = (depth > 0.) & (xy >= 0).all(axis=1) & (xy < [w, h]).all(axis=1)
        d = xy[:, None] + samples
        d = np.clip(d, [0, 0], [w - 1, h - 1])
        raster = disparity[eye, d[..., 1], d[..., 0]]
        fb = float(k[eye, 0, 0] * baseline)
        z = np.divide(fb, raster, where=raster > 0., out=np.full(raster.shape, np.inf))
        visible &= active & (np.abs(z - depth[:, None]) <= .012).any(axis=1)
    return visible


def _r36_belief_metrics(data, records, replay, frames):
    values = {key: [] for key in ('visible_nodes', 'occluded_nodes', 'all_nodes', 'tip',
                                  'visual_visible_paired', 'belief_visible_paired',
                                  'visual_tip_paired', 'belief_tip_paired', 'estimated_length_m',
                                  'visual_length_m', 'observed_coverage', 'supported_arclength_fraction')}
    rejected, accepted, eligible = 0, 0, 0
    for index, observation, posterior in records:
        if posterior is None:
            continue
        truth = data['wire_truth'][index]
        if posterior.nodes_m.shape != truth.shape:
            raise ValueError('full-wire score requires identical material node stations')
        error = 1000. * np.linalg.norm(posterior.nodes_m - truth, axis=1)
        if data['depth_occlusion_labels'][index]:
            visible = _r36_score_visibility(truth, data['k'][index], data['poses'][index],
                                            data['disparity'][index], data['calibration_baseline_m'][index])
            values['visible_nodes'].extend(error[visible].tolist())
            values['occluded_nodes'].extend(error[~visible].tolist())
            if observation.wire.valid and visible.any():
                points = observation.wire.points_m
                # Score both methods on the same native-visible material nodes.
                # Breaks between stereo fragments never count as reconstructed wire.
                joined = np.diff(observation.wire.segment_ids) == 0
                if joined.any():
                    vector = np.diff(points, axis=0)[joined]
                    delta = truth[visible, None] - points[:-1][None, joined]
                    squared = np.maximum(np.einsum('ij,ij->i', vector, vector), 1.e-12)
                    along = np.clip(np.einsum('mni,ni->mn', delta, vector) / squared, 0., 1.)
                    distance = np.linalg.norm(delta - along[..., None] * vector, axis=-1)
                    values['visual_visible_paired'].extend((1000. * distance.min(axis=1)).tolist())
                    values['belief_visible_paired'].extend(error[visible].tolist())
            eligible += 1
        values['all_nodes'].extend(error.tolist())
        values['tip'].append(float(error[-1]))
        values['estimated_length_m'].append(posterior.estimated_length_m)
        values['visual_length_m'].append(observation.wire.visible_length_m if observation.wire.valid else 0.)
        values['observed_coverage'].append(float(posterior.observed_mask.mean()))
        supported = posterior.observed_mask[:-1] & posterior.observed_mask[1:]
        values['supported_arclength_fraction'].append(float(supported.mean()))
        if observation.wire.tip_valid:
            values['visual_tip_paired'].append(float(1000 * np.linalg.norm(observation.wire.tip_m - truth[-1])))
            values['belief_tip_paired'].append(float(error[-1]))
        accepted += int(posterior.tip_accepted)
        rejected += posterior.rejected_observations

    mae = {f'{key}_mae_mm': float(np.mean(values[key])) if values[key] else None for key in (
        'visible_nodes', 'occluded_nodes', 'all_nodes', 'tip', 'visual_tip_paired', 'belief_tip_paired',
        'visual_visible_paired', 'belief_visible_paired')}
    tip_gain = (mae['visual_tip_paired_mae_mm'] - mae['belief_tip_paired_mae_mm']
                if values['visual_tip_paired'] else None)
    return dict(**mae, frames=frames, telemetry_eligible_frames=replay.eligible_frames,
                belief_valid_frames=len(values['tip']), visibility_scored_frames=eligible,
                visual_initialization_ticks=replay.initialization_ticks,
                visible_nodes=len(values['visible_nodes']), occluded_nodes=len(values['occluded_nodes']),
                tip_paired_frames=len(values['visual_tip_paired']), tip_paired_mae_improvement_mm=tip_gain,
                paired_visible_nodes=len(values['visual_visible_paired']), accepted_visual_tips=accepted,
                rejected_observations=rejected,
                **{key: float(np.mean(values[key])) if values[key] else None for key in (
                    'estimated_length_m', 'visual_length_m', 'observed_coverage', 'supported_arclength_fraction')},
                **{f'{key}_within_{mm}mm_frames': sum(value <= mm for value in values[key])
                   for key in ('tip', 'visual_tip_paired', 'belief_tip_paired') for mm in (5, 10)},
                fusion_sampled_frame_ms=_percentiles(replay.frame_ms), predict_control_step_ms=_percentiles(replay.step_ms),
                final_predict_and_update_ms=_percentiles(replay.final_step_ms),
                serial_rgb_and_final_update_ms=_percentiles(replay.serial_ms))


def evaluate(args):
    import torch
    from dh116.physics.routing_perception import (
        BoreFitPrior, RoutedStereoEstimator, RoutingStereoTemporalFilter, load_stereo_dlo,
    )
    from dh116.physics.stereo_dlo_net import DLO_CHECKPOINT_SCHEMA, DLO_CHECKPOINT_SCHEMA_V2
    from dh116.physics.vision import StereoCalibration

    cv2.setNumThreads(1)
    if args.model_version in (4, 5, 6, 7, 8, 9):
        torch.set_num_interop_threads(1)
    manifest = validate_manifest(args.output)
    native = manifest['schema'] == NATIVE_SCHEMA
    ds_sha = sha(args.output / 'dataset/manifest.json')
    cal = None if native else calibration()
    shape = [manifest['height'], manifest['width']]
    if not native and cal.to_dict() != manifest['calibration']:
        raise ValueError('evaluation calibration differs from generated scene calibration')
    models, model_selection, checkpoint_paths = {}, {}, {}
    model_specs = [(kind, (args.checkpoint_dir or args.output) / f'{kind}.pt', args.model_version, kind == 'stereo')
                   for kind in ('single_view_heads', 'stereo')]
    registry = None
    if args.model_version == 9:
        registry = json.loads(Path('configs/runtime/readiness.json').read_text())
        baseline = registry['routing_r34_hd_wide_perception']['training_checkpoints']
        model_specs = [
            ('single_view_heads', _verified_artifact(baseline['single_view_heads']), 8, False),
            ('stereo_v8', _verified_artifact(baseline['stereo']), 8, True),
            model_specs[-1],
        ]
        if getattr(args, 'v82', False):
            r36 = registry['routing_r36_v81_physics_visual_belief']
            model_specs.insert(-1, ('stereo_v81', _verified_artifact(r36['checkpoint']), 9, True))
    for kind, checkpoint, model_version, fuse_epipolar in model_specs:
        checkpoint_paths[kind] = checkpoint
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        expected_schema = DLO_CHECKPOINT_SCHEMA_V2 if native else DLO_CHECKPOINT_SCHEMA
        if native and model_version in (3, 4, 5, 6, 7, 8, 9):
            from dh116.physics.stereo_dlo_net import (
                DLO_CHECKPOINT_SCHEMA_V3, DLO_CHECKPOINT_SCHEMA_V4, DLO_CHECKPOINT_SCHEMA_V5,
                DLO_CHECKPOINT_SCHEMA_V6, DLO_CHECKPOINT_SCHEMA_V7, DLO_CHECKPOINT_SCHEMA_V8, DLO_CHECKPOINT_SCHEMA_V9,
            )
            expected_schema = {3: DLO_CHECKPOINT_SCHEMA_V3, 4: DLO_CHECKPOINT_SCHEMA_V4,
                               5: DLO_CHECKPOINT_SCHEMA_V5, 6: DLO_CHECKPOINT_SCHEMA_V6,
                               7: DLO_CHECKPOINT_SCHEMA_V7, 8: DLO_CHECKPOINT_SCHEMA_V8, 9: DLO_CHECKPOINT_SCHEMA_V9}[model_version]
        fit_proof = (state.get('fit_scope_sha256') == _native_fit_scope(manifest) if native
                     else state.get('dataset_sha256') == ds_sha)
        # The archived comparisons above are SHA-verified legacy checkpoints.
        # They are frozen cross-view baselines on a new calibration, not newly
        # fitted Candidate C models. The new stereo model still needs fit proof.
        replay_corpus = any(
            capture['metadata'].get('schema') == 'dh116-isaac-routing-stereo-replay-v1'
            for split in manifest['splits'].values() for capture in split.get('native_captures', ())
        )
        archived_cross_view = replay_corpus and args.model_version == 9 and kind != 'stereo'
        if (state['schema'] != expected_schema or not (fit_proof or archived_cross_view)
                or state['input_shape'] != shape or state['fuse_epipolar'] != fuse_epipolar):
            raise ValueError(f'incompatible {kind} training proof')
        models[kind] = load_stereo_dlo(checkpoint, device=args.device)
        model_selection[kind] = {field: state[field] for field in (
            'best_epoch', 'checkpoint_selection', 'initialization', 'fit_scope_sha256',
             'training_recipe', 'source_appearance_counts', 'training_epoch_exposures',
            'selection_validation_scope_sha256', 'validation_profiles', 'training_epochs_planned',
             'native_translation_xy_px', 'dense_wire_metric_supervised', 'training_device_cache') if field in state}
    retained, holdout_scope = (None, None)
    if args.state_overlap_audit is not None:
        retained, holdout_scope = _exact_state_holdout_scope(args.output, manifest, args.state_overlap_audit)
    if args.model_version in (6, 7, 8, 9) and (retained is None or args.eval_frames is not None):
        raise ValueError('V6/V7 final evaluation requires the complete exact-state holdout with its audit')
    on_cuda = torch.device(args.device).type == 'cuda'
    inventory = _gpu_processes() if on_cuda else []
    results = {}
    belief_results = {}
    if args.with_belief:
        from dh116.physics.routing_perception import RoutingWireBeliefStep

        predictor, material, frozen_model = _r36_frozen_predictor(registry, args.device)
        telemetry, telemetry_evidence = _r36_replay_telemetry(args.output, manifest, retained)
    calibrations = set()
    estimator_cache = {}
    prior = BoreFitPrior('bore_0', (0.514621, 0.480, .575), measure_thickness=True) if native else BoreFitPrior(
        'bore_0', (.195, -.030, .65), forward_hint_xyz=(0., 0., 1.), measure_thickness=True)
    priors = (prior,)
    workspace_prior = (BoreFitPrior('bore_0', (.55, 0., .6), measure_thickness=True),) if native else priors
    lo, hi = ((.45, 1.8) if native else (.35, 1.1))
    workspace = ((.15, -.78, .24), (.96, .80, 1.05)) if native else None
    with torch.inference_mode():
        for split in STAGES:
            input_fields = ('rgb', 'scene_id', 'frame', 'k', 'poses', 'calibration_baseline_m')
            data = load_split(args.output, split, manifest=manifest, include=input_fields if native else None)
            obs = {key: _empty_metrics(v7_native=args.model_version in (7, 8, 9)) for key in ('color_markers', *models)}
            timings = {key: [] for key in obs}
            ray_audit = {key: {field: [] for field in ('centerline', 'tip', 'peg', 'bore')} for key in obs}
            temporal = {
                kind: RoutingStereoTemporalFilter(priors, markerless_fixture_consensus=args.model_version in (4, 5, 6, 7, 8, 9))
                for kind in models if args.model_version in (5, 6, 7, 8, 9) or kind == 'stereo'
            }
            indices = range(len(data['rgb'])) if retained is None else retained[split]
            if args.eval_frames is not None:
                indices = indices[:args.eval_frames]
            n = len(indices)
            first = indices[0]
            warmup = torch.from_numpy(np.array(data['rgb'][first:first+1])).to(args.device)
            if args.model_version not in (6, 7, 8, 9):
                warmup = warmup.float().div_(255.)
            for model in models.values():
                for _ in range(12):
                    _deployed_forward(model, warmup)
            if on_cuda:
                torch.cuda.synchronize(args.device)
            predictions = []
            replay = (_R36BeliefReplay(predictor, material, telemetry, RoutingWireBeliefStep)
                      if args.with_belief else None)
            for frame_index in indices:
                # Calibration is a sensor/rig input; no fixture state is passed to any estimator.
                if native:
                    k, poses = data['k'][frame_index], data['poses'][frame_index]
                    calibration_key = k.tobytes() + poses.tobytes()
                    if calibration_key not in estimator_cache:
                        cal = StereoCalibration(*k.tolist(), *poses.tolist(), shape[1], shape[0],
                                                float(data['calibration_baseline_m'][frame_index]))
                else:
                    calibration_key = 'synthetic'
                if calibration_key not in estimator_cache:
                    calibrations.add(cal.sha256)
                    estimator_cache[calibration_key] = {
                        kind: RoutedStereoEstimator(cal, near_m=lo, far_m=hi,
                                                    bore_priors=workspace_prior if args.model_version == 9 and kind in ('stereo', 'stereo_v81') else priors,
                                                    workspace_bounds_m=workspace, observe_compact_peg=True,
                                                    markerless_model=model)
                        for kind, model in (('color_markers', None), *models.items())
                    }
                estimates = estimator_cache[calibration_key]
                rgb_outputs, posterior = {}, None
                raw = np.array(data['rgb'][frame_index:frame_index + 1])
                for kind, estimator in estimates.items():
                    begin = perf_counter()
                    rgb = torch.from_numpy(raw)
                    if args.model_version not in (6, 7, 8, 9):
                        rgb = rgb.float().div_(255.)
                    detected = estimator.estimate(rgb[:, 0], rgb[:, 1])[0]
                    if kind in temporal:
                        detected = temporal[kind].update(detected, timestamp_s=float(data['frame'][frame_index]) / 60.,
                                                   trial=int(data['scene_id'][frame_index]))
                    observation_ms = 1000 * (perf_counter() - begin)
                    timings[kind].append(observation_ms)
                    rgb_outputs[kind] = detected
                    if kind == 'stereo' and replay is not None:
                        posterior = replay.update(split, int(data['scene_id'][frame_index]),
                                                  int(data['frame'][frame_index]), detected, observation_ms=observation_ms)
                predictions.append((frame_index, rgb_outputs, posterior))
            # Truth and visibility labels are first opened after the entire causal replay for this domain.
            if native:
                score_fields = ('wire_truth', 'fixture_truth')
                if replay is not None:
                    score_fields += ('disparity', 'depth_occlusion_labels')
                data.update(load_split(args.output, split, manifest=manifest, include=score_fields))
            for frame_index, rgb_outputs, _ in predictions:
                truth, xyz = data['wire_truth'][frame_index], data['fixture_truth'][frame_index]
                for kind, detected in rgb_outputs.items():
                    projection = _record_error(obs[kind], detected, truth, xyz)
                    if args.model_version in (7, 8, 9):
                        origin = data['poses'][frame_index, 0, :3, 3]
                        _record_ray_decomposition(ray_audit[kind], detected, truth, xyz, origin, projection)
            if replay is not None:
                scored = ((index, outputs['stereo'], posterior) for index, outputs, posterior in predictions)
                belief_results[split] = _r36_belief_metrics(data, scored, replay, n)
                print(split, 'belief', json.dumps(belief_results[split]), flush=True)
            results[split] = {key: dict(**_means(value, n), rgb_to_3d_ms=_percentiles(timings[key]))
                              for key, value in obs.items()}
            if args.model_version in (7, 8, 9):
                for key in obs:
                    results[split][key]['left_camera_ray_error'] = _ray_decomposition(ray_audit[key])
            print(split, json.dumps(results[split], ensure_ascii=False), flush=True)
    if args.model_version in (6, 7, 8, 9) and on_cuda:
        gpu_forward = _gpu_forward_conditions(args, models, manifest, retained)
        _write_forward_latency(args, torch, gpu_forward, holdout_scope, inventory, checkpoint_paths)
        for split, latencies in gpu_forward.items():
            for method in results[split]:
                results[split][method]['gpu_forward_ms'] = latencies.get(method, _percentiles([]))
    after = _gpu_processes() if on_cuda else []
    isolated = bool(after) and all(line.split(',')[0].strip() == str(os.getpid()) for line in inventory + after)
    schema = 'dh116-native-markerless-benchmark-v1' if native else 'dh116-synthetic-markerless-benchmark-v1'
    report = dict(schema=schema, dataset_manifest_sha256=ds_sha,
                  calibration_sha256=sorted(calibrations) if native else cal.sha256,
                  source_sha256=sha(Path(__file__)),
                  network_sha256=sha(Path('src/dh116/physics/stereo_dlo_net.py')),
                  perception_sha256=sha(Path('src/dh116/physics/routing_perception.py')),
                  checkpoint_sha256={k: sha(p) for k, p in checkpoint_paths.items()},
                  checkpoint_bytes={k: p.stat().st_size for k, p in checkpoint_paths.items()},
                  evaluation_domain=manifest['simulator'], input_shape=shape,
                  network_version=models['stereo'].version, model_selection=model_selection,
                  timing_gpu=torch.cuda.get_device_name() if on_cuda else None,
                  timing_gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES') if on_cuda else None,
                  allocator_peak_reserved_mib=(torch.cuda.max_memory_reserved(args.device) // 2**20 if on_cuda else None),
                  timing_host=_benchmark_cpu_settings(torch),
                  isolated_gpu=isolated, rgb_to_3d_scope='uint8 RGB pair to returned calibrated observation, includes temporal update',
                  gpu_processes_before=inventory, gpu_processes_after=after, benchmark_pid=os.getpid(),
                  modes=dict(color_markers='original RGB thresholds and marker pose fitting',
                             single_view_heads=(f'independent per-eye neural heads with common V{args.model_version} reconstruction and lock'
                                                if args.model_version in (5, 6, 7, 8, 9) else
                                                'shared independent per-eye neural heads and stereo triangulation'),
                             stereo='two-scale epipolar fusion and calibrated reconstruction with temporal lock'),
                  conditions=results, holdout_scope=holdout_scope)
    if args.model_version == 9:
        report['modes'].update(stereo_v8='frozen R34 stereo on the same holdout',
                               single_view_heads='frozen R34 independent heads on the same holdout')
    if args.with_belief:
        report['physics_visual_belief'] = dict(
            conditions=belief_results, frozen_model=frozen_model, telemetry=telemetry_evidence,
            score_visibility='bilateral archived depth-tested wire label near GT node and within 12mm in depth; scoring only',
            qualification='causal replay on recorded lanes; no actuation or full 859-frame fusion claim',
            timing_scope=('sampled fusion includes all causal inter-frame steps; final_predict_and_update_ms isolates '
                          'last 60Hz forecast plus assimilation without replaying earlier transitions'))
    if args.model_version in (8, 9):
        report['stereo_baseline_m'] = manifest['stereo_baseline_m']
        report['native_resolution_wh'] = [manifest['width'], manifest['height']]
        for condition in results.values():
            for row in condition.values():
                row['centerline_within_10mm_rate'] = row['centerline_within_10mm_frames'] / row['frames']
    if args.model_version in (6, 7, 8, 9) and on_cuda:
        report['gpu_forward_scope'] = 'CUDA events on uploaded uint8 RGB, including GPU normalization and model forward_half'
    if native:
        report['capture_exit_codes'] = {split: [row['exit_code'] for row in entry['native_captures']]
                                        for split, entry in manifest['splits'].items()}
        report['capture_closure'] = {split: [
            {'path': row['path'], 'process_returncode': row['exit_code'],
             'state': row.get('state', 'native_exit_recorded'),
             **({'closure_sha256': row['closure_sha256'], 'qualification_granted': False}
                if 'closure_sha256' in row else {})}
            for row in entry['native_captures']] for split, entry in manifest['splits'].items()}
        report['dataset_counts'] = {split: {'frames': entry['frames'], 'physical_groups': len(entry['scene_ids']),
                                           'stages': entry['stages'], 'depth_occlusion_frames': entry['depth_occlusion_frames'],
                                           'source_image_shapes_hw': entry.get('source_image_shapes_hw'),
                                           'appearance_frames': entry.get('appearance_frames')}
                                    for split, entry in manifest['splits'].items()}
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

def _gpu_forward_conditions(args, models, manifest, retained):
    import torch

    record = {}
    with torch.inference_mode():
        for split in STAGES:
            rgb = load_split(args.output, split, manifest=manifest, include=('rgb',))['rgb']
            rows = range(len(rgb)) if retained is None else retained[split]
            rows = rows if args.model_version in (6, 7, 8, 9) else rows[:120]
            views = torch.from_numpy(np.array(rgb[list(rows)], copy=True)).to(args.device)
            if args.model_version not in (6, 7, 8, 9):
                views = views.float().div_(255.)
            record[split] = {}
            for kind, model in models.items():
                for _ in range(25):
                    _deployed_forward(model, views[:1])
                start = [torch.cuda.Event(enable_timing=True) for _ in range(len(views))]
                end = [torch.cuda.Event(enable_timing=True) for _ in range(len(views))]
                torch.cuda.synchronize(args.device)
                for i in range(len(views)):
                    start[i].record()
                    _deployed_forward(model, views[i:i + 1])
                    end[i].record()
                torch.cuda.synchronize(args.device)
                record[split][kind] = _percentiles(
                    [float(a.elapsed_time(b)) for a, b in zip(start, end, strict=True)])
    return record


def _write_forward_latency(args, torch, record, holdout_scope, inventory_before, checkpoint_paths=None):
    inventory_after = _gpu_processes()
    admitted = bool(inventory_after) and all(
        row.split(',')[0].strip() == str(os.getpid()) for row in inventory_before + inventory_after)
    description = ('prepared uint8 RGB, GPU normalization and forward_half' if args.model_version in (6, 7, 8, 9)
                   else 'prepared normalized/calibrated RGB; native model output')
    if checkpoint_paths is None:
        checkpoint_paths = {kind: (args.checkpoint_dir or args.output) / f'{kind}.pt'
                            for kind in ('single_view_heads', 'stereo')}
    report = dict(schema='dh116-stereo-dlo-forward-latency-v1', isolated_gpu=admitted, device=torch.cuda.get_device_name(),
                  dataset_manifest_sha256=sha(args.output / 'dataset/manifest.json'),
                  checkpoint_sha256={kind: sha(path) for kind, path in checkpoint_paths.items()},
                  gpu_processes_before=inventory_before, gpu_processes_after=inventory_after, pid=os.getpid(),
                  timing_host=_benchmark_cpu_settings(torch), measurement=f'CUDA events on {description}',
                  per_condition_ms=record, holdout_scope=holdout_scope)
    (args.output / 'latency.json').write_text(json.dumps(report, indent=2) + '\n')


def benchmark(args):
    import torch
    from dh116.physics.routing_perception import load_stereo_dlo

    if torch.device(args.device).type != 'cuda':
        raise ValueError('forward latency benchmark requires a CUDA device')
    if args.model_version in (4, 5, 6, 7, 8, 9):
        torch.set_num_interop_threads(1)
    manifest = validate_manifest(args.output)
    retained, holdout_scope = (None, None)
    if args.state_overlap_audit is not None:
        retained, holdout_scope = _exact_state_holdout_scope(args.output, manifest, args.state_overlap_audit)
    inventory = _gpu_processes()
    models = {kind: load_stereo_dlo((args.checkpoint_dir or args.output) / f'{kind}.pt', device=args.device)
              for kind in ('single_view_heads', 'stereo')}
    record = _gpu_forward_conditions(args, models, manifest, retained)
    _write_forward_latency(args, torch, record, holdout_scope, inventory)



def _depth_training_samples(item):
    import cv2
    from dh116.physics.stereo_dlo_net import RoutingStereoDepthHead

    path, seed = item
    cv2.setNumThreads(1)
    with np.load(path) as data:
        images = data['rgb']
        depth = data['depth_m'][0]
        focal_baseline = float(data['K'][0, 0, 0])*.16
    _, y, x, disparity, features = RoutingStereoDepthHead.matching_features(images)
    truth = focal_baseline/depth[y, x].clip(1.e-5)
    valid = np.isfinite(truth) & (truth >= 64.) & (truth <= 160.)
    ids = np.flatnonzero(valid)
    rng = np.random.default_rng(seed)
    ids = rng.choice(ids, size=min(len(ids), 512), replace=False)
    return features[ids], (truth[ids]-disparity[ids]).astype(np.float32)


def fit_routing_depth(args):
    """Fit the full-resolution disparity calibrator on the frozen R34 split."""
    from concurrent.futures import ProcessPoolExecutor
    import hashlib
    import multiprocessing
    import time
    import torch
    from torch.nn import functional as F
    from dh116.physics.stereo_dlo_net import RoutingStereoDepthHead

    if args.native_root is None:
        raise ValueError('depth-fit requires the archived R34 native root')
    branches = {'train': [], 'val': [], 'test': []}
    binding = {}
    for p in sorted(args.native_root.glob('*/native/stereo_dataset/manifest.json')):
        manifest = json.loads(p.read_text())
        if p.parts[-4].startswith('probe-'):
            continue
        archives = sorted(p.parent.glob('view_*.npz'))
        if len(archives) != manifest['frames'] or manifest['split'] not in branches:
            raise ValueError('native depth archive differs from its capture manifest')
        branches[manifest['split']].extend(archives)
        binding[p.parts[-4]] = hashlib.sha256(p.read_bytes()).hexdigest()
    if [len(branches[key]) for key in ('train', 'val','test')] != [2041, 560, 859]:
        raise ValueError('depth calibration requires the frozen, disjoint R34 frame split')
    started = time.perf_counter()
    extracted = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for part in ('train','val'):
            records = list(pool.map(_depth_training_samples,
                                   ((path, args.seed+i) for i,path in enumerate(branches[part])), chunksize=5))
            x = np.concatenate([a for a,b in records])
            y = np.concatenate([b for a,b in records])
            extracted[part] = (x,y)
            print(f'{part}: {len(records)} complete frames, {len(x)} supervised pixels',flush=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = RoutingStereoDepthHead().to(device)
    tx,ty = [torch.from_numpy(a).to(device) for a in extracted['train']]
    vx,vy = [torch.from_numpy(a).to(device) for a in extracted['val']]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    best = np.inf
    history = []
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(tx),device=device).split(max(4096,args.batch)):
            delta, quality = model(tx[ids])
            raw = ty[ids]
            inlier = raw.abs() <= 8.
            error = F.smooth_l1_loss(delta, raw.clamp(-4.,4.), reduction='none')
            loss = (error*inlier).sum()/inlier.sum().clamp_min(1) + .4*F.binary_cross_entropy_with_logits(
                quality, (raw.abs() <= 2.).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        lr.step()
        model.eval()
        with torch.inference_mode():
            delta, quality = model(vx)
            valid = (vy.abs() <= 8.)
            score = float((delta[valid]-vy[valid]).abs().mean())
            record = dict(epoch=epoch+1, validation_mae_px=score, raw_validation_mae_px=float(vy[valid].abs().mean()),
                          retained_fraction=float((quality.sigmoid() >= .35).float().mean()))
        history.append(record)
        print(record,flush=True)
        if score < best:
            best = score
            torch.save(dict(schema=model.schema, state_dict=model.state_dict(), selection=record,
                            split_counts={k:len(v) for k,v in branches.items()}, source_manifest_sha256=binding),
                       args.output/'routing_depth.pt')
    (args.output/'training.json').write_text(json.dumps(
        dict(history=history,split_counts={k:len(v) for k,v in branches.items()},wall_s=time.perf_counter()-started,
             checkpoint_sha256=hashlib.sha256((args.output/'routing_depth.pt').read_bytes()).hexdigest()),indent=2)+'\n')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'import-native', 'fit', 'evaluate', 'benchmark', 'depth-fit'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-root', type=Path)
    parser.add_argument('--native-size', type=_native_size, default=(NATIVE_WIDTH, NATIVE_HEIGHT))
    parser.add_argument('--stereo-baseline-m', type=float, help='Verify native capture baseline and calibration digest.')
    parser.add_argument('--require-native-resolution', action='store_true')
    parser.add_argument('--model-version', type=int, choices=(1, 2, 3, 4, 5, 6, 7, 8, 9))
    parser.add_argument('--cache-train-on-device', action='store_true',
                        help='Cache immutable V7 training arrays on the selected CUDA card.')
    parser.add_argument('--validation-extension', type=Path,
                        help='For a V6 fit, independent raw-native validation profiles and source digest proof.')
    parser.add_argument('--training-only', action='store_true')
    parser.add_argument('--reuse-fitted-from', type=Path,
                        help='Reuse verified train and validation arrays during the full native import.')
    parser.add_argument('--checkpoint-dir', type=Path)
    parser.add_argument('--with-belief', action='store_true',
                        help='Replay the frozen Cosserat-FGN v2 on verified R34 telemetry after V8.1 inference.')
    parser.add_argument('--native-run', action='append', default=[])
    parser.add_argument('--seed', type=int, default=24)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--train-frames', type=int, default=1800)
    parser.add_argument('--validation-frames', type=int, default=120)
    parser.add_argument('--test-sequences', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--keep-validation-candidates', action='store_true')
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--accumulation-steps', type=int, default=1)
    parser.add_argument('--lr', type=float, default=.0012)
    parser.add_argument('--eval-frames', type=int)
    parser.add_argument('--state-overlap-audit', type=Path)
    parser.add_argument('--mode', choices=('single_view_heads', 'stereo'))
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--fixture-disparity', action='store_true')
    parser.add_argument('--warm-checkpoints', type=Path)
    parser.add_argument('--allow-v2-transfer', action='store_true',
                        help='For V3, initialize shape-compatible weights from a verified V2 fit.')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--v82', action='store_true',
                        help='Equal four-profile exposure and paired background perturbations for V8.2.')
    parser.add_argument('--cuda-memory-limit-mib', type=int,
                        help='Optional PyTorch caching allocator ceiling for a shared CUDA card.')
    parser.add_argument('--v83', action='store_true', help='Candidate C studio fit and validation strata.')
    parser.add_argument('--v84', action='store_true', help='Warm-start studio fine-tune with stronger wire and tip disparity.')
    args = parser.parse_args()
    if args.v84 and (args.model_version != 9 or args.command not in ('fit', 'evaluate')
                     or (args.command == 'fit' and args.warm_checkpoints is None)):
        parser.error('--v84 requires the version 9 architecture and warm-start weights for fit')
    if args.v83 and (args.model_version != 9 or args.command not in ('fit', 'evaluate')):
        parser.error('--v83 requires the version 9 architecture with fit or evaluate')
    if args.v82 and (args.model_version != 9 or args.command not in ('fit', 'evaluate')):
        parser.error('--v82 requires the V8.1-compatible architecture with fit or evaluate')
    if args.cuda_memory_limit_mib is not None:
        import torch

        device = torch.device(args.device)
        if device.type != 'cuda' or args.cuda_memory_limit_mib <= 0:
            parser.error('--cuda-memory-limit-mib requires a positive CUDA ceiling')
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., args.cuda_memory_limit_mib * 2**20 / total), device)
    if args.with_belief and (args.command != 'evaluate' or args.model_version != 9):
        parser.error('--with-belief requires V8.1 evaluation (--model-version 9)')
    if args.stereo_baseline_m is not None and (args.command != 'import-native' or not args.require_native_resolution
                                               or not math.isfinite(args.stereo_baseline_m) or args.stereo_baseline_m <= 0):
        parser.error('--stereo-baseline-m requires native-resolution import and a positive finite baseline')
    if args.reuse_fitted_from is not None and (args.command != 'import-native' or args.training_only
                                               or not args.require_native_resolution):
        parser.error('--reuse-fitted-from requires full native-resolution import')
    if min(args.workers, args.train_frames, args.validation_frames, args.test_sequences, args.epochs, args.batch, args.accumulation_steps) < 1:
        parser.error('positive sizes and step budgets are required')
    if args.allow_v2_transfer and (args.command != 'fit' or args.model_version != 3 or args.warm_checkpoints is None):
        parser.error('--allow-v2-transfer requires V3 fit with --warm-checkpoints')
    if args.cache_train_on_device and (args.command != 'fit' or args.model_version not in (7, 8, 9)):
        parser.error('--cache-train-on-device requires a V7 or V8 fit')
    if args.keep_validation_candidates and args.command != 'fit':
        parser.error('--keep-validation-candidates applies only to fit')
    args.output.mkdir(parents=True, exist_ok=True)
    {'generate': generate, 'import-native': import_native, 'fit': fit, 'evaluate': evaluate, 'benchmark': benchmark, 'depth-fit': fit_routing_depth}[args.command](args)


if __name__ == '__main__':
    main()
