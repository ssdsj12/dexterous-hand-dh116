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


def _native_sample(job):
    file, scene_id, journal, calibration_record = job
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
    h, w = NATIVE_HEIGHT, NATIVE_WIDTH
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
            valid[valid] &= (~np.isfinite(sample)) | (sample <= 0.) | (point_depth[valid] - radius <= sample + .006)
        safe_landmarks = np.where(valid[:, None], point_uv, 0.).astype(np.float32)
        mask = (depth > 0.).astype(np.uint8)
        normalized_disp = np.divide(k[eye, 0, 0] * baseline, depth, where=depth > 0.,
                                    out=np.zeros_like(depth))
        labels.append(dict(wire=mask, tangent=tangent, reliability=mask,
                           disparity=normalized_disp.astype(np.float16), landmarks=safe_landmarks,
                           landmark_valid=valid))
    return dict(rgb=rgb.transpose(0, 3, 1, 2),
                **{name: np.stack([eye[name] for eye in labels]) for name in labels[0]},
                wire_truth=wire.astype(np.float32), fixture_truth=landmarks[1:].astype(np.float32),
                # Fixture depth for optional disparity supervision is frame-specific native calibration.
                landmark_depth_m=((landmarks - poses[0, :3, 3]) @ poses[0, :3, 2]).astype(np.float32),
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



def import_native(args):
    """Convert hash-bound Isaac stereo pairs into the shared trainer's calibrated array contract."""
    from numpy.lib.format import open_memmap

    base = args.output / 'dataset'
    target = base / 'manifest.json'
    if target.exists():
        raise FileExistsError(target)
    jobs = {split: [] for split in ('train', 'validation', *STAGES)}
    receipts = {split: [] for split in jobs}
    stages = {split: {} for split in jobs}
    scene_splits, scene_ids, capture_seeds = {}, {}, {}
    frames_seen = set()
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
        if (receipt.get('schema') != 'dh116-native-routing-stereo-v1'
                or receipt.get('backend') != 'native_tiled_reader'
                or receipt.get('split') != capture_split
                or not rows or receipt.get('frames') != len(rows)
                or receipt.get('frames_sha256') != journal_digest
                or not attempt_file.is_file() or receipt.get('source_attempt_sha256') != sha(attempt_file)):
            raise ValueError(f'unverified native capture metadata: {data}')
        seed = receipt['seed']
        if capture_seeds.setdefault(seed, split) != split:
            raise ValueError(f'native simulation seed appears across splits: {seed}')
        completion = _capture_completion(run_dir, attempt_file, receipt_file)
        receipts[split].append(dict(path=str(run_dir), manifest_sha256=sha(receipt_file),
                                    journal_sha256=journal_digest, metadata=receipt, **completion))
        for index, row in enumerate(rows):
            scene = (row.get('physical_trajectory_sha256') or row.get('trajectory_sha256')
                     or row.get('scene_group') or row.get('episode_uid') or row.get('trajectory_group'))
            if scene is None:
                source = receipt.get('trajectory_sha256', receipt.get('seed', str(run_dir)))
                scene = (str(source), row.get('trial', 0), row.get('lane', 0), row.get('board'))
            scene = json.dumps(scene, sort_keys=True)
            if scene_splits.setdefault(scene, split) != split:
                raise ValueError(f'physical trajectory is shared across splits: {scene}')
            scene_id = scene_ids.setdefault(scene, len(scene_ids) + 1)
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
            jobs[split].append((path, scene_id, row, receipt['calibration']))
            stage = row.get('stage', 'unknown')
            stages[split][stage] = stages[split].get(stage, 0) + 1
    if args.training_only:
        jobs = {split: jobs[split] for split in ('train', 'validation')}
    if any(not values for values in jobs.values()):
        raise ValueError(f'native corpus misses required splits: {[split for split, values in jobs.items() if not values]}')
    base.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=NATIVE_SCHEMA, simulator='Isaac Sim RTX native stereo RGB',
                    array_pixel_coordinates='zero-based raster indices, continuous camera pixels minus 0.5',
                    markerless=True, width=NATIVE_WIDTH, height=NATIVE_HEIGHT,
                    tests=list(STAGES), splits={})
    with ProcessPoolExecutor(max_workers=args.workers, initializer=lambda: cv2.setNumThreads(1)) as pool:
        for split, work in jobs.items():
            work.sort(key=lambda job: (job[1], job[2].get('window', job[2].get('frame', 0))))
            folder = base / split
            folder.mkdir(exist_ok=True)
            arrays = {}
            for i, row in enumerate(pool.map(_native_sample, work, chunksize=4)):
                for name, value in row.items():
                    if name not in arrays:
                        arrays[name] = open_memmap(folder / f'{name}.npy', mode='w+', dtype=value.dtype,
                                                   shape=(len(work), *value.shape))
                    arrays[name][i] = value
            for array in arrays.values():
                array.flush()
            ids = sorted({job[1] for job in work})
            manifest['splits'][split] = dict(frames=len(work), scene_ids=ids,
                first_seed=ids[0], last_seed=ids[-1], stages=stages[split], native_captures=receipts[split],
                depth_occlusion_frames=int(arrays['depth_occlusion_labels'].sum()),
                arrays={f.name: sha(f) for f in sorted(folder.glob('*.npy'))})
            print(split, len(work), len(ids), flush=True)
    target.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def load_split(output, split, *, manifest=None):
    base = output / 'dataset' / split
    if manifest is not None:
        for name, expected in manifest['splits'][split]['arrays'].items():
            if sha(base / name) != expected:
                raise ValueError(f'dataset SHA changed: {base / name}')
    fields = {p.stem: np.load(p, mmap_mode='r') for p in sorted(base.glob('*.npy'))}
    if manifest is not None:
        bounds = manifest['splits'][split]
        if (any(len(array) != bounds['frames'] for array in fields.values())
                or np.min(fields['scene_id']) != bounds['first_seed']
                or np.max(fields['scene_id']) != bounds['last_seed']
                or ('scene_ids' in bounds and list(np.unique(fields['scene_id'])) != bounds['scene_ids'])):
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


def tensor_batch(data, ids, device, *, fixture_disparity=False, native=False, augment=False):
    import torch

    def take(name):
        return torch.from_numpy(np.array(data[name][ids], copy=True)).to(device)

    h, w = data['rgb'].shape[-2:]
    coords = take('landmarks')
    x = torch.arange(w, device=device) - coords[..., 0, None]
    y = torch.arange(h, device=device) - coords[..., 1, None]
    sigma = 1.5 if native else 1.2
    landmarks = torch.exp(-.5 * (x[..., None, :].square() + y[..., :, None].square()) / sigma**2)
    wire = take('wire').float()
    landmark_valid = take('landmark_valid')
    cue, disparity_valid = take('disparity').float(), wire
    if fixture_disparity:
        if native:
            camera_depth = take('landmark_depth_m').float()
            focal_baseline = take('k')[:, 0, 0, 0].float() * take('calibration_baseline_m').float()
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
    if augment:
        strength = torch.rand((len(rgb), 1, 1, 1, 1), device=device)
        color_gain = 1. + .055 * torch.randn((len(rgb), 1, 3, 1, 1), device=device)
        exposure = .85 + .30 * strength
        bias = .025 * torch.randn((len(rgb), 1, 1, 1, 1), device=device)
        rgb.mul_(color_gain * exposure).add_(bias).add_(.008 * strength * torch.randn_like(rgb)).clamp_(0., 1.)
    return rgb, dict(wire=wire, reliability=take('reliability').float(),
                     tangent=take('tangent').float().div_(127.), landmarks=landmarks,
                     landmark_valid=landmark_valid, landmark_xy=coords + .5,
                     disparity=cue, disparity_valid=disparity_valid)


def fit(args):
    import torch
    from dh116.physics.stereo_dlo_net import DLO_CHECKPOINT_SCHEMA, StereoDLOFixtureNet, stereo_dlo_loss

    ds_manifest = validate_manifest(args.output)
    native = ds_manifest['schema'] == NATIVE_SCHEMA
    if native:
        from dh116.physics.stereo_dlo_net import DLO_CHECKPOINT_SCHEMA_V2
    model_schema = DLO_CHECKPOINT_SCHEMA_V2 if native else DLO_CHECKPOINT_SCHEMA
    shape = [ds_manifest['height'], ds_manifest['width']]
    train_data = load_split(args.output, 'train', manifest=ds_manifest)
    val_data = load_split(args.output, 'validation', manifest=ds_manifest)
    run = []
    cuda = torch.device(args.device).type == 'cuda'
    torch.set_float32_matmul_precision('high')
    for use_epipolar in (False, True):
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        kind = 'stereo' if use_epipolar else 'single_view_heads'
        if args.mode is not None and args.mode != kind:
            continue
        model = StereoDLOFixtureNet(fuse_epipolar=use_epipolar, **({'version': 2} if native else {})).to(args.device)
        if args.warm_checkpoints is not None:
            warm = torch.load(args.warm_checkpoints / f'{kind}.pt', weights_only=True, map_location='cpu')
            if warm['schema'] != model_schema or warm['fuse_epipolar'] != use_epipolar:
                raise ValueError(f'incompatible warm checkpoint for {kind}')
            model.load_state_dict(warm['model'], strict=True)
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=8e-5)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs, eta_min=args.lr / 12.)
        best = float('inf')
        checkpoint = args.output / f'{kind}.pt'
        begin = perf_counter()
        for epoch in range(args.epochs):
            model.train()
            order = rng.permutation(len(train_data['rgb']))
            for j in range(0, len(order), args.batch):
                rgb, targets = tensor_batch(train_data, order[j:j + args.batch], args.device,
                                            fixture_disparity=args.fixture_disparity or native,
                                            native=native, augment=native)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cuda and native and args.amp):
                    prediction = model(rgb)
                loss = stereo_dlo_loss({key: value.float() for key, value in prediction.items()}, targets)
                if isinstance(loss, dict):
                    loss = loss['total']
                if native:
                    delta = prediction['landmark_xy'] - targets['landmark_xy']
                    usable = targets['landmark_valid'].all(1) & (delta.detach().abs().amax(dim=(1, 3)) <= 5.)
                    epipolar_error = delta[:, 0] - delta[:, 1]
                    paired = torch.nn.functional.smooth_l1_loss(
                        epipolar_error, torch.zeros_like(epipolar_error), reduction='none', beta=.25).sum(-1)
                    loss = loss + .15 * (paired * usable).sum() / usable.sum().clamp_min(1)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optim.step()
            schedule.step()
            model.eval()
            sums = []
            with torch.inference_mode():
                for k in range(0, len(val_data['rgb']), args.batch):
                    rgb, targets = tensor_batch(val_data, np.arange(k, min(len(val_data['rgb']), k + args.batch)),
                                                args.device, fixture_disparity=args.fixture_disparity or native,
                                                native=native)
                    pred = model(rgb)
                    loss_val = stereo_dlo_loss(pred, targets)
                    score = loss_val['total'] if isinstance(loss_val, dict) else loss_val
                    if native:
                        # Validate metric disparity as well as calibrated 2D localization. A <1 px
                        # error can dominate 3D at the native baseline, especially on fixtures.
                        xy, valid = targets['landmark_xy'], targets['landmark_valid'].all(dim=1)
                        disparity = xy[:, 0, :, 0] - xy[:, 1, :, 0]
                        measured = pred['landmark_xy'][:, 0, :, 0] - pred['landmark_xy'][:, 1, :, 0]
                        score = score + .10 * ((measured - disparity).abs() * valid).sum() / valid.sum().clamp_min(1)
                    sums.append(float(score))
            score = float(np.mean(sums))
            print(kind, epoch + 1, score, round(perf_counter() - begin, 3), flush=True)
            if not math.isfinite(score):
                raise ValueError('nonfinite validation loss')
            if score < best:
                best = score
                metadata = dict(schema=model_schema, fuse_epipolar=use_epipolar, model=model.state_dict(),
                                input_shape=shape, dataset_sha256=sha(args.output / 'dataset/manifest.json'))
                if native:
                    metadata.update(input_height=shape[0], input_width=shape[1], fit_scope_sha256=_native_fit_scope(ds_manifest))
                torch.save(metadata, checkpoint)
        run.append(dict(mode=kind, validation_loss=best, checkpoint=checkpoint.name,
                        checkpoint_sha256=sha(checkpoint), elapsed_s=perf_counter() - begin,
                        train_frames=len(train_data['rgb']), validation_frames=len(val_data['rgb'])))
    receipt = args.output / ('fit.json' if args.mode is None else f'fit-{args.mode}.json')
    receipt.write_text(json.dumps(run, indent=2) + '\n')


def _metric(points_m, truth):
    if points_m is None:
        return None
    segment = np.diff(truth, axis=0)
    length2 = np.maximum((segment * segment).sum(axis=-1), 1e-12)
    delta = points_m[:, None] - truth[None, :-1]
    along = np.clip((delta * segment).sum(-1) / length2, 0., 1.)
    return float(1000 * np.linalg.norm(delta - along[..., None] * segment, axis=-1).min(-1).mean())


def _percentiles(values):
    return dict(p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                samples=len(values)) if values else dict(p50=None, p95=None, samples=0)


def _record_error(row, observation, truth, points):
    wire, peg = observation.wire, observation.peg
    bore = observation.bores[0] if observation.bores else None
    if wire.valid:
        row['centerline'].append(_metric(wire.points_m, truth))
        row['visible_length_m'].append(wire.visible_length_m)
    if wire.tip_valid:
        row['tip'].append(float(1000 * np.linalg.norm(wire.tip_m - truth[-1])))
    if peg is not None and peg.valid:
        row['peg'].append(float(1000 * np.linalg.norm(peg.center_m - points[:2].mean(axis=0))))
        row['peg_length'].append(float(1000 * abs(peg.length_m - np.linalg.norm(points[1] - points[0]))))
        row['peg_locked'] += int(peg.temporal_samples >= 7)
    if wire.valid and wire.tip_valid and peg is not None and peg.valid and bore is not None and bore.valid:
        row['fully_observed'] += 1
    if bore is not None and bore.valid:
        row['bore'].append(float(1000 * np.linalg.norm(bore.center_m - points[2:].mean(axis=0))))
        if bore.axial_thickness_m is not None:
            row['bore_thickness'].append(float(
                1000 * abs(bore.axial_thickness_m - np.linalg.norm(points[3] - points[2]))))
        row['bore_locked'] += int(bore.temporal_samples >= 7)


def _empty_metrics():
    return dict(centerline=[], tip=[], peg=[], bore=[], visible_length_m=[],
                peg_length=[], bore_thickness=[], peg_locked=0, bore_locked=0, fully_observed=0)


def _means(metrics, frames):
    row = {}
    for key, values in metrics.items():
        if isinstance(values, list):
            suffix = '' if key == 'visible_length_m' else '_mae_mm'
            row[key + suffix] = float(np.mean(values)) if values else None
            row[key + '_valid_frames'] = len(values)
            if key in ('centerline', 'tip', 'peg', 'bore'):
                row[key + '_within_5mm_frames'] = sum(error <= 5. for error in values)
                if key == 'centerline':
                    row[key + '_within_8mm_frames'] = sum(error <= 8. for error in values)
        else:
            row[key + '_frames'] = values
    row['frames'] = frames
    return row


def _gpu_processes():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not device.startswith('GPU-') or ',' in device:
        return []
    query = subprocess.run(['nvidia-smi', '-i', device, '--query-compute-apps=pid,used_gpu_memory',
                            '--format=csv,noheader,nounits'], text=True, capture_output=True, check=False)
    return query.stdout.strip().splitlines() if query.returncode == 0 else []



def evaluate(args):
    import torch
    from dh116.physics.routing_perception import (
        BoreFitPrior, RoutedStereoEstimator, RoutingStereoTemporalFilter, load_stereo_dlo,
    )
    from dh116.physics.stereo_dlo_net import DLO_CHECKPOINT_SCHEMA, DLO_CHECKPOINT_SCHEMA_V2
    from dh116.physics.vision import StereoCalibration

    cv2.setNumThreads(1)
    manifest = validate_manifest(args.output)
    native = manifest['schema'] == NATIVE_SCHEMA
    ds_sha = sha(args.output / 'dataset/manifest.json')
    cal = None if native else calibration()
    shape = [manifest['height'], manifest['width']]
    if not native and cal.to_dict() != manifest['calibration']:
        raise ValueError('evaluation calibration differs from generated scene calibration')
    models = {}
    for kind in ('single_view_heads', 'stereo'):
        checkpoint = (args.checkpoint_dir or args.output) / f'{kind}.pt'
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        expected_schema = DLO_CHECKPOINT_SCHEMA_V2 if native else DLO_CHECKPOINT_SCHEMA
        fit_proof = (state.get('fit_scope_sha256') == _native_fit_scope(manifest) if native
                     else state.get('dataset_sha256') == ds_sha)
        if (state['schema'] != expected_schema or not fit_proof
                or state['input_shape'] != shape or state['fuse_epipolar'] != (kind == 'stereo')):
            raise ValueError(f'incompatible {kind} training proof')
        models[kind] = load_stereo_dlo(checkpoint, device=args.device)
    on_cuda = torch.device(args.device).type == 'cuda'
    inventory = _gpu_processes() if on_cuda else []
    results = {}
    calibrations = set()
    estimator_cache = {}
    prior = BoreFitPrior('bore_0', (0.514621, 0.480, .575), measure_thickness=True) if native else BoreFitPrior(
        'bore_0', (.195, -.030, .65), forward_hint_xyz=(0., 0., 1.), measure_thickness=True)
    priors = (prior,)
    lo, hi = ((.45, 1.8) if native else (.35, 1.1))
    workspace = ((.15, -.78, .24), (.96, .80, 1.05)) if native else None
    with torch.inference_mode():
        for split in STAGES:
            data = load_split(args.output, split, manifest=manifest)
            obs = {key: _empty_metrics() for key in ('color_markers', *models)}
            timings = {key: [] for key in obs}
            temporal = RoutingStereoTemporalFilter(priors)
            n = len(data['rgb']) if args.eval_frames is None else min(len(data['rgb']), args.eval_frames)
            warmup = torch.from_numpy(np.array(data['rgb'][0:1])).to(args.device).float().div_(255.)
            for model in models.values():
                for _ in range(12):
                    model(warmup)
            if on_cuda:
                torch.cuda.synchronize(args.device)
            for frame_index in range(n):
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
                        kind: RoutedStereoEstimator(cal, near_m=lo, far_m=hi, bore_priors=priors,
                                                    workspace_bounds_m=workspace, observe_compact_peg=True,
                                                    markerless_model=model)
                        for kind, model in (('color_markers', None), *models.items())
                    }
                estimates = estimator_cache[calibration_key]
                truth, xyz = data['wire_truth'][frame_index], data['fixture_truth'][frame_index]
                raw = np.array(data['rgb'][frame_index:frame_index + 1])
                for kind, estimator in estimates.items():
                    begin = perf_counter()
                    rgb = torch.from_numpy(raw).float().div_(255.)
                    detected = estimator.estimate(rgb[:, 0], rgb[:, 1])[0]
                    if kind == 'stereo':
                        detected = temporal.update(detected, timestamp_s=float(data['frame'][frame_index]) / 60.,
                                                   trial=int(data['scene_id'][frame_index]))
                    timings[kind].append(1000 * (perf_counter() - begin))
                    _record_error(obs[kind], detected, truth, xyz)
            results[split] = {key: dict(**_means(value, n), rgb_to_3d_ms=_percentiles(timings[key]))
                              for key, value in obs.items()}
            print(split, json.dumps(results[split], ensure_ascii=False), flush=True)
    after = _gpu_processes() if on_cuda else []
    isolated = bool(after) and all(line.split(',')[0].strip() == str(os.getpid()) for line in inventory + after)
    schema = 'dh116-native-markerless-benchmark-v1' if native else 'dh116-synthetic-markerless-benchmark-v1'
    report = dict(schema=schema, dataset_manifest_sha256=ds_sha,
                  calibration_sha256=sorted(calibrations) if native else cal.sha256,
                  source_sha256=sha(Path(__file__)),
                  network_sha256=sha(Path('src/dh116/physics/stereo_dlo_net.py')),
                  perception_sha256=sha(Path('src/dh116/physics/routing_perception.py')),
                  checkpoint_sha256={k: sha((args.checkpoint_dir or args.output) / f'{k}.pt') for k in models},
                  checkpoint_bytes={k: ((args.checkpoint_dir or args.output) / f'{k}.pt').stat().st_size for k in models},
                  evaluation_domain=manifest['simulator'],
                  timing_gpu=torch.cuda.get_device_name() if on_cuda else None,
                  isolated_gpu=isolated, rgb_to_3d_scope='uint8 RGB pair to returned calibrated observation, includes temporal update',
                  gpu_processes_before=inventory, gpu_processes_after=after, benchmark_pid=os.getpid(),
                  modes=dict(color_markers='original RGB thresholds and marker pose fitting',
                             single_view_heads='shared independent per-eye neural heads and stereo triangulation',
                             stereo='two-scale epipolar fusion and calibrated reconstruction with temporal lock'),
                  conditions=results)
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
                                           'stages': entry['stages'], 'depth_occlusion_frames': entry['depth_occlusion_frames']}
                                    for split, entry in manifest['splits'].items()}
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

def benchmark(args):
    import torch
    from dh116.physics.routing_perception import load_stereo_dlo

    if torch.device(args.device).type != 'cuda':
        raise ValueError('forward latency benchmark requires a CUDA device')
    manifest = validate_manifest(args.output)
    arrays = {split: load_split(args.output, split, manifest=manifest)['rgb'][:120]
              for split in STAGES}
    inventory_before = _gpu_processes()
    record = {}
    with torch.inference_mode():
        for kind in ('single_view_heads', 'stereo'):
            model = load_stereo_dlo((args.checkpoint_dir or args.output) / f'{kind}.pt', device=args.device)
            for split, raw in arrays.items():
                views = torch.from_numpy(np.array(raw, copy=True)).to(args.device).float().div_(255.)
                for _ in range(25):
                    model(views[:1])
                start = [torch.cuda.Event(enable_timing=True) for _ in range(len(views))]
                end = [torch.cuda.Event(enable_timing=True) for _ in range(len(views))]
                torch.cuda.synchronize(args.device)
                for i in range(len(views)):
                    start[i].record()
                    model(views[i:i + 1])
                    end[i].record()
                torch.cuda.synchronize(args.device)
                record.setdefault(split, {})[kind] = _percentiles(
                    [float(a.elapsed_time(b)) for a, b in zip(start, end, strict=True)])
    inventory_after = _gpu_processes()
    admitted = bool(inventory_after) and all(
        row.split(',')[0].strip() == str(os.getpid()) for row in inventory_before + inventory_after)
    report = dict(schema='dh116-stereo-dlo-forward-latency-v1', isolated_gpu=admitted, device=torch.cuda.get_device_name(),
                  dataset_manifest_sha256=sha(args.output / 'dataset/manifest.json'),
                  checkpoint_sha256={kind: sha((args.checkpoint_dir or args.output) / f'{kind}.pt')
                                     for kind in ('single_view_heads','stereo')},
                  gpu_processes_before=inventory_before, gpu_processes_after=inventory_after, pid=os.getpid(),
                  measurement='CUDA events on calibrated BCHW float pair prepared on-device',
                  per_condition_ms=record)
    (args.output / 'latency.json').write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'import-native', 'fit', 'evaluate', 'benchmark'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-root', type=Path)
    parser.add_argument('--training-only', action='store_true')
    parser.add_argument('--checkpoint-dir', type=Path)
    parser.add_argument('--native-run', action='append', default=[])
    parser.add_argument('--seed', type=int, default=24)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--train-frames', type=int, default=1800)
    parser.add_argument('--validation-frames', type=int, default=120)
    parser.add_argument('--test-sequences', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--lr', type=float, default=.0012)
    parser.add_argument('--eval-frames', type=int)
    parser.add_argument('--mode', choices=('single_view_heads', 'stereo'))
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--fixture-disparity', action='store_true')
    parser.add_argument('--warm-checkpoints', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if min(args.workers, args.train_frames, args.validation_frames, args.test_sequences, args.epochs, args.batch) < 1:
        parser.error('positive sizes and step budgets are required')
    args.output.mkdir(parents=True, exist_ok=True)
    {'generate': generate, 'import-native': import_native, 'fit': fit, 'evaluate': evaluate, 'benchmark': benchmark}[args.command](args)


if __name__ == '__main__':
    main()
