"""Validate a scene bundle or materialize an anatomical placement from its pinned source."""

import argparse
import hashlib
import json
from pathlib import Path

from dh116.env.contracts import ProjectPaths
from dh116.env.scene import (
    ANATOMICAL_SCENE_VERSION,
    POWER_THUMB_LINKS,
    anatomical_hand_axes,
    anatomical_scene_inputs,
    load_anatomical_reference,
    load_scene_inputs,
    read_surface,
)


def prepare_power_thumb_scene(source, output, root):
    '''Bake the existing convex thumb colliders into the Power wire route.'''
    import numpy as np
    from pxr import Usd
    from scipy.spatial import ConvexHull
    from ropesim.sdf import bake_mesh

    data = json.loads(source.read_text())
    if data['schema'] != 'dh116-materialized-scene-v1' or data['grasp'] != 'power':
        raise ValueError('thumb baking requires a materialized Power source scene')
    with np.load(source.with_name('arrays.npz'), allow_pickle=False) as stored:
        arrays = dict(stored)

    def resolve(value):
        return arrays[value['__array__']] if isinstance(value, dict) else value

    def put(label, value):
        value = np.asarray(value, dtype=np.float32)
        arrays[label] = value
        return {'__array__': label, 'dtype': value.dtype.str, 'shape': list(value.shape)}

    plan = data['archive']['mesh_plan']
    receipt = data['reset']
    margin = float(plan['cfg']['table']['sdf_margin_m'])
    spacing = 0.0005
    for side, asset in data['assets'].items():
        stage = Usd.Stage.Open(str(root / asset))
        root_prim = stage.GetDefaultPrim().GetPath()
        hand = receipt['hands'][side]
        thumb_pad = plan['bindings'][f'{side}.finger14_link']
        template = next(row for row in plan['entries'] if row['name'] == f'{side}.finger14_link')
        for link in POWER_THUMB_LINKS:
            label = f'{side}.{link}'
            surface = read_surface(stage, str(root_prim.AppendChild(link)))
            if surface['collision_approximation'] != 'convexHull':
                raise ValueError(f'{label} has an unsupported collider approximation')
            shape = np.asarray(surface['points_body'])
            hull = ConvexHull(shape)
            triangles = hull.simplices.copy()
            a, b, c = shape[triangles].transpose((1, 0, 2))
            reverse = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
            triangles[reverse] = triangles[reverse][:, (0, 2, 1)]
            grid = bake_mesh(shape, triangles, spacing, margin, device='cpu')
            array_values = put(f'{label}.sdf', grid.values)
            array_origin = put(f'{label}.origin', grid.origin)
            index = hand['body_names'].index(link)
            pose = resolve(hand['body_poses_xyzw'])[0, index]
            receipt['pad_poses_xyzw'][label] = [
                put(f'{label}.position', pose[:3]), put(f'{label}.rotation', pose[3:])]
            basis = surface['geometry_sha256']
            plan['bindings'][label] = dict(
                **{key: thumb_pad[key] for key in ('source_usd_sha256', 'frame', 'unit')},
                side=side, body_name=link, body_index=index, prim_path=hand['link_paths'][0][index],
                source_geometry_sha256=basis, capture_sha256=basis,
                sdf_sha256=hashlib.sha256(grid.origin.tobytes() + grid.values.tobytes()).hexdigest())
            plan['entries'].append(dict(template, name=label, values=array_values,
                                         origin=array_origin, spacing=grid.spacing))
    plan['sha256'] = hashlib.sha256(json.dumps({key: value for key, value in plan.items()
                                               if key != 'sha256'}, sort_keys=True).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name('arrays.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    data['arrays_sha256'] = hashlib.sha256(output.with_name('arrays.npz').read_bytes()).hexdigest()
    with output.open('xb') as stream:
        stream.write((json.dumps(data, indent=2, allow_nan=False) + '\n').encode())
    return hashlib.sha256(output.read_bytes()).hexdigest()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument('--anatomical-output', type=Path)
    destination.add_argument('--power-wrap-output', type=Path)
    parser.add_argument('--source-stations', nargs=2, type=int, metavar=('LEFT', 'RIGHT'))
    parser.add_argument('--reference-sha256')
    args = parser.parse_args()
    paths = ProjectPaths()
    source = paths.file(args.manifest)
    data = load_scene_inputs(source, args.sha256)
    result = dict(grasp=data['grasp'], scene_sha256=data['manifest_sha256'],
                  mesh_count=len(data['archive']['mesh_plan']['entries']),
                  qualification=data['qualification'])
    if args.power_wrap_output is not None:
        output = paths.output(args.power_wrap_output)
        result.update(scene_sha256=prepare_power_thumb_scene(source, output, paths.root),
                      mesh_count=result['mesh_count'] + 4)
    elif args.anatomical_output is None:
        if args.source_stations is not None or args.reference_sha256 is not None:
            parser.error('placement inputs require --anatomical-output')
    else:
        if args.source_stations is None or args.reference_sha256 is None:
            parser.error('anatomical placement requires --source-stations and --reference-sha256')
        spec = dict(schema=ANATOMICAL_SCENE_VERSION, grasp=data['grasp'],
                    source_scene=dict(path=str(source.relative_to(paths.root)), sha256=args.sha256),
                    source_station_nodes=args.source_stations, reference_sha256=args.reference_sha256)
        scene = anatomical_scene_inputs(data, spec, root=paths.root)
        reference = load_anatomical_reference(data['grasp'], args.reference_sha256, root=paths.root)
        axes = {}
        for i, side in enumerate(('left', 'right')):
            asset = paths.file(scene['assets'][side])
            poses = (scene['authored_seed']['reset_root_pose_w'][i], reference['root_pose_wxyz'][i])
            axes[side] = {}
            for name, pose in zip(('reset', 'goal'), poses, strict=True):
                longitudinal, thumb = anatomical_hand_axes(asset, pose)
                if longitudinal[0] >= 0 or (thumb[1] <= 0 if side == 'left' else thumb[1] >= 0):
                    raise ValueError(f'original {side} {name} pose has incompatible anatomical axes')
                axes[side][name] = dict(longitudinal=longitudinal.tolist(), thumb_side=thumb.tolist())
        output = paths.output(args.anatomical_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(spec, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')
        with output.open('xb') as stream:
            stream.write(raw)
        result.update(scene_sha256=hashlib.sha256(raw).hexdigest(),
                      authored_seed_sha256=scene['authored_seed']['sha256'],
                      anatomical_placement=scene['anatomical_placement'], anatomy=axes)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
