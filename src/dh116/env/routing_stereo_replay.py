"""Render paired native RGB and depth from sealed routing poses, without a controller."""

from collections import Counter
import json
from time import perf_counter

import numpy as np

from dh116.env.cameras import rod_preview_mesh, routing_wide_stereo_calibration
from dh116.env.contracts import PROJECT_ROOT, MIMIC, runti_io__file_sha256 as sha
from dh116.env.contracts import runti_io__digest as digest
from dh116.env.routing import (
    author_routing_fixtures_usd, author_routing_stereo_dataset_visuals,
    preset_routing_boards, random_routing_micro_board,
)
from dh116.physics.bore import measure_bore_threading


REPLAY_SCHEMA = 'dh116-isaac-routing-stereo-replay-v1'
REPLAY_BACKEND = 'isaac45_rtx_paired_pose_replay'
_PHASES = {
    'tabletop': ('pickup_descend', 'pickup_tactile_close'),
    'handoff': ('pickup_raise_for_power', 'airborne_power_wrap', 'dual_handoff_lift'),
    'peg': ('terminal_regrasp', 'whole_wire_lift', 'route_peg'),
    'bore_entry': ('thread_send',),
    'exit': ('thread_bypass', 'thread_pull'),
    'receive': ('thread_receive',),
}


def replay_ticks(stages, budget):
    """Sample by manipulation phase so long idle segments do not dominate."""
    eligible = [np.flatnonzero(np.isin(stages, values)) for values in _PHASES.values()]
    eligible = [indices for indices in eligible if indices.size]
    if not eligible or budget < len(eligible):
        raise ValueError('each manipulation phase needs a nonempty sample budget')
    total = min(budget, sum(len(indices) for indices in eligible))
    counters = [0] * len(eligible)
    for _ in range(total):
        target = min((i for i, indices in enumerate(eligible) if counters[i] < len(indices)),
                     key=lambda i: (counters[i], i))
        counters[target] += 1
    return sorted(int(tick) for indices, count in zip(eligible, counters, strict=True)
                  for tick in indices[np.linspace(0, len(indices)-1, count, dtype=int)])


def _rigid(rotation, translation):
    matrices = np.broadcast_to(np.eye(4), (*rotation.shape[:-2], 4, 4)).copy()
    matrices[..., :3, :3] = rotation
    matrices[..., :3, 3] = translation
    return matrices


def _rigid_pose(poses):
    from scipy.spatial.transform import Rotation

    return _rigid(Rotation.from_quat(poses[..., [4, 5, 6, 3]]).as_matrix(), poses[..., :3])


def _recorded_hand(stage, prefix, side, poses, angles, exact):
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation

    asset_dir = PROJECT_ROOT/'assets/fixed_dual_panda_dh116_v1/dependencies'
    asset, = asset_dir.glob(f'*DH116_{side}.usd')
    hand = UsdGeom.Xform.Define(stage, f'{prefix}/{side}Hand')
    hand.GetPrim().GetReferences().AddReference(str(asset))
    ops = {}
    joints = []

    def local(position, quat):
        return _rigid(Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix(), position)

    for prim in Usd.PrimRange(hand.GetPrim()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            ops[prim.GetName()] = xf.AddTransformOp(opSuffix='RecordedPose')
            xf.SetResetXformStack(True)
            collision = prim.GetChild('collisions')
            if collision:
                UsdGeom.Imageable(collision).MakeInvisible()
        kind = UsdPhysics.RevoluteJoint if prim.IsA(UsdPhysics.RevoluteJoint) else UsdPhysics.FixedJoint
        if prim.IsA(kind):
            joint = kind(prim)
            first, second = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if first and second:
                joints.append((prim.GetName(), first[0].name, second[0].name,
                               local(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                               np.linalg.inv(local(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())),
                               joint.GetAxisAttr().Get() if kind is UsdPhysics.RevoluteJoint else None))
    fields = ('finger11', 'finger12', 'finger21', 'finger31', 'finger41', 'finger51')
    q = dict(zip(fields, angles.T, strict=True))
    for follower, master, scale, offset in MIMIC:
        q[follower] = scale*q[master]+offset
    matrices = {'base_link': _rigid_pose(poses)}
    while joints:
        unresolved = []
        for name, parent, child, before, after, axis in joints:
            if parent not in matrices:
                unresolved.append((name, parent, child, before, after, axis))
                continue
            motion = np.eye(4)
            if axis is not None:
                vector = np.eye(3)['XYZ'.index(axis)]
                rotation = Rotation.from_rotvec(q[name][:, None]*vector).as_matrix()
                motion = _rigid(rotation, np.zeros((len(angles), 3)))
            matrices[child] = matrices[parent] @ before @ motion @ after
        if len(unresolved) == len(joints):
            raise ValueError('recorded hand joint tree is disconnected')
        joints = unresolved
    if set(ops) != set(matrices):
        raise ValueError('recorded hand rigid links do not match the asset')
    matrices.update(exact)
    return ops, matrices


def _render(source, output, trace, ticks, long_samples, board, attempt, original, cal, profile, *, studio, precheck, placement):
    import carb.settings
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    from dh116.physics.vision import usd_aperture_offsets

    stage = omni.usd.get_context().get_stage()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    prefix, scope = '/World/Lane', '/World/Visuals'
    table_reference = json.loads((PROJECT_ROOT/'configs/tasks/pinch_reference.json').read_bytes())['reference_layout']
    table = UsdGeom.Cube.Define(stage, f'{prefix}/Table')
    table.CreateSizeAttr(1.)
    table.AddTranslateOp().Set(Gf.Vec3d(*table_reference['table_center']))
    table.AddScaleOp().Set(Gf.Vec3d(*table_reference['table_size']))
    author_routing_fixtures_usd(stage, prefix, board.to_support_scene_dict(), placement, {'mu_s': .8, 'mu_k': .7})
    source_ticks = np.array([*ticks,*long_samples])
    right = trace['right_mesh_poses_wxyz'][source_ticks].copy()
    pad = trace['right_pad_sites_m'][source_ticks,:2].mean(1)
    wrist = trace['wrist_poses_wxyz'][source_ticks].copy()
    wires = trace['wire_nodes_m'][source_ticks].astype(np.float64)
    wrist[..., :3] += placement
    pad += placement
    right[..., :3] += placement
    wires += placement
    target_index = round(.9 * (wires.shape[1]-1))
    for frame in range(len(ticks), len(source_ticks)):
        shift = wires[frame,target_index]-pad[frame]
        wrist[frame,1,:3] += shift
        right[frame,:,:3] += shift
    exact = {name.split('.')[-1]:_rigid_pose(right[:, i]) for i, name in enumerate(trace['right_mesh_names'])}
    poses = [
        _recorded_hand(stage, prefix, side, wrist[:,i], trace[f'{side}_active_joint_measured_rad'][source_ticks],
                       exact if side == 'right' else {})
        for i, side in enumerate(('left','right'))
    ]
    visuals = author_routing_stereo_dataset_visuals(
        stage, (prefix,), (np.zeros(3),), scope, original['profile'], original['seed'], studio=studio,
        board=board, fixture_offset=placement,
    )
    material = UsdShade.Material.Define(stage, f'{scope}/WireMaterial')
    shader = UsdShade.Shader.Define(stage, f'{scope}/WireMaterial/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*visuals['cable_rgb']))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.56)
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    material = visuals.pop('wire_material', material)

    radius = float(attempt['bundle_meta']['wire_radius_m'])
    wire = UsdGeom.Mesh.Define(stage, f'{scope}/Wire')
    wire.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    wire.CreateDoubleSidedAttr(True)
    points, faces = rod_preview_mesh(wires[0], radius, sides=12)
    wire.CreateFaceVertexCountsAttr([len(face) for face in faces])
    wire.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    position_attr = wire.CreatePointsAttr()
    extent_attr = wire.CreateExtentAttr()
    UsdShade.MaterialBindingAPI.Apply(wire.GetPrim()).Bind(material)

    size = (cal.width, cal.height)
    matrices = np.stack((cal.K_left.numpy(), cal.K_right.numpy()))
    transforms = np.stack((cal.T_world_left.numpy(), cal.T_world_right.numpy()))
    settings = carb.settings.get_settings()
    from dh116.env.routing import configure_routing_studio_renderer, ROUTING_STUDIO_CLIP_M

    active_renderer = configure_routing_studio_renderer(settings)
    active_renderer['camera_clip_readback_m'] = {}
    rep.orchestrator.set_capture_on_play(False)
    channels = []
    for i, side in enumerate(('Left','Right')):
        camera = UsdGeom.Camera.Define(stage, f'/World/{side}')
        k = matrices[i]
        physical_focal = 24.
        camera.CreateFocalLengthAttr(physical_focal)
        camera.CreateHorizontalApertureAttr(size[0]*physical_focal/k[0,0])
        camera.CreateVerticalApertureAttr(size[1]*physical_focal/k[1,1])
        offset_x,offset_y = usd_aperture_offsets(k, *size, physical_focal)
        camera.CreateHorizontalApertureOffsetAttr(offset_x)
        camera.CreateVerticalApertureOffsetAttr(offset_y)
        camera.CreateClippingRangeAttr(Gf.Vec2f(*ROUTING_STUDIO_CLIP_M))
        active_renderer['camera_clip_readback_m'][side.lower()] = list(camera.GetClippingRangeAttr().Get())
        usd = transforms[i] @ np.diag([1.,-1.,-1.,1.])
        camera.AddTransformOp().Set(Gf.Matrix4d(*usd.T.reshape(-1).tolist()))
        product = rep.create.render_product(str(camera.GetPath()), size)
        rgb = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
        depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane', device='cpu')
        rgb.attach([product])
        depth.attach([product])
        channels.append((product,rgb,depth))

    peg, bore = board.pegs[0], board.bores[0].bore
    peg_center, bore_center = np.asarray(peg.center_m)+placement, np.asarray(bore.center_m)+placement
    peg_delta = np.array([peg.half_length_m,0.,0.])
    bore_delta = bore.axial_thickness_m*.5*bore.frame[:,1]
    journal = []
    data = output/'native/stereo_dataset'
    data.mkdir(parents=True)
    trajectory_sha256 = sha(source/'trajectory_lane0.npz')
    counter = 0
    previous_wire = None
    previous_pair = None
    timing = []
    try:
        for frame, tick in enumerate(source_ticks):
            node_positions = wires[frame]
            points,_ = rod_preview_mesh(node_positions,radius,sides=12)
            with Sdf.ChangeBlock():
                for ops, values in poses:
                    for name,op in ops.items():
                        op.Set(Gf.Matrix4d(*values[name][frame].T.reshape(-1).tolist()))
                extent_attr.Set(Vt.Vec3fArray.FromNumpy(np.stack((points.min(0),points.max(0)))))
            # Relabeling the mesh ring vertices forces the RTX deformation
            # buffer to refresh during the second draw without moving the rod.
            started = perf_counter()
            for phase in (0,1):
                ring = np.roll(points.reshape(-1,12,3),phase,axis=1).reshape(-1,3).copy()
                position_attr.Set(Vt.Vec3fArray.FromNumpy(ring))
                counter += 1
                settings.set_float('/rtx/animationTime',float(counter))
                rep.orchestrator.step(rt_subframes=1,pause_timeline=True,delta_time=0.)
            images = np.stack([np.asarray(color.get_data())[...,:3].copy() for _,color,_ in channels])
            depths = np.stack([np.squeeze(np.asarray(depth.get_data())).copy() for _,_,depth in channels])
            timing.append(1e3 * (perf_counter() - started))
            if images.shape != (2,cal.height,cal.width,3) or images.dtype != np.uint8 or (
                depths.shape != (2,cal.height,cal.width) or (np.isfinite(depths).sum((1,2)) < 10000).any()
            ):
                raise ValueError(f'incomplete calibrated RGB/depth capture at tick {tick}')
            if previous_wire is not None and np.max(abs(previous_wire-node_positions)) > .004 and np.array_equal(
                previous_pair,images
            ):
                raise ValueError(f'Both RGB eyes are stale at tick {tick}')
            previous_wire,previous_pair = node_positions,images
            landmarks = np.stack((node_positions[-1],peg_center-peg_delta,peg_center+peg_delta,
                                  bore_center-bore_delta,bore_center+bore_delta))
            name=f'view_{frame:08d}.npz'
            np.savez(data/name,rgb=images,wire_world=node_positions,landmarks_world=landmarks,
                     K=matrices,T_world_optical=transforms,radius_m=radius,depth_m=depths)
            stage_name=str(trace['stage'][tick])
            journal.append(dict(file=name,sha256=sha(data/name),trial=0,lane=0,window=int(tick),stage=stage_name,
                                state_sha256=digest({'wire':node_positions.tolist(),'wrist':wrist[frame].tolist()}),
                                physical_trajectory_sha256=trajectory_sha256,
                                archived_time_s=float(trace['time_s'][tick]),
                                capture_id=counter,calibration_sha256=cal.sha256,
                                sample_kind='long_overhang_pose_replay' if frame>=len(ticks)
                                else 'unaltered_native_pose_replay'))
            if (frame+1)%25==0:
                print('CAPTURE',output.name,frame+1,len(source_ticks),flush=True)
        (data/'frames.jsonl').write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in journal))
        manifest=dict(schema=REPLAY_SCHEMA,backend=REPLAY_BACKEND,split=original['split'],
                      profile=original['profile'],seed=attempt['seed'],frames=len(journal),
                      stage_counts=dict(Counter(row['stage'] for row in journal)),
                      sample_counts=dict(Counter(row['sample_kind'] for row in journal)),
                      frames_sha256=sha(data/'frames.jsonl'),source_attempt_sha256=sha(output/'attempt.json'),
                      calibration=cal.to_dict(),calibration_sha256=cal.sha256,rig_profile=profile)
        if studio:
            manifest['studio_sha256'] = visuals['studio_sha256']
            manifest['studio_renderer'] = active_renderer
            manifest['studio_dressing'] = visuals
        if precheck:
            capture = np.asarray(timing[min(3, len(timing)-1):])
            (output/'capture-timing.json').write_text(json.dumps(dict(
                samples=len(capture), pairs_per_s=1000./float(capture.mean()),
                capture_p95_ms=float(np.percentile(capture,95)), studio_sha256=visuals.get('studio_sha256')
            ), indent=2)+'\n')
        (data/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('SEALED',data,len(journal),flush=True)
    finally:
        # Both render products share synthetic-data dependency nodes. Detach
        # both eyes before destroying either product, as in the live reader.
        for product,rgb,depth in reversed(channels):
            depth.detach(product.path)
            rgb.detach(product.path)
        for product,_,_ in channels:
            product.destroy()
        rep.orchestrator.stop()


def capture_archived_stereo(source, output, *, gpu, frames, long_overhang_samples, studio=False, precheck=False):
    from dh116.env.lifecycle import native_gpu_lock

    if output.exists():
        raise FileExistsError(output)
    attempt = json.loads((source/'attempt.json').read_bytes())
    source_manifest = source/'native/stereo_dataset/manifest.json'
    original = json.loads(source_manifest.read_bytes())
    if original['source_attempt_sha256'] != sha(source/'attempt.json'):
        raise ValueError('native archive manifest does not bind the selected attempt')
    if original['split'] != 'train' and long_overhang_samples:
        raise ValueError('pose-augmented overhang frames are training-only')
    if attempt['micro_seed'] is None:
        board = preset_routing_boards()[attempt['board']]
    else:
        board = random_routing_micro_board(
            attempt['micro_seed'], fixture_count=attempt['micro_fixtures'],
            angle_profile=attempt['micro_angle_profile'],
            randomize_board_size=attempt.get('micro_randomize_board_size',False),
        )
    if len(board.pegs)!=1 or len(board.bores)!=1 or digest(board.to_support_scene_dict()) != attempt['board_spec_sha256']:
        raise ValueError('archive is not a sealed single-peg, single-bore scene')
    trace_path=source/'trajectory_lane0.npz'
    native_result = source/'native/result.json'
    acquisition = json.loads(native_result.read_bytes()).get('acquisition', {})
    if acquisition.get('trajectory_lane0_sha256') != sha(trace_path):
        raise ValueError('native receipt does not seal the selected archived trajectory')
    with np.load(trace_path,allow_pickle=False) as archive:
        trace = {name: archive[name] for name in archive.files if not name.startswith('pickup_sdk')}
    if len(trace['time_s']) != len(trace['right_mesh_poses_wxyz']):
        raise ValueError('archive must provide measured hand poses for each tick')
    picks=replay_ticks(trace['stage'],frames)
    bore=board.bores[0].bore
    long_samples=[]
    if long_overhang_samples:
        for tick in np.flatnonzero(trace['stage']=='thread_send'):
            score=measure_bore_threading(trace['wire_nodes_m'][tick],bore,
                                         wire_radius_m=attempt['bundle_meta']['wire_radius_m'])
            if score['threaded'] and .026 <= score.get('exposed_past_exit_face_m',0.) <= .055:
                long_samples.append(tick)
        if long_samples:
            long_samples=np.asarray(long_samples)[np.linspace(
                0,len(long_samples)-1,min(long_overhang_samples,len(long_samples)),dtype=int)].tolist()
    calibration,profile=routing_wide_stereo_calibration()
    placement = np.zeros(3)
    if studio and not precheck and original['profile'] == 'compact_markerless':
        # Reposition the archived single-board layout as a rigid assembly.
        placement[1] = .011 * ((int(attempt['seed']) % 5) - 2)
    output.mkdir(parents=True)
    provenance=dict(source_attempt=str((source/'attempt.json').resolve()),source_attempt_sha256=sha(source/'attempt.json'),
                    source_manifest=str(source_manifest.resolve()),source_manifest_sha256=sha(source_manifest),
                    source_native_result=str(native_result.resolve()),source_native_result_sha256=sha(native_result),
                    trajectory=str(trace_path.resolve()),trajectory_sha256=sha(trace_path),
                    seed=attempt['seed'],board=attempt['board'],board_spec_sha256=attempt['board_spec_sha256'],
                    micro_seed=attempt['micro_seed'],micro_fixtures=attempt['micro_fixtures'],
                    micro_angle_profile=attempt['micro_angle_profile'],
                    micro_randomize_board_size=attempt.get('micro_randomize_board_size',False),
                    controller_executed=False,pose_augmentation_training_only=True,physical_gpu=gpu,
                    replay_implementation_sha256=sha(__file__),
                    replay_placement_offset_m=placement.tolist())
    replay_attempt=output/'attempt.json'
    replay_attempt.write_text(json.dumps(provenance,indent=2)+'\n')
    with native_gpu_lock(gpu,min_free_mib=8192):
        from isaacsim import SimulationApp

        app=SimulationApp(dict(headless=True,active_gpu=None,physics_gpu=0,multi_gpu=False,max_gpu_count=1,
                               sync_loads=True,renderer='RayTracedLighting'))
        try:
            _render(source,output,trace,picks,long_samples,board,attempt,original,calibration,profile,
                    studio=studio, precheck=precheck, placement=placement)
        except BaseException:
            import traceback

            traceback.print_exc()
            raise
        finally:
            app.close()
    return 0
