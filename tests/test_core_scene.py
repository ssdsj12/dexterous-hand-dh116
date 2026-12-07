import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
import pytest

def test_current_speed_action_binds_wrist_z_feedback_and_keeps_observation_width():
    from dh116.env.contracts import ACTION_NAME, LEGACY_OBSERVATION_VERSION, bind_contract
    from dh116.env.contracts import state_contract, surfa_contr__validate_contract
    from dh116.env.contracts import verify_estimator_state_contract_file

    rates = dict(joint_rate_rad_s=1.2, wrist_rate_m_s=0.05, rotation_rate_rad_s=1.0)
    motion = dict(action=ACTION_NAME, action_size=24, observation_size=351,
                  observation_version=LEGACY_OBSERVATION_VERSION, policy_control=rates)
    contract = bind_contract(motion)
    assert surfa_contr__validate_contract(contract) is contract
    assert contract['observation_size'] == state_contract()['size'] == 371
    action = contract['surface_contract']['action']
    assert action['size'] == 24
    assert (action['joint_rate_rad_s'], action['translation_rate_m_s'],
            action['rotation_rate_rad_s']) == (1.2, 0.05, 1.0)
    wrist_z = next(row for row in contract['surface_contract']['feedback_fields']
                   if row['name'] == 'wrist_z_request')
    assert wrist_z['slice'] == [367, 369]
    assert wrist_z['scale'] == 0.05
    for row in state_contract()['dimensions'][367:369]:
        assert row['normalization'] == 'mean(task.actions[:,[14,17]]*0.05)/0.05'
    manifest = Path(__file__).resolve().parents[1] / 'configs/contracts/privileged_state.json'
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert verify_estimator_state_contract_file(manifest, manifest_sha) == manifest_sha
    with pytest.raises(ValueError, match='action scale mismatch'):
        bind_contract(dict(motion, policy_control=dict(rates, wrist_rate_m_s=0.01)))

def test_old_speed_action_cannot_resume_a_checkpoint_even_with_consistent_hashes():
    from dh116.env.contracts import make_contract, stere_contr__digest, stere_contr__validate_contract
    from dh116.env.contracts import surfa_contr__ACTION_CONTRACT

    current = make_contract('teacher', {})
    assert stere_contr__validate_contract(current) is current
    old_action = dict(surfa_contr__ACTION_CONTRACT, version='dh116-surface-motion24-v1',
                      joint_rate_rad_s=0.3, translation_rate_m_s=0.01, rotation_rate_rad_s=0.5)
    old_sha = stere_contr__digest(old_action)
    assert old_sha == '498cebedfe520cc2f6593b32776581c3da826ba95e4db441b7938d29176c55d9'
    old = dict(current, action_contract=old_action, action_contract_sha256=old_sha)
    old.pop('contract_sha256')
    old['contract_sha256'] = stere_contr__digest(old)
    with pytest.raises(ValueError, match='canonical action contract mismatch'):
        stere_contr__validate_contract(old)

def test_velocity_limit_readback_checks_every_lane_with_the_exact_configured_passive_cap():
    from types import SimpleNamespace

    import torch

    from dh116.env import scene
    from dh116.env.contracts import JOINTS, linea_coupl__ACTIVE
    from dh116.hand.kinematics import ANGULAR_JOINT_NAMES, JOINT_NAMES

    names = ANGULAR_JOINT_NAMES + JOINTS + JOINT_NAMES
    passive = 3.25
    speeds = [1.0 if name in ANGULAR_JOINT_NAMES else 0.10 if name in JOINT_NAMES
              else 1.2 if name in linea_coupl__ACTIVE else passive for name in names]
    velocities = torch.tensor(speeds).repeat(2, 1)
    view = SimpleNamespace(get_dof_max_velocities=lambda: velocities)
    hand = SimpleNamespace(joint_names=names, root_physx_view=view)
    receipt = scene.velocity_limits_readback((hand,), instances=2, passive_limit=passive)
    assert receipt['instances_per_hand'] == 2
    assert receipt['hands'][0]['joint_names'] == list(names)
    assert receipt['hands'][0]['max_velocity'] == pytest.approx(speeds)

    velocities[1, names.index('finger13')] = 3.0
    with pytest.raises(ValueError, match='simulator velocity limits differ'):
        scene.velocity_limits_readback((hand,), instances=2, passive_limit=passive)
    with pytest.raises(ValueError, match='at least 3.0'):
        scene.velocity_limits_readback((hand,), instances=2, passive_limit=2.97)

def test_measured_wrist_guard_accepts_speed_through_twelve_centimeters_per_second():
    import torch

    from dh116.hand.kinematics import transport_safe

    measured = torch.zeros((2, 2, 7))
    measured[..., 3] = 1.0
    velocity = torch.zeros((2, 2, 3))
    velocity[:, 0, 0] = torch.tensor([0.12, 0.1201])
    assert transport_safe(measured, measured, velocity).tolist() == [True, False]

def test_tensor_wrist_projection_reuses_checked_inputs_without_changing_targets():
    import torch

    from dh116.hand.kinematics import project_tensor_policy_wrist_targets

    seed = torch.zeros((2, 2, 7), dtype=torch.float64)
    seed[..., 3] = 1.0
    zero = seed.new_zeros((2, 2, 3))
    live = torch.tensor([True, False])
    inputs = dict(root_seed_w=seed, measured_base_w=seed, common_lift_offset_m=seed.new_zeros(2),
                  measured_clearance_m=seed.new_full((2, 2), 0.004),
                  palm_offsets_m=zero, requested_palm_offsets_m=zero + 0.012,
                  angles_rad=zero, requested_angles_rad=zero + 0.25, allowed=live, live=live)
    checked = project_tensor_policy_wrist_targets(**inputs)
    fast = project_tensor_policy_wrist_targets(**inputs, validate_values=False)
    assert checked.keys() == fast.keys()
    for name, expected in checked.items():
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(fast[name], expected, rtol=0, atol=0)
        else:
            assert fast[name] == expected
    with pytest.raises(ValueError, match='finite wrist inputs'):
        project_tensor_policy_wrist_targets(**dict(inputs, measured_base_w=seed + float('nan')))


@pytest.mark.parametrize('grasp,full_grasp', [('pinch', False), ('pinch', True),
                                            ('tripod', True), ('power', True)])
def test_task_scene_uses_original_hand_assets_on_anatomical_sides(grasp, full_grasp):
    from dh116.env.scene import anatomical_hand_axes, load_anatomical_reference, load_scene_inputs, load_task_scene

    archive, reset = load_task_scene(grasp, full_grasp=full_grasp)
    scene = archive.scene_inputs
    poses = scene['author_layout']['hand_roots']
    center = scene['author_layout']['wire_center']
    assert poses['left'][1] < center[1] < poses['right'][1]
    assert all(poses[side][0] > center[0] for side in ('left', 'right'))
    assert Path(scene['assets']['left']).name.endswith('DH116_left.usd')
    assert Path(scene['assets']['right']).name.endswith('DH116_right.usd')
    seed = archive.pair['reset_seed'] if archive.task is None else scene['authored_seed']
    np.testing.assert_allclose(np.array(seed['authored_root_seed_w'])[:, 1],
                               [poses['left'][1], poses['right'][1]], atol=0, rtol=0)
    np.testing.assert_allclose(reset['rod_reset']['node_positions'][0, 20], center,
                               atol=1e-7, rtol=0)
    placement = scene['anatomical_placement']
    assert placement['station_nodes'] == [40 - i for i in placement['source_station_nodes']]
    reference = load_anatomical_reference(grasp, placement['reference_sha256'])
    assert reference['station_nodes'] == tuple(placement['station_nodes'])
    root = Path(__file__).resolve().parents[1]
    source = placement['source_scene']
    original = load_scene_inputs(source['path'], source['sha256'], root=root)
    old_seed = original['archive']['pair']['reset_seed'] if archive.task is None else original['authored_seed']
    assert seed['sha256'] != old_seed['sha256']
    for key in ('joint_positions', 'joint_velocities'):
        assert seed[key] == old_seed[key]
    assert scene['assets'] == original['assets']
    task = json.loads((root / 'configs/tasks' / f'{grasp}.json').read_text())
    raise_m = task.get('support_raise_m', 0.) if full_grasp else 0.
    for i, side in enumerate(('left', 'right')):
        pose = seed['reset_root_pose_w'][i]
        expected_pose = np.array(old_seed['reset_root_pose_w'][i])
        expected_pose[2] += raise_m
        np.testing.assert_allclose(np.delete(pose, 1), np.delete(expected_pose, 1), atol=1e-12, rtol=0)
        for candidate in (pose, reference['root_pose_wxyz'][i]):
            axis, thumb = anatomical_hand_axes(root / scene['assets'][side], candidate)
            assert axis[0] < 0
            assert thumb[1] * (1 if side == 'left' else -1) > 0


def package(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    hand = root / 'assets/left.usd'
    hand.parent.mkdir()
    hand.write_bytes(b'asset-original')
    bundle = root / 'build/scene'
    bundle.mkdir(parents=True)
    np.savez_compressed(bundle / 'arrays.npz', nodes=np.zeros((41, 3), dtype=np.float32))
    data = {'schema': 'dh116-materialized-scene-v1', 'grasp': 'pinch', 'assets': {'left': 'assets/left.usd'}, 'prepared': {'hands': {'left': {'usd_sha256': hashlib.sha256(hand.read_bytes()).hexdigest()}}}, 'qualification': {'native': False, 'teacher': False, 'grasp': False}, 'reset': {'nodes': {'__array__': 'nodes', 'dtype': '<f4', 'shape': [41, 3]}}, 'arrays_sha256': hashlib.sha256((bundle / 'arrays.npz').read_bytes()).hexdigest()}
    manifest = bundle / 'scene.json'
    manifest.write_text(json.dumps(data))
    return (root, manifest, hashlib.sha256(manifest.read_bytes()).hexdigest())

def test_local_materialized_arrays_keep_dtype_shape_and_asset_binding(tmp_path):
    module = importlib.import_module('dh116.env.scene')
    (root, path, digest) = package(tmp_path)
    bundle = module.load_scene_inputs(path, digest, root=root)
    assert bundle['reset']['nodes'].dtype == np.float32
    assert bundle['reset']['nodes'].shape == (41, 3)
    (root / 'assets/left.usd').write_bytes(b'changed')
    with pytest.raises(ValueError, match='SHA'):
        module.load_scene_inputs(path, digest, root=root)

@pytest.mark.parametrize('damage', ['manifest', 'arrays', 'qualification', 'escape'])
def test_materialized_input_cannot_override_identity_or_qualification(tmp_path, damage):
    module = importlib.import_module('dh116.env.scene')
    (root, path, digest) = package(tmp_path)
    data = json.loads(path.read_text())
    if damage == 'manifest':
        path.write_text('{}')
    if damage == 'arrays':
        (path.parent / 'arrays.npz').write_bytes(b'broken')
    if damage == 'qualification':
        data['qualification']['grasp'] = True
        path.write_text(json.dumps(data))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if damage == 'escape':
        data['assets']['left'] = '../outside.usd'
        path.write_text(json.dumps(data))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        module.load_scene_inputs(path, digest, root=root)

def test_current_pinch_bundle_keeps_authored_and_measured_reset_distinct(monkeypatch):
    """Preserve the archived packet and use a separate anatomical startup seed."""
    from types import SimpleNamespace
    from dh116.env.scene import load_scene_inputs, load_task_scene, prepared_scene
    from dh116.env.lifecycle import NativeOwners
    import dh116.hand.articulation as tabletop_regex_articulation
    import dh116.hand.articulation as tabletop_regex_task_setup
    root = Path(__file__).resolve().parents[1]
    archive, constructor = load_task_scene('pinch', root=root)
    inputs = archive.scene_inputs
    assert inputs['grasp'] == archive.style == 'pinch'
    assert inputs['qualification'] == {'native': False, 'teacher': False, 'grasp': False}
    assert constructor is inputs['reset'] and constructor['kind'] == 'authored_solver_constructor'
    source = inputs['anatomical_placement']['source_scene']
    original = load_scene_inputs(source['path'], source['sha256'], root=root)
    measured = original['reset']
    proposed = original['archive']['pair']['reset_seed']
    assert proposed['sha256'] == 'c19b0c971d76e4e613b7ca3ed12d06012514fd3e7a08a3823daee927e634ce81'
    assert measured['seed']['sha256'] == '9ced76db3e4444107271296993f985b97dc034c40e5140f483288de5546b3bb5'
    assert archive.reset_receipt_sha256 is None
    assert archive.pair['reset_seed'] == constructor['seed']
    assert len({proposed['sha256'], measured['seed']['sha256'], constructor['seed']['sha256']}) == 3
    np.testing.assert_array_equal(constructor['rod_reset']['node_positions'],
                                  measured['rod_reset']['node_positions'])
    thumb = 'left.finger14_link'
    source_pos, source_quat = measured['pad_poses_xyzw'][thumb]
    pos, quat = constructor['pad_poses_xyzw'][thumb]
    np.testing.assert_allclose(pos, np.asarray(source_pos) + [0, -0.4, 0], atol=1e-7, rtol=0)
    np.testing.assert_array_equal(quat, source_quat)

    class ReachedNativeAuthoring(Exception):
        pass

    def stop_before_sdk(*args, **kwargs):
        raise ReachedNativeAuthoring
    monkeypatch.setattr(tabletop_regex_articulation, 'spawn_regex_articulations', stop_before_sdk)
    lanes = [('/review/env_0', (0.0, 0.0, 0.0)), ('/review/env_1', (2.2, 0.0, 0.0))]
    with pytest.raises(ReachedNativeAuthoring):
        tabletop_regex_task_setup.prepare_regex_task(SimpleNamespace(current_time_step_index=0), NativeOwners(), None, root, prepared_scene(inputs), archive, lanes)

def test_pinch_required_sdf_pads_preserve_two_targets_and_three_non_target_roles():
    """Five reaction meshes remain; only the original Pinch pair requires SDF coverage."""
    from dh116.env.scene import load_task_scene
    from dh116.physics.geometry import TensorGeometry as TensorGeometry
    import dh116.physics.runtime as tabletop_tensor_physics_runtime
    root = Path(__file__).resolve().parents[1]
    (archive, _) = load_task_scene('pinch', root=root)
    materialized = archive.scene_inputs['geometry']
    inputs = tabletop_tensor_physics_runtime.pinch_geometry_inputs(materialized)
    required = ('finger14_link', 'finger23_link')
    assert inputs['required_pads'] == required
    assert all((len(inputs['grids'][side]) == 5 for side in ('left', 'right')))
    wrist = ('wrist_anchor', 'wrist_slide_x', 'wrist_slide_y', 'wrist_slide_z', 'wrist_rotate_x', 'wrist_rotate_y')
    names = tuple((tuple(inputs['geometry'][side]['source']) + wrist for side in ('left', 'right')))
    owner = TensorGeometry.from_materialized_geometry(inputs['geometry'], inputs['grids'], inputs['sources'], names, required_pads=inputs['required_pads'], device='cpu')
    assert len(owner.columns) == 44 and len(owner.pad_columns) == 4
    for (side_id, side) in enumerate(('left', 'right')):
        for (kind, entries) in inputs['geometry'][side].items():
            for link in entries:
                assert owner.non_target[owner.columns[side_id, kind + ':' + link]].item() is (link not in required)


def test_usd_template_clone_preserves_precise_origins_and_local_physics():
    """Installed Cloner and real USD composition; no native physics claim."""
    import os
    import subprocess
    import sys
    import sysconfig
    import textwrap
    isaac = Path(sysconfig.get_paths()['purelib']) / 'isaacsim'
    cloner = isaac / 'exts/isaacsim.core.cloner/isaacsim/core/cloner/cloner.py'
    schema = isaac / 'extsPhysics/omni.usd.schema.physx'
    if not cloner.is_file() or not schema.is_dir():
        pytest.skip('installed Isaac Cloner and PhysX USD schemas required')
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = str(schema / 'bin') + ':' + env.get('LD_LIBRARY_PATH', '')
    env['PXR_PLUGINPATH_NAME'] = str(schema / 'plugins/PhysxSchema/resources') + ':' + env.get('PXR_PLUGINPATH_NAME', '')
    script = textwrap.dedent(r"""
        import ast, copy, importlib.util, sys, types
        import numpy as np
        import pxr
        pxr.__path__.append(sys.argv[2])
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
        from dh116.hand import articulation as art
        from dh116.hand.kinematics import author_mount, install_hand_mimic, ANGULAR_JOINT_NAMES
        from dh116.env.contracts import JOINTS
        from dh116.env import scene as scenes
        # Only App runtime dependencies are replaced. Cloner and USD are real.
        def module(name):
            result = types.ModuleType(name); sys.modules[name] = result
            return result
        carb = module('carb'); carb.settings = module('carb.settings')
        carb.settings.get_settings = lambda: types.SimpleNamespace(get_as_string=lambda _: '')
        omni = module('omni'); omni.usd = module('omni.usd'); omni.physx = module('omni.physx')
        callbacks = {}
        class Replicator:
            def register_replicator(self, stage, *functions): callbacks[stage] = functions
            def unregister_replicator(self, stage): callbacks.pop(stage, None)
        omni.physx.get_physx_replicator_interface = lambda: Replicator()
        omni.physx.get_physx_simulation_interface = lambda: None
        module('isaacsim'); module('isaacsim.core')
        module('isaacsim.core.simulation_manager').SimulationManager = types.SimpleNamespace(enable_usd_notice_handler=lambda _: None)
        spec = importlib.util.spec_from_file_location('installed_cloner', sys.argv[1])
        installed = importlib.util.module_from_spec(spec); spec.loader.exec_module(installed)
        module('isaacsim.core.cloner').Cloner = installed.Cloner
        module('isaaclab')
        module('isaaclab.sim').get_all_matching_child_prims = lambda path, predicate, stage, **_: [
            p for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if predicate(p)]
        module('isaaclab.assets').Articulation = lambda cfg: types.SimpleNamespace(cfg=cfg)
        # Exercise the installed create_prim pose conversion. Plain cfg tuples
        # become torch.float32; ndarray table positions retain their dtype.
        import torch, sysconfig
        finder = next(__import__('pathlib').Path(sysconfig.get_paths()['purelib']).glob('__editable___isaaclab_*_finder.py'))
        tree = ast.parse(finder.read_text())
        mapping = next(n.value for n in tree.body if isinstance(n, ast.AnnAssign) and getattr(n.target, 'id', None) == 'MAPPING')
        lab_root = __import__('pathlib').Path(ast.literal_eval(mapping)['isaaclab'])
        source = lab_root / 'sim/utils/prims.py'
        tree = ast.parse(source.read_text())
        converter = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_to_tuple')
        namespace = dict(torch=torch, Any=object)
        exec(compile(ast.Module(body=[converter], type_ignores=[]), str(source), 'exec'), namespace)
        to_tuple = namespace['_to_tuple']
        module('isaaclab.sim.utils')
        module('isaaclab.sim.utils.prims')._to_tuple = to_tuple
        class Config:
            def __init__(self, path, position):
                self.prim_path, self.spawn = path, object()
                self.init_state = types.SimpleNamespace(pos=tuple(position))
            def copy(self): return copy.deepcopy(self)
        def author(sim, args, layout, sources, prefix, origin):
            stage = sim.stage
            UsdGeom.Xform.Define(stage, prefix)
            material = scenes._material(stage, prefix + '/Material', dict(
                static_friction=1., dynamic_friction=.8, restitution=0.,
                friction_combine_mode='max', restitution_combine_mode='min'))
            for side in ('left', 'right'):
                path = prefix + '/' + side + 'Hand'
                pose = layout['hand_roots'][side].copy()
                pose[:3] += origin
                pose[2] += .04
                UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*to_tuple(tuple(pose[:3]))))
                base = UsdGeom.Cube.Define(stage, path + '/base_link')
                UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
                UsdPhysics.CollisionAPI.Apply(base.GetPrim()).CreateCollisionEnabledAttr(True)
                UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(material, materialPurpose='physics')
                root = UsdPhysics.FixedJoint.Define(stage, path + '/root_joint')
                root.CreateBody1Rel().SetTargets([base.GetPath()])
                UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
                for name in JOINTS:
                    joint = UsdPhysics.RevoluteJoint.Define(stage, path + '/joints/' + name)
                    joint.CreateAxisAttr('X'); joint.CreateBody1Rel().SetTargets([base.GetPath()])
                author_mount(stage, path, rotation=True); install_hand_mimic(stage, path)
            cube = UsdGeom.Cube.Define(stage, prefix + '/Table')
            cube.AddTranslateOp().Set(Gf.Vec3d(*to_tuple(origin + layout['table_center'])))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
            paths = scenes.scene_suppo__author_end_supports(stage, prefix, dict(supports=[
                dict(name='end', center_m=(origin+[0,.2,.1]).tolist(), size_m=[.02,.01,.1])]))
            scenes._bind_support_material(stage, prefix, paths, .7, .6)
            configs = []
            for side in ('left','right'):
                pose = layout['hand_roots'][side].copy()
                pose[:3] += origin; pose[2] += .04
                configs.append(Config(prefix+'/'+side+'Hand', pose[:3]))
            return dict(prefix=prefix, origin=np.array(origin), layout=copy.deepcopy(layout),
                        hands=configs, sensors=[], wire=None)
        art.author_original_scene = author
        def simulation():
            stage = Usd.Stage.CreateInMemory()
            physics = UsdPhysics.Scene.Define(stage, '/Actual/PhysicsScene')
            PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
            external = UsdGeom.Cube.Define(stage, '/GlobalCube')
            UsdPhysics.CollisionAPI.Apply(external.GetPrim()).CreateCollisionEnabledAttr(True)
            return types.SimpleNamespace(stage=stage, cfg=types.SimpleNamespace(physics_prim_path='/Actual/PhysicsScene'))
        origins = np.array([[0.,0.,0.], [123.1234567890123,-51.2345678901234,0.]], dtype=np.float64)
        layout = dict(hand_roots={side: np.array([.548675123456,-.05123456789,.2,1,0,0,0]) for side in ('left','right')},
                      table_center=np.array([0.,0.,-.1]))
        support_scene = dict(supports=[dict(name='end', center_m=[0.,.2,.1], size_m=[.02,.01,.1])])
        sim = simulation()
        batch = art.spawn_regex_articulations(sim, None, layout, {}, origins, build_mode='clone', support_scene=support_scene)
        assert len(batch.hands) == 2 and batch.env_ids == (0,1)
        reference = simulation()
        baseline = art.spawn_regex_articulations(reference, None, layout, {}, origins, build_mode='reference', support_scene=support_scene)
        for i, prefix in enumerate(batch.prefixes):
            prim = sim.stage.GetPrimAtPath(prefix)
            assert [cfg.prim_path for cfg in batch.scenes[i]['hands']] == [prefix+'/'+side+'Hand' for side in ('left','right')]
            reference_prims = {str(p.GetPath()): p for p in Usd.PrimRange(reference.stage.GetPrimAtPath(prefix))}
            actual_prims = {str(p.GetPath()): p for p in Usd.PrimRange(prim)}
            assert actual_prims.keys() == reference_prims.keys()
            cache = UsdGeom.XformCache()
            for path, actual in actual_prims.items():
                expected = reference_prims[path]
                assert actual.GetTypeName() == expected.GetTypeName()
                assert actual.GetAppliedSchemas() == expected.GetAppliedSchemas()
                for attr in expected.GetAttributes():
                    if not attr.GetName().startswith('xformOp'):
                        assert actual.GetAttribute(attr.GetName()).Get() == attr.Get()
                if path != prefix and actual.IsA(UsdGeom.Xformable) and UsdGeom.Xformable(expected).GetOrderedXformOps():
                    assert cache.GetLocalToWorldTransform(actual) == cache.GetLocalToWorldTransform(expected), (path, cache.GetLocalToWorldTransform(actual), cache.GetLocalToWorldTransform(expected))
                for rel in expected.GetRelationships():
                    assert actual.GetRelationship(rel.GetName()).GetTargets() == rel.GetTargets()
            assert np.array_equal(batch.scenes[i]['origin'], origins[i])
            assert np.array_equal(np.asarray(prim.GetAttribute('xformOp:translate').Get()), np.zeros(3))
            assert prim.GetAttribute('xformOp:translate').GetTypeName() == Sdf.ValueTypeNames.Double3
            for descendant in Usd.PrimRange(prim):
                for rel in descendant.GetRelationships():
                    assert all(str(p).startswith(prefix + '/') for p in rel.GetTargets()), (descendant, rel.GetName())
            for side in ('left','right'):
                hand = prefix + '/' + side + 'Hand'
                assert sim.stage.GetPrimAtPath(hand+'/wrist_fixed').HasAPI(UsdPhysics.ArticulationRootAPI)
                assert not sim.stage.GetPrimAtPath(hand+'/root_joint').IsActive()
                for name in ('wrist_x','wrist_y','wrist_z') + ANGULAR_JOINT_NAMES:
                    assert sim.stage.GetPrimAtPath(hand+'/'+name)
                base = sim.stage.GetPrimAtPath(hand+'/base_link')
                material, _ = UsdShade.MaterialBindingAPI(base).ComputeBoundMaterial('physics')
                assert str(material.GetPath()) == prefix+'/Material'
                position = UsdGeom.XformCache().GetLocalToWorldTransform(base).ExtractTranslation()
                expected = layout['hand_roots'][side][:3].copy()
                expected += origins[i]; expected[2] += .04
                assert np.array_equal(np.asarray(position), np.array(to_tuple(tuple(expected))))
            support = sim.stage.GetPrimAtPath(prefix+'/EndSupports/end')
            assert support.HasAPI(UsdPhysics.CollisionAPI) and not support.HasAPI(UsdPhysics.RigidBodyAPI)
            material, _ = UsdShade.MaterialBindingAPI(support).ComputeBoundMaterial('physics')
            assert str(material.GetPath()) == prefix+'/EndSupports/PhysicsMaterial'
        scenes.isolate_scenes(sim.stage, batch.scenes, physics_scene_path=sim.cfg.physics_prim_path)
        physics = PhysxSchema.PhysxSceneAPI(sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path))
        assert physics.GetInvertCollisionGroupFilterAttr().Get()
        groups = list(sim.stage.GetPrimAtPath('/World/collisionGroups').GetChildren())
        assert len(groups) == 3
        global_group = next(g for g in groups if g.GetName() == 'global_group')
        global_api = UsdPhysics.CollisionGroup(global_group)
        assert global_api.GetCollidersCollectionAPI().GetIncludesRel().GetTargets() == [Sdf.Path('/GlobalCube')]
        for group, prefix in zip([g for g in groups if g != global_group], batch.prefixes):
            api = UsdPhysics.CollisionGroup(group)
            assert api.GetCollidersCollectionAPI().GetIncludesRel().GetTargets() == [Sdf.Path(prefix)]
            assert api.GetFilteredGroupsRel().GetTargets() == [group.GetPath(), global_group.GetPath()]
            assert group.GetPath() in global_api.GetFilteredGroupsRel().GetTargets()
        try: scenes.isolate_scenes(sim.stage, batch.scenes, physics_scene_path=sim.cfg.physics_prim_path)
        except ValueError: pass
        else: raise AssertionError('existing collision groups were silently reinterpreted')
        batch = art.spawn_regex_articulations(simulation(), None, layout, {}, origins, build_mode='replicated', support_scene=support_scene)
        assert callbacks
        batch.release_replication()
        assert not callbacks
        try: art.spawn_regex_articulations(simulation(), None, {}, {}, origins, env_ids=(3,7), build_mode='replicated')
        except ValueError: pass
        else: raise AssertionError('noncontiguous replication IDs accepted')
        occupied = simulation()
        UsdGeom.Cube.Define(occupied.stage, '/World/envs/Existing')
        try: art.spawn_regex_articulations(occupied, None, {}, {}, origins, build_mode='replicated')
        except ValueError: pass
        else: raise AssertionError('extra child under replication exclusion root accepted')
        assert occupied.stage.GetPrimAtPath('/World/envs/Existing')
        print('real USD clone/filter contracts passed; native physics not exercised')
    """)
    result = subprocess.run([sys.executable, '-B', '-c', script, str(cloner), str(schema / 'pxr')],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr



def test_near_wire_overlay_preserves_rod_and_binds_reset_pose_to_scene():
    from dh116.env.contracts import linea_coupl__ACTIVE, expand
    from dh116.env.scene import load_task_scene, near_wire_scene_inputs

    base, reset = load_task_scene('pinch', full_grasp=True)
    inputs = base.scene_inputs
    seed = inputs['authored_seed']
    poses = np.asarray(seed['reset_root_pose_w']).copy()
    poses[:, 2] -= 0.003
    indices = [seed['joint_names'].index(name) for name in linea_coupl__ACTIVE]
    active = np.asarray(seed['joint_positions'])[:, indices]
    candidate = dict(source_scene_sha256=inputs['manifest_sha256'], root_pose_wxyz=poses.tolist(),
                     active_q_rad=active.tolist())
    near = near_wire_scene_inputs(inputs, candidate)
    np.testing.assert_allclose(near['authored_seed']['reset_root_pose_w'], poses, rtol=0, atol=1e-12)
    np.testing.assert_allclose(near['authored_seed']['joint_positions'], [expand(row) for row in active])
    np.testing.assert_array_equal(near['reset']['rod_reset']['node_positions'], reset['rod_reset']['node_positions'])
    assert near['archive']['task']['support_scene'] == base.task['support_scene']
    assert near['manifest_sha256'] != inputs['manifest_sha256']
    assert near['archive']['task_seed_sha256'] == near['authored_seed']['sha256']
    candidate['source_scene_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='source scene'):
        near_wire_scene_inputs(inputs, candidate)


def test_power_raised_supports_keep_the_rod_and_wrist_reset_on_the_same_height_change():
    from dh116.env.scene import load_scene_inputs, near_wire_scene_inputs, raise_power_supports

    root = Path(__file__).resolve().parents[1]
    task = json.loads((root / 'configs/tasks/power.json').read_text())
    spec = task['scene_input']
    source = load_scene_inputs(root / spec['path'], spec['sha256'])
    source = near_wire_scene_inputs(source, task['near_wire_reset'])
    reset = source['reset']
    raised = raise_power_supports(source, .015)
    support_scene = raised['archive']['task']['support_scene']
    assert support_scene['clearance_m'] == pytest.approx(.075)
    assert support_scene['table_top_m'] == pytest.approx(.3)
    np.testing.assert_allclose(raised['authored_rod_nodes'] - source['authored_rod_nodes'],
                               np.tile([0, 0, .015], (41, 1)), rtol=0, atol=5e-8)
    before = np.asarray(reset['seed']['reset_root_pose_w'])
    after = np.asarray(raised['reset']['seed']['reset_root_pose_w'])
    np.testing.assert_allclose(after - before, np.tile([0, 0, .015, 0, 0, 0, 0], (2, 1)),
                               rtol=0, atol=5e-8)
    entries = {entry['name']: entry for entry in raised['archive']['mesh_plan']['entries']}
    for slot, support in enumerate(support_scene['supports']):
        entry = entries[f'support_{slot}']
        assert support['center_m'][2] + support['size_m'][2] / 2 == pytest.approx(.375)
        np.testing.assert_allclose(entry['static_pose'][0], support['center_m'], rtol=0, atol=5e-8)
        values = entry['values']
        assert values.ndim == 3 and np.isfinite(values).all()
        top_local = np.array([0., 0., support['size_m'][2] / 2])
        top_ijk = np.rint((top_local - entry['origin']) / entry['spacing']).astype(int)
        x, y, z = top_ijk
        assert values[x, y, z] == pytest.approx(0., abs=1e-7)
        assert values[x, y, z - 1] < 0 < values[x, y, z + 1]
    assert raised['manifest_sha256'] != source['manifest_sha256']
    assert source['archive']['task']['support_scene']['clearance_m'] == pytest.approx(.060)


def test_compact_fixture_lengths_are_physical_and_old_board_dimensions_stay_fixed():
    import numpy as np

    from dh116.env.routing import preset_routing_boards, random_routing_micro_board
    from dh116.physics.bore import build_convex_bore_sectors

    presets = preset_routing_boards()
    legacy = presets['one_peg_one_bore']
    assert 2. * legacy.pegs[0].half_length_m == pytest.approx(.310)
    assert legacy.bores[0].bore.axial_thickness_m == pytest.approx(.004)
    compact = presets['one_peg_one_bore_compact']

    def strut_length(board):
        bore = board.bores[0].bore
        strut = build_convex_bore_sectors(bore)['strut_world']
        front = board.board_center_m[0] + .5 * board.board_size_m[0]
        assert strut['start_m'][0] == pytest.approx(front)
        return np.linalg.norm(np.subtract(strut['end_m'], strut['start_m']))

    assert .085 <= 2. * compact.pegs[0].half_length_m <= .100
    assert .070 - 1e-12 <= strut_length(compact) <= .090 + 1e-12
    boards = [random_routing_micro_board(seed, fixture_count=2, angle_profile='compact_v3') for seed in range(12)]
    assert len(set(boards)) == len(boards)
    for board in boards:
        peg, bore = board.pegs[0], board.bores[0].bore
        assert board.name == compact.name
        assert .085 <= 2. * peg.half_length_m <= .100
        assert .012 <= peg.radius_m <= .018
        assert .070 - 1e-12 <= strut_length(board) <= .090 + 1e-12
        assert .004 <= bore.axial_thickness_m <= .012
        assert peg.center_m[0] - peg.half_length_m == pytest.approx(bore.board_front_x_m)


def test_micro_board_dimension_randomization_preserves_fixture_mounts():
    import numpy as np

    from dh116.env.routing import random_routing_micro_board
    from dh116.physics.bore import build_convex_bore_sectors

    dimensions = set()
    for seed, profile in ((33044, 'tabletop_v2'), (33008, 'compact_v3'), (33010, 'tabletop_v2')):
        nominal = random_routing_micro_board(seed, fixture_count=2, angle_profile=profile)
        board = random_routing_micro_board(seed, fixture_count=2, angle_profile=profile, randomize_board_size=True)
        assert (.84 <= board.board_size_m[1] <= 1.22 and .38 <= board.board_size_m[2] <= .50)
        assert board.board_size_m[1:] != nominal.board_size_m[1:]
        assert board.board_center_m == nominal.board_center_m
        assert board.board_size_m[0] == nominal.board_size_m[0]
        assert board.pegs == nominal.pegs and board.bores == nominal.bores
        assert board.to_support_scene_dict()['pegboard']['size_m'] == list(board.board_size_m)
        dimensions.add(board.board_size_m[1:])

        peg = board.pegs[0]
        strut = build_convex_bore_sectors(board.bores[0].bore)['strut_world']
        front = board.board_center_m[0] + .5 * board.board_size_m[0]
        assert peg.center_m[0] - peg.half_length_m == pytest.approx(front)
        assert strut['start_m'][0] == pytest.approx(front)
        center = np.array(board.board_center_m[1:])
        half_extents = .5 * np.array(board.board_size_m[1:])
        for mount, radius in ((peg.center_m, peg.radius_m), (strut['start_m'], strut['radius_m'])):
            assert (np.abs(np.asarray(mount[1:]) - center) + radius < half_extents).all()
    assert len(dimensions) == 3


def test_compact_peg_covers_bore_axis_and_receiver_with_fifteen_mm_margin():
    from dh116.env.routing import preset_routing_boards, random_routing_micro_board

    nominal = preset_routing_boards()['one_peg_one_bore_compact']
    boards = [nominal, *(random_routing_micro_board(seed, fixture_count=2, angle_profile='compact_v3')
                         for seed in (19102, *range(32)))]
    for board in boards:
        peg = board.pegs[0]
        bore = board.bores[0].bore
        path_x = bore.center_m[0] + (0.010 + 0.5 * bore.axial_thickness_m) * max(0., bore.axis_xyz[0])
        assert peg.center_m[0] + peg.half_length_m - path_x >= 0.015 - 1e-9


@pytest.mark.parametrize('board_name', ('one_peg_one_bore', 'one_peg_one_bore_compact'))
def test_routing_realistic_render_profile_preserves_native_collision_and_wire_radius(board_name):
    pytest.importorskip('pxr.Usd')
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    from dh116.env.cameras import rod_preview_mesh
    from dh116.env.routing import author_routing_fixtures_usd, author_routing_realistic_visuals, preset_routing_boards
    from dh116.rl.routing import _needs_routing_cameras

    from types import SimpleNamespace

    camera_only = SimpleNamespace(perception_mode='ground_truth', routing_policy='expert', collect_stereo_skills=False)
    assert not _needs_routing_cameras(camera_only)
    camera_only.render_profile = 'realistic'
    assert _needs_routing_cameras(camera_only)
    board = preset_routing_boards()[board_name]
    fixtures = board.to_support_scene_dict()
    stage = Usd.Stage.CreateInMemory()
    stage.SetTimeCodesPerSecond(480.)
    world_physics = UsdPhysics.Scene.Define(stage, '/World/Physics')
    world_physics.CreateGravityMagnitudeAttr(9.81)
    world_physics.CreateGravityDirectionAttr(Gf.Vec3f(0., 0., -1.))
    env = '/World/envs/env_0'
    table = UsdGeom.Cube.Define(stage, f'{env}/Table')
    table.CreateSizeAttr(1.)
    table.AddScaleOp().Set(Gf.Vec3d(1.3, 1.8, .3))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    pad = UsdGeom.Cube.Define(stage, f'{env}/rightHand/finger23_link/Pad')
    UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
    author_routing_fixtures_usd(stage, env, fixtures, [0., 0., 0.], {'mu_s': 0.70, 'mu_k': 0.50})

    def collision_contract():
        profile = {}
        for prim in stage.Traverse():
            attributes = tuple(
                (attr.GetName(), repr(attr.Get())) for attr in prim.GetAuthoredAttributes()
                if attr.GetName().startswith(('physx', 'physics:', 'xformOp'))
                or prim.HasAPI(UsdPhysics.CollisionAPI) and attr.GetName() in (
                    'points', 'axis', 'radius', 'height', 'size', 'faceVertexCounts', 'faceVertexIndices',
                )
            )
            if attributes or prim.HasAPI(UsdPhysics.CollisionAPI):
                if not prim.GetPath().pathString.startswith('/World/Look/'):
                    binding = prim.GetRelationship('material:binding:physics')
                    profile[str(prim.GetPath())] = (
                        prim.GetTypeName(),
                        tuple(schema for schema in prim.GetAppliedSchemas() if schema.startswith(('Physics', 'Physx'))),
                        attributes, tuple(binding.GetTargets()) if binding else (),
                    )
        return profile, stage.GetTimeCodesPerSecond()

    assert not stage.GetPrimAtPath('/World/Look')
    before = collision_contract()
    cable = author_routing_realistic_visuals(stage, env, [0., 0., 0.], board, '/World/Look')
    assert cable.GetPrim().GetName() == 'OrangePVC'
    assert collision_contract() == before
    assert fixtures == board.to_support_scene_dict()
    assert not any(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Look')))
    assert UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial('full')[0].GetPrim().GetName() == 'Silicone'

    sleeve = UsdGeom.Mesh.Get(stage, '/World/Look/Realistic/bore_0_NylonBushing')
    spec = board.bores[0].bore
    local = (np.array(sleeve.GetPointsAttr().Get()) - spec.center_m) @ spec.frame
    radii = np.linalg.norm(local[:, [0, 2]], axis=1)
    assert radii.min() == pytest.approx(spec.inner_radius_m, abs=6e-8)
    assert np.ptp(local[:, 1]) == pytest.approx(spec.axial_thickness_m, abs=6e-8)

    nodes = np.array([[0., 0., 0.], [0., 0.0125, 0.], [0., 0.025, 0.]])
    default, _ = rod_preview_mesh(nodes, .005)
    display, _ = rod_preview_mesh(nodes, .005, sides=48)
    assert len(default) == 12 * len(nodes) and len(display) == 48 * len(nodes)
    assert np.allclose(np.linalg.norm(display[:, [0, 2]], axis=1), .005, atol=1e-9)
    assert np.allclose(display.reshape((-1, 48, 3)).mean(axis=1), nodes, atol=1e-8)

def test_routing_realistic_resolves_all_purpose_on_native_instanced_hand():
    pytest.importorskip('pxr.Usd')
    from pxr import Usd, UsdGeom, UsdShade

    from dh116.env.contracts import PROJECT_ROOT
    from dh116.env.routing import author_routing_realistic_visuals, preset_routing_boards

    stage = Usd.Stage.CreateInMemory()
    env = '/World/envs/env_0'
    hand = UsdGeom.Xform.Define(stage, f'{env}/rightHand').GetPrim()
    asset = PROJECT_ROOT / 'assets/fixed_dual_panda_dh116_v1/dependencies/3046ad2ed855_DH116_right.usd'
    hand.GetReferences().AddReference(str(asset))
    link = f'{env}/rightHand/base_link'
    visuals = stage.GetPrimAtPath(f'{link}/visuals')
    collisions = stage.GetPrimAtPath(f'{link}/collisions')
    geometry = next(prim for prim in Usd.PrimRange(visuals, Usd.TraverseInstanceProxies())
                    if prim.IsA(UsdGeom.Gprim))
    geometry_path = geometry.GetPath()
    collision_before = tuple(str(prim.GetPath()) for prim in Usd.PrimRange(collisions, Usd.TraverseInstanceProxies()))

    board = preset_routing_boards()['one_peg_one_bore_compact']
    author_routing_realistic_visuals(stage, env, [0., 0., 0.], board, '/World/Look')
    material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(geometry_path)).ComputeBoundMaterial(
        UsdShade.Tokens.allPurpose,
    )[0]
    assert material.GetPrim().GetName() == 'SatinAnodizedHand'
    assert not visuals.IsInstance() and collisions.IsInstance()
    assert tuple(str(prim.GetPath()) for prim in Usd.PrimRange(collisions, Usd.TraverseInstanceProxies())) == collision_before


def test_routing_realistic_no_history_uses_independent_samples_and_restores_settings():
    from contextlib import ExitStack

    from dh116.env.routing import configure_routing_realistic_renderer

    class Recorder(dict):
        set = dict.__setitem__

        def destroy_item(self, path):
            del self[path]

    initial = {'/rtx/post/tonemap/op': 1, '/rtx/post/aa/op': 3, '/rtx/rendermode': 'RaytracedLighting'}
    settings = Recorder(initial)
    with ExitStack() as cleanup:
        configure_routing_realistic_renderer(settings, cleanup, no_history=False)
        assert settings == initial | {'/rtx/post/tonemap/op': 6}
    assert settings == initial

    with ExitStack() as cleanup:
        configure_routing_realistic_renderer(settings, cleanup, no_history=True)
        assert settings['/rtx/rendermode'] == 'PathTracing'
        assert settings['/rtx/post/aa/op'] == 0
        assert settings['/rtx/post/motionblur/enabled'] is False
        assert settings['/rtx/resetPtAccumOnAnimTimeChange'] is True
        assert settings['/rtx/pathtracing/optixDenoiser/temporalMode/enabled'] is False
        assert settings['/rtx/pathtracing/cached/enabled'] is False
        assert settings['/rtx/pathtracing/lightcache/cached/enabled'] is False
        assert settings['/rtx/pathtracing/spp'] == settings['/rtx/pathtracing/totalSpp'] > 0
    assert settings == initial


def test_routing_realistic_clip_keeps_control_window_time_and_one_trial(tmp_path):
    from dh116.env.routing import RoutingRealisticClip

    clip = RoutingRealisticClip(tmp_path, start_s=0.61, duration_s=0.15, control_dt_s=1 / 60)
    assert [i for i in range(60) if clip.wants_frame(0, i)] == [37, 39, 41, 43, 45]
    assert not any(clip.wants_frame(1, i) for i in range(60))
    assert clip.finish() == {'frames': 0, 'requested_frames': 5, 'fps': 30, 'complete': False}


def test_single_peg_waypoints_preserve_clearance_when_layout_moves():
    from dataclasses import replace

    from dh116.env.routing import preset_routing_boards
    from dh116.rl import routing

    board = preset_routing_boards()['one_peg_one_bore']
    peg, bore = board.pegs[0], board.bores[0].bore
    plan = routing._single_peg_waypoints(board, peg, bore, .005)
    moved_peg = replace(peg, center_m=(peg.center_m[0], peg.center_m[1] + .03, peg.center_m[2] + .02))
    moved_bore = replace(bore, center_m=(bore.center_m[0], bore.center_m[1] + .03, bore.center_m[2] + .02))
    moved = routing._single_peg_waypoints(board, moved_peg, moved_bore, .005)
    np.testing.assert_allclose(moved.terminal_lift - plan.terminal_lift, [0., .03, .02], atol=1e-12)
    np.testing.assert_allclose(moved.outboard_lift - plan.outboard_lift, [[0., .03, .02]] * 2, atol=1e-12)
    np.testing.assert_allclose(moved.peg_over - plan.peg_over, [[0., .03, .02]] * 2, atol=1e-12)
    np.testing.assert_allclose(moved.left_seat - plan.left_seat, [0., .03, .02], atol=1e-12)
    assert np.all(moved.outboard_lift[:, 0] >= moved_peg.center_m[0] + moved_peg.half_length_m + .04 - 1e-12)

    tilted = replace(moved_bore, axis_xyz=(.2, np.sqrt(.96), 0.))
    tilted_plan = routing._single_peg_waypoints(board, moved_peg, tilted, .005)
    np.testing.assert_allclose(tilted_plan.peg_over[0], moved.peg_over[0], atol=1e-12)
    assert tilted_plan.peg_over[1, 0] < moved.peg_over[1, 0] - .015


def test_two_peg_two_bore_keeps_an_alternating_route_with_material_reserve():
    from dh116.env.contracts import PROJECT_ROOT
    from dh116.env.routing import (
        MUJOCO_TO_ISAAC_TRANSLATION_M,
        measure_routing_reachability,
        preset_routing_boards,
    )
    from dh116.physics.bore import measure_bore_threading, sweep_segments_against_bore
    from dh116.rl.routing import check_peg_compliance, plan_board_route

    board = preset_routing_boards()['two_peg_two_bore']
    # The tabletop wire is centered at Y=0 and the nominal left grip is Y=-62.5 mm.
    wire_length_m = 1.20
    anchor_station_m = .5 * wire_length_m - .0625
    plan = plan_board_route(board, wire_length_m=wire_length_m, anchor_station_m=anchor_station_m)
    assert plan['dp_matches_enumeration']
    assert plan['visited_order'] == ['peg_0', 'bore_0', 'peg_1', 'bore_1']
    assert plan['feasible'] and plan['slack_margin_m'] >= .025

    front = board.board_center_m[0] + .5 * board.board_size_m[0]
    for peg, slot in zip(board.pegs, board.bores, strict=True):
        bore = slot.bore
        assert peg.center_m[0] - peg.half_length_m == pytest.approx(front)
        assert bore.board_front_x_m == pytest.approx(front)
        assert peg.center_m[0] + peg.half_length_m - bore.center_m[0] >= .025
        assert peg.center_m[2] + peg.radius_m > bore.center_m[2]


    # The left hand guides upstream. The right hand must reach each receiver.
    recipe = json.loads((PROJECT_ROOT / 'configs/tasks/routing.json').read_text())
    hands = recipe['tabletop_reset_reference']['hands']
    anchors = {
        side: np.r_[
            np.asarray(ref['base_pos_mujoco']) + MUJOCO_TO_ISAAC_TRANSLATION_M
            + [board.tabletop_x_shift_m, 0., 0.],
            ref['base_quat_wxyz'],
        ]
        for side, ref in hands.items()
    }
    targets = {'left': [], 'right': []}
    for subgoal in plan['subgoals']:
        entry = subgoal['entry_region']['center_xyz_m']
        receiver = subgoal['receive_region']
        targets['right'].append(entry)
        if receiver is None:
            targets['left'].append(entry)
        else:
            targets['right'].append(receiver['center_xyz_m'])
    static_reach = measure_routing_reachability(
        {side: np.asarray(points) for side, points in targets.items()}, anchors,
    )
    assert static_reach['left']['routing_contract_margin_m'] > .05
    assert static_reach['right']['routing_contract_margin_m'] > .10

    # A simultaneous seated and threaded shape must pass both native geometry
    # checks. This excludes manifests with nominal route points but no usable path.
    seated = np.array([
        [.514621, -.080, .530],
        [.514621, .040, .5995],
        [.514621, .137, .575],
        [.514621, .169, .575],
        [.514621, .265, .5995],
        [.514621, .367, .575],
        [.514621, .399, .575],
        [.514621, .448, .575],
    ])
    for peg in board.pegs:
        assert check_peg_compliance(seated, peg)['passed']
    for slot in board.bores:
        measured = measure_bore_threading(seated, slot.bore, wire_radius_m=.005)
        assert measured['threaded'] and measured['exposed_past_exit_face_m'] >= .026
        swept = sweep_segments_against_bore(seated, slot.bore, wire_radius_m=.005)
        assert swept['segment_sweep_max_penetration_upper_bound_m'] <= .00015


def test_low_tabletop_capture_enters_only_when_palm_target_is_reachable_and_the_pinch_is_loaded():
    from dh116.rl.routing import _low_tabletop_capture_ready

    assert not _low_tabletop_capture_ready(.327, .305, .140, .60)
    assert not _low_tabletop_capture_ready(.327, .305, .025, .02)
    assert not _low_tabletop_capture_ready(.318, .305, .025, .60)
    assert _low_tabletop_capture_ready(.327, .305, .105, .60)


def test_multibore_uses_the_low_palm_gate_before_beginning_dual_capture():
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['two_peg_two_bore']
    positions = np.array([[.72, -.06, .380], [.72, .10, .456]])
    pose = np.column_stack((positions, np.tile([1., 0., 0., 0.], (2, 1))))
    expert = SingleLaneRoutingExpert(
        0, board, plan_board_route(board, wire_length_m=1.2, anchor_station_m=.538),
        start_mode='tabletop', wire_length_m=1.2, wire_radius_m=.005,
        anchor_poses_wxyz=pose, initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
        routing_gate_mode='practical',
    )
    pads = {side: {'base_pos': positions[k], 'base_rot': np.eye(3),
                   'pocket': np.array([.660, -.06, .325])}
            for k, side in enumerate(('left', 'right'))}
    contacts = {'table_n': 1., 'left_total_n': 0., 'right_thumb_n': 1., 'right_index_n': 1.,
                'right_thumb_station_m': .70, 'right_index_station_m': .70,
                'left_station_m': None, 'fixture_loads_n': {}}
    wire = np.column_stack((np.full(81, .605), np.linspace(-.6, .6, 81), np.full(81, .305)))
    expert._enter('pickup_raise_for_power', 0., pads)
    expert.step(.10, wire, pads, contacts)
    assert expert.stage == 'pickup_raise_for_power'
    wire[:, 2] += .020
    expert.step(2., wire, pads, contacts | {'right_thumb_n': 0.})
    assert expert.stage == 'pickup_raise_for_power'
    expert.step(2.01, wire, pads, contacts)
    assert expert.stage == 'airborne_power_wrap'
    assert expert.events['tabletop_low_dual_capture'] == 2.01
    assert expert.cmd_pos[1, 2] <= positions[1, 2] + .055 + 1e-9

def test_routing_stereo_evidence_archives_camera_order_and_capture_identity(tmp_path):
    from PIL import Image
    import torch

    from dh116.env.routing_evidence import RoutingStereoEvidence

    archive = RoutingStereoEvidence(tmp_path / 'stereo_evidence')
    left = torch.zeros((3, 720, 1280), dtype=torch.uint8)
    right = torch.zeros_like(left)
    left[0].fill_(222)
    right[2].fill_(185)
    identity = dict(trial=0, lane=1, policy_tick=6, sdk_step=48, capture_id=7,
                    calibration_sha256='a' * 64, sim_time_s=0.1)
    assert archive.submit(left, right, identity)
    left.zero_()
    right.zero_()
    result = archive.finish()
    assert archive.finish() == result
    assert result['archived'] == result['requested'] == 1
    assert result['dropped'] == 0
    log = archive.directory / 'frames.jsonl'
    record = json.loads(log.read_text())
    assert all(record[name] == expected for name, expected in identity.items())
    data = archive.directory / record['file']
    assert record['sha256'] == hashlib.sha256(data.read_bytes()).hexdigest()
    panel = np.asarray(Image.open(data))
    assert panel.shape == (720, 640, 3)
    assert panel[100, 100, 0] > 200 and panel[100, 100, 2] < 20
    assert panel[500, 100, 2] > 160 and panel[500, 100, 0] < 20


def test_routing_stereo_evidence_drops_instead_of_waiting_for_encoder(tmp_path, monkeypatch):
    from threading import Event

    import torch

    from dh116.env.routing_evidence import RoutingStereoEvidence

    release, busy = Event(), Event()
    archive = RoutingStereoEvidence(tmp_path / 'stereo_evidence', queue_size=1)
    write = archive._write_frame

    def delayed(pair, record):
        busy.set()
        assert release.wait(10)
        return write(pair, record)

    monkeypatch.setattr(archive, '_write_frame', delayed)
    rgb = torch.zeros((3, 4, 4), dtype=torch.uint8)
    identity = dict(trial=0, lane=0, sdk_step=3, calibration_sha256='a' * 64, sim_time_s=0.)
    try:
        assert archive.submit(rgb, rgb, dict(identity, policy_tick=0, capture_id=1))
        assert busy.wait(10)
        assert archive.submit(rgb, rgb, dict(identity, policy_tick=1, capture_id=2))
        assert not archive.submit(rgb, rgb, dict(identity, policy_tick=2, capture_id=3))
    finally:
        release.set()
    result = archive.finish()
    assert result['requested'] == 3 and result['archived'] == 2 and result['dropped'] == 1
    records = [json.loads(line) for line in (archive.directory / 'frames.jsonl').read_text().splitlines()]
    dropped = next(record for record in records if record['policy_tick'] == 2)
    assert dropped['status'] == 'queue_full' and 'file' not in dropped


def test_r58_airborne_reset_places_right_hand_at_the_configured_material_station():
    import json
    import numpy as np

    from dh116.env.contracts import PROJECT_ROOT
    from dh116.env.routing import airborne_reference_grip

    reference = json.loads((PROJECT_ROOT/'configs/tasks/routing.json').read_bytes())['airborne_ready_reference']
    nodes = np.array(reference['wire_nodes_by_resolution_mujoco']['81'])
    for ei, expected in ((.009, .100), (.025, .100), (.005, .0875), (.001, .075)):
        shift, station = airborne_reference_grip(reference, nodes, 1., ei)
        original = np.array([np.interp(.928, np.linspace(0., 1., 81), nodes[:, j]) for j in range(3)])
        np.testing.assert_allclose(original + shift, nodes[round(station*80)], atol=1e-10)
        assert 1.-station == pytest.approx(expected)


def test_r60_multi_lane_studio_lights_link_only_local_visuals():
    import pytest
    pytest.importorskip('pxr.Usd')
    from pxr import Usd, UsdLux
    from dh116.env.routing import _author_routing_studio_set

    stage = Usd.Stage.CreateInMemory()
    targets = (('/World/Lane0',), ('/World/Lane1',))
    _author_routing_studio_set(stage, '/World/Studio', [(0, 0, 0), (6, 0, 0)],
                               None, None, lambda *_: None, {'key_intensity': 2200., 'fill_intensity': 340.},
                               lane_targets=targets)
    for lane in range(2):
        group = f'/World/Studio/Studio{lane}'
        api = UsdLux.LightAPI(stage.GetPrimAtPath(f'{group}/OverheadSoftbox'))
        for links in (api.GetLightLinkCollectionAPI(), api.GetShadowLinkCollectionAPI()):
            assert links.GetIncludeRootAttr().Get() is False
            assert [str(path) for path in links.GetIncludesRel().GetTargets()] == [group, f'/World/Lane{lane}']
