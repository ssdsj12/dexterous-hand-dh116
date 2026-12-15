from dh116.physics.diagnostics import SoftWireCorrespondence
from dh116.physics.diagnostics import colour_anchor_fallback
from dh116.physics.diagnostics import native_visibility
from dh116.physics.diagnostics import segmentation_evidence
from dh116.physics.diagnostics import score_native_correspondence
import pytest
import torch

def test_segmentation_real_rgb_heads_and_masked_native_supervision():
    from dh116.physics.wire import StereoWireSegmentation
    from dh116.physics.wire import segmentation_loss
    torch.manual_seed(116)
    model = StereoWireSegmentation(width=8)
    rgb = torch.rand(2, 3, 24, 32)
    output = model(rgb, rgb.flip(-1))
    assert output['logits'].shape == (2, 2, 3, 24, 32)
    target = torch.zeros_like(output['logits'])
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[:, 0, 0] = True
    target[:, 0, 0, 10:12] = 1
    (loss, audit) = segmentation_loss(output, target, valid)
    loss.backward()
    assert model.head.weight.grad[0].abs().sum() > 0
    assert model.head.weight.grad[1:].count_nonzero() == 0
    assert audit['supervised_pixels'][1] == [0, 0, 0]
    assert not output['probability_calibrated']

def test_native_labels_require_ids_and_same_frame_not_colour_mask():
    from dh116.physics.wire import native_instance_targets
    ids = torch.tensor([[[1, 2, 0], [2, 1, 999]]])
    identity = dict(frame_id=3, simulation_time=0.05, calibration_sha256='a' * 64)
    frame = dict(**identity, identity=[dict(env_id=7)], left_rgb=torch.zeros(1, 3, 2, 3))
    reference = dict(**identity, raw_instance_ids=ids, raw_instance_info={'idToLabels': {'1': '/World/envs/env_7/Wire/rod', '2': '/World/envs/env_7/rightHand/finger'}}, wire_mask_source_scope='native_resolved_instance_id', validation_only=True, wire_instance_resolution={'wire_inventory_complete': True}, wire_mask_blocked_reasons=[], wire_reference_mask=ids == 1)
    (target, valid, audit) = native_instance_targets(frame, reference)
    assert target.shape == (1, 2, 3, 2, 3)
    assert not valid[:, 1].any() and (not valid[:, :, 1].any())
    assert target[0, 0, 2, 1, 2] == 1
    assert not valid[0, 0, 0, 1, 2]
    assert audit['right_instance_source'] == 'missing'
    with pytest.raises(ValueError, match='identity'):
        native_instance_targets(frame, dict(reference, frame_id=4))
    with pytest.raises(ValueError, match='native'):
        native_instance_targets(frame, dict(reference, wire_mask_source_scope='RGB_colour'))

def test_surface_point_encoder_never_assigns_material_identity():
    from dh116.physics.wire import WireSourceEncoder
    model = WireSourceEncoder(8)
    xyz = torch.ones(1, 4, 3)
    valid = torch.tensor([[True, True, False, True]])
    provenance = torch.tensor([[1, 2, 0, 2]])
    output = model(xyz, valid, provenance)
    assert output['centerline_valid'].tolist() == [[True, False, False, False]]
    assert output['observed_surface_valid'].tolist() == [[False, True, False, True]]
    assert output['material_node_valid'].count_nonzero() == 0
    assert not torch.equal(output['tokens'][0, 0], output['tokens'][0, 1])

def test_metrics_include_p99_and_fixed_roi_denominator():
    from dh116.physics.diagnostics import region_metrics as region_metrics
    target = torch.ones(1, 2, 3)
    pred = target + 0.001
    valid = torch.ones_like(target, dtype=torch.bool)
    accepted = valid.clone()
    accepted[:, 1] = False
    result = region_metrics(pred, target, accepted, valid, valid, torch.eye(3))
    assert result['p99_m'] == pytest.approx(0.001, abs=1e-06)
    assert result['point_error_3d_m']['p99'] is not None
    assert result['point_error_3d_rmse_m'] > result['rmse_m']
    assert result['prediction_coverage'] == 0.5

def test_tracking_2d_fragment_identity_survives_depth_holes_without_material_tracks():
    from dh116.physics.wire import TrackedWirePointExtractor as TrackedWirePointExtractor
    rgb = torch.zeros(1, 3, 20, 30)
    mask = torch.zeros(1, 20, 30, dtype=torch.bool)
    mask[:, 10, 4:24] = True
    depth = torch.full((1, 20, 30), float('nan'))
    tracker = TrackedWirePointExtractor()
    first = tracker.extract(rgb, depth, torch.isfinite(depth), torch.eye(3), torch.eye(4), wire_mask=mask, timestamp=1.0)
    second = tracker.extract(rgb, depth, torch.isfinite(depth), torch.eye(3), torch.eye(4), wire_mask=mask, timestamp=1.1)
    assert (second['image_track_id'][second['visibility']] >= 0).all()
    assert torch.equal(first['image_track_id'], second['image_track_id'])
    assert second['track_id'].max() == -1 and (not second['point_valid'].any())
    reset = tracker.extract(rgb, depth, torch.isfinite(depth), torch.eye(3), torch.eye(4), wire_mask=mask, timestamp=1.2, reset_mask=torch.tensor([True]))
    assert not torch.equal(second['image_track_id'], reset['image_track_id'])

def test_depth_explicit_rgb_segmentation_masks_can_match_nonwarm_wire():
    from dh116.physics.vision import StereoDepth as StereoDepth
    from dh116.physics.stereo_match import wire_colour_mask
    (left, right, calibration, disparity) = wire_scene()
    masks = (wire_colour_mask(left), wire_colour_mask(right))
    (left, right) = (left.flip(1), right.flip(1))
    model = StereoDepth(method='wire_census', min_disparity=5, max_disparity=9, block_size=5, subpixel=False, uniqueness_threshold=0.05)
    old = model.compute(left, right, calibration)
    new = model.compute(left, right, calibration, wire_masks=masks)
    assert not old['valid'].any()
    assert new['valid'][0, 15, 23] and new['disparity_px'][0, 15, 23] == disparity
    assert not new['valid'][0, 15, 26]
    with pytest.raises(ValueError, match='both'):
        model.compute(left, right, calibration, wire_masks=(masks[0], None))

def test_unqualified_segmentation_cannot_be_used_silently():
    from dh116.physics.wire import StereoWireSegmentation
    from dh116.physics.wire import segmentation_masks
    rgb = torch.rand(1, 3, 20, 24)
    output = StereoWireSegmentation(8)(rgb, rgb)
    with pytest.raises(ValueError, match='qualified'):
        segmentation_masks(output, qualified_views=(True, False))
    (masks, audit) = segmentation_masks(output, qualified_views=(True, False), diagnostic_only=True)
    assert len(masks) == 2
    assert audit['deployment_qualified'] is False
    assert audit['occlusion_head_used'] is False

def test_runtime_segmentation_checkpoint_identity_and_opt_in(tmp_path):
    from dh116.physics.vision import StereoDepth as StereoDepth
    from dh116.env.contracts import stere_contr__file_sha256 as file_sha256
    from dh116.physics.wire import StereoWireSegmentation
    from dh116.physics.wire import configured_segmentation_depth
    model = StereoWireSegmentation(8)
    path = tmp_path / 'seg.pt'
    torch.save(dict(model=model.state_dict(), width=8, contract=dict(version='dh116-wire-segmentation-diagnostic-v1', qualified_views=[False, False], source='native_instance_id')), path)
    config = dict(wire_segmentation=dict(checkpoint_path=str(path), checkpoint_sha256=file_sha256(path), diagnostic_only=True, mask_policy='visible_proposal'))
    depth = StereoDepth(method='wire_census', min_disparity=5, max_disparity=9, block_size=5, subpixel=False)
    wrapper = configured_segmentation_depth(depth, config, 'cpu')
    (left, right, calibration, _) = wire_scene()
    result = wrapper.compute(left, right, calibration)
    assert result['wire_mask'].shape == left[:, 0].shape
    assert result['segmentation_identity']['checkpoint_sha256'] == file_sha256(path)
    assert not result['segmentation_identity']['deployment_qualified']
    assert result['segmentation_identity']['mask_policy'] == 'visible_proposal'
    with pytest.raises(TypeError):
        wrapper.compute(left, right, calibration, reference_depth=torch.ones_like(left[:, 0]))
    old = dict(wire_segmentation={k: v for (k, v) in config['wire_segmentation'].items() if k != 'mask_policy'})
    with pytest.raises(ValueError, match='explicit.*mask_policy'):
        configured_segmentation_depth(depth, old, 'cpu')
    config['wire_segmentation']['diagnostic_only'] = False
    with pytest.raises(ValueError, match='diagnostic'):
        configured_segmentation_depth(depth, config, 'cpu')

def test_surface_capacity_uses_unique_measured_pixels_and_retains_missing_centerline():
    from dh116.physics.wire import TrackedWirePointExtractor as TrackedWirePointExtractor
    rgb = torch.zeros(1, 3, 24, 120)
    mask = torch.zeros(1, 24, 120, dtype=torch.bool)
    mask[:, 10:15, 6:114] = True
    depth = torch.full((1, 24, 120), float('nan'))
    depth[:, 10, 6:114] = 1.0
    tracker = TrackedWirePointExtractor(point_sampling='observed_ribbon', ribbon_radius_px=3, observed_surface_capacity=96)
    result = tracker.extract(rgb, depth, torch.isfinite(depth), torch.eye(3), torch.eye(4), wire_mask=mask)
    assert result['point_valid'].sum() == 96
    surface = result['point_provenance'] == 2
    center = result['point_provenance'] == 1
    assert center.sum() == 32 and (not result['point_valid'][center].any())
    assert torch.isnan(result['xyz'][center]).all()
    assert torch.unique(result['point_pixels'][surface], dim=0).shape[0] == 96
    assert (result['point_pixels'][surface][:, 0] == 10).all()

def test_balanced_segmentation_loss_keeps_rare_positive_gradient():
    from dh116.physics.wire import segmentation_loss
    logits = torch.zeros(1, 2, 3, 2, 200, requires_grad=True)
    target = torch.zeros_like(logits)
    target[0, 0, 0, 0, 0] = 1
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[0, 0, 0] = True
    (loss, audit) = segmentation_loss(dict(logits=logits), target, valid, mode='balanced_bce_dice')
    loss.backward()
    positive = logits.grad[0, 0, 0, 0, 0].abs()
    negative = logits.grad[0, 0, 0].abs().sum() - positive
    assert positive > 0.9 * negative
    assert audit['loss_mode'] == 'balanced_bce_dice'
    assert logits.grad[:, 1:].count_nonzero() == 0

def test_visible_proposal_preserves_visible_pixels_when_unknown_is_high():
    from dh116.physics.wire import segmentation_masks
    logits = torch.full((1, 2, 3, 1, 2), -10.0)
    logits[:, :, 0, 0, 0] = 10.0
    (original, audit) = segmentation_masks(dict(logits=logits), diagnostic_only=True)
    logits[:, :, 2] = 10.0
    (modified, _) = segmentation_masks(dict(logits=logits), diagnostic_only=True)
    assert all((torch.equal(before, after) for (before, after) in zip(original, modified)))
    assert modified[0].tolist() == [[[True, False]]]
    assert audit['mask_policy'] == 'visible_proposal'
    assert audit['unknown_veto_views'] == [False, False]

def test_legacy_unknown_veto_is_an_explicit_diagnostic_replay():
    from dh116.physics.wire import segmentation_masks
    logits = torch.full((1, 2, 3, 1, 2), 10.0)
    output = dict(logits=logits)
    (legacy, audit) = segmentation_masks(output, diagnostic_only=True, mask_policy='legacy_visible_and_unknown')
    assert not any((mask.any() for mask in legacy))
    assert audit['unknown_veto_views'] == [True, True]
    assert not audit['deployment_qualified']
    with pytest.raises(ValueError, match='diagnostic'):
        segmentation_masks(output, qualified_views=(True, True), mask_policy='legacy_visible_and_unknown')

def test_reliability_veto_needs_evidence_for_the_individual_view_and_head():
    from dh116.physics.wire import segmentation_masks
    output = dict(logits=torch.full((1, 2, 3, 1, 2), 10.0))
    kwargs = dict(qualified_views=(True, True), diagnostic_only=True, mask_policy='qualified_reliability_filter')
    qualified = dict(supervised=True, heldout_evaluated=True, heldout_evidence_sha256='a' * 64)
    unknown = dict(qualified, semantics='renderer_id_resolution', runtime_veto_allowed=True)
    capabilities = {'left.visible_wire': qualified, 'right.visible_wire': qualified, 'left.unknown_instance': unknown, 'right.unknown_instance': dict(unknown, heldout_evaluated=False, runtime_veto_allowed=False)}
    (masks, audit) = segmentation_masks(output, head_capabilities=capabilities, **kwargs)
    assert not masks[0].any() and masks[1].all()
    assert audit['unknown_veto_views'] == [True, False]
    assert not audit['deployment_qualified']
    with pytest.raises(ValueError, match='reliability'):
        segmentation_masks(output, **kwargs)
    invalid = dict(capabilities, **{'left.unknown_instance': dict(unknown, supervised='false')})
    with pytest.raises(ValueError, match='supervised'):
        segmentation_masks(output, head_capabilities=invalid, **kwargs)

def test_bilateral_deployment_requires_visible_head_evidence():
    from dh116.physics.wire import segmentation_masks
    output = dict(logits=torch.full((1, 2, 3, 1, 2), 10.0))
    with pytest.raises(ValueError, match='qualified'):
        segmentation_masks(output, qualified_views=(True, True))
    qualified = dict(supervised=True, heldout_evaluated=True, heldout_evidence_sha256='a' * 64)
    (masks, audit) = segmentation_masks(output, qualified_views=(True, True), head_capabilities={'left.visible_wire': qualified, 'right.visible_wire': qualified})
    assert all((mask.all() for mask in masks))
    assert audit['deployment_qualified']
    invalid = dict(qualified, heldout_evidence_sha256='0' * 64)
    with pytest.raises(ValueError, match='nonzero'):
        segmentation_masks(output, qualified_views=(True, True), head_capabilities={'left.visible_wire': invalid, 'right.visible_wire': qualified})
import pytest
import torch
from dh116.physics.diagnostics import retain_wire_sample_slots
from dh116.physics.diagnostics import WirePointGeometry

def geometry(sources, pixels, valid, components):
    source = torch.tensor([sources], dtype=torch.uint8)
    valid = torch.tensor([valid])
    component = torch.tensor([components])
    missing = torch.full(source.shape, float('nan'))
    absent = torch.full(source.shape, -1, dtype=torch.long)
    center = source == 1
    xyz = torch.arange(source.numel() * 3, dtype=torch.float32).reshape(1, -1, 3)
    return WirePointGeometry(xyz=xyz.masked_fill(~valid[..., None], float('nan')), source_type=source, component_id=component, arc_length=missing.masked_fill(center & valid, 0.02), visibility=source != 0, confidence=valid.float() * 0.7, valid=valid, track_id=absent.masked_fill(center, 8), image_track_id=absent.masked_fill(center, 9), point_pixels=torch.tensor([pixels]), arc_length_px=missing.masked_fill(center, 2.0), depth_segment_id=absent.masked_fill(center & valid, 0))

def candidate_geometry():
    return geometry([1, 1, 1, 2, 2, 2], [(2, 2), (2, 3), (2, 4), (2, 1), (2, 5), (4, 1)], [True] * 6, [0, 0, 0, 0, 0, 1])

def test_reserve_original_measurements_and_2d_only_slots_before_new_surface():
    baseline = geometry([1, 1, 0, 2, 0, 0], [(2, 2), (2, 3), (-1, -1), (2, 1), (-1, -1), (-1, -1)], [False, True, False, True, False, False], [0, 0, -1, 0, -1, -1])
    (result, pool, proposed_from) = retain_wire_sample_slots(baseline, candidate_geometry(), surface_start=3)
    assert pool.tolist() == [[False, False, False, False, True, False]]
    assert proposed_from.tolist() == [[-1, -1, -1, -1, 4, -1]]
    assert result.source_type.tolist() == [[1, 1, 0, 2, 2, 0]]
    assert torch.isnan(result.xyz[0, 0]).all()
    assert result.point_pixels[0, 4].tolist() == [2, 5]
    for (name, value) in baseline.as_dict().items():
        torch.testing.assert_close(result.as_dict()[name][baseline.visibility], value[baseline.visibility], rtol=0, atol=0, equal_nan=True)

def test_saturated_pool_keeps_new_candidate_separate_without_eviction():
    baseline = geometry([1, 1, 0, 2, 2, 2], [(2, 2), (2, 3), (-1, -1), (2, 1), (3, 1), (3, 2)], [False, True, False, True, True, True], [0, 0, -1, 0, 0, 0])
    (result, pool, proposed_from) = retain_wire_sample_slots(baseline, candidate_geometry(), surface_start=3)
    assert pool.sum() == 1
    assert (proposed_from == -1).all()
    for (name, value) in baseline.as_dict().items():
        torch.testing.assert_close(result.as_dict()[name], value, rtol=0, atol=0, equal_nan=True)

def test_capacity_boundary_cannot_reclassify_baseline_surface_slot():
    baseline = geometry([1, 1, 0, 2, 0, 0], [(2, 2), (2, 3), (-1, -1), (2, 1), (-1, -1), (-1, -1)], [False, True, False, True, False, False], [0, 0, -1, 0, -1, -1])
    with pytest.raises(ValueError, match='partition'):
        retain_wire_sample_slots(baseline, candidate_geometry(), surface_start=4)

def _audit_reconstruction(depth, accepted, reference_depth, reference_valid, wire, points):
    from types import SimpleNamespace
    from dh116.physics.diagnostics import audit_wire_frame
    frame = dict(left_rgb=torch.zeros(1, 3, *wire.shape[-2:]), identity=[dict(env_id=0)])
    prediction = dict(depth_m=depth, valid=accepted, diagnostics=dict(reasons={}))
    reference = dict(depth_m=reference_depth, valid=reference_valid, wire_reference_mask=wire, wire_mask_source_scope='native_resolved_instance_id', wire_instance_resolution=dict(wire_inventory_complete=True))
    calibration = SimpleNamespace(K_left=torch.tensor([[100.0, 0.0, 4.0], [0.0, 100.0, 2.5], [0.0, 0.0, 1.0]]), baseline_m=0.08)
    return audit_wire_frame(frame, prediction, points, calibration, reference, block_size=3, near=0.2, far=1.5, wire_mask=wire)

def test_offline_reconstruction_distinguishes_dense_sparse_and_fixed_denominators():
    depth = torch.ones(1, 5, 8)
    depth[0, 2, 2] += 0.01
    wire = torch.zeros_like(depth, dtype=torch.bool)
    wire[0, 2, 1:7] = True
    accepted = wire.clone()
    accepted[0, 2, 6] = False
    reference_valid = wire.clone()
    reference_valid[0, 2, 5] = False
    points = dict(point_pixels=torch.tensor([[(2, 1), (2, 2), (2, 5), (-1, -1)]]), point_valid=torch.tensor([[True, True, True, False]]), point_provenance=torch.tensor([[2, 2, 2, 0]]))
    (_, (row,)) = _audit_reconstruction(depth, accepted, torch.ones_like(depth), reference_valid, wire, points)
    native = row['native_reference_metrics']
    metrics = native['reconstruction_evidence']
    assert metrics['dense']['precision_5mm'] == pytest.approx(3 / 4)
    assert metrics['dense']['reference_recall_5mm'] == pytest.approx(3 / 5)
    assert metrics['dense']['unscored_roi_pixels'] == 1
    assert metrics['sparse']['point_precision_5mm'] == pytest.approx(1 / 2)
    assert metrics['sparse']['scored_unique_pixels'] == 2
    assert metrics['sparse']['unscored_unique_pixels'] == 1
    assert metrics['sparse']['sampled_correct_pixel_contribution'] == pytest.approx(1 / 5)
    assert metrics['sparse']['contribution_upper_bound'] == pytest.approx(4 / 5)
    assert native['sampled_points']['correct_3d_point_completeness_5mm'] == pytest.approx(1 / 5)
    assert metrics['image_spatial_support']['sparse_scored_column_span_fraction'] == pytest.approx(1 / 5)
    assert metrics['image_spatial_support']['sparse_scored_row_span_fraction'] is None

def test_reference_mutation_changes_score_without_changing_retained_slots_or_sensor_maps():
    baseline = geometry([1, 1, 0, 2, 0, 0], [(2, 2), (2, 3), (-1, -1), (2, 1), (-1, -1), (-1, -1)], [False, True, False, True, False, False], [0, 0, -1, 0, -1, -1])
    candidate = candidate_geometry()
    depth = torch.ones(1, 5, 8)
    wire = torch.zeros_like(depth, dtype=torch.bool)
    wire[0, 2, 1:6] = True
    first_ref = torch.ones_like(depth)
    changed_ref = first_ref.clone()
    changed_ref[0, 2, 5] += 0.1

    def run(reference):
        (retained, pool, slots) = retain_wire_sample_slots(baseline, candidate, surface_start=3)
        points = dict(point_pixels=retained.point_pixels, **retained.sensor_fields())
        (maps, (row,)) = _audit_reconstruction(depth, wire, reference, wire, wire, points)
        return (retained, pool, slots, maps, row['native_reference_metrics']['reconstruction_evidence'])
    (kept, pool, slots, maps, metrics) = run(first_ref)
    (changed, changed_pool, changed_slots, changed_maps, changed_metrics) = run(changed_ref)
    for (name, values) in kept.as_dict().items():
        torch.testing.assert_close(values, changed.as_dict()[name], rtol=0, atol=0, equal_nan=True)
    assert torch.equal(pool, changed_pool)
    assert torch.equal(slots, changed_slots)
    assert slots[0, 4] == 4
    for key in ('wire_mask', 'wire_left_depth_valid', 'wire_3d_point_valid', 'first_reject_code'):
        assert torch.equal(maps[key], changed_maps[key])
    assert metrics['sparse']['point_precision_5mm'] == 1
    assert changed_metrics['sparse']['point_precision_5mm'] == pytest.approx(2 / 3)
import pytest
import torch
from dh116.physics.vision import StereoCalibration as StereoCalibration
from dh116.physics.vision import StereoDepth as StereoDepth

@pytest.fixture(scope='module', autouse=True)
def bounded_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(min(old, 4))
    yield
    torch.set_num_threads(old)

def wire_scene():
    (h, w, disparity) = (31, 52, 7)
    rng = torch.Generator().manual_seed(116)
    left = torch.rand((1, 1, h, w), generator=rng).expand(-1, 3, -1, -1).clone() * 0.4
    right = torch.rand((1, 1, h, w), generator=rng).expand(-1, 3, -1, -1).clone() * 0.4
    scale = torch.rand((22,), generator=rng) * 0.4 + 0.5
    warm = torch.tensor([0.95, 0.6, 0.3])[:, None] * scale
    left[0, :, 15, 18:40] = warm
    right[0, :, 15, 18 - disparity:40 - disparity] = warm * 0.89
    right[0, :, 15, 26 - disparity] = 0.12
    K = [[80.0, 0.0, w / 2], [0.0, 80.0, h / 2], [0.0, 0.0, 1.0]]
    T = torch.eye(4, dtype=torch.float64)
    right_pose = T.clone()
    right_pose[0, 3] = 0.08
    calibration = StereoCalibration(K, K, T, right_pose, w, h, 0.08)
    return (left, right, calibration, disparity)

@pytest.mark.parametrize('method', ['wire_census', 'wire_zncc'])
def test_local_wire_matching_ignores_independent_background_and_leaves_occlusion_missing(method):
    (left, right, calibration, disparity) = wire_scene()
    result = StereoDepth(method=method, min_disparity=5, max_disparity=9, block_size=5, subpixel=False, uniqueness_threshold=0.05).compute(left, right, calibration)
    accepted = result['valid'][0]
    assert accepted[15, 23] and accepted[15, 33]
    assert result['disparity_px'][0, 15, 23] == disparity
    assert result['disparity_px'][0, 15, 33] == disparity
    assert not accepted[15, 26]
    assert not accepted[:15].any() and (not accepted[16:].any())
    assert torch.isnan(result['depth_m'][0][~accepted]).all()

def test_first_reject_attribution_preserves_overlap_and_accepted_mask():
    from dh116.physics.diagnostics import wire_intersections
    wire = torch.ones(1, 1, 4, dtype=torch.bool)
    stereo = torch.tensor([[[False, False, True, True]]])
    sampled = torch.tensor([[[False, False, False, True]]])
    reasons = dict(low_texture_left=torch.tensor([[[True, False, True, False]]]), left_right_inconsistent=torch.tensor([[[True, True, False, False]]]), depth_range=torch.tensor([[[True, False, False, False]]]))
    (maps, counts) = wire_intersections(wire, stereo, sampled, reasons)
    assert maps['first_reject_code'].tolist() == [[[1, 2, 4, 0]]]
    assert counts[0]['overlapping_rejections']['left_right_inconsistent'] == 2
    assert counts[0]['first_rejections']['low_texture_left'] == 1
    assert counts[0]['first_rejections']['not_sampled_as_3d_point'] == 1
    assert counts[0]['valid_point_count'] == 1

def test_flat_wire_silhouette_requires_unique_observed_shape_in_both_views():
    (left, right, calibration, disparity) = wire_scene()
    flat = torch.tensor([0.75, 0.48, 0.24])[:, None]
    left[0, :, 15, 18:40] = flat
    right[0, :, 15, 18 - disparity:40 - disparity] = flat * 0.89
    right[0, :, 15, 26 - disparity] = 0.12
    result = StereoDepth(method='wire_silhouette', min_disparity=4, max_disparity=10, block_size=5, subpixel=False, lr_tolerance_px=0.25).compute(left, right, calibration)
    assert result['disparity_px'][0, 15, 18] == disparity
    assert not result['valid'][0, 15, 26]
    assert not result['valid'][0, 15, 33]

def test_observed_ribbon_keeps_missing_centerline_and_actual_measurement_pixels():
    from dh116.physics.wire import TrackedWirePointExtractor as TrackedWirePointExtractor
    (left, _, calibration, _) = wire_scene()
    left[0, :, 14:17, 18:40] = torch.tensor([0.75, 0.48, 0.24])[:, None, None]
    depth = torch.full_like(left[:, 0], float('nan'))
    depth[0, 14, 20:23] = 0.8
    depth[0, 17, 21] = 0.6
    result = TrackedWirePointExtractor(point_sampling='observed_ribbon').extract(left, depth, torch.isfinite(depth), calibration.K_left, calibration.T_world_left)
    surface = result['point_provenance'][0] == 2
    center = result['point_provenance'][0] == 1
    assert center.any() and (not result['point_valid'][0, center].any())
    assert torch.isnan(result['points_world'][0, center]).all()
    assert result['point_valid'][0, surface].all()
    assert set(map(tuple, result['point_pixels'][0, surface].tolist())) == {(14, 20), (14, 21), (14, 22)}
    assert torch.isnan(result['arc_length_m'][0, surface]).all()
    assert (result['track_id'][0, surface] == -1).all()
    assert result['points_world'].shape == (1, 128, 3)

def test_ribbon_expansion_cannot_cross_an_unobserved_colour_gap():
    import numpy as np
    from dh116.physics.wire import _ribbon_pixels
    path = np.array([[2, 2], [2, 3]])
    foreground = np.zeros((8, 8), dtype=bool)
    foreground[2, 2:4] = True
    foreground[3:5, 2] = True
    foreground[2, 5] = True
    measured = np.zeros_like(foreground)
    measured[4, 2] = measured[2, 5] = True
    assert _ribbon_pixels([path], foreground, measured, radius=1) == []
    assert _ribbon_pixels([path], foreground, measured, radius=3) == [(0, 0, 4, 2)]

def test_integer_fallback_rejected_by_right_view_is_not_a_subpixel_rejection(monkeypatch):
    import dh116.physics.vision as tabletop_stereo_depth
    from dh116.physics.diagnostics import wire_intersections
    (left, right, calibration, disparity) = wire_scene()
    index = (0, 15, 23)

    def matcher(a, b, a_wire, b_wire, sign, **kwargs):
        candidate = torch.full_like(a, float('nan'))
        confidence = torch.zeros_like(a)
        good = torch.zeros_like(a_wire)
        used = torch.zeros_like(a_wire)
        if sign == -1:
            candidate[index] = disparity
            confidence[index] = 0.9
            good[index] = True
        return (candidate, confidence, good, dict(search_boundary=used, refinement_valid=used, optional_refinement_used=used))
    monkeypatch.setattr(tabletop_stereo_depth, 'match_wire', matcher)
    output = StereoDepth(method='wire_zncc', min_disparity=5, max_disparity=9, subpixel=True).compute(left, right, calibration)
    diagnostics = output['diagnostics']
    assert not output['valid'][index]
    assert diagnostics['reasons']['right_sample_unavailable'][index]
    assert not diagnostics['reasons']['subpixel_rejected'][index]
    assert not diagnostics['optional_refinement_used'][index]
    roi = torch.zeros_like(output['valid'])
    roi[index] = True
    (_, rows) = wire_intersections(roi, output['valid'], torch.zeros_like(roi), diagnostics['reasons'])
    assert rows[0]['first_rejections']['right_sample_unavailable'] == 1

def rgb_pair():
    (height, width, disparity) = (19, 46, 6)
    left = torch.rand((1, 3, height, width), generator=torch.Generator().manual_seed(116))
    right = torch.zeros_like(left)
    right[..., :-disparity] = left[..., disparity:]
    K = [[80.0, 0.0, width / 2], [0.0, 80.0, height / 2], [0.0, 0.0, 1.0]]
    pose = torch.eye(4, dtype=torch.float64)
    right_pose = pose.clone()
    right_pose[0, 3] = 0.06
    return (left, right, StereoCalibration(K, K, pose, right_pose, width, height, 0.06))

def test_empty_right_prediction_does_not_destroy_the_observed_rgb_match():
    (left, right, calibration) = rgb_pair()
    left_p = torch.zeros_like(left[:, 0])
    right_p = torch.zeros_like(left_p)
    left_p[0, 8, 20] = 0.8
    matcher = SoftWireCorrespondence(min_disparity=3, max_disparity=9, block_size=5)
    first = matcher.compute(left, right, calibration, probabilities=(left_p, right_p))
    assert first['valid'][0, 8, 20]
    assert first['disparity_px'][0, 8, 20] == pytest.approx(6.0, abs=0.2)
    assert torch.isnan(first['depth_m'][~first['valid']]).all()
    second = matcher.compute(left, torch.zeros_like(right), calibration, probabilities=(left_p, right_p))
    assert not second['valid'][0, 8, 20]

def test_explicit_proposal_does_not_erase_rgb_wire_when_head_abstains():
    (left, right, calibration) = rgb_pair()
    wire_rgb = torch.tensor([0.85, 0.55, 0.32])
    left[0, :, 8, 20] = wire_rgb
    right[0, :, 8, 14] = wire_rgb
    p = torch.ones_like(left[:, 0]) * 0.6
    prediction = torch.zeros_like(p, dtype=torch.bool)
    matcher = SoftWireCorrespondence(min_disparity=3, max_disparity=9)
    result = matcher.compute(left, right, calibration, probabilities=(p, p), left_proposal=prediction)
    assert result['candidate_mask'][0, 8, 20]
    assert result['valid'][0, 8, 20]
    assert not result['candidate_mask'].all()

def test_mask_probabilities_alone_do_not_match_textureless_rgb():
    (left, right, calibration) = rgb_pair()
    p = torch.zeros_like(left[:, 0])
    p[0, 8, 20] = 0.8
    matcher = SoftWireCorrespondence(min_disparity=3, max_disparity=9)
    result = matcher.compute(left * 0, right * 0, calibration, probabilities=(p, p.roll(-6, -1)))
    assert not result['valid'].any()

def test_visibility_requires_right_id_and_depth_and_keeps_unknown_separate():
    (left, _, calibration) = rgb_pair()
    z = torch.full_like(left[:, 0], 0.8)
    wire = torch.zeros_like(z, dtype=torch.bool)
    wire[0, 8, 20:23] = True
    right_z = z.clone()
    right_z[0, 8, 15] = 0.75
    right_z[0, 8, 16] = float('nan')
    right_wire = wire.roll(-6, -1)
    right_wire[0, 8, 15] = False
    without_id = native_visibility(z, right_z, wire, calibration)
    assert without_id['unknown'].sum() == 3
    assert not without_id['visible'].any()
    assert not without_id['occluded'].any()
    both = native_visibility(z, right_z, wire, calibration, right_wire=right_wire, right_known=torch.ones_like(right_wire))
    assert both['visible'][0, 8, 20]
    assert both['occluded'][0, 8, 21]
    assert both['unknown'][0, 8, 22]

def test_reference_score_keeps_unmatched_visible_pixels_in_coverage():
    (left, _, calibration) = rgb_pair()
    depth = torch.full_like(left[:, 0], 0.8)
    native = torch.zeros_like(depth, dtype=torch.bool)
    native[0, 8, 20:22] = True
    right_native = native.roll(-6, -1)
    labels = {'idToLabels': {'0': 'BACKGROUND', '1': '/World/envs/env_0/Wire/rod'}}
    identity = dict(frame_id=21, simulation_time=0.1, calibration_sha256=calibration.sha256)
    frame = dict(**identity, left_rgb=left, identity=[{'env_id': 0}])
    ref = dict(**identity, depth_m=depth, right_depth_m=depth, valid=torch.ones_like(native), wire_mask_source_scope='native_resolved_instance_id', validation_only=True, wire_instance_resolution={'wire_inventory_complete': True}, raw_instance_info=labels, raw_instance_ids=native.long(), wire_reference_mask=native, right_wire_instance_resolution={'wire_inventory_complete': True}, right_raw_instance_info={'idToLabels': {'0': 'BACKGROUND', '9': '/World/envs/env_0/Wire/rod'}}, right_raw_instance_ids=right_native.long() * 9, right_wire_reference_mask=right_native)
    detected = native.clone()
    detected[0, 8, 21] = False
    prediction = dict(disparity_px=torch.full_like(depth, 6.0).masked_fill(~detected, float('nan')), valid=detected)
    (result, _) = score_native_correspondence(frame, ref, calibration, prediction, (detected, right_native))
    assert result[0]['true_correspondence_accuracy'] == 1.0
    assert result[0]['true_correspondence_coverage'] == 0.5
    assert result[0]['true_correspondence_completeness'] == 0.5
    assert result[0]['segmentation_iou_left'] == 0.5
    assert result[0]['segmentation_iou_right'] == 1.0
    (separated, _) = score_native_correspondence(frame, ref, calibration, prediction, (detected, right_native), raw_visible_masks=(native, right_native))
    assert separated[0]['segmentation_view_metrics']['left'] == dict(native_wire_count=2, visible_iou=1.0, runtime_iou=0.5, visible_coverage=1.0, runtime_coverage=0.5, unknown_rejected_native_count=1, unknown_rejection_fraction=0.5)
    assert separated[0]['stereo_coverage'] == 0.5
    uncertain = dict(ref, right_valid=torch.ones_like(native))
    uncertain['right_valid'][0, 8, 15] = False
    shifted = dict(prediction, disparity_px=prediction['disparity_px'] - 0.5)
    (checked, _) = score_native_correspondence(frame, uncertain, calibration, shifted, (detected, right_native))
    assert checked[0]['true_correspondence_unresolved_predictions'] == 1
    assert checked[0]['true_correspondence_accuracy'] is None
    assert checked[0]['true_correspondence_completeness'] == 0.0
    ref.pop('right_raw_instance_ids')
    (result, _) = score_native_correspondence(frame, ref, calibration, prediction, (detected, right_native))
    assert result[0]['true_correspondence_accuracy'] is None
    assert result[0]['segmentation_iou_right'] is None
    assert result[0]['visibility_counts'] == dict(visible=0, occluded=0, unknown=2)

def test_probability_heads_and_runtime_unknown_rejection_are_separate():
    logits = torch.zeros(1, 2, 3, 1, 2)
    logits[:, :, 0] = 2
    logits[:, 0, 1] = 4
    logits[:, 0, 2, 0, 0] = -2
    logits[:, 0, 2, 0, 1] = 2
    evidence = segmentation_evidence(dict(logits=logits))
    assert evidence['left']['visible_mask'].tolist() == [[[True, True]]]
    assert evidence['left']['runtime_mask'].tolist() == [[[True, False]]]
    assert evidence['left']['unknown_rejection_mask'].tolist() == [[[False, True]]]
    assert evidence['left']['occluded_probability'].max() > 0.9
    assert evidence['right']['occluded_probability'].max() == 0.5

def test_fixed_trace_records_actual_both_directions_without_changing_depth():
    (left, right, calibration) = rgb_pair()
    p = torch.zeros_like(left[:, 0])
    p[0, 8, 20] = 0.9
    matcher = SoftWireCorrespondence(min_disparity=3, max_disparity=9, subpixel=True)
    clean = matcher.compute(left, right, calibration, probabilities=(p, p.roll(-6, -1)))
    traced = matcher.compute(left, right, calibration, probabilities=(p, p.roll(-6, -1)), trace_pixels=[(0, 8, 20), (0, 0, 0)])
    torch.testing.assert_close(traced['depth_m'], clean['depth_m'], equal_nan=True)
    rows = traced['diagnostics']['point_traces']
    row = rows[0, 8, 20]
    assert row['left']['integer_winner_px'] == 6
    assert row['left']['subpixel_offset_px'] == 0
    assert row['left']['winner_rgb_cost'] == pytest.approx(0, abs=1e-06)
    assert len(row['left']['integer_total_cost']) == 7
    assert row['right'][0]['integer_winner_px'] == 6
    assert row['lr_error_px'] == 0
    assert rows[0, 0, 0]['left'] is None

def test_colour_anchor_fallback_keeps_baseline_and_requires_both_rgb_views():
    roi = torch.zeros((1, 3, 16), dtype=torch.bool)
    roi[0, 1, 7:10] = True
    right_colour = roi.roll(-3, -1)
    right_colour[0, 1, 6] = False
    baseline = roi.clone()
    baseline[0, 1, 8:10] = False

    def prediction(valid, d, z):
        disparity = torch.full(valid.shape, d).masked_fill(~valid, float('nan'))
        return dict(valid=valid, disparity_px=disparity, depth_m=torch.full(valid.shape, z).masked_fill(~valid, float('nan')), confidence=valid.float(), lr_consistency=valid, diagnostics=dict(raw_disparity_px=disparity, reasons={}))
    fused = colour_anchor_fallback(prediction(baseline, 4.0, 0.6), prediction(roi, 3.0, 0.8), (roi, right_colour))
    assert fused['depth_m'][0, 1, 7] == pytest.approx(0.6)
    assert fused['depth_m'][0, 1, 8] == pytest.approx(0.8)
    assert not fused['valid'][0, 1, 9]
    assert torch.equal(fused['candidate_mask'], roi)


def _routing_stereo_calibration():
    import numpy as np

    from dh116.physics.vision import StereoCalibration

    k = [[500.0, 0.0, 240.0], [0.0, 500.0, 160.0], [0.0, 0.0, 1.0]]
    right = np.eye(4)
    right[0, 3] = 0.08
    return StereoCalibration(k, k, np.eye(4), right, 480, 320, 0.08)


def _routing_rgb(calibration, *, wire=None, markers=None):
    import cv2
    import numpy as np

    images = []
    for transform in (calibration.T_world_left, calibration.T_world_right):
        image = np.full((calibration.height, calibration.width, 3), 0.12, dtype=np.float32)

        def project(points):
            pose = transform.numpy()
            optical = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
            pixels = (optical / optical[:, 2:]) @ calibration.K_left.numpy().T
            return np.round(16 * (pixels[:, :2] - 0.5)).astype(np.int32)

        if wire is not None:
            cv2.polylines(image, [project(wire)], False, (0.80, 0.35, 0.07), 5, shift=4)
        if markers is not None:
            for position, color in zip(project([point for point, _ in markers]), [color for _, color in markers]):
                coverage = np.zeros(image.shape[:2], dtype=np.uint8)
                cv2.circle(coverage, position, 22, 255, -1, lineType=cv2.LINE_AA, shift=4)
                coverage = coverage[:, :, None] / 255.0
                image[:] += coverage * (np.asarray(color) - image)
        images.append(torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0))
    return images


def test_routing_stereo_matches_curved_wire_and_rejects_unilateral_evidence():
    import numpy as np

    from dh116.physics.routing_perception import RoutedStereoEstimator, audit_routing_stereo

    calibration = _routing_stereo_calibration()
    x = np.linspace(-0.29, 0.29, 160)
    truth = np.column_stack((x, 0.44 * x + 0.23 * x**2, 1.06 + 0.21 * x))
    left, right = _routing_rgb(calibration, wire=truth)
    estimator = RoutedStereoEstimator(calibration)
    estimate, = estimator.estimate(left, right)
    audit = audit_routing_stereo(estimate, wire_truth_m=truth)
    assert estimate.wire.valid and estimate.wire.tip_valid
    assert estimate.wire.visible_length_m == pytest.approx(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum(), abs=0.04)
    assert audit['wire']['tip_error_mm'] < 15
    assert audit['wire']['tangent_error_deg'] < 12
    assert audit['wire']['centerline_median_error_mm'] < 10
    assert np.all(np.diff(estimate.wire.points_m[:, 0]) > 0)
    missing, = estimator.estimate(left, torch.full_like(right, 0.12))
    assert not missing.wire.valid and missing.wire.occluded and not missing.wire.tip_valid
    assert not missing.wire.points_m.size


def test_routing_stereo_flags_cropped_tip_and_retains_visible_centerline():
    import numpy as np

    from dh116.physics.routing_perception import RoutedStereoEstimator

    x = np.linspace(-0.23, 0.68, 180)
    wire = np.column_stack((x, 0.37 * x, 1.1 + 0.05 * x))
    calibration = _routing_stereo_calibration()
    estimate, = RoutedStereoEstimator(calibration).estimate(*_routing_rgb(calibration, wire=wire))
    assert estimate.wire.valid and estimate.wire.fov_clipped
    assert not estimate.wire.tip_valid
    assert estimate.wire.tip_m is None and estimate.wire.tip_tangent_xyz is None


def test_routing_stereo_fits_bore_pose_and_distinguishes_adjacent_grid_cells():
    import numpy as np

    from dh116.physics.bore import BoreSpec
    from dh116.physics.routing_perception import (
        BORE_MARKER_COLORS,
        BoreFitPrior,
        RoutedStereoEstimator,
        audit_routing_stereo,
        bore_marker_centers,
    )

    calibration = _routing_stereo_calibration()
    prior = BoreFitPrior(
        'bore_0', grid_origin_m=(0.12, 0.0, 0.77),
        grid_axes_xyz=((1, 0, 0), (0, 1, 0)), forward_hint_xyz=(0, 0, 1),
    )
    estimator = RoutedStereoEstimator(calibration, bore_priors=(prior,))
    for cell, x in enumerate((0.1225, 0.1725)):
        truth = BoreSpec((x, -0.004, 0.77), (0.2, -0.13, 1.0))
        markers = list(zip(bore_marker_centers(truth), BORE_MARKER_COLORS))
        estimate, = estimator.estimate(*_routing_rgb(calibration, markers=markers))
        bore, = estimate.bores
        audit = audit_routing_stereo(estimate, bore_truth_by_slot={'bore_0': truth})
        assert bore.valid and bore.grid_cell == (cell, 0)
        assert bore.confidence > 0
        assert audit['bores']['bore_0']['center_error_mm'] < 7
        assert audit['bores']['bore_0']['axis_error_deg'] < 7
        assert abs(bore.center_m[0] - (prior.grid_origin_m[0] + cell * 0.05)) > 0.0005
    hidden, = estimator.estimate(*_routing_rgb(calibration, markers=markers[:-1]))
    assert not hidden.bores[0].valid and hidden.bores[0].center_m is None

def test_routing_stereo_ignores_a_neighbor_outside_the_calibrated_work_volume():
    import numpy as np

    from dh116.physics.routing_perception import RoutedStereoEstimator

    calibration = _routing_stereo_calibration()
    x = np.linspace(-0.29, 0.29, 160)
    wire = np.column_stack((x, 0.44 * x + 0.23 * x**2, 1.06 + 0.21 * x))
    neighbor = np.column_stack((x + 0.69, 0.78 + 0.45 * x, 2.2 + 0.10 * x))
    images = _routing_rgb(calibration, wire=wire)
    peer = _routing_rgb(calibration, wire=neighbor)
    both = [torch.where(other[:, :1] > 0.50, other, image)
            for image, other in zip(images, peer, strict=True)]
    estimator = RoutedStereoEstimator(calibration, workspace_bounds_m=(
        (-0.34, -0.20, 0.82), (0.34, 0.20, 1.28),
    ))
    isolated, = estimator.estimate(*images)
    repeated, = estimator.estimate(*both)
    assert isolated.wire.valid and isolated.wire.tip_valid
    assert repeated.wire.reason == isolated.wire.reason
    np.testing.assert_array_equal(repeated.wire.points_m, isolated.wire.points_m)



def test_routing_bore_marker_window_rejects_peer_without_snapping_center():
    import numpy as np

    from dh116.physics.bore import BoreSpec
    from dh116.physics.routing_perception import (
        BORE_MARKER_COLORS, BoreFitPrior, RoutedStereoEstimator, bore_marker_centers,
    )

    cal = _routing_stereo_calibration()
    local = BoreSpec((0.124, -0.004, 0.77), (0.2, -0.13, 1.0))
    peer = BoreSpec((-0.124, -0.004, 0.77), (0.2, -0.13, 1.0))
    markers = [(pos, col) for bore in (local, peer)
               for pos, col in zip(bore_marker_centers(bore), BORE_MARKER_COLORS, strict=True)]
    images = _routing_rgb(cal, markers=markers)
    opts = dict(grid_origin_m=(0.12, 0., 0.77), grid_axes_xyz=((1, 0, 0), (0, 1, 0)),
                forward_hint_xyz=(0, 0, 1))
    ambiguous, = RoutedStereoEstimator(cal, bore_priors=(BoreFitPrior('bore_0', **opts),)).estimate(*images)
    assert ambiguous.bores[0].reason == 'ambiguous_markers'
    prior = BoreFitPrior('bore_0', marker_search_half_extent_m=(0.09, 0.08, 0.06), **opts)
    estimate, = RoutedStereoEstimator(cal, bore_priors=(prior,)).estimate(*images)
    bore, = estimate.bores
    assert bore.valid and bore.grid_cell == (0, 0)
    assert np.linalg.norm(bore.center_m - local.center_m) < 0.007
    assert abs(bore.center_m[0] - prior.grid_origin_m[0]) > 0.0005


def test_routing_static_fixture_fusion_persists_during_occlusion_and_resets():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import (
        BoreFitPrior, RoutingBoreEstimate, RoutingStereoEstimate, RoutingStereoTemporalFilter,
        RoutingWireEstimate,
    )

    prior = BoreFitPrior('bore_0', (0.514, 0.480, 0.575))
    fusion = RoutingStereoTemporalFilter((prior,))
    absent = RoutingBoreEstimate('bore_0', reason='ambiguous_markers', occluded=True)
    axis = np.array([0., 1., 0.])
    wire = RoutingWireEstimate(np.empty((0, 3)), np.empty(0), 0., None, None, False,
                               False, 0., True, False, 'wire_not_observed', 0.)
    fit = RoutingBoreEstimate('bore_0', axis_xyz=axis, valid=True, confidence=0.8,
                              grid_cell=(0, 0), reprojection_rms_px=0.1)
    raw = RoutingStereoEstimate(wire, (absent,), 'camera1')
    assert not fusion.update(raw, timestamp_s=0., trial=0).bores[0].valid
    for k in range(10):
        center = np.array(prior.grid_origin_m) + [0.002 + 0.001 * (-1)**k, 0.003, 0.]
        if k == 2:
            center[1] += 0.05
        observed = replace(fit, center_m=center, entry_m=center - 0.002 * axis,
                           grid_cell=(1, 0) if k == 2 else (0, 0))
        fused = fusion.update(replace(raw, bores=(observed,)), timestamp_s=(k + 1) / 60, trial=0)
        assert (fused.bores[0].source == 'stereo_static_fixture_latch') == (k == 9)
    locked = fusion.update(raw, timestamp_s=11 / 60, trial=0).bores[0]
    assert locked.valid and locked.temporal_samples == 9 and locked.validation == 'occluded'
    assert locked.center_m == pytest.approx([0.514 + (4 * 0.003 + 5 * 0.001) / 9, 0.483, 0.575])
    bad = replace(fit, center_m=locked.center_m + [0., 0.05, 0.],
                  entry_m=locked.entry_m + [0., 0.05, 0.], grid_cell=(1, 0))
    for k in range(12, 15):
        conflict = fusion.update(replace(raw, bores=(bad,)), timestamp_s=k / 60, trial=0).bores[0]
        assert conflict.valid == (k < 14)
        np.testing.assert_array_equal(conflict.center_m, locked.center_m)
    assert conflict.validation == 'conflict_fallback'
    assert not fusion.update(raw, timestamp_s=15 / 60, trial=0).bores[0].valid
    recovered = fusion.update(replace(raw, bores=(observed,)), timestamp_s=16 / 60, trial=0).bores[0]
    assert recovered.valid and recovered.validation == 'confirmed'
    np.testing.assert_array_equal(recovered.center_m, locked.center_m)
    assert not fusion.update(raw, timestamp_s=0., trial=1).bores[0].valid


def test_routing_tip_filter_never_promotes_prediction_to_centerline_evidence():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    points = np.array([[0., 0.2, 0.7], [0., 0.4, 0.7]])
    wire = RoutingWireEstimate(points, np.array([0, 0]), 0.2, points[-1],
                               np.array([0., 1., 0.]), True, True, 0.99,
                               False, False, 'ok', 0.99)
    frame = RoutingStereoEstimate(wire, (), 'camera2')
    fusion = RoutingStereoTemporalFilter((), wire_length_m=0.2)
    fusion.update(frame, timestamp_s=0., trial=0)
    moving = replace(wire, tip_m=wire.tip_m + [0., 0.002, 0.])
    actual = fusion.update(replace(frame, wire=moving), timestamp_s=1 / 60, trial=0).wire
    assert actual.tip_source == 'measured_filtered'
    assert 0.4 < actual.tip_m[1] < moving.tip_m[1]
    successive = replace(wire, tip_m=wire.tip_m + [0., 0.003, 0.])
    actual = fusion.update(replace(frame, wire=successive), timestamp_s=2 / 60, trial=0).wire
    absent = replace(wire, tip_valid=False, tip_m=None, tip_tangent_xyz=None, occluded=True)
    missing = replace(frame, wire=absent)
    predicted = fusion.update(missing, timestamp_s=3 / 60, trial=0).wire
    assert predicted.tip_source == 'predicted' and predicted.tip_valid
    assert predicted.tip_m[1] > actual.tip_m[1]
    np.testing.assert_array_equal(predicted.points_m, absent.points_m)

    from types import SimpleNamespace

    from dh116.rl.routing import _RoutingStereo

    camera = object.__new__(_RoutingStereo)
    camera.calibration = SimpleNamespace(sha256='camera2')
    camera.args = SimpleNamespace(wire_length_m=0.2)
    camera.rgb_control = False
    camera.active_sample_count = camera.valid_wire_count = camera.valid_tip_count = camera.valid_bore_count = 0
    camera.bore_frames = {'raw': 0, 'raw_usable': 0, 'usable': 0, 'latched': 0}
    camera.audit_metrics = {}
    camera.tip_sources = {}
    camera.tip_rejections = {}
    camera.grid_priors = ()
    expert = SimpleNamespace(bores_by_id={})
    obs, record = camera._observe(replace(frame, wire=predicted), missing, points, expert)
    assert obs.wire_nodes_m is None and obs.tip_m is not None
    assert record['raw_physical_reference_error']['wire']['tip_error_mm'] is None
    low_centerline_confidence = replace(frame, wire=replace(predicted, confidence=0.10))
    obs, _ = camera._observe(low_centerline_confidence, missing, points, expert)
    np.testing.assert_array_equal(obs.tip_m, predicted.tip_m)
    low_tip_confidence = replace(frame, wire=replace(predicted, tip_confidence=0.64))
    obs, _ = camera._observe(low_tip_confidence, missing, points, expert)
    assert obs.tip_m is None

    with pytest.raises(ValueError, match='advance'):
        fusion.update(missing, timestamp_s=3 / 60, trial=0)
    clipped = replace(missing, wire=replace(absent, fov_clipped=True))
    assert not fusion.update(clipped, timestamp_s=4 / 60, trial=0).wire.tip_valid
    assert not fusion.update(missing, timestamp_s=6 / 60, trial=0).wire.tip_valid
    assert not fusion.update(missing, timestamp_s=0., trial=1).wire.tip_valid
    false_cap = replace(wire, occluded=True, visible_length_m=0.15, tip_m=wire.tip_m + [0., -0.10, 0.])
    rejected = fusion.update(replace(frame, wire=false_cap), timestamp_s=1 / 60, trial=1).wire
    assert not rejected.tip_valid and rejected.tip_rejection == 'occluded_fragment'

def test_compact_stereo_recovers_unseen_bore_thickness_and_peg_endpoints():
    import numpy as np

    from dh116.env.routing import PegSpec
    from dh116.physics.bore import BoreSpec
    from dh116.physics.routing_perception import (
        BORE_MARKER_COLORS, BORE_EXIT_MARKER_COLOR, PEG_MARKER_COLOR, BoreFitPrior,
        RoutedStereoEstimator, RoutingStereoTemporalFilter, bore_exit_marker_center,
        bore_marker_centers, peg_marker_centers,
    )

    cal = _routing_stereo_calibration()
    prior = BoreFitPrior('bore_0', (.12, 0., .80), forward_hint_xyz=(0, 0, 1), measure_thickness=True)
    estimator = RoutedStereoEstimator(cal, bore_priors=(prior,), observe_compact_peg=True)
    peg = PegSpec('peg_0', (.080, -.082, .81), .016, .050)
    bore = BoreSpec((.153, .024, .78), (.125, -.10, 1.), axial_thickness_m=.011)
    tags = list(zip(bore_marker_centers(bore), BORE_MARKER_COLORS, strict=True))
    tags += [(bore_exit_marker_center(bore), BORE_EXIT_MARKER_COLOR)]
    tags += [(point, PEG_MARKER_COLOR) for point in peg_marker_centers(peg)]
    estimate, = estimator.estimate(*_routing_rgb(cal, markers=tags))
    assert estimate.bores[0].valid and estimate.peg.valid
    assert np.linalg.norm(estimate.peg.center_m - peg.center_m) < .004
    assert abs(estimate.peg.length_m - 2.*peg.half_length_m) < .004
    assert abs(estimate.bores[0].axial_thickness_m - bore.axial_thickness_m) < .004
    temporal = RoutingStereoTemporalFilter((prior,))
    for i in range(10):
        fused = temporal.update(estimate, timestamp_s=i / 60, trial=0)
    assert fused.peg.temporal_samples == 10
    missing, = estimator.estimate(*_routing_rgb(cal, markers=tags[:4]))
    assert not missing.peg.valid and not missing.bores[0].valid
    continued = temporal.update(missing, timestamp_s=1., trial=0)
    assert continued.peg.valid and continued.bores[0].valid



def test_markerless_stereo_network_fuses_eyes_and_trains_all_heads():
    from dh116.physics.stereo_dlo_net import StereoDLOFixtureNet, stereo_dlo_loss

    torch.manual_seed(74)
    rgb = torch.rand(1, 2, 3, 32, 48)
    altered = rgb.clone()
    altered[:, 1] = 0.
    stereo = StereoDLOFixtureNet()
    single = StereoDLOFixtureNet(fuse_epipolar=False)
    expected = {
        'wire': (1, 2, 32, 48),
        'reliability': (1, 2, 32, 48),
        'tangent': (1, 2, 2, 32, 48),
        'landmarks': (1, 2, 5, 32, 48),
        'disparity': (1, 2, 32, 48),
    }
    prediction = stereo(rgb)
    assert {key: tuple(value.shape) for key, value in prediction.items()} == expected
    assert not torch.allclose(prediction['wire'][:, 0], stereo(altered)['wire'][:, 0])
    torch.testing.assert_close(single(rgb)['wire'][:, 0], single(altered)['wire'][:, 0])

    mask = torch.ones(1, 2, 32, 48)
    points = torch.zeros(1, 2, 5, 32, 48)
    points[..., 9, 14] = 1.
    tangent = torch.rand(1, 2, 2, 32, 48)
    targets = dict(wire=mask, reliability=mask, landmarks=points, tangent=tangent, disparity=mask * 7.,
                   landmark_valid=torch.ones(1, 2, 5, dtype=torch.bool))
    loss = stereo_dlo_loss(prediction, targets)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in stereo.parameters())



def test_markerless_geometry_uses_bilateral_subpixel_evidence_and_abstains():
    import numpy as np
    from dh116.physics.routing_perception import BoreFitPrior, estimate_markerless_rectified

    h, w = 64, 80
    k = [[92., 0., 40.], [0., 92., 32.], [0., 0., 1.]]
    left, right = np.eye(4), np.eye(4)
    right[0, 3] = .08
    calibration = StereoCalibration(k, k, left, right, w, h, .08)
    y, x = np.mgrid[:h, :w].astype(float) + .5
    endpoints = np.array([[67.6, 38.2], [28.53, 21.4], [40.3, 27.5], [44.18, 45.2], [44.44, 46.2]])
    disparities = np.array([8.4, 7.8, 8.1, 9.15, 9.17])
    landmarks = []
    wire = []
    support = []
    for eye in (0, 1):
        points = endpoints.copy()
        points[:, 0] -= eye * disparities
        landmarks.append(np.stack([8. - .9 * ((x-u)**2 + (y-v)**2) for u, v in points]))
        cable_x = x + eye * disparities[0]
        line = 18.2 + (cable_x - 16.) * (20. / 51.6)
        tube = (np.abs(line - y) <= 1.35) & (cable_x >= 16.) & (cable_x <= 67.6)
        wire.append(np.where(tube, 7., -7.))
        support.append(np.ones((h, w), bool))
    tangent = np.broadcast_to(np.array([1., 20./51.6])[None, :, None, None], (2, 2, h, w)).copy()
    prediction = dict(wire=np.stack(wire), reliability=np.stack(wire), tangent=tangent,
                      landmarks=np.stack(landmarks), disparity=np.full((2, h, w), 8.4))
    prior = BoreFitPrior('bore_0', (0., 0., .8), measure_thickness=True)
    estimate = estimate_markerless_rectified(calibration, prediction, supported=np.stack(support),
                                             bore_priors=(prior,))
    assert estimate.wire.valid and estimate.wire.tip_valid
    assert estimate.peg.valid and estimate.bores[0].valid
    expected_tip = (np.linalg.inv(k) @ [*endpoints[0], 1.]) * (92. * .08 / 8.4)
    np.testing.assert_allclose(estimate.wire.tip_m, expected_tip, atol=.008)
    assert 'markerless' in estimate.wire.source and 'markerless' in estimate.bores[0].source
    support[1][:] = False
    invalid = estimate_markerless_rectified(calibration, prediction, supported=np.stack(support),
                                            bore_priors=(prior,))
    assert not invalid.wire.valid and not invalid.wire.tip_valid
    assert not invalid.peg.valid and not invalid.bores[0].valid


def test_markerless_synthetic_labels_preserve_calibration_and_low_contrast():
    import numpy as np

    from scripts.train_stereo_dlo import BASELINE, FOCAL, profile, sample

    seed = 43949
    scene = profile(seed, 'black_on_dark')
    assert np.max(np.abs(scene['color'] - scene['base'])) < .032
    assert scene['color'].max() < .20

    pair = sample((seed, 'black_on_dark', 2))
    uv = pair['landmarks']
    np.testing.assert_allclose(uv[0, :, 1], uv[1, :, 1], atol=1e-6)
    landmarks_z = np.r_[pair['wire_truth'][-1, 2], pair['fixture_truth'][:, 2]]
    np.testing.assert_allclose(uv[0, :, 0] - uv[1, :, 0], FOCAL * BASELINE / landmarks_z, atol=1e-5)
    visible = pair['wire'].astype(bool)
    assert visible.any(axis=(1, 2)).all()
    assert np.all(pair['disparity'][visible] > 0.)
    assert np.all(pair['disparity'][~visible] == 0.)
    assert pair['scene_id'] == seed and pair['frame'] == 2



def test_markerless_temporal_ridge_refines_only_consecutive_observations():
    import numpy as np
    from dataclasses import replace
    from dh116.physics.routing_perception import RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate

    source = 'bilateral_markerless_ridge_epipolar_matching'
    points = np.column_stack((np.linspace(.20, .28, 9), np.zeros(9), np.full(9, .8)))
    wire = RoutingWireEstimate(points, np.zeros(9, dtype=int), .08, None, None, True, False,
                               .92, False, False, 'observed', 1., source=source)
    observation = RoutingStereoEstimate(wire, (), 'same-calibration')
    temporal = RoutingStereoTemporalFilter(())
    temporal.update(observation, timestamp_s=0., trial=0)
    moved = replace(observation, wire=replace(wire, points_m=points + [0., .003, 0.]))
    refined = temporal.update(moved, timestamp_s=1/60, trial=0).wire.points_m
    assert np.all(refined[:, 1] > 0.002)
    assert np.all(refined[:, 1] < 0.003)
    hidden = replace(observation, wire=replace(wire, valid=False, points_m=np.empty((0, 3)),
                                               segment_ids=np.empty(0, dtype=int), visible_length_m=0.))
    assert not temporal.update(hidden, timestamp_s=2/60, trial=0).wire.valid
    fresh = temporal.update(moved, timestamp_s=3/60, trial=0)
    np.testing.assert_array_equal(fresh.wire.points_m, moved.wire.points_m)



@pytest.mark.parametrize("version", (2, 3, 4))
def test_markerless_native_has_subpixel_landmark_head_and_checkpoint(tmp_path, version):
    import torch

    from dh116.physics.routing_perception import load_stereo_dlo
    from dh116.physics.stereo_dlo_net import (
        DLO_CHECKPOINT_SCHEMA_V2,
        DLO_CHECKPOINT_SCHEMA_V3,
        DLO_CHECKPOINT_SCHEMA_V4,
        StereoDLOFixtureNet,
        stereo_dlo_loss,
    )

    model = StereoDLOFixtureNet(fuse_epipolar=True, version=version)
    weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    lower_limit = 1_500_000 if version >= 3 else 2_000_000
    assert lower_limit <= weights_bytes <= 6_000_000
    rgb = torch.rand((1, 2, 3, 48, 64))
    result = model(rgb)
    assert result["wire"].shape == (1, 2, 48, 64)
    assert result["landmark_xy"].shape == (1, 2, 5, 2)
    assert result["landmark_confidence"].shape == (1, 2, 5)
    truth_xy = result["landmark_xy"].detach() + 0.25
    targets = {key: torch.zeros_like(result[key]) for key in ("wire", "reliability", "tangent", "landmarks")}
    targets["landmarks"][..., 15, 20] = 1.
    targets["landmark_xy"] = truth_xy
    targets["landmark_valid"] = torch.ones_like(result["landmark_confidence"], dtype=torch.bool)
    loss = stereo_dlo_loss(result, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.head.weight.grad is not None and model.head.weight.grad.abs().sum() > 0.
    path = tmp_path / "native-stereo.pt"
    schema = {2: DLO_CHECKPOINT_SCHEMA_V2, 3: DLO_CHECKPOINT_SCHEMA_V3, 4: DLO_CHECKPOINT_SCHEMA_V4}[version]
    torch.save(dict(schema=schema, fuse_epipolar=True,
                    input_shape=(48, 64), model=model.state_dict()), path)
    loaded = load_stereo_dlo(path)
    assert loaded.version == version and loaded.input_shape == (48, 64)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(rgb)["landmark_xy"], result["landmark_xy"])
    from dh116.physics.routing_perception import RoutedStereoEstimator
    from dh116.physics.vision import stere_resol__resize_calibration

    resized = stere_resol__resize_calibration(_routing_stereo_calibration(), 64, 48)
    estimator = RoutedStereoEstimator(resized, markerless_model=loaded)
    observations = estimator.estimate(rgb[:, 0], rgb[:, 1])
    if version >= 3:
        raster = stere_resol__resize_calibration(resized, 32, 24)
        assert observations[0].inference_calibration_sha256 == raster.sha256
        with torch.inference_mode(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            half = loaded.forward_half(rgb)
            full = loaded(rgb)
        assert half["disparity"].shape == (1, 2, 24, 32)
        assert half["disparity"].dtype == half["landmark_xy"].dtype == torch.float32
        torch.testing.assert_close(half["landmark_xy"], full["landmark_xy"])
        disparity = torch.nn.functional.interpolate(
            half["disparity"], size=(48, 64), mode="bilinear", align_corners=False,
        )
        torch.testing.assert_close(2. * disparity, full["disparity"])
    else:
        assert observations[0].inference_calibration_sha256 == resized.sha256
    rgb[..., 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite in"):
        estimator.estimate(rgb[:, 0], rgb[:, 1])



def test_markerless_native_landmarks_keep_calibrated_subpixel_depth_and_support():
    import numpy as np
    from dh116.physics.routing_perception import estimate_markerless_rectified

    calibration = _routing_stereo_calibration()
    h, w = calibration.height, calibration.width
    uv = np.broadcast_to(np.array([50.3, 30.4]), (2, 5, 2)).copy()
    uv[1, :, 0] -= np.array([40.2, 40.2, 44.4, 40.2, 40.4])
    uv[:, 2, 1] += 2.
    prediction = dict(wire=np.full((2, h, w), -10., dtype=np.float16), reliability=np.zeros((2, h, w)),
                      tangent=np.zeros((2, 2, h, w)), disparity=np.ones((2, h, w)),
                      landmark_xy=uv, landmark_confidence=np.ones((2, 5)))
    estimate = estimate_markerless_rectified(calibration, prediction)
    assert estimate.peg.valid
    z = float(calibration.K_left[0, 0]) * calibration.baseline_m / 40.2
    assert estimate.peg.endpoints_m[0, 2] == pytest.approx(z, abs=1.e-7)
    support = np.ones((2, h, w), dtype=bool)
    support[1, 30:32, 9:12] = False
    rejected = estimate_markerless_rectified(calibration, prediction, supported=support)
    assert not rejected.peg.valid



def test_native_metric_landmark_loss_triangulates_visible_calibrated_pairs():
    import numpy as np
    import torch
    from scripts.train_stereo_dlo import _peg_visible_surface_depth, metric_landmark_loss, metric_wire_depth_loss

    k = torch.tensor([[250., 0., 240.], [0., 250., 180.], [0., 0., 1.]]).repeat(1, 2, 1, 1)
    # An 80 mm baseline at one meter projects to 20 calibrated pixels.
    truth = torch.tensor([[[[245., 185.]], [[225., 185.]]]])
    target = dict(k=k, baseline_m=torch.tensor([.08]), landmark_xy=truth,
                  landmark_valid=torch.ones((1, 2, 1), dtype=torch.bool),
                  landmark_depth_m=torch.ones((1, 1)))
    assert metric_landmark_loss(truth, target) == 0.
    shifted = (truth + torch.tensor([[[[0., 0.]], [[.25, .25]]]])).requires_grad_()
    loss = metric_landmark_loss(shifted, target)
    assert loss > .02
    loss.backward()
    assert torch.isfinite(shifted.grad).all() and shifted.grad.abs().max() > 0.
    target['landmark_valid'][:, 1] = False
    assert metric_landmark_loss(shifted, target) == 0.

    wire = torch.ones((1, 2, 1, 2))
    wire[..., 1] = 0.
    disparity = torch.full_like(wire, 20.)
    dense_target = dict(k=k, baseline_m=torch.tensor([.08]), wire=wire, disparity=disparity)
    assert metric_wire_depth_loss(disparity, dense_target) == 0.
    perturbed = disparity.clone()
    perturbed[..., 0] -= .25
    perturbed.requires_grad_()
    dense_loss = metric_wire_depth_loss(perturbed, dense_target)
    assert dense_loss > .1
    dense_loss.backward()
    assert torch.count_nonzero(perturbed.grad[..., 0]) == 2
    assert torch.count_nonzero(perturbed.grad[..., 1]) == 0

    # Axis points away from the camera in X. The rear cap's axis is behind
    # the opaque near cylindrical side, while the front cap is directly visible.
    endpoints = np.array([[.5, 0., 1.], [.7, 0., 1.]])
    np.testing.assert_allclose(_peg_visible_surface_depth(endpoints, .016), [1., .984])



def test_markerless_horizontal_ridge_refines_disparity_against_native_texture():
    import cv2
    import numpy as np
    from dh116.physics.routing_perception import _dlo_refine_epipolar

    height, width = 100, 180
    x = np.arange(width, dtype=np.float32)
    y = np.arange(height, dtype=np.float32)
    true_disparity = 13.25
    texture = np.sin(.45 * x) + .35 * np.sin(.87 * x) + .35 * np.cos(.18 * x)
    source = (.35 + .15 * np.exp(-0.16 * (y[:, None] - 48.) ** 2) * texture).astype(np.float32)
    target = cv2.warpAffine(source, np.array([[1., 0., -true_disparity], [0., 1., 0.]]),
                            (width, height), flags=cv2.INTER_LINEAR)
    target = .08 + .75 * target
    left = np.column_stack((np.arange(45., 135., 6.), np.full(15, 48.5)))
    coarse_right = left - [17., 0.]
    refined, valid = _dlo_refine_epipolar(left, coarse_right, (source, target), (8., 26.))
    assert valid.sum() >= 12
    np.testing.assert_allclose((left - refined)[valid, 0], true_disparity, atol=.22)

    flat = np.broadcast_to(np.exp(-.16 * (y[:, None] - 48.) ** 2), source.shape).astype(np.float32)
    _, valid = _dlo_refine_epipolar(left, coarse_right, (flat, flat), (8., 26.))
    assert not valid.any()



def test_markerless_static_fixture_consensus_persists_with_early_spatial_outliers():
    import numpy as np
    from dh116.physics.routing_perception import (
        BoreFitPrior, RoutingBoreEstimate, RoutingPegEstimate, RoutingStereoEstimate,
        RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    prior = BoreFitPrior('bore_0', (0., 0., .8), measure_thickness=True)
    filt = RoutingStereoTemporalFilter((prior,), markerless_fixture_consensus=True)
    axis = np.array([0., 1., 0.])
    wire = RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None, False,
                               False, 0., False, False, 'test', 0.)

    def obs(shift=0., valid=True):
        center = np.array([shift, 0., .8])
        bore = RoutingBoreEstimate('bore_0', center, axis, center - .004 * axis, valid=valid,
                                   confidence=.84, axial_thickness_m=.008, reprojection_rms_px=.1)
        peg = RoutingPegEstimate(np.array([[shift, -.1, .8], [shift + .085, -.1, .8]]),
                                 np.array([1., 0., 0.]), valid=valid)
        return RoutingStereoEstimate(wire, (bore,), 'test-calibration', peg)

    for i, shift in enumerate((.05, -.043, 0., .001, -.001, 0., .002, -.002, 0.)):
        fused = filt.update(obs(shift), timestamp_s=i / 60., trial=0)
    assert fused.bores[0].temporal_samples == 7 and fused.peg.temporal_samples == 7
    np.testing.assert_allclose(fused.bores[0].center_m, [0., 0., .8], atol=.0001)
    np.testing.assert_allclose(fused.peg.center_m, [.0425, -.1, .8], atol=.0001)
    hidden = filt.update(obs(valid=False), timestamp_s=.2, trial=0)
    assert hidden.bores[0].valid and hidden.peg.valid
    reset = filt.update(obs(valid=False), timestamp_s=0., trial=1)
    assert not reset.bores[0].valid and not reset.peg.valid



def test_markerless_bore_refines_both_landmarks_with_one_supported_stereo_shift():
    import cv2
    import numpy as np
    from dh116.physics.routing_perception import _dlo_refine_bore_pair

    width, height = 180, 100
    x = np.arange(width, dtype=np.float32)
    y = np.arange(height, dtype=np.float32)
    texture = np.sin(.39 * x) + .41 * np.cos(.17 * x) + .3 * np.cos(.73 * x)
    left_rgb = (.5 + .2 * np.exp(-.02 * (y[:, None] - 48) ** 2) * texture).astype(np.float32)
    right_rgb = cv2.warpAffine(left_rgb, np.array([[1., 0., -13.25], [0., 1., 0.]]),
                               (width, height), flags=cv2.INTER_LINEAR)
    left = np.array([[77.5, 47.5], [78.5, 49.5]])
    predicted_right = left - [16., 0.]
    corrected = _dlo_refine_bore_pair(left, predicted_right, (left_rgb, right_rgb), (8., 26.))
    np.testing.assert_allclose((left - corrected)[:, 0], 13.25, atol=.25)
    np.testing.assert_allclose(corrected[1] - corrected[0], predicted_right[1] - predicted_right[0])
    flat = np.full_like(left_rgb, .3)
    np.testing.assert_array_equal(
        _dlo_refine_bore_pair(left, predicted_right, (left_rgb, flat), (8., 26.)), predicted_right,
    )


def test_markerless_native_wire_uses_only_reciprocal_bilateral_geometry():
    import numpy as np
    from dh116.physics.routing_perception import estimate_markerless_rectified

    height, width = 72, 96
    k = [[100., 0., 48.], [0., 100., 36.], [0., 0., 1.]]
    left, right = np.eye(4), np.eye(4)
    right[0, 3] = .08
    native = StereoCalibration(k, k, left, right, width, height, .08)
    y, x = np.mgrid[:height, :width].astype(float) + .5
    logits = []
    for eye in (0, 1):
        column = x + eye * 10.
        ribbon = (abs(y - (16. + .5 * column)) < 1.4) & (column >= 17.) & (column <= 83.)
        logits.append(np.where(ribbon, 8., -8.))
    logits = np.asarray(logits, dtype=np.float32)
    # The supplied keypoint is on the opposite end of the rigidly oriented cable.
    uv = np.zeros((2, 5, 2), dtype=float)
    uv[0, 0] = [18., 25.]
    uv[1, 0] = [8., 25.]
    confidence = np.zeros((2, 5), dtype=float)
    confidence[:, 0] = .99
    prediction = dict(wire=logits, reliability=logits, landmark_xy=uv, landmark_confidence=confidence)
    images = np.asarray(logits > 0., dtype=np.float32) * .5 + .2
    estimate = estimate_markerless_rectified(native, prediction, native_calibration=native,
                                             images_gray=images)
    assert estimate.wire.valid
    assert len(estimate.wire.points_m) >= 12
    np.testing.assert_allclose(estimate.wire.points_m[:, 2], .8, atol=.008)
    assert estimate.wire.tip_m is None or estimate.wire.tip_m[1] > .12
    prediction["wire"] = logits.copy()
    prediction["wire"][1] = -8.
    invalid = estimate_markerless_rectified(native, prediction, native_calibration=native,
                                            images_gray=images)
    assert not invalid.wire.valid


def test_markerless_native_horizontal_wire_requires_reciprocal_texture():
    import numpy as np
    from dh116.physics.routing_perception import estimate_markerless_rectified

    height, width = 72, 120
    k = [[100., 0., 60.], [0., 100., 36.], [0., 0., 1.]]
    left, right = np.eye(4), np.eye(4)
    right[0, 3] = .08
    calibration = StereoCalibration(k, k, left, right, width, height, .08)
    y, x = np.mgrid[:height, :width].astype(float) + .5
    left_mask = (np.abs(y - 35.5) < 1.7) & (x >= 23.) & (x <= 96.)
    rng = np.random.default_rng(28)
    texture = np.broadcast_to(rng.uniform(.25, .85, width), (height, width))
    left_gray = np.where(left_mask, texture, .15)
    masks = np.stack((left_mask, np.roll(left_mask, -10, axis=1)))
    gray = np.stack((left_gray, np.roll(left_gray, -10, axis=1))).astype(np.float32)
    logits = np.where(masks, 8., -8.)
    prediction = dict(wire=logits, reliability=logits, landmark_xy=np.zeros((2, 5, 2)),
                      landmark_confidence=np.zeros((2, 5)))
    estimate = estimate_markerless_rectified(calibration, prediction, native_calibration=calibration,
                                             images_gray=gray)
    assert estimate.wire.valid
    assert len(estimate.wire.points_m) >= 12
    np.testing.assert_allclose(estimate.wire.points_m[:, 2], .8, atol=.015)
    invalid = estimate_markerless_rectified(calibration, prediction, native_calibration=calibration,
                                            images_gray=np.zeros_like(gray))
    assert not invalid.wire.valid


def test_routing_reciprocal_row_crossings_filter_separated_candidates():
    import numpy as np
    from dh116.physics.routing_perception import _WireTrace, _unique_crossings

    main = _WireTrace(np.array([[12., 22.], [16., 24.], [20., 26.]]), False, False)
    near = _WireTrace(main.points_px + [.5, 0.], False, False)
    far = _WireTrace(main.points_px + [3., 0.], False, False)
    query = np.array([[31., 22., .5], [32., 24., .5], [32., 26., .5], [32., 22., -.5]])
    valid = _unique_crossings(query, [main, near], 1, (7., 20.))
    np.testing.assert_allclose(valid[:2], [[12.25, 2.], [16.25, 2.]])
    assert np.isnan(valid[2:]).all()
    assert np.isnan(_unique_crossings(query, [main, far], 1, (7., 20.))).all()

def test_v5_joint_landmarks_find_shared_row_and_keep_signed_disparity():
    import torch

    from dh116.physics.routing_perception import _dlo_joint_epipolar_landmark_peaks

    logits = torch.full((1, 2, 5, 18, 36), -7.)
    support = torch.ones((1, 2, 18, 36), dtype=torch.bool)
    logits[0, 0, 3, 5, 18] = 8.
    logits[0, 1, 3, 12, 24] = 8.
    logits[0, 0, 3, 9, 23] = 5.
    logits[0, 1, 3, 9, 18] = 5.
    logits[0, 1, 3, 9, 26] = 6.   # A stronger right response has negative disparity.
    xy, confidence = _dlo_joint_epipolar_landmark_peaks(logits, support, (3., 7.))
    torch.testing.assert_close(xy[0, :, 3], torch.tensor([[23.5, 9.5], [18.5, 9.5]]))
    assert torch.count_nonzero(confidence) == 2
    assert (confidence[0, :, 3] > .95).all()


def test_v5_center_only_bore_latch_is_causal_and_not_a_pose_measurement():
    import numpy as np

    from dh116.physics.routing_perception import (
        BoreFitPrior, RoutingStereoTemporalFilter, _dlo_v5_bore_center,
    )

    prior = BoreFitPrior('bore_0', (.35, .2, .8), measure_thickness=True)
    temporal = RoutingStereoTemporalFilter((prior,), markerless_fixture_consensus=True)
    temporal.bore_locks = {}
    temporal.bore_samples = {}
    from collections import Counter

    temporal.bore_conflicts = Counter()
    xyz = np.array([.35, .2, .8])
    positions = [xyz + [0, delta, 0] for delta in (0., .002, -.002, .001, -.001)]
    for index, value in enumerate(positions):
        observed = _dlo_v5_bore_center((value, .9, .05), prior)
        estimate = temporal._bore(observed)
        assert estimate.temporal_samples == (0 if index < 4 else 5)
    missing = temporal._bore(_dlo_v5_bore_center((None, 0., None), prior))
    assert missing.valid and missing.validation == 'occluded'
    np.testing.assert_allclose(missing.center_m, xyz)
    assert missing.axis_source == 'fixture_orientation_prior'
    assert missing.grid_cell is None and missing.axial_thickness_m is None
    inconsistent = _dlo_v5_bore_center((xyz + [.04, 0., 0.], .9, .0), prior)
    for _ in range(2):
        assert temporal._bore(inconsistent).valid
    assert not temporal._bore(inconsistent).valid


def test_v5_peg_axis_fit_preserves_bilateral_reprojection():
    import numpy as np

    from dh116.physics.routing_perception import _RectifiedPair, _dlo_v5_peg_from_pair

    pair = _RectifiedPair(_routing_stereo_calibration())
    measured = (np.array([.09, .045, .82]), np.array([.191, .047, .813]))
    points = [(None, 0., None), *((p, .90, .0) for p in measured)]
    peg = _dlo_v5_peg_from_pair(None, None, pair, None, None, landmarks=points)
    assert peg.valid
    np.testing.assert_allclose(peg.axis_xyz, [1., 0., 0.])
    np.testing.assert_allclose(peg.center_m, [.14, .046, .816], atol=.008)


def test_v5_tip_tracking_uses_one_measured_native_cadence():
    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    temporal = RoutingStereoTemporalFilter(())
    base = np.column_stack((np.zeros(6), np.linspace(.0, .12, 6), np.full(6, .8)))
    axis = np.array([0., 1., 0.])

    def frame(i, visible):
        points = base + [0., .002 * i, 0.]
        wire = RoutingWireEstimate(points, np.zeros(len(points), dtype=int), .12,
            points[-1] if visible else None, axis if visible else None,
            True, visible, .4, not visible, False, 'test', .4,
            tip_source='bilateral_learned_landmark', tip_confidence=.99,
            source='bilateral_markerless_native_epipolar_geometry')
        return RoutingStereoEstimate(wire, (), 'cal-test')

    for i in range(3):
        result = temporal.update(frame(i, True), timestamp_s=.2 * i, trial=1)
        np.testing.assert_allclose(result.wire.tip_m, frame(i, True).wire.tip_m)
    predicted = temporal.update(frame(3, False), timestamp_s=.6, trial=1).wire
    assert predicted.tip_valid and predicted.tip_source == 'predicted'
    assert not temporal.update(frame(4, False), timestamp_s=.8, trial=1).wire.tip_valid
    assert not temporal.update(frame(4, False), timestamp_s=.0, trial=2).wire.tip_valid



def test_v6_sparse_ridge_keeps_native_subpixel_center_and_workspace():
    import torch

    from dh116.physics.routing_perception import _dlo_v6_ridges

    height, width = 12, 16
    rows = torch.arange(height, dtype=torch.float32)[None, None, :, None] + .5
    center = 4.8
    logits = (5. - 3. * (rows - center).square()).expand(1, 2, height, width).clone()
    reliability = torch.full_like(logits, 5.)
    support = torch.ones((1, 2, height, width), dtype=torch.bool)
    support[..., :3] = False
    ridges = _dlo_v6_ridges(logits, reliability, support)
    assert ridges.shape == (1, 2, width, 2)
    torch.testing.assert_close(ridges[..., 3:, 0], torch.full((1, 2, width - 3), center), atol=1e-5, rtol=0.)
    assert not ridges[..., :3, 1].any()
    assert (ridges[..., 3:, 1] > .9).all()


def test_v6_tip_requires_bilateral_support_but_can_bridge_visible_ridge_gap():
    import numpy as np

    from dh116.physics.routing_perception import _dlo_v6_tip

    ridge_end = np.array([.40, .25, .55])
    candidate = np.array([.41, .49, .57])
    tangent = np.array([0., 1., 0.])
    result, source = _dlo_v6_tip((candidate, .97, .0), True, ridge_end, tangent, tangent)
    np.testing.assert_array_equal(result[0], candidate)
    np.testing.assert_array_equal(result[1], tangent)
    assert source == 'bilateral_supported_tip_landmark'

    assert _dlo_v6_tip((candidate, .97, .0), False, ridge_end, tangent, tangent)[0] is None
    assert _dlo_v6_tip((candidate, .55, .0), True, ridge_end, tangent, tangent)[0] is None
    wrong_end = candidate - [0., .45, 0.]
    assert _dlo_v6_tip((wrong_end, .97, .0), True, ridge_end, tangent, tangent)[0] is None


def test_v6_tip_is_not_rejected_as_occluded_silhouette_cap():
    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    t = RoutingStereoTemporalFilter(())
    points = np.array([[.40, .20, .55], [.40, .25, .55]])
    tip = np.array([.40, .49, .55])
    wire = RoutingWireEstimate(points, np.zeros(2, dtype=int), .05, tip, np.array([0., 1., 0.]),
        True, True, .30, True, False, 'observed', .30,
        tip_source='bilateral_supported_tip_landmark', tip_confidence=.99,
        source='bilateral_markerless_full_resolution')
    observed = t.update(RoutingStereoEstimate(wire, (), 'synthetic'), timestamp_s=0., trial=0).wire
    assert observed.tip_valid
    np.testing.assert_array_equal(observed.tip_m, tip)



def test_v6_native_refinement_resolves_known_disparity():
    import torch

    from dh116.physics.stereo_dlo_net import StereoDLOFixtureNet

    rng = torch.Generator().manual_seed(29)
    left = torch.randn((2, 1, 40, 48), generator=rng)
    right = left.roll(-8, dims=-1)
    descriptors = torch.stack((left, right), dim=1)
    coarse = torch.tensor([[[27., 20.]], [[22., 20.]]]).expand(2, 5, 2)[None].expand(2, 2, 5, 2)
    refined, support = StereoDLOFixtureNet._refine_epipolar(descriptors, coarse)
    disparity = refined[:, 0, :, 0] - refined[:, 1, :, 0]
    torch.testing.assert_close(disparity, torch.full_like(disparity, 8.), atol=.2, rtol=0.)
    torch.testing.assert_close(refined[:, 0, :, 1], refined[:, 1, :, 1])
    assert (support[..., 1] < .1).all()


def test_v6_static_fixture_fit_excludes_outlier_without_future_input():
    import numpy as np

    from dataclasses import replace

    from dh116.physics.routing_perception import (
        BoreFitPrior, RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
        _dlo_v5_bore_center,
    )

    p = BoreFitPrior('bore_0', (.35, .2, .8), measure_thickness=True)
    tracker = RoutingStereoTemporalFilter((p,))
    xyz = np.array([.35, .2, .8])
    blank = RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None,
                                False, False, 0., True, False, 'test', 0.)

    def update(frame, center):
        confidence = .98 if center is not None else 0.
        measured = _dlo_v5_bore_center((center, confidence, .1), p)
        measured = replace(measured, source='bilateral_markerless_v6_bore_center')
        return tracker.update(RoutingStereoEstimate(blank, (measured,), 'static'), timestamp_s=frame / 60.,
                              trial=0).bores[0]

    for frame, shift in enumerate((.080, -.002, .001, -.001, .002)):
        estimate = update(frame, xyz + [0, shift, 0])
        assert estimate.temporal_samples == 0
    locked = update(5, xyz)
    assert locked.temporal_samples == 5
    np.testing.assert_allclose(locked.center_m, xyz, atol=.002)
    assert locked.axial_thickness_m is None and locked.grid_cell is None
    assert update(6, None).validation == 'occluded'
    np.testing.assert_allclose(update(7, xyz + [0, .09, 0]).center_m, xyz, atol=.002)


def test_v6_masks_and_runtime_accept_uint8_without_changing_float():
    import numpy as np
    import torch

    from dh116.physics.routing_perception import RoutedStereoEstimator
    from dh116.physics.stereo_dlo_net import StereoDLOFixtureNet

    height, width = 56, 80
    k = [[75., 0., 40.], [0., 75., 28.], [0., 0., 1.]]
    left, right = np.eye(4), np.eye(4)
    right[0, 3] = .08
    calibration = StereoCalibration(k, k, left, right, width, height, .08)
    model = StereoDLOFixtureNet(version=6).eval()
    model.input_shape = (height, width)
    estimate = RoutedStereoEstimator(calibration, markerless_model=model)
    rng = torch.Generator().manual_seed(31)
    view = torch.randint(0, 256, size=(2, 3, height, width), generator=rng, dtype=torch.uint8)
    other = view.roll(-9, dims=-1)
    actual = estimate.estimate(view, other)
    expected = estimate.estimate(view.float().mul_(1. / 255.), other.float().mul_(1. / 255.))
    assert len(actual) == 2
    assert [lane.as_dict() for lane in actual] == [lane.as_dict() for lane in expected]



def test_v7_low_slope_uses_anchor_calibrated_disparity_without_overriding_steep_geometry():
    import numpy as np

    from dh116.physics.routing_perception import _dlo_v7_blend_disparity

    columns = np.array([42.5, 51.5, 60.5, 69.5, 78.5, 160.5, 169.5])
    slopes = np.array([.70, .40, .60, .03, .90, .0, .0])
    geometry = np.array([18., 18., 18., np.nan, 21., np.nan, np.nan])
    learned = np.array([17., 17., 17., 17., 30., 19., 19.])
    quality = np.array([.95, .95, .95, .95, .90, .95, 0.])
    texture = np.full_like(geometry, np.nan)
    result = _dlo_v7_blend_disparity(columns, slopes, geometry, learned, quality, texture, (8., 40.))
    np.testing.assert_allclose(result[:5], [18., 18., 18., 18., 21.], atol=.05)
    np.testing.assert_allclose(result[5], 19.)
    assert np.isnan(result[6])


def test_v7_near_horizontal_depth_requires_two_supported_eyes():
    import torch

    from dh116.physics.routing_perception import _dlo_v7_ridge_depth

    height, width = 12, 20
    disparity = torch.full((1, 2, height, width), 3.75)
    ridges = torch.empty((1, 2, width, 2))
    ridges[..., 0] = 6.5
    ridges[..., 1] = .99
    flow = _dlo_v7_ridge_depth(disparity, ridges, (2., 10.))
    torch.testing.assert_close(flow[0, 5:, 0], torch.full((width - 5,), 3.75))
    assert not flow[0, :4, 1].any()
    assert (flow[0, 5:, 1] >= .9).all()
    ridges[0, 1, :, 1] = 0.
    assert not _dlo_v7_ridge_depth(disparity, ridges, (2., 10.))[..., 1].any()



def test_v7_recovers_textureless_horizontal_wire_with_reciprocal_native_disparity():
    import numpy as np

    from dh116.physics.routing_perception import _RectifiedPair, _dlo_v6_wire

    h, w = 72, 120
    k = [[100., 0., 60.], [0., 100., 36.], [0., 0., 1.]]
    l, r = np.eye(4), np.eye(4)
    r[0, 3] = .08
    pair = _RectifiedPair(StereoCalibration(k, k, l, r, w, h, .08))
    ridges = np.zeros((2, w, 2))
    ridges[..., 0] = 35.5
    ridges[0, 23:100, 1] = .99
    ridges[1, 13:90, 1] = .99
    learned = np.column_stack((np.full(w, 10.), ridges[0, :, 1]))
    no_texture = np.full(w, -1.)
    no_tip = (None, 0., None)
    fit = _dlo_v6_wire(pair, (4., 18.), ridges, no_texture, h, no_tip,
                       np.zeros((2, 2)), False, np.zeros(2), learned=learned, source_version=7)
    assert fit.valid and len(fit.points_m) >= 20 and not fit.tip_valid
    np.testing.assert_allclose(fit.points_m[:, 2], .8, atol=.001)
    fit_without_depth = _dlo_v6_wire(pair, (4., 18.), ridges, no_texture, h, no_tip,
                                     np.zeros((2, 2)), False, np.zeros(2), source_version=6)
    assert not fit_without_depth.valid


def test_v7_foreground_match_refines_known_native_disparity():
    import torch

    from dh116.physics.stereo_dlo_net import StereoDLOFixtureNet

    values = torch.rand((2, 6, 40, 48), generator=torch.Generator().manual_seed(30))
    values[:, -1] = 0.
    values[:, -1, 19:22, 10:34] = 1.
    stereo = torch.stack((values, values.roll(-8, dims=-1)), dim=1)
    seeds = torch.tensor([[[27., 20.]], [[22., 20.]]]).expand(2, 5, 2)[None].expand(2, 2, 5, 2)
    confidence = torch.ones((2, 2, 5))
    model = StereoDLOFixtureNet(version=7)
    refined, support = model._refine_v7_epipolar(stereo, seeds, confidence)
    disparity = refined[:, 0, :, 0] - refined[:, 1, :, 0]
    torch.testing.assert_close(disparity, torch.full_like(disparity, 8.), atol=.20, rtol=0.)
    torch.testing.assert_close(refined[:, 0, :, 1], refined[:, 1, :, 1])
    assert (support[..., 1] < .1).all()


def test_v7_dense_disparity_requires_fused_stereo():
    import torch

    from dh116.physics.stereo_dlo_net import StereoDLOFixtureNet

    images = torch.randint(0, 256, (1, 2, 3, 48, 80), generator=torch.Generator().manual_seed(32),
                           dtype=torch.uint8)
    stereo = StereoDLOFixtureNet(version=7).eval()
    mono = StereoDLOFixtureNet(version=7, fuse_epipolar=False).eval()
    with torch.inference_mode():
        matching = stereo.forward_half(images)
        independent = mono.forward_half(images)
        other = images.clone()
        other[:, 1] = torch.roll(other[:, 1], 9, dims=-1)
        changed = mono.forward_half(other)
    assert matching["disparity"].shape == (1, 2, 48, 80)
    assert matching["disparity"].dtype == torch.float32
    assert matching["disparity"].isfinite().all()
    assert "disparity" not in independent
    torch.testing.assert_close(independent["wire"][:, 0], changed["wire"][:, 0], atol=0., rtol=0.)


def test_hd_import_reuse_requires_exact_capture_inventory(tmp_path):
    import json
    import pytest

    from scripts.train_stereo_dlo import _verified_reusable_split

    split = tmp_path / 'dataset' / 'train'
    split.mkdir(parents=True)
    capture = dict(frames=2, native_captures=[dict(seed=11, journal_sha256='first')])
    (split / 'rgb.npy').touch()
    (split.parent / 'manifest.json').write_text(json.dumps(
        {'splits': {'train': dict(capture, arrays={'rgb.npy': 'digest'})}}))
    folder, entry = _verified_reusable_split(tmp_path, 'train', capture)
    assert folder == split and entry['frames'] == 2
    changed = dict(capture, native_captures=[dict(seed=11, journal_sha256='different')])
    with pytest.raises(ValueError, match='current native capture inventory'):
        _verified_reusable_split(tmp_path, 'train', changed)


def test_hd_native_import_rejects_legacy_calibration_and_stale_digest():
    import numpy as np
    import pytest

    from dh116.physics.vision import StereoCalibration
    from scripts.train_stereo_dlo import _verify_native_camera

    focal = 686.3
    matrix = [[focal, 0., 640.], [0., focal, 360.], [0., 0., 1.]]
    left = np.eye(4)
    right = np.eye(4)
    right[0, 3] = .16
    calibration = StereoCalibration(matrix, matrix, left, right, 1280, 720, .16)
    raw = dict(calibration=calibration.to_dict(), calibration_sha256=calibration.sha256)
    assert _verify_native_camera(raw, (1280, 720), .16) == calibration.sha256
    with pytest.raises(ValueError, match='baseline'):
        _verify_native_camera(raw, (1280, 720), .08)
    with pytest.raises(ValueError, match='digest'):
        _verify_native_camera(dict(raw, calibration_sha256='0' * 64), (1280, 720), .16)


def test_v7_calibrated_translation_preserves_rectified_disparity_and_ignores_padding():
    import torch
    from scripts.train_stereo_dlo import _pair_translation

    rgb = torch.arange(2 * 2 * 3 * 6 * 8).reshape(2, 2, 3, 6, 8).float()
    wire = torch.zeros(2, 2, 6, 8)
    wire[:, :, 2, 2:5] = 1
    k = torch.eye(3).repeat(2, 2, 1, 1)
    k[:, :, 0, 2] = 4
    k[:, :, 1, 2] = 3
    xy = torch.tensor([[[[4.5, 2.5], [7.5, .5]], [[2.5, 2.5], [5.5, .5]]]]).repeat(2, 1, 1, 1)
    wire_xy = xy - .5
    pose = torch.eye(4).repeat(2, 2, 1, 1)
    tangent = torch.stack((wire, torch.zeros_like(wire)), dim=2)
    targets = dict(wire=wire, reliability=wire.clone(), tangent=tangent, k=k, landmark_xy=xy,
                   landmark_valid=torch.ones(xy.shape[:-1], dtype=torch.bool),
                   wire_geometry_xy=wire_xy, disparity=wire * 2.,
                   disparity_valid=wire.bool(), calibration_poses=pose)
    offset = torch.tensor([[1, -1], [-2, 2]])
    shifted_rgb, out = _pair_translation(rgb, targets, offset)

    torch.testing.assert_close(shifted_rgb[0, :, :, 1, 4], rgb[0, :, :, 2, 3])
    torch.testing.assert_close(shifted_rgb[0, :, :, 1, 0], rgb[0, :, :, 2, 0])
    assert not out['pixel_valid'][0, 0, 1, 0] and not out['pixel_valid'][0, 0, -1].any()
    assert not out['wire'][0, :, :, 0].any()
    assert not out['disparity_valid'][0, :, :, 0].any()
    torch.testing.assert_close(out['tangent'][0, :, :, 1, 4], tangent[0, :, :, 2, 3])
    torch.testing.assert_close(out['disparity'][out['disparity_valid']],
                               torch.full_like(out['disparity'][out['disparity_valid']], 2.))
    torch.testing.assert_close(out['landmark_xy'], xy + offset[:, None, None])
    torch.testing.assert_close(out['wire_geometry_xy'], wire_xy + offset[:, None, None])
    new_k = k.clone()
    new_k[:, :, :2, 2] += offset[:, None]
    torch.testing.assert_close(out['k'], new_k)
    torch.testing.assert_close(out['calibration_poses'], pose)
    assert not out['landmark_valid'][0, :, 1].any()
    assert out['landmark_valid'][0, :, 0].all()
    assert out['landmark_map_valid'].shape == (2, 1, 3, 4)
    assert not out['landmark_map_valid'][0, 0, :, 0].any()


def test_v7_temporal_fixture_requires_certified_inliers_and_revises_early_cluster():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingBoreEstimate, RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    tracker = RoutingStereoTemporalFilter(())
    xyz = np.array([.35, .20, .80])
    wire = RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None,
                               False, False, 0., False, False, 'empty', 0.,
                               source='bilateral_markerless_full_resolution_v7')
    bore = RoutingBoreEstimate('bore_0', xyz, np.array([0., 1., 0.]), xyz, valid=True,
                               confidence=.95, reprojection_rms_px=.20,
                               source='bilateral_markerless_v7_bore_center')

    def update(frame, shift=0., confidence=.95, error=.20, valid=True, trial=0):
        center = xyz + [0., shift, 0.]
        measured = replace(bore, center_m=center, entry_m=center, valid=valid,
                           confidence=confidence, reprojection_rms_px=error)
        result = tracker.update(RoutingStereoEstimate(wire, (measured,), 'calibrated'),
                                timestamp_s=frame / 60., trial=trial)
        return result.bores[0]

    assert not update(0, confidence=.42).valid
    assert not update(1, error=4.).valid
    assert not update(2, .080).valid
    provisional = update(3, .079)
    assert provisional.valid and provisional.validation == 'provisional' and provisional.temporal_samples == 2
    # Two later inliers do not retroactively change the first provisional result.
    for frame, offset in enumerate((-.001, .003, -.002, .000, .001, .000), 4):
        locked = update(frame, offset)
    assert locked.valid and locked.validation == 'locked' and locked.temporal_samples == 6
    np.testing.assert_allclose(locked.center_m, xyz, atol=.002)
    np.testing.assert_allclose(provisional.center_m, xyz + [0., .0795, 0.], atol=.002)
    assert locked.grid_cell is None and locked.axial_thickness_m is None
    assert update(10, valid=False).validation == 'occluded'
    assert not update(0, trial=1).valid


def test_v7_temporal_tip_attenuates_sparse_ray_outlier_but_passes_supported_motion():
    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    tracker = RoutingStereoTemporalFilter(())

    def update(t, depth, ridge_depth):
        points = np.array([[ridge_depth, .42, .55], [ridge_depth, .46, .55], [ridge_depth, .49, .55]])
        tip = np.array([depth, .49, .55])
        wire = RoutingWireEstimate(points, np.zeros(3, dtype=int), .07, tip, np.array([0., 1., 0.]),
                                   True, True, .92, False, False, 'observed', .8,
                                   tip_source='bilateral_supported_tip_landmark', tip_confidence=.98,
                                   source='bilateral_markerless_full_resolution_v7')
        obs = RoutingStereoEstimate(wire, (), 'calibrated', view_depth_axis_xyz=np.array([1., 0., 0.]))
        return tracker.update(obs, timestamp_s=t, trial=0).wire

    np.testing.assert_allclose(update(0., .40, .40).tip_m, [.40, .49, .55])
    outlier = update(.30, .457, .40)
    assert outlier.tip_valid and outlier.tip_source == 'measured_depth_damped'
    assert .40 <= outlier.tip_m[0] < .420
    moved = update(.45, .485, .485)
    np.testing.assert_allclose(moved.tip_m, [.485, .49, .55])


def test_v7_peg_lock_ignores_uncertified_endpoints_and_survives_occlusion():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingPegEstimate, RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    tracker = RoutingStereoTemporalFilter(())
    endpoints = np.array([[.33, .21, .64], [.43, .21, .64]])
    wire = RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None,
                               False, False, 0., True, False, 'empty', 0.,
                               source='bilateral_markerless_full_resolution_v7')
    peg = RoutingPegEstimate(endpoints, np.array([1., 0., 0.]), True,
                             reason='observed_markerless_v7', confidence=.95, epipolar_error_px=.4)

    def update(frame, measured):
        obs = RoutingStereoEstimate(wire, (), 'calibrated', peg=measured)
        return tracker.update(obs, timestamp_s=frame / 60., trial=0).peg

    assert not update(0, replace(peg, epipolar_error_px=None)).valid
    assert not update(1, peg).valid
    provisional = update(2, peg)
    assert provisional.reason == 'provisional_markerless_v7' and provisional.temporal_samples == 2
    for frame in range(3, 6):
        locked = update(frame, peg)
    assert locked.reason == 'locked_markerless_v7' and locked.temporal_samples == 5
    hidden = update(6, RoutingPegEstimate(reason='endpoints_not_visible'))
    assert hidden.valid and hidden.reason == 'locked_markerless_v7'
    np.testing.assert_array_equal(hidden.endpoints_m, locked.endpoints_m)



def test_v7_native_estimator_decodes_batched_rgb_for_both_model_modes(tmp_path):
    import numpy as np
    import torch

    from dh116.physics.routing_perception import RoutedStereoEstimator, load_stereo_dlo
    from dh116.physics.stereo_dlo_net import DLO_CHECKPOINT_SCHEMA_V7, StereoDLOFixtureNet

    width, height = 80, 48
    k = [[75., 0., 40.], [0., 75., 24.], [0., 0., 1.]]
    left, right = np.eye(4), np.eye(4)
    right[0, 3] = .08
    cal = StereoCalibration(k, k, left, right, width, height, .08)
    rgb = torch.randint(0, 256, (2, 3, height, width), generator=torch.Generator().manual_seed(32),
                        dtype=torch.uint8)
    for fused in (False, True):
        model = StereoDLOFixtureNet(version=7, fuse_epipolar=fused).eval()
        checkpoint = tmp_path / f'stereo-{fused}.pt'
        torch.save(dict(model=model.state_dict(), schema=DLO_CHECKPOINT_SCHEMA_V7,
                        fuse_epipolar=fused, input_shape=(height, width)), checkpoint)
        model = load_stereo_dlo(checkpoint)
        estimator = RoutedStereoEstimator(cal, far_m=1.8, markerless_model=model)
        observations = estimator.estimate(rgb, rgb.roll(-9, dims=-1))
        assert len(observations) == 2
        for observation in observations:
            assert observation.wire.source == 'bilateral_markerless_full_resolution_v7'
            assert observation.bores[0].source == 'bilateral_markerless_v7_bore_center'
            np.testing.assert_array_equal(observation.view_origin_xyz, [0., 0., 0.])


def test_v7_mature_bore_lock_ignores_one_outlier_and_suspends_after_coherent_conflict():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingBoreEstimate, RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    xyz = np.array([.35, .20, .80])
    tracker = RoutingStereoTemporalFilter(())
    wire = RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None,
                               False, False, 0., True, False, 'empty', 0.,
                               source='bilateral_markerless_full_resolution_v7')
    bore = RoutingBoreEstimate('bore_0', xyz, valid=True, confidence=.95, reprojection_rms_px=.2,
                               source='bilateral_markerless_v7_bore_center')

    def update(frame, offset=0., depth=0.):
        measured = replace(bore, center_m=xyz + [depth, offset, 0.])
        obs = RoutingStereoEstimate(wire, (measured,), 'calibrated', view_depth_axis_xyz=np.array([1., 0., 0.]))
        return tracker.update(obs, timestamp_s=frame / 60., trial=0).bores[0]

    for frame in range(30):
        locked = update(frame)
    assert locked.valid and locked.validation == 'locked'
    assert update(30, .080).valid
    assert update(31, -.070).valid
    assert update(32, .080).valid
    assert update(33, .082).valid
    conflict = update(34, .079)
    assert not conflict.valid and conflict.validation == 'conflict_fallback'
    np.testing.assert_array_equal(conflict.center_m, locked.center_m)
    assert update(35).valid
    for frame in range(36, 42):
        retained = update(frame, depth=.055)
        assert retained.valid and retained.validation == 'conflict'
        np.testing.assert_array_equal(retained.center_m, locked.center_m)



def test_v7_sparse_grid_sampler_matches_calibrated_pixel_gather():
    import torch

    from dh116.physics.stereo_dlo_net import _sample_native

    rng = torch.Generator().manual_seed(35)
    views = torch.randn((2, 2, 5, 60, 80), generator=rng)
    pixels = torch.rand((2, 2, 5, 9, 25, 2), generator=rng).mul_(84.).sub_(2.)
    expected = _sample_native(views, pixels)
    actual = _sample_native(views, pixels, use_grid=True)
    torch.testing.assert_close(actual, expected, atol=5.e-5, rtol=1.e-5)



def test_v8_hd_inference_keeps_native_raster_and_sparse_landmark_contract():
    import torch

    from dh116.physics.stereo_dlo_net import DLO_V8_INPUT_SHAPE, StereoDLOFixtureNet

    height, width = DLO_V8_INPUT_SHAPE
    rgb = torch.zeros(1, 2, 3, height, width, dtype=torch.uint8)
    model = StereoDLOFixtureNet(version=8, fuse_epipolar=False).eval()
    with torch.no_grad():
        pred = model.forward_half(rgb)
        xy, support = model.refine_landmarks(pred, pred['landmark_xy'], return_support=True)
        tip = model.native_tip_support(pred, xy)
    assert pred['wire'].shape == (1, 2, 720, 1280)
    assert pred['native_landmarks'].shape == (1, 2, 5, height, width)
    assert pred['landmarks'].shape == (1, 2, 5, height // 2, width // 2)
    assert xy.shape == (1, 2, 5, 2)
    assert support.shape == (1, 5, 3)
    assert torch.isfinite(tip).all()
    assert 'disparity' not in pred


def test_v8_residual_matching_recovers_wide_fractional_prior_in_both_eyes():
    import torch

    from dh116.physics.stereo_dlo_net import _WideResidualFusion

    fusion = _WideResidualFusion(4).eval()
    with torch.no_grad():
        fusion.embed.weight.copy_(torch.eye(4)[:, :, None, None])
        pair = torch.zeros((1, 2, 4, 2, 96))
        pair[0, 0, 0, :, 65] = 1.
        pair[0, 1, 0, :, 41] = 1.
        prior = torch.full((1, 2, 1, 2, 96), 21.5)
        _, disparity = fusion(pair, prior)
    torch.testing.assert_close(disparity[0, 0, 0, :, 65], torch.full((2,), 24.), atol=.2, rtol=0.)
    torch.testing.assert_close(disparity[0, 1, 0, :, 41], torch.full((2,), 24.), atol=.2, rtol=0.)
    # A left-edge ray cannot correspond to a pixel outside the right image.
    assert (disparity[0, 0, 0, :, 0] == 0.).all()


def test_v81_native_outputs_keep_v8_dense_and_sparse_contracts():
    from dh116.physics.stereo_dlo_net import DLO_V8_INPUT_SHAPE, StereoDLOFixtureNet

    model = StereoDLOFixtureNet(version=9).eval()
    assert model.input_shape == DLO_V8_INPUT_SHAPE
    # A bounded crop exercises the same fully convolutional route as native HD.
    pair = torch.randint(0, 256, (1, 2, 3, 48, 96), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(92))
    with torch.inference_mode():
        pred = model.forward_half(pair)
        refined, support = model.refine_landmarks(pred, pred['landmark_xy'], return_support=True)
        assert torch.isfinite(model.native_tip_support(pred, refined)).all()
    assert pred['wire'].shape == (1, 2, 48, 96)
    assert pred['disparity'].shape == pred['wire'].shape
    assert pred['landmarks'].shape == (1, 2, 5, 24, 48)
    assert pred['native_landmarks'].shape == (1, 2, 5, 48, 96)
    assert refined.shape == (1, 2, 5, 2)
    assert support.shape == (1, 5, 3)
    assert torch.isfinite(support).all()
    assert torch.isfinite(pred['disparity']).all()


def test_v81_landmark_refinement_recovers_eight_pixel_disparity_error():
    from dh116.physics.stereo_dlo_net import StereoDLOFixtureNet

    model = StereoDLOFixtureNet(version=9).eval()
    left = torch.randn(5, 24, 128, generator=torch.Generator().manual_seed(38))
    right = torch.roll(left, shifts=-32, dims=-1)
    views = torch.cat((torch.stack((left, right))[None], torch.ones(1, 2, 1, 24, 128)), dim=2)
    xy = torch.tensor([[[[76.5, 12.5]], [[52.5, 12.5]]]]).expand(1, 2, 5, 2)
    pred = dict(native_landmarks=torch.zeros(1, 2, 5, 24, 128), native_features=views)
    with torch.inference_mode():
        refined, support = model.refine_landmarks(pred, xy, return_support=True)
    # The two rays initially miss by eight full-resolution pixels. Their shared
    # calibrated row should stay fixed while the disparity correction recovers.
    disparity = refined[:, 0, :, 0] - refined[:, 1, :, 0]
    torch.testing.assert_close(disparity, torch.full((1, 5), 32.), atol=.3, rtol=0.)
    torch.testing.assert_close(refined[..., 1], xy[..., 1])
    assert (support[..., 0] > .95).all()


def test_v81_hard_appearance_sampling_covers_each_training_frame():
    import numpy as np
    from scripts.train_stereo_dlo import balanced_appearance_order

    profiles = np.repeat(np.arange(4), [9, 8, 7, 9])
    rng = np.random.default_rng(88)
    order = balanced_appearance_order(profiles, rng, multipliers=(1., 1.20, 1., 1.25))
    np.testing.assert_array_equal(np.unique(order), np.arange(len(profiles)))
    np.testing.assert_array_equal(np.bincount(profiles[order]), [9, 11, 9, 12])


def _belief_wire(points, tip, *, fragments=None):
    import numpy as np
    from dh116.physics.routing_perception import RoutingWireEstimate

    points = np.asarray(points, dtype=float)
    ids = np.zeros(len(points), dtype=int) if fragments is None else np.asarray(fragments, dtype=int)
    edges = np.diff(points, axis=0)
    visible = np.linalg.norm(edges[np.diff(ids) == 0], axis=1).sum()
    return RoutingWireEstimate(
        points, ids, float(visible), None if tip is None else np.asarray(tip, dtype=float),
        None if tip is None else np.array([0., 1., 0.]), bool(len(points)), tip is not None, .95,
        fragments is not None, False, 'observed', .95, tip_confidence=.95,
    )


def test_r75_left_anchored_belief_recovers_the_hanging_distal_from_fresh_stereo():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = BandedRoutingWire(1., 81, [1.45, .05, 1.35])
    horizontal = np.column_stack((np.full(81, .50), np.linspace(-.45, .55, 81), np.full(81, .65)))
    tracker.update(_belief_wire(horizontal, horizontal[-1]), tick=0, grasps={})
    idx = 36
    anchor = horizontal[idx]
    pitch = np.linspace(0., .79, 44)
    increments = .0125*np.column_stack((np.zeros(44), np.cos(pitch), -np.sin(pitch)))
    hanging = anchor + np.cumsum(increments, axis=0)
    points = np.vstack((horizontal[idx-8:idx-2], hanging[1:]))
    labels = np.r_[np.zeros(6), np.ones(len(points)-6)]
    observed = _belief_wire(points, hanging[-1], fragments=labels)
    fit = tracker.update(observed, tick=1, grasps={'left':anchor},
                         hanging_station_m=.45,hanging_forward=np.array([0.,1.,0.]))
    np.testing.assert_allclose(fit.nodes_m[idx], anchor, atol=.001)
    assert np.linalg.norm(fit.nodes_m[-1] - hanging[-1]) <= .015
    assert np.mean(np.linalg.norm(fit.nodes_m[idx+1:] - hanging, axis=1)) <= .015
    assert fit.tip_accepted


def test_r75_terminal_material_axis_rejects_a_hanging_proximal_fragment():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = BandedRoutingWire(1.,81,[1.45,.05,1.35])
    anchor = np.array([.60,-.05,.76])
    axis = np.array([0.,1.,0.])
    horizontal = anchor + np.linspace(-.5,.5,81)[:,None]*axis
    tracker.update(_belief_wire(horizontal,horizontal[-1]),tick=0,grasps={})
    proximal = np.linspace(anchor + [0.,-.02,-.01], anchor + [0.,-.31,-.36], 40)
    tracker.update(_belief_wire(proximal[::-1],None),tick=1,grasps={'left':anchor},
                   hanging_station_m=.50,hanging_forward=axis)
    assert tracker.tip_gate is None
    np.testing.assert_allclose(tracker.state.nodes_m[40],anchor,atol=.001)


def test_routing_belief_filter_is_causal_and_keeps_occluded_material():
    import numpy as np
    import pytest
    from dh116.physics.routing_perception import RoutingWireBeliefFilter, RoutingWireBeliefStep

    nodes = np.stack((np.zeros(81), np.linspace(-.5, .5, 81), np.full(81, .34)), axis=-1)
    shifts = [.00065, .00075]
    calls = []

    def predict(previous, step):
        calls.append((previous.tick, step.tick))
        coords = previous.nodes_m + [step.action_24d[0], 0., 0.]
        return coords, np.full(81, .001)

    tracker = RoutingWireBeliefFilter(predict, wire_length_m=1.)
    assert tracker.update(_belief_wire(nodes, nodes[-1]), tick=0).tip_accepted
    actions = [RoutingWireBeliefStep(i, np.r_[dx, np.zeros(23)], {}) for i, dx in enumerate(shifts, 1)]
    actual = nodes + [sum(shifts), 0., 0.]
    fragments = np.r_[actual[:21], actual[60:]]
    ids = np.repeat([0, 1], [21, 21])
    with pytest.raises(ValueError, match='consecutive'):
        tracker.update(_belief_wire(fragments, actual[-1]), tick=2, transitions=actions[1:])
    estimate = tracker.update(_belief_wire(fragments, actual[-1]), tick=2, transitions=actions)
    assert calls == [(0, 1), (1, 2)]
    assert not estimate.observed_mask[21:60].any()
    assert estimate.observed_mask[:21].all() and estimate.observed_mask[60:].all()
    np.testing.assert_allclose(estimate.nodes_m, actual, atol=.0002)
    assert estimate.sigma_m[40] > estimate.sigma_m[0]


def test_routing_belief_rejects_foreground_tip_without_losing_visible_updates():
    import numpy as np
    from dh116.physics.routing_perception import RoutingWireBeliefFilter, RoutingWireBeliefStep

    nodes = np.stack((np.zeros(81), np.linspace(-.5, .5, 81), np.full(81, .34)), axis=-1)
    tracker = RoutingWireBeliefFilter(lambda frame, step: (frame.nodes_m, np.full(81, .001)), 1.)
    tracker.update(_belief_wire(nodes, nodes[-1]), tick=0)
    preserved = nodes[60:] + [0., 0., .004]
    spurious = nodes[-1] + [-.070, 0., 0.]
    updated = tracker.update(
        _belief_wire(preserved, spurious), tick=1, transitions=[RoutingWireBeliefStep(1, np.zeros(24), {})],
    )
    assert not updated.tip_accepted and updated.rejected_observations >= 1
    assert updated.observed_mask[65]
    assert 0. < updated.nodes_m[65, 2] - nodes[65, 2] <= .004
    assert np.linalg.norm(updated.nodes_m[-1] - nodes[-1]) < .010


def test_v81_peg_peaks_prefer_an_axis_consistent_bilateral_alternative():
    import torch
    from dh116.physics.routing_perception import _dlo_joint_epipolar_landmark_peaks

    scores = torch.full((1, 2, 5, 32, 80), -8.)
    scores[0, 0, 1, 10, 26] = 8.
    scores[0, 1, 1, 10, 16] = 8.
    scores[0, 0, 2, 11, 40] = 5.
    scores[0, 1, 2, 11, 30] = 5.
    scores[0, 0, 2, 24, 67] = 9.
    scores[0, 1, 2, 24, 57] = 9.
    geometry = (torch.tensor([100., 100., 20., 16., 20., 10.]), torch.eye(3), torch.tensor([1., 0., 0.]))
    xy, confidence = _dlo_joint_epipolar_landmark_peaks(
        scores, None, (6, 15), suppress=True, peg_geometry=geometry,
    )
    torch.testing.assert_close(xy[0, :, 2, 0], torch.tensor([40.5, 30.5]))
    assert (confidence[0, :, 2] > .9).all()


def test_v81_fixture_lock_revises_late_depth_evidence_and_ignores_occlusion():
    from dataclasses import replace
    import numpy as np
    from dh116.physics.routing_perception import (
        RoutingBoreEstimate, RoutingStereoEstimate, RoutingStereoTemporalFilter, RoutingWireEstimate,
    )

    tracker = RoutingStereoTemporalFilter(())
    position = np.array([.35, .20, .80])
    wire = RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None,
                               False, False, 0., False, False, 'empty', 0.,
                               source='bilateral_markerless_hd_wide_v81')
    bore = RoutingBoreEstimate('bore_0', position, np.array([0., 1., 0.]), position,
                               valid=True, confidence=.96, reprojection_rms_px=.25,
                               stereo_support=.9, source='bilateral_markerless_v9_bore_center')

    def update(tick, depth_bias, support=.9):
        candidate = replace(bore, center_m=position + [0., 0., depth_bias], stereo_support=support)
        obs = RoutingStereoEstimate(wire, (candidate,), 'cal', view_depth_axis_xyz=np.array([0., 0., 1.]))
        return tracker.update(obs, timestamp_s=tick / 60., trial=0).bores[0]

    for index in range(32):
        old = update(index, .017)
    assert old.valid
    np.testing.assert_allclose(old.center_m, position + [0., 0., .017], atol=.001)
    for index in range(32, 47):
        current = update(index, .001 * (index % 3 - 1))
    assert current.valid
    np.testing.assert_allclose(current.center_m, position, atol=.002)
    for index in range(47, 55):
        hidden = update(index, -.040, support=.0)
    assert hidden.valid
    np.testing.assert_allclose(hidden.center_m, position, atol=.002)
    np.testing.assert_allclose(old.center_m, position + [0., 0., .017], atol=.001)


def test_cosserat_belief_predictor_uses_h1_actions_and_rejects_rod_labels():
    import numpy as np
    import pytest
    import torch
    from dh116.physics.routing_perception import CosseratBeliefPredictor, RoutingWireBelief, RoutingWireBeliefStep

    class PoseProbe(torch.nn.Module):
        architecture = 'v2'
        action_chunk = True

        def forward(self, state, action):
            assert action.shape == (1, 1, 24)
            assert action[0, 0, 12] == .25
            assert not state['per_finger_n'][0, 0].any()
            assert not state['contact_normal'].any()
            shape = state['nodes_xyz']
            return {
                'positions': (shape + .005)[:, None, None].expand(1, 2, 1, 81, 3),
                'position_std': torch.full((1, 1, 81, 3), .002),
            }

    stations = np.linspace(0., 1., 81)
    nodes = np.stack((np.zeros_like(stations), stations, np.zeros_like(stations)), axis=-1)
    previous = RoutingWireBelief(0, nodes, np.zeros_like(nodes), np.full(81, .005),
                                 np.ones(81, dtype=bool), False, 0)
    predictor = CosseratBeliefPredictor(PoseProbe(), stations)
    proprio = {k: np.zeros(shape) for k, shape in predictor._required.items() if k != 'contact_normal'}
    proprio['per_finger_n'][:] = 1.
    proprio['per_finger_n_mask'] = np.broadcast_to(np.array([[False], [True]]), (2, 5))
    action = np.r_[np.zeros(12), .25, np.zeros(11)]
    with pytest.raises(ValueError, match='exogenous'):
        predictor(previous, RoutingWireBeliefStep(1, action, dict(proprio, nodes_xyz=nodes)))
    estimated, sigma = predictor(previous, RoutingWireBeliefStep(1, action, proprio))
    np.testing.assert_allclose(estimated, nodes + .005, atol=1.e-7)
    np.testing.assert_allclose(sigma, .002, atol=1.e-8)



def test_r36_telemetry_reads_causal_actions_without_wire_labels(tmp_path):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from scripts.train_stereo_dlo import _read_r36_lane_zero_trace, _r36_telemetry_transition

    n = 4
    angles = np.array([0., .01, .03, -.09])
    rotation = Rotation.from_rotvec(np.stack((angles, np.zeros(n), np.zeros(n)), 1)).as_quat()
    wrist = np.zeros((n, 2, 7), np.float32)
    wrist[..., 3:] = rotation[:, None, [3, 0, 1, 2]]
    wrist[:, :, 0] = np.arange(n)[:, None] * .01
    actions = np.repeat((np.arange(n) / 10.)[:, None], 24, axis=1)
    pads = np.zeros((n, 6, 7))
    pads[..., 3] = 1
    loads = np.repeat(np.arange(1., 9.)[None], n, axis=0)
    path = tmp_path / 'trajectory_lane0.npz'
    np.savez(
        path, time_s=np.arange(n) / 60., wrist_poses_wxyz=wrist, applied_action_24d=actions,
        # The label members would raise ValueError if inadvertently accessed with allow_pickle=False.
        wire_nodes_m=np.array([object()], dtype=object),
        pickup_sdk_start_vel_m_s=np.array([object()], dtype=object),
        right_pad_sites_m=np.zeros((n, 3, 3)),
        right_mesh_names=['right.' + link for link in
                          ('finger14_link', 'finger23_link', 'finger33_link', 'finger43_link', 'finger53_link', 'base_link')],
        right_mesh_poses_wxyz=pads, measured_loads_n=loads,
        measured_load_fields=['left_total_n', 'right_thumb_n', 'right_index_n', 'right_other_n',
                              'bore_0_n', 'table_n', 'left_palm_n', 'left_loaded_digits'],
        right_active_joint_measured_rad=np.zeros((n, 6)), left_active_joint_measured_rad=np.zeros((n, 6)),
    )
    archive = _read_r36_lane_zero_trace(path)
    action, proprio = _r36_telemetry_transition(archive, 1)
    np.testing.assert_array_equal(action, actions[1])
    np.testing.assert_allclose(proprio['wrist_pos'][:, 0], [.01, .01])
    np.testing.assert_allclose(proprio['wrist_angular_vel'], [[.6, 0., 0.]] * 2, atol=1.e-6)
    np.testing.assert_array_equal(proprio['per_finger_n'], [[0., 0., 0., 0., 0.], [2., 3., 0., 0., 0.]])
    np.testing.assert_array_equal(proprio['palm_n'], [7., 0.])
    np.testing.assert_array_equal(proprio['pad_poses'][0, :5], np.zeros((5, 7)))
    archive['wrist'][2:] = 999.
    archive['applied_action_24d'][2:] = 999.
    later_action, later_proprio = _r36_telemetry_transition(archive, 1)
    np.testing.assert_array_equal(later_action, action)
    for name in proprio:
        np.testing.assert_array_equal(later_proprio[name], proprio[name])
    with pytest.raises(IndexError):
        _r36_telemetry_transition(archive, n - 1)


def test_r36_replay_conditions_gapped_forecasts_on_prior_image(monkeypatch):
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingPegEstimate, RoutingStereoEstimate, RoutingWireBeliefStep, RoutingWireEstimate,
    )
    from scripts import train_stereo_dlo

    class Predictor:
        material_s = np.linspace(0., 1., 81)

        def __init__(self):
            self.inputs = []

        def __call__(self, prior, step):
            self.inputs.append((step.tick, step.action_24d[0], step.proprio['fixtures'][1, 0]))
            return prior.nodes_m.copy(), np.full(81, .002)

    def exogenous(archive, tick):
        return np.full(24, tick / 100.), {}

    monkeypatch.setattr(train_stereo_dlo, '_r36_telemetry_transition', exogenous)
    y = np.linspace(-.4, .4, 81)
    points = np.stack((np.full_like(y, .4), y, np.full_like(y, .3)), axis=1)
    wire = RoutingWireEstimate(points, np.zeros(81, dtype=int), .8, None, None,
                               True, False, 1., False, False, 'visible', 1.)
    peg = RoutingPegEstimate(np.array([[.4, .1, .5], [.5, .1, .5]]), np.array([1., 0., 0.]), True)
    seen = RoutingStereoEstimate(wire, (), 'test', peg)
    shifted = replace(seen, peg=replace(peg, endpoints_m=peg.endpoints_m + [.03, 0., 0.]))
    predictor = Predictor()
    replay = train_stereo_dlo._R36BeliefReplay(predictor, np.zeros(5), {('orange', 1): {}}, RoutingWireBeliefStep)
    assert replay.update('orange', 1, 10, seen) is not None
    assert replay.update('orange', 2, 10, seen) is None
    assert replay.update('orange', 1, 13, shifted) is not None
    np.testing.assert_allclose(predictor.inputs, [[11, .10, .45], [12, .11, .45], [13, .12, .45]])
    replay.update('orange', 1, 14, shifted)
    np.testing.assert_allclose(predictor.inputs[-1], [14, .13, .48])


def test_v81_estimator_uses_calibrated_intrinsics_for_peg_search():
    import numpy as np
    import torch

    from dh116.physics.routing_perception import RoutedStereoEstimator
    from dh116.physics.stereo_dlo_net import DLO_V8_INPUT_SHAPE, StereoDLOFixtureNet
    from dh116.physics.vision import StereoCalibration

    height, width = DLO_V8_INPUT_SHAPE
    matrix = np.array([[686., 0., width / 2.], [0., 686., height / 2.], [0., 0., 1.]])
    left, right = np.eye(4), np.eye(4)
    right[0, 3] = .16
    calibration = StereoCalibration(matrix, matrix, left, right, width, height, .16)
    model = StereoDLOFixtureNet(version=9, fuse_epipolar=True).eval()
    estimator = RoutedStereoEstimator(calibration, markerless_model=model, observe_compact_peg=True)
    rgb = torch.zeros(1, 3, height, width, dtype=torch.uint8)
    result, = estimator.estimate(rgb, rgb)
    assert result.calibration_sha256 == calibration.sha256
    assert result.wire.source == 'bilateral_markerless_hd_wide_v81'
    paired = torch.stack((rgb, rgb), dim=1)
    packed_result, = estimator.estimate(paired[:, 0], paired[:, 1])
    assert packed_result.as_dict() == result.as_dict()
    intrinsics, _, _ = estimator._v81_peg_geometry
    torch.testing.assert_close(intrinsics, torch.tensor([343., 343., 320., 180., 320., 54.88]))


def test_r36_belief_recovers_from_persistent_forecast_bias_between_sparse_images():
    import numpy as np

    from dh116.physics.routing_perception import RoutingWireBeliefFilter, RoutingWireBeliefStep

    nodes = np.stack((np.full(81, .50), np.linspace(-.5, .5, 81), np.full(81, .35)), axis=-1)
    commands = np.zeros(24)

    def biased_model(prior, _step):
        return prior.nodes_m + prior.velocities_m_s / 60. + [0., 0., .003], np.full(81, .001)

    tracker = RoutingWireBeliefFilter(biased_model, 1.)
    tracker.update(_belief_wire(nodes, nodes[-1]), tick=0)
    visible = _belief_wire(nodes, nodes[-1])
    for tick in range(20, 161, 20):
        steps = tuple(RoutingWireBeliefStep(i, commands, {}) for i in range(tick - 19, tick + 1))
        posterior = tracker.update(visible, tick=tick, transitions=steps)
    assert posterior.observed_mask.mean() >= .90
    assert np.linalg.norm(posterior.nodes_m - nodes, axis=-1).max() < .016
    assert posterior.tip_accepted


def test_r36_belief_reassociates_repeated_visual_span_after_large_drift():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import RoutingWireBeliefFilter, RoutingWireBeliefStep

    nodes = np.stack((np.full(81, .50), np.linspace(-.5, .5, 81), np.full(81, .35)), axis=-1)
    tracker = RoutingWireBeliefFilter(lambda prior, step: (prior.nodes_m, np.full(81, .003)), 1.)
    good = _belief_wire(nodes, nodes[-1])
    initial = tracker.update(good, tick=0)
    tracker.belief = replace(initial, nodes_m=initial.nodes_m + [.20, 0., 0.], sigma_m=np.full(81, .05))
    posterior = tracker.update(good, tick=1, transitions=(RoutingWireBeliefStep(1, np.zeros(24), {}),))
    assert posterior.tip_accepted
    assert posterior.observed_mask.mean() > .95
    assert np.linalg.norm(posterior.nodes_m - nodes, axis=1).mean() < .10



def test_online_routing_wire_reconstructs_causal_stations_and_uses_only_measured_grasps():
    from dataclasses import replace

    import numpy as np
    import pytest
    from dh116.physics.routing_perception import RoutingControlWire, RoutingWireEstimate

    y = np.linspace(.05, .50, 28)
    points = np.column_stack((np.full_like(y, .49), y, np.full_like(y, .305)))
    obs = RoutingWireEstimate(points, np.zeros(len(y), dtype=int), .45, points[-1],
                              np.array([0., 1., 0.]), True, True, .94, True, False, 'ok', .8)
    fit = RoutingControlWire(1., 81)
    a = fit.update(obs, tick=0, grasps={})
    assert a.nodes_m.shape == (81, 3)
    assert not a.observed_mask.all()
    np.testing.assert_allclose(a.tip_m, points[-1], atol=.001)
    hidden = replace(obs, valid=False, tip_valid=False, points_m=np.empty((0, 3)), segment_ids=np.empty(0))
    grasp = a.nodes_m[35]
    b = fit.update(hidden, tick=1, grasps={'left': grasp})
    c = fit.update(hidden, tick=2, grasps={'left': grasp+[.004, 0., 0.]})
    assert c.nodes_m[35, 0] > b.nodes_m[35, 0]+.001
    assert not c.observed_mask.any()
    with pytest.raises(ValueError, match='increasing'):
        fit.update(obs, tick=2, grasps={})
    assert fit.update(hidden, tick=50, grasps={}) is None


def test_stereo_tabletop_pickup_uses_calibrated_plane_to_remove_depth_bias():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import stereo_tabletop_pickup

    camera = np.array([1.2, -.45, 1.18])
    height = .305
    plane_points = np.column_stack((np.full(81, .59), np.linspace(-.5, .5, 81), np.full(81, height)))
    depth_biased = camera + 1.014 * (plane_points - camera)
    observation = _belief_wire(depth_biased, depth_biased[-1])
    probes = stereo_tabletop_pickup(observation, camera, height)
    np.testing.assert_allclose(probes, [[.59, .1375, height], [.59, -.0625, height]], atol=.00001)
    assert stereo_tabletop_pickup(replace(observation, valid=False), camera, height) is None


def test_r41_paired_background_augmentation_protects_stereo_targets():
    import importlib.util
    from pathlib import Path

    import torch

    spec = importlib.util.spec_from_file_location("routing_dlo_r41_train", Path("scripts/train_stereo_dlo.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(41)
    rgb = torch.full((2, 2, 3, 64, 96), .5)
    protected = torch.zeros((2, 2, 64, 96), dtype=torch.bool)
    protected[..., 20:44, 28:68] = True
    result = module.augment_paired_background(rgb, protected)
    torch.testing.assert_close(result[:, 0], result[:, 1])
    torch.testing.assert_close(result[..., 24:40, 35:61], rgb[..., 24:40, 35:61])
    assert (result - rgb).abs().max() > .02


def test_r41_multipeak_nms_pairs_distinct_2d_bilateral_instances():
    import torch

    from dh116.physics.routing_perception import _dlo_joint_epipolar_landmark_peaks

    # Same-row instances, an adjacent duplicate and an unpaired distractor.
    maps = torch.full((1, 2, 1, 20, 60), -3.)
    for eye, xs in enumerate(((25, 45), (19, 39))):
        for i, x in enumerate(xs):
            maps[0, eye, 0, 9, x] = 8. - i
            maps[0, eye, 0, 9, x + 1] = 6.9 - i
    maps[0, 1, 0, 15, 6] = 11.
    xy, confidence = _dlo_joint_epipolar_landmark_peaks(maps, None, (4., 8.), max_instances=2)
    assert xy.shape == (1, 2, 1, 2, 2)
    assert (confidence > .99).all()
    torch.testing.assert_close(xy[0, 0, 0, :, 0], torch.tensor([25.9, 45.9]), atol=.2, rtol=0)
    assert (xy[..., 1] == xy[:, :1, ..., 1]).all()


def test_r41_fixture_occlusion_uses_measured_links_in_front_in_either_eye():
    import numpy as np

    from dh116.physics.routing_perception import stereo_landmarks_occluded

    eyes = np.array([[0., 0., 0.], [.16, 0., 0.]])
    bore = np.array([[0., 0., 1.]])
    assert stereo_landmarks_occluded(bore, np.array([[.08, 0., .5]]), eyes)
    assert not stereo_landmarks_occluded(bore, np.array([[.08, 0., 1.1]]), eyes)
    assert not stereo_landmarks_occluded(bore, np.array([[.08, .06, .5]]), eyes)


def test_r41_online_tip_guard_rejects_jump_to_grasp_after_wrist_motion():
    from dataclasses import replace
    import numpy as np

    from dh116.physics.routing_perception import RoutingControlWire

    y = np.linspace(-.5, .5, 81)
    nodes = np.column_stack((np.full_like(y, .50), y, np.full_like(y, .52)))
    wire = _belief_wire(nodes, nodes[-1])
    track = RoutingControlWire(1., 81)
    initial = track.update(wire, tick=0, grasps={}, tip_guard=True)
    grasp = initial.nodes_m[-6]
    track.update(wire, tick=1, grasps={'right': grasp}, tip_guard=True)
    changed_grasp = grasp + [.002, .003, 0.]
    foreground = replace(wire, tip_m=changed_grasp.copy())
    state = track.update(foreground, tick=2, grasps={'right': changed_grasp}, tip_guard=True)
    assert not state.tip_accepted
    assert track.tip_gate == 'foreground_grasp'
    assert np.linalg.norm(state.tip_m - initial.tip_m) < .012
    assert state.nodes_m.shape == (81, 3)


def test_r41_online_fixture_lock_requires_unoccluded_bilateral_history():
    from dataclasses import replace
    import numpy as np

    from dh116.physics.routing_perception import RoutingPegEstimate, RoutingStereoEstimate, RoutingStereoTemporalFilter

    y = np.linspace(-.5, .5, 81)
    nodes = np.column_stack((np.full_like(y, .50), y, np.full_like(y, .52)))
    wire = replace(_belief_wire(nodes, nodes[-1]), source='bilateral_markerless_hd_wide_v81')
    endpoints = np.array([[.36, .17, .57], [.65, .17, .57]])
    good = RoutingPegEstimate(endpoints, np.array([1., 0., 0.]), valid=True,
                              confidence=.97, epipolar_error_px=.2, stereo_support=.8)
    shifted = replace(good, endpoints_m=endpoints + [0., .03, -.02])
    tracker = RoutingStereoTemporalFilter((), online_fixture_lock=True)
    for tick in range(7):
        estimate = RoutingStereoEstimate(wire, (), 'wide-calibration', shifted)
        filtered = tracker.update(estimate, timestamp_s=tick / 20., trial=0, occluded_fixtures={None})
        assert not filtered.peg.valid
    for tick in range(7, 13):
        estimate = RoutingStereoEstimate(wire, (), 'wide-calibration', good)
        filtered = tracker.update(estimate, timestamp_s=tick / 20., trial=0)
        assert (filtered.peg.reason == 'locked_markerless_v7') == (tick == 12)
    np.testing.assert_allclose(filtered.peg.endpoints_m, endpoints)


def test_r41_single_tactile_grasp_does_not_artificially_raise_the_unheld_span():
    import numpy as np

    from dh116.physics.routing_perception import RoutingControlWire

    y = np.linspace(-.5, .5, 81)
    nodes = np.column_stack((np.full_like(y, .50), y, np.full_like(y, .305)))
    wire = _belief_wire(nodes, nodes[-1])
    tracker = RoutingControlWire(1., 81)
    base = tracker.update(wire, tick=0, grasps={})
    right = base.nodes_m[51]
    tracker.update(None, tick=1, grasps={'right': right})
    raised = tracker.update(None, tick=2, grasps={'right': right + [0., 0., .020]})
    assert raised.nodes_m[51, 2] - base.nodes_m[51, 2] > .017
    assert abs(raised.nodes_m[35, 2] - base.nodes_m[35, 2]) < .006


def test_r42_online_stereo_default_is_archived_v81_and_audit_is_explicit():
    from pathlib import Path

    from dh116.rl.routing import _routing_stereo_checkpoint

    default = Path('runs/routing-p4-perception/agy-r36/training/stereo.pt')
    assert _routing_stereo_checkpoint('stereo_closed_loop', None) == default
    assert _routing_stereo_checkpoint('stereo_audit', None) is None
    configured = Path('other/checkpoint.pt')
    assert _routing_stereo_checkpoint('stereo_closed_loop', configured) == configured


def test_r42_fixture_scan_excludes_occlusion_and_preserves_the_first_committed_geometry():
    from dataclasses import replace
    import numpy as np

    from dh116.physics.routing_perception import (
        RoutingBoreEstimate, RoutingFixtureScan, RoutingPegEstimate, RoutingStereoEstimate,
    )

    wire = _belief_wire(np.zeros((81, 3)), np.zeros(3))
    endpoints = np.array([[.36, .17, .57], [.65, .17, .57]])
    center = np.array([.51, .48, .58])
    peg = RoutingPegEstimate(endpoints, np.array([1., 0., 0.]), valid=True, confidence=.99,
                             epipolar_error_px=.2, stereo_support=.82)
    bore = RoutingBoreEstimate('bore_0', center_m=center, axis_xyz=np.array([0., 1., 0.]),
                               valid=True, confidence=.99, reprojection_rms_px=.2, stereo_support=.84)
    clean = RoutingStereoEstimate(wire, (bore,), 'one-calibration', peg)
    masked = replace(clean, bores=(replace(bore, center_m=center+[0., 0., .05]),),
                     peg=replace(peg, endpoints_m=endpoints+[0., .04, 0.]))
    scan = RoutingFixtureScan(('bore_0',))
    for _ in range(4):
        scan.observe(masked, occluded_fixtures={None, 'bore_0'})
    for _ in range(7):
        scan.observe(clean)
    scan.observe(masked)
    locked = scan.seal()
    np.testing.assert_allclose(locked.bores[0].center_m, center)
    np.testing.assert_allclose(locked.peg.center_m, endpoints.mean(0))
    assert locked.bores[0].temporal_samples == locked.peg.temporal_samples == 7
    scan.observe(masked)
    assert scan.seal() is locked



def test_r42_gripped_tip_advects_during_occlusion_and_rejects_impossible_overhang():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import RoutingControlWire

    y = np.linspace(-.5, .5, 81)
    nodes = np.column_stack((np.full_like(y, .50), y, np.full_like(y, .52)))
    wire = _belief_wire(nodes, nodes[-1])
    tracker = RoutingControlWire(1., 81)
    beginning = tracker.update(wire, tick=0, grasps={}, tip_guard=True)
    grip = beginning.nodes_m[-15]
    before = tracker.update(wire, tick=1, grasps={'right': grip}, tip_guard=True)
    hidden = replace(wire, valid=False, tip_valid=False, points_m=np.empty((0, 3)), segment_ids=np.empty(0))
    shift = np.array([.005, .012, .004])
    after = tracker.update(hidden, tick=2, grasps={'right': grip + shift}, tip_guard=True)
    np.testing.assert_allclose(after.tip_m - before.tip_m, shift, atol=.001)
    # A short visual innovation can still exceed the available material span.
    fake_tip = after.tip_m + np.array([0., .022, 0.])
    rejected = tracker.update(replace(wire, tip_m=fake_tip), tick=3,
                              grasps={'right': grip + shift}, tip_guard=True)
    assert tracker.tip_gate == 'tip_outside_gripped_span'
    assert not rejected.tip_accepted
    assert np.linalg.norm(rejected.tip_m - after.tip_m) < .002


def test_r42_rgb_expert_cannot_use_the_physics_reference_as_control_input():
    import numpy as np
    import pytest

    from dh116.rl.routing import SingleLaneRoutingExpert

    lane = object.__new__(SingleLaneRoutingExpert)
    lane.done = False
    lane.rgb_control = True
    lane.rgb_route1 = False
    lane.rgb_descend_s = None
    lane.stage = 'pickup_descend'
    lane.rgb_pickup_wrist_goal = None
    with pytest.raises(ValueError, match='independent optical wire'):
        lane.step(0., np.zeros((81, 3)), {}, {})

    lane.stage = 'thread_send'
    lane.rgb_pickup_wrist_goal = np.zeros(3)
    with pytest.raises(ValueError, match='independent optical wire'):
        lane.step(0., np.zeros((81, 3)), {}, {})


def test_r43_fixture_scan_can_lock_peg_center_when_endpoint_consensus_fails():
    import numpy as np

    from dh116.physics.routing_perception import RoutingFixtureScan, RoutingPegEstimate, RoutingStereoEstimate

    scan = RoutingFixtureScan(())
    for jitter in [-.018, .017, -.019, .019]:
        ends = np.array([[.28+jitter, .18, .56], [.56-jitter, .18, .56]])
        peg = RoutingPegEstimate(ends, np.array([1., 0., 0.]), True, confidence=.60,
                                 epipolar_error_px=2., stereo_support=.20)
        scan.observe(RoutingStereoEstimate(None, (), 'r43-calibration', peg))
    locked = scan.seal().peg
    assert locked is not None
    np.testing.assert_allclose(locked.center_m, [.42, .18, .56])
    np.testing.assert_allclose(locked.axis_xyz, [1., 0., 0.])
    assert locked.temporal_samples == 4


def test_r43_tip_reacquires_after_three_fresh_consistent_unoccluded_frames():
    from dataclasses import replace

    import numpy as np

    from dh116.physics.routing_perception import RoutingControlWire

    y = np.linspace(-.5, .5, 81)
    nodes = np.column_stack((np.full_like(y, .50), y, np.full_like(y, .52)))
    wire = _belief_wire(nodes, nodes[-1])
    tracker = RoutingControlWire(1., 81)
    base = tracker.update(wire, tick=0, grasps={}, tip_guard=True)
    grip = {'right': base.nodes_m[-12]}
    tracker.update(wire, tick=1, grasps=grip, tip_guard=True)
    shifted = replace(wire, tip_m=base.tip_m + [0., 0., .046])
    hand = np.array([[shifted.tip_m - .008, shifted.tip_m + .008]])
    for tick in range(2, 5):
        state = tracker.update(shifted, tick=tick, grasps=grip, tip_guard=True, hand_bounds=hand)
        assert not state.tip_accepted
    for tick in range(5, 9):
        fresh = None if tick == 6 else shifted
        state = tracker.update(fresh, tick=tick, grasps=grip, tip_guard=True)
        assert state.tip_accepted == (tick == 8)
    assert tracker.tip_gate == 'tip_reacquired'
    correction = np.linalg.norm(state.tip_m - base.tip_m)
    assert .004 < correction < .035


def test_r44_banded_wire_solves_ray_bias_with_fk_anchors_and_accepts_large_innovation():
    import numpy as np
    from dh116.physics.routing_perception import solve_routing_wire_banded

    path = np.column_stack((np.zeros(81), np.linspace(0, 1., 81), np.full(81, .40)))
    rays = np.broadcast_to([0., 0., 1.], path.shape)
    measured = path + [0., 0., .060]
    measured[30:33] += [.15, 0., .15]
    prior = path + [0., 0., .045]
    fit, bias = solve_routing_wire_banded(
        prior, measured, np.ones(81), rays, {13: path[13], 65: path[65]}, .0125,
    )
    np.testing.assert_allclose(fit[[13, 65]], path[[13, 65]], atol=1.e-9)
    assert .038 < bias < .080
    assert abs(fit[-1, 2] - path[-1, 2]) < .024
    assert np.max(np.abs(fit[30:33, 0])) < .045


def test_r44_dense_fixture_geometry_identifies_two_cylinders_from_xyz_returns():
    import numpy as np
    from dh116.physics.routing_perception import fit_routing_fixture_cloud

    rg = np.random.default_rng(44)
    board = np.column_stack((np.full(2200, .26), rg.uniform(-.42, .42, 2200),
                             rg.uniform(.32, .85, 2200)))
    table = np.column_stack((rg.uniform(.26, .85, 1800), rg.uniform(-.42, .42, 1800),
                             np.full(1800, .30)))
    phi = rg.uniform(-1.15, 1.15, (2, 410))
    x = rg.uniform(.267, .56, (2, 410))
    ys = [-.13, .15]
    pegs = [np.column_stack((x[i], y+.018*np.sin(phi[i]), .60+.018*np.cos(phi[i])))
            for i,y in enumerate(ys)]
    points = np.concatenate([board, table, *pegs])
    points += rg.normal(0., .0007, points.shape)
    estimates = fit_routing_fixture_cloud(points)
    assert len(estimates) == 2
    assert fit_routing_fixture_cloud(points, max_peg_length_m=.140) == ()
    np.testing.assert_allclose([p.center_m[1:] for p in estimates],
                               [[-.13, .60], [.15, .60]], atol=.007)


def test_r44_ei_estimator_uses_only_geometric_sag_and_measured_force():
    from dh116.rl.cosserat_fgn import estimate_suspended_ei
    import numpy as np

    span = np.linspace(.10, .17, 12)
    load = np.full_like(span, .12)
    for expected in (.005, .009):
        sag = load * span**3 / (8.*expected)
        estimate = estimate_suspended_ei(span, sag, load)
        assert abs(estimate - expected) < 1.e-6
    assert estimate_suspended_ei(span[:3], sag[:3], load[:3]) is None


def test_r44_distal_arc_requires_observed_support_beyond_the_fk_pad():
    from dataclasses import replace

    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    y = np.linspace(-.2, .12, 65)
    path = np.column_stack((np.full_like(y, .48), y, .5-.008*(y/.12)**2))
    tip = path[-1]
    pad = np.array([.48, 0., .50])
    observed = _belief_wire(path, tip)
    measured = BandedRoutingWire._observed_distal_span(observed, pad)
    assert .120 <= measured < .125
    hidden = _belief_wire(path[y < .001], tip)
    assert BandedRoutingWire._observed_distal_span(hidden, pad) is None
    assert BandedRoutingWire._observed_distal_span(replace(observed, tip_source='predicted'), pad) is None



def test_r45_front_plane_uses_the_cylinder_base_and_rejects_detached_distractors():
    import numpy as np
    from dh116.physics.routing_perception import fit_routing_fixture_cloud

    rng = np.random.default_rng(45)
    def plane(x, n):
        return np.column_stack((np.full(n, x), rng.uniform(-.25, .47, n), rng.uniform(.38, .85, n)))
    theta = rng.uniform(-1.4, 1.4, 500)
    def cylinder(low, high, y):
        x = rng.uniform(low, high, len(theta))
        return np.column_stack((x, y+.017*np.sin(theta), .59+.017*np.cos(theta)))
    table = np.column_stack((rng.uniform(.26, .88, 2300), rng.uniform(-.6, .6, 2300), np.full(2300, .30)))
    points = np.vstack((table, plane(.27, 1900), plane(.305, 1400),
                        cylinder(.307, .412, .10), cylinder(.38, .53, -.40)))
    cloud = points+rng.normal(0., .00045, points.shape)
    pegs = fit_routing_fixture_cloud(cloud, max_pegs=2, bore_centers=[(.41,.38,.59)], max_peg_length_m=.142)
    assert len(pegs) == 1
    np.testing.assert_allclose(pegs[0].center_m, [.3595,.10,.59], atol=.006)
    lo, hi = pegs[0].endpoints_m[:, 0]
    assert .299 <= lo <= .317 and .405 <= hi <= .416


def test_r45_unanchored_visual_assimilation_preserves_the_measured_points_and_tip():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    y = np.linspace(.01, .35, 29)
    points = np.column_stack((np.full_like(y,.44), y, .53-.015*np.cos(y)))
    tracker = BandedRoutingWire(1., 81, [1.2, .2, .78])
    for tick, offset in enumerate((0., .01, -.03, .015)):
        p = points + [offset,0.,0.]
        wire = _belief_wire(p,p[-1])
        assert tracker.update(wire, tick=tick, grasps={}) is not None
        np.testing.assert_array_equal(tracker.visual_observation.points_m,p)
        np.testing.assert_array_equal(tracker.visual_observation.tip_m,p[-1])
    assert tracker.bias == 0.


def test_r45_ei_probe_locks_from_optical_bimanual_span_even_without_distal_support():
    import numpy as np
    from dh116.physics.routing_perception import RoutingEIProbe, RoutingWireBelief

    span, force, expected = .35, .16, .025
    sag = 5.*force*span**3/(384.*expected)
    u = np.linspace(0., 1., 41)
    curve = np.column_stack((np.zeros_like(u), span*u, .55-3.2*sag*u*(1.-2.*u**2+u**3)))
    # No usable free distal tip, but the inter-hand optical arc is visible.
    fit = RoutingWireBelief(0,curve,np.zeros_like(curve),np.full(len(curve),.01),
                            np.ones(len(curve),dtype=bool), False, 0)
    probe = RoutingEIProbe(.30,.0125)
    for tick in range(12):
        value = probe.observe(fit,40,.08,tick=tick,other_grasp=True,left_index=0,
                              vertical_loads_n=(.08,.08), optical_wire=_belief_wire(curve,curve[-1]),
                              anchors_m=(curve[0],curve[-1]))
    assert probe.mode == 'bimanual'
    assert value is not None and abs(value/expected-1.) < .10



def test_r45_ei_span_accepts_recent_consistent_samples_across_brief_occlusion():
    import numpy as np
    from dh116.physics.routing_perception import RoutingEIProbe, RoutingWireBelief

    u = np.linspace(0.,1.,41)
    force, length, ei = .15,.35,.005
    sag = 5.*force*length**3/(384.*ei)
    wire = np.column_stack((np.zeros_like(u), u*length, .55-3.2*sag*u*(1.-2.*u**2+u**3)))
    fit = RoutingWireBelief(0,wire,np.zeros_like(wire),np.full(len(u),.01),
                            np.ones(len(u),dtype=bool),False,0)
    optical = _belief_wire(wire,wire[-1])
    probe = RoutingEIProbe(.30,.0125)
    for tick in range(15):
        observed = None if tick in (4,9) else optical
        value = probe.observe(fit,40,.075,tick=tick,left_index=0,vertical_loads_n=(.075,.075),
                              optical_wire=observed,anchors_m=(wire[0],wire[-1]))
    assert value is not None and abs(value-ei) < 1.e-6


def test_r46_banded_wire_aligns_a_clipped_working_span_to_the_tip_and_fk_anchors():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    # The tip is separately visible, but the arc near the right hand and
    # 38 cm of upstream tail are missing. The optical arc must keep its scale.
    y = np.linspace(-.12,.30,43)
    points = np.column_stack((np.full_like(y,.48),y,np.full_like(y,.55)))
    left = np.array([.48,-.08,.55])
    right = np.array([.48,.34,.55])
    tip = np.array([.52,.44,.55])
    wire = _belief_wire(points,tip)
    tracker = BandedRoutingWire(1., 81, [1.2,.05,.8])
    tracker.update(wire,tick=0,grasps={})
    fit = tracker.update(wire,tick=1,grasps={'left':left,'right':right})
    assert tracker.grasps == {'left':37, 'right':71}
    np.testing.assert_array_equal(fit.nodes_m[37],left)
    np.testing.assert_array_equal(fit.nodes_m[71],right)
    assert np.linalg.norm(fit.tip_m-tip) < .005
    assert not np.any(fit.observed_mask[:28])


def test_r46_banded_wire_rejects_an_inconsistent_learned_working_span():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    y = np.linspace(-.17,.43,61)
    points = np.column_stack((np.full_like(y,.49),y,np.full_like(y,.56)))
    wire = _belief_wire(points, points[-1])
    anchors = {'left': points[10], 'right': points[-11]}
    reference = BandedRoutingWire(1.,81,[1.2,.04,.78])
    poisoned = BandedRoutingWire(1.,81,[1.2,.04,.78])
    for tracker in (reference, poisoned):
        tracker.update(wire,tick=0,grasps={})
        tracker.update(wire,tick=1,grasps=anchors)
    rm = reference.update(wire,tick=2,grasps=anchors)
    pm = poisoned.update(wire,tick=2,grasps=anchors,forecast=poisoned.state.nodes_m+[.244,0.,0.])
    np.testing.assert_allclose(pm.nodes_m,rm.nodes_m,atol=1.e-10)


def test_r46_bimanual_ei_identifies_stiffness_independently_of_end_moments():
    import numpy as np
    from dh116.physics.routing_perception import RoutingEIProbe

    length, load = .39, .19
    t = np.linspace(0.,1.,81)
    for ei, clamp, asymmetric in ((.025, .7, -.3), (.005, .35, .15)):
        tf = t*(1.-t)
        amplitude = load*length**3/(24.*ei)
        sag = amplitude*(tf**2+(1.-clamp)*tf+asymmetric*tf*(t-.5))
        curve = np.column_stack((np.full_like(t,.45),t*length,.565-sag))
        probe = RoutingEIProbe(.30,.0125)
        for tick in range(12):
            result = probe.observe(None,71,None,tick=tick,left_index=36,
                                   vertical_loads_n=(load/2.,load/2.),
                                   optical_wire=_belief_wire(curve,curve[-1]),
                                   anchors_m=(curve[0],curve[-1]))
        assert result is not None
        assert abs(result/ei-1.) < .09


def test_r46_startup_bore_ring_requires_dense_angular_coverage():
    import numpy as np
    from dh116.physics.routing_perception import _routing_bore_ring_center

    angle = np.linspace(0.,2.*np.pi,64,endpoint=False)
    center = np.array([.487,.47,.561])
    ring = center + np.column_stack((.012*np.cos(angle),np.zeros_like(angle),.012*np.sin(angle)))
    optical = center + [.008,0.,-.004]
    axis = np.array([0.,1.,0.])
    fit = _routing_bore_ring_center(ring,optical,axis)
    assert fit is not None and np.linalg.norm(fit-center) < .006
    assert _routing_bore_ring_center(ring[:18],optical,axis) is None


def test_r47_send_preserves_material_registration_through_a_short_contact_gap():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    y=np.linspace(-.53,.47,81)
    curve=np.column_stack((np.full_like(y,.51),y,np.full_like(y,.56)))
    tip=curve[-1]
    wire=_belief_wire(curve,tip)
    left,right=curve[34],curve[74]
    grasps={'left':left,'right':right}
    track=BandedRoutingWire(1.,81,[1.2,-.42,1.16])
    track.update(wire,tick=0,grasps=grasps)
    frame=dict(right_fk=right, right_rotation=np.eye(3), exit_axis=np.array([0.,1.,0.]),
               right_station_m=.925,left_station_m=.425)
    false_tip=right+[.01,.121,-.03]
    bad=_belief_wire(curve,false_tip)
    for tick in range(1,6):
        pose=grasps if tick in (1,5) else {}
        result=track.update(bad,tick=tick,grasps=pose,send_frame=frame)
        assert not result.tip_accepted
        assert np.linalg.norm(result.tip_m-tip)<.019
        assert track.grasps=={'left':34,'right':74}
        np.testing.assert_allclose(np.linalg.norm(np.diff(result.nodes_m[74:],axis=0),axis=1),.0125,atol=1.e-8)

    # Planned regrasp changes the material anchor even if a send frame never goes missing.
    right = curve[72]
    frame.update(anchor_epoch=1, right_station_m=.900, right_fk=right)
    result = track.update(wire, tick=6, grasps={'left':left,'right':right}, send_frame=frame)
    assert track.grasps['right'] == 72
    np.testing.assert_allclose(result.nodes_m[-1],tip,atol=.019)
    assert np.linalg.norm(np.diff(result.nodes_m[72:],axis=0),axis=1).sum() == pytest.approx(.100)



def test_r47_send_free_tail_does_not_integrate_the_same_forecast_drift():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    y=np.linspace(-.53,.47,81)
    curve=np.column_stack((np.full_like(y,.51),y,np.full_like(y,.56)))
    wire=_belief_wire(curve[31:],curve[-1])
    left,right=curve[34],curve[74]
    grasps={'left':left,'right':right}
    track=BandedRoutingWire(1.,81,[1.2,-.42,1.16])
    track.update(wire,tick=0,grasps=grasps)
    frame=dict(right_fk=right,right_rotation=np.eye(3),exit_axis=np.array([0.,1.,0.]),
               right_station_m=.925,left_station_m=.425)
    initial=track.update(wire,tick=1,grasps=grasps,send_frame=frame).nodes_m.copy()
    for t in range(2,42):
        forecast=track.state.nodes_m.copy()
        forecast[:30,0]+=.009
        final=track.update(wire,tick=t,grasps=grasps,forecast=forecast,send_frame=frame)
    assert np.linalg.norm(final.nodes_m[:24]-initial[:24],axis=1).max()<.030

def test_r48_bilateral_world_bias_corrects_the_same_ray_in_both_lanes():
    import numpy as np

    from dh116.physics.routing_perception import RoutingWorldAlignment

    for origin in (np.zeros(3), np.array([4., -2., 1.])):
        camera = origin + [0., 0., .4]
        alignment = RoutingWorldAlignment(camera, table_z=origin[2]+.30)
        surface = origin + np.array([[.45, -.15, .44], [.53, .25, .52]])
        rays = surface-camera
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        anchors = surface + .008*rays
        for _ in range(8):
            alignment.observe_grasps(surface, {'left': anchors[0], 'right': anchors[1]})
        assert .006 < alignment.depth_bias_m <= .00801
        np.testing.assert_allclose(alignment.correct(surface), anchors, atol=.002)
        assert alignment.observe_table(origin[2]+.337, .6, wire_radius=.005) is False
        assert alignment.observe_table(origin[2]+.306, .6, wire_radius=.005) is True
        assert abs(alignment.table_z - (origin[2]+.30)) <= .0011


def test_r48_fixture_contact_update_is_local_and_ignores_load_without_geometry():
    import numpy as np

    from dh116.physics.routing_perception import RoutingWorldAlignment

    alignment = RoutingWorldAlignment(np.zeros(3), table_z=.3)
    center = np.array([.51,.48,.57])
    axis = np.array([0.,1.,0.])
    assert not alignment.observe_fixture('bore_0',center,axis,center+[.12,-.002,0.],.004,.002,.2)
    assert not alignment.observe_fixture('bore_0',center,axis,center+[.006,-.002,0.],.004,.002,.0)
    for _ in range(8):
        assert alignment.observe_fixture('bore_0',center,axis,center+[.006,-.002,0.],.004,.002,.2)
    updated = alignment.fixture('bore_0',center)
    assert center[0] < updated[0] <= center[0]+.00301
    np.testing.assert_allclose(updated[1:], center[1:])
    np.testing.assert_allclose(alignment.fixture('peg_0',center), center)


def _r49_bore_fixture():
    import numpy as np

    from dh116.physics.routing_perception import BandedRoutingWire

    center = np.array([.51, .42, .56])
    axis = np.array([0., 1., 0.])
    stations = np.linspace(0., 1., 81)
    curve = center + (stations - 1.016)[:, None] * axis + [.004, 0., 0.]
    left, right = curve[34], curve[74]
    track = BandedRoutingWire(1., 81, [1.2, -.42, 1.16])
    track.update(_belief_wire(curve, curve[-1]), tick=0, grasps={'left': left, 'right': right})
    frame = dict(right_fk=right, right_rotation=np.eye(3), exit_axis=axis,
                 right_station_m=.925, left_station_m=.425, bore_center=center,
                 bore_half_thickness_m=.002, bore_load_n=.10)
    return track, frame, curve, left


def test_r49_bore_continuation_respects_material_length_and_measured_rollback():
    import numpy as np

    track, frame, curve, left = _r49_bore_fixture()
    center, axis = frame['bore_center'], frame['exit_axis']
    original = frame['right_fk']
    cut = _belief_wire(curve[:69], curve[68])
    for tick in range(1, 9):
        grip = original + (.004 * tick) * axis
        pose = dict(frame, right_fk=grip)
        result = track.update(cut, tick=tick, grasps={'left': left, 'right': grip}, send_frame=pose)
        if tick <= 3:
            assert not track.bore_continuation_active
    assert track.bore_continuation_active
    assert track.bore_continuation_exposure_m > .010
    assert not result.tip_accepted
    distal = result.nodes_m[74:]
    np.testing.assert_allclose(np.linalg.norm(np.diff(distal, axis=0), axis=1), .0125, atol=1.e-9)
    axial = (distal-center) @ axis
    throat = [np.interp(0., axial, d) for d in distal.T]
    np.testing.assert_allclose(throat, center, atol=1.e-8)

    retained = track.update(cut, tick=9, grasps={'left': left},
                            send_frame=dict(pose, retain_bore=True, right_fk=grip+[.1, .2, 0.]))
    assert track.bore_continuation_active
    np.testing.assert_allclose(retained.tip_m, result.tip_m)

    retreat = original+.008*axis
    rolled = track.update(cut, tick=10, grasps={'left': left, 'right': retreat},
                          send_frame=dict(frame, right_fk=retreat))
    assert not track.bore_continuation_active
    assert track.bore_continuation_exposure_m is None
    assert (rolled.tip_m-center) @ axis < 0.


def test_r49_bore_continuation_needs_low_rim_load_close_axis_and_bilateral_grasp():
    import numpy as np

    for blocked in ('load', 'radial', 'grasp'):
        track, frame, curve, left = _r49_bore_fixture()
        axis = frame['exit_axis']
        for tick in range(1, 9):
            grip = frame['right_fk']+.004*tick*axis + ([.013, 0., 0.] if blocked == 'radial' else np.zeros(3))
            grasps = {'left': left} if blocked == 'grasp' else {'left': left, 'right': grip}
            track.update(_belief_wire(curve[:69], curve[68]), tick=tick, grasps=grasps,
                         send_frame=dict(frame, right_fk=grip, bore_load_n=.30 if blocked == 'load' else .10))
        assert not track.bore_continuation_active
        assert track.bore_continuation_exposure_m is None


def test_r49_belief_risk_forecast_preserves_h1_and_checks_future_risk():
    import numpy as np
    import pytest
    import torch

    from dh116.physics.routing_perception import CosseratBeliefPredictor, RoutingWireBelief, RoutingWireBeliefStep

    class RiskModel(torch.nn.Module):
        architecture = 'v2'
        action_chunk = True
        horizon = 8
        risk_head = 'valid'

        def forward(self, state, action):
            steps = action.shape[1]
            assert torch.all(action[..., 16] == .2)
            nodes = state['nodes_xyz']
            offsets = .001 * torch.arange(1, steps+1).reshape(1, 1, steps, 1, 1)
            forecast = {'positions': (nodes[:, None, None] + offsets).expand(-1, 2, -1, -1, -1),
                        'position_std': torch.full((1, steps, 81, 3), .002)}
            logits = torch.full((1, 2, steps, 5), -4.)
            if steps > 1:
                logits[0, 1, -1, -1] = 2.
            if self.risk_head == 'nonfinite':
                logits[0, 1, -1, -1] = float('nan')
            forecast['failure_logits'] = logits[0] if self.risk_head == 'invalid_shape' else logits
            return forecast

    stations = np.linspace(0., 1., 81)
    nodes = np.column_stack((stations*0., stations, stations*0.))
    belief = RoutingWireBelief(0, nodes, np.zeros_like(nodes), np.ones(81)*.005,
                              np.ones(81, dtype=bool), False, 0)
    predictor = CosseratBeliefPredictor(RiskModel(), stations)
    proprio = {key: np.zeros(shape) for key, shape in predictor._required.items()}
    action = np.zeros(24)
    action[16] = .2
    transition = RoutingWireBeliefStep(1, action, proprio)
    position, sigma = predictor(belief, transition)
    risk_position, risk_sigma, risk = predictor.risk_forecast(belief, transition)
    np.testing.assert_allclose(risk_position, position)
    np.testing.assert_allclose(risk_sigma, sigma)
    assert risk == pytest.approx(torch.sigmoid(torch.tensor(2.)).item())
    for malformed in ('nonfinite', 'invalid_shape'):
        predictor.model.risk_head = malformed
        assert predictor.risk_forecast(belief, transition)[2] == 1.



def test_r49_confirmed_optical_rollback_clears_retained_bore_exposure():
    import numpy as np

    track, frame, curve, left = _r49_bore_fixture()
    center, axis = frame['bore_center'], frame['exit_axis']
    retained_frame = None
    for tick in range(1, 9):
        grip = frame['right_fk']+.004*tick*axis
        retained_frame = dict(frame, right_fk=grip, retain_bore=True)
        track.update(_belief_wire(curve[:69], curve[68]), tick=tick, grasps={'left': left, 'right': grip},
                     send_frame=dict(frame, right_fk=grip))
    assert track.bore_continuation_active
    phase = np.linspace(0., 1., 24)
    retracted_tip = center-.001*axis
    distal = grip + phase[:, None]*(retracted_tip-grip)
    distal[:, 0] += .022*np.sin(np.pi*phase)
    observed = _belief_wire(distal, retracted_tip)
    for tick in range(9, 12):
        result = track.update(observed, tick=tick, grasps={'left': left}, send_frame=retained_frame)
        assert track.bore_continuation_active == (tick < 11)
    assert (result.tip_m - center) @ axis <= .003


def test_r49_bore_registration_motion_cannot_replace_measured_wrist_progress():
    track, frame, curve, left = _r49_bore_fixture()
    cut = _belief_wire(curve[:69], curve[68])
    grip = frame['right_fk']
    for tick in range(1, 9):
        moving_center = frame['bore_center']-.004*tick*frame['exit_axis']
        track.update(cut, tick=tick, grasps={'left': left, 'right': grip},
                     send_frame=dict(frame, bore_center=moving_center))
    assert not track.bore_continuation_active


def test_r50_bilateral_distal_arc_calibrates_float_exposure_without_shortening_material_chain():
    import numpy as np

    track, frame, curve, left = _r49_bore_fixture()
    center, axis = frame['bore_center'], frame['exit_axis']
    start = frame['right_fk']
    actual = .0547
    for tick in range(1, 13):
        grip = start + .004*tick*axis
        tip = grip + actual*axis
        visible_arc = np.linspace(grip, tip, 21)
        wire = _belief_wire(visible_arc, tip)
        result = track.update(wire, tick=tick, grasps={'left': left, 'right': grip}, send_frame=dict(frame, right_fk=grip))
    assert track.bore_continuation_exposure_m > .028
    expected = float((tip-center)@axis) - frame['bore_half_thickness_m']
    assert abs(track.effective_overhang_m - actual) < .002
    assert expected-.004 < track.bore_calibrated_exposure_m <= expected+.001
    tip_error = track.bore_calibrated_tip_m - tip
    assert abs(tip_error @ axis) < .002
    assert np.linalg.norm(tip_error) < .006
    np.testing.assert_allclose(np.linalg.norm(np.diff(result.nodes_m[74:],axis=0),axis=1), .0125, atol=1.e-9)

    for following in range(13, 17):
        cutoff = _belief_wire(curve[:69], curve[68])
        track.update(cutoff,tick=following,grasps={'left': left, 'right': grip},send_frame=dict(frame,right_fk=grip))
        assert abs(track.effective_overhang_m-actual) < .002
        assert expected-.004 < track.bore_calibrated_exposure_m <= expected+.001


def test_r50_distal_endpoint_without_visible_arc_needs_stereo_and_wrist_comotion():
    from dataclasses import replace
    import numpy as np

    for moves_with_wrist in (False, True):
        track, frame, curve, left = _r49_bore_fixture()
        start = frame['right_fk']
        axis = frame['exit_axis']
        for tick in range(1, 13):
            grip = start + .004*tick*axis
            origin = grip if moves_with_wrist else start+.044*axis
            tip = origin + .0547*axis
            isolated = replace(_belief_wire(curve[:69],tip),tip_source='bilateral_supported_tip_landmark')
            track.update(isolated,tick=tick,grasps={'left': left, 'right': grip},send_frame=dict(frame,right_fk=grip))
        if moves_with_wrist:
            assert abs(track.effective_overhang_m - .0547) < .002
            assert .006 < track.bore_calibrated_exposure_m < .015
        else:
            assert track.effective_overhang_m is None
            assert track.bore_calibrated_exposure_m is None


def test_r51_right_guide_requires_fresh_optical_crossing_and_counts_only_measured_transfer():
    from dataclasses import replace
    import numpy as np

    from dh116.physics.routing_perception import RoutingGuideEvidence

    evidence = RoutingGuideEvidence()
    axis = np.array([0., 1., 0.])
    center = np.zeros(3)
    grip = -.042*axis
    left = -.26*axis

    def sample(depth):
        tip = depth*axis
        return replace(_belief_wire(np.linspace(grip, tip, 24), tip),
                       tip_source='bilateral_supported_tip_landmark')

    def update(tick, wire, *, guiding=False, bore_load=.05):
        return evidence.update(wire, tick=tick, center=center, axis=axis, half_thickness=.002,
                               radial_clearance=.003, bore_load=bore_load, left=left, right=grip, guiding=guiding)

    isolated = replace(sample(.012), points_m=np.linspace(grip, -.007*axis, 12), segment_ids=np.zeros(12))
    for tick in range(1, 5):
        update(tick, isolated)
    assert not evidence.crossing_ready
    for tick in range(5, 8):
        update(tick, sample(.012))
    assert evidence.crossing_ready and 0. < evidence.exposure_m <= .010
    for tick in range(8, 12):
        update(tick, sample(.012), guiding=True)
    assert evidence.transfer_m == 0.
    for tick in range(12, 18):
        update(tick, sample(.027), guiding=True)
    assert .011 <= evidence.transfer_m <= .01501
    assert evidence.exposure_m <= .025
    for tick in range(18, 22):
        update(tick, sample(.011), guiding=True)
    assert evidence.rollback
    update(22, sample(.027), guiding=True, bore_load=.31)
    assert not evidence.crossing_ready


def test_r51_calibrated_occluded_entry_allows_only_a_bounded_probe():
    import numpy as np

    from dh116.physics.routing_perception import RoutingGuideEvidence
    from dh116.rl.routing import _RgbGuidePush

    evidence = RoutingGuideEvidence()
    guide = _RgbGuidePush(admission_reason='fixture_lookahead')
    center = np.zeros(3)
    axis = np.array([0., 1., 0.])
    left = -.25*axis
    right = -.043*axis
    wire = _belief_wire(np.linspace(-.13*axis,-.05*axis,18), None)
    for tick in range(1,4):
        evidence.update(wire,tick=tick,center=center,axis=axis,half_thickness=.002,
                        radial_clearance=.003,bore_load=.03,left=left,right=right,
                        guiding=False,calibrated_stub=(right,axis,.046,.0025))
        assert evidence.entry_ready == (tick == 3)
        assert not evidence.crossing_ready
        assert evidence.exposure_m is None
    assert guide.step(left,axis,axis,.08,(.9,.9),left_supported=True,rim_load=.03,
                      peg_intact=True,pad_axial=-.043,evidence=evidence)
    assert guide.occluded_probe
    assert guide.budget_m == .004
    assert evidence.transfer_m == 0.


def test_r51_virtual_guard_uses_current_and_projected_envelope_without_authorizing_motion():
    from dh116.rl.routing import _rgb_guide_fixture_limit

    assert _rgb_guide_fixture_limit([.00066,.00037,.00081])
    assert not _rgb_guide_fixture_limit([.00120,.00097,.00072])
    assert not _rgb_guide_fixture_limit([-.00002,.00014,.00030])
    assert not _rgb_guide_fixture_limit([.0002,float('nan'),.00025])
    assert not _rgb_guide_fixture_limit(None)


def test_r52_guide_detects_debounced_fixture_limit_and_only_real_feed_stalls():
    import numpy as np

    from dh116.rl.routing import _RgbGuidePush

    guide = _RgbGuidePush()
    near = np.array([.0008, .0006, .0005])
    far = np.array([.0033, .0031, .00255])
    assert guide.observe_right_feed(near, -.044, .0004, None) is None
    assert guide.observe_right_feed(far, -.0439, .0004, None) is None
    assert guide.observe_right_feed(near, -.0438, .0004, None) == 'fixture_lookahead'
    guide = _RgbGuidePush()
    for i in range(12):
        assert guide.observe_right_feed(far, -.044, 0., 'native_fixture_sdf') is None
    for i in range(8):
        assert guide.observe_right_feed(far, -.044+i*.00004, .0004, 'native_fixture_sdf') is None
    assert guide.observe_right_feed(far, -.04368, .0004, 'native_fixture_sdf') == 'positive_feed_stall'
    assert guide.observe_right_feed(far, -.045, -.0004, 'native_fixture_sdf') is None


def test_r52_guide_probe_regrips_and_exits_without_reusing_blind_budget():
    from types import SimpleNamespace

    import numpy as np

    from dh116.rl.routing import _RgbGuidePush

    axis = np.array([0., 1., 0.])
    wrist = -.2*axis
    guide = _RgbGuidePush(admission_reason='fixture_lookahead')
    evidence = SimpleNamespace(entry_ready=True, crossing_ready=False, rollback=False,
                               entry_source='optical_stub', transfer_m=0., source=None)

    def step(displacement, forces=(.9,.9)):
        return guide.step(wrist+displacement*axis, axis, axis, .08, forces, left_supported=True,
                          rim_load=.03, peg_intact=True, pad_axial=-.044, evidence=evidence)

    assert step(0.) and guide.budget_m == .004
    assert step(.0008) and step(.0008)
    assert step(.004)
    for _ in range(6):
        assert step(.004)
    assert guide.phase == 'regrip'
    assert guide.abort_reason == 'occluded_probe_no_independent_material_motion'
    assert not step(.004)
    assert guide.phase is None and not guide.sliding
    for _ in range(15):
        assert not step(.004)


def test_r52_guide_cannot_resume_forward_feed_after_unconfirmed_regrip():
    from types import SimpleNamespace

    import numpy as np

    from dh116.rl.routing import _RgbGuidePush

    axis = np.array([0., 1., 0.])
    guide = _RgbGuidePush(phase='regrip', attempted=True, regrip_windows=35)
    evidence = SimpleNamespace()
    assert not guide.step(np.zeros(3), axis, axis, .08, (.55, .61), left_supported=True,
                          rim_load=.04, peg_intact=True, pad_axial=-.044, evidence=evidence)
    assert guide.phase is None
    assert guide.recovery_required
    assert guide.abort_reason == 'right_regrip_timeout'


def test_r52_guide_short_occlusion_does_not_credit_exposure_or_survive_contradiction():
    import numpy as np

    from dh116.physics.routing_perception import RoutingGuideEvidence

    evidence = RoutingGuideEvidence()
    axis = np.array([0., 1., 0.])
    right = -.043*axis
    wire = _belief_wire(np.linspace(-.13*axis,-.05*axis,18), None)
    options = dict(center=np.zeros(3), axis=axis, half_thickness=.002, radial_clearance=.003,
                   bore_load=.02, left=-.25*axis, right=right, guiding=True,
                   calibrated_stub=(right,axis,.046,.0025))
    for tick in range(3):
        evidence.update(wire, tick=tick, **options)
    assert evidence.entry_ready
    evidence.update(None, tick=8, **options)
    assert evidence.entry_ready and evidence.exposure_m is None
    evidence.update(None, tick=9, **options)
    assert not evidence.entry_ready
    for tick in range(10,13):
        evidence.update(wire, tick=tick, **options)
    assert evidence.entry_ready
    evidence.update(None, tick=13, **dict(options,bore_load=.31))
    assert not evidence.entry_ready


def test_r53_shadow_admission_reports_full_overlap_without_advancing_primitives():
    from types import SimpleNamespace

    import numpy as np

    from dh116.rl.routing import _RgbGuidePush

    axis = np.array([0., 1., 0.])
    guide = _RgbGuidePush(admission_reason="fixture_lookahead")
    evidence = SimpleNamespace(entry_ready=True, crossing_ready=False, rollback=False,
                               entry_source="optical_stub", source=None)
    gates = dict(left_supported=True, rim_load=.03, peg_intact=True, pad_axial=-.044, evidence=evidence)
    assert guide.audit_candidate(axis, axis, .08, (.9, .9), **gates)
    assert guide.candidate_ready and all(guide.candidate_gates.values())
    assert not guide.attempted and guide.phase is None
    assert np.count_nonzero(guide.increment) == 0
    evidence.entry_ready = False
    for _ in range(3):
        guide.observe_right_feed(np.array([.00078,.00060,.00060]), -.044, 0., 'native_fixture_sdf')
    assert not guide.audit_candidate(axis, axis, .08, (.9, .9), **gates)
    assert guide.candidate_gates['wrist_blocked'] and not guide.candidate_gates['optical_entry']
    evidence.entry_ready = True
    gates["left_supported"] = False
    assert not guide.audit_candidate(axis, axis, .08, (.9, .9), **gates)
    assert not guide.candidate_gates["left_supported"]
    assert not guide.step(-.2*axis, axis, axis, .08, (.9, .9), **gates)


def test_route1_bore_approach_uses_independent_jaws_for_weak_and_overloaded_grip(monkeypatch):
    import numpy as np

    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['one_peg_one_bore']
    poses = np.array([[.72, -.06, .60, 1., 0., 0., 0.], [.72, .25, .69, 1., 0., 0., 0.]])
    q = np.array([.45, .265, .838, .15, .15, .15])
    lane = SingleLaneRoutingExpert(
        0, board, plan_board_route(board), start_mode='airborne', wire_length_m=1., wire_radius_m=.005,
        anchor_poses_wxyz=poses, initial_q_active=np.broadcast_to(q, (2, 6)).copy(), origin_xyz=np.zeros(3),
    )
    lane.rgb_control = lane.rgb_route1 = True
    lane.subgoal_idx = 1
    lane.stage = 'thread_send'
    lane.stage_enter_s = 1.
    lane.ledger.set_initial_anchors(.425, .900)
    lane.rgb_initial_air_pivot = np.zeros(3)
    lane.right_pinch_close_rad = q.copy()
    pads = {
        side: {'base_pos': pose[:3], 'base_rot': np.eye(3), 'active_q_rad': q,
               'pocket': pose[:3], 'pinch_mid': pose[:3],
               'thumb': pose[:3] + [.010, 0., 0.], 'index': pose[:3] - [.010, 0., 0.]}
        for side, pose in zip(('left', 'right'), poses)
    }
    contacts = {'fixture_loads_n': {}, 'left_total_n': .8, 'right_thumb_n': .58, 'right_index_n': .62}
    wire = np.column_stack((np.full(81, .70), np.linspace(-.60, .40, 81), np.full(81, .60)))
    monkeypatch.setattr(lane, '_bore_staging_pockets',
                        lambda *args, **kwargs: (np.array([.65, .30, .57]), np.array([.7, -.06, .60])))

    pads['right']['pinch_mid'] = poses[1,:3] + [0., .004, -.009]
    lane.cmd_pos[1] += [0., -.040, .050]
    loaded_contacts = dict(contacts, right_thumb_n=1.55, right_index_n=1.55)
    start_pos, _, _ = lane.step(1.0, wire, pads, loaded_contacts,
                                observed_nodes=wire, observed_bores=lane.bores_by_id)
    startup_motion = start_pos[1]-poses[1,:3]
    assert abs(startup_motion @ board.bores[0].bore.frame[:,1]) <= 1.e-10
    assert np.linalg.norm(startup_motion) <= .0012
    np.testing.assert_allclose(lane.rgb_send_contact_pivot, [0., .004, -.009], atol=1.e-10)

    pos, _, target = lane.step(1.30, wire, pads, contacts, observed_nodes=wire, observed_bores=lane.bores_by_id)
    assert lane.stage == 'thread_send'
    assert pos[1, 2] < poses[1, 2]
    measured_center = poses[1,:3] + lane.rgb_send_contact_pivot
    commanded_center = pos[1]+lane.cmd_rot[1]@lane.rgb_send_contact_pivot
    assert np.linalg.norm(commanded_center-measured_center) <= .0012*.58 + 1.e-10
    assert np.all(target[1, 1:3]>q[1:3])
    assert np.all(target[1, 1:3]-q[1:3]<=.004)
    previous = target[1].copy()
    contacts['right_thumb_n'] = 1.88
    contacts['right_index_n'] = 6.
    _, _, target = lane.step(1.30+1./60., wire, pads, contacts,
                             observed_nodes=wire, observed_bores=lane.bores_by_id)
    assert target[1, 1] >= previous[1]-.0005
    assert .0012 <= previous[2]-target[1, 2] <= .00351

    from dh116.rl.routing import _route1_air_regrasp_station

    assert _route1_air_regrasp_station(1., .0125, .044, False) == pytest.approx(.925)
    assert _route1_air_regrasp_station(1., .0125, .005, True) == pytest.approx(.9125)
    lane.rgb_air_regrasp_pivot = np.array([.01, .02, .03])
    lane.ledger.right_station_m = _route1_air_regrasp_station(1., .0125, .009, True)
    lane.completed_pegs = ['peg_0']
    lane._enter('thread_send', 1.4, pads)
    lane.step(1.70, wire, pads, contacts, observed_nodes=wire, observed_bores=lane.bores_by_id,
              observed_pegs=lane.pegs_by_id)
    assert lane._registered_send_station() == pytest.approx(.900)
    assert lane.send_approach_by_bore['bore_0']['free_tail_m'] == pytest.approx(.100)
    assert lane.send_peg_lower_s is None  # The tabletop coplanar stage never ran.

    lane.rgb_air_regrasp_pivot = None
    lane.rgb_initial_air_pivot = np.zeros(3)
    lane._enter('thread_send',2.0,pads)
    contacts.update(left_total_n=9.5,right_thumb_n=1.2,right_index_n=1.3)
    for age in (.0,.84,.85,.8667):
        if age:
            lane.cmd_pos[1] = poses[1,:3] + [.035,.030,.035]
        command, rotation, _ = lane.step(2.+age,wire,pads,contacts,
                                           observed_nodes=wire,observed_bores=lane.bores_by_id,
                                           observed_pegs=lane.pegs_by_id)
        assert np.linalg.norm(command[1]-poses[1,:3]) <= .001201
    assert lane.send_staged
    np.testing.assert_allclose(lane.send_r_pocket_cmd,pads['right']['pinch_mid'],atol=1.e-6)



def test_route1_planned_air_regrasp_commits_tactile_station_before_send():
    import numpy as np
    from dh116.env.routing import preset_routing_boards
    from dh116.rl.routing import SingleLaneRoutingExpert, plan_board_route

    board = preset_routing_boards()['one_peg_one_bore']
    wire = np.column_stack((np.full(81, .51), np.linspace(-.53, .47, 81), np.full(81, .56)))
    poses = np.array([np.r_[wire[34], 1.,0.,0.,0.], np.r_[wire[72], 1.,0.,0.,0.]])
    q = np.array([.45,.265,.838,.15,.15,.15])
    lane = SingleLaneRoutingExpert(
        0, board, plan_board_route(board), start_mode='airborne', wire_length_m=1., wire_radius_m=.005,
        anchor_poses_wxyz=poses, initial_q_active=np.broadcast_to(q,(2,6)).copy(), origin_xyz=np.zeros(3),
    )
    lane.rgb_control = lane.rgb_route1 = True
    lane.rest_material_s = np.linspace(0.,1.,81)
    lane.rgb_ei_nm2, lane.ledger.left_station_m, lane.ledger.right_station_m = .009, .425, .925
    lane.subgoal_idx = 1
    lane.completed_pegs = ['peg_0']
    lane.rgb_air_regrasp_plan = {'status':'active', 'tip_before_m':wire[-1].copy()}
    pads = {
        side: {'base_pos': pose[:3], 'base_rot': np.eye(3), 'active_q_rad':q,
               'pocket': pose[:3], 'pinch_mid':pose[:3],
               'thumb':pose[:3]+[.01,0.,0.], 'index':pose[:3]-[.01,0.,0.]}
        for side,pose in zip(('left','right'),poses)
    }
    contacts = {'fixture_loads_n':{'peg_0':.11}, 'left_total_n':2.0,
                'right_thumb_n':1.65, 'right_index_n':1.62}
    lane._enter('regrasp_and_recover', 1., pads)
    lane.step(3.18,wire,pads,contacts,observed_nodes=wire,observed_bores=lane.bores_by_id,
              observed_pegs=lane.pegs_by_id)
    assert not lane.ledger.planned_release_active
    assert lane.rgb_recovery_wait_s == pytest.approx(1/60.)
    contacts['left_total_n'] = 6.
    for tick in range(8):
        now=3.2+tick/60.
        lane.rgb_air_arc_evidence=(now,True)
        lane.rgb_air_peg_observation=(now,True)
        lane.step(now, wire, pads, contacts, observed_nodes=wire, observed_bores=lane.bores_by_id,
                  observed_pegs=lane.pegs_by_id)
    assert lane.stage == 'thread_send'
    event=lane.ledger.handoff_events[-1]
    assert event['kind'] == 'planned_air_upstream_regrasp'
    assert event['pre_right_station_m'] == pytest.approx(.925)
    assert event['post_right_station_m'] == pytest.approx(.900)
    assert lane._registered_send_station() == pytest.approx(.900)
    assert lane.rgb_air_regrasp_plan['anchor_epoch'] == 1
    np.testing.assert_allclose(lane.rgb_air_regrasp_pivot, np.zeros(3))


def test_r58_qualification_rejects_legacy_camera_for_candidate_c_weights():
    from dh116.env.cameras import routing_wide_stereo_calibration
    from dh116.rl.qualification import require_routing_stereo_calibration

    calibration, profile = routing_wide_stereo_calibration()
    assert require_routing_stereo_calibration(profile, calibration) == calibration.sha256
    with pytest.raises(ValueError, match='calibration'):
        require_routing_stereo_calibration(dict(profile, calibration_sha256='0'*64), calibration)



def test_r58_replay_capture_balances_rare_manipulation_phases():
    import numpy as np
    from dh116.env.routing_stereo_replay import replay_ticks

    stages = np.array(['pickup_descend']*120 + ['airborne_power_wrap']*120
                      + ['route_peg']*80 + ['thread_send']*30 + ['thread_bypass']*14
                      + ['thread_receive']*10)
    selected = replay_ticks(stages, 24)
    assert len(selected) == len(set(selected)) == 24
    assert set(np.unique(stages[selected], return_counts=True)[1]) == {4}



def test_r58_clear_view_peg_fuses_cylinder_axial_extent_and_optical_transverse_center():
    import numpy as np

    from dh116.physics.routing_perception import RoutingFixtureScan, RoutingPegEstimate, RoutingStereoEstimate

    scan = RoutingFixtureScan(('bore_0',), fuse_peg_transverse=True)
    dense = RoutingPegEstimate(np.array([[.26,.161,.572],[.57,.161,.572]]),
                               np.array([1.,0.,0.]), True, confidence=.9,
                               epipolar_error_px=0., stereo_support=.8)
    optical = RoutingPegEstimate(np.array([[.30,.177,.579],[.57,.177,.579]]),
                                  np.array([1.,0.,0.]), True, confidence=.98,
                                  epipolar_error_px=.6, stereo_support=.65)
    scan.dense_frames.extend([(dense,)]*6)
    for _ in range(6):
        scan.observe(RoutingStereoEstimate(None, (), 'canonical-rig', optical))
    locked = scan.seal()
    np.testing.assert_allclose(locked.peg.endpoints_m, [[.26,.177,.579],[.57,.177,.579]])
    assert locked.dense_pegs == (locked.peg,)



def test_r58_scan_recovers_an_unsupported_bore_from_one_bilateral_exposure():
    from dataclasses import replace

    import numpy as np
    from dh116.physics.routing_perception import RoutingBoreEstimate, RoutingFixtureScan

    raw = RoutingBoreEstimate('bore_0', center_m=np.array([.51,.48,.575]),
                              axis_xyz=np.array([0.,1.,0.]), valid=True, confidence=.95,
                              reprojection_rms_px=.4, stereo_support=0.)
    gained = replace(raw, stereo_support=.60)
    assert RoutingFixtureScan.supports_bore(gained)
    assert not RoutingFixtureScan.supports_bore(raw)
    recovered, = RoutingFixtureScan.prefer_supported_bores((raw,), (gained,))
    assert recovered is gained
    kept, = RoutingFixtureScan.prefer_supported_bores((gained,), (replace(gained, stereo_support=.80),))
    assert kept is gained
    missing, = RoutingFixtureScan.prefer_supported_bores((raw,), (replace(gained, reprojection_rms_px=1.2),))
    assert missing is raw



def test_r58_short_peg_can_lock_from_repeatable_bilateral_endpoints_without_dense_consensus():
    import numpy as np

    from dh116.physics.routing_perception import RoutingFixtureScan, RoutingPegEstimate, RoutingStereoEstimate

    scan = RoutingFixtureScan(('bore_0',), allow_short_optical_peg=True)
    scan.dense_frames.extend([(), (), ()])
    peg = RoutingPegEstimate(np.array([[.421,.175,.579],[.519,.175,.579]]),
                              np.array([1.,0.,0.]), True,confidence=.97,
                              epipolar_error_px=.4, stereo_support=.63)
    for _ in range(10):
        scan.observe(RoutingStereoEstimate(None, (), 'canonical-rig', peg))
    lock = scan.seal()
    assert lock.pegs_ready(1, require_dense=True)
    assert not lock.pegs_ready(2, require_dense=True)
    assert lock.peg.reason == 'locked_short_optical_peg_consensus'
    assert lock.dense_pegs == ()


def test_r59_independent_front_plane_survives_an_empty_peg_fit():
    import numpy as np
    from dh116.physics.routing_perception import RoutingFixtureScan

    scan = RoutingFixtureScan(())
    for x in (.421, .422, .420, .423, .419, .61):
        scan.observe_front_plane(x)
    locked = scan.seal()
    assert locked.dense_pegs == ()
    assert .425 <= locked.board_front_x_m <= .432


def test_r60_front_plane_uses_the_full_visible_face_beneath_a_top_strip():
    import numpy as np

    from dh116.physics.routing_perception import fit_routing_fixture_cloud

    rng = np.random.default_rng(60)
    def cloud(x, y, z, count):
        return rng.uniform((x[0], y[0], z[0]), (x[1], y[1], z[1]), (count, 3))

    points = np.concatenate((
        cloud((.2,.9),(-.5,.6),(.299,.301),1800),
        cloud((.418,.422),(-.31,.61),(.42,.77),750),
        cloud((.271,.277),(-.35,.67),(.79,.84),450),
    ))
    front = []
    diagnostic = {}
    fit_routing_fixture_cloud(points, max_pegs=1, max_peg_length_m=.14,
                              bore_centers=[np.array([.49,.48,.575])],
                              front_plane=front.append, visible_face=True, plane_diagnostic=diagnostic)
    assert len(front) == 1 and abs(front[0]-.420) < .004
    assert diagnostic['status'] == 'accepted'
    assert diagnostic['height_m'] > .23


def test_r60_ribbon_preserves_transverse_evidence_under_a_depth_spike():
    import numpy as np

    from dh116.physics.routing_perception import solve_routing_wire_banded

    prior = np.column_stack((np.zeros(21), np.arange(21)*.01, np.ones(21)))
    vision = prior.copy()
    vision[8:13, 0] += .008
    vision[8:13, 2] += .040
    rays = np.tile([0., 0., 1.], (21, 1))
    anchor = {0: prior[0], 5: prior[5]}
    position, _ = solve_routing_wire_banded(
        prior, vision, np.ones(21), rays, anchor, .01,
        axial_precision=np.full(21,.025),
    )
    assert np.allclose(position[[0,5]], prior[[0,5]])
    assert position[10,0] > .004
    assert abs(position[10,2]-1.) < .010


def test_r60_ribbon_recaptures_coherent_depth_and_clears_on_unstable_grasp():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = BandedRoutingWire(1., 81, np.array([-.2, 0., 0.]))
    reference = np.array([.10, 0., 0.])
    tip = np.array([.07, .002, 0.])
    grip = np.zeros(3)
    ray = tip - tracker.camera_origin
    ray /= np.linalg.norm(ray)
    for tick in (1, 2):
        adjusted, mode = tracker._ribbon_tip(tip, reference, grip, .10, tick=tick)
        assert mode == 'axial_outlier_downweighted'
        assert np.linalg.norm(np.cross(adjusted - tip, ray)) < 1.e-10
        assert abs((adjusted - reference) @ ray) < .004
    adjusted, mode = tracker._ribbon_tip(tip, reference, grip, .10, tick=3)
    assert mode == 'coherent_depth_reacquired'
    assert np.array_equal(adjusted, tip)
    tracker.update(None, tick=4, grasps={'left':grip, 'right':grip}, anchor_stable=False)
    assert not tracker.ribbon_depth_innovations



def test_r61_optical_peg_is_authoritative_despite_incompatible_dense_cylinder():
    import numpy as np
    from dataclasses import replace
    from dh116.physics.routing_perception import RoutingFixtureScan, RoutingPegEstimate, RoutingStereoEstimate

    axis = np.array([1., 0., 0.])
    ends = np.array([[.42, .175, .578], [.52, .175, .578]])
    optical = RoutingPegEstimate(ends, axis, True, reason='observed_markerless_v9',
                                 confidence=.98, epipolar_error_px=.65, stereo_support=.82)
    dense = replace(optical, endpoints_m=ends + [-.001, .02677, 0.], reason='dense_stereo_cylinder')
    scan = RoutingFixtureScan(('bore_0',), fuse_peg_transverse=True)
    scan.dense_frames.extend([(dense,)] * 6)
    for _ in range(17):
        scan.observe(RoutingStereoEstimate(None, (), 'r61', optical))
    lock = scan.seal()
    assert lock.peg.temporal_samples == 17
    np.testing.assert_allclose(lock.peg.center_m, optical.center_m)
    assert lock.pegs_ready(1, require_dense=True)
    assert lock.pegs_for_control(1)[0] is lock.peg
    np.testing.assert_allclose(lock.dense_pegs[0].center_m, dense.center_m)


def test_r61_bore_lock_preserves_consensus_without_bilateral_rim_evidence():
    import numpy as np
    from dh116.physics.routing_perception import RoutingBoreEstimate, RoutingFixtureScan, RoutingStereoEstimate

    center = np.array([.496, .48, .575])
    bore = RoutingBoreEstimate('bore_0', center_m=center, axis_xyz=np.array([0., 1., 0.]),
                              valid=True, confidence=.99, reprojection_rms_px=.24, stereo_support=.82)
    scan = RoutingFixtureScan(('bore_0',))
    empty = np.empty((0, 3))
    for _ in range(6):
        scan.observe(RoutingStereoEstimate(None, (bore,), 'r61'))
        scan.observe_cloud(empty)
    # One matching arc is not a multi-frame replacement for optical consensus.
    scan.observe_bore_rim(bore, center + [-.009, 0., -.005])
    np.testing.assert_allclose(scan.seal().bores[0].center_m, center)
    confirmed = RoutingFixtureScan(('bore_0',))
    refined = center + [.002, 0., -.001]
    for _ in range(6):
        confirmed.observe(RoutingStereoEstimate(None, (bore,), 'r61'))
        confirmed.observe_bore_rim(bore, refined)
    np.testing.assert_allclose(confirmed.seal().bores[0].center_m, refined)


def test_r62_bore_matcher_accepts_an_asymmetric_fixture_without_shape_metadata():
    import cv2
    import numpy as np
    from dh116.env.cameras import routing_wide_stereo_calibration
    from dh116.physics.routing_perception import _RectifiedPair, refine_routing_bore_rim

    calibration, _ = routing_wide_stereo_calibration()
    pair = _RectifiedPair(calibration)
    center = np.array([.515, .48, .575])
    pixels = pair.project(center[None])[:, 0] - .5
    y, x = np.mgrid[:30, :32]
    mask = (((x > 3) & (x < 13) & (y > 5) & (y < 24))
            | ((x > 12) & (y > 11) & (y < 19) & (x < 27)))
    template = cv2.GaussianBlur((.08 + .48 * mask + .12 * mask * np.sin(.7*x+y)).astype(np.float32),
                                (5, 5), .8)
    images = [cv2.warpAffine(template, np.array([[1., 0., u-16], [0., 1., v-15]]), (1280, 720))
              for u, v in pixels]
    ray = center - pair.poses[0][:3, 3]
    biased = center - .006 * ray / np.linalg.norm(ray)
    refined = refine_routing_bore_rim(pair, images, biased)
    assert refined is not None
    assert np.linalg.norm(refined - center) < .003
    assert refine_routing_bore_rim(pair, (images[0], np.zeros_like(images[1])), biased) is None


def test_r62_clamped_span_ei_and_free_suspension_force_rejection():
    import numpy as np
    from dh116.physics.routing_perception import RoutingEIProbe
    from dh116.rl.cosserat_fgn import estimate_suspended_ei

    length, force = .43, .54
    for ei in (.009, .003):
        t = np.linspace(0., 1., 81)
        sag = force * length**4 / (384. * ei)
        nodes = np.column_stack((np.full_like(t, .48), length*t, .57 - sag*16.*(t*(1.-t))**2))
        locked = estimate_suspended_ei(np.full(12, length), np.full(12, sag),
                                      np.full(12, force*length), support='bimanual')
        np.testing.assert_allclose(locked, ei, rtol=.01)
        eye = np.array([1.4, -.05, 1.35])
        probe = RoutingEIProbe(.30, .0125, wire_length_m=1., nominal_weight_n=force, camera_origin=eye,
                               settle_windows=40)
        noisy_depth = eye+(nodes-eye)*(1.0+.020*np.sin(12.*t[:, None]))
        wire = _belief_wire(noisy_depth,noisy_depth[-1])
        assert probe._bimanual_sample(wire, (nodes[0],nodes[-1]), (.2, 1.2), 0) is None
        assert probe.reason == 'suspension_gravity_imbalance'
        for tick in range(1, 40):
            result = probe.observe(None, 71, None, tick=tick, left_index=36,
                                   vertical_loads_n=(force/2., force/2.),
                                   optical_wire=wire, anchors_m=(nodes[0], nodes[-1]))
            assert result is None
        for tick in range(40, 59):
            result = probe.observe(None, 71, None, tick=tick, left_index=36,
                                   vertical_loads_n=(force/2., force/2.),
                                   optical_wire=wire, anchors_m=(nodes[0], nodes[-1]))
        np.testing.assert_allclose(result, ei, rtol=.02)


def test_r62_table_intersection_and_epipolar_fisher_limit_cases():
    import numpy as np
    from dh116.physics.routing_perception import project_routing_table_rays, routing_epipolar_information

    eye = np.array([0., 0., 1.])
    points = np.array([[.4, .2, .2], [.6, .2, .2]])
    np.testing.assert_allclose(project_routing_table_rays(points, eye, .3), eye + .875*(points-eye))
    tangent = np.array([[1., 0.], [1., 1.], [0., 1.]])
    np.testing.assert_allclose(routing_epipolar_information(tangent), [0., .5, 1.])


def test_r63_airborne_scan_rejects_opposite_endpoint_and_uses_visible_distal_arc():
    import numpy as np
    from dh116.physics.routing_perception import routing_airborne_scan_tip

    points = np.column_stack((np.full(33, .5), np.linspace(-.40, .44, 33), np.full(33, .60)))
    right = np.array([.5, .35, .60])
    observed = _belief_wire(points, points[0])
    ordered = routing_airborne_scan_tip(observed, right, [0., 1., 0.])
    assert ordered.tip_valid and ordered.tip_source == 'stereo_distal_endpoint'
    np.testing.assert_allclose(ordered.tip_m, points[-1])


def test_r63_bore_refines_foreground_when_center_is_unmatchable():
    import cv2
    import numpy as np
    from dh116.env.cameras import routing_wide_stereo_calibration
    from dh116.physics.routing_perception import _RectifiedPair, refine_routing_bore_rim

    pair = _RectifiedPair(routing_wide_stereo_calibration()[0])
    center = np.array([.515, .48, .575])
    pixels = pair.project(center[None])[:, 0] - .5
    z, x = np.mgrid[-17:18, -17:18]
    texture = 0.5 + 0.19*np.cos(.65*x + .36*z) + 0.17*np.sin(.85*z - .41*x)
    opening = (abs(x) < 4) & (abs(z) < 5)
    appearances = [cv2.GaussianBlur(np.where(opening, fill, texture).astype('float32'), (3, 3), .55)
                   for fill in (.04, .09)]
    images = [cv2.warpAffine(img, np.array([[1., 0., u-17], [0., 1., v-17]]), (1280, 720))
              for img, (u, v) in zip(appearances, pixels)]
    ray = center - pair.poses[0][:3, 3]
    biased_center = center + .005*ray/np.linalg.norm(ray)
    refined = refine_routing_bore_rim(pair, images, biased_center)
    assert refined is not None
    assert np.linalg.norm(refined - center) < .002


def test_r64_hermite_gravity_fit_removes_nonzero_grasp_end_slopes():
    import numpy as np
    from dh116.physics.routing_perception import _fit_routing_gravity_sag

    t = np.linspace(.15, .85, 31)
    shape = 16.*(t*(1.-t))**2
    left, right = -.10, .06
    arch = .43*(left*t*(1.-t)**2-right*t**2*(1.-t))
    for sag in (.0048, .0144):
        inferred, residual = _fit_routing_gravity_sag(t, arch+sag*shape, .43, (left,right))
        np.testing.assert_allclose(inferred, sag, rtol=1.e-8)
        assert residual < 1.e-9


def test_r64_closer_handoff_band_requires_a_grasp_connected_lifted_arc():
    import numpy as np
    from dh116.physics.routing_perception import routing_lifted_arc_support

    grasp = np.array([.58,.14,.40])
    y = np.array([.01,.015,.020,.025,.030,.04,.08,.12,.14])
    ribbon = np.column_stack((np.full_like(y,.58), y, .35 + .05*(y-.01)/.13))
    ids = np.zeros(len(y), dtype=int)
    assert not routing_lifted_arc_support(ribbon, ids, grasp, -.02, .35).any()
    assert routing_lifted_arc_support(ribbon, ids, grasp, .01, .35).sum() >= 4
    ids[-2:] = 1
    assert not routing_lifted_arc_support(ribbon, ids, grasp, .01, .35).any()


def test_r64_settling_uses_robust_drift_instead_of_single_frame_peak_to_peak():
    from dh116.physics.routing_perception import _routing_midspan_is_settled

    noisy_hold = [.006, .0061, .0060, .0062, .0092, .0060, .0059, .0061, .0062, .0061]
    assert _routing_midspan_is_settled(noisy_hold)
    assert not _routing_midspan_is_settled([.005+.00024*i for i in range(10)])


def test_r65_joint_fk_hermite_fit_uses_interior_arc_without_endpoint_derivatives():
    import numpy as np
    from dh116.physics.routing_perception import _fit_routing_fk_suspension, _routing_wrist_arch

    t = np.linspace(.17, .83, 27)
    length = .43
    slopes = np.array([-.050, .050])
    for sag in (.005, .015):
        height = _routing_wrist_arch(t, length, slopes) + sag*16*(t*(1-t))**2
        height[[0, 1, -2, -1]] += [-.004,.004,.004,-.004]
        fit, residual, fitted = _fit_routing_fk_suspension(t,height,length,slopes)
        assert abs(fit-sag) < .0008
        assert residual < .0007
        np.testing.assert_allclose(fitted, slopes, atol=.012)


def test_r65_sparse_lifted_arc_registration_requires_visible_bracketing():
    import numpy as np
    from dh116.physics.routing_perception import routing_lifted_arc_support

    ribbon = np.array([[.59,-.008,.353],[.59,.003,.361],[.59,.014,.367],
                       [.59,.024,.373],[.59,.096,.395]])
    ids = np.ones(len(ribbon),dtype=int)
    grip = np.array([.59,.130,.400])
    assert not routing_lifted_arc_support(ribbon,ids,grip,0.,.350).any()
    result = routing_lifted_arc_support(ribbon,ids,grip,0.,.350,half_band_m=.026,bracket=True)
    np.testing.assert_array_equal(result,[True,True,True,True,False])
    assert not routing_lifted_arc_support(ribbon,ids,grip,-.012,.350,half_band_m=.026,bracket=True).any()


def test_r68_distal_stub_droops_and_admits_nearby_fresh_optical_tip_height():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = BandedRoutingWire(1.,81,[1.45,.05,1.35])
    grip = np.array([.52,.09,.55])
    direction = np.array([0.,1.,0.])
    weights = dict(ei_nm2=.009, weight_per_m=.539)
    predicted, accepted = tracker._send_distal_geometry(grip,direction,72,None,**weights)
    assert not accepted
    np.testing.assert_allclose(predicted[0],grip)
    np.testing.assert_allclose(grip[2]-predicted[-1,2], .539*.100**4/(8*.009), atol=1.e-6)
    optical = grip + [0.,.099,-.005]
    observed, accepted = tracker._send_distal_geometry(grip,direction,72,optical,**weights)
    assert accepted
    assert abs(observed[-1,2]-optical[2]) < .001
    _, accepted = tracker._send_distal_geometry(grip,direction,72,grip+[0.,.030,.036],**weights)
    assert not accepted


def test_r69_causal_continuation_caps_unverified_material_station():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = BandedRoutingWire(1.,81,[1.45,.05,1.35])
    center = np.zeros(3)
    axis = np.array([0.,1.,0.])
    old = np.array([.001,-.050,0.])+np.arange(14)[:,None]*.0125*axis
    continuation = tracker._accept_bore_distal(old,center,axis,.007,None,verified_overhang_m=.1034)
    assert continuation is not None
    np.testing.assert_allclose(continuation[0],old[0])
    np.testing.assert_allclose(tracker.bore_continuation_exposure_m,.0464,atol=1.e-9)
    assert tracker.bore_continuation_lower_m <= tracker.bore_continuation_exposure_m
    assert tracker.bore_continuation_lower_m >= .026


def test_r69_capping_exit_exposure_preserves_the_registered_material_association():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = BandedRoutingWire(1.,81,[1.45,.05,1.35])
    frame = dict(left_station_m=.425,right_station_m=.837,right_fk=np.zeros(3),
                 exit_axis=np.array([0.,1.,0.]),right_rotation=np.eye(3),
                 verified_overhang_m=.1034,anchor_epoch=3)
    tracker._send_constraint(frame,{'right':np.zeros(3)},31)
    assert tracker.send_indices['right'] == 67


def test_r71_bilateral_pixel_fit_corrects_a_downward_cantilever_and_rejects_one_eye():
    import numpy as np
    from dh116.physics.routing_cantilever import cantilever_curve, fit_bilateral_cantilever

    grip = np.array([0.,0.,1.])
    horizontal = np.array([0.,1.,0.])
    k = np.array([[420.,0.,150.],[0.,420.,140.],[0.,0.,1.]])
    projection = np.stack((np.c_[k,np.zeros(3)],np.c_[k,[-67.2,0.,0.]]))
    expected = np.array([.10,.97,-.20]); expected /= np.linalg.norm(expected)
    values = cantilever_curve(grip,expected,.10,np.linspace(.15,1.,50),.009,.54)
    probabilities = np.zeros((2,300,320),np.uint8)
    tips = np.zeros_like(probabilities)
    yy,xx = np.ogrid[:300,:320]
    for eye,p in enumerate(projection):
        pixels = values@p[:,:3].T+p[:,3]
        uv = pixels[:,:2]/pixels[:,2:]
        for x,y in np.rint(uv).astype(int):
            probabilities[eye,y-1:y+2,x-1:x+2] = 255
        x,y = uv[-1]
        tips[eye] = (255.*np.exp(-.5*((xx-x)**2+(yy-y)**2))).astype(np.uint8)
    curve,angles,accepted = fit_bilateral_cantilever(
        grip,horizontal,.10,.009,.54,projection,probabilities,count=8,tip_maps=tips)
    assert accepted
    assert np.linalg.norm(curve[-1]-values[-1]) < .004
    no_right = probabilities.copy(); no_right[1] = 0
    degraded,_,accepted = fit_bilateral_cantilever(
        grip,horizontal,.10,.009,.54,projection,no_right,count=8)
    assert not accepted
    np.testing.assert_allclose(degraded,cantilever_curve(grip,horizontal,.10,np.linspace(0,1,9),.009,.54))


def test_r71_upstream_tangent_and_rigid_tip_transport_preserve_the_short_stub():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from dh116.physics.routing_cantilever import cantilever_tangent, transport_cantilever

    grip = np.array([.55,.35,.57])
    upstream = grip - np.arange(1,6)[:,None]*[0.,.011,-.003]
    tangent = cantilever_tangent(upstream[::-1],grip,[0.,1.,0.])
    assert tangent[2] < -.18
    previous = np.array([grip, grip+[0.,.08,-.02]])
    rot = Rotation.from_euler('z',15,degrees=True).as_matrix()
    moved = transport_cantilever(previous,grip,np.eye(3),grip+[.01,0.,0.],rot)
    np.testing.assert_allclose(moved[0],grip+[.01,0.,0.])
    np.testing.assert_allclose(moved[1]-moved[0],rot@(previous[1]-grip))


def test_live_cantilever_lengths_terminate_before_a_stationary_extension():
    import numpy as np

    from dh116.physics.routing_cantilever import (
        cantilever_pixel_evidence, cantilever_send_tangent, fit_live_cantilever,
    )

    grip = np.array([0.,0.,1.])
    tangent = cantilever_send_tangent(
        grip-np.array([[.010,.035,-.003],[.020,.065,-.006]]),grip,(0.,1.,0.),(0.,1.,0.))
    assert abs(tangent[0]) < .03 and tangent[2] < -.05
    projection = np.array([[[440.,0.,80.,x],[0.,440.,48.,0.],[0.,0.,1.,0.]]
                           for x in (-25.,25.)])
    rgb = np.zeros((2,128,160),dtype=np.uint8)
    static,wire = rgb.copy(),rgb.copy()
    for eye,x in enumerate((55,105)):
        wire[eye,47:101,x-2:x+3] = 252
        static[eye,84:101,x-2:x+3] = 120
        rgb[eye,84:101,x-2:x+3] = 120
        rgb[eye,47:84,x-2:x+3] = 125
    evidence = cantilever_pixel_evidence(wire,rgb,static)
    assert np.all(evidence[:,55,:].max(axis=1) > .7)
    assert np.all(evidence[:,94,:].max(axis=1) < .45)
    curve, fit, accepted = fit_live_cantilever(
        grip,np.array([0.,1.,0.]),.110,.009,0.,projection,evidence,count=8)
    assert accepted and abs(fit[2]-.08) < .010
    assert abs(curve[-1,0]) < .006
    unseen, carried, accepted = fit_live_cantilever(
        grip,np.array([0.,1.,0.]),.110,.009,0.,projection,None,count=8,previous=fit)
    assert not accepted and carried[2] == fit[2] and abs(unseen[-1,0]) < .001


def test_inline_ei_peg_ray_rejection_and_settled_curve_consensus():
    import numpy as np

    from dh116.physics.routing_perception import _routing_peg_clear_ei_rays, _routing_ei_temporal_curve

    camera = np.array([1., 0., .5])
    points = np.array([[0., 0., .5], [0., .10, .5], [.75, 0., .5]])
    peg = (np.array([.25, 0., .49]), np.array([.25, 0., .51]))
    np.testing.assert_array_equal(_routing_peg_clear_ei_rays(points, camera, peg), [False, True, True])
    stations = np.arange(.175, .851, .025)
    truth = .006 * 16. * (stations*(1.-stations))**2
    frames = [(stations, truth.copy()) for _ in range(5)]
    assert _routing_ei_temporal_curve(frames) is None
    frames.extend([(stations, truth+.012), (stations[::2], truth[::2]-.01)])
    actual_t, actual_deflection = _routing_ei_temporal_curve(frames)
    np.testing.assert_allclose(actual_t, stations)
    np.testing.assert_allclose(actual_deflection, truth)


def test_r76_hanging_arc_keeps_steep_distal_direction_when_table_tangent_is_horizontal():
    import numpy as np
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = BandedRoutingWire(1.,81,[1.45,.05,1.35])
    anchor = np.array([.61,-.06,.76])
    axis = np.array([0.,1.,0.])
    prior = anchor + np.linspace(-.5,.5,81)[:,None]*axis
    direction = np.array([0.,.11,-np.sqrt(1.-.11**2)])
    distal = anchor + np.linspace(.025,.50,39)[:,None]*direction
    proximal = anchor + np.linspace(.03,.25,14)[:,None]*[0.,-.8,-.6]
    estimate = _belief_wire(np.vstack((proximal,distal[:19],distal[20:])),distal[-1],
                            fragments=np.repeat([0,1,2],[14,19,19]))
    fitted = tracker._hanging_distal_arc(estimate,anchor,prior,40,axis)
    assert fitted is not None and fitted[2]
    np.testing.assert_allclose(fitted[0][-1],distal[-1],atol=.015)


def test_r79_tabletop_ei_can_identify_signed_net_gravity_from_a_bimanual_span():
    import numpy as np
    from dh116.physics.routing_perception import RoutingEIProbe

    length, expected, total = .35, .006, .18
    t = np.linspace(0., 1., 41)
    sag = total * length**3 / (384. * expected)
    arc = np.column_stack((np.zeros_like(t), length*t, .55 - sag*16*(t*(1-t))**2))
    wire = _belief_wire(arc, arc[-1])
    for supported in (False, True):
        probe = RoutingEIProbe(.30, .0125, nominal_weight_n=total)
        for tick in range(15):
            result = probe.observe(None, 40, -.01, tick=tick, left_index=0,
                                   vertical_loads_n=(.19, -.01), optical_wire=wire,
                                   anchors_m=(arc[0], arc[-1]), signed_support=supported)
        if supported:
            assert result is not None and abs(result/expected - 1.) < .05
        else:
            assert result is None and probe.reason == 'bimanual_vertical_load_unavailable'


def _r208_tip_observation(offset, *, disparity_y=2, confidence=210, active=True):
    import numpy as np
    camera = np.array([[500.,0.,64.,0.],[0.,500.,64.,0.],[0.,0.,1.,0.]])
    projection = np.stack([camera, camera.copy()])
    projection[1,0,3] = -25.
    grip = np.array([0., offset*.002, 1.])
    crops = []
    for x, y in ((64,103+offset), (39,103+offset+disparity_y)):
        prob = np.zeros((144,144), np.uint8)
        tip = np.zeros_like(prob)
        prob[y-16:y+1,x] = 200
        tip[y,x] = confidence
        crops.append((np.zeros((3,144,144),np.uint8), prob, tip, np.zeros_like(prob), np.zeros(2)))
    return dict(right_fk=grip, right_rotation=np.eye(3), exit_axis=np.eye(3)[1],
                projection=projection, distal_crops=crops, tr_active=active)


def _r208_tip_step(track, tick, frame):
    import numpy as np
    grip = frame['right_fk']
    beam = np.linspace(grip, grip+.081*frame['exit_axis'], 10)
    audit = {}
    track.step(tick, frame, None, beam, .081, audit)
    return audit


def test_r208_medium_requires_four_frames_and_new_motion_to_renew():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    track = TabletopTipTrack()
    for tick in range(4):
        frame = _r208_tip_observation(tick)
        frame['distal_crops'][0][0][:] = tick*80
        audit = _r208_tip_step(track, tick, frame)
        row = audit['pairs'][0]
        assert audit['appearance_weight']==0. and row['medium'] and not row['strong']
        assert row['epi_px']==2. and row['reproj_px']==pytest.approx(1.)
        assert row['support_frames']==tick+1 and audit['trusted']==(tick==3)
    assert audit['local_evidence_tier']=='medium' and audit['verified_local']
    assert row['motion_baselines']==2 and row['baseline_ticks']==[0,1,2,3]
    for tick in range(4, 12):
        audit = _r208_tip_step(track, tick, _r208_tip_observation(3))
        assert not audit['local_validated'] and audit['optical_age']==tick-3
        assert audit['verified_local']==(tick<=9)
    track.interrupt()
    audit = _r208_tip_step(track, 12, _r208_tip_observation(4))
    assert audit['pairs'][0]['support_frames']==1 and not audit['trusted']


@pytest.mark.parametrize('poses', [[0]*8, [0,0,0,0,1,1,1,1], [0,1]*4])
def test_r208_medium_rejects_static_and_reused_baseline(poses):
    from dh116.physics.routing_cantilever import TabletopTipTrack
    track = TabletopTipTrack()
    for tick, pose in enumerate(poses):
        audit = _r208_tip_step(track, tick, _r208_tip_observation(pose))
        assert audit['pairs'][0]['medium'] and not audit['trusted']
        assert not audit['local_validated'] and not audit['reference_live']


def test_r208_medium_does_not_count_registration_as_optical_motion():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    track = TabletopTipTrack()
    for tick in range(8):
        frame = _r208_tip_observation(0)
        frame['right_fk'][1] += .001*tick
        frame['distal_correct'] = lambda p: p+.001*tick*frame['exit_axis']
        audit = _r208_tip_step(track, tick, frame)
        assert not audit['trusted'] and not audit['local_validated']
    assert audit['pairs'][0]['support_frames']==8


def test_r208_medium_requires_bilateral_tip_and_connected_physical_branch():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    for fault in ('weak_tip', 'gap', 'overlength', 'epipolar'):
        track = TabletopTipTrack()
        for tick in range(6):
            frame = _r208_tip_observation(tick, disparity_y=3 if fault=='epipolar' else 2)
            _, mask, tip, _, _ = frame['distal_crops'][1]
            if fault=='weak_tip':
                tip[tip>0] = 50
            if fault=='gap':
                mask[100+tick,:] = 0
            if fault=='overlength':
                frame['right_fk'][1] -= .003
            audit = _r208_tip_step(track, tick, frame)
            assert not audit['trusted'] and not any(p['medium'] for p in audit['pairs'])
            if fault in ('weak_tip','overlength'):
                assert audit['local_match']


def test_r208_medium_gate_and_strong_path_are_independent():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    for active in (False,True):
        track = TabletopTipTrack()
        for tick in range(3):
            audit = _r208_tip_step(track, tick, _r208_tip_observation(tick, disparity_y=0, active=active))
            assert audit['pairs'][0]['strong'] and audit['verified_local']==(tick==2)
            assert ('medium' in audit['pairs'][0])==active
        if active:
            assert audit['local_evidence_tier']=='strong'


def test_r208_crop_labeling_is_lazy_and_camera_cache_tracks_values(monkeypatch):
    import cv2
    import numpy as np
    from dh116.physics.routing_cantilever import tabletop_local_landmark
    frame = _r208_tip_observation(0)
    calls = []
    label = cv2.connectedComponents
    def count(mask, **kwargs):
        calls.append(mask.shape)
        return label(mask, **kwargs)
    monkeypatch.setattr(cv2,'connectedComponents',count)
    def solve():
        return tabletop_local_landmark(frame,frame['right_fk'],frame['exit_axis'],.081,hypotheses=[])
    tip = solve()
    np.testing.assert_allclose(tip,[0.,.08,1.],atol=1.e-9)
    assert len(calls)==2
    frame['projection'][1,0,3] *= 2.
    assert solve() is None and len(calls)==2
    frame['projection'][1,0,3] /= 2.
    np.testing.assert_allclose(solve(),tip,atol=1.e-9)
    assert len(calls)==4


def test_r208_medium_equivalent_span_and_duplicate_exposures():
    import numpy as np
    from dh116.physics.routing_cantilever import TabletopTipTrack, tabletop_local_landmark
    track = TabletopTipTrack()
    for tick in range(4):
        frame = _r208_tip_observation(tick)
        grip = frame['right_fk']
        pairs = []
        point = tabletop_local_landmark(frame,grip,frame['exit_axis'],.08,hypotheses=pairs)
        row = pairs[0]
        assert row['medium'] and row['tip_peaks']==[210.,210.]
        row['tip_px'] = [[64.,103.],[39.,105.]]
        for _ in range(2):
            assert track._verify_local(tick,point,grip,np.eye(3),row,40) is None
            assert row['support_frames']==tick+1
    assert row['motion_baselines']==0
