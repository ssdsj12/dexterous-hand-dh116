from types import SimpleNamespace

import numpy as np
import pytest

from dh116.physics.routing_perception import RoutingEIProbe
from dh116.rl import routing


def test_terminal_ingress_and_corrected_contact_share_the_tabletop_pocket():
    from dh116.rl.routing_handoff import TerminalRegraspLock

    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    point = np.array([.68, .24, .56])
    planned = routing._rgb_terminal_air_goal(point, rotation, 0, tabletop_route1=True)
    np.testing.assert_allclose(rotation.T @ (point - planned), [.0280, -.0454, .1210])
    airborne = routing._rgb_terminal_air_goal(point, rotation, 0)
    np.testing.assert_allclose(rotation.T @ (point - airborne), [.0286749, -.0419239, .1198017])
    np.testing.assert_allclose(
        routing._rgb_terminal_air_goal(point, rotation, 1, tabletop_route1=True),
        routing._rgb_terminal_air_goal(point, rotation, 1),
    )

    anchor = point - [.0, .4, .0]
    tangent = np.array([0., .1, 0.])
    lock = TerminalRegraspLock()
    for now in (1., 1.05, 1.10):
        lock.observe(now, anchor, point, tangent)
    correction = np.array([.018, 0., 0.])
    pads = point + np.array([[.012, -.004, 0.], [-.004, .004, 0.]])
    right = dict(base_pos=planned + [.006, 0., 0.] + correction, base_rot=rotation,
                 thumb=pads[0] + correction, index=pads[1] + correction)
    args = (1.15, anchor)
    assert lock.contact_stations(*args, point + [.024, 0., 0.], pads, .9125, .0125) is None
    center, corrected_pads = routing._rgb_terminal_contact_frame(right, 0, correction, tabletop_route1=True)
    measured_pads = [right['thumb'], right['index']]
    assert lock.contact_stations(*args, center, measured_pads, .9125, .0125) is None
    stations = lock.contact_stations(*args, center, corrected_pads, .9125, .0125)
    np.testing.assert_allclose(stations, [.9085, .9165])


def test_tabletop_ei_uses_horizontal_calibration_without_changing_airborne_fk():
    wrists = np.array([[.7, .01, .73], [.64, .31, .8]])
    rotations = np.array([np.eye(3), [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]])
    tabletop = routing._rgb_mechanical_ei_anchors(wrists, rotations, tabletop_terminal=True)
    np.testing.assert_allclose(tabletop, [[.675, .0052, .8362], [.6686, .1915, .767]])
    airborne = routing._rgb_mechanical_ei_anchors(wrists, rotations, tabletop_terminal=False)
    np.testing.assert_allclose(airborne, [[.675288, .006884, .838955], [.670407, .185707, .765155]])


def test_r151_tabletop_lift_targets_registered_arc_minus_reserve():
    l, r = np.array([.65, -.03, .71]), np.array([.65, .385, .71])
    for left_station, right_station, expected in [(.515, .915, .408), (.495, .935, .437), (.485, .948, .444)]:
        _, a, b = routing._rgb_tabletop_lift_pockets(l, r, left_station, right_station, 0.)
        assert np.linalg.norm(b - a) == pytest.approx(expected)
    goal = routing._rgb_tabletop_ei_left_rot(np.eye(3))
    incoming = np.array([.149, .976, .156])
    assert (goal @ incoming)[2] == pytest.approx(-.02125, abs=1.e-4)
    pivot = np.array([-.025, -.0048, .1062])
    pos, rot = routing._rgb_tabletop_left_lift_pose(l, np.eye(3), pivot, r, goal, 1.)
    np.testing.assert_allclose(pos + rot @ pivot, r, atol=1.e-12)


def test_knuckle_contact_redirects_the_open_jaw_correction():
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    pads = {'thumb': rotation @ [0., -.02, 0.], 'index': rotation @ [0., -.04, 0.]}
    correct = routing._rgb_pinch_local_correction
    previous = np.zeros(3)
    loads = (0., .8)
    knuckle = correct(previous, pads, loads, .8, tabletop=False, other_n=.4, base_rot=rotation)
    np.testing.assert_allclose(rotation.T @ knuckle, np.array([-.25, .97, 0.]) * .0008)
    for _ in range(40):
        knuckle = correct(knuckle, pads, loads, .8, tabletop=False, other_n=.4, base_rot=rotation)
    assert np.linalg.norm(knuckle) == pytest.approx(.018)
    finger = correct(previous, pads, loads, .8, tabletop=False, other_n=.39, base_rot=rotation)
    assert (rotation.T @ finger)[1] < 0.
    tabletop = correct(previous, pads, loads, .8, tabletop=True, other_n=.6, base_rot=rotation)
    np.testing.assert_array_equal(tabletop, correct(previous, pads, loads, .8, tabletop=True))


@pytest.mark.parametrize('whole_lift', [False, True])
def test_terminal_pinch_retains_opposition_at_contact_and_caps_thumb(whole_lift):
    prev = np.array([.393, .311, .805, 1.15, 1.15, 1.15])
    requested = np.array([.45, .385, .81, 1.15, 1.15, 1.15])
    measured = prev.copy()
    for thumb_load in (.40, .49, .16, .52):
        target = routing._rgb_terminal_lift_pinch(
            prev, requested, measured, (thumb_load, 1.78), whole_lift=whole_lift,
        )
        assert target[0] <= prev[0]
        if thumb_load >= .45:
            assert target[0] == prev[0]
        assert target[1] <= .312
        np.testing.assert_array_equal(target[3:6], [1.15, 1.15, 1.15])
        prev = target


def test_terminal_pinch_protects_moderate_relief_without_blocking_hard_overload():
    q = np.array([.393, .221, .793, 1.15, 1.15, 1.15])
    regulate = routing._rgb_terminal_lift_pinch
    moderate = regulate(q, q, q, (3.0, 4.5), whole_lift=True)
    np.testing.assert_allclose(moderate[1:3], [.220, .792])
    overload = regulate(q, q, q, (4.51, 5.0), whole_lift=True)
    assert (overload[1:3] < moderate[1:3]).all()
    already_open = q.copy()
    already_open[1:3] = [.210, .77]
    np.testing.assert_allclose(
        regulate(already_open, already_open, already_open, (3.0, 4.4), whole_lift=True),
        already_open,
    )


def _ei_dwell():
    lane = _early_ei_expert()
    lane.rgb_tabletop_ei_base_loads = (10., 5.)
    lane.rgb_tabletop_ei_baseline_frozen = True
    for _ in range(4):
        lane.rgb_tabletop_ei_trim.observe(0., True)
    return lane


def test_tabletop_ei_takes_up_slack_and_holds_at_the_outward_limit():
    lane = _ei_dwell()
    contacts = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, contacts, midspan_sag_m=None, dwell_age_s=1.25) == 0.
    assert not lane.rgb_tabletop_ei_span_ready
    for _ in range(151):
        delta = step(lane, contacts, midspan_sag_m=.010, sag_m=.015, dwell_age_s=1.25)
        assert 0. <= delta <= routing.RGB_TABLETOP_EI_ADJUST_STEP_M
        lane.rgb_tabletop_ei_pull_m += delta
    assert lane.rgb_tabletop_ei_pull_m == pytest.approx(routing.RGB_TABLETOP_EI_PROBE_M)
    assert lane.rgb_tabletop_ei_span_ready
    assert step(lane, contacts, midspan_sag_m=.002, sag_m=routing.RGB_TABLETOP_EI_MIN_SAG_M - .00001, dwell_age_s=1.26) == -.0001
    assert not lane.rgb_tabletop_ei_span_ready
    assert step(lane, contacts, midspan_sag_m=.002, sag_m=routing.RGB_TABLETOP_EI_MIN_SAG_M, dwell_age_s=1.27) == 0.
    assert lane.rgb_tabletop_ei_span_ready


def test_tabletop_ei_releases_light_tension_before_admitting_samples():
    lane = _ei_dwell()
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, loads, midspan_sag_m=.019, sag_m=.016, dwell_age_s=1.25) == .00012
    lane.rgb_tabletop_ei_pull_m = .002
    loads['right_index_n'] += 1.5
    loads['left_total_n'] += 1.2
    for _ in range(3):
        assert step(lane, loads, midspan_sag_m=.003, sag_m=.005, dwell_age_s=1.25) == 0.
        assert not lane.rgb_tabletop_ei_tension_onset
    assert step(lane, loads, midspan_sag_m=None, sag_m=None, dwell_age_s=1.25) == 0.
    for _ in range(3):
        assert step(lane, loads, midspan_sag_m=.003, sag_m=.005, dwell_age_s=1.25) == 0.
        assert not lane.rgb_tabletop_ei_tension_onset
    assert step(lane, loads, midspan_sag_m=.003, sag_m=.005, dwell_age_s=1.25) == 0.
    assert lane.rgb_tabletop_ei_tension_onset
    assert not lane.rgb_tabletop_ei_taut
    assert not lane.rgb_tabletop_ei_span_ready
    for _ in range(12):
        assert step(lane, loads, midspan_sag_m=.003, sag_m=.003, dwell_age_s=1.25) < 0.
    assert lane.rgb_tabletop_ei_backoff_m == pytest.approx(.0012)
    assert step(lane, loads, midspan_sag_m=.003, sag_m=.005, dwell_age_s=1.25) == 0.
    assert lane.rgb_tabletop_ei_span_ready


@pytest.mark.parametrize('expected', [.003, .009])
def test_first_pickup_probe_recovers_ei_from_a_differential_point_load(expected):
    x = routing._PICKUP_EI_FLANKS_M
    rise = np.maximum(x, 0.)
    low_force, high_force = .25, .40
    # Fixed gravity cancels between the two heights. The arbitrary common
    # cubic and the point moment may change with the support reactions.
    low = .330 - .30 * x**2 + .08 * x**3
    high = low + .005 + .02 * x - .09 * x**2 + .03 * x**3
    high += .21 * rise**2 + (high_force - low_force) * rise**3 / (6. * expected)
    result = routing._rgb_pickup_ei_fit(low, high, low_force, high_force, noise_m=0.)
    assert result is not None
    assert result['ei_nm2'] == pytest.approx(expected)
    assert routing._rgb_pickup_ei_fit(low, high, low_force, low_force + .005, noise_m=0.) is None
    assert routing._rgb_pickup_ei_fit(low, high, low_force, high_force, noise_m=.006) is None


def test_first_pickup_probe_requires_two_visible_off_table_flanks():
    grid = np.linspace(-.248, .248, 124)
    points = np.column_stack((np.full_like(grid, .72), .23 + grid, .328 - .24 * grid**2))
    wire = SimpleNamespace(valid=True, confidence=.8, points_m=points)
    site = np.array([.72, .23, .328])
    axis = np.array([0., 1., 0.])
    profile = routing._rgb_pickup_ei_profile(wire, site, axis, .305)
    assert profile is not None
    np.testing.assert_allclose(profile, .328 - .24 * routing._PICKUP_EI_FLANKS_M**2, atol=5.e-6)
    wire.points_m = points[abs(grid) >= .038]
    np.testing.assert_allclose(
        routing._rgb_pickup_ei_profile(wire, site, axis, .305), profile, atol=5.e-6,
    )
    wire.points_m = points[grid >= 0.]
    assert routing._rgb_pickup_ei_profile(wire, site, axis, .305) is None
    wire.points_m = points.copy()
    wire.points_m[:, 2] = .305
    assert routing._rgb_pickup_ei_profile(wire, site, axis, .305) is None


def test_first_pickup_probe_is_bounded_and_uses_two_stationary_loads():
    point = np.array([.72, .23, .329])
    x = routing._PICKUP_EI_FLANKS_M
    low = .329 - .3 * x**2
    high = low + .039 + .13 * np.maximum(x, 0.)**3 / (6. * .009)
    probe = routing._TabletopPickupEIProbe()
    assert probe.command(.299, may_start=True) == (pytest.approx(.025 * routing._smoothstep(.299 / .45)), False)
    first_z, waiting = probe.command(.30, may_start=True)
    assert waiting and .015 < first_z < .025
    for tick in range(23, 30):
        probe.observe(tick, tick / 60., point, low, .25)
    assert probe.command(.65, may_start=False) == (.025, False)
    assert probe.status == 'waiting_for_carry_height'
    assert probe.carry_goal(.30, .035, .020, grip_supported=True) == pytest.approx(.032)
    assert probe.carry_goal(.42, .043, .032, grip_supported=True) == pytest.approx(.032)
    for tick in range(31, 39):
        probe.observe(tick, tick / 60., point + [0., 0., .039], high, .38, carry=True)
    # The first high window is still settling. An unchanged frame count
    # must not end the hold until the measured force is steady.
    probe.high[0] = (31, point + [0., 0., .039], high, .49, None, None)
    assert probe.carry_goal(.65, .060, .032, grip_supported=True) == pytest.approx(.032)
    for tick in range(39, 47):
        probe.observe(tick, tick / 60., point + [0., 0., .039], high, .38, carry=True)
    assert probe.carry_goal(.79, .070, .032, grip_supported=True) == pytest.approx(.070)
    assert probe.result['ei_nm2'] == pytest.approx(.009)

    skip = routing._TabletopPickupEIProbe()
    assert skip.command(.30, may_start=False)[1] is False
    assert skip.command(.45, may_start=True) == (.025, False)
    assert skip.result is None


    interrupted = routing._TabletopPickupEIProbe()
    interrupted.command(.30, may_start=True)
    assert interrupted.command(.45, may_start=False, grip_supported=False) == (first_z, True)
    assert interrupted.command(.46, may_start=False) == (first_z, True)
    assert interrupted.command(.65, may_start=False) == (.025, False)
    assert interrupted.carry_goal(.45, .050, .032, grip_supported=True) == .050
    assert interrupted.result is None

    missing = routing._TabletopPickupEIProbe()
    missing.command(.30, may_start=True)
    for tick in range(23, 30):
        missing.observe(tick, tick / 60., point, low, .25)
    missing.command(.65, may_start=False)
    assert missing.carry_goal(.44, .052, .032, grip_supported=True) == pytest.approx(.032)
    assert missing.carry_goal(.80, .075, .032, grip_supported=True) == pytest.approx(.032)
    assert missing.carry_goal(.99, .092, .032, grip_supported=True) == pytest.approx(.092)
    assert missing.result is None


def test_first_pickup_probe_uses_common_visible_stations_past_jaw_shadow():
    x = routing._PICKUP_EI_FLANKS_M
    low_grid = np.r_[np.arange(-.19, -.039, .009), np.arange(.045, .188, .009)]
    high_grid = np.r_[np.arange(-.19, -.039, .009), np.arange(.065, .188, .009)]
    site = np.array([.60, .23, .332])
    eye = np.array([1.444, -.030, 1.350])
    axis = np.array([0., 1., 0.])

    def measure(grid, *, high):
        z = .332 - .2 * grid**2
        if high:
            z += .006 + .08 * np.maximum(grid, 0.)**3 / (6. * .009)
        true_points = np.column_stack((np.full(len(grid), site[0]), site[1] + grid, z))
        # A stereo range error along the same image bearing.
        noisy_points = eye + (true_points - eye) * (1. + .002 * np.sin(80. * grid))[:, None]
        wire = SimpleNamespace(valid=True, confidence=.8, points_m=noisy_points)
        return routing._rgb_pickup_ei_profile(
            wire, site, axis, .305, camera_origin=eye, plane_site=site,
        )

    low, high = measure(low_grid, high=False), measure(high_grid, high=True)
    kept = np.isfinite(low) & np.isfinite(high)
    assert kept[x < 0.].sum() >= 8 and kept[x > 0.].sum() >= 8
    assert np.isnan(high[(x > 0.) & (x < .065)]).all()
    result = routing._rgb_pickup_ei_fit(low, high, .25, .33, noise_m=0.)
    assert result['ei_nm2'] == pytest.approx(.009, rel=.12)


def test_first_pickup_probe_audits_force_difference_and_accepts_signed_loading():
    x = routing._PICKUP_EI_FLANKS_M
    low = .330 - .20 * x**2
    high = low + .005 - .08 * np.maximum(x, 0.)**3 / (6. * .009)
    audit = {}
    result = routing._rgb_pickup_ei_fit(low, high, .33, .25, noise_m=0., audit=audit)
    assert result['ei_nm2'] == pytest.approx(.009)
    assert audit['delta_force_n'] == pytest.approx(-.08)
    assert audit['status'] == 'accepted'
    assert routing._rgb_pickup_ei_fit(low, high, .25, .255, noise_m=0., audit=audit) is None
    assert audit['status'] == 'force_difference_too_small'
    assert routing._rgb_pickup_ei_fit(low, high, .25, .33, noise_m=0., audit=audit) is None
    assert audit['status'] == 'force_and_shape_disagree'


def test_pickup_ei_joint_image_fit_recovers_non_nominal_stiffness():
    from dh116.env.cameras import routing_wide_stereo_calibration
    from dh116.physics.routing_cantilever import stereo_cantilever_projection

    projection = stereo_cantilever_projection(routing_wide_stereo_calibration()[0])
    x = routing._PICKUP_EI_FLANKS_M
    u = x / .1
    positive = np.maximum(u, 0.)
    axis = np.array([0., 1., 0.])
    expected = .0065
    low_force, high_force = .27, .36
    mappings = []
    for high in (False, True):
        site = np.array([.586, .14, .324 + .039 * high])
        # Stereo must recover the varying transverse shape along with the
        # vertical shape. Neither state lies on the initial grasp plane.
        lateral = .003 + .002 * u + (.0015 * u**2 if high else -.0005 * u**2)
        z = -.006 * u**2 + .0007 * u**4
        if high:
            z += -.002 + .0015 * u - .001 * positive**2
            z += (high_force - low_force) * .1**3 / (6. * expected) * positive**3
        points = site + np.column_stack((lateral, x, z))
        pixels = points @ projection[:, :2, :3].transpose(0, 2, 1) + projection[:, None, :2, 3]
        depths = points @ projection[:, 2:3, :3].transpose(0, 2, 1) + projection[:, None, 2:3, 3]
        pixels /= depths
        tangent = np.gradient(pixels, axis=1)
        # Subpixel image lines through the projected points, supplied in the
        # same (u, v, slope) representation as the raster tracker.
        ridges = np.concatenate((pixels, (tangent[..., 1] / tangent[..., 0])[..., None]), axis=-1)
        lines = routing._rgb_pickup_ei_ray_constraints(ridges, projection, site, axis, np.ones(len(x)))
        mappings.append(np.repeat(lines[None], 8, axis=0))
        if not high:
            # A raster-only camera path supplies one ridge observation at
            # each station without supplying the model's 3D lateral offset.
            raster = np.zeros((2, 720, 1280), dtype=np.float32)
            for eye in range(2):
                for flank in np.split(pixels[eye], 2):
                    columns = np.arange(int(flank[0, 0]) - 5, int(flank[-1, 0]) + 6)
                    height = np.interp(columns, flank[:, 0], flank[:, 1])
                    height[:5] = flank[0, 1] + (columns[:5] - flank[0, 0]) * (
                        (flank[1, 1] - flank[0, 1]) / (flank[1, 0] - flank[0, 0]))
                    height[-5:] = flank[-1, 1] + (columns[-5:] - flank[-1, 0]) * (
                        (flank[-1, 1] - flank[-2, 1]) / (flank[-1, 0] - flank[-2, 0]))
                    raster[eye, :, columns] = np.exp(-.5 * (np.arange(720)[None, :] - height[:, None])**2)
            measured = routing._rgb_pickup_ei_image_constraints(site[2] + z, site, axis, projection, raster)
            assert measured is not None
            assert np.isfinite(measured).all(axis=-1).sum() >= 2 * (len(x) - 3)
            image_residual = measured[..., 0] * lateral + measured[..., 1] * z + measured[..., 2]
            assert np.nanmedian(abs(image_residual)) < .12

            # A dim but corroborated segmentation stripe should preserve
            # valid subpixel color edges in the observed, table-free ROI.
            chroma = np.round(255. * raster).astype(np.uint8)
            dim = routing._rgb_pickup_ei_image_constraints(
                site[2] + z, site, axis, projection, .35 * raster, chroma=chroma,
            )
            assert dim is not None
            assert np.isfinite(dim).all(axis=-1).sum() >= 2 * (len(x) - 3)
            assert routing._rgb_pickup_ei_image_constraints(
                site[2] + z, site, axis, projection, np.zeros_like(raster), chroma=chroma,
            ) is None
            luminance = .16 - .037 * raster
            black = routing._rgb_pickup_ei_image_constraints(
                site[2] + z, site, axis, projection, .35 * raster, luminance=luminance,
            )
            assert black is not None
            assert np.isfinite(black).all(axis=-1).sum() >= 2 * (len(x) - 3)
            assert routing._rgb_pickup_ei_image_constraints(
                site[2] + z, site, axis, projection, np.zeros_like(raster), luminance=luminance,
            ) is None
    audit = {}
    result = routing._rgb_pickup_ei_bilateral_fit(*mappings, low_force, high_force, audit=audit)
    assert result is not None, audit
    assert result['ei_nm2'] == pytest.approx(expected, rel=.12)

    # The high-load right camera loses the far end, while the left camera
    # and both low-load views still observe it. Keep those measured rows.
    partial_high = mappings[1].copy()
    partial_high[:, 1, x < -.155 - 1.e-9] = np.nan
    partial = routing._rgb_pickup_ei_bilateral_fit(
        mappings[0], partial_high, low_force, high_force, audit=audit,
    )
    assert partial is not None, audit
    assert partial['ei_nm2'] == pytest.approx(expected, rel=.12)
    assert audit['common_flank_ranges_mm'][0][0] == pytest.approx(-155.)
    assert audit['fitted_flank_ranges_mm'][0][0] == pytest.approx(-235.)
    assert audit['single_eye_rows'] == 8

    # A stable but biased boundary ridge used to pass the in-fit covariance
    # check and depress the locked EI by more than twenty percent.
    biased_high = mappings[1].copy()
    biased_high[:, :, -1, 2] += .8
    assert routing._rgb_pickup_ei_bilateral_fit(
        mappings[0], biased_high, low_force, high_force, audit=audit,
    ) is None
    assert audit['status'] == 'unstable_span_support'
    assert routing._rgb_pickup_ei_bilateral_fit(
        *[np.repeat(state[:, :1], 2, axis=1) for state in mappings], low_force, high_force, audit=audit,
    ) is None
    assert audit['status'] == 'image_geometry_unobservable'

    # Image-mode probes can lock after eight stable frames when the actual
    # image fit reaches both confidence gates, without waiting for twelve.
    probe = routing._TabletopPickupEIProbe(
        use_image_fit=True, excitation_axis=np.array([-1., 0., 0.]), first_grasp_s=0.,
    )
    probe.command(.30, may_start=True)
    low_site = np.array([.60, .14, .330])
    high_site = low_site + [-.024, 0., .0385]
    heights = np.full_like(x, .330)
    for tick in range(32, 39):
        probe.observe(tick, tick / 60., low_site, heights, low_force,
                      image_lines=mappings[0][0], lateral_force=0.)
    probe.command(.65, may_start=False)
    probe.carry_goal(.60, .042, .0385, grip_supported=True, measured_excitation_m=.024)
    # The rolling buffer can already be full when the first eligible fit
    # runs. Still evaluate the recent eight-frame fit independently.
    for tick in range(42, 54):
        probe.observe(tick, tick / 60., high_site, heights + .0385, high_force, carry=True,
                      image_lines=mappings[1][0], lateral_force=0.)
    assert len(probe.high) == 12
    assert probe.carry_goal(.90, .052, .0385, grip_supported=True, measured_excitation_m=.024) == .052
    assert probe.result['ei_nm2'] == pytest.approx(expected, rel=.12)
    assert probe.fit_audit['high_fit_samples'] == 8
    assert probe.fit_audit['shear_jump_uncertainty_mm'] <= .20



def test_pickup_ei_color_edges_recover_the_subpixel_midline():
    # Cable color is flat inside its silhouette. A network peak tilted to
    # its upper side should not move the midpoint of the two measured edges.
    rows = np.broadcast_to(np.arange(12), (4, 12))
    signal = np.broadcast_to(np.array([0., 0., 0., 15., 60., 80., 81., 70., 20., 0., 0., 0.]), rows.shape)
    center, valid = routing._rgb_pickup_ei_color_centers(rows, signal / 255.)
    assert valid.all()
    assert center == pytest.approx([5.578] * 4, abs=.01)
    clipped = signal.copy()
    clipped[:, :6] = 90.
    _, visible = routing._rgb_pickup_ei_color_centers(rows, clipped / 255.)
    assert not visible.any()


def test_active_pickup_ei_waits_for_measured_excitation_and_carries_back_safely():
    probe = routing._TabletopPickupEIProbe(excitation_axis=np.array([1., 0., 0.]))
    probe.status = 'waiting_for_carry_height'
    assert probe.carry_goal(.45, .040, .0385, grip_supported=True, measured_excitation_m=.004) == .0385
    assert probe.carry_hold_s is None
    for _ in range(26):
        old = probe.excitation_m
        delta = probe.carry_excitation(.032, certify=lambda value: value <= .024)
        assert delta[0] - old <= .0012 + 1.e-12
    assert delta == pytest.approx([.024, 0., 0.])
    assert probe.carry_goal(.57, .050, .0385, grip_supported=True, measured_excitation_m=.023) == .0385
    assert probe.carry_hold_s == pytest.approx(.57)

    probe.status = 'bending_signal_unresolved'
    for _ in range(26):
        old = probe.excitation_m
        delta = probe.carry_excitation(.071, certify=lambda value: value >= 0.)
        assert old - delta[0] <= .0012 + 1.e-12
    assert delta == pytest.approx([0., 0., 0.])

    blocked = routing._TabletopPickupEIProbe(excitation_axis=np.array([1., 0., 0.]))
    blocked.status = 'waiting_for_carry_height'
    assert blocked.carry_excitation(.018, certify=lambda value: False) == pytest.approx([0., 0., 0.])
    assert blocked.status == 'active_pickup_excitation_blocked'


def test_active_pickup_keeps_the_translated_wire_flank_in_the_stereo_search():
    site = np.array([.62, .14, .364])
    x = np.linspace(-.248, .248, 124)
    offset = -.023 - .004 * (x / .19)**2
    points = site + np.column_stack((offset, x, -.010 * (x / .19)**2))
    wire = SimpleNamespace(valid=True, confidence=.9, points_m=points)
    axis = np.array([0., 1., 0.])
    assert routing._rgb_pickup_ei_profile(wire, site, axis, .305) is None
    z, lateral = routing._rgb_pickup_ei_profile(
        wire, site, axis, .305, return_lateral=True, lateral_search_m=.032,
    )
    assert np.isfinite(z).all()
    np.testing.assert_allclose(lateral, -.023 - .004 * (routing._PICKUP_EI_FLANKS_M / .19)**2, atol=2.e-6)


def test_pickup_ei_uses_extended_visible_span_without_crossing_table_support():
    site = np.array([.60, .14, .338])
    x = np.linspace(-.253, .253, 129)
    points = site + np.column_stack((np.zeros(len(x)), x, -.020 * (x / .253)**2))
    wire = SimpleNamespace(valid=True, confidence=.9, points_m=points)
    axis = np.array([0., 1., 0.])
    full = routing._rgb_pickup_ei_profile(wire, site, axis, .305)
    stations = routing._PICKUP_EI_FLANKS_M
    assert stations[np.isfinite(full)].max() == pytest.approx(.235)
    points[(x > .178) & (x < .187), 2] = .305
    broken = routing._rgb_pickup_ei_profile(wire, site, axis, .305)
    assert np.isfinite(broken[stations < 0.]).all()
    assert np.isnan(broken[stations >= .185]).all()


def test_active_pickup_raises_both_sensing_plateaus_without_extending_deadline():
    probe = routing._TabletopPickupEIProbe(excitation_axis=np.array([-1., 0., 0.]), first_grasp_s=0.)
    assert probe.command(.30, may_start=True)[1]
    assert probe.command(.45, may_start=True) == (.025, True)
    assert probe.command(.50, may_start=True) == (.025, True)
    z = np.full_like(routing._PICKUP_EI_FLANKS_M, .336)
    for tick in range(33, 39):
        probe.observe(tick, tick / 60., np.array([.6, .15, .336]), z, .27)
    assert probe.command(.65, may_start=False) == (.025, False)
    assert probe.status == 'waiting_for_carry_height'
    assert probe.carry_goal(.55, .046, .032, grip_supported=True, measured_excitation_m=.024) == pytest.approx(.0385)
    assert probe.carry_hold_s is None
    assert probe.carry_goal(.62, .048, .0385, grip_supported=True, measured_excitation_m=.024) == pytest.approx(.0385)
    assert probe.carry_hold_s == .62
    assert probe.carry_goal(.72, .060, .0385, grip_supported=True, now=2.01, measured_excitation_m=.024) == .060
    assert probe.status == 'first_pickup_ei_deadline'


def test_active_pickup_keeps_collecting_after_the_first_eight_high_frames():
    probe = routing._TabletopPickupEIProbe(excitation_axis=np.array([-1., 0., 0.]), first_grasp_s=0.)
    probe.command(.30, may_start=True)
    x = routing._PICKUP_EI_FLANKS_M
    low = .336 - .23 * x**2
    high = low + .0385 + .08 * np.maximum(x, 0.)**3 / (6. * .009)
    a = np.array([.60, .15, .336])
    b = a + [-.024, 0., .0385]
    for tick in range(32, 39):
        probe.observe(tick, tick / 60., a, low, .27)
    probe.command(.65, may_start=False)
    probe.carry_goal(.60, .042, .0385, grip_supported=True, measured_excitation_m=.024)
    for tick in range(42, 50):
        probe.observe(tick, tick / 60., b, high, .35, carry=True)
    assert probe.carry_goal(.83, .050, .0385, grip_supported=True, measured_excitation_m=.024) == pytest.approx(.0385)
    assert probe.status == 'sampling_carry'
    for tick in range(50, 54):
        probe.observe(tick, tick / 60., b, high, .35, carry=True)
    assert probe.carry_goal(.92, .058, .0385, grip_supported=True, measured_excitation_m=.024) == pytest.approx(.058)
    assert probe.result['ei_nm2'] == pytest.approx(.009)


def _early_ei_expert():
    board = routing.preset_routing_boards()['one_peg_one_bore']
    anchors = np.array([[.68, -.03, .71, 1., 0., 0., 0.],
                        [.68, .385, .71, 1., 0., 0., 0.]])
    return routing.SingleLaneRoutingExpert(
        0, board, {'subgoals': []}, start_mode='tabletop', wire_length_m=1.,
        wire_radius_m=.005, anchor_poses_wxyz=anchors,
        initial_q_active=np.zeros((2, 6)), origin_xyz=np.zeros(3),
    )


def _ei_stereo_with_frame(expert, *, reconstruct=True, fused=True, fixture_contact=False):
    # Native acquisition is the input boundary. Exercise the real estimator,
    # state publication and controller with an optional reconstructed frame.
    nodes = np.column_stack((np.full(81, .68), np.linspace(-.03, .385, 81), np.full(81, .71)))
    fit = SimpleNamespace(
        nodes_m=nodes, velocities_m_s=np.zeros_like(nodes), tip_m=None,
        observed_mask=np.ones(len(nodes), dtype=bool), tip_accepted=True,
    )
    tracker = SimpleNamespace(
        state=None, update=lambda *args, **kwargs: fit if reconstruct else None,
        fgn_prior_accepted=False, grasps={}, tip_gate=None, gripped_overhang_m=None,
        tip_reacquisitions=0,
    )
    args = SimpleNamespace(start_mode='tabletop', wire_radius_m=.005, wire_length_m=1., nodes=81)
    probe = routing._routing_ei_probe(expert, args, None)
    stereo = object.__new__(routing._RoutingStereo)
    stereo.__dict__.update(
        control_trial=0, raw_control_fixtures=[({}, {}, None)], control_fixtures=[({}, {}, None)],
        control_wires=[tracker], args=args, depth_head=object(), ei_probes=[probe],
        fixture_scan_locks={}, fusion_transition=[(None, {}, None)] if fused else None,
        predictor=None, depth_gravity=9.81, depth_density=700.,
        fixture_loads=[{'peg_0': .1} if fixture_contact else {}], ei_table_loads_n=[0.],
    )
    expert.rgb_world_alignment = SimpleNamespace(depth_bias_m=0., fixture_offsets={})
    return stereo, probe, fit


@pytest.mark.parametrize(
    'reconstruct,fused,stage',
    [(False, True, 'pickup_raise_for_power'), (True, False, 'pickup_raise_for_power'),
     (False, False, 'airborne_power_wrap')],
)
def test_pickup_ei_lock_publishes_without_reconstruction_context_or_pickup_stage(reconstruct, fused, stage):
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.stage = stage
    pickup = routing._TabletopPickupEIProbe(first_grasp_s=3.35)
    pickup.result = {'ei_nm2': .0077, 'sample_window': 306}
    expert.rgb_first_pickup_ei = pickup
    stereo, probe, _ = _ei_stereo_with_frame(expert, reconstruct=reconstruct, fused=fused)

    stereo._control_frame(0, 307, 0, None, {}, expert)
    assert expert.rgb_ei_nm2 == probe.locked == pytest.approx(.0077)
    assert expert.rgb_ei_audit['lock_tick'] == 307
    assert expert.rgb_ei_audit['status'] == 'locked_first_pickup_probe'
    assert expert.soft_wire_lift_m > 0.
    assert routing._routing_material(.005, stereo.depth_density, stereo.depth_gravity,
                                     expert.rgb_ei_nm2)[2] == pytest.approx(.0077)

    pickup.result = {'ei_nm2': .015, 'sample_window': 308}
    expert.stage = 'whole_wire_lift'
    stereo._control_frame(0, 309, 0, None, {}, expert)
    assert expert.rgb_ei_nm2 == probe.locked == pytest.approx(.0077)
    assert expert.rgb_ei_audit['lock_tick'] == 307


def test_pickup_ei_lock_publishes_only_within_the_first_grasp_deadline():
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.stage = 'airborne_power_wrap'
    pickup = routing._TabletopPickupEIProbe(first_grasp_s=3.35)
    pickup.result = {'ei_nm2': .0077, 'sample_window': 320}
    expert.rgb_first_pickup_ei = pickup
    stereo, probe, _ = _ei_stereo_with_frame(expert, reconstruct=False, fused=False)

    stereo._control_frame(0, 322, 0, None, {}, expert)
    assert expert.rgb_ei_nm2 is None and probe.locked is None
    assert pickup.result is None and pickup.status == 'first_pickup_ei_deadline'


@pytest.mark.parametrize('observation', [
    'fixture_contact', 'expired', 'same_tick_without_context', 'same_tick_without_optics',
    'high_residual', 'fresh_arch',
])
def test_tabletop_ei_dwell_uses_current_geometry(observation):
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    positions = np.array([[.68, -.03, .71], [.68, .385, .71]])
    rotations = np.stack((np.eye(3), np.eye(3)))
    pads = {name: {'base_pos': positions[i], 'base_rot': rotations[i],
                   'active_q_rad': expert.cmd_q[i].copy()}
            for i, name in enumerate(('left', 'right'))}
    expert._enter('whole_wire_lift', 0., pads)
    expert.rgb_tabletop_ei_pose = (positions.copy(), rotations, 0.)
    expert.rgb_tabletop_ei_baseline_frozen = True
    expert.rgb_tabletop_ei_base_loads = (5., 2.)
    expert.rgb_tabletop_ei_pull_m = .003
    expert.rgb_tabletop_ei_backoff_m = .001
    expert.rgb_tabletop_ei_unload_m = .002
    stereo, probe, fit = _ei_stereo_with_frame(expert, fixture_contact=observation == 'fixture_contact')
    tick = 401
    if observation == 'fixture_contact':
        probe.previous_midspan = (tick - 1, -.003)
        history = {'span_m': .415, 'midspan_sag_m': -.003, 'sag_m': -.002, 'fit_residual_m': .0005}
        probe.last_measurement = history
        stereo._control_frame(0, tick, 0, None, {}, expert)
        assert expert.rgb_ei_audit['status'] == 'suspension_fixture_contact'
        assert expert.rgb_ei_audit['optical_measurement'] is history
    else:
        # A clean arch is usable geometry even though it cannot yield EI.
        # Use real bimanual sampling to distinguish it from a noisy reject.
        u = np.linspace(0., 1., len(fit.nodes_m))
        points = fit.nodes_m.copy()
        points[:, 2] += .003 * 16. * (u * (1. - u)) ** 2
        if observation == 'high_residual':
            points[:, 2] += .011 * np.sin(18. * np.pi * u)
        raw_wire = SimpleNamespace(valid=True, points_m=points, confidence=.45)
        stereo.control_wires[0].grasps = {'left': 0, 'right': len(points) - 1}
        stereo.fusion_transition = [(None, {}, np.full(2, .5 * probe.nominal_weight_n))]
        grasps = dict(zip(('left', 'right'), positions, strict=True))
        measured_tick = tick - 1 if observation == 'expired' else tick
        stereo._control_frame(0, measured_tick, 0, None, grasps, expert, raw_wire=raw_wire)
        measurement = expert.rgb_ei_audit['optical_measurement']
        assert probe.previous_midspan[0] == measured_tick
        if observation == 'high_residual':
            assert measurement['fit_residual_m'] > .0035
            assert 'tabletop_geometry_tick' not in expert.rgb_ei_audit
        else:
            assert measurement['midspan_sag_m'] < -.001
            assert expert.rgb_ei_audit['tabletop_geometry_tick'] == measured_tick
        assert probe.locked is None
        if observation == 'same_tick_without_context':
            stereo.fusion_transition = None
        if observation.startswith('same_tick_'):
            stereo._control_frame(0, tick, 0, None, {}, expert)
            assert expert.rgb_ei_audit['optical_measurement'] is measurement

    contacts = dict(left_total_n=5., left_palm_n=2., right_thumb_n=.7, right_index_n=.8,
                    table_n=0., fixture_loads_n={}, left_loaded_digits=5, left_digit_loads_n=[.75] * 5)
    command, _, _ = expert.step(tick * routing.DT_CTRL, fit.nodes_m, pads, contacts)
    expected = positions.copy()
    expected_pull = .003
    if observation == 'fresh_arch':
        expected[1, 1] += routing.RGB_TABLETOP_EI_SHALLOW_ARCH_STEP_M
        expected_pull += routing.RGB_TABLETOP_EI_SHALLOW_ARCH_STEP_M
    np.testing.assert_array_equal(command, expected)
    assert (expert.rgb_tabletop_ei_pull_m, expert.rgb_tabletop_ei_backoff_m,
            expert.rgb_tabletop_ei_unload_m) == (expected_pull, .001, .002)


def test_r140_tabletop_insertion_takes_over_only_after_guarded_staging():
    lane = _early_ei_expert()
    lane.rgb_route1 = True
    lane.stage = 'thread_send'
    assert not lane.rgb_airborne_insertion
    lane.rgb_ei_nm2 = .009
    assert not lane.rgb_airborne_insertion
    lane.send_staged = True
    assert lane.rgb_airborne_insertion
    for stage in ('thread_bypass', 'thread_receive', 'thread_pull'):
        lane.stage = stage
        assert lane.rgb_airborne_insertion
    lane.stage = 'route_peg'
    assert not lane.rgb_airborne_insertion
    lane.start_mode = 'airborne'
    lane.rgb_ei_nm2 = None
    assert lane.rgb_airborne_insertion
    lane.rgb_ei_probe_only = True
    assert not lane.rgb_airborne_insertion


def test_r140_locked_ei_lift_keeps_the_regular_work_span():
    left, right = np.array([.68, -.03, .71]), np.array([.68, .385, .71])
    used, work_left, work_right = routing._rgb_tabletop_lift_pockets(
        left, right, .58, .900, .50, for_ei=False)
    assert used == pytest.approx(.515)
    np.testing.assert_array_equal(work_left, left)
    np.testing.assert_array_equal(work_right, right)


def test_r140_terminal_close_preserves_opposition_and_finishes_flexion():
    previous = np.array([.393, .285, .729, 1.15, 1.15, 1.15])
    closed = np.array([.45, .268, .804, 1.15, 1.15, 1.15])
    target = routing._rgb_terminal_close_target(previous, closed)
    np.testing.assert_array_equal(target, [.393, .285, .804, 1.15, 1.15, 1.15])
    q = routing._rgb_terminal_lift_pinch(previous, target, previous, (.5, 1.))
    assert q[0] == previous[0]
    assert q[2] > previous[2]


def test_r140_tactile_peg_transfer_does_not_need_occluded_optical_stations():
    contacts = dict(right_thumb_n=.15, right_index_n=.45,
                    right_thumb_station_m=None, right_index_station_m=None)
    gate = routing._rgb_peg_transfer_grip_held
    assert gate(contacts, .045, tactile_only=True)
    assert not gate(contacts, .045, tactile_only=False)
    contacts['right_thumb_n'] = .14
    assert not gate(contacts, .045, tactile_only=True)


def test_r140_dark_pickup_center_uses_both_edges_and_rejects_an_exposure_gradient():
    rows = np.broadcast_to(np.arange(15, dtype=float), (2, 15))
    background = .3 + rows * .003
    image = background - np.array([[0., 0., 0., 0., 0., .01, .034, .034, .034, .01, 0., 0., 0., 0., 0.],
                                   [0.] * 15])
    centers, visible = routing._rgb_pickup_ei_dark_centers(rows, image)
    assert visible.tolist() == [True, False]
    assert centers[0] == pytest.approx(7., abs=.10)


def test_r142_staged_tabletop_send_can_register_the_occluded_bilateral_grasp():
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.rgb_ei_nm2 = .009
    expert.stage = 'thread_send'
    expert.ledger.right_station_m = .920
    expert.air_regrasp_pivots = np.array([[0., 0., 0.], [.02, -.04, .12]])
    loads = (.07, .8)
    assert routing._rgb_tabletop_send_overhang(expert) is None
    expert.send_staged = True
    assert routing._rgb_tabletop_send_overhang(expert) == pytest.approx(.080)
    assert routing._rgb_send_observation_grip(expert, (.35, .8), measured_ei=True)
    assert routing._rgb_send_observation_grip(expert, (.349, .8), measured_ei=True)
    np.testing.assert_array_equal(
        routing._rgb_send_observation_pivot(expert, use_cantilever=False), expert.air_regrasp_pivots[1])
    expert.ledger.right_station_m = .960
    assert routing._rgb_tabletop_send_overhang(expert) is None
    assert not routing._rgb_send_observation_grip(expert, loads, measured_ei=True)
    expert.start_mode = 'airborne'
    expert.ledger.right_station_m = .920
    assert routing._rgb_tabletop_send_overhang(expert) is None
    assert not routing._rgb_send_observation_grip(expert, loads, measured_ei=True)
    assert routing._rgb_send_observation_pivot(expert, use_cantilever=False) is None


def test_r142_tabletop_estimator_preserves_geometry_but_accumulates_only_after_span_ready(monkeypatch):
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.stage = 'whole_wire_lift'
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 0.)
    stereo, probe, fit = _ei_stereo_with_frame(expert)
    stereo.control_wires[0].grasps = {'left': 0, 'right': len(fit.nodes_m) - 1}
    grasps = {'left': fit.nodes_m[0], 'right': fit.nodes_m[-1]}

    def qualified_sample(self, *args, **kwargs):
        probe.span_frames.append(1)
        return (.415, .0045, .42)

    monkeypatch.setattr(RoutingEIProbe, '_bimanual_sample', qualified_sample)
    stereo._control_frame(0, 399, 0, None, grasps, expert)
    assert probe.reason == 'suspension_grasp_not_settled'
    expert.rgb_tabletop_ei_baseline_frozen = True
    for tick in range(400, 416):
        stereo._control_frame(0, tick, 0, None, grasps, expert)
    assert len(probe.span_frames) == 16
    assert probe.sample_ticks == []
    assert expert.rgb_ei_nm2 is None
    expert.rgb_tabletop_ei_span_ready = True
    for tick in range(416, 427):
        stereo._control_frame(0, tick, 0, None, grasps, expert)
    assert expert.rgb_ei_nm2 is None
    assert len(probe.samples) == 11

    expert.rgb_tabletop_ei_span_ready = False
    expert.rgb_tabletop_ei_pull_m += .00012
    stereo._control_frame(0, 427, 0, None, grasps, expert)
    assert probe.sample_ticks == []
    expert.rgb_tabletop_ei_span_ready = True
    for tick in range(428, 440):
        stereo._control_frame(0, tick, 0, None, grasps, expert)
    assert probe.lock_tick == 439
    assert expert.rgb_ei_nm2 == probe.locked


def test_r142_staged_send_frame_uses_current_grasp_after_empty_hand_release():
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.rgb_ei_nm2 = .009
    expert.stage = 'thread_send'
    expert.send_staged = True
    expert.subgoals = [{'fixture_kind': 'bore', 'fixture_id': 'bore_0'}]
    expert.ledger.left_station_m = .50
    expert.ledger.right_station_m = .920
    expert.air_regrasp_pivots = np.array([[0., 0., 0.], [.02, -.04, .12]])
    expert.rgb_grip_motion_inhibit = True
    stereo, probe, _ = _ei_stereo_with_frame(expert)
    probe.locked = .009
    stereo.raw_control_fixtures[0] = (expert.bores_by_id, {}, None)
    expert.rgb_world_alignment.fixture = lambda slot, center: center
    wrists = np.array([[.65, -.03, .71], [.65, .20, .71]])
    stereo.fusion_transition = [(None, dict(wrist_pos=wrists,
                                          wrist_rot=np.array([[1., 0., 0., 0.]] * 2)), None)]
    stereo.cantilever_projection = stereo.cantilever_image = stereo.cantilever_background = None
    stereo.estimator = SimpleNamespace()
    result = {}
    stereo.control_wires[0].update = lambda *args, **kwargs: result.update(kwargs)
    optical = (np.array([.65, .30, .71]), wrists[0], None)
    stereo._control_frame(0, 321, 0, None, {'left': wrists[0], 'right': optical[0]},
                          expert, optical_pads=optical)
    center = wrists[1] + expert.air_regrasp_pivots[1]
    assert result['anchor_stable']
    assert result['send_frame']['verified_overhang_m'] == pytest.approx(.080)
    np.testing.assert_allclose(result['send_frame']['right_fk'], center)
    np.testing.assert_allclose(result['grasps']['right'], center)
    stereo._control_frame(0, 322, 0, None, {'left': wrists[0]}, expert, optical_pads=optical)
    assert not result['anchor_stable']
    assert 'right' not in result['grasps']



def test_r146_upper_band_allows_sag_with_more_signal():
    lane = _ei_dwell()
    contacts = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, contacts, midspan_sag_m=.013, sag_m=routing.RGB_TABLETOP_EI_MAX_SAG_M, dwell_age_s=1.25) == 0.
    assert lane.rgb_tabletop_ei_span_ready


def test_r143_dropout_preserves_ready_span_and_sample_window(monkeypatch):
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.stage = 'whole_wire_lift'
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 0.)
    expert.rgb_tabletop_ei_baseline_frozen = True
    expert.rgb_tabletop_ei_base_loads = (5., 2.)
    expert.rgb_tabletop_ei_span_ready = True
    stereo, probe, fit = _ei_stereo_with_frame(expert)
    stereo.control_wires[0].grasps = {'left': 0, 'right': len(fit.nodes_m) - 1}
    grasps = {'left': fit.nodes_m[0], 'right': fit.nodes_m[-1]}
    monkeypatch.setattr(RoutingEIProbe, '_bimanual_sample',
                        lambda self, optical, *args: None if optical is None else (.415, .0045, .42))
    for tick in range(400, 411):
        stereo._control_frame(0, tick, 0, None, grasps, expert, raw_wire=SimpleNamespace(valid=False))
    assert probe.sample_ticks == list(range(400, 411))
    stereo._control_frame(0, 411, 0, None, grasps, expert)
    contacts = dict(left_total_n=5., left_palm_n=2., right_thumb_n=.7, right_index_n=.8)
    assert expert._rgb_tabletop_ei_pull_step(contacts, midspan_sag_m=None, dwell_age_s=6.) == 0.
    assert expert.rgb_tabletop_ei_span_ready
    assert probe.sample_ticks == list(range(400, 411))
    stereo._control_frame(0, 412, 0, None, grasps, expert, raw_wire=SimpleNamespace(valid=False))
    assert probe.lock_tick == 412
    assert expert.rgb_ei_nm2 == probe.locked


def test_r144_force_spike_at_zero_pull_and_large_slack_do_not_latch_tension():
    lane = _ei_dwell()
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    loads = dict(left_total_n=11.9, left_palm_n=5.2, right_thumb_n=.55, right_index_n=1.39)
    assert step(lane, loads, midspan_sag_m=-.02, sag_m=-.03, dwell_age_s=1.25) == routing.RGB_TABLETOP_EI_DEEP_ARCH_STEP_M
    assert not lane.rgb_tabletop_ei_tension_onset
    assert not lane.rgb_tabletop_ei_taut

    lane.rgb_tabletop_ei_pull_m = .00744
    for _ in range(6):
        assert step(lane, loads, midspan_sag_m=.037, sag_m=.033, dwell_age_s=9.) == .00012
    assert not lane.rgb_tabletop_ei_tension_onset
    assert not lane.rgb_tabletop_ei_span_ready

    lane.rgb_tabletop_ei_tension_onset = True
    assert step(lane, loads, midspan_sag_m=.037, sag_m=.033, dwell_age_s=9.) == 0.
    assert not lane.rgb_tabletop_ei_span_ready


@pytest.mark.parametrize("outlier", [.01405, .033])
def test_r172_tabletop_ei_discards_only_the_out_of_band_frame(monkeypatch, outlier):
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.stage = 'whole_wire_lift'
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 0.)
    expert.rgb_tabletop_ei_baseline_frozen = True
    expert.rgb_tabletop_ei_span_ready = True
    stereo, probe, fit = _ei_stereo_with_frame(expert)
    stereo.control_wires[0].grasps = {'left': 0, 'right': len(fit.nodes_m) - 1}
    grasps = {'left': fit.nodes_m[0], 'right': fit.nodes_m[-1]}

    def qualified_sample(self, optical, anchors, loads, tick, *args):
        sag = outlier if tick == 411 else .0045
        self.previous_midspan = (tick, .008)
        self.last_measurement = dict(span_m=.415, sag_m=sag, fit_residual_m=.0007)
        return (.415, sag, .42)

    monkeypatch.setattr(RoutingEIProbe, '_bimanual_sample', qualified_sample)
    for tick in range(400, 411):
        stereo._control_frame(0, tick, 0, None, grasps, expert)
    assert probe.sample_ticks == list(range(400, 411))
    stereo._control_frame(0, 411, 0, None, grasps, expert)
    assert probe.sample_ticks == list(range(400, 411))
    assert all(sample[1] == .0045 for sample in probe.samples)
    assert probe.locked is probe.lock_tick is expert.rgb_ei_nm2 is None
    if outlier == .01405:
        assert 'tabletop_geometry_tick' not in expert.rgb_ei_audit

    expert.rgb_tabletop_ei_span_ready = False
    stereo._control_frame(0, 412, 0, None, grasps, expert)
    assert probe.sample_ticks == list(range(400, 411))
    expert.rgb_tabletop_ei_span_ready = True
    stereo._control_frame(0, 413, 0, None, grasps, expert)
    assert probe.lock_tick == 413 and expert.rgb_ei_nm2 == probe.locked
    assert probe.sample_ticks == [*range(400, 411), 413]


@pytest.mark.parametrize('rejection', [None, 'native_bore_sweep', 'native_fixture_sdf'])
def test_r144_send_left_hold_recertifies_both_hands_and_wire(rejection):
    from functools import partial

    nominal = np.full(24, .3)
    points = np.zeros((3, 3))
    shield = partial(
        routing._rgb_route1_shield, nodes=points, velocity=None, wrists=np.zeros((2, 3)),
        stations=(0., 1.), rest_s=np.linspace(0., 1., 3), wrist_rate=.09,
        angles=np.zeros((2, 3)), anchor_rot=np.stack([np.eye(3)] * 2), scales=(1.,),
    )
    calls = []

    def right(command, predicted, *, nominal, **overrides):
        calls.append('right')
        np.testing.assert_array_equal(command, nominal)
        assert overrides == {'penetration_limit_m': routing.STRICT_BORE_LIMIT_M}
        np.testing.assert_array_equal(predicted[0], points[0])
        np.testing.assert_allclose(predicted[-1], [.3 * .09 * routing.DT_CTRL] * 3)
        return rejection if rejection == 'native_bore_sweep' else None

    def left(command, predicted, *, nominal, _skip_shared_wire):
        calls.append('left')
        np.testing.assert_array_equal(command, nominal)
        np.testing.assert_array_equal(command[15:18], np.zeros(3))
        np.testing.assert_array_equal(command[21:24], np.zeros(3))
        assert _skip_shared_wire
        return rejection

    held, reason = routing._rgb_send_left_fixture_hold(
        nominal, shield, right, left, penetration_limit_m=routing.STRICT_BORE_LIMIT_M,
    )
    np.testing.assert_array_equal(nominal, np.full(24, .3))
    if rejection == 'native_bore_sweep':
        assert calls == ['right'] and reason == rejection
    else:
        assert calls == ['right', 'left']
        if rejection:
            assert reason == 'left_native_fixture_sdf'
        else:
            assert reason is None
            np.testing.assert_array_equal(held[12:15], np.zeros(3))
            np.testing.assert_array_equal(held[18:21], np.zeros(3))
            np.testing.assert_array_equal(held[:12], nominal[:12])
            np.testing.assert_array_equal(held[15:18], nominal[15:18])
            np.testing.assert_array_equal(held[21:24], nominal[21:24])


@pytest.mark.parametrize('sag,midspan,expected', [(.00590, .01138, 0.), (.01267, .02774, routing.RGB_TABLETOP_EI_ADJUST_STEP_M)])
def test_r145_slack_and_single_hand_jitter_do_not_latch_tension(sag, midspan, expected):
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .0024
    lane.rgb_tabletop_ei_base_right_n = 2.2
    contacts = dict(left_total_n=11.6, left_palm_n=5.4, right_thumb_n=.9, right_index_n=1.3)
    for _ in range(8):
        delta = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step(
            lane, contacts, sag_m=sag, midspan_sag_m=midspan, dwell_age_s=2.,
        )
    assert delta == expected
    assert not lane.rgb_tabletop_ei_tension_onset


def test_r145_released_tension_rearms_outward_adjustment():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .004
    lane.rgb_tabletop_ei_backoff_m = .0012
    lane.rgb_tabletop_ei_tension_onset = True
    contacts = dict(left_total_n=10.1, left_palm_n=5.1, right_thumb_n=.6, right_index_n=.8)
    delta = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step(
        lane, contacts, sag_m=.016, midspan_sag_m=.018, dwell_age_s=2.,
    )
    assert delta > 0.
    assert not lane.rgb_tabletop_ei_tension_onset


def test_r146_end_moment_does_not_force_stretch_and_shallow_bending_relaxes():
    lane = _ei_dwell()
    contacts = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.7, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, contacts, sag_m=.00485, midspan_sag_m=.01516, dwell_age_s=2.) == 0.
    assert lane.rgb_tabletop_ei_span_ready
    assert step(lane, contacts, sag_m=.003254, midspan_sag_m=.019167, dwell_age_s=2.) == -.0001
    assert not lane.rgb_tabletop_ei_span_ready


def test_r147_low_left_support_respects_global_stroke_limit():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_base_loads = (3., 1.3)
    lane.rgb_tabletop_ei_unbuckled_pull_m = .007
    lane.rgb_tabletop_ei_pull_m = .022
    contacts = dict(left_total_n=3., left_palm_n=1.3, right_thumb_n=.7, right_index_n=.8)
    assert routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step(
        lane, contacts, sag_m=.015, midspan_sag_m=.017, dwell_age_s=2.,
    ) == 0.
    assert not lane.rgb_tabletop_ei_span_ready



def test_r145_peg_transfer_keeps_the_seated_chord_inboard_and_allows_early_commit():
    from dh116.env.routing import PegSpec

    peg = PegSpec('peg_0', (.420, .175, .578), half_length_m=.140)
    seats = np.array([[.55, -.04, .61], [.55, .35, .615]])
    requested = np.array([[.560, -.04, .605], [.557, .39, .575]])
    guarded = routing._rgb_tabletop_peg_transfer_targets(seats, requested, peg, .005)
    assert guarded[0, 2] > requested[0, 2]
    assert guarded[0, 0] < requested[0, 0]
    np.testing.assert_array_equal(guarded[1], requested[1])
    weight = (.175 - guarded[0, 1]) / (guarded[1, 1] - guarded[0, 1])
    cross = (1. - weight) * guarded[0] + weight * guarded[1]
    assert cross[0] <= .551 + 1.e-10
    assert cross[2] >= .599 - 1.e-10
    ready = routing._rgb_tabletop_peg_transfer_ready
    assert ready(guarded, guarded, (.6, 1.0), peg_motion_s=1.3, peg_reversed=False)
    assert not ready(guarded, guarded, (.6, 1.0), peg_motion_s=1.3, peg_reversed=True)
    assert not ready(guarded + [.030, 0., 0.], guarded, (.6, 1.0), peg_motion_s=1.3, peg_reversed=False)
    assert not ready(guarded, guarded, (.6, .2), peg_motion_s=1.3, peg_reversed=False)
    assert not ready(guarded, guarded, (.6, 1.0), peg_motion_s=.79, peg_reversed=False)


def test_r146_valid_bending_sample_can_lock_with_large_midspan_deflection(monkeypatch):
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.stage = 'whole_wire_lift'
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 0.)
    expert.rgb_tabletop_ei_baseline_frozen = True
    expert.rgb_tabletop_ei_span_ready = True
    stereo, probe, fit = _ei_stereo_with_frame(expert)
    stereo.control_wires[0].grasps = {'left': 0, 'right': len(fit.nodes_m) - 1}
    grasps = {'left': fit.nodes_m[0], 'right': fit.nodes_m[-1]}

    def measured_sample(self, optical, anchors, loads, tick, *args):
        probe.previous_midspan = (tick, .008 if tick < 411 else .019)
        return (.415, .0045, .42)

    monkeypatch.setattr(RoutingEIProbe, '_bimanual_sample', measured_sample)
    for tick in range(400, 412):
        stereo._control_frame(0, tick, 0, None, grasps, expert)
    assert probe.lock_tick == 411 and probe.locked == expert.rgb_ei_nm2
    assert expert.rgb_tabletop_ei_span_ready


def test_r146_weak_thumb_can_register_during_tabletop_ei_dwell():
    expert = _early_ei_expert()
    expert.stage = 'whole_wire_lift'
    grip = routing._rgb_send_observation_grip
    assert not grip(expert, (.28, 2.40), measured_ei=True)
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 1.)
    assert grip(expert, (.28, 2.40), measured_ei=True)
    assert grip(expert, (.20, .80), measured_ei=True)
    assert not grip(expert, (.199, 2.40), measured_ei=True)
    assert not grip(expert, (.20, .79), measured_ei=True)
    expert.stage = 'whole_wire_lift'
    expert.start_mode = 'airborne'
    assert not grip(expert, (.28, 2.40), measured_ei=True)


@pytest.mark.parametrize('midspan', [-.00506, -.00201])
@pytest.mark.parametrize('was_unbuckled', [True, False])
def test_r147_arch_at_pull_cap_holds_without_spending_inward_budget(midspan, was_unbuckled):
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .032
    lane.rgb_tabletop_ei_unbuckled = was_unbuckled
    lane.rgb_tabletop_ei_span_ready = True
    contacts = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.7, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    for _ in range(20):
        assert step(lane, contacts, sag_m=-.015, midspan_sag_m=midspan, dwell_age_s=3.) == 0.
    assert not lane.rgb_tabletop_ei_unbuckled
    assert not lane.rgb_tabletop_ei_span_ready
    assert lane.rgb_tabletop_ei_unload_m == lane.rgb_tabletop_ei_backoff_m == 0.
    assert step(lane, contacts, sag_m=.002, midspan_sag_m=.003, dwell_age_s=3.) == -.0001
    assert lane.rgb_tabletop_ei_unbuckled


def test_r147_rebuckling_can_use_remaining_stroke_unless_overloaded():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_unbuckled = True
    lane.rgb_tabletop_ei_pull_m = .010
    contacts = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.7, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, contacts, sag_m=-.015, midspan_sag_m=-.005, dwell_age_s=3.) == routing.RGB_TABLETOP_EI_SHALLOW_ARCH_STEP_M
    assert not lane.rgb_tabletop_ei_unbuckled
    contacts['left_palm_n'] = 7.4
    assert step(lane, contacts, sag_m=-.015, midspan_sag_m=-.005, dwell_age_s=3.) == 0.
    assert lane.rgb_tabletop_ei_taut
    assert lane.rgb_tabletop_ei_backoff_m == 0.


def test_r186_downward_midpoint_with_negative_bending_sag_holds_span():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .010
    lane.rgb_tabletop_ei_unbuckled = True
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.7, right_index_n=1.3)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    geometry = dict(sag_m=-.00595, midspan_sag_m=.00232, dwell_age_s=3.)
    assert step(lane, loads, **geometry) == 0.
    assert lane.rgb_tabletop_ei_unbuckled
    assert lane.rgb_tabletop_ei_unload_m == 0.
    assert lane.rgb_tabletop_ei_pull_m == .010
    assert lane.rgb_tabletop_ei_backoff_m == 0.


def test_r148_rough_repeated_arch_authorizes_only_an_outward_step():
    expert = _early_ei_expert()
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 0.)
    stereo, probe, _ = _ei_stereo_with_frame(expert)
    probe.last_measurement = dict(span_m=.41389, sag_m=-.04975, midspan_sag_m=-.03411,
                                  fit_residual_m=.006439)
    for tick in (1372, 1373, 1374):
        probe.previous_midspan = (tick, -.03411)
        stereo._publish_ei(expert, probe, window=tick, new_geometry=True)
    assert expert.rgb_ei_audit['tabletop_arch_hint_tick'] == 1374
    assert 'tabletop_geometry_tick' not in expert.rgb_ei_audit
    assert not expert.rgb_tabletop_ei_span_ready and expert.rgb_ei_nm2 is None
    stereo._publish_ei(expert, probe, window=1375, new_geometry=False)
    assert 'tabletop_arch_hint_tick' not in expert.rgb_ei_audit
    probe.last_measurement.update(sag_m=.004, midspan_sag_m=.005)
    probe.previous_midspan = (1376, .005)
    stereo._publish_ei(expert, probe, window=1376, new_geometry=True)
    assert 'tabletop_arch_hint_tick' not in expert.rgb_ei_audit
    assert 'tabletop_geometry_tick' not in expert.rgb_ei_audit


def test_r148_tabletop_bore_handover_rejects_disconnected_or_lateral_tip_jump(monkeypatch):
    from dh116.physics.routing_perception import BandedRoutingWire

    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    grip = np.array([0., -.068, 0.])
    frame = dict(tabletop_bore_handover=True, bore_center=np.zeros(3), right_fk=grip,
                 right_rotation=np.eye(3), exit_axis=np.array([0., 1., 0.]),
                 bore_half_thickness_m=.006, bore_radial_clearance_m=.003)
    poses = np.linspace(grip, [.0, .009, .0], 7)
    tracker.grasps = {'left': 71, 'right': 74}
    tracker.tip_gate = 'bilateral_cantilever'
    tracker.cantilever_pose = grip, np.eye(3)
    tracker.state = SimpleNamespace(tick=1807, nodes_m=np.vstack((np.zeros((74, 3)), poses)),
                                    tip_accepted=True)
    tracker.guide_evidence.crossing_ready = False
    grasps = {'left': np.array([0., -.43, .0]), 'right': grip}

    def propose(self, frame, grasps, tick, wire):
        self._bore_distal = poses.copy()
        return self._bore_distal

    monkeypatch.setattr(BandedRoutingWire, '_continue_bore', propose)
    tracker.state.nodes_m[75:, 0] = .020
    assert tracker._continue_bore(frame, grasps, 1808, None) is None
    assert not tracker.bore_continuation_active
    tracker.state.nodes_m[74:] = poses
    tracker.state.nodes_m[-1, 1] = .0045
    assert tracker._continue_bore(frame, grasps, 1809, None) is None
    # The older shoulder of the noncontinued optical arc crosses the sleeve.
    tracker.state.nodes_m[74:] = poses
    np.testing.assert_array_equal(tracker._continue_bore(frame, grasps, 1810, None), poses)


def test_r156_tabletop_lift_bias_only_extends_short_calibrated_spans():
    sweep = routing._rgb_tabletop_unbuckle_y
    assert sweep(0., .408) == 0.
    assert sweep(.25, .408) == pytest.approx(.007)
    assert sweep(.50, .408) == pytest.approx(.014)
    assert sweep(1., .408) == pytest.approx(.008)
    assert sweep(1.01, .408) == pytest.approx(.008)
    assert sweep(.50, .419) == pytest.approx(.003)
    assert sweep(.50, .42732) == 0.
    assert sweep(1., .42732) == 0.


@pytest.mark.parametrize('midspan', [-.0020, .000499, .0005, .000754, .00175])
@pytest.mark.parametrize('taut', [False, True])
def test_r152_inward_adjustment_requires_downward_midspan(midspan, taut):
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .01464
    lane.rgb_tabletop_ei_taut = taut
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.7, right_index_n=1.3)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    expected = -.0001 if midspan >= .0005 else (0. if taut else routing.RGB_TABLETOP_EI_SHALLOW_ARCH_STEP_M)
    assert step(lane, loads, sag_m=.000478, midspan_sag_m=midspan, dwell_age_s=2.) == expected
    assert lane.rgb_tabletop_ei_unload_m == (0. if taut else max(0., -expected))
    assert lane.rgb_tabletop_ei_backoff_m == (max(0., -expected) if taut else 0.)
    assert not lane.rgb_tabletop_ei_span_ready


def test_r152_does_not_back_off_on_adequate_sag_even_if_taut():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_taut = True
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.7, right_index_n=1.3)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, loads, sag_m=routing.RGB_TABLETOP_EI_MIN_SAG_M, midspan_sag_m=.005, dwell_age_s=2.) == 0.
    assert lane.rgb_tabletop_ei_backoff_m == 0.


def test_r149_only_whole_lift_can_recover_opposition_at_thumb_limit():
    q = np.array([.260, .312, .733, 1.15, 1.15, 1.15])
    adjust = routing._rgb_terminal_lift_pinch
    np.testing.assert_equal(adjust(q, q, q, (.046, 3.64), whole_lift=False)[0], .260)
    assert adjust(q, q, q, (.046, 3.64), whole_lift=True)[0] == pytest.approx(.2635)
    assert adjust(q, q, q, (.111, 1.88), whole_lift=True)[0] == pytest.approx(.2635)
    q[0] = .313
    assert adjust(q, q, q, (.046, 3.64), whole_lift=True)[0] == pytest.approx(.315)


def test_r150_arch_overload_recovers_after_four_consecutive_clear_windows():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .00144
    lane.rgb_tabletop_ei_base_loads = (11.38, 5.32)
    loads = dict(left_total_n=14.172, left_palm_n=7.14, right_thumb_n=.7, right_index_n=1.3)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    arch = dict(sag_m=-.02923, midspan_sag_m=-.02156, dwell_age_s=3.)
    assert step(lane, loads, **arch) == 0.
    assert lane.rgb_tabletop_ei_taut
    loads.update(left_total_n=10.36, left_palm_n=4.61)
    for _ in range(3):
        assert step(lane, loads, **arch) == 0.
    assert step(lane, loads, sag_m=None, midspan_sag_m=None, dwell_age_s=3.) == 0.
    for _ in range(3):
        assert step(lane, loads, **arch) == 0.
        assert lane.rgb_tabletop_ei_taut
    assert step(lane, loads, **arch) == routing.RGB_TABLETOP_EI_DEEP_ARCH_STEP_M
    assert not lane.rgb_tabletop_ei_taut
    assert lane.rgb_tabletop_ei_backoff_m == lane.rgb_tabletop_ei_unload_m == 0.


def test_r153_deep_arch_advances_to_32mm_without_relative_tension_onset():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .015
    lane.rgb_tabletop_ei_base_right_n = 1.4
    contacts = dict(left_total_n=12., left_palm_n=6.3, right_thumb_n=.9, right_index_n=1.5)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    geometry = dict(sag_m=-.020, midspan_sag_m=-.0061, dwell_age_s=2.)
    windows = int(np.ceil((.032 - lane.rgb_tabletop_ei_pull_m) / routing.RGB_TABLETOP_EI_DEEP_ARCH_STEP_M))
    for _ in range(windows):
        delta = step(lane, contacts, **geometry)
        assert 0. <= delta <= .008 / 60.
        lane.rgb_tabletop_ei_pull_m += delta
    assert lane.rgb_tabletop_ei_pull_m == pytest.approx(.032)
    assert not lane.rgb_tabletop_ei_tension_onset
    assert step(lane, contacts, **geometry) == 0.
    assert lane.rgb_tabletop_ei_backoff_m == 0.


def test_r153_first_clear_midspan_caps_extra_pull_even_after_rebuckling():
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_pull_m = .022
    contacts = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, contacts, sag_m=.005, midspan_sag_m=.005, dwell_age_s=2.) == 0.
    assert lane.rgb_tabletop_ei_unbuckled_pull_m == .022
    lane.rgb_tabletop_ei_pull_m = .03695
    assert step(lane, contacts, sag_m=.016, midspan_sag_m=.018, dwell_age_s=3.) == pytest.approx(.00005)
    lane.rgb_tabletop_ei_pull_m = .032
    assert step(lane, contacts, sag_m=-.020, midspan_sag_m=-.008, dwell_age_s=3.) == pytest.approx(0.)
    lane.rgb_tabletop_ei_pull_m = .037
    assert step(lane, contacts, sag_m=.016, midspan_sag_m=.018, dwell_age_s=3.) == pytest.approx(0.)
    assert lane.rgb_tabletop_ei_unbuckled_pull_m == .022


@pytest.mark.parametrize('y,loads,wanted_y,limit', [
    (.03, (.8, 1.5), True, .00090),
    (.03, (1.4, 6.27), False, .00035),
    (-.03, (1.4, 6.27), True, .00035),
])
def test_r153_tabletop_peg_seating_caps_grasp_motion_and_brakes_loaded_axial_feed(y, loads, wanted_y, limit):
    measured = np.array([.546, .320, .822])
    target = measured + np.array([0., y, .015])
    fitted = routing._rgb_tabletop_peg_seat_pocket(measured, target, loads)
    shift = fitted - measured
    assert np.linalg.norm(shift) == pytest.approx(limit)
    assert (abs(shift[1]) > 1.e-9).item() is wanted_y
    assert shift[2] > 0.


def test_r154_arch_geometry_can_continue_only_through_five_transient_rejections():
    resolve = routing._rgb_tabletop_ei_control_geometry
    arch = dict(midspan_sag_m=-.014, sag_m=-.023)
    fresh = dict(tabletop_geometry_tick=1400, optical_measurement=arch)
    measurement, cached = resolve(fresh, 1400, None)
    assert measurement == arch
    for tick in range(1401, 1406):
        rejected = dict(status='suspension_sag_unsettled', optical_measurement=arch)
        measurement, cached = resolve(rejected, tick, cached)
        assert measurement == arch
    assert resolve(rejected, 1406, cached) == (None, None)
    assert resolve(dict(status='suspension_grasp_not_settled'), 1401, cached) == (None, None)
    newer = dict(midspan_sag_m=.003, sag_m=.004)
    assert resolve(dict(tabletop_geometry_tick=1401, optical_measurement=newer), 1401, cached) == (newer, None)
    assert resolve(dict(tabletop_arch_hint_tick=1401, optical_measurement=arch), 1401, None) == (arch, None)


def test_r154_hanging_sag_resumes_after_transient_above_limit_left_load():
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_base_right_n = 1.73
    lane.rgb_tabletop_ei_pull_m = .00012
    geometry = dict(midspan_sag_m=.0248, sag_m=.0165, dwell_age_s=2.)
    loads = dict(left_total_n=14.23, left_palm_n=6., right_thumb_n=.67, right_index_n=1.39)
    assert step(lane, loads, **geometry) == 0.
    assert lane.rgb_tabletop_ei_taut
    loads.update(left_total_n=9.35, left_palm_n=4.04, right_index_n=2.)
    for _ in range(4):
        assert step(lane, loads, **geometry) == 0.
        assert lane.rgb_tabletop_ei_taut
    loads['right_index_n'] = 1.39
    for _ in range(3):
        assert step(lane, loads, **geometry) == 0.
        assert lane.rgb_tabletop_ei_taut
    assert step(lane, loads, **geometry) == .00012
    assert not lane.rgb_tabletop_ei_taut
    assert lane.rgb_tabletop_ei_backoff_m == lane.rgb_tabletop_ei_unload_m == 0.


def test_r164_tabletop_bore_retracts_off_axis_tip_with_measured_rim_contact():
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.phase = 'insert'
    ctrl.throat_entered = ctrl.in_throat = True
    axis = np.array([0., 1., 0.])
    step = routing._rgb_tabletop_bore_entry_step
    delta = step(ctrl, np.array([.010, .008, .005]), axis=axis, rim_n=.17, clearance_m=.003,
                 tip_verified=True, sweep_certified=True)
    np.testing.assert_allclose(delta, [0., -.00055, 0.], atol=1.e-12)
    assert ctrl.phase == 'retract'
    assert not ctrl.throat_entered and not ctrl.in_throat


def test_r156_tabletop_bore_steers_the_observed_tip_before_resuming_feed():
    ctrl = routing.ContinuousBoreInsertion()
    axis = np.array([0., 1., 0.])
    step = routing._rgb_tabletop_bore_entry_step
    kw = dict(axis=axis, rim_n=0., clearance_m=.003, sweep_certified=True)
    delta = step(ctrl, np.array([.002, -.016, .052]), tip_verified=True, **kw)
    assert delta[1] == 0. and delta[2] < 0.
    assert not ctrl.throat_entered
    np.testing.assert_array_equal(step(ctrl, np.full(3, np.nan), tip_verified=False, **kw), np.zeros(3))
    assert ctrl.phase == 'align'
    delta = step(ctrl, np.array([.0005, -.012, .0008]), tip_verified=True, **kw)
    assert delta[1] > 0.
    assert not ctrl.throat_entered


@pytest.mark.parametrize('verified,axial,radial,feeds', [
    (False, -.045, .005, True),
    (True, -.045, .005, True),
    (False, -.012, .002, True),
    (True, -.020, .005, True),
    (True, -.020, .0038, True),
])
def test_r157_tabletop_entry_approaches_far_from_face_and_preserves_near_face_alignment(
    verified, axial, radial, feeds,
):
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.phase = 'insert'
    displacement = routing._rgb_tabletop_bore_entry_step(
        ctrl, np.array([radial, axial, 0.]), axis=np.array([0., 1., 0.]), rim_n=0.,
        clearance_m=.003, tip_verified=verified, sweep_certified=True,
    )
    assert (displacement[1] > 0.).item() is feeds
    assert displacement[0] < 0.
    assert not ctrl.throat_entered


def test_r157_peg_transfer_limits_retraction_from_the_seated_pocket():
    from dh116.env.routing import PegSpec

    peg = PegSpec('peg_0', (.420, .175, .578), half_length_m=.140)
    start = np.array([[.55, -.04, .61], [.55, .414, .615]])
    requested = np.array([[.560, -.04, .605], [.51, .341, .575]])
    desired = routing._rgb_tabletop_peg_transfer_targets(
        start, requested, peg, .005, forward=np.array([0., 1., 0.]),
    )
    assert desired[1, 1] == pytest.approx(.384)
    assert desired[1, 0] == requested[1, 0]
    assert desired[1, 2] == requested[1, 2]
    weight = (.175 - desired[0, 1]) / (desired[1, 1] - desired[0, 1])
    assert ((1. - weight) * desired[0] + weight * desired[1])[0] <= .551 + 1.e-10


def test_r158_tabletop_prestage_uses_live_tip_and_interior_axial_target():
    center = np.array([.51, .48, .575])
    axis = np.array([0., 1., 0.])
    right = center + [.012, -.263, .060]
    pose = routing._rgb_tabletop_send_stage_pocket(center, axis, .150)
    assert (pose - center) @ axis == pytest.approx(-.145)
    verified_tip = center + [.019, -.024, .031]
    correction = routing._rgb_tabletop_prestage_tip_trim(verified_tip, center, axis, .024)
    assert correction[0] < 0. and correction[2] < 0. and correction[1] == 0.
    assert np.linalg.norm(correction) <= .024 + 1.e-12
    assert (right - center) @ axis < -.100


def test_r158_prestage_rejects_false_commit_with_lost_peg_or_unverified_tip():
    center = np.array([.51, .48, .575])
    axis = np.array([0., 1., 0.])
    pockets = np.array([[.51, .03, .630], center + [0., -.086, .005]])
    good = dict(center=center, forward=axis, half_thickness_m=.006,
                tip=center + [.002, -.022, .004], peg_intact=True)
    ready = routing._rgb_tabletop_peg_transfer_ready
    kw = dict(peg_motion_s=1.4, peg_reversed=False)
    assert ready(pockets, pockets, (.7, 1.4), **kw, entry=good)
    for bad in ({'peg_intact': False}, {'tip': None}, {'tip': center + [0., -.020, .011]},
                {'tip': center + [0., .010, 0.]}):
        assert not ready(pockets, pockets, (.7, 1.4), **kw, entry=good | bad)
    far = pockets.copy()
    far[1, 1] -= .03
    assert not ready(far, pockets, (.7, 1.4), **kw, entry=good)


def test_r158_prestage_peg_feedback_lifts_before_drawing_a_low_crossing_inboard():
    from dh116.env.routing import PegSpec

    peg = PegSpec('peg_0', (.420, .175, .578), half_length_m=.140)
    measured = np.array([[.54, -.035, .625], [.55, .390, .620]])
    desired = measured + [-.020, .012, -.015]
    step = routing._rgb_tabletop_peg_prestage_step
    low = step(measured, desired, [.584, .175, .566], peg, .005)
    assert (low[:, 2] > measured[:, 2]).all()
    np.testing.assert_array_equal(low[:, 0], measured[:, 0])
    high = step(measured, desired, [.584, .175, .655], peg, .005)
    assert (high[:, 0] < measured[:, 0]).all()
    assert np.linalg.norm(high - measured, axis=1).max() <= .0012 + 1.e-12


def test_tabletop_ei_bending_span_accepts_hanging_sag_and_rejects_outliers():
    bending_span = routing._rgb_tabletop_ei_bending_span
    assert not bending_span(.003693, .01184)
    assert bending_span(.0041, .01184)
    assert bending_span(.0062, .01184)
    assert bending_span(.006970, .01184)
    assert not bending_span(.014001, .020)


def test_r159_tabletop_peg_span_pays_out_without_over_retracting():
    measured = np.array([[.52, .02, .70], [.52, .41, .70]])
    requested = measured + [[0., -.12, 0.], [0., .01, 0.]]
    center, axis = np.array([.52, .50, .70]), np.array([0., 1., 0.])
    waypoint = np.array([.52, .20, .70])

    # The old limiter sacrifices the right approach to satisfy a long left command.
    old = routing._fit_routing_material_span(requested, .405, waypoint, move_right_first=True)
    assert (old[1] - center) @ axis < -.115
    fitted = routing._rgb_tabletop_peg_span(
        requested, measured, .405, waypoint, center, axis, (1.0, 1.0), reserve_m=.012,
    )
    assert -.115 <= (fitted[1] - center) @ axis <= -.075
    assert routing._routing_path_length(fitted, waypoint) <= .405 - .012 + 1.e-9
    assert np.linalg.norm(fitted[1] - measured[1]) <= .00090 + 1.e-9

    # A lane already behind the boundary must not retreat farther under tension.
    measured[1, 1] = .297
    fitted = routing._rgb_tabletop_peg_span(
        requested, measured, .270, waypoint, center, axis, (4., 7.), reserve_m=.012,
    )
    assert fitted[1, 1] >= measured[1, 1]
    assert routing._routing_path_length(fitted, waypoint) <= routing._routing_path_length(measured, waypoint) + 1.e-9


@pytest.mark.parametrize(('axial', 'table', 'ready'), [
    (-.145001, 0., False), (-.145, 0., True), (-.090, 0., True),
    (-.0595, 0., True), (-.0482, 0., True), (-.0365, 0., True),
    (-.025, 0., True), (-.024999, 0., True), (.0349, 0., True),
    (-.203, 0., False), (-.238, 0., False), (-.090, .01, False),
])
def test_r161_tabletop_peg_handoff_requires_safe_axial_range_and_no_table_support(axial, table, ready):
    assert routing._rgb_tabletop_peg_handoff_ready(axial, (1.0, 1.0), table) is ready


def test_r160_tabletop_ei_admits_measured_orange_sag_in_widened_band():
    bending_span = routing._rgb_tabletop_ei_bending_span
    for sag, midspan in ((.0037, .0065), (.003789, .006581), (.006396, .010481),
                         (.006663, .012132), (.0068, .012132)):
        assert bending_span(sag, midspan)
    assert not bending_span(.003699, .0065)
    assert bending_span(.0075, .018)
    assert not bending_span(.007501, .018)


def test_r160_tabletop_peg_recenters_near_side_with_span_guard():
    measured = np.array([[.52, .15, .65], [.52, .439, .70]])
    requested = measured + [[0., 0., -.035], [0., .010, 0.]]
    center, axis = np.array([.52, .50, .70]), np.array([0., 1., 0.])
    waypoint = np.array([.52, .20, .65])
    args = (requested, measured, .405, waypoint, center, axis)
    fit = routing._rgb_tabletop_peg_span
    normal = fit(*args, (1.2, 2.3), reserve_m=.012)
    assert normal[1, 1] < measured[1, 1]
    assert normal[0, 2] == pytest.approx(measured[0, 2] - .0015)
    assert routing._routing_path_length(normal, waypoint) <= .405 - .012
    overloaded = fit(*args, (1.2, 7.0), reserve_m=.012)
    assert np.linalg.norm(overloaded[1] - measured[1]) <= .00035 + 1.e-9


def test_r160_tabletop_peg_trim_tracks_verified_clearance_before_timeout():
    trim = routing._rgb_tabletop_peg_seat_trim
    assert trim(0., .80, .032, .0) > 0.
    assert trim(.02, .80, .003, .0) == .02
    assert trim(.02, .80, .032, .05) == .02
    assert trim(.046, 4.00, .032, .0) == pytest.approx(.046)



def test_r173_late_tabletop_descent_waits_for_contact_and_keeps_a_bounded_deadline():
    tune = routing._rgb_tabletop_late_peg_seat
    timeout, drop = tune(start_age_s=4.94, trim_m=.02513)
    assert timeout == pytest.approx(9.19)
    assert drop == pytest.approx(.05026)
    assert tune(start_age_s=6.45, trim_m=.046) == (9.5, .085)
    assert tune(start_age_s=1.20, trim_m=.046) == (6.50, .035)
    assert not routing._rgb_peg_seat_contact({'crossing_xyz_m': (0., 0., 0.)}, None, .005, 0.)


def test_r161_near_bore_transfer_can_stage_at_its_bounded_target():
    from dh116.env.routing import PegSpec

    peg = PegSpec('peg_0', (.420, .175, .578), half_length_m=.140)
    center, axis = np.array([.51, .48, .575]), np.array([0., 1., 0.])
    initial_axial = -.0365
    start = np.stack(([.55, -.04, .61], center + [.024, initial_axial, .043]))
    goal = routing._rgb_tabletop_send_stage_pocket(center, axis, .075)
    targets = routing._rgb_tabletop_peg_transfer_targets(
        start, np.stack((start[0], goal)), peg, .005, forward=axis,
    )
    assert (targets[1] - center) @ axis == pytest.approx(initial_axial - .030)

    config = dict(center=center, forward=axis, half_thickness_m=.006, peg_intact=True,
                  tip=center + [.002, -.022, .004])
    ready = routing._rgb_tabletop_peg_transfer_ready
    kw = dict(peg_motion_s=1.4, peg_reversed=False)
    assert ready(targets, targets, (.7, 1.4), **kw, entry=config)
    premature = targets.copy()
    premature[1] += .013 * axis
    assert not ready(premature, targets, (.7, 1.4), **kw, entry=config)
    assert not ready(targets, targets, (.7, 1.4), **kw, entry=config | {'tip': None})
    assert not ready(targets, targets, (.7, 1.4), **kw, entry=config | {'peg_intact': False})

    # Preserve the axial brake even while the optical crossing geometry is invalid.
    bad_left = start[0].copy()
    bad_left[1] = .20
    guarded = routing._rgb_tabletop_peg_transfer_targets(
        start, np.stack((bad_left, goal)), peg, .005, forward=axis,
    )
    np.testing.assert_allclose(guarded[1], targets[1])


def test_r205_pre_stage_requires_coarse_pose_even_after_deadline():
    center, axis = np.array([.515, .480, .587]), np.array([0., 1., 0.])
    targets = np.array([[.49, .02, .56], [.515, .3922, .594]])
    measured = targets + [[0., 0., .0005], [0., .0034, .024]]
    entry = dict(center=center, forward=axis, half_thickness_m=.006, peg_intact=True,
                 tip=center + [.0126, -.024, .0520], overhang_m=.0614, rim_n=0.)
    ready = routing._rgb_tabletop_peg_transfer_ready
    kw = dict(peg_motion_s=2.05, peg_reversed=False, stage_age_s=2.05)
    assert not ready(measured, targets, (.74, 3.69), **kw, entry=entry)
    measured[1,2] = targets[1,2]+.010
    assert ready(measured, targets, (.74, 3.69), **kw, entry=entry)
    assert ready(measured, targets, (.74, 3.69), **kw | {'peg_motion_s': .9}, entry=entry | {'tip': None})
    assert not ready(measured, targets, (.74, 3.69), **kw | {'stage_age_s': 2.04}, entry=entry)
    assert not ready(measured, targets, (.34, 3.69), **kw, entry=entry)
    assert not ready(measured, targets, (.74, 3.69), **kw, entry=entry | {'peg_intact': False})
    assert not ready(measured, targets, (.74, 3.69), **kw, entry=entry | {'rim_n': .15})
    assert not ready(measured, targets, (.74, 3.69), **kw | {'peg_reversed': True}, entry=entry)
    farther = measured.copy()
    farther[1] -= .018 * axis
    assert not ready(farther, targets, (.74, 3.69), **kw, entry=entry)


def test_r164_single_clear_rim_optical_outlier_does_not_cancel_verified_feed():
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.phase = 'insert'
    ctrl.filtered_tip_offset = np.array([.001, -.005, 0.])
    axis = np.array([0., 1., 0.])
    delta = routing._rgb_tabletop_bore_entry_step(
        ctrl, np.array([.007, -.003, 0.]), axis=axis, rim_n=0., clearance_m=.003,
        tip_verified=True, sweep_certified=True,
    )
    assert delta[1] > 0. and delta[0] < 0.
    assert ctrl.phase == 'insert'
    assert np.linalg.norm(ctrl.integral_m) > 0.


def test_r164_clear_rim_misalignment_recenters_without_optical_only_retract():
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.integral_m[:] = [-.00004, 0., 0.]
    axis = np.array([0., 1., 0.])
    delta = routing._rgb_tabletop_bore_entry_step(
        ctrl, np.array([.006, -.006, 0.]), axis=axis, rim_n=0., clearance_m=.003,
        tip_verified=True, sweep_certified=True,
    )
    assert delta[1] == pytest.approx(0.) and delta[0] < 0.
    assert ctrl.phase == 'align'
    np.testing.assert_allclose(ctrl.integral_m, [-.00004, 0., 0.])
    ctrl.rejected = True
    rejected_delta = routing._rgb_tabletop_bore_entry_step(
        ctrl, np.array([.006, -.006, 0.]), axis=axis, rim_n=0., clearance_m=.003,
        tip_verified=True, sweep_certified=False,
    )
    assert rejected_delta[1] < 0. and ctrl.phase == 'retract'


def test_r166_tabletop_entry_retains_throat_across_occlusion_under_live_fk_support():
    ctrl = routing.ContinuousBoreInsertion()
    axis = np.array([0., 1., 0.])
    step = routing._rgb_tabletop_bore_entry_step
    common = dict(axis=axis, rim_n=0., clearance_m=.003, sweep_certified=True)
    assert step(ctrl, np.array([.001, .002, 0.]), tip_verified=True, in_throat=True, **common)[1] > 0.
    assert ctrl.throat_entered and ctrl.in_throat
    assert step(ctrl, np.array([.001, -.006, 0.]), tip_verified=False, in_throat=True, **common)[1] > 0.
    assert ctrl.throat_entered and ctrl.in_throat
    step(ctrl, np.array([.001, -.010, 0.]), tip_verified=True, in_throat=True, **common)
    assert not ctrl.throat_entered

    # Wrist projection alone cannot prove throat occupancy for a long, offset stub.
    step(ctrl, np.array([.020, .006, 0.]), tip_verified=False, in_throat=True, **common)
    assert not ctrl.throat_entered and not ctrl.in_throat


def test_r166_peg_transfer_can_keep_the_loaded_left_pocket_at_its_upstream_position():
    from dh116.env.routing import PegSpec

    peg = PegSpec('peg_0', (.420, .175, .578), half_length_m=.140)
    start = np.array([[.498, -.024, .623], [.541, .367, .674]])
    requested = np.array([[.498, -.024, .623], [.524, .385, .592]])
    held_left = np.array([.508, .069, .638])
    axis = np.array([0., 1., 0.])
    target = routing._rgb_tabletop_peg_transfer_targets
    adopted = target(start, requested, peg, .005, forward=axis, held_left=held_left)
    assert adopted[0] @ axis == pytest.approx(held_left @ axis)
    assert abs(adopted[0, 2] - held_left[2]) <= .025
    assert target(start, requested, peg, .005, forward=axis)[0, 1] == pytest.approx(start[0, 1])

    too_close = held_left.copy()
    too_close[1] = .130
    guarded = target(start, requested, peg, .005, forward=axis, held_left=too_close)
    assert guarded[0, 1] == pytest.approx(start[0, 1])


@pytest.mark.parametrize('rim_n', [.0706, .1126, .1478, .1599])
def test_r167_light_rim_graze_recenters_without_retraction_or_probe_reset(rim_n):
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.phase = 'insert'
    ctrl.integral_m[:] = [-.00004, 0., 0.]
    axis = np.array([0., 1., 0.])
    delta = routing._rgb_tabletop_bore_entry_step(
        ctrl, np.array([.009, .0067, .006]), axis=axis, rim_n=rim_n, clearance_m=.003,
        tip_verified=True, sweep_certified=True,
    )
    assert delta[1] >= 0. and delta[0] < 0.
    assert ctrl.phase != 'retract' and ctrl.probe_index == 0
    assert ctrl.integral_m[0] < 0.


def test_r167_rim_backoff_stops_at_budget_and_recovers_radially():
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.phase = 'insert'
    axis = np.array([0., 1., 0.])
    step = routing._rgb_tabletop_bore_entry_step
    kwargs = dict(axis=axis, rim_n=.20, clearance_m=.003, tip_verified=True, sweep_certified=True)
    offset = np.array([.008, .006, .010])
    remaining = .005
    for _ in range(20):
        delta = step(ctrl, offset, **kwargs, rim_backoff_room_m=remaining)
        remaining += delta[1]
        assert remaining >= -1.e-12
    assert remaining == pytest.approx(0.)
    assert delta[1] == 0. and delta[0] < 0.
    assert ctrl.phase != 'retract'


def test_r167_near_mouth_radial_innovation_is_slew_limited_independently_of_axial_tip():
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.phase = 'insert'
    ctrl.filtered_tip_offset = np.array([-.00134, .0005, .030])
    axis = np.array([0., 1., 0.])
    routing._rgb_tabletop_bore_entry_step(
        ctrl, np.array([.00589, .0027, .030]), axis=axis, rim_n=0., clearance_m=.003,
        tip_verified=True, sweep_certified=True,
    )
    assert ctrl.filtered_tip_offset[0] <= -.00134 + .002 + 1.e-12
    assert ctrl.filtered_tip_offset[1] == pytest.approx(.0027)


def test_r168_bounded_tabletop_prestage_hands_off_to_alignment_without_visual_settle():
    ready = routing._rgb_tabletop_peg_transfer_deadline_ready
    inputs = dict(stage_age_s=3.25, peg_motion_s=1.07, loads=(.20, 2.1),
                  left_load_n=.40, axial_m=-.087, target_axial_m=-.084, tip_axial_m=-.019,
                  peg_reversed=False, rim_n=0., peg_intact=True)
    assert ready(**inputs)
    assert ready(**(inputs | {'stage_age_s': 3.0, 'peg_motion_s': 2.80}))
    assert not ready(**(inputs | {'stage_age_s': 3.249, 'peg_motion_s': 2.799}))
    for unsafe in (
        {'loads': (.199, 2.1)}, {'left_load_n': .399}, {'axial_m': -.1451}, {'axial_m': -.0249},
        {'tip_axial_m': .0193}, {'tip_axial_m': -.0059}, {'target_axial_m': -.101},
        {'peg_reversed': True}, {'rim_n': .15}, {'peg_intact': False},
    ):
        assert not ready(**(inputs | unsafe))


def test_r169_tabletop_send_preserves_thumb_headroom_while_bilateral_hold_is_active():
    base = np.array([.260, .305, .813, 1.15, 1.15, 1.15])
    force = (.31, 1.20)
    airborne = routing.AdmittanceFingerController().pinch(base, base, force)
    assert airborne[1] == pytest.approx(.305)
    controller = routing.AdmittanceFingerController()
    target = base.copy()
    for _ in range(12):
        target = routing._rgb_tabletop_send_pinch(controller, target, target, force)
    assert target[1] == pytest.approx(.312)
    assert target[2] <= .885
    relieved = routing._rgb_tabletop_send_pinch(controller, target, target, (3.6, 1.2))
    assert relieved[1] < target[1]
    assert routing.RGB_TABLETOP_SEND_TIMEOUT_S == 16.



def test_r173_tabletop_send_accepts_measured_bilateral_load_for_feed_and_observation():
    expert = _early_ei_expert()
    expert.rgb_route1 = True
    expert.stage = 'thread_send'
    expert.send_staged = True
    motion = np.array([[0., .0002, 0.], [.0001, .0003, 0.]])
    axis = np.array([0., 1., 0.])
    grip = routing._rgb_send_observation_grip
    feed = routing._rgb_route1_send_motion
    for loads in ((.199, 1.738), (.128, 2.407), (.08, .73), (.40, .40)):
        assert grip(expert, loads, measured_ei=True)
        np.testing.assert_array_equal(feed(motion, axis, loads, tabletop=True), motion)
    for loads in ((.079, 1.56), (.08, .71), (.39, .40)):
        assert not grip(expert, loads, measured_ei=True)
        np.testing.assert_array_equal(feed(motion, axis, loads, tabletop=True), motion * [1., 0., 1.])

    expert.start_mode = 'airborne'
    assert not grip(expert, (.28, 1.56), measured_ei=True)
    assert grip(expert, (.35, .35), measured_ei=True)
    np.testing.assert_array_equal(feed(motion, axis, (.28, 1.56)), motion * [1., 0., 1.])



def test_r173_saturated_tabletop_thumb_adjusts_opposition_without_more_flexion():
    q = np.array([.260, .312, .813, 1.15, 1.15, 1.15])
    regulate = routing._rgb_tabletop_send_pinch
    controller = routing.AdmittanceFingerController()
    weak = regulate(controller, q, q, (.199, 1.738))
    assert 0. < weak[0] - q[0] <= .0012
    assert weak[1] == pytest.approx(.312)
    for _ in range(100):
        weak = regulate(controller, weak, weak, (.128, 2.407))
    assert weak[0] <= .315
    assert weak[1] <= .312

    balanced = regulate(controller, q, q, (.45, 1.738))
    assert balanced[0] == q[0]
    overloaded = regulate(controller, q, q, (.199, 3.60))
    assert overloaded[0] <= q[0] and overloaded[2] < q[2]


def test_r174_staged_send_rejects_a_tip_already_past_the_entrance():
    axis = np.array([0., 1., 0.])
    center = np.array([.51, .48, .575])
    pockets = np.array([[.51, .03, .63], center + [0., -.094, .025]])
    entry = dict(center=center, forward=axis, half_thickness_m=.006, peg_intact=True,
                 tip=center + [.002, .0179, .085], overhang_m=.0614)
    inputs = dict(peg_motion_s=2.3, peg_reversed=False, stage_age_s=2.3)
    ready = routing._rgb_tabletop_peg_transfer_ready
    assert not ready(pockets, pockets, (.7, 1.4), **inputs, entry=entry)
    assert ready(pockets, pockets, (.7, 1.4), **inputs, entry=entry | {'tip': None})
    assert not ready(pockets, pockets, (.7, 1.4), **inputs,
                     entry=entry | {'tip': None, 'overhang_m': .0875})


def test_r174_tabletop_target_makes_room_for_the_registered_overhang():
    center, axis = np.array([.51, .48, .575]), np.array([0., 1., 0.])
    pose = routing._rgb_tabletop_send_stage_pocket(center, axis, .0875, half_thickness_m=.006)
    assert (pose - center) @ axis == pytest.approx(-.1135)


def test_r174_tabletop_span_projection_does_not_retract_against_clear_bore_feed():
    axis = np.array([0., 1., 0.])
    measured = np.array([[.54, -.05, .65], [.54, .39, .65]])
    guard = routing._guard_airborne_anchor_span
    desired = measured + [[0., .00065, 0.], [.0003, .0003, 0.]]
    safe = guard(desired, measured, .405, None, slip_m=.0027, left_load_n=5.,
                 tabletop_axis=axis, allow_right_retreat=False)
    assert (safe[1] - measured[1]) @ axis == pytest.approx(.00030)
    blocked = measured + [[0., 0., 0.], [0., .001, 0.]]
    safe = guard(blocked, measured, .405, None, slip_m=.0027, left_load_n=0.,
                 tabletop_axis=axis, allow_right_retreat=False)
    np.testing.assert_allclose(safe, measured)
    backoff = measured + [[0., 0., 0.], [0., -.0005, 0.]]
    safe = guard(backoff, measured, .405, None, slip_m=.0027, left_load_n=0.,
                 tabletop_axis=axis, allow_right_retreat=True)
    np.testing.assert_allclose(safe, backoff)


def test_r175_fully_static_left_hand_allows_clear_right_feed_under_native_guards():
    from functools import partial

    from dh116.rl.routing_mpc import NativeRightWristGuard

    spec = routing.preset_routing_boards()['horizontal_single_bore'].bores[0].bore
    axis = spec.frame[:, 1]
    center = np.asarray(spec.center_m)
    nodes = center + np.linspace(-.15, .08, 41)[:, None] * axis
    pose = np.array([[.500, .0, .600, 1., 0., 0., 0.]])
    nominal = np.zeros(24)
    nominal[:6] = .30
    nominal[15:18] = .15 * axis

    guard = object.__new__(NativeRightWristGuard)
    guard.centers = np.zeros((1, 3))
    guard.radii = np.zeros(1)
    guard.link_covers = ()
    guard.link_names = ('wrist',)
    guard.fixture_names = ('peg_0',)
    guard.fixtures = ((np.array([.499756, 0., 0.]), np.eye(3),
                       None, None, None, None, lambda points: points[:, 0]),)
    guard.bores = (spec,)
    guard.table_top_m, guard.wire_radius_m = .3, .005
    poses = np.array([[.51, 0., .60], [.50, 0., .60]])
    kwargs = dict(nodes=nodes, q=np.ones((2, 6)), pos=poses, angles=np.zeros((2, 3)),
                  q_low=np.zeros(6), q_high=np.ones(6) * 2., anchor_pos=pose[0, :3],
                  anchor_rot=np.eye(3), mount_limit=.42, wrist_rate=.09, angular_limit=1.42,
                  bore_axis=axis, spatial=True)
    right = partial(guard.verify, right_mesh_poses=pose + [.010, 0., 0., 0., 0., 0., 0.], **kwargs)
    left = partial(guard.verify, right_mesh_poses=pose, **kwargs)
    shield = partial(routing._rgb_route1_shield, nodes=nodes, velocity=None, wrists=poses,
                     stations=(None, None), rest_s=np.linspace(0., 1., len(nodes)), wrist_rate=.09,
                     angles=np.zeros((2, 3)), anchor_rot=np.stack([np.eye(3)] * 2), scales=(1.,))
    hold = routing._rgb_send_left_fixture_hold
    _, reason = hold(nominal, shield, right, left, penetration_limit_m=routing.STRICT_BORE_LIMIT_M)
    assert reason == 'left_native_fixture_sdf'
    fixed, reason = hold(nominal, shield, right, left, freeze_fingers=True,
                         penetration_limit_m=routing.STRICT_BORE_LIMIT_M)
    assert reason is None
    np.testing.assert_array_equal(fixed[np.r_[0:6, 12:15, 18:21]], 0.)
    np.testing.assert_array_equal(fixed[15:18], nominal[15:18])

    blocked, reason = hold(
        nominal, partial(shield, nodes=nodes + .006 * spec.frame[:, 0]), right, left, freeze_fingers=True,
        penetration_limit_m=routing.STRICT_BORE_LIMIT_M,
    )
    assert reason == 'native_bore_sweep'
    assert not blocked.any()


def test_r175_verified_tip_can_shift_prestage_target_behind_the_nominal_on_lag():
    setback = routing._rgb_tabletop_prestage_setback
    nominal = -.0935
    target = None
    for _ in range(45):
        grip = nominal if target is None else target
        target = setback(nominal, target, grip_axial_m=grip,
                         tip_axial_m=grip - nominal - .00165)
    achieved_clearance = nominal + .00165 - target
    assert routing.RGB_TABLETOP_SEND_ENTRANCE_CLEARANCE_M <= achieved_clearance
    assert achieved_clearance < routing.RGB_TABLETOP_SEND_ENTRANCE_CLEARANCE_M + .00040
    assert target >= nominal - .025
    assert setback(nominal, target, grip_axial_m=target, tip_axial_m=None) == target
    assert setback(nominal, target, grip_axial_m=target + .0061, tip_axial_m=.010) == target
    assert setback(-.143, -.145, grip_axial_m=-.145, tip_axial_m=.010) == -.145


def test_r176_distal_stereo_corrects_body_only_beam_without_using_a_disconnected_tip():
    from dh116.physics.routing_cantilever import stereo_supported_cantilever

    grip = np.zeros(3)
    axis = np.array([0., 1., 0.])
    beam = np.column_stack((np.zeros(9), np.linspace(0., .08, 9), np.zeros(9)))
    points = np.column_stack((np.zeros(9), np.linspace(0., .078, 9), np.linspace(0., -.017, 9)))
    wire = SimpleNamespace(valid=True, confidence=.84, points_m=np.vstack((points[::-1], beam + [.16, 0., 0.])),
                           segment_ids=np.repeat([0, 1], 9), tip_m=beam[-1] + [.16, 0., 0.],
                           tip_valid=True, tip_confidence=.96, tip_source='measured')
    path, source = stereo_supported_cantilever(wire, grip, axis, .080, beam)
    np.testing.assert_allclose(path[0], grip)
    np.testing.assert_allclose(path[-1], points[-1], atol=.001)
    assert source == 'connected_stereo'
    wire.points_m = wire.points_m[9:]
    wire.segment_ids = wire.segment_ids[9:]
    assert stereo_supported_cantilever(wire, grip, axis, .080, beam) is None


def test_r176_peg_retention_corrects_observed_crossing_even_when_fk_chord_is_inboard():
    peg = SimpleNamespace(center_m=(.5, .2, .3), radius_m=.01, half_length_m=.06, pass_side='above')
    start = np.array([[.51, .1, .32], [.53, .3, .32]])
    crossing = np.array([.558, .2, .32])
    nominal = routing._rgb_tabletop_peg_transfer_targets(start, start, peg, .004)
    target = routing._rgb_tabletop_peg_transfer_targets(
        start, start, peg, .004, observed_crossing=crossing, measured_pockets=start,
    )
    assert target[0, 0] == pytest.approx(nominal[0, 0] - .012)
    np.testing.assert_equal(target[0, 1:], nominal[0, 1:])
    np.testing.assert_equal(target[1], nominal[1])
    wire = SimpleNamespace(valid=True, confidence=.8, points_m=crossing + [[0., -.01, 0.], [0., .01, 0.]],
                           segment_ids=np.zeros(2))
    np.testing.assert_equal(routing._rgb_tabletop_peg_retention_crossing(wire, peg, .004), crossing)
    wire.segment_ids = np.array([0, 1])
    assert routing._rgb_tabletop_peg_retention_crossing(wire, peg, .004) is None


def test_r176_tabletop_tracker_does_not_verify_a_beam_only_endpoint(monkeypatch):
    from dh116.physics.routing_perception import BandedRoutingWire, RoutingWireBelief

    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    tracker.grasps = {'left': 43, 'right': 74}
    grip = np.array([0., -.08, 0.])
    beam = np.linspace(grip, np.zeros(3), 7)
    joined = np.vstack((np.tile(grip, (74, 1)), beam))

    def beam_only(self, wire, *, tick, **kwargs):
        self.tip_gate = 'bilateral_cantilever'
        self.state = RoutingWireBelief(tick, joined, np.zeros_like(joined), np.full(81, .006),
                                       np.ones(81, dtype=bool), True, 0)
        return self.state

    monkeypatch.setattr(BandedRoutingWire, 'update', beam_only)
    frame = dict(tabletop_bore_handover=False, physics_cantilever=True, tabletop_distal_stereo=True,
                 right_fk=grip, right_rotation=np.eye(3), exit_axis=np.array([0., 1., 0.]),
                 verified_overhang_m=.08, anchor_epoch=0)
    grasps = {'right': grip}
    assert tracker.update(None, tick=1, grasps=grasps, send_frame=frame).tip_accepted

    frame['tabletop_bore_handover'] = True
    fit = tracker.update(None, tick=2, grasps=grasps, send_frame=frame)
    assert not fit.tip_accepted
    assert not fit.observed_mask[-1]
    assert tracker.tip_gate == 'c1_cantilever_prior'

    points = np.linspace(grip, [0., -.002, -.017], 8)
    wire = SimpleNamespace(valid=True, confidence=.84, points_m=points, segment_ids=np.zeros(8),
                           tip_m=None, tip_valid=False, tip_confidence=None)
    fit = tracker.update(wire, tick=3, grasps=grasps, send_frame=frame)
    assert fit.tip_accepted
    np.testing.assert_allclose(fit.tip_m, points[-1], atol=.001)
    frame['right_fk'] = grip + [.001, 0., 0.]
    held = tracker.update(None, tick=6, grasps=grasps, send_frame=frame)
    assert not held.tip_accepted
    np.testing.assert_allclose(held.tip_m, fit.tip_m + [.001, 0., 0.])
    assert tracker.tip_gate == 'connected_stereo_fk_hold'
    assert not tracker.update(None, tick=12, grasps=grasps, send_frame=frame).tip_accepted
    assert tracker.tip_gate == 'c1_cantilever_prior'


@pytest.mark.parametrize('clearance_m, accepted', [(.012, True), (.006, True), (.0059, False), (-.018, False)])
def test_r177_tabletop_handoff_uses_six_mm_from_entrance_in_both_paths(clearance_m, accepted):
    axis = np.array([0., 1., 0.])
    half = .006
    center = np.zeros(3)
    axial = -.085
    pockets = np.array([[0., -.40, 0.], [0., axial, .02]])
    tip = -(half + clearance_m) * axis
    entry = dict(center=center, forward=axis, tip=tip, half_thickness_m=half,
                 peg_intact=True, rim_n=0.)
    common = dict(peg_motion_s=3., peg_reversed=False, stage_age_s=3.5)
    assert bool(routing._rgb_tabletop_peg_transfer_ready(
        pockets, pockets, (1.4, 3.2), **common, entry=entry,
    )) is accepted
    assert routing._rgb_tabletop_peg_transfer_deadline_ready(
        **common, loads=(1.4, 3.2), left_load_n=1.5, axial_m=axial, target_axial_m=axial,
        tip_axial_m=-clearance_m, rim_n=0., peg_intact=True,
    ) is accepted


def test_r177_tabletop_prestage_does_not_seek_a_setback_for_a_clear_six_mm_approach():
    setback = routing._rgb_tabletop_prestage_setback
    assert setback(-.085, None, grip_axial_m=-.085, tip_axial_m=-.009) == -.085
    assert setback(-.085, None, grip_axial_m=-.085, tip_axial_m=-.004) < -.085


def test_r177_whole_lift_preserves_grip_recovery_time_without_relaxing_force_gate():
    timed_out = routing._rgb_whole_lift_grasp_timed_out
    assert not timed_out(2.4, motion_s=0.)
    assert timed_out(3.6, motion_s=0.)
    assert not timed_out(4.04, motion_s=.45)
    assert timed_out(4.06, motion_s=.45)
    assert not routing._rgb_whole_lift_pinch_supported((.074, 2.377), motion_s=.45)
    assert routing._rgb_whole_lift_pinch_supported((.080, 2.377), motion_s=.45)


def test_r178_late_unloaded_peg_hover_prefers_right_descent_until_contact():
    plan = routing._rgb_tabletop_peg_seat_search_step
    inputs = dict(active=False, seat_age=2.8, trim=.046, axial=-.01025, loads=(.63, 2.22),
                  peg_load=0., table_load=0., side_margin=.03797, depth_margin=.05088,
                  right_height_over_peg=.14)
    left, right = plan(**inputs)
    assert left == 0.
    assert -.00090 <= right < 0.
    assert plan(**(inputs | {'trim': .030})) is None
    assert plan(**(inputs | {'axial': -.089})) is None
    assert plan(**(inputs | {'depth_margin': -.005})) is None
    assert plan(**(inputs | {'peg_load': .03})) is None
    assert plan(**(inputs | {'active': True, 'peg_load': .03, 'table_load': .067})) == (.00045, 0.)
    assert plan(**(inputs | {'active': True, 'side_margin': -.004})) == (0., 0.)
    assert plan(**(inputs | {'active': True, 'right_height_over_peg': -.015})) == (0., 0.)
    assert not routing._rgb_tabletop_peg_visual_seat(False, {'passed': True, 'depth_margin_m': .03981}, 2.30)


def test_r178_right_peg_seat_search_uses_measured_pockets_and_keeps_span_bound():
    measured = np.array([[.55, .105, .610], [.57, .471, .737]])
    requested = measured + [[0., 0., -.12], [0., -.085, -.115]]
    center, axis = np.array([.51, .48, .575]), np.array([0., 1., 0.])
    waypoint = np.array([.54, .175, .597])
    seat = routing._rgb_tabletop_peg_span(
        requested, measured, .405, waypoint, center, axis, (.63, 2.22), reserve_m=.012,
        seating_step=(.00045, -.00090),
    )
    assert seat[0, 2] > measured[0, 2] and seat[1, 2] < measured[1, 2]
    np.testing.assert_array_equal(seat[:, :2], measured[:, :2])
    assert routing._routing_path_length(seat, waypoint) <= routing._routing_path_length(measured, waypoint)


def test_r179_tabletop_peg_visual_seat_can_commit_without_pin_load():
    comp = dict(passed=True, depth_margin_m=.03981)
    assert routing._rgb_tabletop_peg_visual_seat(True, comp, 2.30)
    assert routing._rgb_tabletop_peg_handoff_ready(-.0091, (.53, 1.83), 0.)
    assert not routing._rgb_tabletop_peg_visual_seat(False, comp, 2.30)
    assert not routing._rgb_tabletop_peg_visual_seat(True, comp | {'passed': False}, 2.30)
    assert not routing._rgb_tabletop_peg_visual_seat(True, comp | {'depth_margin_m': -.005}, 2.30)
    assert not routing._rgb_tabletop_peg_visual_seat(True, comp, .10)
    assert not routing._rgb_tabletop_peg_handoff_ready(-.0091, (.53, 1.83), .04)


def test_r179_stereo_seeded_bore_mouth_tracks_fk_without_teleport(monkeypatch):
    from dh116.physics.routing_perception import BandedRoutingWire, RoutingWireBelief

    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    tracker.grasps = {'left': 43, 'right': 74}
    center, axis = np.zeros(3), np.array([0., 1., 0.])
    grip = np.array([0., -.074, 0.])
    candidate = np.array([.0024, -.00663, 0.])

    def beam_only(self, wire, *, tick, send_frame, **kwargs):
        nodes = np.vstack((np.zeros((74, 3)), np.linspace(send_frame['right_fk'], candidate, 7)))
        self.tip_gate = 'bilateral_cantilever'
        self.bore_calibrated_tip_m = candidate.copy()
        self.state = RoutingWireBelief(tick, nodes, np.zeros_like(nodes),
                                       np.full(81, .006), np.ones(81, dtype=bool), True, 0)
        return self.state

    monkeypatch.setattr(BandedRoutingWire, 'update', beam_only)
    frame = dict(tabletop_bore_handover=True, physics_cantilever=True, tabletop_distal_stereo=True,
                 right_fk=grip, right_rotation=np.eye(3), exit_axis=axis, bore_center=center,
                 bore_half_thickness_m=.006, bore_radial_clearance_m=.003,
                 verified_overhang_m=.08, anchor_epoch=0)
    first = tracker.update(None, tick=1, grasps={'right': grip}, send_frame=frame)
    assert not first.tip_accepted and tracker.bore_mouth_reference is None
    # A beam-only frame cannot establish the reference. Register a
    # co-located optical endpoint before replaying the historical jump.
    from dh116.physics import routing_cantilever
    def observed(wire, grip, axis, span, beam):
        return (beam.copy(), 'connected_stereo') if wire is not None else None
    monkeypatch.setattr(routing_cantilever, 'stereo_supported_cantilever', observed)
    first = tracker.update(SimpleNamespace(valid=True, confidence=.94, points_m=first.nodes_m[74:]), tick=2,
                           grasps={'right':grip}, send_frame=frame)
    assert first.tip_accepted and tracker.bore_mouth_reference is not None
    # R178 Black L0 W2566 to W2567, relative to its established mouth estimate.
    candidate[:] += [.0009321, .0443198, .0102792]
    for tick in range(3, 52):
        current = grip + [.0002, .00008, 0.]
        frame['right_fk'] = current
        fit = tracker.update(None, tick=tick, grasps={'right': current}, send_frame=frame)
        np.testing.assert_allclose(fit.tip_m, first.tip_m + current - grip)
        np.testing.assert_allclose(fit.nodes_m[74], current)
        np.testing.assert_allclose(tracker.bore_calibrated_tip_m, fit.tip_m)
        assert not fit.tip_accepted and not fit.observed_mask[-1]
    frame['anchor_epoch'] = 1
    changed = tracker.update(None, tick=52, grasps={'right': current}, send_frame=frame)
    np.testing.assert_allclose(changed.tip_m, candidate)


@pytest.mark.parametrize('material_span, expected', [(.0846, [.0846]), (.150, [])])
def test_r179_stereo_can_use_sanitized_tabletop_material_span_without_a_verified_stub(
    monkeypatch, material_span, expected,
):
    from dh116.physics import routing_cantilever
    from dh116.physics.routing_perception import BandedRoutingWire, RoutingWireBelief

    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    tracker.grasps = {'left': 43, 'right': 74}
    grip = np.array([0., -.08, 0.])
    beam = np.linspace(grip, np.zeros(3), 7)
    nodes = np.vstack((np.tile(grip, (74, 1)), beam))
    seen = []

    def fit(self, wire, *, tick, **kwargs):
        self.tip_gate = 'bilateral_cantilever'
        self.state = RoutingWireBelief(tick, nodes, np.zeros_like(nodes), np.full(81, .006),
                                       np.ones(81, dtype=bool), True, 0)
        return self.state

    def stereo(wire, grip, axis, span, beam):
        seen.append(span)
        return None

    monkeypatch.setattr(BandedRoutingWire, 'update', fit)
    monkeypatch.setattr(routing_cantilever, 'stereo_supported_cantilever', stereo)
    frame = dict(tabletop_bore_handover=False, physics_cantilever=True, tabletop_distal_stereo=True,
                 tabletop_distal_span_m=material_span, right_fk=grip, right_rotation=np.eye(3),
                 exit_axis=np.array([0., 1., 0.]), anchor_epoch=0)
    tracker.update(None, tick=1, grasps={'right': grip}, send_frame=frame)
    assert seen == expected


def test_r180_golden_port_stall_retracts_probes_and_locks_measured_forward_feed():
    # R179 Orange L1 W2848..2871. The case contains only observations available to control.
    observations = (
        (-.0781512, -.0034278, .288601), (-.0781496, -.0034288, .295733),
        (-.0781445, -.0034262, .326508), (-.0781581, -.0034431, .287731),
        (-.0781509, -.0034388, .294267), (-.0781483, -.0034393, .301031),
        (-.0781571, -.0034514, .294126), (-.0781498, -.0034471, .300114),
        (-.0781468, -.0034471, .308820), (-.0781593, -.0034629, .294006),
        (-.0781519, -.0034583, .300864), (-.0781495, -.0034588, .309907),
        (-.0781621, -.0034743, .299243), (-.0781550, -.0034697, .301661),
        (-.0781530, -.0034702, .306640), (-.0781655, -.0034854, .296058),
        (-.0781585, -.0034806, .298691), (-.0781566, -.0034810, .299866),
        (-.0781518, -.0034782, .330214), (-.0781646, -.0034936, .309850),
        (-.0781569, -.0034884, .306778), (-.0781545, -.0034886, .331116),
        (-.0781669, -.0035035, .313566), (-.0781631, -.0035018, .299880),
    )
    search = routing._TabletopBoreFaceSearch()
    frame = np.eye(3)
    for i, (axial, tip_axial, rim) in enumerate(observations):
        grip = np.array([0., axial, 0.])
        step = search.step(grip, frame, tip_axial=tip_axial, rim_n=rim, supported=True)
        if i < 23:
            assert step is None
    assert search.phase == 'backoff'
    assert step[1] < 0.
    start = grip.copy()

    # A deterministic tactile plant accepts only the second radial offset.
    over_offset = False
    max_backoff = 0.
    had_second_probe = False
    for _ in range(140):
        grip += step
        max_backoff = max(max_backoff, start[1] - grip[1])
        over_offset |= search.index == 1
        had_second_probe |= search.index == 1 and search.phase == 'probe'
        relieved = grip[1] < start[1] - .0025
        rim = .04 if relieved or over_offset else .34
        step = search.step(grip, frame, tip_axial=-.003, rim_n=rim, supported=True)
        assert np.linalg.norm(step) <= .001
        if search.phase == 'locked':
            break
    assert had_second_probe and search.phase == 'locked'
    assert max_backoff == pytest.approx(.003, abs=.0001)
    assert grip[1] - start[1] >= .004
    np.testing.assert_allclose(search.offset, [0., 0., .006], atol=1.e-9)


def test_r180_forty_zero_commands_trigger_explicit_grip_recovery_without_fake_feed():
    search = routing._TabletopBoreFaceSearch()
    grip = np.array([0., -.12, 0.])
    for _ in range(39):
        search.record_applied(0.)
        assert search.step(grip, np.eye(3), tip_axial=-.05, rim_n=0., supported=False) is None
    search.record_applied(0.)
    delta = search.step(grip, np.eye(3), tip_axial=-.05, rim_n=0., supported=False)
    assert search.phase == 'grip'
    np.testing.assert_array_equal(delta, np.zeros(3))


def test_r180_ei_collecting_holds_a_fixed_span_through_a_single_sag_excursion(monkeypatch):
    # A single frame above the settling band must not invalidate the eight qualified samples.
    probe = routing._TabletopRoutingEIProbe(.30, .0125)
    probe.span_ready = True
    probe.sample_ticks = list(range(1905, 1913))

    def noisy_fit(self, wire, anchors, loads, tick, *args):
        self.previous_midspan = (tick, .01493)
        return .428, routing.RGB_TABLETOP_EI_MAX_SAG_M + .00041, .32

    monkeypatch.setattr(RoutingEIProbe, '_bimanual_sample', noisy_fit)
    assert probe._bimanual_sample(None, None, None, 1913) is None
    assert probe.deferred_geometry_tick == 1913
    assert probe._bimanual_sample(None, None, None, 1932) is None
    assert probe.deferred_geometry_tick != 1932


def test_r180_tabletop_ei_rejects_competing_off_plane_strand_without_dropping_unique_views():
    from dh116.physics.routing_perception import RoutingWireEstimate

    points = np.array([[0., y, .61] for y in np.linspace(.07, .33, 12)])
    distractors = points + [.060, 0., .028]
    # A distant sole return must remain for the normal optical coverage gates.
    lone = np.array([[.035, .081, .61]])
    merged = np.vstack((points, distractors, lone))
    wire = RoutingWireEstimate(
        points_m=merged, segment_ids=np.repeat([0, 1, 2], [12, 12, 1]), visible_length_m=.6,
        tip_m=None, tip_tangent_xyz=None, valid=True, tip_valid=False, confidence=.8,
        occluded=False, fov_clipped=False, reason='measured', matched_fraction=.8,
    )
    clean = routing._rgb_tabletop_ei_disambiguate_stereo(wire, [[0., 0., .62], [0., .4, .62]])
    np.testing.assert_array_equal(clean.points_m, np.vstack((points, lone)))
    np.testing.assert_array_equal(clean.segment_ids, np.repeat([0, 2], [12, 1]))


def test_r180_golden_orange_visual_peg_commit_has_no_tactile_load():
    # R179 Orange L0 W1785, last qualifying zero-contact view before handoff.
    compliance = dict(passed=True, depth_margin_m=.04492, side_margin_m=.03936,
                      crossing_xyz_m=[.527, .176, .632])
    loads = (.38325, .87970)
    seat_seconds = 2.73333
    assert routing._rgb_tabletop_peg_visual_seat(seat_seconds >= 1.95, compliance, 2.)
    assert routing._rgb_tabletop_peg_handoff_ready(-.07505, loads, 0.)
    assert not routing._rgb_peg_seat_contact(compliance, None, .005, 0.)


def test_r181_power_seat_limits_tentative_palm_approach_and_unloads_impact():
    wrist = np.array([.53, .01, .46])
    target = wrist + [0., 0., .0012]
    step = routing._rgb_tabletop_unconfirmed_power_seat
    # R180 Black L0 W362, followed by the W365 overload.
    contact = dict(palm_n=.127, total_n=.311, digits=1, opposed=False, pad_clearance_m=.044)
    slow = step(wrist, target, **contact)
    assert 0 < slow[2] - wrist[2] <= .000251
    overload = contact | {'palm_n': 34., 'total_n': 50.}
    relieved = step(wrist, wrist, **overload)
    assert -.000451 <= relieved[2] - wrist[2] < 0.
    np.testing.assert_array_equal(step(wrist, wrist, **(overload | {'pad_clearance_m': .006})), wrist)
    np.testing.assert_array_equal(step(wrist, target, **(contact | {'opposed': True})), target)


def test_r181_terminal_overload_relief_debounces_and_preserves_all_other_fingers():
    excite = routing._rgb_terminal_index_escape
    windows = 0
    relief = 0
    for _ in range(5):
        windows, relief = excite(windows, relief, (0., 9.81))
        assert relief == 0
    windows, relief = excite(windows, relief, (0., 9.81))
    assert relief > 0
    _, reset = excite(windows, relief, (.30, 8.4))
    assert reset == 0

    requested = np.array([.267, .312, .804, 1.15, 1.15, 1.15])
    measured = requested.copy()
    measured[2] = .78
    result = routing._rgb_terminal_index_relief(requested, measured, open_index=.45)
    np.testing.assert_array_equal(result[[0, 1, 3, 4, 5]], requested[[0, 1, 3, 4, 5]])
    assert result[2] == pytest.approx(.762)
    assert result[2] >= .45


def test_r181_unilateral_terminal_escape_can_use_the_full_checked_correction():
    pads = {'thumb': np.zeros(3), 'index': np.array([.03, 0., 0.])}
    correction = np.zeros(3)
    for _ in range(45):
        correction = routing._rgb_pinch_local_correction(
            correction, pads, (0., 7.9), .5, tabletop=False, terminal_index_escape=True,
        )
    np.testing.assert_allclose(correction, [.018, 0., 0.], atol=1.e-12)
    np.testing.assert_array_equal(
        routing._rgb_pinch_local_correction(correction, pads, (.4, 1.), .6, tabletop=False),
        correction,
    )


@pytest.mark.parametrize('retreat_m', [.0016, 0.])
def test_r182_spiral_exits_unloaded_backoff_by_travel_or_window(retreat_m):
    search = routing._TabletopBoreFaceSearch()
    frame = np.eye(3)
    grip = np.array([0., -.0867, 0.])
    search.zero_windows = 40
    assert search.step(grip, frame, tip_axial=-.003, rim_n=.34, supported=True)[1] < 0.

    grip[1] -= retreat_m
    if retreat_m == 0.:
        for _ in range(10):
            assert search.step(grip, frame, tip_axial=-.003, rim_n=0., supported=True)[1] < 0.
            assert search.phase == 'backoff'
    move = search.step(grip, frame, tip_axial=-.003, rim_n=0., supported=True)
    assert search.phase == 'offset'
    assert move[0] > 0. and move[1] == 0.


def test_r182_spiral_backoff_with_persistent_rim_load_returns_to_guarded_control():
    search = routing._TabletopBoreFaceSearch()
    grip = np.array([0., -.0867, 0.])
    search.zero_windows = 40
    for _ in range(14):
        assert search.step(grip, np.eye(3), tip_axial=-.003, rim_n=.34, supported=True)[1] < 0.
    assert search.step(grip, np.eye(3), tip_axial=-.003, rim_n=.34, supported=True) is None
    assert search.phase is None and not search.searching


def test_r182_off_axis_bore_approach_centers_without_advance_and_withdraws_past_face():
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.phase = 'insert'
    step = routing._rgb_tabletop_bore_entry_step
    kw = dict(axis=np.array([0., 1., 0.]), rim_n=0., clearance_m=.003,
              tip_verified=True, sweep_certified=True)
    for axial, radius in [(-.0147, .0531), (.0004, .0338)]:
        delta = step(ctrl, np.array([radius, axial, 0.]), **kw)
        assert delta[1] == pytest.approx(0.)
        assert delta[0] < 0.
    for axial, radius in [(.0237, .0273), (.003, .020), (-.010, .010)]:
        delta = step(ctrl, np.array([radius, axial, 0.]), **kw)
        assert -.00055 <= delta[1] < 0.
        assert delta[0] < 0.
    delta = step(ctrl, np.array([.015, -.012, 0.]), **kw)
    assert delta[1] == pytest.approx(0.)
    assert delta[0] < 0.


def test_r182_off_axis_bore_approach_keeps_centered_and_far_back_feed_available():
    step = routing._rgb_tabletop_bore_entry_step
    for axial, radial in [(-.018, .012), (-.021, .013)]:
        ctrl = routing.ContinuousBoreInsertion()
        ctrl.phase = 'insert'
        delta = step(ctrl, np.array([radial, axial, 0.]), axis=np.array([0., 1., 0.]),
                     rim_n=0., clearance_m=.003, tip_verified=True, sweep_certified=True)
        assert delta[1] > 0. and delta[0] < 0.


def test_r183_tabletop_centered_tip_holds_throat_through_sliding_contact():
    # R182 black-00 L1 passed the entrance before the rim force rose above .15 N.
    insertion = routing.ContinuousBoreInsertion()
    axis = np.array([0., 1., 0.])
    throat = routing._rgb_tabletop_bore_throat
    evidence = dict(tip_axial=.0015, tip_radial=.0019, grip_radial=.022, clearance_m=.003)
    assert not throat(insertion, **evidence, rim_n=.12, sweep_certified=False)
    assert not throat(insertion, **(evidence | {'tip_radial': .006}), rim_n=.12, sweep_certified=True)
    for rim_n in (.12, .14, .16, .24):
        in_throat = throat(insertion, **evidence, rim_n=rim_n, sweep_certified=True)
        assert in_throat
        delta = routing._rgb_tabletop_bore_entry_step(
            insertion, np.array([.0019, .0015, 0.]), axis=axis, rim_n=rim_n, clearance_m=.003,
            tip_verified=True, sweep_certified=True, in_throat=in_throat,
        )
        assert delta @ axis > 0.
        assert insertion.throat_entered and insertion.phase == 'insert'
        engaged = routing._rgb_send_throat_engaged(insertion, continuous=True, tabletop=True)
        assert routing._rgb_send_rim_limit(engaged, True) >= .40
    insertion.rejected = True
    assert not throat(insertion, **evidence, rim_n=.24, sweep_certified=True)
    assert not routing._rgb_send_throat_engaged(insertion, continuous=True, tabletop=True)


def test_r183_spiral_leaves_blocked_offset_within_thirty_windows():
    search = routing._TabletopBoreFaceSearch()
    frame = np.eye(3)
    grip = np.array([0., -.083, 0.])
    search.zero_windows = 40
    search.step(grip, frame, tip_axial=-.003, rim_n=.18, supported=True)
    grip[1] -= .002
    search.step(grip, frame, tip_axial=-.003, rim_n=0., supported=True)
    assert search.phase == 'offset'
    for _ in range(30):
        search.record_applied(0.)
        search.step(grip, frame, tip_axial=-.003, rim_n=0., supported=True)
        if search.index:
            break
    assert search.phase == 'backoff' and search.index == 1


def test_r183_spiral_does_not_shift_sideways_with_tip_still_in_mouth():
    search = routing._TabletopBoreFaceSearch()
    frame = np.eye(3)
    grip = np.array([0., -.083, 0.])
    search.zero_windows = 40
    search.step(grip, frame, tip_axial=.0038, rim_n=.15, supported=True)
    grip[1] -= .002
    delta = search.step(grip, frame, tip_axial=.0018, rim_n=0., supported=True)
    np.testing.assert_allclose(delta, [0., -.00055, 0.])
    assert search.phase == 'backoff'
    for _ in range(10):
        delta = search.step(grip, frame, tip_axial=.0018, rim_n=0., supported=True)
        assert delta is None or delta[0] == delta[2] == 0.
    assert search.phase is None


@pytest.mark.parametrize('withdrawing,search_phase,expected_axial', [
    (True, None, -.00045),
    (False, 'backoff', -.00045),
    (False, 'offset', 0.),
])
def test_r184_tabletop_span_preserves_intentional_unloaded_withdrawal(withdrawing, search_phase, expected_axial):
    axis = np.array([0., 1., 0.])
    measured = np.array([[.54, -.05, .65], [.54, .39, .65]])
    target = measured + [[0., 0., 0.], [.00025, -.00045, 0.]]
    insertion = routing.ContinuousBoreInsertion()
    insertion.tabletop_off_axis_withdrawing = withdrawing
    search = routing._TabletopBoreFaceSearch()
    search.phase = search_phase
    allow_retreat = routing._rgb_tabletop_send_allows_retreat(insertion, search, 0.)
    fitted = routing._guard_airborne_anchor_span(
        target, measured, .48, None, slip_m=.0027, left_load_n=5.,
        tabletop_axis=axis, allow_right_retreat=allow_retreat,
    )
    assert (fitted[1] - measured[1]) @ axis == pytest.approx(expected_axial)
    assert fitted[1, 0] == pytest.approx(target[1, 0])


@pytest.mark.parametrize('outside,phase,axial,expected_axial', [
    (True, 'align', .00007, 0.),
    (False, 'retract', .00007, 0.),
    (True, 'retract', -.00045, -.00045),
    (False, 'insert', .00030, .00030),
])
def test_r184_tabletop_send_final_wrist_target_preserves_radial_motion(outside, phase, axial, expected_axial):
    measured = np.array([.54, .39, .65])
    axis = np.array([0., 1., 0.])
    target = measured + [.00025, axial, -.00015]
    guarded = routing._rgb_tabletop_send_clamp_advance(
        target, measured, axis, outside_entrance=outside, phase=phase,
    )
    np.testing.assert_allclose(guarded - measured, [.00025, expected_axial, -.00015], atol=1.e-12)


def test_r186_negative_bending_sag_waits_for_pitch_without_changing_span():
    lane = _ei_dwell()
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, loads, midspan_sag_m=.0008, sag_m=-.007, dwell_age_s=2.) == 0.
    assert lane.rgb_tabletop_ei_unbuckled and not lane.rgb_tabletop_ei_span_ready
    assert lane.rgb_tabletop_ei_unload_m == lane.rgb_tabletop_ei_backoff_m == 0.


def test_r186_ten_mm_hanging_sag_requires_a_stable_probe_response():
    lane = _ei_dwell()
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    for _ in range(44):
        delta = step(lane, loads, midspan_sag_m=.015, sag_m=.010, dwell_age_s=2.)
        if delta:
            assert not lane.rgb_tabletop_ei_span_ready
        lane.rgb_tabletop_ei_pull_m += delta
    assert lane.rgb_tabletop_ei_pull_m == pytest.approx(.004)
    assert lane.rgb_tabletop_ei_span_ready and lane.rgb_tabletop_ei_trim.soft_sag_m == .010


def _r185_trace(case, lane, first, last):
    import json
    from pathlib import Path

    path = (Path(__file__).resolve().parents[1] / 'runs/routing-p5-learning/agy-r80'
            / 'stage-d-r185/stage-d' / case / 'run/native/stereo_control_windows.jsonl')
    if not path.is_file():
        pytest.skip('Archived R185 native trace is not installed')
    with path.open() as stream:
        frames = [f for f in map(json.loads, stream) if f['lane'] == lane and first <= f['window'] <= last]
    assert [f['window'] for f in frames] == list(range(first, last + 1))
    return frames


def test_r186_replay_orange_no_span_motion_for_negative_bending():
    lane = _early_ei_expert()
    lane.rgb_tabletop_ei_baseline_frozen = True
    lane.rgb_tabletop_ei_base_loads = (10., 5.)
    checked = 0
    for w in _r185_trace('orange-00', 1, 1450, 1931):
        a = w['ei_audit']
        m = a.get('optical_measurement')
        if (a.get('tabletop_geometry_tick') != w['window'] or not m
                or m['midspan_sag_m'] < .0005 or m['sag_m'] >= 0.):
            continue
        thumb, index = w['right_pinch_load_n']
        contacts = dict(left_total_n=w['left_total_load_n'], left_palm_n=w['left_palm_load_n'],
                        right_thumb_n=thumb, right_index_n=index)
        assert lane._rgb_tabletop_ei_pull_step(
            contacts, midspan_sag_m=m['midspan_sag_m'], sag_m=m['sag_m'], dwell_age_s=4.) == 0.
        assert not lane.rgb_tabletop_ei_span_ready
        checked += 1
    assert checked > 20 and lane.rgb_tabletop_ei_unload_m == 0.


def test_r186_replay_black_mouth_reference_survives_short_grip_dip(monkeypatch):
    from dh116.physics.routing_perception import BandedRoutingWire, RoutingWireBelief

    trace = _r185_trace('black-00', 0, 2127, 2133)
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    tracker.grasps = {'left': 43, 'right': 74}
    axis = np.array([0., 1., 0.])
    origin = np.asarray(trace[0]['control_tip_m'])
    grip = np.array([0., trace[0]['route1_right_fk_axial_m'], 0.])
    arc = np.linspace(grip, origin, 7)
    tracker.bore_mouth_reference = (0, grip.copy(), arc)
    frame = dict(tabletop_bore_handover=True, physics_cantilever=True, tabletop_distal_stereo=True,
                 right_rotation=np.eye(3), exit_axis=axis, bore_center=origin - .006*axis,
                 bore_half_thickness_m=.006, bore_radial_clearance_m=.003,
                 verified_overhang_m=.075, anchor_epoch=0, right_station_m=.925)
    insertion = routing.ContinuousBoreInsertion()
    insertion.throat_entered = insertion.in_throat = True

    def sensor(self, wire, *, tick, send_frame, grasps, **kwargs):
        measured = trace[tick-2127]
        target = np.array(measured['control_tip_m'])
        self.tip_gate = 'bilateral_cantilever' if 'right' in grasps else 'distal_contact_unverified'
        nodes = np.vstack((np.zeros((74, 3)), np.linspace(send_frame['right_fk'], target, 7)))
        self.state = RoutingWireBelief(tick, nodes, np.zeros_like(nodes),
                                       np.full(81, .006), np.ones(81, dtype=bool), False, 0)
        return self.state

    monkeypatch.setattr(BandedRoutingWire, 'update', sensor)
    for w in trace:
        tick = w['window']
        fk = np.array([0., w['route1_right_fk_axial_m'], 0.])
        loads = w['right_pinch_load_n']
        held = routing._rgb_route1_send_supported(loads, tabletop=True)
        frame.update(right_fk=fk, bore_load_n=w['route1_rim_n'])
        # W2130 onward uses a new decision. Do not inject the failed run's
        # downstream shield rejection or its chosen recovery as sensor inputs.
        tracker.check_mouth_contact(frame, tick, loads, insertion, sweep_ok=True, slipped=False)
        fit = tracker.update(None, tick=tick, grasps={'right': fk} if held else {}, send_frame=frame)
        assert tracker.bore_mouth_reference is not None and insertion.throat_entered
        assert tracker.mouth_paused == (tick in (2128, 2129))
        if held:
            np.testing.assert_allclose(fit.tip_m, origin + fk - grip, atol=1.e-9)
            assert not fit.tip_accepted


@pytest.mark.parametrize('fault', ['slip', 'sweep', 'jump', 'seventh', 'collision', 'rollback', 'loss'])
def test_r186_mouth_memory_fails_closed(fault):
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    insertion = routing.ContinuousBoreInsertion()
    insertion.throat_entered = insertion.in_throat = True
    frame = dict(right_fk=np.zeros(3), anchor_epoch=0, bore_load_n=.1, right_station_m=.925,
                 right_rotation=np.eye(3))
    tracker.bore_mouth_reference = (0, np.zeros(3), np.zeros((7, 3)))
    for tick in range(7):
        tracker.check_mouth_contact(frame, tick, (.15 if tick == 0 else .07, 1.5), insertion,
                                    sweep_ok=True, slipped=False)
        assert insertion.throat_entered
    if fault == 'jump':
        frame['right_fk'][2] += .009
    if fault == 'collision':
        frame['bore_load_n'] = .48
    tracker.guide_evidence.rollback = fault == 'rollback'
    loads = (.07, 1.5) if fault == 'seventh' else (.0, .0) if fault == 'loss' else (.15, 1.5)
    tracker.check_mouth_contact(frame, 7, loads, insertion, sweep_ok=fault != 'sweep', slipped=fault == 'slip')
    assert not insertion.throat_entered and tracker.bore_mouth_reference is None


def test_r186_tabletop_guide_requires_fk_and_sweep_then_independent_transfer():
    guide = routing._RgbGuidePush()
    axis = np.array([0., 1., 0.])
    evidence = SimpleNamespace(crossing_ready=False, entry_ready=False, rollback=False, transfer_m=0.)
    gates = dict(left_supported=True, rim_load=.10, peg_intact=True, pad_axial=-.075, evidence=evidence)
    assert not guide.audit_candidate(axis, axis, .025, (.13, .85), **gates)
    guide.tabletop = True
    for tick in range(12):
        guide.observe_right_feed(None, -.077 + .0002*tick, .0004, None, throat_clear=True)
    assert guide.admission_reason is None
    for _ in range(12):
        guide.observe_right_feed(None, -.0748, .0004, None, throat_clear=True)
    assert guide.admission_reason == 'tabletop_feed_stall'
    assert not guide.audit_candidate(axis, axis, .025, (.079, 1.4), **gates)
    assert not guide.audit_candidate(axis, axis, .025, (.10, .69), **gates)
    assert not guide.audit_candidate(axis, axis, .025, (.10, .85), **dict(gates, pad_axial=-.086))
    assert guide.audit_candidate(axis, axis, .025, (.10, .85), **gates)
    wrist = np.zeros(3)
    for _ in range(40):
        assert guide.step(wrist, axis, axis, .025, (.10, .85), **gates)
        wrist += guide.increment
        assert np.linalg.norm(wrist) <= .004 + 1.e-10
        if guide.phase == 'regrip':
            break
    assert guide.abort_reason == 'occluded_probe_no_independent_material_motion'
    guide.observe_right_feed(None, -.0748, .0004, None, throat_clear=False)
    assert not guide.throat_probe_ready


def test_r186_constant_anchor_symmetric_pitch_has_bounded_budget_and_stops_on_worse_fit():
    trim = routing._TabletopEITrim()
    positions = np.array([[.65, .0, .7], [.65, .42, .7]])
    rotations = np.stack((np.eye(3), np.eye(3)))
    anchors = routing._rgb_mechanical_ei_anchors(positions, rotations, tabletop_terminal=True)
    for i in range(110):
        delta = trim.level(positions, rotations, anchors, [.22-i*.001, -.04])
        assert 0. <= delta <= .002
        np.testing.assert_allclose(routing._rgb_mechanical_ei_anchors(
            positions, rotations, tabletop_terminal=True), anchors, atol=1.e-12)
    assert trim.pitch_rad == pytest.approx(.18)
    expected_axis = np.cross(anchors[1] - anchors[0], [0., 0., 1.])
    expected_axis /= np.linalg.norm(expected_axis)
    np.testing.assert_allclose(routing.Rotation.from_matrix(rotations).as_rotvec(),
                               [.09 * expected_axis, -.09 * expected_axis], atol=1.e-12)
    trim = routing._TabletopEITrim()
    for _ in range(8):
        trim.level(positions, rotations, anchors, [.19, -.04])
    assert trim.pitch_rad > 0.
    assert trim.level(positions, rotations, anchors, [.21, -.04]) > 0.
    for _ in range(3):
        last = trim.level(positions, rotations, anchors, [.23, -.04])
    assert last == 0.
    for _ in range(8):
        trim.level(positions, rotations, anchors, [.18, -.04])
    assert trim.level(positions, rotations, anchors, [.18, -.04]) > 0.


def test_r186_tension_probe_cannot_replenish_or_accept_a_slack_loop():
    lane = _ei_dwell()
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.8, right_index_n=.9)
    for i in range(100):
        step = lane._rgb_tabletop_ei_pull_step(loads, sag_m=.013-i*.000045, midspan_sag_m=.019, dwell_age_s=2.)
        lane.rgb_tabletop_ei_pull_m += step
    assert .002 <= lane.rgb_tabletop_ei_pull_m <= .004000001
    assert not lane.rgb_tabletop_ei_span_ready
    assert not routing._rgb_tabletop_ei_bending_span(.00751, .015)


def test_r186_load_or_slip_prevents_probe_and_invalidates_soft_evidence():
    lane = _ei_dwell()
    trim = lane.rgb_tabletop_ei_trim
    for _ in range(45):
        trim.tension_probe(.010, .01, loaded=False)
    assert trim.soft_sag_m == pytest.approx(.010)
    trim.observe(.0001, True)
    assert not trim.stable and trim.tension_probe(.010, .01, loaded=False) == 0.
    assert trim.soft_sag_m is None
    lane = _ei_dwell()
    lane.rgb_tabletop_ei_base_right_n = 1.5
    loaded = dict(left_total_n=11.2, left_palm_n=5.8, right_thumb_n=1., right_index_n=1.5)
    assert lane._rgb_tabletop_ei_pull_step(
        loaded, midspan_sag_m=.016, sag_m=.010, dwell_age_s=2.) == 0.


def test_r186_tabletop_probe_resets_on_sweep_loss_and_airborne_limits_do_not_move():
    airborne = routing._RgbGuidePush()
    assert not airborne.in_range(-.075) and not airborne.contact((.12, 1.2))
    guide = routing._RgbGuidePush(tabletop=True)
    for index in range(5):
        guide.observe_right_feed(None, -.081 + index*.0003, .0003, None, throat_clear=True)
    assert guide.throat_probe_ready
    guide.observe_right_feed(None, -.079, .0003, 'native_bore_sweep', throat_clear=False)
    assert not guide.throat_probe_ready and not guide.requested_feed


def _r186_windows(case, lane, start, end):
    import json
    from pathlib import Path

    path = (Path(__file__).resolve().parents[1] / 'runs/routing-p5-learning/agy-r80'
            / 'stage-d-r186/stage-d' / case / 'run/native/stereo_control_windows.jsonl')
    if not path.exists():
        pytest.skip('Archived R186 native trace is not installed')
    with path.open() as stream:
        rows = [w for w in map(json.loads, stream) if w['lane'] == lane and start <= w['window'] <= end]
    assert [w['window'] for w in rows] == list(range(start, end + 1))
    return rows


def test_r187_mouth_replay_retains_throat_across_bounded_microstep():
    rows = _r186_windows('orange-00', 0, 2044, 2050)
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    insertion = routing.ContinuousBoreInsertion()
    insertion.throat_entered = insertion.in_throat = True
    insertion.phase = 'insert'
    axis = np.array([0., 1., 0.])
    previous = None
    for w in rows:
        # After the first changed decision, keep the measured low loads and centered
        # geometry, without replaying the failed controller's later withdrawal vetoes.
        limited = previous is not None and previous['window'] == 2046
        fk = axis * w['route1_right_fk_axial_m']
        if previous is None:
            tracker.bore_mouth_reference = (0, fk.copy(), np.zeros((7, 3)))
        frame = dict(right_fk=fk, anchor_epoch=0, right_station_m=.925,
                     right_rotation=np.eye(3), bore_load_n=w['route1_rim_n'],
                     tabletop_throat_microstep=limited)
        tracker.check_mouth_contact(frame, w['window'], w['right_pinch_load_n'],
                                    insertion, sweep_ok=not limited, slipped=False)
        assert tracker.bore_mouth_reference is not None and insertion.throat_entered
        axial, radial = w['route1_bore_tip_axial_m'], w['route1_bore_tip_radial_m']
        in_throat = routing._rgb_tabletop_bore_throat(
            insertion, tip_axial=axial, tip_radial=radial, grip_radial=.022,
            clearance_m=.0035, rim_n=w['route1_rim_n'], sweep_certified=not limited,
            retained_microstep=limited)
        delta = routing._rgb_tabletop_bore_entry_step(
            insertion, np.array([radial, axial, 0.]), axis=axis, rim_n=w['route1_rim_n'],
            clearance_m=.0035, tip_verified=w['tip_gate'] == 'bilateral_cantilever',
            sweep_certified=not limited, in_throat=in_throat)
        assert delta @ axis >= 0. and insertion.phase == 'insert' and insertion.throat_entered
        assert routing._rgb_send_rim_limit(
            True, not limited or in_throat, sliding_cap_n=.48) == .48
        previous = w
    for geometry in (dict(tip_axial=-.001, tip_radial=.001),
                     dict(tip_axial=.002, tip_radial=.004)):
        assert not routing._rgb_tabletop_bore_throat(
            insertion, **geometry, grip_radial=.022, clearance_m=.0035, rim_n=.20,
            sweep_certified=False, retained_microstep=True)
    insertion.rejected = True
    assert not routing._rgb_tabletop_bore_throat(
        insertion, tip_axial=.002, tip_radial=.001, grip_radial=.022, clearance_m=.0035,
        rim_n=.20, sweep_certified=False, retained_microstep=True)


def test_r187_pitch_replay_continues_through_slope_noise():
    rows = _r186_windows('black-01', 0, 1412, 2078)
    trim = routing._TabletopEITrim()
    pos = np.array([[.65, .0, .7], [.65, .42, .7]])
    rot = np.stack((np.eye(3), np.eye(3)))
    anchors = routing._rgb_mechanical_ei_anchors(pos, rot, tabletop_terminal=True)
    initial_gap = .20644865178144317 + .0881203297058582
    for w in rows:
        ea = w.get('ei_audit') or {}
        m = ea.get('optical_measurement') or {}
        if ea.get('tabletop_geometry_tick') != w['window'] or not m:
            continue
        if m['midspan_sag_m'] < .0005 or m['sag_m'] >= .0037:
            continue
        # Replay stereo jitter with the archived FK slopes de-trended against
        # the applied correction. The test measures commanded geometry, not cable motion.
        gap = trim.pitch_rad
        measured_pitch = w['whole_lift_audit']['tabletop_ei_pitch_rad']
        trajectory_correction = .5 * (gap - measured_pitch)
        moved = trim.level(pos, rot, anchors, m['end_slopes'],
                           fk_slopes=np.asarray(m['nominal_fk_slopes'])
                           + [-trajectory_correction, trajectory_correction])
        assert 0. <= moved <= .002
    np.testing.assert_allclose(routing._rgb_mechanical_ei_anchors(
        pos, rot, tabletop_terminal=True), anchors, atol=1.e-12)
    assert .10 < trim.pitch_rad <= .180000001
    assert initial_gap - trim.pitch_rad < .195


def test_r188_signed_end_force_subtracts_free_tails_and_retains_horizontal_residual():
    from dh116.physics.ei_integral import span_end_loads

    left = np.array([.200, -.030, .304])
    right = np.array([-.120, .031, .246])
    q, forces, closure = span_end_loads([left, right], 1., (.48, .92), .55)
    np.testing.assert_allclose(q, [0., 0., -.55])
    np.testing.assert_allclose(forces, [[.2, -.03, .04], [-.12, .031, .202]])
    assert closure == pytest.approx(np.hypot(.08, .001))


def test_r189_ei_probe_excludes_occluded_ends_and_rejects_load_faults():
    from dh116.physics.ei_integral import IntegralEIProbe

    # A measured free-span arch with occluded 15% at both ends.
    u = np.linspace(.15, .85, 33)
    anchors = np.array([[0., 0., .7], [.42, 0., .7]])
    points = np.column_stack((.42*u, np.zeros_like(u), .7 + .014*4*u*(1-u)))
    probe = IntegralEIProbe()
    args = dict(anchors=anchors, points=points, stations=(.45, .875),
                length_m=1., nominal_weight_n=.55, settled=True)
    for t in range(7):
        result = probe.observe(t, np.array([[.4, 0., .30], [-.4, 0., .25]]), **args)
        assert result['status'] == 'collecting_settled_frames'
    result = probe.observe(7, np.array([[.4, 0., .30], [-.4, 0., .25]]), **args)
    assert result['averaged_frames'] == 8
    assert result['force_residual_n'] < 1.e-9
    assert .29 < result['centerline_span_m'] < .31
    assert 0. < result['visible_stations_m'][0] < result['visible_stations_m'][1] < .425
    result = probe.observe(8, np.array([[.54, 0., .30], [-.4, 0., .25]]), **args)
    assert result['status'] == 'force_imbalance'
    assert result['force_residual_n'] == pytest.approx(.14)
    assert result['ei_nm2'] is None
    args['settled'] = False
    assert probe.observe(9, np.array([[.4, 0., .30], [-.4, 0., .25]]), **args)['ei_nm2'] is None


def test_r188_replay_bore_inlet_stereo_can_seed_a_bounded_mouth_reference():
    import json
    from pathlib import Path

    path = (Path(__file__).resolve().parents[1] / 'runs/routing-p5-learning/agy-r80'
            / 'stage-d-r187/layout-retry/stage-d/black-00/run/native/stereo_control_windows.jsonl')
    if not path.exists():
        pytest.skip('Archived R187 native trace is not installed')
    with path.open() as stream:
        rows = [w for w in map(json.loads, stream) if w['lane'] == 4 and 2700 <= w['window'] <= 2795]
    assert len(rows) == 96 and rows[0]['tip_gate'] == 'c1_cantilever_prior'
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    axis = np.array([0., 1., 0.])
    baseline = rows[0]
    fk = axis*baseline['route1_right_fk_axial_m']
    # The historical journal has no raw inlet point cloud. Supply a
    # synthetic connected upstream fragment to test the stereo condition.
    stub = baseline['route1_tabletop_distal_audit']['registered_span_m']
    frame = dict(right_fk=fk, anchor_epoch=0, exit_axis=axis, bore_center=np.zeros(3),
                 bore_half_thickness_m=.0075, bore_radial_clearance_m=.004,
                 verified_overhang_m=stub, bore_load_n=baseline['route1_rim_n'],
                 tabletop_mouth_sweep_certified=baseline['causal_send_sweep_certified'],
                 tabletop_inlet_wire=SimpleNamespace(valid=True, confidence=.92,
                    points_m=np.stack([ax*axis for ax in np.linspace(-.032, -.0105, 12)]),
                    segment_ids=np.zeros(12), tip_m=None))
    beam = np.linspace(fk, [.012, baseline['route1_bore_tip_axial_m']-.0075, .019], 8)
    # R200 rejects this inconsistent 22 mm innovation even with a clean fragment.
    assert tracker._unverified_mouth_arc(frame, beam, frame['tabletop_inlet_wire']) is None
    beam = np.linspace(fk, [.001,-.0075,.001],8)
    arc = tracker._unverified_mouth_arc(frame, beam, frame['tabletop_inlet_wire'])
    assert arc is not None and tracker.bore_mouth_reference is not None
    assert -.008 <= float(arc[-1]@axis) <= -.0045
    initial = arc.copy()
    for w in rows[1:]:
        frame['right_fk'] = axis*w['route1_right_fk_axial_m']
        frame['bore_load_n'] = w['route1_rim_n']
        arc = tracker._unverified_mouth_arc(frame, beam)
        assert arc is not None
        assert abs((arc[-1]-initial[-1]) @ axis) <= .004
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    frame['bore_load_n'] = 0.
    frame['tabletop_inlet_wire'].points_m[:, 0] += .010
    assert tracker._unverified_mouth_arc(frame, beam, frame['tabletop_inlet_wire']) is None


@pytest.mark.parametrize('ei', [.003, .009])
@pytest.mark.parametrize('tangent,force,moment', [
    ((1., 0., .17), (-.38, 0., -.16), (0., .022, 0.)),
    ((1., 0., -.22), (.11, 0., .09), (0., .0018, 0.)),
    ((1., 0., -.45), (.02, 0., -.15), (0., .002, 0.)),
    ((1., 0., 0.), (0., 0., -.1155), (0., -.008, 0.)),
    ((.20, .86, -.22), (-.08, .075, -.10), (.002, -.002, .005)),
], ids=['upward_arch', 'asymmetric_pitch', 'slack_droop', 'gravity_sag', 'nonplanar'])
def test_r189_integral_ei_recovers_stiffness_on_noisy_interior_only(ei, tangent, force, moment):
    from scipy.integrate import solve_ivp
    from dh116.physics.ei_integral import estimate_ei

    full_length = .42
    q = np.array([0., 0., -.55])
    force = np.asarray(force)
    tangent = np.asarray(tangent)/np.linalg.norm(tangent)
    s = np.linspace(.18*full_length, .82*full_length, 65)

    def balance(station, state):
        t, m = state[3:6], state[6:]
        return np.r_[t, np.cross(m/ei, t), -np.cross(t, force-station*q)]

    reference = solve_ivp(balance, (0., full_length), np.r_[np.zeros(3), tangent, moment],
                          t_eval=s, rtol=2.e-11, atol=2.e-12).y[:3].T
    # Match the live estimator's eight-window averaging, with independent
    # 0.5 mm RMS stereo noise per coordinate on each visible frame.
    noise = np.random.default_rng(189).normal(0., .0005, (8, *reference.shape))
    xyz = (reference + noise).mean(axis=0)
    result = estimate_ei(s, xyz, -force, force-full_length*q, q, span_length_m=full_length,
                         position_sigma_m=.0005/np.sqrt(8.), force_sigma_n=.012, contact_free=True)
    assert result.status == 'estimated', result
    assert result.ei_nm2 == pytest.approx(ei, rel=.05)


def test_r189_integral_rejects_internal_gap_and_insufficient_visible_coverage():
    from dh116.physics.ei_integral import estimate_ei

    args = dict(left_force_n=[0., 0., .11], right_force_n=[0., 0., .11],
                body_force_n_per_m=[0., 0., -.55], span_length_m=.40,
                position_sigma_m=.0005, force_sigma_n=.012, contact_free=True)
    for s in (np.r_[np.linspace(.06,.14,12), np.linspace(.22,.34,12)], np.linspace(.13,.24,25)):
        xyz = np.column_stack((s, np.zeros_like(s), .015*np.sin(s*8.)))
        result = estimate_ei(s, xyz, **args)
        assert result.status == 'span_observation_gap'
        assert result.force_residual_n < 1.e-10


def test_r190_stationary_wire_locks_with_two_mm_frame_depth_noise():
    from scipy.integrate import solve_ivp
    from dh116.physics.ei_integral import IntegralEIProbe

    ei, length = .009, .420
    q = np.array([0., 0., -.55])
    force = np.array([0., 0., -.1155])

    def equilibrium(station, state):
        t, m = state[3:6], state[6:]
        return np.r_[t, np.cross(m/ei, t), -np.cross(t, force-station*q)]

    stations = np.r_[0., np.linspace(.15, .85, 120), 1.] * length
    path = solve_ivp(equilibrium, (0., length), [0., 0., .7, 1., 0., 0., 0., -.008, 0.],
                     t_eval=stations, rtol=1.e-10, atol=1.e-12).y[:3].T
    loads = np.stack((-force, force-length*q)) - np.array([.46, .12])[:,None]*q
    generator = np.random.default_rng(190)
    probe = IntegralEIProbe()
    saw_transient = False
    for tick in range(70):
        # Gaussian frame bias in camera depth, normal to the bending plane.
        depth = generator.normal(0., .002)
        result = probe.observe(tick, loads, points=path[1:-1] + [0., depth, 0.],
                               anchors=path[[0, -1]], stations=(.46, .88),
                               length_m=1., nominal_weight_n=.55, settled=True)
        if result['status'] == 'span_geometry_not_settled':
            saw_transient = True
            assert result['averaged_frames'] == 8
            assert len(probe.frames) == 8 and len(probe.candidates) == 0
    assert saw_transient
    assert probe.locked_nm2 == pytest.approx(ei, rel=.15)


def test_r190_hidden_arc_tolerance_and_rejected_candidate_diagnostics():
    from dh116.physics.ei_integral import IntegralEIProbe, _visible_arc_stations, estimate_ei

    xy = np.linspace(.070, .350, 28)
    points = np.column_stack((xy, np.zeros_like(xy), np.zeros_like(xy)))
    anchors = np.array([[0., 0., 0.], [.42, 0., 0.]])
    visible, mismatch = _visible_arc_stations(points, anchors, .46)
    assert visible is not None and mismatch == pytest.approx(.04)
    visible, mismatch = _visible_arc_stations(points, anchors, .48)
    assert visible is None and mismatch == pytest.approx(.06)
    xyz = points.copy()
    xyz[:, 2] = .006*np.sin(3.0*np.pi*(xy-xy[0])/(xy[-1]-xy[0]))
    r = estimate_ei(xy, xyz, [0., 0., .11], [0., 0., .11], [0., 0., -.55],
                    span_length_m=.4, position_sigma_m=.0005, force_sigma_n=.012, contact_free=True)
    assert r.status == 'moment_balance_unresolved'
    assert r.ei_nm2 is None and np.isfinite(r.raw_ei_nm2)
    assert r.moment_residual_nm is not None


@pytest.mark.parametrize('ei', [.003, .009])
@pytest.mark.parametrize('family', [
    'upward_loaded', 'asymmetric_wrist_pitch', 'slack_droop',
    'horizontal_gravity', 'nonplanar',
])
def test_r191_integral_ei_recovers_stiffness_under_stereo_bin_noise(ei, family):
    from scipy.integrate import cumulative_trapezoid, solve_bvp, solve_ivp
    from dh116.physics.ei_integral import estimate_ei

    length = .42
    stations = np.linspace(.18*length, .82*length, 65)
    gravity = np.array([0., 0., -.55])
    if family in ('slack_droop', 'horizontal_gravity'):
        # Use prescribed end angles for both material values. The stronger
        # body load excites an observable curvature under the noisy optics.
        gravity[2] = -2.4
        force = .5*length*gravity
        angle = .42 if family == 'slack_droop' else 0.
        grid = np.linspace(0., length, 501)

        def angle_balance(s, state):
            theta, moment = state
            return np.stack((-moment/ei, (force[2]-s*gravity[2])*np.cos(theta)))

        def clamp(left, right):
            return np.array([left[0]+angle, right[0]-angle])

        equilibrium = solve_bvp(angle_balance, clamp, grid, np.zeros((2, len(grid))), tol=1.e-7)
        assert equilibrium.success
        theta = equilibrium.sol(grid)[0]
        x = cumulative_trapezoid(np.cos(theta), grid, initial=0.)
        z = cumulative_trapezoid(np.sin(theta), grid, initial=0.)
        reference = np.column_stack((np.interp(stations, grid, x),
                                     np.zeros_like(stations), np.interp(stations, grid, z)))
    else:
        tangent, force, moment = {
            'upward_loaded': ((0., 1., .20), (0., -.94, -.1155),
                              (.008 if ei == .003 else -.021, 0., 0.)),
            'asymmetric_wrist_pitch': ((1., 0., -.22), (.11, 0., .09), (0., .0018, 0.)),
            'nonplanar': ((.20, .86, -.22), (-.08, .075, -.10), (.002, -.002, .005)),
        }[family]
        force = np.asarray(force)
        tangent = np.asarray(tangent)/np.linalg.norm(tangent)

        def rod_balance(s, state):
            t, m = state[3:6], state[6:]
            return np.r_[t, np.cross(m/ei, t), -np.cross(t, force-s*gravity)]

        reference = solve_ivp(rod_balance, (0., length), np.r_[np.zeros(3), tangent, moment],
                              t_eval=stations, rtol=2.e-11, atol=2.e-12).y[:3].T
    left, right = -force, force-length*gravity
    if family == 'upward_loaded':
        assert left[1] == pytest.approx(.94)
        assert right[1] == pytest.approx(-.94)
        assert reference[len(stations)//2, 2] > reference[[0, -1], 2].mean()
    noise = np.random.default_rng(189).normal(0., .002, (8, *reference.shape))
    xyz = (reference + noise).mean(axis=0)
    result = estimate_ei(stations, xyz, left, right, gravity, span_length_m=length,
                         position_sigma_m=.002/np.sqrt(8.), force_sigma_n=.012, contact_free=True)
    assert result.status == 'estimated', result
    assert .20 <= result.identifiable_curvature_per_m <= 2.5, result
    assert result.ei_nm2 == pytest.approx(ei, rel=.10)


@pytest.mark.parametrize('material', [.003, .009])
def test_r192_registered_span_rejects_segment_depth_jumps_and_locks(material):
    from scipy.integrate import solve_ivp
    from dh116.physics.ei_integral import IntegralEIProbe

    eye = np.array([1.42, -.03, 1.36])
    length = .43
    q = np.array([0., 0., -.55])
    force = np.array([0., -.94, -.1155])
    initial_tangent = np.array([0., 1., .20])
    initial_moment = [.008 if material == .003 else -.021, 0., 0.]

    def equilibrium(s, state):
        tangent, moment = state[3:6], state[6:]
        return np.r_[tangent, np.cross(moment/material, tangent), -np.cross(tangent, force-s*q)]

    initial = np.r_[.61, -.02, .71, initial_tangent/np.linalg.norm(initial_tangent), initial_moment]
    grid = np.linspace(0., length, 51)
    reference = solve_ivp(equilibrium, (0., length), initial, t_eval=grid, rtol=1.e-10, atol=1.e-12).y[:3].T
    anchors = reference[[0, -1]]
    loads = np.stack((-force, force-length*q)) - np.array([.49, .08])[:, None]*q
    kept = np.r_[7:17, 19:32, 34:44]
    segments = np.repeat([2, 3, 4], [10, 13, 10])
    generator = np.random.default_rng(192)
    probe = IntegralEIProbe()
    for tick in range(48):
        xyz = reference[kept]
        rays = (xyz-eye)/np.linalg.norm(xyz-eye, axis=1)[:, None]
        depth_error = np.choose(segments-2, [.030, -.018, .035])
        points = xyz + rays*depth_error[:, None] + generator.normal(0., .00035, xyz.shape)
        result = probe.observe(tick, loads, points=points, anchors=anchors, stations=(.49, .92),
                               length_m=1., nominal_weight_n=.55, settled=True,
                               camera_origin=eye, segment_ids=segments)
    assert result['locked_nm2'] == pytest.approx(material, rel=.20), result


def test_r192_ray_fit_rejects_ambiguous_span_and_does_not_bridge_motion():
    from dh116.physics.ei_integral import IntegralEIProbe

    probe = IntegralEIProbe()
    anchors = np.array([[0., 0., .5], [.42, 0., .5]])
    points = np.linspace(*anchors, 61)
    loads = np.array([[0., 0., .3], [0., 0., .25]])
    options = dict(anchors=anchors, stations=(.46, .88), length_m=1., nominal_weight_n=.55,
                   settled=True, camera_origin=np.array([.2, 0., 1.5]))
    for tick in range(32):
        result = probe.observe(tick, loads, points=points, **options)
    # With the camera directly above a straight span, the transverse
    # load bends along the ambiguous depth direction.
    assert result['locked_nm2'] is None
    assert result['status'] == 'bending_unobservable'
    probe.candidates.append(.004)
    probe.last_estimate_tick = 31
    result = probe.observe(32, loads, points=points[:17], **options)
    assert len(probe.candidates) == 1
    result = probe.observe(33, loads, points=points, **(options | {'anchors': anchors + .004}))
    assert not probe.candidates and result['averaged_frames'] == 1
    probe.candidates.append(.004)
    result = probe.observe(34, loads * 2., points=points, **options)
    assert result['status'] == 'force_imbalance' and not probe.candidates


@pytest.mark.parametrize('case,begin', [('orange-00', 1223), ('black-00', 1303)])
def test_r192_archive_optical_force_replay_lane0_without_wire_truth(case, begin):
    import json
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    from dh116.physics.ei_integral import IntegralEIProbe
    from dh116.rl.routing import _rgb_mechanical_ei_anchors

    run = (Path(__file__).resolve().parents[1] / 'runs/routing-p5-learning/agy-r80'
           / 'stage-d-r191-probe/stage-d' / case / 'run')
    native = run / 'native'
    if not (native / 'stereo_frames.jsonl').is_file():
        pytest.skip('R191 optical archive is not installed')

    def select(name, lane_key):
        with (native / name).open() as log:
            for row in map(json.loads, log):
                if row['window'] >= begin+100:
                    break
                if row[lane_key] == 0 and row['window'] >= begin:
                    yield row['window'], row

    calibration = json.loads((native/'result.json').read_text())['acquisition']['perception']['calibration']
    eye = np.asarray(calibration['T_world_left'])[:3, 3]
    with np.load(run/'trajectory_lane0.npz') as data:
        wrists = data['wrist_poses_wxyz']
    frames = dict(select('stereo_frames.jsonl', 'env'))
    probe = IntegralEIProbe()
    for tick, row in select('stereo_control_windows.jsonl', 'lane'):
        lift = row['whole_lift_audit']
        wire = frames[tick]['observation']['wire']
        rotations = Rotation.from_quat(wrists[tick][:, [4, 5, 6, 3]]).as_matrix()
        anchors = _rgb_mechanical_ei_anchors([lift['left_base_m'], lift['right_base_m']],
                                              rotations, tabletop_terminal=True)
        # The archive lacks per-frame ledger indices. Use the logged
        # effective left station and tracker overhang for replay.
        result = probe.observe(
            tick, [row['left_net_force_xyz_n'], row['right_net_force_xyz_n']],
            points=wire['points_m'] if wire['valid'] else None, segment_ids=wire['segment_ids'],
            camera_origin=eye, anchors=anchors, length_m=1., nominal_weight_n=.055*9.81,
            settled=lift['tabletop_ei_baseline_frozen'], terminal_station=1.-row['terminal_requested_overhang_mm']/1000.,
            stations=(lift['lift_effective_left_station_m'], 1.-row['gripped_overhang_m']))
        if result['locked_nm2'] is not None:
            break
    assert result['locked_nm2'] == pytest.approx(.009, rel=.20), result
    assert result['projected_residual_m'] < .0015 and result['averaged_frames'] == 8


def test_r193_candidate_timing_and_orange_l4_replay():
    import json
    from pathlib import Path
    from dh116.physics.ei_integral import IntegralEIProbe

    p = IntegralEIProbe()
    anchors = np.array([[0., 0., .7], [0., .43, .7]])
    stations = np.array([.48, .91])
    file = Path('runs/routing-p5-learning/agy-r192/stage-d-window-audit.json')
    if file.is_file():
        lane = next(v for v in json.loads(file.read_text())['lanes']
                    if v['case'] == 'orange-00' and v['lane'] == 4)
        rows = [(f['tick'], f['raw_ei_nm2']) for f in lane['raw_fits']
                if f['estimate_status'] == 'estimated']
    else:
        rows = [(1638, .00979), (1693, .01034), (1700, .00878), (1710, .00928)]
    for tick, value in rows:
        p.accept_candidate(tick, value, anchors, stations)
    # Fixed R192 motion has no third independent block within the TTL.
    assert len(p.candidates) == 2 and p.locked_nm2 is None
    p.accept_candidate(1718, .00928, anchors, stations)  # simulated additional stable block
    assert p.lock_tick == 1718 and p.locked_nm2 == pytest.approx(.00928, abs=.00001)
    for delta, count in [(48, 2), (49, 1)]:
        p = IntegralEIProbe()
        p.accept_candidate(100, .003, anchors, stations)
        p.accept_candidate(100+delta, .003, anchors, stations)
        assert len(p.candidates) == count
    for da, ds in [(.00181, 0.), (0., .00301)]:
        p = IntegralEIProbe()
        p.accept_candidate(100, .003, anchors, stations)
        p.accept_candidate(108, .003, anchors+da, stations+ds)
        assert len(p.candidates) == 1


def test_r193_integral_pause_and_once_only_publish():
    expert = _early_ei_expert()
    expert.stage = 'whole_wire_lift'
    expert.rgb_route1 = True
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 20.)
    stereo, probe, _ = _ei_stereo_with_frame(expert)
    sample = dict(tick=1260, status='estimated', locked_nm2=None, lock_tick=None,
                  method='ray_equilibrium', ei_nm2=.003)
    def accept(window, loads=(.24, .96), table=0.):
        stereo._accept_integral(expert, probe, dict(sample, tick=window), window,
                                right_loads=loads, table_n=table, elapsed_ms=1.5)
    accept(1260)
    accept(1268)
    assert expert.rgb_integral_hold_until == 1292 and probe.locked is None
    assert not probe.span_ready
    sample.update(status='locked_integral', lock_tick=1276, locked_nm2=.003)
    accept(1276, (.19, 1.))
    accept(1276, table=.021)
    assert probe.locked is None
    accept(1276)
    assert probe.initial == probe.locked == expert.rgb_ei_nm2 == .003
    assert probe.lock_tick == 1276 and expert.soft_wire_lift_m > 0.
    assert expert.rgb_ei_audit['support_mode'] == 'ray_equilibrium'
    sample.update(lock_tick=1284, locked_nm2=.009)
    accept(1284)
    assert probe.observe(None, None, None, tick=1285) == .003
    assert expert.rgb_ei_nm2 == .003 and expert.rgb_ei_audit['lock_tick'] == 1276


@pytest.mark.parametrize('lane', [0, 3, 4])
def test_r193_black_lift_recovery_replays_paused_contact(lane):
    import json
    from pathlib import Path

    path = Path('runs/routing-p5-learning/agy-r80/stage-d-r192-probe/stage-d/black-00/run/native/stereo_control_windows.jsonl')
    if not path.exists():
        pytest.skip('R192 archive unavailable')
    with path.open() as stream:
        rows = [w for w in map(json.loads, stream) if w['lane'] == lane and w['stage']=='whole_wire_lift']
    state = routing._TabletopLiftRecovery()
    previous = np.array(rows[0]['whole_lift_audit']['right_q_rad'])
    travel = []
    for w in rows:
        measured = np.array(w['whole_lift_audit']['right_q_rad'])
        loads = w['right_pinch_load_n']
        q = state.command(previous, measured, loads)
        assert q[1] <= .312 and abs(q[0]-previous[0]) <= .0035001
        if loads[1] > 6.5:
            assert q[2] <= previous[2]
        if loads[0] < .08:
            travel.append(q[0]-previous[0])
        previous = q
    assert max(travel) > 0. and min(travel) < 0.
    assert state.active
    for step in range(6):
        previous = state.command(previous, previous, [.42, 1.1])
        assert state.active == (step < 5)


def test_r193_overload_relief_recloses_only_at_low_index_load():
    state = routing._TabletopLiftRecovery()
    q = np.array([.26, .312, .709, 1.15, 1.15, 1.15])
    q = state.command(q, q, [1., 20.38])
    assert q[2] < .709
    held = state.command(q, q, [.02, 1.5])
    assert held[2] == q[2]
    restored = state.command(held, held, [.02, .40])
    assert 0. < restored[2]-held[2] <= .001801


def test_r193_tabletop_release_keeps_progress_and_sweep_checks():
    from dh116.rl.routing_handoff import causal_bore_exit_ready
    args = dict(exposure=.026, feed=.030, measured_feed=.030, rim_n=.24,
                right_loads=(.08, .72), clear=True, visual_conflict=False)
    assert not causal_bore_exit_ready(**args)
    assert causal_bore_exit_ready(**args, tabletop=True)
    for change in [dict(right_loads=(.07, 1.)), dict(right_loads=(.2, .59)), dict(exposure=.0259),
                   dict(feed=.029), dict(measured_feed=.029), dict(clear=False),
                   dict(visual_conflict=True), dict(rim_n=.46)]:
        assert not causal_bore_exit_ready(**(args | change), tabletop=True)


def test_r193_inlet_confidence_never_fabricates_a_fragment():
    import json
    from pathlib import Path

    path = Path('runs/routing-p5-learning/agy-r188/r187-inlet-evidence.json')
    if not path.exists():
        pytest.skip('R187 aperture evidence unavailable')
    rows = json.loads(path.read_text())['rows']
    assert len(rows) == 96 and not any(r['nearest_inlet_band_points'] for r in rows)
    axis = np.array([0., 1., 0.])
    frame = dict(verified_overhang_m=.075, bore_center=np.zeros(3), exit_axis=axis,
                 bore_half_thickness_m=.0075, right_fk=-.08*axis, bore_radial_clearance_m=.004)
    wire = SimpleNamespace(valid=True, tip_m=None, points_m=np.empty((0, 3)), segment_ids=[])
    for row in rows:
        wire.confidence = row['confidence']
        assert routing._rgb_tabletop_inlet_arc(frame, wire, 8) is None
    # Independent positive control at the measured peak confidence.
    wire.confidence = max(r['confidence'] for r in rows)
    wire.points_m = np.linspace(-.033*axis, -.012*axis, 8)
    wire.segment_ids = np.zeros(8)
    assert routing._rgb_tabletop_inlet_arc(frame, wire, 8) is not None
    wire.points_m[:, 0] += .010
    assert routing._rgb_tabletop_inlet_arc(frame, wire, 8) is None


def _r193_windows(color, lane, first, last):
    import json
    from pathlib import Path

    path = (Path('runs/routing-p5-learning/agy-r80/stage-d-r193/stage-d') /
            (color+'-00') / 'run/native/stereo_control_windows.jsonl')
    if not path.is_file():
        pytest.skip('R193 native archive unavailable')
    with path.open() as source:
        rows = [w for w in map(json.loads, source) if w['lane'] == lane and first <= w['window'] <= last]
    assert len(rows) == last-first+1
    return rows


def test_r194_b5_mouth_dip_preserves_reference_and_recertifies():
    rows = _r193_windows('black', 5, 1998, 2067)
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    ins = routing.ContinuousBoreInsertion()
    ins.throat_entered = ins.in_throat = True
    axis = np.array([0., 1., 0.])
    ref = (0, np.zeros(3), np.zeros((7, 3)))
    tracker.bore_mouth_reference = ref
    paused = []
    # Sweep certification is written after the action, consumed next tick.
    sweep_ok = True
    for w in rows:
        tick = w['window']
        loads = w['right_pinch_load_n']
        frame = dict(anchor_epoch=0, right_station_m=.925, right_rotation=np.eye(3),
                     right_fk=axis*w['route1_right_fk_axial_m'], bore_load_n=w['route1_rim_n'])
        tracker.check_mouth_contact(frame, tick, loads, ins,
                                    sweep_ok=sweep_ok, slipped=False)
        sweep_ok = w['causal_send_sweep_certified']
        if tick >= 2060:
            # The archived W2059 retreat lost certification. Replaying that
            # actual outcome must invalidate memory, even after revalidation.
            assert tracker.bore_mouth_reference is None and not ins.throat_entered
            continue
        assert tracker.bore_mouth_reference is ref and ins.throat_entered
        if tracker.mouth_paused:
            assert not routing._rgb_route1_send_supported(loads, tabletop=True)
            paused.append(tick)
        if tick == 2059:
            assert tracker.mouth_status == 'revalidated'
    assert paused == [2057, 2058]


def test_r194_b5_certified_coaxial_creep_and_airborne_default():
    axis = np.array([0., 1., 0.])
    grip = np.array([.014, 0., 0.])
    ins = routing.ContinuousBoreInsertion()
    ins.throat_entered = ins.in_throat = True
    count = 0
    previous_ok = True
    for w in _r193_windows('black', 5, 1998, 2067):
        sweep_ok, previous_ok = previous_ok, w['causal_send_sweep_certified']
        if not routing._rgb_route1_send_supported(w['right_pinch_load_n'], tabletop=True):
            continue
        rim = w['route1_rim_n']
        # The archived radial error is a magnitude. Exercise a transverse
        # grip offset orthogonal to that error, not a reconstructed GT pose.
        tip = np.array([0., w['route1_bore_tip_axial_m'], w['route1_bore_tip_radial_m']])
        step = routing._rgb_tabletop_bore_entry_step(
            ins, tip, axis=axis, rim_n=rim, clearance_m=.005, tip_verified=False,
            sweep_certified=sweep_ok, in_throat=True, grip_radial_offset=grip)
        if .40 <= rim < .45 and not sweep_ok:
            assert step[1] == 0.
        if .40 <= rim < .45 and sweep_ok:
            assert step[1] == pytest.approx(.00025)
            assert step[0] == pytest.approx(-.00060)
            assert ins.tip_radial_error_m < .005
            count += 1
    assert count > 30
    for rim, sweep, centered, rejected in [(.41, True, False, False), (.45, True, True, False),
                                           (.41, False, True, False), (.41, True, True, True)]:
        kw = dict(axis=axis, rim_n=rim, sweep_certified=sweep, threaded=False, rejected=rejected,
                  in_throat=True, grip_radial_offset=grip)
        assert ins.step(np.zeros(3), **kw)[1] == 0.
        assert ins.step(np.zeros(3), **kw, tabletop_centered=centered)[1] == 0.


@pytest.mark.parametrize('color,lane,first,last', [('orange', 5, 2258, 2308), ('black', 4, 1923, 1998)])
def test_r194_send_reclose_bounded_under_archived_loss(color, lane, first, last):
    state = routing._TabletopSendRecovery()
    controller = routing.AdmittanceFingerController()
    q = np.array([.315, .312, .813, 1.15, 1.15, 1.15])
    moves = []
    for w in _r193_windows(color, lane, first, last):
        loads = w['right_pinch_load_n']
        assert not routing._rgb_route1_send_supported(loads, tabletop=True)
        new = routing._rgb_tabletop_send_pinch(controller, q, q, loads, recovery=state)
        assert new[1] <= .312 and new[2] <= .885
        moves.append(new[0]-q[0])
        q = new
    assert 0. < max(moves) <= .0035001 and min(moves) >= -.0035001
    assert state.windows == 36
    routing._rgb_tabletop_send_pinch(controller, q, q, (.20, 1.), recovery=state)
    assert state.windows == 0


@pytest.mark.parametrize('color,lane,first,last', [
    ('orange', 0, 957, 1232), ('orange', 3, 928, 1162), ('black', 0, 1015, 1260),
    ('black', 1, 956, 1299), ('black', 3, 986, 1235)])
def test_r194_weak_index_reclose_lift_replay(color, lane, first, last):
    rows = _r193_windows(color, lane, first, last)
    state = routing._TabletopLiftRecovery()
    restored = 0
    for w in rows:
        q = np.array(w['whole_lift_audit']['right_q_rad'])
        loads = w['right_pinch_load_n']
        new = state.command(q, q, loads)
        assert new[1] <= .312
        if loads[1] > 6.5:
            assert new[2] <= q[2]
        if state.active and loads[1] < .85 and q[2] < .804:
            assert 0. < new[2]-q[2] <= .001801 and new[2] <= .804
            restored += 1
    assert restored and state.active
    for n in range(6):
        state.command(q, q, [.25, 1.])
        assert state.active == (n < 5)




def _r194_send(color, lane, start, end):
    import json
    from pathlib import Path

    path = (Path('runs/routing-p5-learning/agy-r80/stage-d-r194/stage-d') /
            (color+'-00') / 'run/native/stereo_control_windows.jsonl')
    if not path.exists():
        pytest.skip('R194 native archive unavailable')
    with path.open() as src:
        rows = [w for w in map(json.loads, src) if w['lane'] == lane and start <= w['window'] <= end]
    assert len(rows) == end-start+1
    return rows


def test_r195_b0_history_clamp_and_no_crossing_from_fk_only():
    from dh116.physics.routing_cantilever import registered_cantilever_history

    rows = _r194_send('black', 0, 2120, 2170)
    span = rows[35]['route1_tabletop_distal_audit']['registered_span_m']
    history = np.array([.01, -.04, .05833])
    bounded = registered_cantilever_history(history, span)
    assert bounded[2] == pytest.approx(span-.003)
    np.testing.assert_array_equal(bounded[:2], history[:2])
    assert history[2] == .05833
    probe = routing._TabletopMouthProbe()
    axis = np.array([0., 1., 0.])
    for w in rows:
        fk = w['route1_right_fk_axial_m']+.002
        tip = np.array([w['route1_bore_tip_radial_m'], w['route1_bore_tip_axial_m'], 0.])
        estimate = probe.update(tip, fk*axis, axis, span, .004, supported=True,
                                rim=w['route1_rim_n'], certified=w['causal_send_sweep_certified'],
                                fault=False, stereo=None)
        assert not probe.confirmed
        assert np.allclose(estimate[[0, 2]], tip[[0, 2]])
        if w['window'] == 2155:
            assert estimate[1] > tip[1] + .006


def test_r195_occluded_probe_has_one_budget_and_independent_confirmation():
    probe = routing._TabletopMouthProbe()
    axis = np.array([0., 1., 0.])

    def step(y, stereo=None, **kwargs):
        opts = dict(supported=True, rim=.05, certified=True, fault=False, stereo=stereo)
        opts.update(kwargs)
        return probe.update(-.006*axis, y*axis, axis, .075, .004, **opts)

    step(-.076)
    step(-.075)
    assert 0. < probe.room <= .00025
    for _ in range(20):
        probe.charge(.00025)
        step(-.075)
    assert probe.room == 0. and not probe.confirmed
    step(-.074, .001*axis)
    assert not probe.confirmed
    step(-.0725, .0025*axis)
    assert probe.confirmed
    step(-.0725, fault=True)
    assert not probe.confirmed and probe.room == 0.


@pytest.mark.parametrize('override', [dict(certified=False), dict(fault=True),
                                      dict(rim=.15), dict(supported=False)])
def test_r195_r187_b4_hidden_inlet_cannot_certify_from_fk(override):
    import json
    from pathlib import Path

    path = Path('runs/routing-p5-learning/agy-r188/r187-inlet-evidence.json')
    if not path.exists():
        pytest.skip('R187 inlet archive unavailable')
    rows = json.loads(path.read_text())['rows']
    assert len(rows) == 96
    probe = routing._TabletopMouthProbe()
    axis = np.array([0., 1., 0.])
    for i, row in enumerate(rows):
        assert not row['nearest_inlet_band_points']
        args = dict(certified=True, fault=False, rim=.04, supported=True, stereo=None)
        args.update(override)
        probe.update(-.006*axis, (-.075+i*.00005)*axis, axis, .075, .004, **args)
        assert probe.room == 0. and not probe.confirmed


def test_r195_b3_recovery_discards_pre_regrasp_distal():
    rows = _r194_send('black', 3, 2581, 2899)
    assert len(set(tuple(w['control_tip_m']) for w in rows)) == 1
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    tracker.bore_calibrated_tip_m = tracker._bore_retracted_tip = np.array(rows[0]['control_tip_m'])
    tracker.cantilever_angles = np.ones(3)
    tracker.bore_mouth_reference = tracker.distal_stereo = (3, None, None)
    tracker.reset_tabletop_distal()
    assert tracker.bore_calibrated_tip_m is tracker._bore_retracted_tip is None
    assert tracker.bore_mouth_reference is tracker.distal_stereo is tracker.cantilever_angles is None
    for row in rows[::50]:
        grip = np.array([0., row['route1_right_fk_axial_m'], 0.])
        frame = dict(right_fk=grip, right_rotation=np.eye(3), exit_axis=np.array([0., 1., 0.]),
                     anchor_epoch=4, right_station_m=.925, left_station_m=.5, physics_cantilever=True)
        center, _ = tracker._send_constraint(frame, {'right': grip}, row['window'])
        np.testing.assert_allclose(center, grip)


@pytest.mark.parametrize('lane,start,end', [(4, 2385, 2444), (5, 2129, 2449)])
def test_r195_effective_search_excludes_index_overload(lane, start, end):
    state = routing._TabletopSendRecovery()
    controller = routing.AdmittanceFingerController()
    q = np.array([.315, .312, .813, 1., 1., 1.])
    for w in _r194_send('orange', lane, start, end):
        loads = w['right_pinch_load_n']
        before = state.windows
        new = routing._rgb_tabletop_send_pinch(controller, q, q, loads, recovery=state)
        if loads[1] > 2.85:
            assert state.windows == before and new[0] == q[0] and new[2] <= q[2]
        if state.windows > before:
            assert 0. < abs(new[0]-q[0]) <= .0035001
        if lane == 5 and w['window'] == 2164:
            assert state.windows <= 7
        assert state.windows <= 36 and new[1] <= .312
        q = new
    assert state.windows > 0


def test_r195_o3_reapproach_after_retreat_does_not_consume_or_reset_probe():
    probe = routing._TabletopMouthProbe()
    axis = np.array([0., 1., 0.])

    def step(y):
        probe.update(-.007*axis, y*axis, axis, .075, .004, supported=True, rim=0.,
                     certified=True, fault=False, stereo=None)

    step(-.076)
    step(-.075)
    probe.charge(.0002)
    # R195 O3 backed >10 mm away while the face-search state was still active.
    for y in np.arange(-.076, -.088, -.001):
        step(y)
    step(-.087)
    assert probe.room is None or probe.room > 0.
    probe.charge(.00025)
    assert probe.spent == pytest.approx(.0002)
    for y in np.linspace(-.087, -.075, 13):
        step(y)
    assert probe.room > 0. and probe.spent == pytest.approx(.0002)
    assert not probe.confirmed


def test_r195_oblique_grip_enters_probe_at_projected_reach():
    probe = routing._TabletopMouthProbe()
    axis = np.array([0., 1., 0.])
    for y in (-.074, -.073):
        probe.update(-.008*axis, np.array([0., y, .028]), axis, .073, .004,
                     supported=True, rim=0., certified=True, fault=False, stereo=None)
    assert probe.room is None and probe.start is None


def test_r195_o2_fk_coasts_after_zero_feed():
    # Recorded O2 FK increments after W1950 with the commanded projection removed.
    disturbance_mm = [.2731, .1219, .0899, .0829, .0796, .072, .0749, .0732, .0842,
                      .0905, .0863, .1467, .1436, .0782, .045, .0213] + [.065]*40
    axis = np.array([0., 1., 0.])
    probe = routing._TabletopMouthProbe()
    fk = -.075
    maximum = command = 0.
    for drift in disturbance_mm:
        probe.update(-.002*axis, fk*axis, axis, .075, .004,
                     supported=True, rim=0., certified=True, fault=False, stereo=None)
        applied = probe.axial_limit()
        probe.charge(applied)
        command += max(0., applied)
        fk += applied + drift*.001
        maximum = max(maximum, fk+.075)
    assert 0. < command <= .004 and .002 <= maximum <= .004
    assert not probe.confirmed and probe.spent <= .004


def _r196_records():
    import json
    from pathlib import Path

    root = Path('runs/routing-p5-learning/agy-r80/stage-d-r195/confirmed/stage-d')
    chosen = {'orange': {0: [2127, 2472], 2: [2080, 2776], 3: [2170, 2176],
                         4: [2195, 2330], 5: [1900]}, 'black': {5: [1401, 1402, 1407, 1593]}}
    records = {}
    for color, lanes in chosen.items():
        folder = root / (color+'-00') / 'run/native'
        if not folder.exists():
            pytest.skip('R195 archived replay not installed')
        with (folder/'stereo_control_windows.jsonl').open() as fp:
            for w in map(json.loads, fp):
                if w['window'] in lanes.get(w['lane'], ()):
                    records[color[0], w['lane'], w['window']] = w
    return records


def test_r196_optical_dropout_retains_baseline_but_innovation_resets():
    axis = np.array([0., 1., 0.])
    probe = routing._TabletopMouthProbe()

    def step(y, tip):
        probe.update(-.002*axis, y*axis, axis, .075, .006, supported=True, certified=True,
                     fault=False, rim=0., stereo=tip)

    step(-.076, -.001*axis)
    step(-.0754, None)
    step(-.0746, .0004*axis)
    assert probe.confirmed
    step(-.0746, .019*axis)
    assert not probe.confirmed and probe.optical is None
    step(-.076, -.001*axis)
    step(-.0758, -.001*axis)
    for y in (-.0756, -.0752):
        step(y, None)
    step(-.0744, .0006*axis)
    assert not probe.confirmed


def _r196_segment(front, *, split=False, jump=False):
    axis = np.array([0., 1., 0.])
    points = np.linspace(front-.028, front, 7)[:, None]*axis
    return SimpleNamespace(valid=True, confidence=.86, points_m=points,
                           segment_ids=np.array([0,0,0,1,1,1,1]) if split else np.zeros(7),
                           tip_valid=jump, tip_m=points[-1]+[.15,0.,0.] if jump else None,
                           tip_source='bilateral_supported_tip_landmark')


def test_r196_contiguous_segment_moves_independently_of_fk():
    axis = np.array([0., 1., 0.])
    for split, jump, moved in [(False, False, False), (True, False, True),
                               (False, True, True), (False, False, True)]:
        probe = routing._TabletopMouthProbe()
        for i in range(7):
            gain = .00024*i
            grip = (-.076+gain)*axis
            wire = _r196_segment(-.001+(gain if moved else 0.), split=split, jump=jump)
            probe.update(-.005*axis, grip, axis, .075, .006, supported=True, rim=.03, certified=True,
                         fault=False, stereo=None, inlet_wire=wire, mouth=np.zeros(3))
        assert probe.confirmed == (moved and not split and not jump)
        assert probe.inlet_supported == probe.confirmed
        assert not routing._rgb_send_crossing_proved(SimpleNamespace(
            rgb_guide_evidence=None, rgb_causal_exit_m=None))


def test_r196_inlet_admits_only_short_guide_and_keeps_rollback_guard():
    guide = routing._RgbGuidePush(tabletop=True)
    ev = SimpleNamespace(entry_ready=False, crossing_ready=False, rollback=False, transfer_m=0.)
    for _ in range(10):
        guide.observe_right_feed(None, -.078, .00025, None, inlet_supported=True)
    assert guide.entry_supported(ev) and guide.admission_reason == 'tabletop_feed_stall'
    axis = np.array([0., 1., 0.])
    options = dict(left_supported=True, rim_load=.03, peg_intact=True, pad_axial=-.078, evidence=ev)
    ev.rollback = True
    assert not guide.audit_candidate(axis, axis, .025, (.25, 1.1), **options)
    ev.rollback = False
    assert guide.step(np.zeros(3), axis, axis, .025, (.25, 1.1), **options)
    assert guide.occluded_probe and guide.budget_m <= .004


def test_r196_retry_and_spiral_use_same_braked_budget():
    axis = np.eye(3)[1]
    probe = routing._TabletopMouthProbe()
    args = dict(supported=True, certified=True, rim=.01, stereo=None, fault=False)
    probe.update(.022*np.eye(3)[0], -.07*axis, axis, .075, .006, **args)
    assert probe.start is None and probe.room == 0.
    probe.update(-.002*axis, -.07*axis, axis, .075, .006, **args)
    probe.charge(.002)
    probe = probe.retry()
    probe.update(-.002*axis, -.075*axis, axis, .075, .006, **args)
    probe.update(-.002*axis, -.0738*axis, axis, .075, .006, **args)
    assert probe.spent >= .00319 and probe.axial_limit() <= 1.e-9
    search = routing._TabletopBoreFaceSearch()
    search.origin = -.075*axis
    search.probe_axial = search.probe_peak = -.075
    search.phase, search.probe_stall = 'probe', 0
    step = search.step(-.0718*axis, np.eye(3), tip_axial=-.001, rim_n=0., supported=True, probe=probe)
    assert search.phase == 'locked' and step @ axis <= 0.
    assert not probe.confirmed


def test_r196_prestage_margin_and_release_contract():
    axis = np.eye(3)[1]
    offsets = np.stack((np.zeros(3), -.005*axis, .005*axis))
    step = routing._rgb_palm_clearance_step(np.array([-.000036, .0051, -.005]), offsets)
    assert 0. < np.linalg.norm(step) <= .0006 and step @ axis < 0.
    assert not routing._rgb_palm_clearance_step(np.array([.005, .009, .001]), offsets).any()
    gate = routing._rgb_pre_release_supported
    assert gate((.08, .72), tabletop=True, causal=True, armed=False)
    assert gate((.08, .72), tabletop=True, causal=False, armed=False)
    assert not gate((.08, .71), tabletop=True, causal=True, armed=True)
    assert not gate((.079, 2.), tabletop=True, causal=True, armed=True)
    assert not gate((.08, .72), tabletop=False, causal=True, armed=False)
    assert not gate((.40, .60), tabletop=False, causal=False, armed=False)


def test_r196_confirmed_replay_orange_and_b5():
    rows = _r196_records()
    axis = np.eye(3)[1]
    for lane, tick in [(0,2127), (3,2170)]:
        w = rows['o', lane, tick]
        tip = np.array([w['route1_bore_tip_radial_m'], w['route1_bore_tip_axial_m'], 0.])
        p = routing._TabletopMouthProbe()
        p.update(tip, -.070*axis, axis, .078, .006, supported=True, rim=w['route1_rim_n'],
                 certified=True, fault=False, stereo=None)
        assert not p.confirmed and p.start is None
    w = rows['o', 0, 2472]
    assert w['tip_gate'] == 'bore_mouth_fk_hold' and not w['tabletop_mouth_probe']['confirmed']
    assert rows['o', 3, 2176]['route1_shield_rejection'] == 'native_bore_sweep'
    b = rows['o', 5, 1900]['route1_fixture_blocker']
    assert b['link'] == 'left.base_link' and b['clearance_mm'] < 0.
    step = routing._rgb_palm_clearance_step(np.array([.001*b['clearance_mm'], .0055]),
                                             np.stack([np.zeros(3), -.006*axis]))
    assert step @ axis < 0.
    w = rows['o', 2, 2080]
    q = np.array(w['tabletop_send_measured_q'])
    state = routing._TabletopSendRecovery(windows=w['tabletop_send_reclose_windows'])
    start = q.copy()
    for _ in range(40):
        target = q.copy()
        state.reclose(target, q, q, w['right_pinch_load_n'])
        assert q[2]-.00121 <= target[2] <= q[2] and target[1] <= .3121
        q = target
    assert .765 <= q[2] < start[2]-.004 and state.windows == 28
    trace = rows['o', 4, 2195]['route1_axial_trace']
    assert trace['entry'] > 0. > trace['span_limit']
    step = routing._rgb_tabletop_span_step(axis*trace['span_limit']*.001, axis, trace['entry']*.001)
    assert step @ axis == pytest.approx(0.)
    assert rows['o', 4, 2330]['right_pinch_load_n'][0] < .08
    assert rows['o', 2, 2776]['route1_shield_rejection'] == 'native_bore_sweep'
    expert = _early_ei_expert()
    expert.stage, expert.rgb_route1 = 'whole_wire_lift', True
    expert.rgb_tabletop_ei_pose = (expert.cmd_pos.copy(), expert.cmd_rot.copy(), 20.)
    stereo, probe, _ = _ei_stereo_with_frame(expert)
    for tick in (1401, 1402, 1593):
        w = rows['b', 5, tick]
        stereo._accept_integral(expert, probe, dict(w['integral_ei_probe'], sequence_start=tick != 1402),
                                tick, right_loads=w['right_pinch_load_n'], table_n=0., elapsed_ms=1.)
    assert expert.rgb_integral_hold_until == 1625
    for tick in (1700, 1800, 1900):
        stereo._accept_integral(expert, probe, dict(w['integral_ei_probe'], tick=tick, sequence_start=True),
                                tick, right_loads=(1., 1.), table_n=0., elapsed_ms=1.)
    assert expert.rgb_integral_hold_until == 1625


def test_r196_station_hysteresis_is_bounded_and_slip_breaks_vote():
    from dh116.physics.ei_integral import IntegralEIProbe
    p = IntegralEIProbe()
    anchors = np.array([[0.,0.,.5], [.42,0.,.5]])
    options = dict(anchors=anchors, points=np.linspace(*anchors, 61), length_m=1., nominal_weight_n=.55,
                   settled=True, camera_origin=np.array([.2, 0., 1.5]), station_pitch_m=.025)
    loads = np.array([[0.,0.,.30],[0.,0.,.25]])
    for tick in range(7):
        report = p.observe(tick, loads, stations=(.45+.025*(tick%2),.925), **options)
        assert report['averaged_frames'] == tick//2 + 1
    p.accept_candidate(6, .009, anchors, (.45,.925))
    p.observe(7, loads, stations=(.475,.925), slip_detected=True, **options)
    assert not p.candidates and not p.frames
    p.observe(8, loads, stations=(.45,.925), **options)
    p.observe(9, loads, stations=(.454,.925), **options)
    assert len(p.frames) == 1
    for tick in range(10, 14):
        p.observe(tick, loads, stations=(.479,.925), **options)
    assert len(p.frames) < 5



def test_r196_far_global_endpoint_cannot_seed_bore_tracker():
    from dh116.physics.routing_perception import RoutingWireEstimate
    xyz = _r196_segment(-.001, jump=True)
    wire = RoutingWireEstimate(xyz.points_m, xyz.segment_ids, .028, xyz.tip_m, None, True,
                               True, .86, True, False, 'ok', 1.)
    frame = dict(right_fk=np.array([0., -.076, 0.]), exit_axis=np.eye(3)[1],
                 bore_center=np.array([0., .002, 0.]), bore_half_thickness_m=.002,
                 bore_radial_clearance_m=.006, verified_overhang_m=.075)
    clean = routing._rgb_associate_inlet_tip(wire, frame)
    assert not clean.tip_valid and clean.tip_m is None
    assert clean.points_m is wire.points_m and wire.tip_valid


def test_r196_span_fit_preserves_pocket_without_reversing_base():
    ctrl = _early_ei_expert()
    ctrl.stage = 'thread_send'
    ctrl.ledger = SimpleNamespace(left_station_m=.40, right_station_m=.82, current_left_anchor_slip_m=.001)
    ctrl.cmd_rot = np.stack([np.eye(3), routing.Rotation.from_rotvec([-.008, 0., 0.]).as_matrix()])
    positions = np.array([[0., 0., .5], [0., .408, .5]])
    ctrl.cmd_pos = positions.copy()
    ctrl.cmd_pos[1, 1] += .000605
    pads = {hand:dict(base_pos=pos,base_rot=np.eye(3)) for hand,pos in zip(('left','right'),positions)}
    pivots = np.array([[0., 0., .10], [0., 0., .10]])
    ctrl._limit_material_span(pads, pivots, None, contacts={'left_total_n':1.},
                              airborne_guard=True, tabletop_send_axis=np.eye(3)[1], allow_right_retreat=False)
    assert ctrl.cmd_pos[1, 1] >= positions[1, 1]-1.e-9
    pockets = ctrl.cmd_pos+(ctrl.cmd_rot@pivots[...,None])[...,0]
    assert np.linalg.norm(pockets[1]-pockets[0]) <= .4080001


def test_r201_unrelated_endpoint_blocks_normal_spiral_and_occluded_feed():
    # An opposite-strand detection is invalid evidence. An aligned right
    # grip that is still 35 mm short cannot yet be spending probe travel.
    axis = np.eye(3)[1]
    mouth = routing._TabletopMouthProbe()
    wire = _r196_segment(-.001, jump=True)
    args = dict(supported=True, certified=True, rim=.01, stereo=None, fault=False,
                inlet_wire=wire, mouth=np.zeros(3))
    for lift in range(36):
        y = -.110 + .001*lift
        mouth.update((y+.075)*axis, y*axis, axis, .075, .006, **args)
        mouth.advance_mode(0., 0., .006, .01, supported=True, certified=True, rim=.01, fault=False)
        assert mouth.gate == 'unrelated_endpoint' and mouth.blocked
        assert mouth.axial_limit() == 0. and mouth.start is None
        assert not mouth.occluded_advance and not mouth.confirmed and mouth.optical is None
    for i in range(1, 14):
        mouth.update(i*.00025*axis, (-.075+i*.00025)*axis, axis, .075, .006, **args)
    assert not mouth.confirmed and mouth.axial_limit() <= 0.
    mouth.update(.004*axis, -.071*axis, axis, .075, .006, **dict(args, certified=False))
    assert mouth.room == 0.


def test_r196_inlet_guard_does_not_extend_on_discontinuous_ids():
    # Ambiguous or split observations are distinct from one missing frame.
    axis = np.eye(3)[1]
    probe = routing._TabletopMouthProbe()
    for i, split in enumerate((False, True, False)):
        gain = i*.0007
        probe.update(-.002*axis, (-.076+gain)*axis, axis, .075, .006,
                     supported=True, rim=.04, certified=True, fault=False,
                     stereo=None, inlet_wire=_r196_segment(-.001+gain, split=split),
                     mouth=np.zeros(3))
    assert not probe.confirmed


def test_r196_visible_inlet_motion_is_not_an_exit_measurement():
    axis = np.eye(3)[1]
    probe = routing._TabletopMouthProbe()
    for i in range(7):
        gain = i*.00024
        tip = probe.update(-.001*axis, (-.075+gain)*axis, axis, .075, .006,
                           supported=True, rim=.04, certified=True, fault=False,
                           stereo=None, inlet_wire=_r196_segment(-.006+gain), mouth=np.zeros(3))
    assert probe.inlet_supported and probe.confirmed
    # Last visible interior point must not become the (occluded) tip.
    assert -.001 <= tip @ axis <= 0.
    assert not routing._rgb_send_crossing_proved(SimpleNamespace(
        rgb_guide_evidence=None, rgb_causal_exit_m=None))




def test_r197_local_exit_requires_changed_bilateral_connected_pixels():
    # Rectified cameras, 1 px/mm at the bore. The search must find a real
    # changed distal contour, not a static collar or a unilateral landmark.
    projection = np.array([[[1000, 0, cx, 0], [0, 1000, 32, 0], [0, 0, 1, 0]]
                           for cx in (40, 30)], dtype=float)
    # A 10 mm physical baseline at unit depth gives a ten pixel disparity.
    projection[1,0] = [1000.,0.,40.,-10.]
    maps = np.zeros((2, 112, 80), dtype=np.uint8)
    reference = np.full_like(maps, 110)
    image = reference.copy()
    def observe():
        return routing._rgb_exit_roi_depth(
            np.array([0., 0., 1.]), np.eye(3)[1], projection, maps, image, reference)
    assert observe() is None
    for eye, cx in enumerate((40, 30)):
        maps[eye, 33:63, cx-3:cx+4] = 240
        assert observe() is None
        image[eye, 33:63, cx-3:cx+4] = 50
        if not eye:
            assert observe() is None
    assert .026 <= observe() <= .031
    image[1, 43:] = 110
    assert observe() is None
    image[:] = 110
    image[:, 54:] = 30
    assert observe() is None
    image[:] = 30
    maps[:] = 255
    assert observe() is None


def test_r197_exit_proof_is_fresh_independent_and_rollback_sensitive():
    roi = routing._TabletopExitROI()
    expert = SimpleNamespace(start_mode='tabletop', rgb_guide_evidence=None,
                             rgb_causal_exit_m=.033, rgb_exit_roi=roi)
    assert not routing._rgb_send_crossing_proved(expert)
    for tick, depth in enumerate((.027, .028, .0285)):
        roi.observe(tick, depth)
        assert routing._rgb_send_crossing_proved(expert) == (tick == 2)
    expert.rgb_guide_evidence = SimpleNamespace(rollback=True, crossing_ready=True, exposure_m=.035)
    assert not routing._rgb_send_crossing_proved(expert)
    roi.observe(3, None)
    expert.rgb_guide_evidence = None
    assert not routing._rgb_send_crossing_proved(expert)
    expert.start_mode = 'airborne'
    assert routing._rgb_send_crossing_proved(expert)


def test_r197_no_low_rim_brake_backoff_or_locked_offset_deadband():
    search = routing._TabletopBoreFaceSearch()
    grip = np.array([0., -.068, 0.])
    search.zero_windows = 40
    assert search.step(grip, np.eye(3), tip_axial=.008, rim_n=.065, supported=True) is None
    search.origin = grip.copy()
    search.offset = np.array([0., 0., .006])
    search.phase = 'locked'
    for rim in (.0, .119, .145):
        step = search.step(grip+[0., 0., .004], np.eye(3), tip_axial=-.0027, rim_n=rim, supported=True)
        assert step[1] > 0. and step[2] > 0. and search.phase == 'locked'


def test_r197_recovery_unloads_in_place_and_blocks_commit():
    measured = np.array([.30, .30, .804, .18, .18, .18])
    target = measured + .01
    assert not routing._rgb_unplanned_recovery_safe(target, measured, (1.68, 19.11))
    assert target[2] < measured[2] and np.all(target[:3] <= measured[:3])
    assert routing._rgb_unplanned_recovery_safe(target, measured, (1., 3.5))


def test_r197_occluded_stroke_is_bounded_without_claiming_crossing():
    probe = routing._TabletopMouthProbe()
    axis = np.eye(3)[1]
    advance = 0.
    for i in range(200):
        grip = (-.074+advance)*axis
        probe.update(.004*axis, grip, axis, .075, .003,
                     supported=True, certified=True, rim=.02, fault=False, stereo=None)
        probe.advance_mode(.004, .001, .003, .010, supported=True, certified=True,
                           rim=.02, fault=False)
        limit = probe.axial_limit()
        if i==30:
            assert 0. < limit <= .00025 and probe.occluded_advance
        assert not probe.confirmed
        if limit is not None:
            applied = min(.0002, max(0., limit))
            probe.charge(applied)
            advance += applied
    assert probe.axial_limit() <= 0.
    assert .030 <= advance <= .032 and probe.spent <= .032
    for overrides in (dict(supported=False), dict(certified=False), dict(fault=True),
                      dict(rim=.40), dict(radial=.012), dict(grip_radial=.034)):
        args = dict(axial=.005, radial=.001, clearance=.003, grip_radial=.010,
                    supported=True, certified=True, rim=.04, fault=False)
        p = routing._TabletopMouthProbe(start=-.070, continuous=True)
        for _ in range(5):
            p.advance_mode(**args)
        assert p.occluded_advance
        p.advance_mode(**(args | overrides))
        assert not p.occluded_advance


@pytest.mark.parametrize('risk', ['anchor', 'slip', 'force', 'uncertainty', 'stable'])
def test_r197_ei_vote_motion_and_uncertainty_guards(risk):
    from dh116.physics.ei_integral import IntegralEIProbe

    probe = IntegralEIProbe()
    for tick in (0, 8, 16):
        anchors = np.zeros((2, 3))
        loads = np.zeros((2, 3))
        if tick == 16 and risk == 'anchor':
            anchors[0, 0] = .0019
        if tick == 16 and risk == 'force':
            loads[:, 1] = [.31, -.31]
        probe.accept_candidate(tick, .009, anchors, np.array([.50, .93]),
                               ci_ratio=1.8 if risk == 'uncertainty' else 1.4,
                               trim_stable=False, forces=loads,
                               slip_m=.0001*tick if risk == 'slip' else 0.)
    assert (probe.locked_nm2 is not None) == (risk == 'stable')


def test_r197_confirmed_records_replay_exit_motion_and_ei_votes():
    import json
    from pathlib import Path
    from dh116.physics.ei_integral import IntegralEIProbe

    base = Path('runs/routing-p5-learning/agy-r80/stage-d-r196/confirmed/stage-d')
    if not base.is_dir():
        pytest.skip('requires local R196 confirmed control records')
    preserved, rejected, advanced = set(), set(), set()
    axis = np.eye(3)[1]
    for color in ('orange', 'black'):
        probes = [IntegralEIProbe() for _ in range(6)]
        mouth = routing._TabletopMouthProbe()
        with (base / (color+'-00/run/native/stereo_control_windows.jsonl')).open() as rows:
            for line in rows:
                w = json.loads(line)
                tick, lane = w['window'], w['lane']
                name = color[0]+str(lane)
                if lane == 3 and ((color == 'orange' and 2142 <= tick <= 2203)
                                  or (color == 'black' and 1967 <= tick <= 2111)):
                    ax, rad = w['route1_bore_tip_axial_m'], w['route1_bore_tip_radial_m']
                    opts = dict(supported=routing._rgb_route1_send_supported(
                        w['right_pinch_load_n'], tabletop=True),
                        certified=w['causal_send_sweep_certified'], rim=w['route1_rim_n'], fault=False)
                    grip = (w['route1_right_fk_axial_m']+.002)*axis
                    mouth.update(np.array([rad, ax, 0.]), grip, axis, .075, .003, stereo=None, **opts)
                    mouth.advance_mode(ax, rad, .003, .012, **opts)
                    if mouth.occluded_advance and mouth.axial_limit() > 0.:
                        advanced.add(name)
                    assert not mouth.confirmed
                s = w.get('integral_ei_probe') or {}
                if s.get('status') not in ('estimated', 'locked_integral'):
                    continue
                probe = probes[lane]
                if s.get('sequence_start'):
                    probe._discard_candidates()
                # Replay candidate-level observations only. Absolute anchor poses
                # are not archived; chord displacement is the available component.
                anchors = np.array([[0., 0., 0.], [0., s['chord_m'], 0.]])
                stations = np.array([s['right_station_m']-s['material_span_m'], s['right_station_m']])
                probe.accept_candidate(tick, s['ei_nm2'], anchors, stations,
                                       ci_ratio=s['profile_high_nm2']/s['profile_low_nm2'],
                                       trim_stable=w['whole_lift_audit']['tabletop_ei_trim_stable'],
                                       forces=np.array([w['left_net_force_xyz_n'],w['right_net_force_xyz_n']]))
                if s['status']=='locked_integral':
                    if probe.locked_nm2 is None:
                        rejected.add(name)
                    else:
                        assert probe.locked_nm2 == pytest.approx(s['locked_nm2'])
                        preserved.add(name)
    assert preserved == {'o0','o2','o3','o4','o5','b2','b3','b4'}
    assert rejected == {'b1','b5'}
    assert advanced == {'o3','b3'}


def test_r197_native_stage_loop_resolves_exit_freshness_names():
    """The loop uses win_idx, whereas the camera callback receives window."""
    import builtins
    import dis

    undefined = {
        inst.argval for inst in dis.get_instructions(routing._exercise_routing_native)
        if inst.opname == 'LOAD_GLOBAL' and inst.argval not in vars(routing)
        and inst.argval not in vars(builtins)
    }
    assert not undefined

def _r198_pair(length, dx=7, *, defect=None):
    # Rectified pair, 1 px/mm, 100 mm baseline. A shifted, finite ridge
    # must have support from both cameras and a physically possible depth.
    p = np.array([[[1000.,0.,55.,-1000.*b],[0.,1000.,32.,0.],[0.,0.,1.,0.]]
                  for b in (0., .1)])
    p[1,0,2] = 145.
    ref = np.full((2,120,112),110,np.uint8)
    image = ref.copy()
    maps = np.zeros_like(ref)
    for eye,cx in enumerate((55+dx,45+dx)):
        if defect == 'mono' and eye:
            continue
        if defect == 'disparity' and eye:
            cx -= 5
        width = 11 if defect == 'hand' else 3
        start = 44 if defect == 'detached' else 33
        zone = np.s_[eye,start:33+length,cx-width:cx+width+1]
        maps[zone] = 235
        image[zone] = 45
        if defect == 'rim':
            ref[zone] = image[zone]
    diag = {}
    depth = routing._rgb_exit_roi_depth(np.array([0.,0.,1.]), np.eye(3)[1],
                                         p, maps, image, ref, diagnostic=diag)
    assert len(diag['eyes']) == 2 and all('reason' in e for e in diag['eyes'])
    return depth


def test_r198_exit_local_stereo_ridge_and_negatives():
    for dx in (-10,-7,0,7,10):
        assert .003 <= _r198_pair(6, dx) <= .008
        assert .026 <= _r198_pair(30, dx) <= .032
    assert _r198_pair(0) is None
    for fault in ('mono','rim','hand','detached','disparity'):
        assert _r198_pair(8, defect=fault) is None


def test_r198_tier1_does_not_release_or_survive_a_contradiction():
    roi = routing._TabletopExitROI()
    expert = SimpleNamespace(start_mode='tabletop', rgb_exit_roi=roi, rgb_causal_exit_m=.04,
                             rgb_guide_evidence=None)
    for t,depth in enumerate((.004, None, .005, .006)):
        roi.observe(t,depth)
        assert routing._rgb_send_crossing_proved(expert) == (t==3)
        assert routing._rgb_tabletop_optical_exit(expert) is None
    roi.observe(4,None)
    assert routing._rgb_send_crossing_proved(expert)
    roi.observe(5,None)
    assert not routing._rgb_send_crossing_proved(expert)
    for t in range(6,9):
        roi.observe(t,.027)
    assert routing._rgb_tabletop_optical_exit(expert) == .027
    roi.observe(9,None)
    assert routing._rgb_tabletop_optical_exit(expert) is None
    roi.observe(10,.028)
    roi.observe(11,.028)
    roi.observe(12,.028)
    roi.observe(13,.005)
    assert not routing._rgb_send_crossing_proved(expert)
    for t in range(14,17):
        roi.observe(t,.008)
    roi.check_grip(-.070,False)
    roi.check_grip(-.072,False)
    expert.rgb_guide_evidence = SimpleNamespace(rollback=False, crossing_ready=True, exposure_m=.028)
    assert not routing._rgb_send_crossing_proved(expert)
    roi.observe(17, None, dict(reason='geometry_conflict'))
    assert routing._rgb_tabletop_optical_exit(expert) is None


def test_r198_bore_load_relief_bounded_and_no_refund():
    p = routing._TabletopMouthProbe(start=-.077, spent=.018, continuous=True)
    axis = np.eye(3)[1]
    p.occluded_advance = True
    p.centered_windows = 12
    for t in range(13):
        step = p.relief_step(.401, axis, np.array([.016,0.,.005]), engaged=True, supported=True)
        if t < 12:
            assert step @ axis == 0. and 0. < np.linalg.norm(step) <= .00035 + 1.e-15
        else:
            assert -.00055 <= step @ axis < 0.
    assert p.spent == .018 and p.retry().spent == .018
    p.on_passage(-.052)
    assert p.room is None and p.axial_limit() is None
    assert p.prior_spent == p.spent == .018
    p.room = .00025
    assert p.axial_limit() == 0.  # dropout cannot turn into the old brake's negative feed
    p.occluded_advance = True
    assert p.axial_limit() == .00025
    p.spent = .0314
    assert p.axial_limit() == 0.
    for rim in (.45,.51,.55):
        probe = routing._TabletopMouthProbe()
        move = probe.relief_step(rim,axis,np.zeros(3),engaged=True,supported=True)
        assert move @ axis <= 0.
        if rim >= .55:
            assert move @ axis < 0.
    assert p.relief_step(.11, axis, np.zeros(3), engaged=True,supported=False) is None


def test_r198_guide_load_state_and_no_fk_transfer():
    axis = np.eye(3)[1]
    guide = routing._RgbGuidePush(tabletop=True)
    evidence = SimpleNamespace(rollback=False, crossing_ready=False, entry_ready=False, transfer_m=0.)
    args = dict(left_supported=True,rim_load=.36,peg_intact=True,pad_axial=-.055,evidence=evidence)
    loads = (.18,1.3)
    for i in range(9):
        guide.observe_right_feed(None,-.055,.00025 if i%2==0 else 0.,None, inlet_supported=True)
    assert guide.admission_reason == 'tabletop_feed_stall'
    assert not guide.audit_candidate(axis,axis,.04,loads,**args)
    guide.exit_confirmed = True
    assert guide.audit_candidate(axis,axis,.04,loads,**args)
    assert not guide.audit_candidate(axis,axis,.04,loads,**(args|dict(rim_load=.45)))
    assert guide.step(np.zeros(3),axis,axis,.04,loads,**args)
    assert not guide.occluded_probe and guide.abort_reason is None
    guide.phase = 'settle'
    guide.pause = 5
    guide.step(.004*axis,axis,axis,.04,loads,**args)
    assert guide.abort_reason == 'no_measured_material_transfer'
    assert not routing._RgbGuidePush().rim_clear(.22)


def test_r198_recovery_unload_hysteresis_and_certifiable_finger_only():
    brake = routing._TabletopRecoveryBrake()
    assert brake.update((.25,2.9))
    assert brake.update((.25,5.4))
    assert brake.update((.25,2.35))
    for _ in range(5):
        brake.update((.25,.5))
    assert not brake.active
    action = np.ones(24)
    hold = routing._rgb_recovery_finger_unload(action,(.25,5.4))
    assert hold[8] < 0. and np.all(hold[6:12] <= 0.)
    assert not np.any(hold[:6]) and not np.any(hold[12:])
    assert np.all(action==1.)

def test_r198_replay_confirmed_exit_budget_and_loads():
    import json
    from pathlib import Path
    root = Path('runs/routing-p5-learning/agy-r80/stage-d-r197/confirmed/stage-d')
    path = root/'orange-00/run/native/stereo_control_windows.jsonl'
    if not path.exists():
        pytest.skip('requires archived R197 windows')
    axis = np.eye(3)[1]
    probe = routing._TabletopMouthProbe()
    advances = 0
    brake = {lane:routing._TabletopRecoveryBrake() for lane in (3,4,5)}
    overloads = {k:0 for k in brake}
    with path.open() as rows:
        for w in map(json.loads,rows):
            lane, t = w['lane'],w['window']
            if lane in brake and w['stage']=='regrasp_and_recover':
                loads = w['right_pinch_load_n']
                active = brake[lane].update(loads)
                if max(loads)>3.5:
                    assert active
                    overloads[lane]+=1
            if lane!=3 or not 2030<=t<=2318:
                continue
            rim = w['route1_rim_n']
            supported = routing._rgb_route1_send_supported(w['right_pinch_load_n'], tabletop=True)
            opts = dict(supported=supported,certified=w['causal_send_sweep_certified'],rim=rim,fault=False)
            x, y = w['route1_bore_tip_radial_m'], w['route1_bore_tip_axial_m']
            grip = (w['route1_right_fk_axial_m']+.002)*axis
            probe.update(np.array([x,y,0.]),grip,axis,.075,.003,stereo=None,**opts)
            probe.advance_mode(y,x,.003,.012,**opts)
            cmd = probe.relief_step(rim,axis,np.array([.012,0.,0.]),engaged=True,supported=supported)
            if t in (2148,2214,2282):
                assert cmd is not None and cmd@axis == 0.
                advances+=1
            assert not probe.confirmed
    assert advances==3 and overloads=={3:111,4:65,5:9}


def test_r198_real_slip_replay_eligibility():
    # A score-side station is not what the controller voted on.
    import json
    from pathlib import Path
    base = Path('runs/routing-p5-learning/agy-r80')
    for batch, lanes in ((197,(0,)),(196,(1,5))):
        path = base/f'stage-d-r{batch}/confirmed/stage-d/black-00/run/native/stereo_control_windows.jsonl'
        if not path.exists():
            pytest.skip('requires R196 and R197 control records')
        votes = {n:[] for n in lanes}
        with path.open() as rows:
            for row in map(json.loads,rows):
                probe = row.get('integral_ei_probe') or {}
                if row['lane'] in lanes and probe.get('ei_nm2') is not None:
                    votes[row['lane']].append(probe.get('control_slip_m'))
        for history in votes.values():
            assert history and all(s is None for s in history), 're-evaluate EI replay eligibility'




@pytest.mark.parametrize('bad', ['axial','radial','grip_radial','rim','supported','certified','fault','continuity'])
def test_r199_recenter_uses_four_safe_samples_and_no_refund(bad):
    probe = routing._TabletopMouthProbe(spent=.002, returning=True, continuous=True)
    ins = SimpleNamespace(tabletop_off_axis_withdrawing=True)
    good = dict(axial=-.002, radial=.002, clearance=.003, grip_radial=.029,
                supported=True, certified=True, rim=.0, fault=False)
    values = dict(axial=.0051, radial=.0031, grip_radial=.033, rim=.15, supported=False,
                  certified=False, fault=True)
    for i in range(7):
        args = good.copy()
        probe.continuous = bad != 'continuity' or i != 3
        if i == 3 and bad in values:
            args[bad] = values[bad]
        probe.recenter(ins, **args)
        assert ins.tabletop_off_axis_withdrawing
    probe.recenter(ins, **good)
    assert not ins.tabletop_off_axis_withdrawing and not probe.returning
    assert probe.spent == .002 and not probe.confirmed and not probe.extended


def test_r199_tabletop_station_payout_preserves_material_and_wrap():
    assert routing._tabletop_span_station(.5625, .515) == .5625
    assert routing._tabletop_span_station(.45, .455) == .455
    measured = np.array([[.48, .062, .58], [.48, .40, .58]])
    peg = SimpleNamespace(center_m=np.array([.45, .175, .56]))
    waypoint = np.array([.48,.175,.58])
    params = dict(span_m=.346, waypoint=waypoint, peg=peg, supported=True, left_load_n=6.,
                  slip_m=.002, intact=True)
    step = routing._tabletop_payout(measured, **params)
    assert 0 < np.linalg.norm(step) <= .000700001 and step[1] > 0
    assert routing._routing_path_length(measured + np.stack((step, np.zeros(3))), waypoint) < .338
    for key, val in [('slip_m',.007),('intact',False),('left_load_n',3.),('supported',False),
                     ('span_m',.45),('peg',SimpleNamespace(center_m=[.45,.140,.56]))]:
        assert routing._tabletop_payout(measured, **(params|{key:val})) is None


def test_r199_coaxial_is_secondary_to_tip_and_exclusive():
    axis = np.array([0.,1.,0.])
    tip = np.array([.0029,-.01,0.])
    delta = np.array([-.0002,.00015,0.])
    for x in (.013,.029,.030):
        assert not routing._tabletop_coaxial_step(tip,delta,axis,np.array([x,0,0]),.003).any()
    for x in (.043,-.044):
        step = routing._tabletop_coaxial_step(tip,delta,axis,np.array([x,0,0]),.003)
        assert np.linalg.norm(step) <= .000500001 and step[1] == 0.
        assert abs((tip+delta+step)[0]) <= abs((tip+delta)[0])+1.e-10
        assert step[0] < 0 if x>0 else not step.any()


def test_r199_light_graze_stalled_radial_only():
    s = routing._TabletopBoreFaceSearch()
    tip, axis = np.array([.002,-.010,0.]), np.eye(3)[1]
    for _ in range(24):
        assert s.step(np.zeros(3),np.eye(3),tip_axial=tip[1],rim_n=.09,supported=True) is None
    step = s.graze_relief(tip,axis,.09,supported=True)
    assert step[0] < 0 and step[1] == 0. and np.linalg.norm(step) <= .0005
    assert s.phase is None
    for force in (.079,.15):
        assert s.graze_relief(tip,axis,force,supported=True) is None
    assert s.graze_relief(tip,axis,.09,supported=False) is None


def test_r199_unload_tiers_hold_wrists_and_independently_certify():
    tiers = routing._rgb_unload_tiers(np.ones(24), (4.02,.31))
    assert len(tiers) >= 3
    for action in tiers:
        assert np.all(action[6:12]<=0.) and action[7]<0
        assert not action[:6].any() and not action[12:].any()
    assert any(t[8]==0 and abs(t[7]) < abs(tiers[0][7]) for t in tiers)
    log = []
    def reject(cmd):
        return cmd*0., 'left_native_fixture_sdf' if cmd[8] else 'native_bore_sweep'
    out, reason = routing._try_unload_tiers(tiers,reject,log)
    assert reason and not out.any() and len(log)==len(tiers)
    assert {t['reason'] for t in log} == {'left_native_fixture_sdf','native_bore_sweep'}


def test_r199_replay_six_staged_lanes():
    import json
    from pathlib import Path
    root = Path('runs/routing-p5-learning/agy-r80/stage-d-r198/stage-d')
    axis = np.eye(3)[1]
    found = set()
    for case, lanes in [('orange-00',(0,2,3,5)),('black-00',(1,3))]:
        path = root/case/'run/native/stereo_control_windows.jsonl'
        if not path.is_file():
            pytest.skip('requires R198 stereo control windows')
        probe = routing._TabletopMouthProbe(continuous=True,spent=.001)
        ins = SimpleNamespace(tabletop_off_axis_withdrawing=True)
        search = routing._TabletopBoreFaceSearch()
        with path.open() as stream:
            for row in map(json.loads,stream):
                j,t = row['lane'],row['window']
                if j not in lanes or row['stage']!='thread_send' or not row.get('send_staged'):
                    continue
                p = row.get('tabletop_mouth_probe')
                if not p or row.get('route1_bore_tip_radial_m') is None:
                    continue
                ident = case[0]+str(j)
                grip = np.array(p['grip_radial_xyz_m'])
                rim = row['route1_rim_n']
                ax,rad = row['route1_bore_tip_axial_m'], row['route1_bore_tip_radial_m']
                supported = routing._rgb_route1_send_supported(row['right_pinch_load_n'],tabletop=True)
                certified = row['causal_send_sweep_certified']
                if ident == 'o3' and 2143<=t<=2177:
                    probe.returning = p['returning']
                    probe.recenter(ins,axial=ax,radial=rad,clearance=.003,
                        grip_radial=np.linalg.norm(grip),rim=rim,supported=supported,
                        certified=certified,fault=False)
                    if t>=2146:
                        assert not ins.tabletop_off_axis_withdrawing and not probe.returning
                        assert probe.spent == .001
                        found.add(ident)
                elif ident in ('o0','o2','b1') and supported and certified and np.linalg.norm(grip)>.032:
                    # Reconstruct the optical radial vector relative to the archived registration.
                    tip = np.array(row['control_tip_m']) - [.514621,.478,.575]
                    tip -= np.array(row['registered_fixture_position_errors_mm']['bore_0'])*.001
                    step = routing._tabletop_coaxial_step(tip,np.zeros(3),axis,grip,.003)
                    if np.linalg.norm(step)>0.:
                        assert np.linalg.norm((tip+step)[[0,2]]) <= np.linalg.norm(tip[[0,2]])+1.e-10
                        found.add(ident)
                elif ident == 'o5' and t<2581 and supported and certified:
                    trace = row['route1_axial_trace']
                    if trace['entry']>.4 and trace['span_limit']<=.01:
                        # Replay the real support gates against a taut fixture at measured station separation.
                        pockets = np.asarray(row['tabletop_prestage']['measured_pockets_m']).copy()
                        pockets[1,1] += .045
                        step = routing._tabletop_payout(pockets, span_m=.34379,waypoint=None,
                            peg=SimpleNamespace(center_m=[.414621,.175,.578]), supported=supported,
                            left_load_n=row['left_total_load_n'],slip_m=.003,
                            intact=row['left_push_right_guide_candidate_gates']['peg_intact'])
                        if step is not None:
                            assert 0. < np.linalg.norm(step) <= .000700001
                            found.add(ident)
                elif ident == 'b3' and 2150<=t<=2230:
                    search.step(axis*row['route1_right_fk_axial_m'],np.eye(3),
                                tip_axial=ax,rim_n=rim,supported=supported)
                    result = search.graze_relief(np.array([rad,ax,0.]),axis,rim,supported=supported)
                    if result is not None:
                        assert result[1]==0. and .08<=rim<.15
                        found.add(ident)
    assert found == {'o0','o2','o3','o5','b1','b3'}


@pytest.mark.parametrize("block", [None,"left","right","peg"])
def test_r199_measured_payout_independent_of_probe_budget_and_peg_load(block):
    from functools import partial
    ctrl = _early_ei_expert()
    ctrl.stage = 'thread_send'
    ctrl.start_mode = 'tabletop'
    ctrl.rgb_route1 = True
    ctrl.completed_pegs = ['peg_0']
    ctrl.control_peg_compliance = {'peg_0': {'passed':True}}
    ctrl.rgb_peg_negative_evidence = {}
    peg = SimpleNamespace(slot='peg_0',center_m=[0.,.175,.56],half_length_m=.06,
                          radius_m=.01,pass_side='above')
    ctrl.ledger = SimpleNamespace(left_station_m=.5625,right_station_m=.90629,current_left_anchor_slip_m=.002)
    ctrl.cmd_rot = np.stack((np.eye(3),np.eye(3)))
    measured = np.array([[0.,.062,.58],[0.,.4,.58]])
    ctrl.cmd_pos = measured.copy()
    ctrl.cmd_pos[1,1] += .0006
    pads = {k:dict(base_pos=pos,base_rot=np.eye(3)) for k,pos in zip(('left','right'), measured)}
    wire = np.linspace(*measured, 37)
    trace = {}
    # No peg force key. The final left translation is checked separately even at zero right room.
    ctrl._limit_material_span(pads,np.zeros((2,3)),wire,peg=peg,
        contacts={'left_total_n':6.,'left_palm_n':1.,'left_loaded_digits':3},
        airborne_guard=True,tabletop_send_axis=np.eye(3)[1],allow_right_retreat=False,
        payout_ready=True,axial_trace=trace)
    assert trace['material_span']==pytest.approx(343.79)
    assert ctrl.rgb_payout_step is not None
    np.testing.assert_allclose(ctrl.cmd_pos,measured)
    if block=='peg':
        wire[:,2]=.5
    calls=[]
    def guard(side, action, predicted, **kwargs):
        calls.append(side)
        if side=='right':
            assert kwargs['penetration_limit_m']==routing.STRICT_BORE_LIMIT_M
        else:
            assert kwargs['_skip_shared_wire']  # same prediction already swept by the right guard
        return 'native_bore_sweep' if side==block else None
    shield=partial(routing._rgb_route1_shield,nodes=wire,velocity=None,wrists=measured,
        stations=(.5625,.90629),rest_s=np.linspace(.5625,.90629,37),wrist_rate=.15,
        angles=np.zeros((2,3)),anchor_rot=ctrl.cmd_rot)
    out,reason=routing._certify_tabletop_payout(ctrl.rgb_payout_step, np.ones(24),.15*routing.DT_CTRL,
        peg,ctrl.wire_radius_m,shield,[partial(guard,'right'),partial(guard,'left')])
    if block:
        assert not out.any() and reason
    else:
        assert calls==['right','left'] and reason is None
        assert not out[15:].any() and not out[:12].any()
        assert 0. < out[13]*.15*routing.DT_CTRL <= .000700001


def test_r199_withdrawal_reacquires_occluded_mode_without_claiming_crossing():
    axis = np.eye(3)[1]
    ins = SimpleNamespace(tabletop_off_axis_withdrawing=True)
    probe = routing._TabletopMouthProbe(start=-.071,spent=.0017)
    for j in range(12):
        grip = np.array([.025,-.073-j*.00010,0.])
        tip = np.array([.001,-.001,0.])
        checks = dict(supported=True,certified=True,rim=.01,fault=False)
        corrected = probe.update(tip,grip,axis,.076,.003,stereo=None,**checks)
        probe.recenter(ins,axial=corrected[1],radial=.001,clearance=.003,grip_radial=.025,**checks)
        checks['fault']=ins.tabletop_off_axis_withdrawing
        probe.advance_mode(corrected[1],.001,.003,.025,**checks)
    assert probe.occluded_advance and probe.spent==.0017 and not probe.confirmed
    assert not probe.returning and 0. < probe.axial_limit() <= .00025


def _r200_trace(color, lane):
    import json
    from pathlib import Path
    native = Path('runs/routing-p5-learning/agy-r80/stage-d-r199/stage-d')/f'{color}-00/run/native'
    if not (native/'stereo_control_windows.jsonl').exists():
        pytest.skip('requires archived R199 stereo windows')
    with (native/'stereo_control_windows.jsonl').open() as stream:
        return [w for w in map(json.loads, stream)
                if w['lane']==lane and w['stage']=='thread_send' and w.get('send_staged')]


@pytest.mark.parametrize('color,lane,first,expected',[
    ('black',0,1778,(731,729,51)), ('orange',3,2112,(821,819,0))])
@pytest.mark.parametrize('mask_only',[True,False])
def test_r200_native_binocular_crops_reject_rim_and_missing_windows(color,lane,first,expected,mask_only):
    import base64
    import json
    import zlib
    from pathlib import Path
    rows = _r200_trace(color,lane)
    native = Path('runs/routing-p5-learning/agy-r80/stage-d-r199/stage-d')/f'{color}-00/run/native'
    calib = json.loads((native/'result.json').read_text())['acquisition']['perception']['calibration']
    projection = np.stack([np.asarray(calib['K_'+side]) @ np.linalg.inv(
        calib['T_world_'+side])[:3] for side in ('left','right')])
    with (native/'stereo_frames.jsonl').open() as src:
        bore = next(w['observation']['bores'][0] for w in map(json.loads,src)
                    if w['env']==lane and w['window']==first)
    axis = np.asarray(bore['axis_xyz'])
    face = np.asarray(bore['center_m']) + .002*axis
    roi = routing._TabletopExitROI()
    captured = old_pairs = baseline_hits = replay_hits = 0
    for w in rows:
        old = w.get('tabletop_exit_roi') or {}
        eyes = old.get('diagnostic',{}).get('eyes',[])
        diag, depth = {}, None
        if len(eyes)==2:
            captured += 1
            p = projection.copy()
            crop = np.zeros((5,2,64,80),np.uint8)
            for i,eye in enumerate(eyes):
                x,y,r,b = eye['box']
                pixel = zlib.decompress(base64.b64decode(eye['rgb_prob_background_chw_u8_zlib']))
                crop[:,i,:b-y,:r-x] = np.frombuffer(pixel,np.uint8).reshape(5,b-y,r-x)
                p[i,:2] -= np.array([x,y])[:,None]*p[i,2]
            depth = routing._rgb_exit_roi_depth(face,axis,p,crop[3],crop[1],crop[4],
                diagnostic=diag,dark_wire=None if mask_only else color=='black',
                rgb=None if mask_only else crop[:3].transpose(1,0,2,3),ring_radius_m=.008)
            assert diag['reason'] not in ('missing_input','invalid_rays')
            assert all(e['reason']!='out_of_view' for e in diag['eyes'])
            old_pairs += old['diagnostic']['reason']=='paired'
        roi.observe(w['window'],depth,diag)
        if (w.get('score_true_exposed_past_exit_mm') or 0.)>0:
            baseline_hits += old.get('confirmed_m') is not None
            replay_hits += roi.confirmed_m is not None
        else:
            assert roi.confirmed_m is None
    assert (len(rows),captured,old_pairs)==expected
    assert replay_hits >= baseline_hits


def test_r200_color_ridge_and_reach_veto():
    p = np.array([[[1000.,0.,55.,-1000.*b],[0.,1000.,32.,0.],[0.,0.,1.,0.]]
                  for b in (0., .1)])
    p[1,0,2] = 145.
    face,axis = np.array([0.,0.,1.]),np.eye(3)[1]
    def run(rgb,black,n=10,mono=False,width=3):
        bg = np.full((2,120,112),110,np.uint8)
        pixels = np.repeat(bg[:,None],3,axis=1)
        maps = np.zeros_like(bg)
        for i,x in enumerate([55,45]):
            if mono and i: continue
            pixels[i,:,33:33+n,x-width:x+width+1] = np.asarray(rgb)[:,None,None]
            maps[i,33:33+n,x-width:x+width+1] = 240
        return routing._rgb_exit_roi_depth(face,axis,p,maps,pixels[:,1],bg,
            rgb=pixels,dark_wire=black,ring_radius_m=.008)
    for black,color in [(True,[45]*3),(False,[234,150,50])]:
        for n in (6,10,30):
            assert abs(run(color,black,n)-.001*n)<.002
        for n in (0,2): assert run(color,black,n) is None
        assert run(color,black,mono=True) is None
        assert run(color,black,width=12) is None
        assert run([167]*3,black) is None
        assert run([50]*3,black,width=15) is None
    assert run([40]*3,False) is None
    roi = routing._TabletopExitROI()
    for t in range(3): roi.observe(t,.006,dict(endpoint_offset_m=[0.,.006,0.]))
    assert roi.confirmed_m
    roi.check_reach(np.array([0.,-.110,0.]),.100)
    assert roi.contradicted and not roi.samples
    ins = routing.ContinuousBoreInsertion()
    ins.throat_entered = ins.in_throat = True
    guide = routing._RgbGuidePush()
    guide.exit_confirmed = True
    obj = SimpleNamespace(rgb_exit_roi=roi,rgb_bore_insertion=ins,rgb_left_guide=guide,
                          rgb_mouth_probe=routing._TabletopMouthProbe(spent=.021))
    routing._rgb_revoke_exit(obj)
    assert not ins.throat_entered and not guide.exit_confirmed and obj.rgb_mouth_probe.spent==.021


def test_r200_o4_station_jumps_and_o3_load_pause():
    rows = _r200_trace('orange',4)
    assert any((w.get('route1_axial_trace') or {}).get('control_slip',0)>69 for w in rows)
    # Replay only the observed nearest-station innovations. No score-side slip inputs.
    ledger = routing.RoutingAnchorLedger(0)
    original = rows[0]['route1_axial_trace']['control_slip']*.001
    for w in rows:
        raw = (w.get('route1_axial_trace') or {}).get('control_slip')
        if raw is not None:
            observed = ledger.continuous_station(.455+raw*.001,.455+original)
            assert abs(observed-.455-original)<.008
    assert ledger.station_ambiguous
    assert routing._rgb_seat_station(.91531,.99918,1.) == .91531
    assert routing._rgb_seat_station(.91531,.92753,1.) == .91531
    assert routing._rgb_seat_station(.91531,.91231,1.) == .91231
    guard = routing._TabletopAnchorHold()
    marks = {}
    for w in _r200_trace('orange',3):
        marks[w['window']] = guard.update(w['left_total_load_n'], w['left_palm_load_n'],
                                          w['left_loaded_digits'])
    assert not marks[1849] and marks[1957] and marks[2408]
    for _ in range(5): assert guard.update(6.,2.,3)
    assert not guard.update(6.,2.,3)


def test_r200_b3_unload_exit_and_no_third_blind_retreat():
    probe = routing._TabletopMouthProbe(spent=.018)
    ins, bfs = routing.ContinuousBoreInsertion(), routing._TabletopBoreFaceSearch()
    for w in _r200_trace('black',3):
        if not 1964 <= w['window'] <= 2453: continue
        probe.last_axial = w['route1_right_fk_axial_m']
        probe.track_retreat(ins,bfs,w['route1_rim_n'],safe=True)
        if probe.loop_hold: break
        if w['route1_applied_right_axial_m']<-.0001:
            probe.note_retreat(probe.last_axial)
        if w['window']==2120: assert probe.unloaded
    assert probe.loop_hold and probe.failed_cycles==2
    assert probe.retry().spent==.018
    axis = np.eye(3)[1]
    assert probe.relief_step(.56,axis,np.zeros(3),engaged=True,supported=True) @ axis < 0


def test_r200_certified_backoff_or_full_hold():
    axis = np.eye(3)[1]
    for reason in ('native_bore_sweep','native_fixture_sdf',None):
        seen = []
        def guard(candidate,predicted,**kw):
            seen.append(kw)
            return reason if len(seen)==1 else None
        def shield(cmd,guard):
            return cmd, guard(cmd,np.zeros((3,3)))
        step,failed = routing._rgb_sweep_backoff(np.ones(24),axis,.002,shield,[guard,guard])
        assert seen[0]['penetration_limit_m']==routing.STRICT_BORE_LIMIT_M
        assert not seen[0].get('_skip_shared_wire',False)
        assert failed==reason
        if reason: assert not np.any(step)
        else:
            assert len(seen)==2 and np.count_nonzero(step)==1
            assert -.0002 <= step[15:18] @ axis*.002 < 0


def test_r200_continuous_slip_and_at_most_one_reprobe():
    ledger = routing.RoutingAnchorLedger(0)
    for d in np.arange(0., .012, .0005):
        assert ledger.continuous_station(.42+d,.42) == .42+d and not ledger.station_ambiguous
    p = routing._TabletopMouthProbe(loop_hold=True, failed_cycles=2, spent=.022)
    axis, tip = np.eye(3)[1],np.array([.003,-.005,0.])
    assert not p.loop_action(tip,axis,clear=False).any()
    trial = p.loop_action(tip,axis,clear=True)
    assert trial @ axis==0. and 0 < np.linalg.norm(trial) <= .00035
    assert not p.loop_action(tip,axis,clear=True).any()
    assert p.retry().reprobe_used and p.retry().spent==.022


def test_r201_fk_relative_beam_rejection_and_static_guard():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    track = TabletopTipTrack()
    axis = np.eye(3)[1]
    frame = dict(right_fk=np.zeros(3), right_rotation=np.eye(3), exit_axis=axis)
    wire = _r196_segment(.08)
    for tick in range(12):
        diag = {}
        bad = np.array([.063, .093, .04]) if tick == 6 else .08*axis
        nodes, source = track.step(tick, frame, wire, np.linspace(np.zeros(3), bad, 9), .08, diag)
        assert source == 'bounded_beam' and not diag['trusted']
        if tick == 6:
            assert diag['beam_rejection'] == 'position'
            assert diag['bounded_length_m'] == pytest.approx(.088)
        np.testing.assert_allclose(nodes[-1], .08*axis)
    for tick in range(12, 18):
        frame['right_fk'] = root = (tick-11)*.00045*axis
        nodes, _ = track.step(tick,frame,wire,np.linspace(root,root+.08*axis,9),.08,diag)
        assert not diag['trusted']  # World-fixed clutter.
    for tick in range(18, 30):
        frame['right_fk'] = root = (tick-11)*.00045*axis
        nodes, _ = track.step(tick,frame,_r196_segment(.08+root[1]),np.linspace(root,root+.08*axis,9),.08,diag)
    assert diag['trusted'] and diag['source']=='stereo_fragment'


def test_r201_distal_only_rejects_wrong_strand_breaks_and_impossible_chord():
    from dh116.physics.routing_cantilever import _tabletop_distal_candidates
    def choices(w):
        return list(_tabletop_distal_candidates(w, np.zeros(3), np.eye(3)[1], .08))
    assert choices(_r196_segment(.080))
    assert not choices(_r196_segment(-.02))
    assert not choices(_r196_segment(.16))
    wire = _r196_segment(.08)
    wire.segment_ids = np.arange(7)
    assert not choices(wire)
    wire = _r196_segment(.08)
    wire.points_m[1:4, 1] = [.030, .04, .03]
    assert not choices(wire)


def test_r201_local_black_distal_requires_bilateral_same_frame_support():
    from dh116.physics.routing_cantilever import tabletop_local_landmark
    cam = np.array([[500., 0., 64., 0.], [0., 500., 64., 0.], [0., 0., 1., 0.]])
    stereo = np.stack([cam, cam.copy()])
    stereo[1,0,3] = -25.
    grip, axis = np.array([0., 0., 1.]), np.eye(3)[1]
    crops = []
    for x in (64, 39):
        rgb = np.full((3,128,128),100,np.uint8)
        prob = np.zeros((128,128),np.uint8)
        landmark = np.zeros_like(prob)
        prob[90:105,x] = 180
        landmark[104,x] = 210
        rgb[:,90:105,x] = 50
        crops.append((rgb,prob,landmark,np.full_like(prob,100),np.zeros(2)))
    frame = dict(distal_crops=crops, projection=stereo, dark_wire=True)
    np.testing.assert_allclose(tabletop_local_landmark(frame, grip, axis, .08), grip+.08*axis, atol=1.e-8)
    crops[1][0][:] = 150
    np.testing.assert_allclose(tabletop_local_landmark(frame,grip,axis,.08),grip+.08*axis,atol=1.e-8)
    crops[1][1][:] = 0
    assert tabletop_local_landmark(frame, grip, axis, .08) is None
    crops[1][1][90:105,39] = 180
    crops[1][0][:] = 50
    crops[1][2][:] = 0
    assert tabletop_local_landmark(frame, grip, axis, .08) is None


def test_r201_low_confidence_blocks_normal_and_search_without_refund():
    probe = routing._TabletopMouthProbe(start=-.08, spent=.018, extended=True)
    axis = np.eye(3)[1]
    for i in range(10):
        probe.update(.001*axis,-.080*axis,axis,.08,.003,supported=True,rim=.01,certified=True,
                     fault=False,stereo=None,trusted=False,unified=True)
        probe.advance_mode(.001,0.,.003,.01,supported=True,certified=True,rim=.01,fault=False)
        assert probe.blocked and not probe.occluded_advance and probe.axial_limit()==0.
        probe.charge(-.001)
    assert probe.spent == pytest.approx(.018)
    action = np.ones(24)
    hold = routing._tabletop_blocked_command(action, axis, .005, False)
    assert np.all(hold[18:]==0) and hold[16]==0 and np.linalg.norm(hold[15:18])*.005<=.00035001
    action[16] = -.09
    assert routing._tabletop_blocked_command(action,axis,.005,True)[16]==-.09
    request = routing._tabletop_tracking_hold(np.ones(3),axis,axis,True,False)
    assert np.linalg.norm(request)<=.00035001 and request @ axis==0.


def test_r201_entry_controller_gets_same_tip_as_axis_guard():
    ctrl = routing.ContinuousBoreInsertion()
    ctrl.filtered_tip_offset = np.array([.026, -.010, .012])
    tip = np.array([-.002, -.009, 0.])
    result = routing._rgb_tabletop_bore_entry_step(
        ctrl, tip, axis=np.eye(3)[1], rim_n=.01, clearance_m=.003, tip_verified=False,
        sweep_certified=True, unified_tip=True)
    np.testing.assert_allclose(ctrl.filtered_tip_offset,tip)
    assert result[0] > 0. and ctrl.tip_radial_error_m == pytest.approx(.002)


def test_r201_tabletop_history_restored_on_beam_jump(monkeypatch):
    from dh116.physics.routing_perception import BandedRoutingWire, RoutingWireBelief
    tracker = routing._TabletopBandedRoutingWire(1., 81, np.zeros(3))
    tracker.grasps = {'left':43, 'right':74}
    axis = np.eye(3)[1]
    def update(self, wire, *, tick, send_frame, **kwargs):
        self.tip_gate = 'bilateral_cantilever'
        self.cantilever_angles = np.asarray([.17, .31, .115] if tick == 4 else [0.,0.,.08])
        root = send_frame['right_fk']
        offset = np.array([.062, .080, .035]) if tick == 4 else axis*.08
        pos = np.vstack([np.zeros((74,3)),np.linspace(root,root+offset,7)])
        self.state = RoutingWireBelief(tick,pos,np.zeros_like(pos),np.zeros(81),np.ones(81,bool),False,0)
        return self.state
    monkeypatch.setattr(BandedRoutingWire,'update',update)
    for tick in range(1,5):
        grip = axis*(-.088+.0005*tick)
        frame = dict(tabletop_bore_handover=True, physics_cantilever=True, tabletop_distal_stereo=True,
                     right_fk=grip, right_rotation=np.eye(3), exit_axis=axis, bore_center=np.zeros(3),
                     bore_half_thickness_m=.006, bore_radial_clearance_m=.003, tabletop_mouth_sweep_certified=True,
                     verified_overhang_m=.08, anchor_epoch=0, tabletop_tracking_tick=tick)
        wire = _r196_segment(grip[1]+.08)
        wire.tip_valid, wire.tip_m, wire.tip_confidence = True, grip+.08*axis, .91
        fit = tracker.update(wire if tick<4 else None, tick=tick, grasps={'right':grip}, send_frame=frame)
        np.testing.assert_allclose(fit.tip_m,grip+.08*axis)
        assert not fit.tip_accepted and not fit.observed_mask[-1]
    assert tracker.tip_gate == 'bore_mouth_fk_hold'
    np.testing.assert_allclose(tracker.cantilever_angles,[0.,0.,.08])


def test_r202_reference_age_independent_pending_and_contact_reset():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    tr = TabletopTipTrack()
    axis = np.eye(3)[1]
    frame = dict(right_rotation=np.eye(3), exit_axis=axis)
    def step(tick, center, wire, dx=0.):
        frame['right_fk'] = g = axis*center
        diag = {}
        nodes, _ = tr.step(tick, frame, wire, np.linspace(g, g+axis*.08+[dx, 0., 0.], 8), .08, diag)
        return nodes[-1], diag
    for k in range(6):
        pos, a = step(k, k*.0005, _r196_segment(.08+k*.0005), dx=.003)
    assert a['trusted']
    last = tr.last_optical
    for k in range(6, 33):
        pos, a = step(k, .0025, None, dx=.003)
        if k-last > 8:
            assert not a['trusted']
        assert a['reference_live'] == (k-last <= 24)
        assert tr.last_optical == last
    np.testing.assert_allclose(pos, [.003, .0825, 0.], atol=1.e-9)
    tr.interrupt()
    new, a = step(41, .0025, None, dx=.045)
    assert a['reset'] and not a['trusted'] and np.linalg.norm(new-pos) <= .002501
    assert a['reset_innovation_mm'] > 30.
    tr = TabletopTipTrack()
    for k in range(20):
        wire = _r196_segment(.08+k*.0005)
        wire.points_m[:,0] += .021
        pos, a = step(k, k*.0005, wire)
        assert not a['trusted'] and abs(pos[0]) < 1.e-9
    assert a['pending'] is not None


def test_r202_distal_arc_and_preposition_history():
    from dh116.physics.routing_cantilever import TabletopTipTrack, _tabletop_chord_floor
    tr = TabletopTipTrack()
    axis = np.eye(3)[1]
    span = .0856
    curved = np.array([[0.,0.,0.],[0.,.035,-.009],[0.,.07,0.]])
    assert .70*span <= _tabletop_chord_floor(span, curved) < _tabletop_chord_floor(span, None) <= .070
    for k in range(20):
        grip = axis*k*.00005
        frame = dict(right_rotation=np.eye(3), right_fk=grip, exit_axis=axis, tabletop_staged=k>=10)
        diag = {}
        beam = np.linspace(grip, grip+.078*axis, 10)
        tr.step(k, frame, _r196_segment(.073+grip[1]), beam, span, diag)
        if k < 10:
            assert not diag['trusted']
    assert diag['trusted'] and diag['source']=='stereo_fragment'


def test_r202_pre_stage_guard_both_hands_and_material():
    axis = np.eye(3)[1]
    pockets = np.array([-axis*.2,axis*.2])
    peg = SimpleNamespace(slot='peg_0',center_m=(0.,0.,-.02),radius_m=.01,half_length_m=.04,pass_side='above')
    kwargs = dict(peg=peg, radius=.005, pockets=pockets, span=.41, scale=.005, wrists=pockets,
                  angles=np.zeros((2,3)),anchor_rot=np.stack([np.eye(3)]*2))
    nodes = np.linspace(*pockets,21)
    geom = routing._prestage_span_check
    action = np.zeros(24)
    assert geom(action,nodes,**kwargs) is None
    assert geom(action,nodes,**dict(kwargs,span=.39)) == 'prestage_material_span'
    assert geom(action,nodes-[0.,0.,.04],**kwargs) == 'prestage_peg_retention'
    retract = action.copy()
    retract[16] = -.10
    excess = dict(kwargs,span=.39,original_crossing=np.zeros(3))
    assert geom(retract,nodes,**excess) is None
    assert geom(-retract,nodes,**excess)=='prestage_material_span'
    assert geom(retract,nodes-[0.,0.,.04],**excess)=='prestage_peg_retention'
    calls = []
    def shield(command, guard):
        return command, guard(command, nodes)
    def right(command, predicted, **kw):
        assert kw['penetration_limit_m'] <= .00015
        calls.append('right')
    def left(command, predicted, **kw):
        calls.append('left')
        return 'native_fixture_sdf' if np.linalg.norm(command[15:18]) == 0 else None
    diag = {}
    args = (action, shield, (right,left), [0.,-.001,0.], .005)
    cmd, reason = routing._prestage_left_escape(*args,lambda c,p:geom(c,p,**kwargs),True,diag)
    assert reason is None and diag['mode']=='separate'
    assert cmd[13]*.005 == pytest.approx(-.0006) and calls == ['right','left']*3
    for ready in (True, False):
        cmd, reason = routing._prestage_left_escape(*args,lambda c,p:'prestage_peg_retention',ready,{})
        assert reason and not cmd.any()
    args = (action, shield, (lambda *a,**kw:'native_bore_sweep',left), [0.,-1.,0.], .005)
    cmd, reason = routing._prestage_left_escape(*args, lambda c,p:None,True,{})
    assert reason and not cmd.any()
    support = routing._PrestageSupport()
    for _ in range(3):
        good = support.observe(8.,1.,2,.001,False)
    assert good and not support.observe(5.,1.,2,.001,False)
    for _ in range(3):
        support.observe(8.,1.,2,.001,False)
    assert not support.observe(8.,1.,2,.002,False)


def test_r202_local_search_requires_overload_and_seated_thumb():
    rec = routing._TabletopLiftRecovery()
    q = np.array([.281,.312,.75,1.,1.,1.])
    rec.command(q,q,[.30, 9.])
    m = np.array([.333,.312,.75,1.,1.,1.])
    rec.command(m,m-[0.,.01,0.,0.,0.,0.],[0.,1.2])
    assert rec.local_center is None
    q = rec.command(m,m,[0.,1.2])
    assert q[0] < m[0] and rec.local_center == .281
    for _ in range(40):
        q = rec.command(q,q,[0.,1.2])
    assert .263 <= q[0] <= .299 and q[1] <= .312
    for i in range(6):
        q = rec.command(q,q,[.25,1.1])
        assert rec.active == (i<5)
    assert rec.local_center is None
    rec = routing._TabletopLiftRecovery()
    rec.command(m,m,[.4, 1.5])
    rec.command(m,m,[0., 1.5])
    assert rec.local_center is None


@pytest.mark.parametrize('year, lanes, expected', [(199,(1,5),(606,943)), (201,(0,5),(915,811))])
def test_r202_pre_stage_archive_candidates_fail_closed(year, lanes, expected):
    from pathlib import Path
    import json
    root = Path(f'runs/routing-p5-learning/agy-r80/stage-d-r{year}/stage-d/orange-00/run/native')
    if not root.is_dir():
        pytest.skip('requires archived pre-stage contacts')
    counts = dict.fromkeys(lanes,0)
    links = set()
    for w in map(json.loads, (root/'stereo_control_windows.jsonl').open()):
        if (w['lane'] not in lanes or w['stage']!='thread_send' or w.get('send_staged')
                or w.get('route1_shield_rejection')!='left_native_fixture_sdf'):
            continue
        counts[w['lane']] += 1
        blocker = w['route1_fixture_blocker']
        links.add(blocker['link'])
        normal = np.array(blocker['normal_xyz'])
        unit = normal/np.linalg.norm(normal)
        # Replay recorded normals through both guard calls. This does not predict
        # counterfactual native SDF distances for poses missing from the archive.
        def shield(cmd,guard):
            return cmd, guard(cmd, None)
        def left(cmd, pred, **kw):
            if cmd[15:18] @ unit < .0002/.005:
                return 'native_fixture_sdf'
        guards = (lambda *a, **kw:None, left)
        for seat_ok in (True, False):
            result, veto = routing._prestage_left_escape(
                np.zeros(24),shield,guards,normal,.005,
                lambda cmd,pred:None if seat_ok else 'prestage_peg_retention',True,{})
            if seat_ok:
                np.testing.assert_allclose(.005*result[12:15], .00060*unit)
            else:
                assert veto and not result.any()
    assert tuple(counts.values()) == expected and 'left.base_link' in links
    if year==201:
        assert 'left.finger51_link' in links


def test_r202_ambiguity_excludes_bore_annulus_without_masking_center():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    axis = np.eye(3)[1]
    for radius in (0.,.008):
        tr = TabletopTipTrack()
        for tick in range(5):
            g = axis*(tick*.00045-.081)
            frame = dict(right_fk=g,right_rotation=np.eye(3),exit_axis=axis,
                         bore_center=np.array([radius,0.,0.]),bore_half_thickness_m=.002,
                         bore_radial_clearance_m=.003)
            d = {}
            tr.step(tick,frame,_r196_segment(g[1]+.080),np.linspace(g,g+.08*axis,10),.080,d)
        assert d['trusted'] == (radius==0.)
        assert bool(d['rejections'].get('rim_ambiguity')) == (radius>0.)


def test_r202_local_candidate_needs_nonstationary_fk_and_both_eyes(monkeypatch):
    from dh116.physics import routing_cantilever as c
    tr = c.TabletopTipTrack()
    monkeypatch.setattr(c,'tabletop_local_landmark',lambda frame, grip, axis, span, **kw: grip+.078*axis)
    for tick in range(35):
        g = np.eye(3)[1]*max(0,tick-26)*.00025
        frame = dict(right_fk=g,right_rotation=np.eye(3),exit_axis=np.eye(3)[1],tabletop_staged=True)
        a = {}
        tr.step(tick,frame,None,np.linspace(g,g+.08*np.eye(3)[1],8),.08,a)
        if tick<27:
            assert not a['trusted']
    assert a['trusted'] and a['source']=='local_stereo'
    tr.interrupt()
    assert tr.trusted_ref is None and not tr.optical_live(35)


def test_r202_native_prestage_does_not_overwrite_physics_state():
    from functools import partial
    import ast
    import inspect
    source = ast.parse(inspect.getsource(routing._exercise_routing_native))
    stores = [node for node in ast.walk(source) if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'state' for t in node.targets)]
    assert all(isinstance(node.value, (ast.Call, ast.Name)) for node in stores)
    assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
               and n.func.id == '_tabletop_prestage_command' for n in ast.walk(source))
    axis = np.eye(3)[1]
    peg = SimpleNamespace(center_m=(0.,0.,-.02), half_length_m=.1, radius_m=.01,
                          pass_side='above',slot='peg_0')
    ledger = SimpleNamespace(current_left_anchor_slip_m=.00681, station_ambiguous=False,
                             left_station_m=.5, right_station_m=.92)
    hands = np.stack([-.2*axis,.2*axis])
    seat = dict(peg_reversed=False,peg=dict(passed=True), measured_pockets_m=hands.tolist())
    expert = SimpleNamespace(ledger=ledger, rgb_prestage_support=routing._PrestageSupport(),
                             rgb_tabletop_prestage_audit=seat,completed_pegs=['peg_0'],wire_radius_m=.005,
                             wire_length_m=1.,_rgb_tabletop_effective_left_station=lambda:.5,
                             anchor_rot=np.stack([np.eye(3)]*2))
    current = dict(left_total_n=11.60,left_palm_n=5.51,left_loaded_digits=2)
    diag = {}
    def shield(candidate, *, guard, stations):
        assert stations == (.5,.92)
        return candidate,guard(candidate,np.linspace(*hands,21))
    call = partial(routing._tabletop_prestage_command,expert,current,{'peg_0':peg},np.zeros(24),
                   partial(shield,stations=(None,None)),[lambda *a,**kw:None]*2,
                   {'normal_xyz':[0.,-.001,0.]},send_supported=True,rim_n=0.,wrist_rate=.3,
                   wrists=hands,angles=np.zeros((2,3)),online_record=diag)
    assert call(blocked=True)[1]=='left_native_fixture_sdf'
    ledger.current_left_anchor_slip_m=.003
    for _ in range(3):
        assert call(blocked=False) is None
    assert call(blocked=True)[1] is None
    assert diag['prestage_left_guard']['mode']=='wrist'
    ledger.current_left_anchor_slip_m=.0038
    assert call(blocked=True)[1]=='left_native_fixture_sdf'


def test_r202_non_distal_peaks_cannot_starve_two_view_match():
    from dh116.physics.routing_cantilever import tabletop_local_landmark
    cam = np.array([[500., 0., 64., 0.], [0., 500., 64., 0.], [0., 0., 1., 0.]])
    matrices = np.stack([cam, cam.copy()])
    matrices[1,0,3] = -25.
    crops = []
    for x in (64,39):
        rgb = np.full((3,128,128),100,np.uint8)
        prob = np.zeros((128,128),np.uint8)
        peaks = np.zeros_like(prob)
        prob[90:105,x] = 180
        peaks[104,x] = 175
        rgb[:,90:105,x] = 40
        for u in range(10,101,10):
            rgb[:,40,u],prob[40,u],peaks[40,u] = 40,180,250
        crops.append((rgb,prob,peaks,np.full_like(prob,100),np.zeros(2)))
    diag = {}
    frame = dict(distal_crops=crops,projection=matrices,dark_wire=True)
    pt = tabletop_local_landmark(frame,np.array([0.,0.,1.]),np.eye(3)[1],.08,counts=diag)
    np.testing.assert_allclose(pt, [0.,.08,1.], atol=1.e-8)
    assert diag['left_ray']==diag['right_ray']==10


def _r203_crops(tick, dark=True, static=False):
    from dh116.physics.routing_cantilever import TabletopTipTrack
    axis = np.eye(3)[1]
    c = np.array([[500.,0.,64.,0.],[0.,500.,64.,0.],[0.,0.,1.,0.]])
    stereo = np.stack([c,c.copy()])
    stereo[1,0,3] = -25.
    grip = np.array([0., 0. if static else .002*tick, 1.])
    crops = []
    for x in (64,39):
        y = 104 if static else 104+tick
        rgb = np.full((3,144,144),120,np.uint8)
        mask = np.zeros((144,144),np.uint8)
        tips = np.zeros_like(mask)
        for u, v, width in ((x,y,15),(x+9,y-1,1)):
            mask[v-width:v+1,u] = 190
            rgb[:,v-width:v+1,u] = (40 if dark else np.array([232,112,37])[:,None])
            tips[v,u] = 210 if width>1 else 245
        crops.append((rgb,mask,tips,np.full_like(mask,120),np.zeros(2)))
    return dict(right_fk=grip, right_rotation=np.eye(3), exit_axis=axis, projection=stereo,
                dark_wire=dark, distal_crops=crops, tabletop_staged=True)


@pytest.mark.parametrize('dark', [False, True])
def test_r203_bilateral_fk_override_and_motion_guard(dark):
    from dh116.physics.routing_cantilever import TabletopTipTrack
    for static in (True,False):
        tr = TabletopTipTrack()
        for k in range(16):
            f = _r203_crops(k,dark,static)
            g = f['right_fk']
            true_tip = g+.08*f['exit_axis']
            a = {}
            nodes, source = tr.step(k,f,None,np.linspace(g,true_tip+[.022,0,0],10),.08,a)
            assert a['pairs'] and a['pairs'][0]['strong']
            assert a['output_innovation_mm'] <= 2.50001
            if static or k < 9:
                assert not a['trusted']
            if a['slewing']:
                assert not a['verified_local']
        if not static:
            assert a['trusted'] and a['verified_local'] and a['stereo_innovation_m'] > .018
            np.testing.assert_allclose(nodes[-1],true_tip,atol=1.e-6)
            tr.interrupt()
            a = {}
            tr.step(16,f,None,np.linspace(g,true_tip+[.041,0,0],10),.08,a)
            assert a['reset'] and not a['trusted'] and a['output_innovation_mm'] <= 2.51


def test_r203_reject_inconsistent_rays_and_missing_eye():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    for broken in ('missing','mono','epipolar','moving_grip_fixed_wire'):
        tr = TabletopTipTrack()
        for k in range(10):
            f = _r203_crops(k,static=broken=='moving_grip_fixed_wire')
            rgb,prob,tip,_,_ = f['distal_crops'][1]
            if broken=='missing':
                prob[:] = 0
            elif broken=='mono':
                tip[:] = 0  # remove the right-eye landmark, not just its hue
            elif broken=='epipolar':
                tip[:] = np.roll(tip,7,axis=0)
            else:
                f['right_fk'][1] += k*.001
            g = f['right_fk']
            a = {}
            tr.step(k,f,None,np.linspace(g,g+.08*f['exit_axis'],10),.08,a)
            assert not a['trusted'] and not a['verified_local']


def test_r203_slip_holds_without_cross_contaminating_grasps():
    from types import SimpleNamespace as NS
    track = routing._TabletopBandedRoutingWire.__new__(routing._TabletopBandedRoutingWire)
    ledger = NS(station_ambiguous=True,tracked_station=.50,left_reference_s_m=.50,current_left_anchor_slip_m=.011)
    assert track._tracking_slip(0, ledger, False)==(True,False)
    ledger.station_ambiguous = False
    ledger.tracked_station = .511
    for k in range(1,4):
        assert track._tracking_slip(k, ledger, False)==(True,k>=3)
    assert track._tracking_slip(6, ledger, True)==(True,True)
    ledger.current_left_anchor_slip_m = .003
    assert track._tracking_slip(7, ledger, False)==(False,False)


def test_r203_only_live_verified_pair_supersedes_global_wrong_endpoint():
    from types import SimpleNamespace as NS
    axis = np.eye(3)[1]
    bad = NS(tip_rejection='inlet_grip_mismatch',valid=False)
    for local,trust in ((False,True),(True,False),(True,True)):
        p = routing._TabletopMouthProbe(spent=.019, prior_spent=.019)
        p.update(-.010*axis,-.090*axis,axis,.08,.003,supported=True,rim=0.,certified=True,
                 fault=False,stereo=.15*axis,inlet_wire=bad,mouth=np.zeros(3),
                 trusted=trust,verified_local=local,unified=True)
        assert p.blocked == (not (local and trust))
        assert not p.confirmed and not p.inlet_supported and p.spent==.019


def test_r203_observation_radial_budget_retry_and_independent_sweep(monkeypatch):
    from functools import partial
    axis = np.eye(3)[1]
    p = routing._TabletopMouthProbe()
    obs = p.observation
    trace = dict(grip_centers_m=[[0,-.1,0],[0,.1,0]],material_span=230.,left_station=470.,right_station=700.)
    def shield(action, *, guard, stations):
        assert stations == pytest.approx([.47,.70])
        return action, guard(action,np.zeros((5,3)))
    def check(*args, **kw):
        return None
    def fail(*args, **kw):
        return 'native_bore_sweep'
    monkeypatch.setattr(routing,'check_peg_compliance',lambda *a:dict(passed=True,crossing_xyz_m=np.zeros(3)))
    attempts = []
    for tick in range(50):
        a = dict(tick=tick, local_crop=True, fk_baseline_m=.0007 if tick<5 else 0.)
        step = obs.request(tick,a,axis)
        if tick<5:
            assert step is None
        if step is None:
            continue
        attempts.append(tick)
        run = partial(routing._certify_observation,obs,step,np.ones(24),.002,axis,trace,object(),.002,shield)
        for guards in ((check,fail),(fail,check)):
            cmd, why = run(guards)
            assert 'native_bore_sweep' in why and not np.any(cmd)
        trace['material_span'] = 190.
        assert run((check,check))[1]=='observation_material_span'
        trace['material_span'] = 230.
        cmd, why = run((check,check))
        assert why is None and np.linalg.norm(cmd[15:18])*.002 <= .00035001
        assert obs.spent == pytest.approx(sum(min(.00035,max(0.,.002-.00035*j)) for j in range(len(attempts)-1)))
        obs.execute(tick,cmd,.002,axis)
        assert abs(cmd[15:18] @ axis)<1.e-12 and not np.any(cmd[:15]) and not np.any(cmd[18:])
    assert len(attempts)==6 and obs.attempts==2 and p.retry().observation is obs
    assert obs.spent == pytest.approx(.002)


def test_r203_shadow_does_not_waive_real_slip_or_broad_ci():
    votes = [dict(tick=t, slip_m=t*.001, forces_n=np.zeros((2,3)), trim_stable=False,
                  ei_nm2=.0088,ci_ratio=1.35) for t in (7,15,23)]
    samples = {t:(t*.001,np.zeros((2,3)),[.44,.94]) for t in range(24)}
    decide = routing._tabletop_ei_shadow_decision
    assert decide(votes,samples)=='slip_drift'
    samples[11] = (.030,np.zeros((2,3)),[.44,.94])
    assert decide(votes,samples)=='shadow_jitter'
    for v in votes:
        v['ci_ratio']=1.82
    assert decide(votes,samples)=='broad_profile'
    for v in votes:
        v['slip_m']=None
    assert decide(votes,samples)=='missing_inputs'


def test_r204_station_relock_needs_absolute_registration_and_ordered_branch():
    from dh116.rl.routing_belief import MaterialState
    m = MaterialState()
    m.register(.4375, .85)
    def observe(s, right=.85, **kw):
        return m.observe(s, .002, chord=.38, arc=.41, absolute=.4375, supported=True,
                         right=right, **kw)
    for _ in range(12):
        assert observe(.4375+.07358,.85+.07358) == .4375
        assert 'absolute' in m.reasons
    for i in range(3):
        observe(.438)
        assert m.confidence == 'ambiguous'
    observe(.438)
    assert m.confidence == 'observed'
    observe(.438,path=.457)
    assert m.contradiction and m.lower_span <= .4125 and m.confidence == 'ambiguous'
    nodes = np.array([[0.,0,0],[1.,0,0],[0.,0,0]])
    s, gap, _ = routing.polyline_nearest_station(nodes,np.zeros(3),s_min=.2,s_max=.3,local_only=True)
    assert np.isnan(s) and np.isinf(gap)


def test_r204_shortening_micro_feedback_and_budget():
    from dh116.rl.routing_belief import MaterialState, ExecutionFeedback
    m = MaterialState()
    m.register(.563,.916)
    axis = np.eye(3)[1]
    g = np.array([.1,.15,0])
    step = m.radial(np.array([0.,0.,.001]),axis,g,np.zeros(3))
    assert abs(step@axis)<1.e-10 and np.linalg.norm(step)<=.00035001
    for x in np.linspace(-.016,.016,25):
        leg = g+[x,0.,0.]
        assert np.linalg.norm(leg+step)<np.linalg.norm(leg)
    f = ExecutionFeedback()
    f.commit(0,np.zeros(3),axis)
    assert f.attempts == 0 and f.spent == 0
    f.commit(1,step,axis)
    f.commit(1,step,axis)
    assert f.attempts == 1 and f.spent==pytest.approx(.00035)
    assert m.radial(step,axis,axis,np.zeros(3)) is None


def test_r204_optical_lease_and_disconnect():
    from dh116.physics.routing_cantilever import TabletopTipTrack
    track = TabletopTipTrack()
    for k in range(17):
        f = _r203_crops(min(8,k))
        g = f['right_fk']
        if k > 8:
            f.pop('distal_crops')
        a = {}
        track.step(k,f,None,np.linspace(g,g+[0.,.08,0.],9),.08,a)
        if k >= 8:
            assert bool(a['verified_local']) == (k<=14)
            assert a['optical_age']==k-8
    track.interrupt()
    assert not track.optical_live(17)
    for k in range(10):
        f = _r203_crops(k)
        for rgb,mask,*_ in f['distal_crops']:
            mask[98+k] = 0
        g = f['right_fk']
        a = {}
        track.step(30+k,f,None,np.linspace(g,g+[0.,.08,0.],9),.08,a)
        assert not a['verified_local'] and not a['local_match']


def test_r204_finger_only_ownership_and_stable_verify():
    state = routing._TabletopSendRecovery()
    q = np.array([.315,.312,.82,1.,1.,1.])
    state.reseat(q,q,(.2,1.))
    visited = []
    for k in range(150):
        loads = (0.,4. if k==9 else 2.4 if k<12 else 1.)
        target = state.reseat(q,q,loads)
        visited.append(state.phase)
        if target is not None:
            assert state.exclusive and np.max(abs(target[:3]-q[:3]))<=.003501
            assert target[1]<=.312
            if k==9:
                assert target[2]<q[2]
            q = target
    assert state.attempts==2 and state.phase=='EXHAUSTED'
    assert {'FREEZE','RELIEVE_INDEX','RESEAT_THUMB','VERIFY'} <= set(visited)
    for _ in range(3):
        state.reseat(q,q,(.1,1.))
        assert state.exclusive
    state.reseat(q,q,(.1,1.))
    assert state.phase=='OBSERVE'


def test_r204_far_field_and_straddling_budget():
    from dh116.rl.routing_belief import BoreEvidence
    axis = np.eye(3)[1]
    p = routing._TabletopMouthProbe()
    for k in range(3):
        p.update((-.025+.0003*k)*axis,(-.105+.0003*k)*axis,axis,.08,.003,
                 supported=True, rim=0.,certified=True,fault=False,stereo=None,
                 trusted=True,verified_local=True,unified=True)
        if k:
            assert p.far and BoreEvidence(True,p.upper_m,False,False).tier()=='FAR_APPROACH'
            p.charge(.00030)
            assert p.spent==0.
    p.upper_m = -.0052
    p.charge(.00025)
    assert p.spent==pytest.approx(.00025)
    p.charge(-.00025)
    assert p.retry().spent==pytest.approx(.00025)
    assert BoreEvidence(False,0,False,True).tier()=='OBSERVE'


def test_r204_control_peg_invariance_preserves_scoring():
    rng = np.random.default_rng(195)
    for value in (0.,.2,rng.uniform(1.e6,1.e8)):
        original = dict(left_total_n=2.3,fixture_loads_n={'peg_0':value,'peg_1':1.e6+value,'bore_0':.13})
        view = routing._tabletop_control_contacts(original)
        assert view == dict(left_total_n=2.3,fixture_loads_n={'bore_0':.13})
        assert original['fixture_loads_n']['peg_0']==value


def test_r204_shadow_contrast_and_station_bound():
    from dh116.rl.routing_belief import AppearanceShadow
    import json
    # Native acquisition uses plain json.dump, with NumPy station inputs.
    for slip, rejected in ((.07358, True), (.0002, False)):
        flag = routing._shadow_station_conflict(np.float64(slip), np.array([[0,0,0],[0,.4204,0]]),
                                                np.array([.4375,.850]))
        assert json.loads(json.dumps({'absolute_conflict':flag}))['absolute_conflict'] is rejected
    for color in ([35,35,35],[35,60,227],[40,215,50],[212,212,212]):
        model = AppearanceShadow()
        img = np.full((3,64,64),115,np.uint8)
        mask = np.zeros((64,64),np.uint8)
        mask[10:54,32] = 245
        img[:,10:54,32] = np.asarray(color)[:,None]
        for _ in range(4):
            out = model.evaluate(img,mask,calibrate=True)
        assert out['accepted'] and 0.<out['quality']<=1.
        img[:] = 115
        assert not model.evaluate(img,mask,calibrate=False)['accepted']



def test_r205_bimanual_four_pose_guard_replan_has_no_lateral_target_drift():
    from types import SimpleNamespace
    peg=SimpleNamespace(center_m=[.4,.1,.5],radius_m=.012,half_length_m=.08,pass_side='above')
    hands=np.array([[.5,-.1,.55],[.528,.3,.56]])
    target=hands.copy()
    target[1,0]+=.07262
    axis=np.eye(3)[1]
    align=routing._CoarseAlign()
    seat=dict(passed=True,crossing_xyz_m=[.4709,.1,.518])
    for i in range(121):
        align.advance(3.5+i*routing.DT_CTRL,3.,hands,target[1],axis)
        assert not align.converged(hands[1],target[1],axis)
        assert align.exhausted == (i==120)
        if align.replanning:
            plan=align.replan(target,hands,seat,peg,.005)
            assert np.array_equal(plan[1],target[1])
            proposal=routing._rgb_tabletop_peg_prestage_step(
                hands,plan,seat['crossing_xyz_m'],peg,.005)
            assert proposal[1,0] >= hands[1,0]
            assert np.linalg.norm(proposal[0]-hands[0]) <= .000600001
    assert align.holding and not align.converged(hands[1]+.009*axis,hands[1],axis)


def test_r205_joint_material_candidate_uses_new_projection_and_real_arc():
    from dh116.rl.routing_belief import MaterialState
    state = MaterialState()
    state.register(.100,.520)
    grid = np.linspace(0.,.60,121)
    points=np.column_stack((grid,np.zeros((len(grid),2))))
    hands=points[[20,104]]
    def observe(s,ref,mask):
        state.associate(points,grid,hands,s,.001,visible=mask,crossing=points[55],right=.520,
                        absolute=ref,supported=True,terminal=.520)
    visible=(grid>.14)&(grid<.47)
    observe(.101,.1,np.zeros_like(visible))
    assert state.confidence=='ambiguous' and 'visible_span' in state.geometry_reasons
    for i in range(4):
        observe(.101,.1,visible)
        assert (state.confidence=='observed')==(i==3)
    assert state.filtered_s==.101 and state.lower_span<=.420
    # A visible far-side branch cannot lengthen the local left fragment.
    points[72:,2]=.150
    visible[70:73]=False
    observe(.101,.1,visible)
    assert state.candidate['visible']<state.candidate['visible_total']
    assert state.lower_span<=.420 and state.confidence=='observed'
    assert abs(state.candidate['chord_m']-.42)<1.e-10
    for _ in range(8):
        observe(.101,.17358,visible)
    assert state.confidence=='ambiguous' and 'absolute' in state.reasons


def test_r205_exact_fp64_reductions_preserve_link_ownership_and_direction():
    from types import SimpleNamespace
    rng=np.random.default_rng(205)
    shapes=[]
    for link in range(10):
        p=rng.uniform(-.09,.09,(13000,3))
        shapes.append((link,np.vstack((p,p[rng.integers(len(p),size=66000)]))))
    reduced=routing._exact_reduction_shapes(shapes)
    assert sum(len(p) for _,p in reduced)==130000
    peg=SimpleNamespace(center_m=np.array([.46,.082,.42]),half_length_m=.085,radius_m=.012)
    for (link,raw),(body,unique) in zip(shapes,reduced):
        assert body==link and len(raw)==79000
        R=np.linalg.qr(rng.normal(size=(3,3)))[0]
        d=rng.normal(size=3)*.001
        base=np.array([.51,.08,.48])
        def extrema(x):
            w=x@R.T+base
            gap=routing.peg_handoff_clearance(w,d,(peg,),axis=np.eye(3)[0])
            return np.r_[gap.min(),w.min(axis=0),w.max(axis=0)]
        np.testing.assert_allclose(extrema(raw),extrema(unique),atol=1.e-12,rtol=0.)
    assert np.mean(shapes[0][1][:,1])!=np.mean(reduced[0][1][:,1])


@pytest.mark.parametrize('value',[(0,0,0),(255,255,255),(0,30,240),(20,210,20),(240,140,15)])
def test_r205_mask_first_independent_of_hue_or_background(value):
    from dh116.physics.routing_cantilever import tabletop_local_landmark
    from dh116.rl.routing_belief import AppearanceShadow
    f=_r203_crops(0)
    for rgb,mask,tip,bg,_ in f['distal_crops']:
        rgb[:,mask>0]=np.asarray(value)[:,None]
        assert AppearanceShadow().evaluate(rgb,mask,calibrate=True)['pixels']>=8
    q=tabletop_local_landmark(f,f['right_fk'],f['exit_axis'],.08,hypotheses=[])
    np.testing.assert_allclose(q,[0.,.08,1.],atol=1.e-8)
    f['distal_crops'][0][1][99,:]=0
    assert tabletop_local_landmark(f,f['right_fk'],f['exit_axis'],.08,hypotheses=[]) is None


def test_r205_final_certification_excludes_other_pre_bore_phases_and_recovery():
    from dh116.rl.routing_belief import MaterialState
    e=SimpleNamespace(stage='thread_send',start_mode='tabletop',rgb_route1=True,
        send_staged=False,completed_pegs=[],rgb_tabletop_prestage_audit=None,
        rgb_pre_release_active=False)
    def active(stage):
        return routing._coarse_send_active(e,stage,continuous_send=False,sliding_guide=False)
    for stage in ('terminal_regrasp','whole_wire_lift','route_peg','regrasp_and_recover','thread_send'):
        e.stage=stage
        assert not active(stage)
    e.completed_pegs=['peg_0']
    assert not active('thread_send')
    axis=np.eye(3)[1]
    wrists=np.stack([-.2*axis,.2*axis])
    e.rgb_tabletop_prestage_audit=dict(peg_reversed=False,measured_pockets_m=wrists.tolist(),
        peg=dict(crossing_xyz_m=[0.,0.,0.]),bore_axis=axis.tolist())
    assert active('thread_send')
    e.start_mode='airborne'
    assert not active('thread_send')
    e.start_mode='tabletop'
    for stage in ('terminal_regrasp','route_peg','regrasp_and_recover'):
        assert not active(stage)
        e.stage=stage
        assert not active('thread_send')
    e.stage='thread_send'
    e.anchor_rot=np.stack([np.eye(3)]*2)
    e.wire_radius_m=.005
    e.wire_length_m=1.
    e.rgb_coarse_plan=routing._CoarseAlign()
    m=MaterialState()
    m.register(.5,.92)
    e.ledger=SimpleNamespace(material=m,left_station_m=.50,right_station_m=.92,current_left_anchor_slip_m=.001)
    e._rgb_tabletop_effective_left_station=lambda:.50
    peg=SimpleNamespace(slot='peg_0',center_m=(0.,0.,-.02),radius_m=.01,half_length_m=.04,pass_side='above')
    nodes=np.linspace(*wrists,21)
    diag={}
    calls=[]
    def hand(action,predicted,**kwargs):
        calls.append(kwargs)
    def shield(action,guard,**options):
        return action,guard(action,nodes)
    step=np.zeros(24)
    step[15]=.12
    cmd,why=routing._certify_coarse_command(e,dict(left_total_n=5.,left_palm_n=2.,left_loaded_digits=3),
        {'peg_0':peg},step,shield,[hand,hand],None,True,.3,wrists,np.zeros((2,3)),diag)
    assert why is None and cmd[15]>0 and len(calls)==2
    assert calls[0]['penetration_limit_m']<=.00015 and diag['coarse_guard']['reason'] is None


def test_r205_measured_fragment_reassigns_grid_without_creating_extra_span():
    from dh116.rl.routing_belief import MaterialState
    state = MaterialState()
    state.register(.475,.915)
    anchors = np.array([[0.,0.,0.],[0.,.40,0.]])
    grid = np.linspace(.475,.915,45)
    nodes = np.column_stack([np.zeros_like(grid),grid-.475,np.zeros_like(grid)])
    points = nodes[6:34].copy()
    def update(xyz,ids,absolute=.475):
        state.associate(nodes, grid, anchors, .475, .001,visible=np.zeros(len(grid),bool),
                        crossing=np.array([0.,.20,.02]),right=.915,absolute=absolute,terminal=.915,
                        supported=True,stereo=(xyz,ids))
    update(points,np.arange(len(points)))
    assert state.confidence=='ambiguous'
    ids=np.zeros(len(points),int)
    for _ in range(3):
        update(points,ids)
        assert state.confidence=='ambiguous'
    update(points,ids)
    assert state.confidence=='observed' and state.lower_span<=.44
    assert state.candidate['stereo_fragment']['points']==len(points)
    assert state.candidate['path_m']>.4
    for _ in range(4):
        update(points,ids,.475+.07358)
    assert state.confidence=='ambiguous' and 'absolute' in state.reasons
    points[:,2]=.2
    update(points,ids)
    assert state.confidence=='ambiguous' and 'arc_long' in state.geometry_reasons


def test_r205_rectified_prefilter_rejects_full_interior_without_depth(monkeypatch):
    from dh116.physics.routing_cantilever import tabletop_local_landmark
    import cv2
    f=_r203_crops(0)
    def query(counts):
        return tabletop_local_landmark(f,f['right_fk'],f['exit_axis'],.08,counts=counts,hypotheses=[])
    def no_svd(*args):
        raise AssertionError('Calibrated parallel pair used generic triangulation')
    with monkeypatch.context() as scope:
        scope.setattr(cv2,'triangulatePoints',no_svd)
        np.testing.assert_allclose(query({}),[0.,.08,1.],atol=1.e-8)
    f['projection'][1,1,3] = .00001
    np.testing.assert_allclose(query({}),[0.,.08,1.],atol=3.e-5)
    for _,prob,_,_,_ in f['distal_crops']:
        prob[:]=235
    counts={}
    assert query(counts) is None and counts['interior_pair']>0


def test_r206_one_optical_crossing_for_station_and_prediction():
    from dh116.rl.routing_belief import _visible_span_candidate
    axes=np.eye(3)
    anchors=np.array([-axes[1]*.20,axes[1]*.20])
    x=np.linspace(*anchors,23)
    y=x.copy()
    y[:,2]=-.27
    wire=SimpleNamespace(valid=True, confidence=.9, points_m=np.vstack([x,y]),
        segment_ids=np.repeat([0,1],len(x)))
    peg=SimpleNamespace(slot='peg_0',center_m=(0.,0.,-.02),radius_m=.01,half_length_m=.04,pass_side='above')
    owner=SimpleNamespace()
    cross=routing._rgb_tabletop_peg_retention_crossing(wire,peg,.005,owner=owner)
    np.testing.assert_allclose(cross,0.,atol=1.e-12)
    assert not routing.check_peg_compliance(wire.points_m,peg,.005)['passed']
    choice=_visible_span_candidate((wire.points_m,wire.segment_ids),anchors,cross)
    assert choice['middle_m']>.30
    assert _visible_span_candidate((y,wire.segment_ids[:len(x)]),anchors,cross)['rejected']=='wrong_branch'
    move=routing._observed_peg_prediction
    assert move(x,x,cross,peg,.005,owner.rgb_peg_segment) is not None
    assert move(x,x+.04,cross,peg,.005,owner.rgb_peg_segment) is None
    assert move(x,x,cross,peg,.005,y) is None
    assert not routing._measured_peg_seat([.035,0.,0.],peg,.005)['passed']
    wire.segment_ids=np.arange(len(wire.points_m))
    assert routing._rgb_tabletop_peg_retention_crossing(wire,peg,.005) is None


def test_r206_diagnostics_and_interval_certificate():
    from dh116.rl.routing_belief import MaterialState
    s=MaterialState()
    s.register(.47,.91)
    def vote(st=.47, **kw):
        params=dict(chord=.36,arc=.39,supported=True,right=.91,absolute=.47)
        params.update(kw)
        return s.observe(st, .001, **params)
    vote(.544, supported=False, chord=.47,arc=.48,path=.49)
    assert {'wrong_branch','station_jump','contact_loss','chord_infeasible',
            'peg_conflict','arc_excess'}.issubset(s.rejection_set)
    for i in range(4):
        vote()
        assert (s.confidence=='observed')==(i==3)
        assert s.lower_span<=.44+1.e-12
    guard=routing._PrestageSupport()
    for j in range(10):
        assert not guard.observe(11.22,5.,1,.00161,False)
    cross=np.zeros(3)
    old=np.array([[0.,-.2,0.],[0.,.2,0.]])
    span=(.462,.478)
    assert routing._interval_shortens(old,old*.999,cross,span)
    assert not routing._interval_shortens(old,old+[.0001,0.,0.],cross,span)
    assert not routing._interval_shortens(old,old*1.001,cross,span)


@pytest.mark.parametrize('loads',[(.123,1.07),(.183,2.1),(0.,2.16)])
def test_r206_weak_thumb_before_dwell(loads):
    f=routing._TabletopSendRecovery()
    q=np.array([.315,.312,.805,0.,0.,0.])
    anchor=q[0]
    for i in range(100):
        result=f.reseat(q,q,loads,prestage=True)
        if i>=2:
            assert f.exclusive and result is not None
            assert .260 <= result[0] <= .405 and result[1]<=.312
            assert abs(result[0]-q[0])<=.00350001
            q=result
    assert f.phase=='EXHAUSTED' and f.attempts==2 and len(f.tried)>1
    for _ in range(4):
        f.reseat(q,q,(.23,1.05),prestage=True)
    assert f.phase=='OBSERVE'
    assert not routing._coarse_drop_verified(loads,.035,14)
    assert routing._coarse_drop_verified((.01,.01),.035,12)
    assert not routing._coarse_drop_verified((.01,.01),.008,50)

def test_r206_tabletop_recovery_phase_load_and_travel():
    b=routing._TabletopRecoveryBrake()
    assert not b.update((.687,.606))
    assert not b.update((1.4,1.4))
    assert b.update((2.5,.60))
    for _ in range(10):
        assert b.update((1.55,.78))
    np.testing.assert_allclose(b.paused,11*routing.DT_CTRL)
    assert [b.update((.4,.4)) for _ in range(3)]==[True,True,False]
    assert routing._TabletopRecoveryBrake().update((.6,1.5))
    start=np.zeros(3)
    for age in (.5,1.,1.35):
        phase,goal=b.phase(age,start,start,.011)
        assert phase<.50 and .004<=np.linalg.norm(goal)<=.008
    assert b.phase(1.40,start,goal,.011)[0]==pytest.approx(.5)
    assert b.phase(1.60,start,goal,.011)[0]==pytest.approx(.7)
    q=np.array([.311,.311,.808,0.,0.,0.])
    result=routing._tabletop_recovery_pinch(q,(.15,1.8))
    assert result[0]==q[0] and q[1]<result[1]<=.312 and result[2]<q[2]
    np.testing.assert_equal(routing._tabletop_recovery_pinch(q,(1.4,1.4)),q)
    assert np.all(routing._tabletop_recovery_pinch(q,(.1,3.5))<=q)
    forced=routing._rgb_unload_tiers(np.zeros(24),(3.6,2.1),measured=q,lower=q-[0,0,.001,0,0,0])
    for cmd in forced:
        assert cmd[7]==0 and -.001<=cmd[8]*2*routing.DT_CTRL<=0.


@pytest.mark.parametrize('noise',[0,1,-1])
def test_r206_dlt_prefilter_recall_under_epipolar_noise(noise):
    from dh116.physics.routing_cantilever import tabletop_local_landmark
    f=_r203_crops(0)
    if noise:
        for img in f['distal_crops'][1][1:3]:
            img[:]=np.roll(img,noise,axis=0)
    def match(**kwargs):
        return tabletop_local_landmark(f,f['right_fk'],f['exit_axis'],.08,
                                        counts={},hypotheses=[],**kwargs)
    fast=match()
    assert fast is not None
    np.testing.assert_allclose(fast,match(general=True),rtol=0,atol=1.e-10)
    np.testing.assert_allclose(fast,match(prefilter=False),rtol=0,atol=1.e-10)


def test_r207_grip_scale_rotation_and_corrective_axis():
    from scipy.spatial.transform import Rotation
    grip = np.array([[0., -.19, .1], [0., .19, .1]])
    local = np.array([[.13, 0., .03], [.12, -.01, .05]])
    action = np.zeros(24)
    action[20], action[23] = -.6, .9
    shift = np.array([[0., -.0002, 0.], [.0002, .0004, 0.]])
    for ratio in (1., .5, .25):
        pose = routing._coarse_executable(action, ratio, shift, grip, grip-local,
            np.zeros((2,3)), np.stack([np.eye(3)]*2), .005)
        turn = Rotation.from_euler('XYZ',pose[18:].reshape(2,3)*routing.DT_CTRL).apply(local)
        actual = pose[12:18].reshape(2,3)*.005+turn-local
        np.testing.assert_allclose(actual, shift*ratio, atol=1.e-12)
    tangent = np.array([0., .0001, -.0006])
    step = routing._coarse_shortening(tangent, grip[1], np.zeros(3), np.eye(3)[1])
    np.testing.assert_allclose(step, tangent, atol=1.e-12)


def test_r207_directional_margin_and_far_tail():
    peg = SimpleNamespace(slot='peg_0',center_m=(0.,0.,-.02),radius_m=.01,half_length_m=.04,pass_side='above')
    line = np.linspace([.033,-.16,0.],[.033,.16,0.],33)
    cross = line[16]
    check = routing._observed_peg_prediction
    assert not routing._measured_peg_seat(cross,peg,.005)['passed']
    assert check(line,line-[.0005,0.,0.],cross,peg,.005,line,directional=True) is not None
    assert check(line,line+[.0001,0.,0.],cross,peg,.005,line,directional=True) is None
    changed = line.copy()
    changed[0,2] += .03
    assert check(line,changed,cross,peg,.005,line,directional=True) is not None
    line[:,0] = .035
    assert check(line,line-[.0005,0.,0.],cross,peg,.005,line,directional=True) is None


def test_r207_crossing_expires_and_cannot_refresh_itself():
    from dh116.rl.routing_belief import PegCrossingBelief
    track = PegCrossingBelief()
    hands = np.array([[0.,-.12,.01],[0.,.16,.01]])
    line = np.linspace(*hands,29)
    track.observe(10,[0.,0.,.01],line,2,hands)
    for age in range(1,7):
        assert track.propagate(10+age,hands,True) is not None
    assert track.propagate(17,hands,True) is None
    track.observe(20,[0.,0.,.01],line,2,hands)
    assert track.propagate(21,hands+.002,True) is None
    assert track.propagate(22,hands,True) is None
    track.observe(30,[0.,0.,.01],line,2,hands)
    assert track.propagate(31,hands,False) is None
    assert track.propagate(32,hands,True) is None


def test_r207_no_station_votes_at_search_boundaries():
    from dh116.rl.routing_belief import MaterialState
    state = MaterialState()
    state.register(.45,.91)
    for width in (.075,.008,.006):
        for sign in (-1,1):
            assert routing._station_boundary(.45+sign*width,.45,width)
            state.reject_boundary(.45+sign*width,.002)
            assert state.observed_s is None and not state.votes and state.filtered_s == .45
            assert 'search_boundary_hit' in state.rejection_set


def test_r207_shadow_is_observation_only():
    action = np.linspace(-.5,.5,24)
    before = action.tobytes()
    record = dict(stage='thread_send',right_pinch_load_n=[.3,1.2],left_palm_load_n=6.,
                  left_total_load_n=10.,left_loaded_digits=3,coarse_guard={'reason':'prestage_peg_retention'})
    assert routing._tr_shadow(record,action,False) is None
    out = routing._tr_shadow(record,action,True)
    assert len(out['invariants']) == 5 and not out['ready']['K3']
    assert before == action.tobytes()


def test_r207_no_overlength_bias_override():
    from dh116.physics.routing_cantilever import tabletop_override_supported
    grip = np.zeros(3)
    for length, bias, accept in ((.087,.014,False),(.087,.003,True),(.066,.020,True)):
        tip = np.array([0.,length,0.])
        assert tabletop_override_supported(tip,grip,.084,bias) == accept


def test_r207_coupled_slack_conservative_at_both_hands():
    h = np.array([[0.,-.16,-.085], [0.,.205,-.018]])
    target = h.copy()
    target[1,2] -= .11
    interval = (.40,.416)
    d = routing._coarse_joint_step(h,target,np.zeros(3),np.eye(3)[1],.37,interval,True)
    assert np.linalg.norm(d[0]) <= .0006000001 and d[1,2]<0
    assert routing._interval_shortens(h,h+d,np.zeros(3),interval)
    for p in np.random.default_rng(207).normal(size=(160,3)):
        crossing = p*.020/np.linalg.norm(p)
        assert routing._routing_path_length(h+d,crossing) <= routing._routing_path_length(h,crossing)
    assert not routing._interval_shortens(h,h-d,np.zeros(3),interval)


def test_r208_active_guard_full_tabletop_only():
    for start in ('tabletop', 'airborne'):
        for q in ('full', 'pickup', 'pickup_hold', 'fixture_scan','ei_probe'):
            for active in (True,False):
                enabled = routing.active_tabletop(active,start,'visuotactile',q)
                assert enabled == (active and start == 'tabletop' and q == 'full')
                assert not routing.active_tabletop(active,start,'expert',q)


def test_r208_integrator_prebrake_unload_and_hysteresis():
    from dh116.rl.routing_belief import PalmBrake
    brake = PalmBrake()
    q, loads, limits = np.full(6,.85), np.zeros(5), np.zeros(6)
    assert brake.sense(q,0.,loads)==0
    np.testing.assert_allclose(brake.constrain(q+.37,limits),q+.035)
    assert brake.constrain(q+.020,limits).tobytes()==(q+.020).tobytes()
    loads[1]=.26
    brake.sense(q,0.,loads)
    np.testing.assert_allclose(brake.constrain(q+.4,limits),q+[.020,.020,.012,.020,.020,.020])
    assert brake.sense(q,3.5,loads)==0  # 10.5 N prediction stays below 12 N
    loads[1]=10.
    assert brake.sense(q,6.,loads)==2
    dangerous = brake.constrain(q+.4,limits)
    assert dangerous[2] < q[2] and not np.any(dangerous>q)
    assert brake.sense(q,12.,loads)==3
    loads[:]=0.
    assert [brake.sense(q,2.,loads) for _ in range(4)]==[3,3,3,0]


def test_r208_arbiter_priority_no_command_rejection_as_force():
    from dh116.rl.routing_belief import MaterialState, PegCrossingBelief
    arb = routing.InvariantArbiter()
    mat=MaterialState()
    mat.register(.25,.70)
    assert mat.motion_tier(.008)=='INVALID'
    assert mat.motion_tier(.002)=='LOCAL_CONSERVATIVE'
    c=dict(right_thumb_n=.5,right_index_n=.6,left_total_n=6.,left_palm_n=.9,left_loaded_digits=3)
    args=dict(stage='thread_send',contacts=c,left_q=np.zeros(6),slip=.001,material=mat,
              stiffness=.009,fallback=True,conflict=True,crossing=None,negative=False,
              memory=PegCrossingBelief(),tick=1,required=True)
    arb.sense(**args)
    assert arb.level==3 and arb.ei_quality=='conflict'
    c['right_thumb_n']=0.
    arb.sense(**args)
    assert arb.level==1
    c['left_palm_n']=15.
    arb.sense(**args)
    assert arb.level==0
    c.update(left_palm_n=.4,right_thumb_n=.3)
    args.update(crossing=np.zeros(3))
    for i in range(4):
        arb.sense(**args)
        assert arb.level==(4 if i==3 else 0)
    arb.candidate_rejection='left_native_fixture_sdf'
    arb.sense(**args)
    assert arb.level==4 and arb.report()['candidate_rejection']
    assert not arb.reach


def test_r208_fixed_goal_progress_finite_replans_and_no_zeno():
    budget=routing.ProgressBudget()
    for i in range(121):
        budget.update(np.array([.10-.001*(i%2),0.,0.]), np.array([.0005*i,0.,0.]))
        if i==24:
            assert budget.phase=='diagnose'
        if i==48:
            assert budget.phase=='resolve' and budget.cycles==1
    assert budget.cycles==2 and budget.reason=='stalled'
    plan=routing._CoarseAlign(progress=routing.ProgressBudget())
    for i in range(480):
        plan.advance(i/60.,i/60.,np.array([[0.,0.,0.],[.20-i*.0003,0.,0.]]),np.zeros(3),np.eye(3)[1])
        assert plan.exhausted == (i==479)
    assert plan.progress.reason=='hard_limit'


def test_r208_signed_slide_veto_end_and_opposite_side():
    peg=SimpleNamespace(slot='peg_0',center_m=(0.,0.,-.02),radius_m=.01,half_length_m=.04,pass_side='above')
    path=np.linspace([.023,-.02,0.],[.043,.02,0.],17)
    def allowed(step):
        return routing._observed_peg_prediction(path,path+step,path[8],peg,.005,path,
                                                directional=True,tangential=True) is not None
    assert allowed([.0004,.0008,0.])
    assert not allowed([.0005,.0008,0.])
    assert not allowed([0.,0.,-.005])


def test_r208_stale_motion_limit_requires_new_measurements():
    from dh116.rl.routing_belief import PegCrossingBelief
    mem=PegCrossingBelief()
    line=np.linspace([0.,-.02,0.],[0.,.02,0.],11)
    q=np.zeros((2,3))
    mem.observe(1,line[5],line,2,q)
    assert mem.propagate(2,q+.002,True) is None
    assert not mem.independent(3,line[5])
    assert not mem.independent(5,line[5])
    assert mem.independent(6,line[5]) and mem.crossing is None
    mem.observe(6,line[5],line,-2,q)
    assert mem.age==0 and mem.travel==0.
    mem.clear('contradiction')
    assert mem.roi_center is None and mem.propagate(7,q,True) is None


def test_r208_reseat_budget_success_then_relapse_and_termination():
    joint=np.array([.31,.31,.8,0.,0.,0.])
    rec=routing._TabletopSendRecovery(reactive=True)
    def run(loads, n):
        for _ in range(n):
            rec.reseat(joint,joint,loads,prestage=True)
            if rec.failed:
                break
    for event in (1,2):
        run((0.,1.5),7)
        run((.38,1.),20)
        assert not rec.exclusive and not rec.attempts and rec.total_attempts==event
    run((0.,1.5),96)
    assert rec.failed and rec.total_attempts==4 and not rec.exclusive
    assert not routing._coarse_drop_verified((0.,1.5),.035,18)


def test_r208_escape_does_not_substitute_single_digit(monkeypatch):
    from dh116.rl.routing_belief import MaterialState
    m=MaterialState()
    m.register(.30,.86)
    assert m.motion_tier(.003)=='LOCAL_CONSERVATIVE'
    old=np.array([[0.,-.23,.1],[0.,.28,.1]])
    cross=np.zeros(3)
    assert routing._interval_shortens(old,old+[[0.,.0006,0.],[0.,0.,0.]],cross,m.station_interval)
    assert not routing._interval_shortens(old,old-[[0.,.0006,0.],[0.,0.,0.]],cross,m.station_interval)
    guard=routing._PrestageSupport()
    for _ in range(6):
        assert not guard.observe(11.,5.,1,.001,True)
    for _ in range(3):
        guard.observe(11.,5.,2,.001,True)
    assert guard.stable==3
    r=routing._prestage_left_escape(np.zeros(24),None,None,None,None,None,False,{})
    assert not np.any(r[0]) and r[1]=='left_native_fixture_sdf'


def test_r208_independent_reacquisition_requires_two_eyes_and_continuous_segment():
    from dh116.rl.routing_belief import PegCrossingBelief
    mem = PegCrossingBelief()
    path = np.linspace([0.,-.03,1.],[0.,.03,1.],17)
    mem.observe(1,path[8],path,0,np.zeros((2,3)))
    mem.clear('motion_limit')
    cams = np.array([[[600.,0.,80.,d],[0.,600.,80.,0.],[0.,0.,1.,0.]] for d in (0.,-30.)])
    peg = SimpleNamespace(slot='peg_0',center_m=np.array([0.,0.,.97]),radius_m=.01,
                          half_length_m=.04,pass_side='above')
    alignment = SimpleNamespace(camera_origin=np.zeros(3),depth_bias_m=0.,correct=lambda v:v)
    masks = np.zeros((2,160,160),dtype=np.uint8)
    masks[0,:,78:83] = 255
    def measure():
        return routing._peg_stereo_branch(mem,peg,.005,masks,cams,alignment)
    assert measure() is None
    masks[1,:,48:53] = 255
    x, branch = measure()
    np.testing.assert_allclose(x,path[8],atol=1.e-8)
    assert np.all(np.diff(branch[:,1])>0.) and mem.crossing is None
    masks[0,77:83] = 0
    assert measure() is None
    mem.clear('contact_loss')
    assert mem.roi_center is None


def test_r208_edge_motion_never_counts_as_verified_release():
    from dh116.rl.routing_belief import MaterialState, PegCrossingBelief
    mat = MaterialState()
    mat.register(.31,.78)
    ar = routing.InvariantArbiter()
    c = dict(right_thumb_n=.3,right_index_n=1.2,left_total_n=6.,left_palm_n=.8,left_loaded_digits=4)
    args = dict(stage='thread_send',contacts=c,left_q=np.zeros(6),slip=.001,material=mat,
                stiffness=.009,fallback=False,conflict=False,crossing=None,negative=False,
                memory=PegCrossingBelief(),tick=1,required=True,edge=True)
    ar.sense(**args)
    assert ar.level==3 and ar.peg=='directional'
    ar.sense(**dict(args,negative=True))
    assert ar.peg=='real_loss'
    args.update(edge=False,crossing=np.zeros(3))
    for i in range(4):
        ar.sense(**args)
        assert ar.level==(3 if i<3 else 4)


def test_r209_split_contact_lead_and_impact():
    from dh116.rl.routing_belief import PalmBrake
    b = PalmBrake()
    q, d = np.full(6,.82), np.array([0.,4.2,0.,0.,0.])
    b.sense(q,1.07,d)
    assert np.allclose(b.cap-q,[.020,.020,.012,.020,.020,.020])
    assert b.sense(q,4.46,d)==1
    assert np.allclose(b.cap-q,[.020,.020,0.,.020,.020,.020])
    assert b.sense(q,.12,d)==0
    assert b.sense(q,5.9,d)==2 and b.cap[2]<q[2] and np.all(b.cap<=q)
    assert [b.sense(q,.1,d*0) for _ in range(4)]==[2,2,2,0]


def test_r209_contact_grace_requires_opposition():
    ar = routing.InvariantArbiter()
    assert [ar.retain_latch(True, True, .30, True) for _ in range(3)]==[True,True,False]
    assert not ar.retain_latch(True, True, .5, True)
    assert not ar.retain_latch(True, True, 0., True)
    assert not ar.retain_latch(True, False, .30, True)
    assert not ar.retain_latch(False, True, .30, True)


def test_r209_left_reseat_finite_verified_and_no_reloading():
    from dh116.rl.routing_belief import LeftWrapReseat
    l = LeftWrapReseat()
    q = np.full(6,.8)
    for t in range(32):
        l.update(q, [3.6,0.,0.,0.,0.],3.,.002,False)
        assert l.active and not l.failed
        assert np.allclose(l.delta[:2],0.) and 0.<max(l.delta)<=.002
        assert np.allclose(l.constrain(q+.2,q-.3),q+l.delta)
    l.update(q,[3.6,0.,0.,0.,0.],3.,.002,False)
    assert l.failed and not l.active
    l = LeftWrapReseat()
    for t in range(2):
        l.update(q,[.35,.3,0.,0.,0.],1.,.001,False)
        assert l.active and l.delta[2]>0.
        for i in range(4):
            l.update(q,[.7,1.,0.,0.,0.],1.,.001,True)
            assert l.active == (i<3)
        assert l.successes==t+1 and not l.failed
    for palm,slip in ((10.,.001),(2.,.0065)):
        l = LeftWrapReseat()
        l.update(q,[.1]*5,palm,slip,False)
        assert l.failed and not l.delta.any()


def test_r209_l1_preserves_stall_clock_but_not_deadline():
    prog = routing.ProgressBudget()
    for _ in range(12):
        prog.update(np.zeros(3),np.ones(3))
    old = prog.stalled
    for _ in range(468):
        prog.update(np.zeros(3),np.ones(3),paused=True)
    assert prog.stalled==old and prog.reason=='hard_limit'


def test_r209_uncertain_is_not_escaped_or_fresh_proof():
    memory = routing.PegCrossingBelief()
    p = np.zeros(3)
    memory.observe(1,p,np.array([p,p+[0.,.01,0.]]),1,np.zeros((2,3)))
    seat = dict(depth_margin_m=.001,side_margin_m=.05,passed=False)
    assert memory.margin_hold(2,seat,p)
    assert memory.roi_center is not None and memory.crossing is None
    assert memory.margin_hold(3,dict(seat,passed=True,depth_margin_m=.005),p)
    assert memory.margin_hold(5,dict(seat,passed=True,depth_margin_m=.005),p)
    assert not memory.margin_hold(6,dict(seat,passed=True,depth_margin_m=.005),p)
    assert not memory.margin_hold(7,dict(seat,depth_margin_m=-.001),p)


def test_r209_joint_escape_guards_and_common_normal():
    directions = routing._common_retreat_normals(np.array([[1.,0.,0.],[0.,1.,0.]]))
    assert min(directions[0][:2])>.70
    assert not routing._common_retreat_normals(np.array([[1.,0.,0.],[-1.,0.,0.]]))
    a=np.zeros(24)
    def shield(cmd,guard):
        return cmd,guard(cmd,np.zeros((2,3)))
    calls=[]
    def guard(cmd,predicted,**kw):
        calls.append(cmd.copy())
        if not cmd[15:18].any():
            return 'native_fixture_sdf'
    for expected in ('prestage_interval_tension','prestage_peg_retention',None):
        diag=dict(station_ambiguous=True,local_release=True)
        cmd,why=routing._prestage_left_escape(a,shield,(guard,guard),None,.005,
            lambda *args:expected,True,diag,joint=(directions,np.array([0.,1.,0.])))
        if expected:
            assert why and not cmd.any()
        else:
            assert why is None and diag['mode'].startswith('joint')
            assert np.linalg.norm(cmd[12:15])*.005<=.000600001
            assert np.linalg.norm(cmd[15:18])*.005<=.001000001
            assert calls[-1][15]!=0


def test_r209_native_retreat_recertifies_each_full_candidate():
    """Synthetic calibrated link covers, actual SDF and native bore certificate."""
    from functools import partial
    from dh116.rl.routing_mpc import NativeRightWristGuard
    bore = routing.preset_routing_boards()['horizontal_single_bore'].bores[0].bore
    axis = bore.frame[:,1]
    nodes = np.asarray(bore.center_m)+np.linspace(-.15,.08,41)[:,None]*axis
    g = object.__new__(NativeRightWristGuard)
    g.centers, g.radii = np.zeros((1,3)), np.array([.001])
    g.link_covers = ((np.array([[0.,0.,0.],[0.,.0001,0.]]),np.zeros(2)),)
    g.link_names,g.fixture_names = ('left.base_link',), ('peg_0',)
    g.fixtures = ((np.array([.50001,0.,0.]),np.eye(3),None,None,None,None,lambda p:p[:,0]),)
    g.bores,g.table_top_m,g.wire_radius_m = (bore,),.3,.005
    poses = np.array([[.50,.0,.6],[.51,.0,.6]])
    mesh = np.array([[.5,0.,.6,1.,0.,0.,0.]])
    near,dirs = routing._left_retreat_cone(g,mesh,np.zeros(3))
    assert near and np.allclose(dirs[0],[1.,0.,0.])
    for blocked in (False,True):
        wire=nodes + (.006*bore.frame[:,0] if blocked else 0.)
        kw=dict(nodes=wire,q=np.ones((2,6)),pos=poses,angles=np.zeros((2,3)),q_low=np.zeros(6),
                q_high=np.ones(6)*2.,anchor_pos=poses[0],anchor_rot=np.eye(3),mount_limit=.42,
                wrist_rate=.09,angular_limit=1.42,bore_axis=axis,spatial=True,allow_fixture_escape=True)
        guards=(partial(g.verify,right_mesh_poses=mesh+[.01,0.,0.,0.,0.,0.,0.],**kw),
                partial(g.verify,right_mesh_poses=mesh,**kw))
        shield=partial(routing._rgb_route1_shield,nodes=wire,velocity=None,wrists=poses,
                       stations=(None,None),rest_s=np.linspace(0.,1.,len(wire)),wrist_rate=.09,
                       angles=kw['angles'],anchor_rot=np.stack([np.eye(3)]*2))
        diag=dict(station_ambiguous=True,local_release=True,early=True)
        cmd,why=routing._prestage_left_escape(np.zeros(24),shield,guards,None,.09/60,
                     lambda *args:None,True,diag,joint=(dirs,np.array([0.,1.,0.])))
        if blocked:
            assert why and not cmd.any() and 'native_bore_sweep' in diag['attempts'].values()
        else:
            assert why is None and cmd[12]>0 and cmd[16]>0


def test_r209_reseat_saturated_drive_preserves_preload_and_moves_only_unloaded():
    from dh116.rl.routing_belief import LeftWrapReseat
    r = LeftWrapReseat()
    drive = np.array([.3,.93,1.22,1.22,1.22,1.22])
    upper = np.full(6,1.22)
    loads = np.array([5.3,0.,0.,0.,0.])
    seen = []
    for tick in range(32):
        measured = drive.copy()
        measured[1] -= .033
        r.update(measured,loads,3.,.002,False)
        cmd = r.drive_step(drive,np.zeros(6),upper,loads)
        if r.failed:
            assert r.reason == 'joint_limit'
            break
        assert 0 < np.max(abs(cmd)) <= .002+1.e-12
        assert not np.any(cmd[:2])
        seen.append(cmd.copy())
        expected = drive+cmd
        drive = r.constrain(expected+.03, np.zeros(6))
        np.testing.assert_allclose(drive,expected,rtol=0.,atol=1.e-12)
    assert any(np.any(d<0.) for d in seen) and any(np.any(d>0.) for d in seen)
    assert drive[1] == .93
    r = LeftWrapReseat()
    r.update(upper,[.2]*5,1.,.001,False)
    assert not r.drive_step(upper,np.zeros(6),upper,[.2]*5).any()
    assert r.failed and not r.active and r.reason=='joint_limit'


def test_r210_reliable_l3_restricts_actual_crossing_and_release():
    from dh116.rl.routing_belief import InvariantArbiter
    arb = InvariantArbiter(active_send=True, held=True, tier='ABSOLUTE', level=3, peg='reliable',votes=1)
    assert arb.constrained_motion and arb.level == 3
    for arb.peg in ('real_loss','reobserve_needed','uncertain_margin'):
        assert not arb.constrained_motion
    peg = SimpleNamespace(slot='peg_0',center_m=(0.,0.,-.02),radius_m=.01,half_length_m=.04,pass_side='above')
    line = np.linspace([.023,-.04,0.],[.023,.04,0.],21)
    for delta,expected in [([-.0002,0.,0.],True),([.0001,0.,0.],False),([0.,0.,.0001],False)]:
        result = routing._observed_peg_prediction(line,line+delta,line[10],peg,.005,line,
                                                 tangential=True,retention_cone=True)
        assert (result is not None)==expected


def test_r210_peg_recovery_never_refunds_or_drives_without_evidence():
    from dh116.rl.routing_belief import PegRestore
    restore = PegRestore()
    assert restore.begin('reobserve_needed',True)
    assert restore.permit is False
    for _ in range(5):
        assert restore.begin('directional',True)
        assert restore.permit
        restore.commit(np.array([[-.0004,0.,0.],[0.,-.0003,0.]]))
    assert not restore.begin('directional',True)
    assert restore.exhausted
    r = PegRestore()
    for _ in range(24):
        assert r.begin('uncertain_margin',True)
        assert not r.permit
    assert not r.begin('uncertain_margin',True)


def test_r210_post_reseat_index_ownership():
    from dh116.rl.routing_handoff import AdmittanceFingerController
    ctl = AdmittanceFingerController()
    q = np.array([.301,.312,.82,0.,0.,0.])
    rec = routing._TabletopSendRecovery(reactive=True,phase='VERIFY',elapsed=3,stable=3,total_attempts=1)
    for i in range(17):
        force = [.24 if i<13 else .36,1.16]
        new = routing._rgb_tabletop_send_pinch(ctl,q,q,force,recovery=rec,staged=True,prestage=True)
        if i<13:
            assert new[2] <= q[2]+1.e-12
        assert new[1]<=.312 and rec.total_attempts==1 and not rec.failed
        q = new
    assert rec.post_events==1 and rec.post_ok==1 and not rec.post_active


def test_r210_post_reseat_true_drop_preempts_and_global_budget_sticks():
    rec = routing._TabletopSendRecovery(reactive=True,phase='VERIFY',elapsed=3,stable=3,total_attempts=1)
    q=np.array([.301,.312,.82,0.,0.,0.])
    rec.reseat(q,q,[.25,1.],prestage=True)
    assert rec.post_active
    for _ in range(4):
        rec.reseat(q,q,[0.,1.],prestage=True)
    assert not rec.post_active and rec.total_attempts==2 and rec.exclusive


def test_r210_curvature_envelope_and_epoch():
    from dh116.physics.routing_cantilever import _arc_envelope
    span=.085
    c=np.array([.066,.046,.092,.084,.064])
    valid=_arc_envelope(c,np.cos(np.deg2rad([36.,8.,3.,60.,120.])),span)
    assert valid.tolist()==[True,False,False,False,False]
    s,off = routing._same_grip_station(.915,.90,np.zeros(3),np.array([0.,-.009,0.]),np.array([0.,1.,0.]),1.)
    assert np.isclose(s,.906) and np.isclose(off,-.009)
    with pytest.raises(ValueError):
        routing._same_grip_station(.915,.82,np.zeros(3),np.array([0.,0.,-.03]),np.array([0.,1.,0.]),1.)


def test_r210_partial_peg_stereo_does_not_bridge_gap():
    m = routing.PegCrossingBelief()
    p = np.linspace([0.,-.03,1.],[0.,.03,1.],17)
    m.observe(1,p[8],p,0,np.zeros((2,3)))
    cameras=np.array([[[600.,0.,80.,d],[0.,600.,80.,0.],[0.,0.,1.,0.]] for d in (0.,-30.)])
    peg = SimpleNamespace(slot='peg_0',center_m=np.array([-.033,0.,.97]),radius_m=.01,
                          half_length_m=.04,pass_side='above')
    align=SimpleNamespace(camera_origin=np.zeros(3),depth_bias_m=0.,correct=lambda v:v)
    mask=np.zeros((2,160,160),np.uint8)
    mask[0,68:92,78:83]=255
    mask[1,70:91,48:53]=255
    point,branch=routing._peg_stereo_branch(m,peg,.005,mask,cameras,align)
    assert 7<=len(branch)<15 and routing._edge_margin(routing._measured_peg_seat(point,peg,.005))
    mask[0,78:81]=0
    assert routing._peg_stereo_branch(m,peg,.005,mask,cameras,align) is None


def test_r210_cap_requires_connected_mask_and_two_views():
    from dh116.physics.routing_cantilever import _cap_branch
    mask=np.full((128,128),255,np.uint8)
    assert _cap_branch(mask,np.array([30.,60.]),np.array([75.,56.]))
    mask[:,68:71]=0
    assert not _cap_branch(mask,np.array([30.,60.]),np.array([75.,56.]))

def test_r211_anchor_requires_opposition_and_three_stable_observations():
    from dh116.rl.routing_belief import LeftAnchor
    s = LeftAnchor()
    loads = dict(left_total_n=11.,left_digit_loads_n=[5.5,0.,0.,0.,0.],
                 left_loaded_digits=1,left_palm_n=5.5)
    q = np.array([1.34,.984,1.22,1.22,1.22,1.22])
    anchor = routing._TabletopAnchorHold(active=True)
    for t in range(3):
        assert s.observe(t,loads,q,.001)
        assert s.held == (t==2) and not s.movable
        assert anchor.update(11.,5.5,1,anchor=s) == (t<2)
    cmd = np.ones(24)
    s.restrict(cmd)
    assert not np.any(cmd[12:15]) and not np.any(cmd[18:21]) and np.all(cmd[15:18])
    for bad in (dict(left_digit_loads_n=[0.]*5),
                dict(left_digit_loads_n=[0.,5.5,0.,0.,0.]),
                dict(left_palm_n=.1),dict(left_total_n=25.)):
        for t in range(3):
            assert not s.observe(t,dict(loads,**bad),q,.001) and not s.held
    assert not s.observe(5,loads,[1.34,1.03],.001)
    assert not s.observe(6,loads,q,.0065)
    loads.update(left_loaded_digits=2,left_digit_loads_n=[4.,1.5,0.,0.,0.])
    for t in range(7,10):
        assert s.observe(t,loads,q,.001)
        assert s.movable == (t==9)
    assert not s.observe(10,loads,q,.0012) and not s.held
    assert s.observe(11,dict(loads,left_total_n=6.),q,.0012) and not s.movable
    assert not s.observe(12,dict(loads,left_total_n=6.),q,.0012)


def test_r211_periodic_load_dip_blocks_travel_but_does_not_request_squeeze():
    from dh116.rl.routing_belief import LeftAnchor
    anchor = LeftAnchor()
    for t,n in enumerate([12.,8.,10.,13.,7.,9.5,13.2,7.8,10.,13.3,8.]):
        contact = dict(left_total_n=n,left_palm_n=.45*n,left_loaded_digits=2,
                       left_digit_loads_n=[.4*n,.15*n,0.,0.,0.])
        assert anchor.observe(t,contact,np.ones(6),.001)
        if n<9.:
            assert not anchor.movable
    assert not anchor.observe(t+1,dict(contact,left_total_n=3.9),np.ones(6),.001)


def test_r211_left_drive_interpolates_both_signs_once():
    from dh116.rl.routing_belief import LeftWrapReseat
    start = np.array([1.35,1.,1.22,1.22,1.22,1.22])
    goal = start + [0.,0.,-.002,.002,-.002,0.]
    rec = LeftWrapReseat(active=True,cap=goal)
    path = np.array([start]+[rec.interpolate(start,k,8) for k in range(1,9)])
    assert np.array_equal(path[-1],goal)
    np.testing.assert_allclose(np.diff(path,axis=0),np.tile((goal-start)/8,(8,1)),atol=1.e-15)


def test_r211_same_set_expiry_and_absolute_floor():
    from dh116.rl.routing_belief import PegRestore
    peg = SimpleNamespace(slot='peg_0',center_m=np.zeros(3),radius_m=.01,half_length_m=.04,pass_side='above')
    def certify(mm, shift, uncertainty=.001, edge=False, z=.035):
        x = np.array([.036-mm*.001,0.,z])
        line = x + np.linspace([0.,-.035,0.],[0.,.035,0.],9)
        log={}
        return routing._observed_peg_prediction(line+.12,line+.12+shift,x,peg,.005,line,
            directional=edge,uncertainty=uncertainty,tangential=True,retention_cone=True,
            local_motion=np.array([np.zeros(3),shift]), diagnostic=log)
    good = [-.0002,0.,0.]
    assert certify(8.,good) is not None
    assert certify(8.,[.0002,0.,0.]) is None
    assert certify(8.,[0.,0.,.0001]) is None
    assert certify(8.,good,z=.016) is None
    assert certify(4.5,good) is None
    assert certify(3.,good,0.,True) is not None
    assert certify(3.,good,0.,False) is None
    for m in (-1.,0.,1.99):
        assert certify(m,good,0.,True) is None
    reserve = PegRestore()
    for t in range(24):
        reserve.begin('short_occlusion',True)
        reserve.commit(np.zeros((2,3)), 'test' if t%2 else None)
    assert reserve.waiting==reserve.denied==12 and reserve.spent==0.
    assert not reserve.begin('short_occlusion',True) and reserve.exhausted


def test_r211_observation_intersects_robust_path_and_chord():
    p = np.array([[.50408,-.00398,.62901],[.51894,.38861,.64783]])
    c = np.array([.52209,.17564,.69973])
    axis = np.array([0.,1.,0.])
    step = routing._joint_observation(np.array([0.,0.,.00035]),axis,p,c,(.461,.464))
    assert step is not None and step[2]>0 and np.linalg.norm(step)<=.000350001 and step[1]==0.
    assert routing._interval_shortens(p,p+np.array([np.zeros(3),step]),c,(.461,.464))
    assert routing._joint_observation(step,axis,p,p[1],(.461,.464)) is None
    # The same +Z command is forbidden in the L3 retention cone.
    line = c+np.linspace([0.,-.04,0.],[0.,.04,0.],11)
    projected = routing._project_retention(np.stack((step,step)),line,c,-1.,1.,0.)
    assert np.all(projected[:,2]<=0.)

def test_r211_fixed_left_exact_zero_before_shield_each_scale():
    p=np.array([[.52,.02,.63],[.50,.4,.65]])
    cmd=np.zeros(24)
    cmd[12:15]=np.array([-3.4,-.55,-.87])*1.e-17
    cmd[15:18]=[0.,-.0002,-.001]
    visited=[]
    def guard(action,predicted):
        assert np.array_equal(predicted[0],p[0])
        assert not action[12:15].any() and not action[18:21].any()
        visited.append(action[15:18].copy())
        return None if len(visited)==3 else 'native_bore_sweep'
    def run():
        return routing._rgb_route1_shield(cmd,p,None,p-.05,(0.,1.),np.arange(2),1./routing.DT_CTRL,
            guard,angles=np.full((2,3),.41),anchor_rot=np.eye(3),grip_pockets=p,fixed_left=True)
    out,why=run()
    assert why is None and np.array_equal(out[12:15],np.zeros(3))
    np.testing.assert_allclose(visited,np.array([1.,.5,.25])[:,None]*cmd[15:18],atol=1.e-15)
    cmd[12]=.0001
    out,why=run()
    assert why=='fixed_left_motion' and not np.any(out) and len(visited)==3

def test_r212_post_confirmation_ramp_and_late_writer():
    from dh116.rl.routing_handoff import AdmittanceFingerController
    arb = routing.InvariantArbiter(active_send=True, level=4)
    arb.anchor.movable = True
    reg = routing._TabletopSendRecovery(reactive=True,post_active=True,phase='POST_RESEAT_STABILIZE')
    controller = AdmittanceFingerController()
    q = np.array([.28,.312,.82,0.,0.,0.])
    hands = np.array([[.52,.08,.65],[.53,.39,.7]])
    angles = np.full((2,3),.1)
    command = np.zeros(24)
    command[8] = .6
    command[12:18] = [.03,.02,0.,-.02,-.04,-.21]
    command[21] = .02
    # R215 keeps the whole qualification at rest, then ramps under the same late writer.
    expected = [0.]*12+[0.,.25,.25,.50,.50,1.]
    for j,gain in enumerate(expected):
        target = routing._rgb_tabletop_send_pinch(controller,q,q,(.31,1.45),
            recovery=reg,staged=True,prestage=True)
        assert reg.post_scale == gain and target[1] <= .312
        if j == 11:
            assert reg.post_ok==1 and not reg.post_active and reg.post_ramp==12
        out = routing._coarse_final_limits(command,reg,arb,1.45,q,q,hands,hands-.1,angles,np.eye(3),.004)
        assert out[8]<0.
        if not gain:
            assert not np.any(out[12:])
        def delta(a):
            return routing._coarse_grip_delta(a,hands,hands-.1,angles,np.eye(3),.004)
        np.testing.assert_allclose(delta(out),gain*delta(command),atol=1.e-15)
        q = target
    assert reg.post_ok==1 and not reg.post_active and reg.post_ramp==11
    target = routing._rgb_tabletop_send_pinch(controller,q,q,(.23,1.45),
        recovery=reg,staged=True,prestage=True)
    assert reg.index_ceiling==pytest.approx(.93) and target[2]<q[2]


def test_r212_hold_on_falling_or_slip_and_no_reciprocal_unloading():
    rec = routing._TabletopSendRecovery(reactive=True,post_active=True,phase='POST_RESEAT_STABILIZE')
    q = np.array([.27,.312,.85,0.,0.,0.])
    for _ in range(10):
        q=rec.reseat(q,q,(.34,.92),prestage=True)
    assert rec.post_scale == 0. and rec.post_tick==10 and not rec.post_ok
    for load,slip in [(.33,0.),(.34,.0004),(.29,.0004)]:
        q=rec.reseat(q,q,(load,.92),prestage=True,slip_m=slip)
        assert rec.post_scale==0. and rec.post_active and not rec.post_stable
    assert rec.index_step(.001,.91,.82,.82)==0.
    assert rec.index_step(.001,.93,.82,.82)<0.
    rec.post_owned=False
    assert rec.index_step(.001,.55,.82,.82)==.001
    assert rec.index_step(.001,1.8,.82,.82)<0.
    rec.reseat(q,q,(.31,1.),prestage=False)
    assert rec.index_ceiling is None


@pytest.mark.parametrize('start,sign',[(.260,-1),(.405,1),(.26123,-1),(.404,1)])
def test_r212_opposition_stop_reverses_and_rejections_do_not_spend(start,sign):
    q=np.array([start,.312,.85,0.,0.,0.])
    rec=routing._TabletopSendRecovery(reactive=True,phase='RESEAT_THUMB',anchor=start,direction=sign)
    for j in range(2):
        target=rec.reseat(q,q,(0.,.85),prestage=True)
        assert sign*(target[0]-start)<0. and abs(target[0]-start)<=.00350001
        rec.record_search(0. if not j else target[0]-start)
        assert rec.search_steps==j and .260<=target[0]<=.405 and target[1]<=.312
    rec.search_windows=64
    rec.reseat(q,q,(0.,.85),prestage=True)
    assert rec.failed and not rec.exclusive


def test_r212_peg_displacement_never_refunds_and_wait_is_bounded():
    from dh116.rl.routing_belief import PegRestore
    for spent in (.002,.001991):
        r=PegRestore(spent=spent)
        for n in range(12):
            r.visual_step('short_occlusion' if n<6 else 'reobserve_needed',True,3)
            assert not r.exhausted and not r.permit
            r.commit(np.zeros((2,3)))
        assert r.spent==spent and r.visual_waits==12
        r.visual_step('reobserve_needed',True,3)
        assert r.exhausted and not r.permit
    r=PegRestore()
    for n in range(2):
        r.visual_step('short_occlusion',True,3)
        assert r.permit==bool(n)
        r.commit(np.full((2,3),.0001*n))
    spent=r.spent
    r.visual_step('reliable',True,4)
    assert r.windows==r.dropout==r.visual_waits==0 and r.spent==spent>0.
    r.visual_step('short_occlusion',True,3)
    assert not r.permit
    r.visual_step('real_loss',True,3)
    assert not r.permit and r.wait_reason=='negative_evidence'


def test_r212_fresh_peg_staging_votes_only():
    from dh116.rl.routing_belief import PegCrossingBelief
    memory=PegCrossingBelief()
    x=np.array([.0,.175,.67])
    branch=x+np.linspace([0.,-.02,.01],[0.,.02,0.],7)
    seat=dict(passed=True,source='continuous_stereo',depth_margin_m=.004,side_margin_m=.006)
    hands=np.array([[.5,.08,.6],[.52,.38,.65]])
    votes=0
    for tick in range(8):
        memory.observe(tick,x,branch,1,hands)
        fresh=routing._current_coarse_seat(memory,seat,tick,tick if tick!=3 else tick-1)
        votes=votes+1 if fresh else 0
        assert (votes>=4)==(tick==7)
    assert not routing._current_coarse_seat(memory,dict(seat,depth_margin_m=.0039),7,7)
    memory.propagate(8,hands,True)
    assert not routing._current_coarse_seat(memory,seat,8,8)
    diag={}
    assert routing._peg_stereo_branch(PegCrossingBelief(),None,0.,None,None,None,diagnostic=diag) is None
    assert diag['result']=='missing_seed'

def test_r213_transport_votes_rebuild_after_dip_and_stay_asymmetric():
    q = np.array([.33,.312,.80,0.,0.,0.])
    reg = routing._TabletopSendRecovery(reactive=True,post_active=True,phase='POST_RESEAT_STABILIZE')
    scales=[]
    for tick in range(12):
        target = reg.reseat(q,q,(.241,.61),prestage=True)
        assert 0 < target[2]-q[2] <= .00100001 and target[1] <= .312
        assert .85 <= reg.index_ceiling <= .9410001
        scales.append(reg.post_scale)
    assert reg.post_ok == 1 and scales==[0.]*12
    for thumb in (.217,.219,.224,.225,.227):
        reg.reseat(q,q,(thumb,.90),prestage=True)
        assert reg.post_scale==0.
    for _ in range(9):
        reg.reseat(q,q,(.228,.90),prestage=True)
    assert reg.post_scale==1.
    assert reg.index_step(.002,1.10,.80,.80)<0.
    reg.reseat(q,q,(.195,1.),prestage=True)
    assert reg.post_scale==0. and not reg.floor_boost


@pytest.mark.parametrize('weak',[(.219,.86),(.24,.34),(.24,.55)])
def test_r213_unstable_transport_cannot_grant_motion(weak):
    q = np.array([.32,.312,.812,0.,0.,0.])
    reg=routing._TabletopSendRecovery(reactive=True,post_active=True,phase='POST_RESEAT_STABILIZE')
    for _ in range(12):
        reg.reseat(q,q,weak,prestage=True)
        assert not reg.trend_ok and not reg.post_ok
    for i in range(12):
        reg.sample(q,(.23 if i%2 else .26,1.),i*.00001)
        assert not reg.trend_ok


def _r213_peg_fixture():
    p=np.linspace([0.,-.03,1.],[0.,.03,1.],17)
    peg=SimpleNamespace(slot='peg_0',center_m=np.array([0.,0.,.97]),radius_m=.01,
                        half_length_m=.04,pass_side='above')
    w=SimpleNamespace(valid=True,confidence=.9,points_m=p,segment_ids=np.arange(len(p))>=8)
    return p,peg,w


def test_r213_independent_ridges_reacquire_without_shifted_reference_or_gap():
    import base64
    import zlib
    p,peg,w=_r213_peg_fixture()
    memory=routing.PegCrossingBelief()
    memory.roi_center=p[8]+[.05,0.,0.]
    memory.roi_tangent=np.array([1.,0.,0.])
    grips=p[[0,-1]]
    cams=np.array([[[600.,0.,80.,d],[0.,600.,80.,0.],[0.,0.,1.,0.]] for d in (0.,-30.)])
    align=SimpleNamespace(camera_origin=np.zeros(3),depth_bias_m=0.,correct=lambda v:v)
    mask=np.zeros((2,160,160),np.uint8)
    for eye,c in enumerate((80,50)):
        mask[eye,:,c-2:c+3]=255
        mask[eye,:,c-12:c-6]=250
        mask[eye,:,c+6:c+12]=240
    for t in (1,2):
        diag={}
        result=routing._peg_research(memory,peg,.005,mask,cams,align,w,grips,.061,t,diag,False)
        assert result is not None and np.linalg.norm(result[0]-p[8])<1.e-9
        assert memory.independent(t,result[0])==(t==2)
        e=diag['attempts'][0]['eyes'][0]
        assert e['components']==45
        tile=e['mask']
        x,y=tile['xy']
        h,b=tile['shape']
        np.testing.assert_array_equal(np.frombuffer(zlib.decompress(base64.b64decode(tile['zlib_b64'])),
            dtype=tile['dtype']).reshape(h,b),mask[0,y:y+h,x:x+b])
    mask[1,77:83]=0
    assert routing._peg_research(memory,peg,.005,mask,cams,align,w,grips,.061,3,{},False) is None
    assert memory.tick<0 and memory.crossing is None


def test_r213_peg_innovation_and_chirality_protect_reference():
    p,peg,w=_r213_peg_fixture()
    m=routing.PegCrossingBelief()
    hands=p[[0,-1]]
    t=np.array([0.,1.,0.])
    m.register_visual(p[8],t,hands)
    assert m.innovation(p[8]+[.052,0.,0.],t,hands,.2)=='position_innovation'
    assert m.innovation(p[8],[.9,.4,0.],hands,.2)=='tangent_innovation'
    assert m.innovation(p[8]+[.055,0.,0.],t,hands,.061,independent=True)=='material_innovation'
    np.testing.assert_array_equal(m.visual_point,p[8])
    assert routing._peg_local_frame(p+[.037,0.,0.],peg,.005)[1]=='axial_escape'
    bent=p.copy()
    bent[6,1]=-.001
    assert routing._peg_local_frame(bent,peg,.005)[1]=='winding_reversal'
    reversed_tip=p.copy()
    reversed_tip[9:,2]=.96
    assert routing._peg_local_frame(reversed_tip,peg,.005)[0] is None


def test_r213_occlusion_has_bounded_interval_and_never_stages():
    p,peg,w=_r213_peg_fixture()
    m=routing.PegCrossingBelief()
    hands=p[[0,-1]]
    m.observe(1,p[8],p,1,hands)
    w.points_m=np.delete(p,8,axis=0)
    w.segment_ids=np.arange(16)>=8
    diag={}
    routing._peg_fragment_seeds(w,peg,.005,hands,.06001,m,2,diag)
    assert diag['occlusion']=='BOUNDED_OCCLUSION' and m.bound_tick==2
    assert m.propagate(2,hands,True) is not None and m.tick==1
    assert not routing._current_coarse_seat(m,routing._measured_peg_seat(p[8],peg,.005),2,2)
    routing._peg_fragment_seeds(w,peg,.005,hands,.30,m,3,diag)
    assert m.bound_tick!=3 and diag['occlusion']=='unbounded_side_or_cap'
    assert m.propagate(8,hands,True) is None


def test_r214_transport_ripple_and_genuine_trip():
    reg = routing._TabletopSendRecovery(reactive=True, transport=True, ramp_stable=6)
    q = np.array([.31,.312,.8,0.,0.,0.])
    for thumb in [.37,.358,.364,.346,.347,.35,.345,.344]:
        reg.sample(q,(thumb,.93),.002)
        assert reg.post_scale >= .25
    assert reg.post_scale < 1.
    reg.sample(q,(.320,.93),.002)
    assert reg.steep_drop and reg.post_scale == 0.
    for _ in range(8):
        reg.sample(q,(.34,.92),.002)
    assert reg.post_scale == 1.
    reg.sample(q,(.34,.92),.0021)
    assert reg.post_scale == 0.


def test_r214_handback_drive_and_emergency_priority():
    from dh116.rl.routing_belief import SendAnchorDrive
    owner = SendAnchorDrive()
    drive = np.full(6,.8)
    for _ in range(16):
        assert owner.guard(drive-.012,drive,True).tolist()==drive.tolist()
    np.testing.assert_allclose(owner.guard(drive-.024,drive,False),drive-.002)
    owner.sense(12.,[3.,0.,0.,0.,0.],drive)
    assert owner.emergency
    guarded = owner.guard(drive+.01,drive,True)
    assert guarded[1] <= drive[1]-.012 and np.all(guarded<=drive)
    for _ in range(4):
        owner.sense(2.,[.5]*5,drive)
    assert not owner.emergency


def test_r214_select_free_flexors_and_suspend_post():
    from dh116.rl.routing_belief import LeftWrapReseat
    r=LeftWrapReseat()
    q = np.array([.2,.91,1.221,1.218,1.207,1.18])
    hi=np.full(6,1.222)
    load=[1.,0.,0.,0.,0.]
    r.update(q,load,1.,.001,False)
    delta=r.drive_step(q,np.zeros(6),hi,load,reserve=.015)
    assert not delta[:5].any() and delta[5]==pytest.approx(.002)
    reg=routing._TabletopSendRecovery(reactive=True,post_active=True,post_tick=11,
            post_paused=True,phase='POST_RESEAT_STABILIZE')
    for _ in range(6):
        reg.reseat(q,q,(.35,.9),prestage=True)
    assert reg.post_tick==11 and reg.post_windows==6 and reg.post_scale==0.
    assert not reg.force_window and not reg.post_ok


def test_r214_stereo_dilated_gradient_and_real_gap():
    p,peg,_ = _r213_peg_fixture()
    cams=np.array([[[600.,0.,80.,d],[0.,600.,80.,0.],[0.,0.,1.,0.]] for d in (0.,-30.)])
    align=SimpleNamespace(camera_origin=np.zeros(3),depth_bias_m=0.,correct=lambda v:v)
    x=np.arange(160)[None,None,:]-np.array([80.,50.])[:,None,None]
    masks=np.tile((255*np.exp(-.5*(x/8.)**2)).astype(np.uint8),(1,160,1))
    def search():
        return routing._peg_stereo_branch(routing.PegCrossingBelief(),peg,.005,masks,cams,align,
                hypothesis=(p[8],np.array([0.,1.,0.])),continuous=True)
    result=search()
    assert result is not None
    np.testing.assert_allclose(result[0],p[8],atol=.001)
    masks[1,78:83]=0
    assert search() is None


def test_r214_l0_send_preempts_reseat_and_releases_with_hysteresis():
    a=routing.InvariantArbiter()
    q=np.full(6,.9)
    contacts=dict(right_thumb_n=.04,right_index_n=1.,left_total_n=13.,left_loaded_digits=1,
                  left_palm_n=12.2,left_digit_loads_n=[.8,0.,0.,0.,0.])
    for i,palm in enumerate((12.2,6.,2.,2.,2.,2.)):
        contacts['left_palm_n']=palm
        a.sense(stage='thread_send',contacts=contacts,left_q=q,slip=.001,
                material=SimpleNamespace(motion_tier=lambda _: 'ABSOLUTE'),
                stiffness=1.,fallback=False,conflict=False,crossing=None,negative=False,
                memory=routing.PegCrossingBelief(),tick=i,required=True)
        assert a.send_drive.emergency==(i<5)
        if i<5:
            assert a.level==0 and not a.left.active
        if not i:
            target=a.send_drive.guard(q+.025,q,True)
            assert target[1]<=q[1]-.012 and not np.any(target>q)


def test_r214_epipolar_broad_plateau_is_not_a_wire():
    v=np.zeros((15,57),float)
    v[:,9:48]=255.
    profile={}
    curve,reason=routing._peg_ridge_curve(v,np.zeros(2),np.stack(
        (np.full(15,28.),np.arange(15)),axis=1),np.array([1.,0.]),14,np.full(15,6.),profile)
    assert curve is None and reason=='missing_center'
    pair,reason=routing._peg_epipolar_pair(
        [(np.array([u,5.]),np.array([u,35.]),.45) for u in [110.,70.]],{})
    assert pair is None and reason=='disparity_uncertainty'

def _r215_left_tick(arb, tick, palm, thumb, *, q=None, index=0., slip=.001):
    fingers = [thumb, index, 0., 0., 0.]
    contacts = dict(left_total_n=palm+sum(fingers), left_palm_n=palm,
                    left_digit_loads_n=fingers, left_loaded_digits=sum(x>=.03 for x in fingers),
                    right_thumb_n=.45, right_index_n=1.)
    if q is None:
        q = np.array([1.342,.994,1.221,1.221,1.221,1.221])
    arb.sense(stage='thread_send',contacts=contacts,left_q=q,slip=slip,
              material=SimpleNamespace(motion_tier=lambda _: 'ABSOLUTE'),
              stiffness=1.,fallback=False,conflict=False,crossing=np.zeros(3),negative=False,
              memory=routing.PegCrossingBelief(),tick=tick,required=True)
    return contacts


def test_r215_relative_loss_holds_and_reconfirms_without_squeeze():
    arb = routing.InvariantArbiter()
    for t in range(7):
        _r215_left_tick(arb,t,5.,4.7)
    for t in range(7,11):
        _r215_left_tick(arb,t,2.717,2.646)
        if t < 10:
            assert arb.left.reason=='HOLD_VERIFY' and not arb.left.delta.any()
            assert arb.level==1 and not arb.left_wrist_movable
    assert not arb.left.active and arb.left_anchor_held
    assert not arb.left_wrist_movable
    _r215_left_tick(arb,11,.839,.642)
    assert arb.left.active and not arb.left_anchor_held and arb.level==1
    assert arb.left.reason!='HOLD_VERIFY'


def test_r215_loaded_pads_and_empty_palm_do_not_spoof_verification():
    arb = routing.InvariantArbiter()
    for t in range(6):
        _r215_left_tick(arb,t,5.,4.)
    _r215_left_tick(arb,6,5.1,0.)
    assert not arb.left_anchor_held and arb.left.reason!='HOLD_VERIFY'
    _r215_left_tick(arb,7,12.,.5)
    assert arb.send_drive.emergency and arb.level==0
    assert arb.send_drive.guard(np.ones(6),np.ones(6),True)[1]<.99


def test_r215_saturated_free_fingers_release_reclose_without_early_abort():
    arb = routing.InvariantArbiter()
    lo,hi = routing.active_limits()
    q = hi.copy()
    q[:2] = [1.35,1.01]
    start = q.copy()
    deltas = []
    for t in range(16):
        c = _r215_left_tick(arb,t,.839,.642,q=q)
        step = arb.left.drive_step(q,lo,hi,c['left_digit_loads_n'],reserve=.015).copy()
        assert not arb.left.failed and arb.level==1 and not arb.held
        assert not step[:2].any() and abs(step).max()<=.00200001
        q+=step
        assert np.all(q<=hi+1e-12) and np.min(q-start)>=-.00800001
        deltas.append(step)
    assert np.min(deltas)<0. and np.max(deltas)>0.
    for t in range(16,20):
        _r215_left_tick(arb,t,3.,2.,q=q)
    assert arb.left_anchor_held and not arb.left.active


def test_r215_thumb_preload_is_local_and_does_not_move_loaded_neighbors():
    arb = routing.InvariantArbiter()
    lo,hi = routing.active_limits()
    q = hi.copy()
    q[:2] = [1.34,.97]
    c = _r215_left_tick(arb,0,1.5,.71,q=q,index=1.1)
    step = arb.left.drive_step(q,lo,hi,c['left_digit_loads_n'],reserve=.015)
    assert 0.<step[1]<=.001 and step[2]==0. and q[1]+step[1]<=1.01
    _r215_left_tick(arb,1,1.5,.73,q=q,slip=.0066)
    assert arb.left.failed and not arb.left.delta.any()


def test_r215_k3_inherits_executed_opposition_and_guards_l3():
    from dh116.rl.routing_handoff import AdmittanceFingerController
    drive = np.array([.153793,.312,.795,0.,0.,0.])
    previous = drive.copy()
    previous[0] = .260
    reg = routing._TabletopSendRecovery(reactive=True)
    reg.bind_drive(drive)
    ctrl=AdmittanceFingerController()
    for th in (.913,.389):
        goal=routing._rgb_tabletop_send_pinch(ctrl,previous,drive,(th,2.16),
             recovery=reg,staged=True,prestage=True)
        assert abs(goal[0]-drive[0])<=.00350001
        previous=goal
    assert reg.steep_drop and reg.post_scale==0.
    arb=routing.InvariantArbiter(active_send=True,level=3,held=True,peg='reliable',tier='ABSOLUTE')
    out=routing._coarse_final_limits(np.ones(24),reg,arb,2.16,drive,drive,
                     np.zeros((2,3)),np.zeros((2,3)),np.zeros((2,3)),np.eye(3),.004)
    assert not np.any(out[12:]) and abs(out[6]/30)<=.00350001
    reg.phase='RESEAT_THUMB'
    q=reg.reseat(drive,drive,(0.,1.),prestage=True)
    assert .150<=q[0]<=.158 and q[1]<=.312


def test_r215_b4_boost_never_opens_and_post_ramp_follows_qualification():
    q=np.array([.265,.312,.789877,0.,0.,0.])
    measured=q.copy()
    measured[2]=.785394
    reg=routing._TabletopSendRecovery(reactive=True,post_active=True,phase='POST_RESEAT_STABILIZE')
    reg.bind_drive(q)
    for th in [.315]*8+[.314814,.306363,.309173,.314499]:
        target=reg.reseat(q,measured,(th,.54),prestage=True)
        assert target[2]==q[2] and reg.post_scale==0.
    assert reg.post_ok==1 and not reg.post_active
    assert 0.<reg.index_step(-.003,.54,.785,.786)<=.001
    assert reg.index_step(.001,2.,.785,.786)<0.
    scales=[]
    for _ in range(6):
        reg.sample(measured,(.315,.60),0.)
        scales.append(reg.post_scale)
    assert scales==[0.,.25,.25,.50,.50,1.]
    reg.sample(measured,(.291,.6),0.)
    assert reg.post_scale==0.


def test_r215_trend_tolerance_does_not_admit_noise_or_real_losses():
    q=np.array([.27,.312,.80,0.,0.,0.])
    for forces in ((.31,.298,.307,.304),(.32,.29,.31,.32),(.31,.314,.31,.31),(.07,)*4):
        reg=routing._TabletopSendRecovery(reactive=True,post_active=True,phase='POST_RESEAT_STABILIZE')
        for th in forces:
            reg.sample(q,(th,.8),.001)
        assert not reg.trend_ok



def test_r216_predictive_dual_pad_soft_vs_arrest():
    q=np.array([.28,.312,.79,0.,0.,0.])
    def observed(samples):
        reg=routing._TabletopSendRecovery(reactive=True,prestage=True,transport=True,
                                          ramp_stable=6,soft_eligible=True)
        for th,idx in samples:
            reg.sample(q,(th,idx),.001)
        return reg
    reg=observed([(.5229,1.1759),(.4924,1.1759),(.4703,1.0391)])
    assert reg.steep_drop and not reg.hard_arrest and .25<=reg.post_scale<=.5
    reg.sample(q,(.469,1.03),.001)
    assert reg.post_scale>=.25
    for s in [[(.422,1.254),(.423,.852),(.39628,.78881)],
              [(.231,1.),(.24056,.99),(.21683,1.005)],
              [(.70,1.),(.51,.99),(.35,1.)]]:
        reg=observed(s)
        assert reg.hard_arrest and reg.post_scale==0.
    reg=observed([(.52,1.),(.5,1.),(.48,1.)])
    reg.sample(q,(.454,1.),.0015)
    assert reg.hard_arrest


def test_r216_verify_excess_and_weak_index_share_one_target():
    q=np.array([.267,.312,.756912,0.,0.,0.])
    reg=routing._TabletopSendRecovery(phase='VERIFY',reactive=True,exclusive=True,prestage=True)
    for t,i in ((.22929,.96636),(.23708,1.0886)):
        reg.sample(q,(t,i),.001)
        d=reg.index_step(0.,i,q[2],q[2]-.004)
        assert -.0006<=d<=-.0003
        assert reg.index_step(d,i,q[2],q[2]-.004)==d
    reg.sample(q,(.231,.53),.001)
    assert 0.<reg.index_step(0.,.53,.75,.75)<=.001
    assert reg.index_step(0.,.53,.753,.75)==0.
    assert reg.index_step(-.0035,3.8,.75,.749)<=-.0035


def test_r216_stopped_wrap_uses_only_bounded_opposition():
    from dh116.rl.routing_belief import LeftWrapReseat
    r=LeftWrapReseat()
    lo,hi=routing.active_limits()
    q=np.array([1.35,1.01,*([np.deg2rad(70.)]*4)])
    start=q.copy()
    for k in range(15):
        r.update(q,[1.4,0.,0.,0.,0.],1.55,.001,False)
        if r.failed:break
        dq=r.drive_step(q,lo,hi,[1.4,0.,0.,0.,0.],reserve=.015)
        assert abs(dq[0])<=.001 and not dq[1:].any()
        q=q+dq
        assert abs(q[0]-start[0])<=.00400001
    assert 0<k<14 and r.failed and r.reason=='preload_no_gain'


def test_r216_restore_independent_event_and_lifetime_limits():
    from dh116.rl.routing_belief import PegRestore
    r=PegRestore(spent=.00195)
    def step(tick,evidence):
        r.visual_step(evidence,True,3,fresh=evidence=='reliable',tick=tick)
        if not r.exhausted:r.commit(np.zeros((2,3)))
    for tick in range(1,13):step(tick,'short_occlusion')
    step(13,'reliable')
    step(13,'reliable')
    assert r.windows==12 and r.wide_search
    step(14,'reliable')
    assert r.windows==0 and r.wide_search and r.spent==.00195
    for t in range(15,170):
        step(t,'reliable' if t%4>=2 else 'short_occlusion')
        if r.exhausted:break
    assert r.exhausted and r.wait_reason=='global_timeout' and r.spent==.00195


def test_r216_peg_depth_independent_samples_and_floor():
    track=routing._PegDepthTrack()
    for tick in (1,1,2,3,4):
        bound=track.lower(tick,.005,.001,.0003,0.)
    assert len(track.samples)==4 and .002<bound<.005
    assert track.lower(5,-.0001,.001,.0003,0.)<0.
    assert not track.samples
    assert track.lower(6,.003,.0002,.001,0.)<.002
    assert track.lower(7,.003,.0002,.0002,.002)<.002


def test_r216_peg_extension_cannot_cross_mask_gap():
    a=np.zeros((50,70),np.uint8)
    a[18:32]=240
    a[:,35:38]=0
    pix=np.array([[20.,25.],[25.,25.],[30.,25.]])
    line=routing._peg_extend_supported(a,np.zeros(2),pix,6.)
    assert line[:,0].max()<35 and line[:,0].min()<20



def test_r217_hold_verify_two_pad_statistics_and_restart():
    arb = routing.InvariantArbiter()
    for t,total in enumerate([12.,12.,12.,5.903,8.606,7.053,9.822,6.869]):
        _r215_left_tick(arb,t,.45*total,.55*total-.83,index=.83)
    assert arb.left.reason=='held_verified' and arb.left.restart==3
    assert not arb.left.active and arb.left_anchor_held and not arb.left_wrist_movable
    a=np.zeros(24)
    a[15:18]=1.
    reg=SimpleNamespace(post_scale=1.,hard_arrest=False,executed_drive=None,index_step=lambda *args:0.)
    poses=np.zeros((2,3))
    out=routing._coarse_final_limits(a,reg,arb,1.,np.zeros(6),np.zeros(6),poses,poses,poses,np.eye(3),.001)
    np.testing.assert_allclose(out[15:18],.25)
    assert not out[12:15].any()
    _r215_left_tick(arb,8,12.01,2.,index=.83)
    assert arb.level==0 and arb.send_drive.emergency


def test_r217_hold_verify_degradation_is_not_a_statistical_release():
    from dh116.rl.routing_belief import LeftWrapReseat
    for seq in ([8.,7.,6.,6.], [7.,7.,10.,6.]):
        hold=LeftWrapReseat()
        for i,total in enumerate(seq):
            hold.update(np.ones(6),[total*.5-.8,.8,0,0,0],total*.5,.001,i>0,
                        relative=i==0,hold_sample=(i,total,.001,True))
        assert hold.active and not hold.failed and hold.restart==0
        assert hold.reason=='preload_required' and hold.stationary
        hold.update(np.ones(6),[1.,.4,0,0,0],1.,.001,False)
        assert hold.reason=='close' and hold.active
    hold.hold_samples=[(i,7.,.001,True) for i in range(4)]
    assert hold._verified_wrap()
    for last in [(3,7.,.0011,True),(3,7.,.001,False),(4,7.,.001,True)]:
        hold.hold_samples[-1]=last
        assert not hold._verified_wrap()


def test_r217_pair_fk_compensation_and_fixed_left():
    wrists=np.array([[.5,.18,.54],[.51,.32,.55]])
    pockets=wrists+np.array([.03,-.04,.09])
    angles=np.array([[.2,-.3,.5],[.1,.3,-.4]])
    command=np.zeros(24)
    command[18:]=[.12,.03,.04,.03,.15,.1]
    delta=np.array([[0.,.0006,0.],[0.,-.0003,-.001]])
    for gains in [(1.,.5),(.5,1.),(0.,1.)]:
        pair=routing._coarse_pair(command,delta,gains,pockets,wrists,angles,np.eye(3),.003)
        for factor in (1.,.5,.25):
            actual=routing._coarse_executable(pair,factor,delta*np.array(gains)[:,None],
                                              pockets,wrists,angles,np.eye(3),.003)
            grip=routing._coarse_grip_delta(actual,pockets,wrists,angles,np.eye(3),.003)
            np.testing.assert_allclose(grip,factor*delta*np.array(gains)[:,None],atol=1.e-14)
        if gains[0]==0.:
            assert not pair[12:15].any() and not pair[18:21].any()


def test_r217_peg_core_guard_and_uncertainty_tracking():
    x=np.zeros((15,3))
    x[:,1]=np.linspace(-.044,.044,15)
    axis=np.array([0.,1.,0.])
    assert routing._peg_core_supported(x,np.zeros(3),axis,0.,True)
    assert not routing._peg_core_supported(x,np.zeros(3),axis,0.,False)
    x[7,0]=.046
    assert not routing._peg_core_supported(x,np.zeros(3),axis,0.,True)
    tracks={}
    for tick in range(1,9):
        point=np.array([.45,.17,.66])
        key=routing._peg_depth_key(tracks,tick,point,axis,.005)
        track=tracks.setdefault(key,routing._PegDepthTrack())
        lower=track.lower(tick,.005,.0002,.0005,.003,point=point,axis=axis,exposure=(tick,tick))
        assert lower < .002
    assert len(track.samples)==6
    assert routing._peg_depth_key(tracks,9,point+.01,axis,.005)!=key
    assert routing._peg_depth_key(tracks,9,point,-axis,.005)!=key


def test_r217_peg_directional_is_continuity_only():
    from dh116.rl.routing_belief import PegRestore
    state=PegRestore(windows=6,visual_waits=2,spent=.001)
    for tick,value in enumerate(['reliable','directional','reliable','reliable']):
        state.visual_step(value,True,3,fresh=value=='reliable',tick=tick,branch_fresh=True)
        if tick<3:
            assert state.visual_waits==2 and state.clear_votes<2
    assert state.branch_frames==4 and state.clear_votes==2
    assert not state.visual_waits and state.spent==.001
    assert not routing._current_coarse_seat(SimpleNamespace(tick=2,reason='measured',segment=True,
        margin_pending=False),dict(passed=True,source='continuous_stereo',depth_margin_m=.00396,
                                   side_margin_m=.01),2,2)


def test_r217_prior_slot_and_independent_retry(monkeypatch):
    m = routing.PegCrossingBelief()
    m.roi_center = np.array([.53,.18,.74])
    m.roi_tangent = np.array([0.,1.,0.])
    seeds = [(m.roi_center+d, m.roi_tangent) for d in (.01,.02)]
    monkeypatch.setattr(routing,'_peg_fragment_seeds',lambda *a:list(seeds))
    seen = []
    def observe(*args, **kw):
        seen.append(kw['hypothesis'])
        kw['diagnostic']['result']='no_continuous_pair'
    monkeypatch.setattr(routing,'_peg_stereo_branch',observe)
    peg=SimpleNamespace(center_m=m.roi_center,half_length_m=.04,radius_m=.01,pass_side='above')
    align=SimpleNamespace(camera_origin=np.zeros(3),depth_bias_m=0.)
    assert routing._peg_research(m,peg,.005,None,np.zeros((2,3,4)),align,None,np.zeros((2,3)),
                                 .4,1,{},False,continuous=True,active=True) is None
    assert len(seen)==2 and seen[0] is None and seen[1] is seeds[0]


def test_r217_continuous_pair_rejects_gaps_and_unrectified_images():
    m = routing.PegCrossingBelief()
    p = np.linspace([0.,-.03,1.],[0.,.03,1.],17)
    m.observe(1,p[8],p,0,np.zeros((2,3)))
    cameras=np.array([[[600.,0.,80.,d],[0.,600.,80.,0.],[0.,0.,1.,0.]] for d in (0.,-30.)])
    peg = SimpleNamespace(slot='peg_0',center_m=np.array([0.,0.,.97]),radius_m=.01,
                          half_length_m=.04,pass_side='above')
    align=SimpleNamespace(camera_origin=np.zeros(3),depth_bias_m=0.,correct=lambda v:v)
    mask=np.zeros((2,160,160),np.uint8)
    mask[0,50:110,77:84]=255
    mask[1,50:110,47:54]=255
    def observe():
        diag={}
        out=routing._peg_stereo_branch(m,peg,.005,mask,cameras,align,continuous=True,
                                        diagnostic=diag,active=True)
        return out,diag
    out,diag=observe()
    assert out is not None, diag.get('result')
    assert len(diag['eyes'])==2
    routing._finish_peg_masks(dict(attempts=[diag]))
    assert all('zlib_b64' in e['mask'] and '_tile' not in e for e in diag['eyes'])
    mask[0,78:82]=0
    assert observe()[0] is None
    cameras[1,1,3]=.03
    assert observe()[1]['result']=='unrectified'


def test_r217_scale_order_with_native_distance_and_shared_fp64_checks():
    """Constructed scene only. Never count this as a historical lane replay."""
    from dh116.physics.bore import BoreSpec
    from dh116.rl.routing_mpc import NativeRightWristGuard
    from functools import partial
    radius=.005
    x=np.array([.55,.175,.72])
    hands=np.array([[.518,.071,.65],[.511,.379,.607]])
    peg=SimpleNamespace(slot='peg_0',center_m=np.array([.53,.175,.59]),radius_m=.01,
                        half_length_m=.04,pass_side='above')
    segment=np.linspace(x-[0.,.03,0.],x+[0.,.03,0.],15)
    seat=dict(measured_pockets_m=hands,peg=routing._measured_peg_seat(x,peg,radius),peg_reversed=False,
              peg_root_sign=-1.,peg_escape_sign=1.)
    material=SimpleNamespace(registered_s=.55,filtered_s=.55,lower_span=.36,station_interval=(.554,.57))
    expert=SimpleNamespace(ledger=SimpleNamespace(material=material,right_station_m=.91,station_ambiguous=True,
        current_left_anchor_slip_m=.001),wire_length_m=1.,wire_radius_m=radius,anchor_rot=np.eye(3),
        _rgb_tabletop_effective_left_station=lambda:.55,rgb_tabletop_prestage_audit=seat,
        completed_pegs=['peg_0'],rgb_coarse_left_ok=True,rgb_coarse_plan=SimpleNamespace(holding=False),
        tr_arbiter=SimpleNamespace(level=3,constrained_motion=True,restore=SimpleNamespace(permit=False),
            tier='LOCAL_CONSERVATIVE',active_send=True,left_wrist_movable=True),
        rgb_peg_segment=segment,rgb_coarse_nodes=segment)
    angles=np.zeros((2,3))
    rate=.25
    command=np.zeros(24)
    command[12:18]=np.array([0.,.0006,0.,0.,-.00027,-.00117])/(rate*routing.DT_CTRL)
    mesh=dict(origin=np.full(3,-.001),spacing=.001,values=-np.ones((3,3,3)))
    fixture=dict(mesh,static_pose=(np.zeros(3),np.array([0.,0.,0.,1.])))
    def run(poses,bore):
        checked=[]
        guard=NativeRightWristGuard([mesh],[fixture],[bore],radius,refine_fixtures=True)
        def verify(side,action,pred,**kw):
            checked.append((side,kw.get('_skip_shared_wire',False)))
            assert pred.dtype==np.float64 and kw.get('penetration_limit_m',.00015)==.00015
            return guard.verify(action,pred,nodes=segment,right_mesh_poses=poses[side],
                       q=np.zeros((2,6)),pos=hands if side else hands[::-1],angles=angles,
                       q_low=-np.ones(6),q_high=np.ones(6),anchor_pos=hands[side],anchor_rot=np.eye(3),
                       mount_limit=1.,wrist_rate=rate,angular_limit=1.,bore_axis=np.eye(3)[1],
                       spatial=True,**kw)
        def shield(action,guard,stations=(.55,.91)):
            return routing._rgb_route1_shield(action,segment,np.zeros_like(segment),hands,stations,
                       np.linspace(.55,.91,15),rate,guard,angles=angles,anchor_rot=np.eye(3),grip_pockets=hands)
        log={}
        action,reason=routing._certify_coarse_command(expert,{},dict(peg_0=peg),command,shield,
                 (partial(verify,1),partial(verify,0)),None,True,rate,hands,angles,log)
        return action,reason,log,checked
    poses=[np.array([[*p,1.,0.,0.,0.]]) for p in hands]
    bore=BoreSpec((.51,.48,.58))
    action,reason,log,checked=run(poses,bore)
    assert reason is None and checked==[(1,False),(0,True)], (reason,log,checked)
    assert [v['alpha'] for v in log['coarse_pairs']]==[(1.,1.),(1.,.75),(1.,.5)],log
    np.testing.assert_allclose(action[12:18],command[12:18]*[1.,1.,1.,.5,.5,.5],atol=1.e-12)
    for i in range(2):
        bad=poses.copy()
        bad[i]=np.empty((0,7))
        failed,why,_,_=run(bad,bore)
        assert 'missing_native_geometry' in why and not failed.any()
    failed,why,_,_=run(poses,BoreSpec((.54,.175,.72)))
    assert why=='native_bore_sweep' and not failed.any()


def _r218_sense(m,t,h=.008,*,sigma=.0005,valid=True,opposite=False,fresh=True):
    m.observation=dict(tick=t,exposure=(t,),fk=np.zeros((2,3)),depth=h,side=.015,
                       sigma=sigma,topology=valid,opposite=opposite)
    state=m.classify(t,held=True,slip=0.,visual=fresh,negative=opposite)
    if state=='VISUAL_CONFIRMED':
        line=np.linspace([0.,-.03,.02],[0.,.03,.02],11)
        m.observe(t,line[5],line,1,np.zeros((2,3)))
    return state


def test_r218_outlier_cannot_reset_anchor_or_vote_at_stage():
    m=routing.PegCrossingBelief(continuous=True)
    for t in [1,2]:
        assert _r218_sense(m,t)=='VISUAL_CONFIRMED'
    assert _r218_sense(m,3,-.003,sigma=.005,fresh=False)=='RETENTION_CERTIFIED'
    assert m.anchor_tick==2 and not m.immediate_stop
    assert not routing._current_coarse_seat(m,dict(passed=True,source='continuous_stereo',
        depth_margin_m=.008,side_margin_m=.015),3,3)
    assert _r218_sense(m,4,valid=False,fresh=False)=='REOBSERVE_REQUIRED'
    assert _r218_sense(m,5,-.008,fresh=False)=='REOBSERVE_REQUIRED'
    assert m.immediate_stop
    assert _r218_sense(m,6,-.008,fresh=False)=='REOBSERVE_REQUIRED'
    assert _r218_sense(m,7,-.008,fresh=False)=='LOSS_CONFIRMED'
    assert _r218_sense(m,8)=='LOSS_CONFIRMED'


def test_r218_opposite_side_stops_immediately_and_loss_latches():
    m=routing.PegCrossingBelief(continuous=True)
    _r218_sense(m,1)
    assert _r218_sense(m,2,opposite=True)=='REOBSERVE_REQUIRED' and m.immediate_stop
    assert _r218_sense(m,3,opposite=True)=='LOSS_CONFIRMED'


def test_r218_retention_caps_and_no_single_vote_refund():
    m=routing.PegCrossingBelief(continuous=True)
    _r218_sense(m,1)
    for t in range(2,26):
        assert _r218_sense(m,t,fresh=False)=='RETENTION_CERTIFIED'
    assert _r218_sense(m,26,fresh=False)=='REOBSERVE_REQUIRED'
    m.degraded_m=.012
    _r218_sense(m,27)
    assert _r218_sense(m,28,fresh=False)=='REOBSERVE_REQUIRED'
    assert m.degraded_m==.012
    _r218_sense(m,29)
    _r218_sense(m,30)
    assert not m.degraded_m and not m.degraded_age


def test_r218_split_feedback_and_nonrefundable_caps():
    from dh116.rl.routing_belief import PegRestore
    p=PegRestore(split=True)
    hold=np.zeros((2,3))
    for t in range(24):
        p.plan('reobserve_needed',True,3,False,t)
        p.settle(t,hold,'reobserve_needed','left_native_fixture_sdf',preempted=t<12)
    assert (p.preemptions,p.sdf_refusals,p.visual_waits,p.lifetime)==(12,12,0,0)
    for t in range(24,29):
        p.plan('directional',True,3,False,t)
        assert p.permit
        p.settle(t,np.array([[-.0004,0.,0.],[0.,0.,0.]]),'directional')
    for t in [29,30]:
        p.plan('reliable',True,4,True,t)
    assert p.spent==pytest.approx(.002) and p.windows==0 and p.lifetime==5
    for t in range(31,43):
        p.plan('directional',True,3,False,t)
        assert not p.permit
        p.settle(t,hold,'directional')
    p.plan('directional',True,3,False,43)
    assert p.exhausted and p.wait_reason=='visual_timeout'


@pytest.mark.parametrize('counter,limit',[('windows',24),('lifetime',64)])
def test_r218_recovery_limits(counter,limit):
    from dh116.rl.routing_belief import PegRestore
    p=PegRestore(split=True)
    setattr(p,counter,limit)
    p.plan('directional',True,3,False,10)
    assert p.exhausted and not p.permit


def test_r218_uncertain_cone_uses_same_noise_and_floor():
    x=np.array([.032,.175,.72])
    peg=SimpleNamespace(center_m=np.array([0.,.175,.59]),radius_m=.01,half_length_m=.04,pass_side='above')
    seg=np.linspace(x-[0.,.03,0.],x+[0.,.03,0.],15)
    def check(dx,dz=0.,u=.0005):
        move=np.array([[dx,0.,dz],[0.,0.,0.]])
        return routing._branch_certificate(seg,x,peg,.005,move,u,True,True,{},.00025)
    assert check(-.0001) is not None
    assert check(.0001) is None and check(-.0001,.0001) is None
    assert check(-.0001,u=.0019) is None


def test_r218_post_extension_only_stationary_recovering():
    q=np.array([.39,.312,.777,0.,0.,0.])
    for failure in ('thumb','slip','index','cap','settled'):
        reg=routing._TabletopSendRecovery(reactive=True,post_active=True,post_tick=16,
                                         phase='POST_RESEAT_STABILIZE')
        for j in range(4):
            reg.reseat(q,q,(.33+.035*j,.77-.05*j),prestage=True)
            assert reg.post_scale==0.
        assert reg.post_tick==20 and reg.post_active
        if failure=='cap':
            for j in range(8):
                reg.reseat(q,q,(.47+.03*j,.56-.02*j),prestage=True)
            assert reg.failed and reg.post_tick==28
        elif failure=='settled':
            for _ in range(4):
                reg.reseat(q,q,(.45,.60),prestage=True)
                if reg.post_ok:break
            assert reg.post_ok==1 and not reg.failed
        else:
            reg.reseat(q,q,(.3 if failure=='thumb' else .48,.80 if failure=='index' else .58),
                       prestage=True,slip_m=.0001 if failure=='slip' else 0.)
            assert reg.failed


def test_r218_rising_index_brake_never_masks_unload():
    reg=routing._TabletopSendRecovery(reactive=True,prestage=True,post_active=True,index_rate=.24)
    assert reg.index_step(.001,.72,.78,.78)<0.
    assert reg.index_step(-.002,.72,.78,.78)==-.002


def test_r219_hysteresis_holds_no_authority():
    auth = routing.TipAuthority()
    auth.sense(0,(.32,.5),0.)
    auth.reference = (0.,0.,1.)
    for tick in (1,2):
        auth.sense(tick,(.32,.46),0.)
        assert auth.tier=='weak' and auth.hard and auth.reference and not auth.authorized
    auth.sense(3,(.32,.46),0.)
    assert auth.tier=='lost' and auth.reference is None
    auth.sense(4,(.077,2.),0.)
    assert auth.tier=='lost'
    auth.sense(5,(.23,.41),0.)
    assert auth.tier=='lost'


def test_r219_baseline_epoch_and_no_fk_renewal():
    auth = routing.TipAuthority()
    p=[.5,.4,.6]
    row=dict(verified_local=True,trusted=True,local_validated=True,local_observation_m=p,
             optical_age=0,pairs=[dict(corrected_m=p,baseline_m=.0007)])
    for tick in range(5):
        auth.sense(tick,(.33,1.),0.)
        assert not auth.verify(tick,1,dict(row,tick=tick),np.zeros(3))
    grip=np.array([0.,0.,.0007])
    auth.sense(5,(.33,1.),0.)
    assert auth.verify(5,1,dict(row,tick=5),grip)
    for tick in range(6,13):
        auth.sense(tick,(.33,1.),0.)
        assert auth.verify(tick,1,dict(row,tick=tick,continuation=True,local_validated=False),
                           grip)==(tick<=11)
    auth.sense(13,(.33,1.),0.)
    assert not auth.verify(13,2,dict(row,tick=13),np.zeros(3))
    assert auth.recertifications==1


def test_r219_staged_forecast_and_final_override():
    auth = routing.TipAuthority()
    cmd=np.zeros(24)
    cmd[16]=.1
    for tick,i in enumerate([.877,.423,.134]):
        auth.sense(tick,(.284,i),0.)
        assert not routing._fine_wrist_allowed(auth,tick,cmd,np.eye(3)[1],probe_ok=True)
    assert auth.hard and auth.forecast[1]<0.
    auth.sense(3,(0.,2.),0.)
    assert not routing._fine_wrist_allowed(auth,3,cmd,np.eye(3)[1],safety=True)


def test_r219_observation_budget_and_actual_fk():
    obs=routing._TabletopObservation()
    axis=np.eye(3)[1]
    fk=np.zeros(3)
    steps=[]
    for tick in (0,1,2,20,21,22):
        step=obs.request(tick,dict(local_crop=True,tick=tick,fk_baseline_m=0.),axis)
        steps.append(np.linalg.norm(step))
        cmd=np.zeros(24)
        cmd[15:18]=step
        obs.execute(tick,cmd,1.,axis)
        if tick==0:
            obs.start_fk,obs.start_tick=fk.copy(),tick
        fk+=step
        if tick==1:
            assert obs.measure(2,fk,False)['ready']
    assert obs.spent==pytest.approx(.002) and steps[-1]==pytest.approx(.00025)
    assert obs.request(60,dict(local_crop=True,tick=60,fk_baseline_m=0.),axis) is None


def test_r219_dual_guard_and_margin(monkeypatch):
    obs=routing._TabletopObservation(remaining=3)
    obs.material=routing.MaterialState()
    obs.material.register(.3,.7)
    obs.crossing=np.array([0.,.2,.1])
    peg=SimpleNamespace(center_m=np.array([0.,.2,.07]),half_length_m=.06,radius_m=.005,
                        pass_side='above',slot='peg_0')
    trace=dict(grip_centers_m=[[0.,0.,.1],[0.,.39,0.]],material_span=400.,left_station=300.,right_station=700.)
    axis=np.eye(3)[1]
    def shield(cmd,guard,stations):
        x=np.array([[0.,.1,.1],[0.,.3,.1]])
        return cmd,guard(cmd,x)
    calls=[]
    def check(*args,**kw):
        calls.append(kw['penetration_limit_m'])
        return 'left_native_fixture_sdf'
    monkeypatch.setattr(routing,'_verify_spatial_routing_action',check)
    log={}
    args=(obs,.00035*np.eye(3)[2],np.zeros(24),.003,axis,trace,peg,.005,shield,(check,check))
    cmd,reason=routing._certified_probe_set(*args,log)
    assert calls and max(calls)<=.00015 and reason and not cmd.any()
    assert log['candidates'][0]['scales'][0]['predicted_crossing_m']
    monkeypatch.setattr(routing,'_verify_spatial_routing_action',lambda *a,**kw:None)
    cmd,reason=routing._certified_probe_set(*args,{})
    assert not reason and cmd[17]>0. and np.count_nonzero(cmd)==1
    reasons=routing._observation_geometry(np.array(trace['grip_centers_m']),.003*cmd[15:18],
        obs.crossing,obs.crossing,obs.crossing+[.001,0.,0.],obs.material.station_interval,peg,.005)
    assert 'margin_decrease' in reasons


def test_r219_score_contact_centers():
    data=routing._score_send_geometry(np.eye(3),np.array([0.,.5,1.]),
        [(0,0,1.),(1,0,3.),(2,1,4.)],['left.a','right.b'],np.eye(3)[:2],1,None)
    assert data['centers'][0]['station_m']==.375
    assert data['centers'][1]['interval_m']==[1.,1.]

def test_r220_two_tiers_and_snap_inhibit():
    r = routing.UpstreamGraspRecovery()
    q = np.zeros((2,6))
    q[1,1:3] = [.04,.735]
    for w in range(5):
        r.begin(w,q)
        r.power(.0182-.00002*w,[.008,.009],(1.18,1.2),False,.1,False)
    assert r.tier==1 and not r.charged
    measured=q[1]-.009
    out=r.power_target(q[1],measured,[1.18,1.2],[.05,.75])
    assert np.all(out[1:3]>=measured[1:3]) and np.all(out[1:3]<q[1,1:3])
    r.begin(5,q)
    assert r.power(.018,[0,0],(.38,.46),False,.2,False)==2
    r.begin(6,q)
    assert not r.power(.018,[0,0],(.01,.02),False,.2,False)
    r.begin(7,q)
    assert not r.power(.040,[0,0],(.01,.02),True,3.,False,.004)
    np.testing.assert_allclose(r.left_guard(q[0]-.03,q[0],5.25,False),-.002)
    np.testing.assert_allclose(r.left_guard(q[0]-.03,q[0],5.25,True),-.03)


def test_r220_terminal_guard_rejects_old_or_split_observations():
    r=routing.UpstreamGraspRecovery()
    p=np.arange(6)[:,None]*np.array([[.002,.004,-.008]])
    ids=np.zeros(6,dtype=int)
    assert r.match_flank((p,ids),p,ids)
    assert not r.match_flank((p,ids),p,np.arange(6)//2)
    assert not r.match_flank((p,ids),p+.04,ids)
    a=np.array([0.,0.,.20])
    r.template=[(p,ids)]
    r.begin(10,np.zeros((2,6)))
    r.confirm_flank(9,p,ids,p[-1],a,.35)
    assert r.fresh(a,p[-1]) is None
    r.confirm_flank(10,p,ids,p[-1],a,.35)
    assert r.fresh(a,p[-1])=='guarded_arc'
    r.begin(27,np.zeros((2,6)))
    assert r.fresh(a,p[-1]) is None


def test_r220_index_bidirectional_and_precommit():
    r=routing.UpstreamGraspRecovery()
    q=np.array([.3,.27,.755,0.,0.,0.])
    r.begin(1,np.stack([q,q]))
    for i in (2.60,4.50,6.51,14.0):
        target=r.index_target(q+.01,q,[.145,i])
        assert target[2]<=q[2] and target[1]<=.312
        if i>=4.5:
            assert target[2]<q[2] and target[1]>=q[1]
    r.terminal([.15,7.],'stereo',np.eye(3)[0],1.,True,True)
    assert r.long_deadline and r.used['terminal']==1
    r.terminal([.18,.33],None,np.eye(3)[0],1.,True,True)
    assert r.long_deadline


def test_r220_diverse_and_nonrefundable():
    r=routing.UpstreamGraspRecovery()
    steps=[]
    for k in range(80):
        r.begin(k,np.zeros((2,6)))
        r.terminal([.01,.81],None,np.eye(3)[1],1.,True,True)
        if r.micro is not None:
            d=np.linalg.norm(r.micro)
            assert d<=.00035
            steps.append(r.micro.copy())
            r.finish(None,d)
            assert r.travel<=.0040000001
    assert steps[0]@steps[-1]<0
    assert r.used['terminal']==72 and r.exhausted
    for skill in ('lift','power'):
        for k in range(80):
            r.begin(k,np.zeros((2,6)))
            r.charge(skill,'test')
    assert sum(r.used.values())==144


def test_r220_lift_extension_requires_progress_and_derating():
    r=routing.UpstreamGraspRecovery()
    r.used['lift']=36
    r.recent=[.2,.3,.4]
    r.begin(1,np.zeros((2,6)))
    r.on_lift((.06,.65),False,False,np.eye(3)[1],True)
    assert r.extension==1
    r.begin(2,np.zeros((2,6)))
    r.on_lift((.01,.65),False,False,np.eye(3)[1],True)
    assert r.exhausted=='lift_no_progress'
    result=[]
    for k in range(6):
        r.begin(3+k,np.zeros((2,6)))
        r.on_lift((.40,1.),True,True,np.eye(3)[1],True)
        result.append(r.scale)
    assert result==[.25,.25,.5,.5,1.,1.]


def test_r220_sweep_must_check_both_and_fail_closed():
    checked=[]
    class Guard:
        centers=np.zeros((1,3))
        radii=np.array([.020])
        def verify(self, command, forecast, **kw):
            assert forecast.dtype==np.float64 and kw['penetration_limit_m']==.00015
            checked.append(kw.get('_skip_shared_wire',False))
            return 'collision' if self is guards[0] else None
    guards=(Guard(),Guard())
    start=np.array([[0.,0.,.50],[.35,0.,.50]])
    link=np.column_stack((start, np.tile([1.,0.,0.,0.],(2,1))))[:,None,:]
    cmd=np.zeros(24)
    def call():
        return routing._upstream_certify(cmd,nodes=start,stations=(0.,.4),rest_s=np.array([0.,.4]),
            hands=start,poses=link,wrists=start,q=np.zeros((2,6)),angles=np.zeros((2,3)),
            anchor=start,rotation=np.array([np.eye(3)]*2),guards=guards,limits=(None,None),
            axis=np.eye(3)[0],rate=.25,mount=1.,velocity=None)
    cmd[15]=.06
    assert call()=='material_interval'
    cmd[15]=-.06
    assert call()=='left_collision'
    assert checked==[False,True]


def test_r220_rejected_wrist_never_blocks_separately_certified_pinch():
    hands = np.array([[0.,0.,0.],[.40,0.,0.]])
    def check(candidate):
        calls.append(candidate.copy())
        return 'material_interval' if np.any(candidate[12:]) else None
    calls=[]
    step=np.zeros(24)
    step[8]=.12
    step[15]=.08
    reason, first=routing._upstream_try(step,check,hands,.25)
    assert first=='material_interval' and reason is None
    assert len(calls)==2 and step[8]==.12 and not step[12:].any()
    step[15:17]=(.05,.05)
    def project(candidate):
        return 'material_interval' if candidate[15]>=0 else None
    assert routing._upstream_try(step,project,hands,.25)==(None,'material_interval')
    assert step[15]<0 and step[16]>0 and np.linalg.norm(step[15:18])<.08
    assert routing._upstream_try(step,lambda c:'collision',hands,.25)[0]=='collision'
    assert not step.any()


def test_r220_early_single_touch_not_a_failed_pose():
    r=routing.UpstreamGraspRecovery()
    for k in range(45):
        r.begin(k,np.zeros((2,6)))
        r.terminal((.19,.01),'guarded_arc',np.eye(3)[0],.75,True,True,measured_index=.65)
    assert r.used['terminal']==0 and r.attempt==1
    r.begin(45,np.zeros((2,6)))
    r.terminal((.19,.01),'guarded_arc',np.eye(3)[0],1.,True,True,measured_index=.74)
    assert r.attempt==2 and r.used['terminal']==1



def test_r220_precontact_reach_is_not_committed_material_length():
    r=routing.UpstreamGraspRecovery()
    a=np.array([0.,0.,.76])
    p=a+np.arange(1,7)[:,None]*np.array([[.002,.004,-.008]])
    ids=np.zeros(6,dtype=int)
    point=a-np.array([.01,0.,.413])
    r.template=[(p,ids),(p,ids)]
    r.template_stamp=1.
    for k in [60,61]:
        r.begin(k,np.zeros((2,6)))
        r.confirm_flank(k,p,ids,point,a,.3675,free_tail=.455)
    assert r.fresh(a,point)=='guarded_arc' and r.view_reason=='free_tail_flank'
    for bad,labels in [(a-np.array([0.,0.,.50]),ids),(point,np.arange(6)//2)]:
        r.obs.clear()
        for k in [62,63]:
            r.begin(k,np.zeros((2,6)))
            r.confirm_flank(k,p,labels,bad,a,.3675,free_tail=.455)
        assert r.fresh(a,bad) is None
    r.begin(64,np.zeros((2,6)))
    r.terminal((0.,0.),'guarded_arc',np.eye(3)[0],1.20,True,True,measured_index=.744)
    assert r.attempt==1 and r.micro is None and not r.used['terminal']


def test_r220_relock_gets_new_history_without_self_confirmation():
    r=routing.UpstreamGraspRecovery()
    p=np.arange(6)[:,None]*np.array([[.002,.004,-.008]])
    ids=np.zeros(6,dtype=int)
    stamp=None
    for k in range(660,742):
        r.remember(k,p+k*.00001,ids,stamp)
        if k in (673,689,690,691,692,694,710,739):
            stamp=(k/60.,)
        if k in (689,710,739):
            assert r.template_stamp!=k/60.
        if k in (690,711,740):
            assert len(r.template)==3 and r.template_stamp==(k-1)/60.
            assert np.array_equal(r.template[-1][0],p+(k-1)*.00001)
            assert not r.obs and r.last_arc==-100
    assert len(r.recent_arcs)==11
