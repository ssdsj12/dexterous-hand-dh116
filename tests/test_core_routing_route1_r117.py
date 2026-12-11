from types import SimpleNamespace

import numpy as np
import pytest

from dh116.rl import routing


def test_terminal_ingress_and_corrected_contact_share_the_closed_pocket():
    from dh116.rl.routing_handoff import TerminalRegraspLock

    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    point = np.array([.68, .24, .56])
    planned = routing._rgb_terminal_air_goal(point, rotation, 0)
    np.testing.assert_allclose(rotation.T @ (point - planned), [.0286749, -.0419239, .1198017])

    anchor = point - [.0, .4, .0]
    tangent = np.array([0., .1, 0.])
    lock = TerminalRegraspLock()
    for now in (1., 1.05, 1.10):
        lock.observe(now, anchor, point, tangent)
    correction = np.array([.010, 0., 0.])
    right = dict(base_pos=planned + [.006, 0., 0.] + correction, base_rot=rotation)
    pads = point + np.array([[.004, -.004, 0.], [-.004, .004, 0.]])
    args = (1.15, anchor)
    assert lock.contact_stations(*args, point + [.016, 0., 0.], pads, .9125, .0125) is None
    center = routing._rgb_terminal_contact_center(right, 0, correction)
    stations = lock.contact_stations(*args, center, pads, .9125, .0125)
    np.testing.assert_allclose(stations, [.9085, .9165])


def test_tabletop_ei_uses_horizontal_calibration_without_changing_airborne_fk():
    wrists = np.array([[.7, .01, .73], [.64, .31, .8]])
    rotations = np.array([np.eye(3), [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]])
    tabletop = routing._rgb_mechanical_ei_anchors(wrists, rotations, tabletop_terminal=True)
    np.testing.assert_allclose(tabletop, [[.675, .0052, .8362], [.6686, .1915, .767]])
    airborne = routing._rgb_mechanical_ei_anchors(wrists, rotations, tabletop_terminal=False)
    np.testing.assert_allclose(airborne, [[.675288, .006884, .838955], [.670407, .185707, .765155]])


def test_tabletop_lift_unbuckles_midstroke_then_arrives_at_relaxed_pitched_span():
    l, r = np.array([.65, -.03, .71]), np.array([.65, .385, .71])
    for left_station, right_station, expected in [(.515, .915, .396), (.495, .925, .408), (.485, .948, .416)]:
        _, a, b = routing._rgb_tabletop_lift_pockets(l, r, left_station, right_station, 0.)
        assert np.linalg.norm(b - a) == pytest.approx(expected)
    assert routing._rgb_tabletop_unbuckle_y(0.) == 0.
    assert routing._rgb_tabletop_unbuckle_y(.5) == pytest.approx(.026)
    assert routing._rgb_tabletop_unbuckle_y(1.) == pytest.approx(0., abs=1.e-10)
    assert routing._rgb_tabletop_unbuckle_y(.25) == pytest.approx(.013)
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
    np.testing.assert_allclose(rotation.T @ knuckle, np.array([-.25, .97, 0.]) * .00055)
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
    return SimpleNamespace(
        rgb_tabletop_ei_base_loads=(10., 5.), rgb_tabletop_ei_baseline_frozen=True,
        rgb_tabletop_ei_pull_m=0., rgb_tabletop_ei_backoff_m=0.,
        rgb_tabletop_ei_unload_m=0., rgb_tabletop_ei_taut=False,
        rgb_tabletop_ei_unbuckled=False, rgb_ei_nm2=None,
    )


def test_tabletop_ei_holds_without_midspan_then_reverses_once_at_pull_limit():
    lane = _ei_dwell()
    loads = dict(left_total_n=10., left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step

    assert step(lane, loads, midspan_sag_m=None, dwell_age_s=1.25) == 0.
    assert lane.rgb_tabletop_ei_unload_m == 0.
    for _ in range(118):
        delta = step(lane, loads, midspan_sag_m=-.003, sag_m=-.002, dwell_age_s=1.25)
        if delta > 0.:
            assert delta / routing.DT_CTRL <= .0072 + 1.e-10
            lane.rgb_tabletop_ei_pull_m += delta
        else:
            assert delta == -.00012
    assert lane.rgb_tabletop_ei_pull_m == pytest.approx(.014)
    assert lane.rgb_tabletop_ei_unbuckled
    assert step(lane, loads, midspan_sag_m=.002, sag_m=.0027, dwell_age_s=1.26) == -.00012
    assert step(lane, loads, midspan_sag_m=.002, sag_m=.0028, dwell_age_s=1.27) == 0.
    assert step(lane, loads, midspan_sag_m=None, dwell_age_s=1.28) == 0.
    for _ in range(310):
        assert step(lane, loads, midspan_sag_m=-.003, sag_m=-.002, dwell_age_s=1.30) <= 0.
    assert lane.rgb_tabletop_ei_unload_m == pytest.approx(.036)
    assert step(lane, loads, midspan_sag_m=-.003, dwell_age_s=1.31) == 0.


def test_tabletop_ei_relaxes_when_taut_then_holds_a_settled_catenary():
    lane = _ei_dwell()
    loads = dict(left_total_n=11.81, left_palm_n=5., right_thumb_n=.6, right_index_n=.8)
    step = routing.SingleLaneRoutingExpert._rgb_tabletop_ei_pull_step
    assert step(lane, loads, midspan_sag_m=None, dwell_age_s=1.25) == 0.
    assert step(lane, loads, midspan_sag_m=-.003, dwell_age_s=1.25) == -.00012
    assert lane.rgb_tabletop_ei_taut and lane.rgb_tabletop_ei_unbuckled
    loads.update(left_total_n=10.9, left_palm_n=5.7)
    for _ in range(40):
        step(lane, loads, midspan_sag_m=.003, sag_m=.004, dwell_age_s=1.25)
    assert .004 <= lane.rgb_tabletop_ei_backoff_m < .00412
    assert not lane.rgb_tabletop_ei_taut
    assert step(lane, loads, midspan_sag_m=.003, sag_m=.004, dwell_age_s=1.25) == 0.


def test_first_pickup_probe_recovers_ei_from_a_differential_point_load():
    x = routing._PICKUP_EI_FLANKS_M
    rise = np.maximum(x, 0.)
    low_force, high_force, expected = .25, .40, .009
    # Fixed gravity cancels between the two heights. The arbitrary common
    # cubic and the point moment may change with the support reactions.
    low = .330 - .30 * x**2 + .08 * x**3
    high = low + .005 + .02 * x - .09 * x**2 + .03 * x**3
    high += .21 * rise**2 + (high_force - low_force) * rise**3 / (6. * expected)
    result = routing._rgb_pickup_ei_fit(low, high, low_force, high_force, noise_m=0.)
    assert result is not None
    assert result['ei_nm2'] == pytest.approx(expected)
    assert routing._rgb_pickup_ei_fit(low, high, low_force, low_force + .005, noise_m=0.) is None
    assert routing._rgb_pickup_ei_fit(low, high, low_force, high_force, noise_m=.003) is None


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
