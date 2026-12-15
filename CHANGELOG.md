# Changelog

## 2026-12-15 · Route 1 project snapshot

- Include the tabletop routing controller, belief updates, spatial cantilever checks, perception, handoff, motion planning and their regression tests.
- Default to shared three-window EI refinement with fixed moment normalization. Preserve the grid lock when no verified improvement is available. Use `--ei-refinement grid` for comparisons.
- CPU suite passed 1442 tests with 14 skipped. Replayed 30 previously locked cases. Native end-to-end qualification is pending.

## Route 1 tabletop EI

- Publish and freeze a qualified first-pickup EI for the routing controller and material model at the same decision point, including when the current wire reconstruction or fusion context is unavailable.
- Require fresh bimanual geometry from the current control window for tabletop EI wrist adjustment. Preserve the prior optical measurements for diagnostics and pause adjustment after rejected or missing observations.
- Update the tabletop suspension regressions for the calibrated span and independent anchors. The affected CPU suites and 24D/371D contract checks passed 544 tests. The existing r139f native exit `-11` after `App.close()` remains a separate diagnostic.

## Route 1 maintenance

- Remove retired teacher/student CLI entry points and learned routing execution. Retain the native solver loader, FGN data assembly, and stereo capture/replay.
- Preserve Route 1 control and fixture/EI definitions and regression coverage for handoff, threading, and independent safety checks.

## R50 single-fixture visuotactile routing

- Register the left palm entry from the observed cable and a causal right-hand FK correction. Match the measured standby height and retain tactile verification.
- Derive feed travel from the measured pinch and entrance plane, up to 125 mm with 12 mm clearance. Record sent motion separately from the planned travel.
- Use stereo-calibrated effective overhang for release, bypass and regrasp. Keep the bilateral fixture guard and the independent native FP64 sweep interlock.
- Record native handoffs 0/10 / 0/10 / 0/10, peak recorded pinch 2.76 N, airborne practical completion 0/6 / 0/6, and 10/12 physical bore exits. The complete tabletop qualification remains gated by the handoff result.
- Archive native camera teardown outcomes and 633 passing CPU and CUDA tests.

## R49 single-fixture visuotactile routing

- Use direct palm entry from the stereo-refined right-hand FK target, guided finger seating and tactile-confirmed load transfer.
- Maintain the occluded inextensible distal span from bilateral grasp evidence and measured feed. Confirm exposure and pay out upstream slack before release.
- Add the zero-diffusion visuotactile policy, short-horizon Cosserat-FGN risk and bilateral CBF checks with the independent native FP64 sweep interlock.
- Record native handoffs 0/10 / 0/10 / 0/10, peak recorded pinch 3.81 N, and airborne practical completion 0/6 / 0/6 despite 12/12 physical bore exits. The complete tabletop qualification remains gated by the handoff result.
- Archive native camera teardown outcomes and 628 passing CPU and CUDA tests.

## R48 world-frame visuotactile routing

- Estimate a bounded common camera range offset from paired tactile FK anchors, with local table, peg, and bore corrections supported by contact evidence.
- Raise the verified right pinch before passing it to the open left palm from below. Use ten cleared bilateral windows to validate a wider grip through short vision occlusion.
- Continue after a learned sweep prediction rejection using the non-privileged visuotactile controller, independent measured bore limit and unchanged wrist and joint guards.
- Record native handoffs 0/10 / 0/10 / 0/10, airborne practical completion 0/6 / 0/6, tabletop practical completion 0/4 / 0/4, and 619 passing CPU and CUDA tests.

## R47 tactile handoff and FK-constrained threading

- Use measured pad height at tabletop descent, keep tactile closure active through short RGB dropouts, and add compliant right-hand motion and higher holding force during the palm handoff.
- Keep material grip indices stable during threading. Bound distal motion with the FK pinch site, wrist-registered heading and the calibrated material length.
- Expose the airborne staging transition to the guided policy, record signed tip errors against the offline reference, and retain the earlier fixture and EI protocols.
- Record 8/10 qualified fixture scans, EI locks 4/4 / 4/4, tabletop handoffs 0/10 / 0/10 / 0/10, airborne practical completion 0/6 / 0/6, and 610 passing CPU and CUDA tests.

## R46 tactile descent, material alignment and suspended EI

- Apply a table-clearance floor and tactile descent braking, complete thumb opposition independently of jaw load, and keep immediate force relief through handoff.
- Initialize material stations from the observed distal arc and both measured grasp sites. Gate learned priors against the kinematic working span and report separate working-span and full-wire prediction errors.
- Fit suspended gravity curvature with optical datum and support-moment terms. Remove the frozen-model EI gradient path. Refine short fixture endpoints and sufficiently sampled bore annuli only during the startup scan.
- Record 8/10 qualified fixture scans, EI locks 4/4 / 4/4, tabletop handoffs 0/10 / 0/10 / 0/10, airborne practical completion 0/6 / 0/6, and 602 passing CPU and CUDA tests.

## R45 front-face stereo, suspended-span EI and force deadband

- Fit the visible board face and supported cylinder endpoints during the startup scan. Exclude wrist volumes and keep V8.1 wire observations for the live estimator.
- Identify EI from a causally observed inter-hand span and measured vertical wrenches. Preserve the cantilever path and score H1 only after an independent material lock.
- Apply a low-force deadband and immediate overforce relief through pickup, micro-lift and palm entry. Keep measured lift confirmation and require optical support for wider low-force opposition.
- Record fixture qualification 8/10, EI locks 4/4 / 4/4, pickup handoffs 0/10 / 0/10 / 0/10, airborne practical completion 0/6 / 0/6 and 597 CPU and CUDA tests.

## R44 full-raster fixture depth and tactile wire fusion

- Stop the remaining R43 experiments. Preserve wide aperture tactile capture and its 25 mm verification lift. Carry the verified pinch target through the transition.
- Calibrate native 1280×720 disparities on the frozen R34 split. Use dense board and cylinder fitting at startup and sparse native-depth refinement during manipulation.
- Add the robust tridiagonal wire solve with tactile FK constraints and camera-ray bias correction. Require suspension-based EI qualification before fixture manipulation with the depth branch.
- Record 10/10 initial fixture candidates and 0/10 cases within both error bounds. Archive origin, source hashes and native camera exits.
- Record pickup qualification 0/10 / 0/10 / 0/10, airborne autonomous practical completion 0/6 / 0/6, and tabletop autonomous practical completion 0/4 / 0/4. Report GPU contention with timing and verify 591 CPU and CUDA tests.

## R42 staged native RGB qualification

- Restore the archived V8.1 deployment default and keep low tabletop capture local to two-peg/two-bore relay.
- Acquire a 12-frame native fixture scan with parked wrists. Lock a qualified bilateral consensus and retain parked RGB for independent replay.
- Keep tactile feedback active through optical pickup and use measured pinch displacement and material overhang to constrain the tracked line tip.
- Record 4/10 complete fixture locks, 0/20 / 1/20 / 0/20 for independent tabletop pickup, and 0/8 / 0/8 for airborne autonomous completion.
- Keep the full tabletop stage gated. Archive native teardown failures and the 581-test CPU and CUDA run.

## R41 balanced wide stereo and causal RGB routing

- Fine-tune the compatible wide stereo network on all four R34 appearance profiles with equal exposure and paired background perturbations. Add opt-in multi-peak 2D stereo association.
- Filter static fixture observations using measured hand occlusion and defer committed geometry until bilateral temporal consensus. Gate tip innovations and localize wrist-driven wire motion to the grasp neighborhood.
- Use tactile pickup and regrasp corrections and keep the certified bypass release approach until wrist takeover prerequisites are met.
- Archive 859 held-out pairs and 16 Isaac Sim trials. Tabletop RGB practical/strict: 0/12 and 0/12. Preserve the native exit and per-window observation-source audits.
- Verify 575 CPU and CUDA tests.

## R40 low tabletop capture and monotone fixture escape

- Coordinate low tabletop entry with measured opposing contact, then require both hands to carry the cable during the first lift.
- Keep the preparation controller active until the guided send can take ownership. Allow a guarded recovery move from partial contact and bounded oblique feed near the bore.
- Check monotone fixture escape per link in the motion buffer and retain the native wire sweep and practical/strict qualification.
- Record practical/strict outcomes of 8/10 / 8/10 core, 8/20 / 5/20 unseen and 0/4 / 0/4 multibore lanes.
- Verify 567 CPU and CUDA tests. Record GPU occupancy with each native timing measurement.

## R39 native wide-baseline RGB routing experiment

- Map partial V8.1 stereo observations into causal material-ordered wire geometry and pass detected fixtures to the native controller and FP64 guards. Record measured holds when the visual state is unavailable.
- Record 0/12 practical and 0/12 strict tabletop trials, with 0 diffusion action windows, 0 truth fallback windows, and 0 expert fallback windows. Preserve camera exit status separately from pre-close observations.
- Record GPU 2 RGB-to-3D P95 of 28.04–28.95 ms and wall-clock native window P95 of 231.15–305.61 ms. The physical loop remains above the 16.7 ms budget.
- Record the airborne isolation trial after tactile corroboration of seating. Both lanes passed the peg stage and entered thread send, then timed out in regrasp before diffusion took authority.
- Preserve R38 send-only geometry regression at 2/2 practical and 2/2 strict. The wider takeover reference is evaluated separately.
- Verify 562 CPU and CUDA tests.

## R38 geometry-aware thread send and tabletop capture

- Adapt terminal grasp reserve to the approach geometry and retain FP64 certification for tip alignment and short-peg support.
- Shorten the initial lifting span for long multi-fixture cables and keep nominal palm capture for single-board cables.
- Record 9/10 / 8/10 core, 9/20 / 3/20 unseen and 0/4 / 0/4 two-peg/two-bore practical and strict completions.
- Verify 556 CPU and CUDA tests. Report isolated GPU 2 replanning P95 of 14.82 ms (long board) and 13.45 ms (soft cable).

## R37 practical routing and coordinated feed/draw

- Add practical completion alongside the legacy slip, sweep, and working-span table diagnostics.
- Guide the left hand along measured material while the right hand advances or draws the cable.
- Add two-peg/two-bore geometry and measured exit-grasp relay with retention checks across earlier fixtures.
- Record 9/10 core, 4/10 OOD and 0/2 multi-fixture practical completions. Pass 550 CPU and CUDA tests.

## R36 wide-baseline V8.1 and causal physics–visual belief

- Expand the HD stereo features, widen foreground epipolar refinement and re-evaluate the exact R34 holdout.
- Update static fixture locks from confidence-weighted, geometrically supported views.
- Replay the frozen Cosserat-FGN v2 with recorded actions and tactile channels, using stereo for initialization and correction.
- Record 525/859 joint stereo detections, isolated RGB-to-3D P95 of 16.74–18.10 ms, and 421/421 full-wire replay posteriors. Pass 545 CPU and CUDA tests.

## R35 guarded routing across cable and board variants

- Certify non-advancing escapes directly and compact the sag candidate set.
- Plan from fixture geometry, limit upstream follow and audit table loads by native lane owner.
- Archive the matched physical matrix. Track the isolated GPU 0 timing separately.

## R34 native HD wide-baseline perception

- Capture calibrated 1280×720 stereo from a 0.16 m parallel rig.
- Add V8 coarse-to-fine stereo fusion and full-resolution sparse extraction.
- Record native held-out comparisons and isolated timing alongside the V7 baseline.

## R33 geometry-adaptive cable threading

- Add measured sag compensation, graded guarded feed and stalled recenter recovery.
- Validate seeded board size and fixture variation with matched native runs.
- Preserve independent timing, contact and regression receipts.

## R31 routing release evidence

- Record the five-policy paired native routing matrix and qualify expert-free control separately.
- Index both 1× realistic videos and exact physics and renderer receipts.
- Preserve historical world-model and native markerless stereo evaluation sources.

## R28 native-resolution markerless stereo V5

- Use calibrated full-resolution silhouette correspondences and paired landmark epipolar rows.
- Supervise the physical bore center directly and track fixture estimates causally.
- Preserve all R27 controller sources and re-evaluate the exact 876-frame holdout.
- Record complete RGB-to-3D results and 497 passing CPU and CUDA tests.

## R27 tabletop working span and markerless stereo V4

- Qualify tabletop pull by material-station clearance and measured working-segment table load at the SDK cadence.
- Certify a local vertical clearance stroke after guided compact handoff before replanning the full bypass.
- Move observation geometry inside the CUDA Graph and screen rejected bore forecasts in a batch.
- Balance native stereo training, supervise calibrated disparity, and refine horizontal matches with native grayscale evidence.
- Record 7/10 strictly autonomous routing episodes, 0 expert fallback windows, independent native stereo metrics, and 490 passing CPU and CUDA tests.

## R26 bore progress and high-resolution native stereo

- Add the guarded forward correction and a multi-direction geometric escape fan.
- Batch-reject penetration witnesses and vectorize the exact meridian distance.
- Capture calibrated native 480×360 pairs with independent compact fixture layouts.
- Train V3 with differentiable triangulation and decode directly at half resolution.
- Seal isolated native receipts and pass 479 CPU and CUDA regression tests.

## R25 geometric bore shielding and native stereo

- Certify zero-expert recenter, retreat and hold at the physical wire radius with per-primitive rejection evidence.
- Use the in-bore cable section for short-horizon feed and raise the compact-board supporting hand.
- Capture calibrated native stereo pairs and continuous geometry with optional synchronized depth.
- Train backward-compatible markerless stereo with subpixel localization and vectorized reconstruction.
- Record 475 passing CPU and CUDA tests and publish native acceptance results separately from camera provenance.

## R24 guarded authority, markerless stereo and independent-frame video

- Restrict guided DDIM safety screening to its executed horizon and check at most two ranked proposals with the native guard.
- Include a zero-speed physics-gradient proposal, verified measured-pose braking and explicit safe stops during autonomous authority.
- Add calibrated markerless stereo training, per-eye and epipolar models, reconstruction and four held-out conditions.
- Record realistic PathTracing clips with fixed independent sampling and retain measured transition evidence.
- Record the native autonomy boundary, expert regressions, camera probe results and 469 passing CPU and CUDA tests.

## R23 guided routing and realistic replay

- Run physics guidance in all four DDIM reverse steps and execute up to three freshly guarded controls per action block.
- Refine collision-link envelopes for the guided controller and report applied actions, certified holds and expert recovery separately.
- Delay compact-board index preshape during the exit approach and retain the calibrated final pinch.
- Certify guided compact-board clearance with the exact rounded pegboard distance.
- Seal first and worst 480 Hz bore-sweep violations and bind concurrent native GPU leases to individual receipts.
- Fit the DDIM proposer on the verified `thread_send` corrections and record matched warm-start validation errors.
- Export normal-speed realistic MP4 replays of qualified long and compact board trajectories.

## R22 routing geometry and physics-guidance evaluation

- Couple the compact peg and bore supports so the cable approaches inside the peg end margin.
- Raise the soft-wire transfer envelope using the material gravity length and preserve bore alignment and qualification thresholds.
- Add the guided bore clearance reserve, a deeper exit handoff and noise-aware DDIM gradient attenuation.
- Fit the shared proposer with SHA-bound online DAgger labels and evaluate 25 paired native cells.
- Pass 449 CPU and CUDA tests and retain the R18 strict reference artifacts.

## R21 physics-guided diffusion

- Guide the last two DDIM reverse steps with gradients of a shared Cosserat-FGN encoding, then rank the H8 proposals under the original native safety checks.
- Compare pure, reranked and guided DDIM with shared sensor-only skill weights and matched native seeds. Bind 14/30 verified matrix cells and retain the remaining cell statuses.
- Bring compact-board seating toward the peg root and retain measured board clearance. Record residual peg-route loss and the original long-board 2/2 strict check.
- Increase the soft-wire predictive clearance buffer and calibrate H8 recovery on an expanded, disjoint validation split.
- Pass 441 CPU and CUDA tests.

## R20 guarded routing follow-up

- Compute compact-board seating and transfer bounds from the mounted peg and board face. Record the nominal pull-through and the loss of prior peg support.
- Confirm learned recovery risk over consecutive windows and keep immediate native safety rejection. Calibrate on grouped validation sequences.
- Apply material-dependent soft-wire bore clearance to MPC prediction and preserve the native sweep qualification.
- Recheck the original long board at 2/2 strict, preserve the historical 26/30 result, and bind the new native, stereo and skill receipts.
- Pass 437 CPU and CUDA regression tests.

## R19 routing experiments

- Add compact peg and bore fixtures, held-out dimensions, stereo localization, and a visual-only industrial preview.
- Record guarded counterfactual action bursts and freeze group-split coverage for peg and bore risk events.
- Add recurrent Cosserat-FGN v2, material-coordinate contact motion, and shared CUDA candidate replay for MPC and DDIM.
- Calibrate the H8 recovery head on validation windows and retain explicit native qualification and camera exit evidence.
- Verify four same-seed nominal native policies, all 0/2 under strict qualification. DDIM reaches 11.16 ms P95 with 206 applied windows.
- Bind a paired 64-lane tabletop matrix, with 5 strict passes and an intact compact-board pre-takeover failure record. Pass 432 CPU and CUDA tests.
- Archive and revert the compact seating retreat trial after both held-out lanes fail to load the peg.

## Routing qualification, tabletop collection and realistic preview — R17/R18

- Report 13/30 strict R17 peg-and-bore tabletop trials over 15 paired seeds and preserve the complete recovery and sweep failures.
- Latch the fixed fixture from ten stereo frames, gate fragment endpoints by visible arc and retain the actual RGB provenance and native exit status. Record the remaining receiver and bypass failures.
- Move tabletop pickup outside the fixture row for the three-peg, two-bore route. Record measured first-peg contact and the zero-stage-completion boundary.
- Add reproducible randomized tabletop boards, whole-board holdouts, risk-v2 Cosserat-FGN and a seven-channel fixture-frame skill layout decoded to canonical 24D controls.
- Raise strict tabletop peg-and-bore completion to 26/30 on the same 15 paired seeds, with all 30 conservative sweeps below 0.15 mm.
- Add the opt-in ACES studio profile. Verify the original collider/clock contract and archive a 1600×1000 native RGB hero frame. Record Kit shutdown exit −11 independently.
- Seal the R18 tabletop corpus and archive the Cosserat-FGN and stereo student measurements.
- Record four authenticated online skill aggregation rounds, fault outcomes and DDIM deadline measurements.
- Queue paired native skill evaluation and CUDA regression on the permitted physical GPUs.

## Routing perception, material trials and skill learning — R16

- Register stereo diagnostics, 14 naturally exiting specification trials, 14 controlled identification lanes, and the three-peg/two-bore failure boundary.
- Record the segmented bypass, left-anchor material drift, and conservative 480 Hz space-time sweep. The earlier 28/30 peg-and-bore motions give 0/30 under the added 8 mm slip audit.
- Train the constant-velocity residual Cosserat-FGN and benchmark causal action chunks. Cold training improves H5/H10 tip error with regressions in H1, whole-line geometry and finger residual risk. The validation-selected warm-start position gains are zero.
- Evaluate local-frame BC, online DAgger, rolling H8 DAgger, DDIM with physical ranking and a stereo actor under native expert supervision. All 48 camera-free episodes exit naturally with zero qualifying completions. All six stereo sessions produce diagnostic observations and exit with Kit SIGSEGV after app close.
- Pass 391 CPU/CUDA tests. The original horizontal tabletop expert passes 2/2 on 81 nodes with natural exit 0.

## Native flexible-wire routing

- Anchor the 81-node tabletop pinch to measured material and register the continuous palm target to the initial wire. Allow one additional clearance-checked release stroke while retaining the 0.015 N full-hand unload gate.
- Record native P1 physics receipts, P2 single-bore regressions, and P3 peg-and-bore validation in `routing_native_r11`. The 30-episode paired-seed test passed 26/30 (86.7%) with a Wilson 95% interval of 70.3%–94.7%.
- Bind per-run source, solver, and receipt hashes. Historical three-grasp qualification remains recorded in its existing fields.

## Power wrap and lift

- Allow Power wrist Z commands immediately after measured bilateral wrap unlocks lift. Replay of checkpoint 1024 lifts the wire about 31.78 mm.

Match the MuJoCo open approach, palm entry and finger wrap with the existing flexible wire. Bake both thumb phalanges into the native contact route and verify the wire crossing the closed fingers. Both native lanes lift about 31.5 mm clear of the supports. Slip still exceeds the 0.5 mm hold limit.

## Pinch right-hand alignment

Align the right wrist and participating finger targets to the existing flexible wire. The two-lane native controller check reaches 30 mm detached lift in both lanes. The 5 s hold remains unqualified at the measured slip.

## Grasp recovery and sustained contact

A lost clamp restores independent wrist-height control. Clean bilateral support earns a time-based reward capped at two points per episode. The two-lane controller check records recovery commands, measured wrist heights and reacquisitions.

## Contact-guided finger closure

Gated Teacher grasp/lift now uses posture and measured pad load guidance with a bounded residual policy. Added a two-lane controller-only reachability check.

## Episode-based Teacher curriculum

Three consecutive qualifying episodes promote each lane at its own reset boundary. Checkpoints preserve lane levels and streaks.

## Graded Teacher grasp curriculum

- Unlock four ordered, once-per-episode objectives for gated Teacher training, from two-hand pad contact to continuous 15 mm detached lift. Track lesson attainment independently of final success.

## Grip-preserving, coordinated Teacher lift

- Keep independent wrist-Z exploration until stable bilateral contact. Preserve measured finger posture with bounded trim and use one world-Z lift increment across both rotated mounts.
- Pause lift on contact loss, release finger trim for regrasp, and recapture measured posture after a new stable clamp.

## Teacher PPO grip-force balance

- Keep normal-load balance shaping active with the per-hand force band disabled in all three training recipes.
- Score required-pad normal-load balance per DeformX substep. Target 50/50 in Pinch, 50/25/25 in Tripod, and left/right total balance in all grasps.
- Add a configurable exploratory per-hand force band and record its score and the measured hand totals in PPO logs.

## Teacher PPO scale and Power reset

- Verify 4096 physical environments per grasp with the shared CUDA contact buffer and unchanged per-lane admission checks.
- Start Power with the palms near the wire and wider finger clearance for the closing motion.

## Reduced-DoF Teacher and native lifecycle

- Use a measured near-wire reset for reduced-DoF Teacher runs. Enable bidirectional wrist Z from the first grasp-lift window, with optional contact gating, per-window PPO masks, and verified model-only warm start.
- Record per-pad load diagnostics, distinguish isolated contact rows from invalid shared indices/counts, and accept the observed float32 SDK period at normal cleanup.

## Teacher PPO KL acceptance and checkpoint selection

- Verify post-step exact KL on the full rollout before keeping an Adam step. Restore policy, optimizer and RNG on rejection, with the configured learning-rate backtracking.
- Keep restart checkpoints separate from the scored checkpoints. Rank each saved best policy on the completed rollout it collected.
- Admit source-bound Teacher checkpoints at each supported training size into the two-environment stereo replay. Log opposition separately from bilateral support and include the grasp progress bonus.

## 2048-environment Teacher grasp training — 2026-11-25

- Score newly achieved per-episode grasp progress using measured contact, support transfer, detached lift and continuous hold. Remove the time-proportional reward for maintaining a stationary grasp on the supports.
- Keep commanded world wrist poses consistent with issued mount targets when local travel clips the request. Reapply the original table clearance in the mount frame.
- Validate all three grasps in a 2048-environment headless Isaac probe with natural exit 0. Rebuild the bounded flat CUDA contact allocation for 2048 environments and retain the exact pair export and reset checks.

## 1024-environment native PPO — 2026-11-25

- Support 1024 native rows through scene naming, batch articulation, contact capture, shared observations, Teacher training and frozen actor loading. Keep lane names ordered at four digits for the 1024-row scene.
- Rebuild the SM89 ropesim extension with CUDA 12.8. Size the bounded contact buffer for 1024 lanes with 41 nodes, 17 meshes and 12 solver substeps. Flat contact indices and vectors match the legacy batched export exactly in the candidate CUDA build.
- Pass 231 CPU tests and 15 tests in the CUDA session. Pinch, Tripod and Power each complete two native control windows with 1024 environments and exit naturally. The second windows take 0.56, 0.60 and 0.50 seconds respectively.
- Launch 1024 updates per grasp with separate physical GPU locks and checkpoint directories. Retain the verified 64-update checkpoint from the cancelled 512-environment Power run.

## Power PPO learning rate comparison — 2026-11-25

- Lower only the Power full-grasp PPO learning rate from 0.0001 to 0.00003. Log the sampled KL measured on the next minibatch after the first optimizer step, using the existing evaluation.
- Compare two native 512-environment, 16-update runs with the same scene, reset seed and policy seed. Both exit naturally. Median first-step sampled KL drops from 0.061435 to 0.000589. The lower rate applies all 12 minibatches across three epochs in 13.10 s per update at the median. The baseline applied one minibatch per update and took 13.34 s at the median.
- The lower learning rate resolves early stopping in this comparison. Both Power runs report zero measured bilateral support and zero qualifying Lift. The preceding opposed-pad reward comparison also finishes with zero qualifying Lift in all three grasps.
- Pass 228 CPU tests, 15 tests in the CUDA session and a two-window native Power probe at 512 environments.

## Opposed pad approach shaping — 2026-11-25

- Estimate near-surface approach directions from the original trilinear pad and palm grids, on the correct material and world half. Use the existing grasp-specific opposition geometry to distinguish equally close, same-facing and opposed pads. Near-surface guidance decays to zero one rod radius away from the surface.
- Continue to derive contact, load, detachment, Lift, Hold and Slip qualification from the native physical state and force readout.
- Complete the previous 512-environment run set, with 64 Pinch, 32 Tripod and 16 Power updates and natural exit 0. Peak contact rates were 22.42%, 63.93% and 0% respectively. No grasp reached qualifying detached Lift. Each Power update stopped after its first minibatch.
- Pass 228 CPU tests and 15 tests in the CUDA session, including both devices for the new regression. All three grasps pass two native control windows at 512 environments and exit naturally.

## Continuous pre-contact distances — 2026-11-25

- Extend approach distances from the locked SDF boundary. Keep signed in-lattice gaps and their masks for the original depth guards. Nonfinite coordinates do not index the grid or count as approach.
- Replay the same 0.2 mm crossing against six locked pad and palm grids. Changes in the approach distance stay below 0.2 mm after the fix. Keep the original CUDA binary and update the verified source manifest.
- Complete R7's 512-environment PPO comparisons. Pinch reaches brief bilateral opposition. None of the three grasps reaches qualified detached lift.
- Pass 227 CPU tests, 13 CUDA tests and naturally exiting 512-environment native probes for the corrected recipe.

## Measured opposition and bilateral lift reward — 2026-11-25

- Use simultaneous load-weighted normal directions for continuous Pinch and Tripod opposition. Separate Power finger and palm opposition. Preserve the existing discrete contact checks.
- Shape prelift from the weaker hand's signed upward load and actual support unloading. Ramp the height factor out below the reset height and give zero potential below −30 mm. Preserve the strict total-load lift signal and detached Lift/Hold/Slip qualification.
- Finish the prior 512-environment PPO comparison for all three grasps with natural exit 0. None attains detached Lift. Tripod prelift reaches 1.248 without measured bilateral opposition.
- Pass 226 CPU tests, 13 CUDA tests and naturally exiting 512-environment probes for the new reward.

## Support-to-hand lift transfer reward — 2026-11-25

- Shape early progress using measured upward hand load, measured unloading of the supports and the less-loaded hand. Keep the lower of median and minimum rod displacement as the lift height.
- Keep strict contact, detached lift, Hold and Slip qualification. Detect invalid table, non-target and excessive reaction cases in the reward regression.
- Pass 224 CPU tests, 13 CUDA tests and naturally exiting 512-environment probes for all three grasps. Train this recipe as a candidate. Its prelift signal can still reward asymmetric support transfer or a catch at a low height.

## Balanced grasp pressure — 2026-11-25

- Shape approach progress toward the least-loaded required finger and the less-loaded hand. Preserve the force, opposing contact, support, lift, hold and slip criteria.
- Pass 224 CPU tests and 13 CUDA tests. Each grasp completes two native control windows with 512 environments and natural exit 0.
- A paired diagnostic sustains Pinch bilateral contact for 30 fixed-wrist windows. The lifted comparison loses bilateral contact in its first lift window. Tripod sustains contact for at most one window. No lift qualifies.
- Read eight live Power middle-link PhysX hulls. Both finger52 controls reproduce the locked SDF values exactly. The six new candidate SDFs and the pose fit remain offline evidence.

## Anatomical grasp scenes and first-person stereo — 2026-11-25

- Rebuild Pinch, Tripod and Power resets and references with the left wrist at −Y, right wrist at +Y, and thumbs inward. Verify actual PhysX link positions at startup and after a local Reset.
- Set the fixed, rectified stereo rig 0.32 m behind and 0.42 m above the wire center. Verify 12 same-clock native captures with all 41 material nodes in each eye's field of view.
- Gate Hold on target-only load and raw hand reaction below 40 N. Isolate nonfinite post-terminal samples from reward and observation calculations on active lanes.
- Pass 223 CPU and 13 CUDA tests. Each grasp passes the two-window 2- and 512-environment probes and two PPO updates on 2 environments, all with observed exit 0.
- All three stereo previews save their frames and return from App.close before exiting with SIGSEGV. Preserve the captures with diagnostic status.

## Faster Teacher control and native stereo — 2026-11-25

- Bind the 0.05 m/s wrist, 1.0 rad/s wrist rotation and 1.2 rad/s active joint commands to the shared action contract and verify all PhysX speed limits at startup.
- Apply continuous costs for mild guard excursions and log individual terminal causes. Keep measured bilateral load, detached lift, hold and slip as success conditions.
- Reuse native CUDA contact reductions, use FP32 pad sampling, defer reward validation to window settlement and apply minibatch KL early stopping. Save checkpoints at intervals, best updates and completion.
- Replay a source-bound frozen Actor in the supported cable scene and capture fixed stereo plus an overview at one measured simulation boundary.

## Teacher grasp reward — 2026-11-25

- Add bounded light-contact and assisted-lift potential from owned DeformX contact pairs for Pinch, Tripod and Power.
- Separate signed vertical loads from strict external contact magnitudes. Preserve geometry guards, 24D actions and the fully detached 30 mm Lift, 5 s Hold and 0.5 mm Slip criteria.
- Default full-grasp episodes to 720 control windows and retain the 32-window PPO rollout. Record arrival, light contact, supported height and prelift progress in each update.
- Verify 195 CPU and 13 CUDA tests. The three native 512-environment, two-window probes exit naturally with code 0 and perform zero PPO updates.

## SCENE-INIT-SPEEDUP R1 — 2026-11-24

- Clone one fully authored/validated USD template into the shared Teacher/Student batch; retain the independent reference builder for numerical comparisons.
- Preserve SDK tuple-to-float32 hand authoring and double-precision table/support authoring with identity environment transforms. Keep float64 origins, unchanged physical assets, material values, 480/60Hz, joint and 1µm guards.
- Replace quadratic collision exclusions with Cloner inverse groups, preserving external global colliders and rejecting pre-existing group reinterpretation.
- Reduce measured 128-lane preparation from205.716s to6.658s. Real N2/N128 fixed-action two-window comparisons preserve exact state/rod/reward/guard values and natural exit0; float64 force reductions retain only ~1e-15 roundoff.
- Pass182 regressions (169 CPU/13 CUDA). PhysX replication trial failed with outer-6 after close (GIL finalization); retain failure evidence, block training for that mode, no retry or forced termination. New changes remain local, not pushed.

## ini — 2026-11-24

- Consolidated the production runtime into src/dh116:24 implementation modules and6 namespace initializers. Removed retired code,26 historical tools, legacy package hierarchy, reverse script imports and obsolete path rules.
- Kept6 entry scripts and15 focused test files. Preserved assets/resources/vendor, historical models and raw-data recovery copies outside the live project.
- Fixed state-only heldout selection, exact frozen-Teacher label binding and same-pre-action batch completeness. Kept all numerical policy/PPO/reward/geometry baselines and physical limits.
- Restored the original two-target-finger Pinch SDF role while keeping five force routes and non-target-finger guards.
- Rebuilt local CUDA12.8 ropesim/FP64 geometry candidates. CPU166 passed; CUDA geometry13 passed. Real two-lane flat ABI comparison passed7 solver steps with exact indices/vectors.
- Final native128-env diagnostic passed2 control windows/18 SDK steps,0 PPO updates, normal App.close and externally observed exit0. Initialization wait is separately bounded; no forced exit was used.
- Replaced two stale hollow-straw generator paths with verified immutable Git blob references; physical asset bytes remain unchanged.
- Native windows:0.44650s/0.28645s. This is a bounded diagnostic, not grasp/Lift/Hold qualification.
- Failure evidence, source hashes and recovery state are retained in the external archive; generated logs/models/data are excluded from Git.
