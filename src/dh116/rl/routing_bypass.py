"""Guard the right-hand bypass while the left hand anchors a threaded wire."""

from collections.abc import Callable
import math

import numpy as np

from dh116.rl.routing_state import RIGHT_UNLOAD_N, BypassDecision, BypassPhase


LEFT_ANCHOR_MIN_N = 0.10
TIP_ROLLBACK_LIMIT_M = 0.0025
REGRASP_CONTACT_MIN_N = 0.08
REGRASP_STATION_TOLERANCE_M = 0.035
NON_PINCH_LINK_PREFIXES = ('right.finger3', 'right.finger4', 'right.finger5')


class BypassReleaseController:
    """Track unload, normal-directed palm release, clear retreat and regrasp readiness."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, *, exposed_m: float | None = None) -> None:
        self.phase = BypassPhase.FINGER_UNLOAD
        self._phase_events_s = {self.phase.value: 0.0}
        self._release_exposed_m = exposed_m
        self._age_s = 0.0
        self._motion_age_s = 0.0
        self._rollback_hold = False
        self._frozen_s = 0.0
        self._max_rollback_m = 0.0
        self._cancel_reason: str | None = None
        self._retreat_clearance_m: float | None = None

    def advance(
        self,
        *,
        age_s: float,
        left_force_n: float,
        exposed_m: float | None,
        threaded: bool,
        fingers_ready: bool,
    ) -> BypassDecision:
        """Advance the trajectory clock only while measured left support and exposure hold."""
        if self.phase is BypassPhase.CANCELED:
            return BypassDecision(self.phase, self._motion_age_s, hold_motion=True)
        elapsed_s = max(0.0, age_s - self._age_s)
        self._age_s = max(self._age_s, age_s)
        if not left_force_n >= LEFT_ANCHOR_MIN_N:
            self._enter_phase(BypassPhase.CANCELED)
            self._cancel_reason = 'left_anchor_weakened_during_bypass'
            return BypassDecision(self.phase, self._motion_age_s, hold_motion=True)

        rollback_hold = False
        if self._release_exposed_m is not None:
            if not threaded or exposed_m is None or not math.isfinite(exposed_m):
                rollback_hold = True
            else:
                rollback = max(0.0, self._release_exposed_m - exposed_m)
                self._max_rollback_m = max(self._max_rollback_m, rollback)
                rollback_hold = rollback > TIP_ROLLBACK_LIMIT_M

        # The step that confirms recovery must resume from the last commanded pose.
        if rollback_hold or self._rollback_hold:
            self._frozen_s += elapsed_s
        else:
            self._motion_age_s += elapsed_s
        self._rollback_hold = rollback_hold
        if not rollback_hold and fingers_ready and self.phase is BypassPhase.FINGER_UNLOAD:
            self._enter_phase(BypassPhase.PALM_RELEASE)
        return BypassDecision(self.phase, self._motion_age_s, hold_motion=rollback_hold)

    def select_contact_relief(
        self,
        *,
        residual: dict | None,
        thumb_normal: np.ndarray | list[float] | None,
        fingers_unloaded: bool,
        clearance: Callable[[np.ndarray], float],
        allow_non_pinch: bool = False,
    ) -> dict | None:
        """Choose a clear displacement away from the measured remaining contact."""
        if self.phase is not BypassPhase.PALM_RELEASE or self._rollback_hold:
            return None
        if residual is None:
            return None
        mesh = residual['mesh']
        non_pinch = mesh.startswith(NON_PINCH_LINK_PREFIXES) and mesh.endswith('_link')
        if mesh != 'right.base_link' and not (allow_non_pinch and non_pinch and fingers_unloaded):
            return None
        normal = _unit_normal(residual['normal_on_wire_world'])
        if normal is None:
            return None
        away = -normal
        if not fingers_unloaded:
            thumb = _unit_normal(thumb_normal)
            if thumb is None:
                return None
            # Keep maximal palm separation in the half-space that unloads the thumb.
            thumbward = float(away @ thumb)
            if thumbward >= 0.0:
                away -= (thumbward + 0.05) * thumb
                away /= np.linalg.norm(away)
                if float(away @ -normal) < 0.20:
                    return None

        distances_m = (0.004, 0.006, 0.008, 0.010) if non_pinch else (0.010, 0.008, 0.006, 0.004)
        for distance in distances_m:
            offset = distance * away
            clearance_m = float(clearance(offset))
            if math.isfinite(clearance_m) and clearance_m > 0.0:
                return dict(
                    residual,
                    offset_m=offset.tolist(),
                    clearance_m=clearance_m,
                    thumb_normal_on_wire_world=None if thumb_normal is None else [float(v) for v in thumb_normal],
                )
        return None

    def begin_retreat(self, *, clearance_m: float, right_load_n: float) -> bool:
        if self.phase is not BypassPhase.PALM_RELEASE or self._rollback_hold:
            return False
        if not (right_load_n < RIGHT_UNLOAD_N and math.isfinite(clearance_m) and clearance_m > 0.0):
            return False
        self._retreat_clearance_m = float(clearance_m)
        self._enter_phase(BypassPhase.COLLISION_FREE_RETREAT)
        return True

    def replan_retreat(self) -> None:
        if self.phase is BypassPhase.COLLISION_FREE_RETREAT:
            self._retreat_clearance_m = None
            self._enter_phase(BypassPhase.PALM_RELEASE)

    def begin_regrasp(self) -> bool:
        if self.phase is not BypassPhase.COLLISION_FREE_RETREAT or self._rollback_hold:
            return False
        self._enter_phase(BypassPhase.REGRASP_READY)
        return True

    def _enter_phase(self, phase: BypassPhase) -> None:
        self.phase = phase
        self._phase_events_s[phase.value] = self._age_s

    def snapshot(self) -> dict:
        """Return diagnostics with phase timestamps relative to bypass entry."""
        return {
            'phase': self.phase.value,
            'phase_events_s': self._phase_events_s.copy(),
            'max_tip_rollback_m': self._max_rollback_m,
            'frozen_s': self._frozen_s,
            'cancel_reason': self._cancel_reason,
            'retreat_clearance_m': self._retreat_clearance_m,
        }


def _unit_normal(normal: np.ndarray | list[float] | None) -> np.ndarray | None:
    if normal is None:
        return None
    vector = np.asarray(normal, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        return None
    magnitude = float(np.linalg.norm(vector))
    return vector / magnitude if magnitude > 1e-6 else None


def new_contact_station(
    *,
    thumb_force_n: float,
    index_force_n: float,
    thumb_station_m: float | None,
    index_station_m: float | None,
) -> float | None:
    """Return the material station only after both new pads load the same cable span."""
    if not (thumb_force_n >= REGRASP_CONTACT_MIN_N and index_force_n >= REGRASP_CONTACT_MIN_N):
        return None
    if thumb_station_m is None or index_station_m is None:
        return None
    if not abs(thumb_station_m - index_station_m) <= REGRASP_STATION_TOLERANCE_M:
        return None
    return 0.5 * (float(thumb_station_m) + float(index_station_m))
