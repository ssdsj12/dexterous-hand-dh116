"""State shared by the routing expert and its right-hand bypass controller."""

from dataclasses import dataclass
from enum import Enum


class BypassPhase(str, Enum):
    FINGER_UNLOAD = 'finger_unload'
    PALM_RELEASE = 'palm_release'
    COLLISION_FREE_RETREAT = 'collision_free_retreat'
    REGRASP_READY = 'regrasp_ready'
    CANCELED = 'canceled'


@dataclass(frozen=True)
class BypassDecision:
    phase: BypassPhase
    motion_age_s: float
    hold_motion: bool

    @property
    def canceled(self) -> bool:
        return self.phase is BypassPhase.CANCELED


RIGHT_UNLOAD_N = 0.015


class ContactMode(str, Enum):
    FINGER_RESIDUAL = 'finger_residual'
    PALM_RESIDUAL = 'palm_residual'
    FIXTURE_SNAG = 'fixture_snag'
    UNLOADED = 'unloaded'


@dataclass(frozen=True)
class ContactState:
    """Measured right-hand and left-anchor loads at a routing update."""

    right_digit_loads_n: tuple[float, ...]
    right_palm_n: float
    right_load_n: float
    left_force_n: float
    fixture_blocked: bool = False

    @classmethod
    def from_contacts(cls, contacts: dict, *, fixture_blocked: bool = False) -> 'ContactState':
        thumb_n = float(contacts['right_thumb_n'])
        index_n = float(contacts['right_index_n'])
        palm_n = float(contacts.get('right_palm_n', 0.0))
        digit_loads = tuple(float(load) for load in contacts.get(
            'right_digit_loads_n', (thumb_n, index_n, 0.0, 0.0, 0.0),
        ))
        other_n = float(contacts.get('right_other_n', palm_n + sum(digit_loads[2:])))
        return cls(digit_loads, palm_n, thumb_n + index_n + other_n, float(contacts['left_total_n']), fixture_blocked)

    @property
    def mode(self) -> ContactMode:
        if self.fixture_blocked:
            return ContactMode.FIXTURE_SNAG
        if self.right_load_n < RIGHT_UNLOAD_N:
            return ContactMode.UNLOADED
        finger_n = max(sum(self.right_digit_loads_n), self.right_load_n - self.right_palm_n)
        if finger_n >= RIGHT_UNLOAD_N or self.right_palm_n < RIGHT_UNLOAD_N:
            return ContactMode.FINGER_RESIDUAL
        return ContactMode.PALM_RESIDUAL
