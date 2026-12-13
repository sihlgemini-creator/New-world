from engine.logger import get_logger
from engine.models import LegState

logger = get_logger()

class LegStateMachine:
    # Strict list of valid state transitions
    VALID_TRANSITIONS = {
        LegState.WAITING: {LegState.READY, LegState.ENTERED, LegState.LAZY_MOMENTUM_WAIT, LegState.COMPLETED},
        LegState.READY: {LegState.ENTERED, LegState.WAITING, LegState.COMPLETED},
        LegState.ENTERED: {LegState.ACTIVE, LegState.EXITED, LegState.COMPLETED},
        LegState.ACTIVE: {LegState.EXITED, LegState.COMPLETED},
        LegState.EXITED: {LegState.REENTRY_WAIT, LegState.COMPLETED},
        LegState.REENTRY_WAIT: {LegState.READY, LegState.ENTERED, LegState.COMPLETED},
        LegState.INITIAL_MOMENTUM_WAIT: {LegState.ENTERED, LegState.COMPLETED},
        LegState.LAZY_MOMENTUM_WAIT: {LegState.ENTERED, LegState.COMPLETED},
        LegState.COMPLETED: set()
    }

    def __init__(self, leg_id: str, initial_state: LegState = LegState.WAITING):
        self.leg_id = leg_id
        self._current_state = initial_state

    @property
    def current_state(self) -> LegState:
        return self._current_state

    def transition_to(self, target_state: LegState) -> None:
        """
        Transitions the leg to a new state if valid.
        Raises ValueError if the transition is not allowed.
        """
        if target_state == self._current_state:
            return

        allowed = self.VALID_TRANSITIONS.get(self._current_state, set())
        if target_state not in allowed:
            msg = f"Invalid state transition for Leg {self.leg_id}: {self._current_state.value} -> {target_state.value}"
            logger.error(msg)
            raise ValueError(msg)

        logger.info(f"Leg {self.leg_id} transitioned: {self._current_state.value} -> {target_state.value}")
        self._current_state = target_state
