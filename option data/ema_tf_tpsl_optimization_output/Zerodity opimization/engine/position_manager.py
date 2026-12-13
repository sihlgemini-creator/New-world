from typing import Dict, List, Optional
from engine.logger import get_logger
from engine.models import LegExecutionState, LegState
from engine.state_machine import LegStateMachine

logger = get_logger()

class PositionManager:
    def __init__(self):
        self.legs: Dict[str, LegExecutionState] = {}
        self.state_machines: Dict[str, LegStateMachine] = {}

    def add_leg(self, leg_state: LegExecutionState) -> None:
        """Adds a new leg to the tracker and initializes its state machine."""
        self.legs[leg_state.trade_id] = leg_state
        self.state_machines[leg_state.trade_id] = LegStateMachine(
            leg_id=leg_state.trade_id,
            initial_state=leg_state.status
        )

    def rename_leg(self, old_trade_id: str, new_trade_id: str) -> None:
        """Renames a leg's trade ID in the position tracker keys."""
        if old_trade_id not in self.legs:
            raise ValueError(f"Leg {old_trade_id} not found in Position Manager")
        if new_trade_id in self.legs:
            raise ValueError(f"Duplicate leg ID {new_trade_id} in Position Manager")
            
        leg = self.legs.pop(old_trade_id)
        leg.trade_id = new_trade_id
        self.legs[new_trade_id] = leg
        
        sm = self.state_machines.pop(old_trade_id)
        sm.leg_id = new_trade_id
        self.state_machines[new_trade_id] = sm

    def get_legs_by_status(self, status: LegState) -> List[LegExecutionState]:
        """Returns all tracked legs that are in the specified status."""
        return [leg for leg in self.legs.values() if leg.status == status]

    def get_all_legs(self) -> List[LegExecutionState]:
        """Returns all tracked legs."""
        return list(self.legs.values())

    def get_leg(self, trade_id: str) -> Optional[LegExecutionState]:
        """Retrieves a specific leg by its trade ID."""
        return self.legs.get(trade_id)

    def update_leg_status(self, trade_id: str, new_status: LegState) -> None:
        """Transitions the state machine and updates the leg status field."""
        if trade_id not in self.legs:
            raise ValueError(f"Leg {trade_id} not found in Position Manager")
        self.state_machines[trade_id].transition_to(new_status)
        self.legs[trade_id].status = new_status

    def calculate_portfolio_pnl(self) -> float:
        """Sums the running MTM of all legs in the strategy."""
        return sum(leg.running_mtm for leg in self.legs.values())

    def get_active_and_entered_legs_snapshot(self) -> List[LegExecutionState]:
        """Returns a copy of the list of legs in ACTIVE or ENTERED state to avoid iteration mutation."""
        return [leg for leg in list(self.legs.values()) if leg.status in (LegState.ACTIVE, LegState.ENTERED)]
