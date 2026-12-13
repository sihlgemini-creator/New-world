from engine.models import LegExecutionState

class SessionCloseEngine:
    @staticmethod
    def get_exit_action(
        policy: str,
        leg: LegExecutionState
    ) -> str:
        """
        Determines the exit action for an active leg at the session end time.
        
        Supported policies:
        - FORCE_CLOSE: Force close immediately at the session end.
        - HOLD_POSITION / BTST / POSITIONAL: Keep position open, do not force close.
        - ROLL_TO_NEXT_SESSION: Roll position over, record as roll.
        - CUSTOM: User-defined action.
        
        Returns one of: "FORCE_CLOSE", "HOLD", "ROLL"
        """
        policy_upper = policy.upper() if policy else "FORCE_CLOSE"
        
        if policy_upper == "FORCE_CLOSE":
            return "FORCE_CLOSE"
        elif policy_upper in ["HOLD_POSITION", "BTST", "POSITIONAL"]:
            return "HOLD"
        elif policy_upper == "ROLL_TO_NEXT_SESSION":
            return "ROLL"
        elif policy_upper == "CUSTOM":
            return "FORCE_CLOSE"
        else:
            return "FORCE_CLOSE"
