from typing import Optional

class ParentPolicyEngine:
    @staticmethod
    def resolve_parent_id(
        policy: str,
        current_trade_id: str,
        parent_trade_id: Optional[str],
        root_trade_id: str
    ) -> Optional[str]:
        """
        Determines the parent trade ID for a new reentry based on configuration.
        
        - ROOT_PARENT: Reentries point to the very first trade of the leg sequence.
        - DIRECT_PARENT: Reentries point to the immediate predecessor trade of the sequence.
        - CUSTOM_PARENT_POLICY: Allows customizable mapping, defaults to ROOT_PARENT here.
        """
        policy_upper = policy.upper() if policy else "ROOT_PARENT"
        
        if policy_upper == "ROOT_PARENT":
            return root_trade_id
        elif policy_upper == "DIRECT_PARENT":
            return current_trade_id
        elif policy_upper == "CUSTOM_PARENT_POLICY":
            # Can be extended for custom function injection
            return root_trade_id
        else:
            return root_trade_id
