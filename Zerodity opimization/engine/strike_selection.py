import re
import pandas as pd
from typing import Optional, Dict, Any, Tuple, List
from engine.models import OptionType
from engine.logger import get_logger

logger = get_logger()

class StrikeSelectionEngine:
    def __init__(self):
        # Ticker regex to extract strike: e.g. NIFTY01FEB2419950PE.NFO
        self.ticker_rx = re.compile(r'^NIFTY\d{2}[A-Z]{3}\d{2}(\d+)(CE|PE)\.NFO$')

    def extract_strike_from_ticker(self, ticker: str) -> Optional[float]:
        """Extracts the strike price as a float from the Nifty ticker symbol."""
        m = self.ticker_rx.match(ticker)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
        return None

    def select_strike(
        self,
        df: pd.DataFrame,
        option_type: OptionType,
        expiry_date: pd.Timestamp,
        target_premium: float,
        spot_price: Optional[float] = None,
        target_strike: Optional[float] = None,
        policy: str = "CLOSEST_PREMIUM",
        custom_callback: Optional[Any] = None
    ) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        """
        Filters candidates by expiry and option type, and selects the contract whose close price
        is closest to the target premium (or target strike), using the configured Policy.
        """
        logs = []
        if df.empty:
            logs.append("Empty snapshot DataFrame passed to strike selector.")
            return None, logs

        # Target expiry string in ticker: e.g. '01AUG24'
        exp_tick_str = expiry_date.strftime('%d%b%y').upper()
        
        # 1. Filter by target expiry and option type in ticker name
        type_str = option_type.value
        candidates = df[
            (df['Ticker'].str.contains(exp_tick_str, case=False)) & 
            (df['Ticker'].str.endswith(f"{type_str}.NFO", na=False))
        ].copy()

        if candidates.empty:
            msg = f"No option contracts found for expiry {exp_tick_str} and type {type_str}."
            logger.warning(msg)
            logs.append(msg)
            return None, logs

        # 2. Extract strikes and clean premiums
        candidates['Strike'] = candidates['Ticker'].apply(self.extract_strike_from_ticker)
        
        # Parse close price as float
        candidates['Close'] = pd.to_numeric(candidates['Close'], errors='coerce')
        
        # Filter out NaN, zero, or negative premiums (illiquid contracts)
        valid_candidates = candidates[
            (candidates['Close'].notna()) & 
            (candidates['Close'] > 0) & 
            (candidates['Strike'].notna())
        ].copy()

        if valid_candidates.empty:
            msg = f"Found contracts for {exp_tick_str} {type_str}, but all have invalid Close prices (NaN, <=0)."
            logger.warning(msg)
            logs.append(msg)
            return None, logs

        # 3. Calculate absolute differences
        valid_candidates['prem_diff'] = (valid_candidates['Close'] - target_premium).abs()
        if target_strike is not None:
            valid_candidates['strike_diff'] = (valid_candidates['Strike'] - target_strike).abs()
        
        # Apply policy-based sorting
        policy_upper = policy.upper() if policy else "CLOSEST_PREMIUM"
        
        if policy_upper == "CUSTOM_CALLBACK" and custom_callback is not None:
            selected_row = custom_callback(valid_candidates, target_premium, spot_price)
        else:
            if policy_upper == "NEAREST_STRIKE" and target_strike is not None:
                valid_candidates.sort_values(by=['strike_diff', 'Strike'], ascending=[True, True], inplace=True)
            elif policy_upper == "LOWER_STRIKE":
                valid_candidates.sort_values(by=['prem_diff', 'Strike'], ascending=[True, True], inplace=True)
            elif policy_upper == "HIGHER_STRIKE":
                valid_candidates.sort_values(by=['prem_diff', 'Strike'], ascending=[True, False], inplace=True)
            elif policy_upper == "NEAREST_ATM" and spot_price is not None:
                valid_candidates['atm_dist'] = (valid_candidates['Strike'] - spot_price).abs()
                valid_candidates.sort_values(by=['prem_diff', 'atm_dist'], ascending=[True, True], inplace=True)
            elif policy_upper == "FARTHEST_OTM" and spot_price is not None:
                if option_type == OptionType.CE:
                    valid_candidates.sort_values(by=['prem_diff', 'Strike'], ascending=[True, False], inplace=True)
                else:
                    valid_candidates.sort_values(by=['prem_diff', 'Strike'], ascending=[True, True], inplace=True)
            else:
                # Default to CLOSEST_PREMIUM (lower strike tie breaker)
                valid_candidates.sort_values(by=['prem_diff', 'Strike'], ascending=[True, True], inplace=True)
            
            selected_row = valid_candidates.iloc[0]
        
        ticker = selected_row['Ticker']
        close_price = float(selected_row['Close'])
        strike = float(selected_row['Strike'])
        prem_diff = float(selected_row.get('prem_diff', 0.0))
        target_v = target_strike if policy_upper == "NEAREST_STRIKE" else target_premium

        logs.append(
            f"Selected {ticker} | Strike: {strike} | Close Premium: {close_price} "
            f"(diff from target {target_v}: {prem_diff:.2f})"
        )

        # 4. Calculate distance from spot price if spot price is provided
        distance_pts = None
        distance_pct = None
        if spot_price is not None:
            distance_pts = strike - spot_price
            distance_pct = (distance_pts / spot_price) * 100
            logs.append(f"Spot price: {spot_price:.2f} | Strike distance: {distance_pts:+.2f} pts ({distance_pct:+.2f}%)")

        result = {
            'ticker': ticker,
            'strike': strike,
            'close': close_price,
            'open': float(selected_row.get('Open', close_price)),
            'high': float(selected_row.get('High', close_price)),
            'low': float(selected_row.get('Low', close_price)),
            'volume': int(selected_row.get('Volume', 0)),
            'open_interest': int(selected_row.get('Open Interest', 0)),
            'abs_diff': prem_diff,
            'target_premium': target_premium,
            'target_strike': target_strike,
            'distance_pts': distance_pts,
            'distance_pct': distance_pct
        }

        return result, logs
