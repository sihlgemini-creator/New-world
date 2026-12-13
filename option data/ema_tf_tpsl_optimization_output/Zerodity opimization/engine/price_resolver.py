from typing import Dict

class PriceResolver:
    @staticmethod
    def resolve_price(ohlc: Dict[str, float], source: str) -> float:
        """
        Resolves the premium price using the specified pricing source.
        
        Supported sources:
        - OPEN, HIGH, LOW, CLOSE
        - OHLC AVERAGE: (Open + High + Low + Close) / 4
        - TYPICAL PRICE: (High + Low + Close) / 3
        - WEIGHTED PRICE: (High + Low + 2 * Close) / 4
        - FUTURE TICK ENGINE: Default fallback to CLOSE
        """
        source_upper = source.upper() if source else "CLOSE"
        
        # Ensure we have all necessary fields, fallback if missing
        open_val = ohlc.get("Open", ohlc.get("Close", 0.0))
        high_val = ohlc.get("High", ohlc.get("Close", 0.0))
        low_val = ohlc.get("Low", ohlc.get("Close", 0.0))
        close_val = ohlc.get("Close", 0.0)
        
        if source_upper == "OPEN":
            return open_val
        elif source_upper == "HIGH":
            return high_val
        elif source_upper == "LOW":
            return low_val
        elif source_upper == "CLOSE":
            return close_val
        elif source_upper == "OHLC AVERAGE":
            return (open_val + high_val + low_val + close_val) / 4.0
        elif source_upper == "TYPICAL PRICE":
            return (high_val + low_val + close_val) / 3.0
        elif source_upper == "WEIGHTED PRICE":
            return (high_val + low_val + 2.0 * close_val) / 4.0
        elif source_upper == "FUTURE TICK ENGINE":
            return close_val
        else:
            return close_val
