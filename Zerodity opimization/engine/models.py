from dataclasses import dataclass, field
from enum import Enum
import datetime
from typing import List, Dict, Any, Optional

class PositionType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

class OptionType(str, Enum):
    CE = "CE"
    PE = "PE"

class LegState(str, Enum):
    WAITING = "WAITING"
    READY = "READY"
    ENTERED = "ENTERED"
    ACTIVE = "ACTIVE"
    EXITED = "EXITED"
    REENTRY_WAIT = "REENTRY_WAIT"
    COMPLETED = "COMPLETED"
    INITIAL_MOMENTUM_WAIT = "INITIAL_MOMENTUM_WAIT"
    LAZY_MOMENTUM_WAIT = "LAZY_MOMENTUM_WAIT"

class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"

@dataclass
class LegConfig:
    leg_id: int
    position_type: PositionType
    option_type: OptionType
    lots: int = 1
    target_premium: float = 25.0
    target_distance: Optional[float] = None
    # Stop loss and target parameters
    stop_loss_value: Optional[float] = None       # e.g. 15.0 pts
    stop_loss_type: Optional[str] = None          # 'POINTS' or 'PERCENT'
    target_profit_value: Optional[float] = None   # e.g. 90.0%
    target_profit_type: Optional[str] = None      # 'POINTS' or 'PERCENT'
    trail_sl_value: Optional[float] = None
    trail_sl_step: Optional[float] = None
    lazy_trigger_leg_id: Optional[int] = None
    reentry_limit: int = 0
    reentry_type: str = "IMMEDIATE"               # 'IMMEDIATE' or 'RE_MOMENTUM'
    reentry_momentum_pts: float = 2.0
    initial_momentum_pts: Optional[float] = None  # Decoupled initial momentum wait
    hedge_policy: Optional[str] = "CLOSE_BOTH"    # Hedge closure policy on SL hit
    hedge_for_leg_id: Optional[int] = None        # Which main leg this hedge protects
    strike_selection_policy: str = "CLOSEST_PREMIUM"
    parent_trade_policy: str = "ROOT_PARENT"

@dataclass
class StrategyConfig:
    symbol: str = "NIFTY"
    entry_time: str = "09:25:00"
    exit_time: str = "15:25:00"
    no_new_reentry_after: str = "14:30:00"
    options_data_root: str = r"f:\Exit time option\Algotest 0DTElogic and data\Option data"
    spot_data_path: str = r"f:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv"
    dte: int = 0
    premium_tolerance: float = 15.0
    legs: List[LegConfig] = field(default_factory=list)
    
    # Portfolio level configurations
    strike_selection_policy: str = "LOWER_STRIKE"
    session_close_policy: str = "FORCE_CLOSE"
    execution_price_source: str = "CLOSE"
    
    portfolio_target_value: Optional[float] = None
    portfolio_target_type: Optional[str] = "POINTS"
    portfolio_sl_value: Optional[float] = None
    portfolio_sl_type: Optional[str] = "POINTS"
    portfolio_lock_min_pnl: Optional[float] = None
    portfolio_lock_profit: Optional[float] = None
    trail_portfolio_sl_step: Optional[float] = None
    trail_portfolio_sl_value: Optional[float] = None

@dataclass
class StrategyLeg:
    leg_id: int
    position_type: PositionType
    option_type: OptionType
    lots: int
    strike: float
    ticker: str
    entry_premium: float
    expiry_date: datetime.date
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class LegExecutionState:
    trade_id: str
    parent_trade_id: Optional[str]
    leg_id: int
    strategy_id: str
    position_type: PositionType
    option_type: OptionType
    strike: float
    expiry_date: datetime.date
    ticker: str
    
    # Premium details
    entry_premium: float
    entry_time: datetime.time
    entry_date: datetime.date
    current_premium: float = 0.0
    exit_premium: Optional[float] = None
    exit_time: Optional[datetime.time] = None
    exit_reason: Optional[str] = None
    margin_used: float = 0.0
    
    # Performance tracking
    running_mtm: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    mfe: float = 0.0
    mae: float = 0.0
    holding_time_mins: int = 0
    
    # State and iteration controls
    status: LegState = LegState.WAITING
    reentry_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Order:
    order_id: str
    trade_id: str
    leg_id: int
    ticker: str
    position_type: PositionType
    option_type: OptionType
    quantity: int
    order_time: datetime.time
    order_date: datetime.date
    order_type: str  # 'MARKET', 'LIMIT', 'STOP'
    limit_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    fill_price: Optional[float] = None
    fill_time: Optional[datetime.time] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TradeRecord:
    trade_id: str
    parent_trade_id: Optional[str]
    leg_id: int
    strategy_id: str
    strike: float
    expiry: datetime.date
    option_type: OptionType
    position_type: PositionType
    entry_time: datetime.time
    exit_time: datetime.time
    entry_premium: float
    exit_premium: float
    exit_reason: str
    holding_time: int
    pnl: float
    mfe: float
    mae: float
    margin_used: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class StrategyState:
    entry_date: datetime.date
    entry_time: datetime.time
    spot_price: Optional[float]
    expiry_date: Optional[datetime.date]
    legs: List[StrategyLeg] = field(default_factory=list)
    status: str = "PENDING"
    validation_logs: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
