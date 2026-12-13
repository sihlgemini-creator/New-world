import datetime
from typing import Dict
from engine.logger import get_logger
from engine.models import Order, OrderStatus, PositionType, OptionType

logger = get_logger()

class OrderManager:
    def __init__(self):
        self._orders: Dict[str, Order] = {}
        self._order_counter = 0

    def create_order(
        self,
        trade_id: str,
        leg_id: int,
        ticker: str,
        position_type: PositionType,
        option_type: OptionType,
        quantity: int,
        time_obj: datetime.time,
        date_obj: datetime.date,
        order_type: str = "MARKET",
        limit_price: float = None
    ) -> Order:
        self._order_counter += 1
        order_id = f"ORD_{date_obj.strftime('%Y%m%d')}_{self._order_counter:04d}"
        
        order = Order(
            order_id=order_id,
            trade_id=trade_id,
            leg_id=leg_id,
            ticker=ticker,
            position_type=position_type,
            option_type=option_type,
            quantity=quantity,
            order_time=time_obj,
            order_date=date_obj,
            order_type=order_type,
            limit_price=limit_price,
            status=OrderStatus.PENDING
        )
        self._orders[order_id] = order
        logger.info(f"Created pending {position_type.value} order {order_id} for {ticker} (Leg {leg_id})")
        return order

    def fill_order(self, order_id: str, fill_price: float, fill_time: datetime.time) -> Order:
        if order_id not in self._orders:
            raise ValueError(f"Order ID {order_id} not found")
        order = self._orders[order_id]
        if order.status != OrderStatus.PENDING:
            raise ValueError(f"Order {order_id} is not pending (status: {order.status.value})")
        
        order.status = OrderStatus.FILLED
        order.fill_price = fill_price
        order.fill_time = fill_time
        logger.info(f"Order {order_id} filled at {fill_price} at {fill_time}")
        return order
