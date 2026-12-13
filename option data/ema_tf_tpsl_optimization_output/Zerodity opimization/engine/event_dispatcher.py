from typing import Callable, Dict, List, Any
from engine.logger import get_logger

logger = get_logger()

class EventDispatcher:
    def __init__(self):
        self._listeners: Dict[str, List[Callable[[Any], None]]] = {}

    def register_listener(self, event_type: str, listener: Callable[[Any], None]) -> None:
        """Registers a listener callback for a specific event type."""
        if event_type not in self._listeners:
            self._listeners[event_type] = []
        self._listeners[event_type].append(listener)
        logger.debug(f"Registered listener for event: {event_type}")

    def dispatch(self, event_type: str, event_data: Any) -> None:
        """Publishes an event to all registered listeners."""
        listeners = self._listeners.get(event_type, [])
        logger.debug(f"Dispatching event {event_type} to {len(listeners)} listeners")
        for listener in listeners:
            try:
                listener(event_data)
            except Exception as e:
                logger.error(f"Error executing listener for {event_type}: {e}")
                raise
