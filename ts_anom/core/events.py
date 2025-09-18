
from collections import defaultdict
from typing import Any, Callable, Dict, List


class Event:
    """
    Represents an event that can be emitted by the EventEmitter.
    """

    def __init__(self, name: str, data: Any = None):
        self.name = name
        self.data = data


class EventEmitter:
    """
    A simple event emitter that allows registering listeners and emitting events.
    """

    def __init__(self):
        self._listeners: Dict[str, List[Callable]] = defaultdict(list)

    def on(self, event_name: str, listener: Callable):
        """
        Register a listener for a specific event.

        Args:
            event_name (str): The name of the event to listen for.
            listener (Callable): The function to call when the event is emitted.
        """
        self._listeners[event_name].append(listener)

    def emit(self, event: Event):
        """
        Emit an event, notifying all registered listeners.

        Args:
            event (Event): The event to emit.
        """
        for listener in self._listeners[event.name]:
            listener(event)

    def off(self, event_name: str, listener: Callable):
        """
        Remove a listener for a specific event.

        Args:
            event_name (str): The name of the event.
            listener (Callable): The listener function to remove.
        """
        if listener in self._listeners[event_name]:
            self._listeners[event_name].remove(listener)
