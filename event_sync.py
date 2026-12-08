"""Background exactly-once delivery for locally committed robot events."""
from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from event_store import EventStore
from robot_api_client import RobotApiClient, RobotApiError

logger = logging.getLogger(__name__)


class EventSyncWorker:
    def __init__(
        self,
        store: EventStore,
        client: RobotApiClient,
        on_receipt: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self.store = store
        self.client = client
        self.on_receipt = on_receipt
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="bmo-event-outbox", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def notify(self) -> None:
        self._wake.set()

    def drain_once(self) -> int:
        processed = 0
        for item in self.store.pending_outbox(limit=10):
            event_key = str(item["event_key"])
            payload = dict(item["payload"])
            try:
                receipt = self.client.post_event(payload)
            except RobotApiError as exc:
                if exc.code == "network_error":
                    try:
                        receipt = self.client.get_event(event_key)
                    except RobotApiError:
                        receipt = None
                    if receipt is None:
                        self.store.mark_outbox_failed(event_key, str(exc))
                        continue
                else:
                    permanent = exc.status in {400, 401, 403, 404, 409, 410, 422}
                    self.store.mark_outbox_failed(event_key, f"{exc.code}: {exc}", permanent=permanent)
                    continue
            self.store.mark_outbox_synced(event_key, receipt)
            processed += 1
            if self.on_receipt:
                try:
                    self.on_receipt(receipt)
                except Exception:
                    logger.exception("Receipt callback failed")
        return processed

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.drain_once()
            except Exception:
                logger.exception("Outbox drain failed")
            self._wake.wait(2.0)
            self._wake.clear()
