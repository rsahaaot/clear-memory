"""Background cleanup worker.

Logical revocation is acknowledged as soon as it commits.  Physical purge
(payloads, vectors, expressions, cache rows, summary rebuild) runs here and is
retried idempotently with back-off; a job is marked COMPLETE only after the
controller has verified that no denied payload remains.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional

log = logging.getLogger("clear.cleanup")


class CleanupWorker:
    def __init__(self, memory, max_attempts: int = 5, backoff_s: float = 0.5):
        self.m = memory
        self.q: "queue.Queue[tuple[str, str, int]]" = queue.Queue()
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._t is None:
            self._t = threading.Thread(target=self._run, name="clear-cleanup", daemon=True)
            self._t.start()

    def stop(self) -> None:
        self._stop.set()
        self.q.put(("", "", -1))
        if self._t is not None:
            self._t.join(timeout=5)

    def submit(self, uid: str, op_id: str) -> None:
        self.q.put((uid, op_id, 0))

    def drain(self, timeout: float = 30.0) -> None:
        end = time.time() + timeout
        while not self.q.empty() and time.time() < end:
            time.sleep(0.02)
        time.sleep(0.05)

    def _run(self) -> None:
        while not self._stop.is_set():
            uid, op_id, attempt = self.q.get()
            if attempt < 0:
                break
            try:
                self.m.cleanup(uid, op_id)
                log.info("cleanup complete op=%s", op_id)          # ids only, never content
            except Exception as e:  # retried; logical denial already holds
                log.warning("cleanup failed op=%s attempt=%d err=%s", op_id, attempt + 1, type(e).__name__)
                if attempt + 1 < self.max_attempts:
                    time.sleep(self.backoff_s * (2 ** attempt))
                    self.q.put((uid, op_id, attempt + 1))
