"""Latest-frame asynchronous wrapper for the relatively slow YOLO detector."""
from __future__ import annotations

import threading
import time
import multiprocessing as mp
import queue
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np
import cv2

from utils import Detection


class DetectorProtocol(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class LazyDetector:
    """Create the backend on the same worker thread that performs inference.

    This matters on ARM builds where OpenMP/PyTorch state initialized on one
    thread and consumed on another can intermittently produce corrupt output.
    """

    def __init__(self, factory: Callable[[], DetectorProtocol]) -> None:
        self._factory = factory
        self._instance: DetectorProtocol | None = None

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._instance is None:
            self._instance = self._factory()
        return self._instance.detect(frame)


@dataclass(frozen=True)
class DetectionSnapshot:
    sequence: int
    detections: list[Detection]
    frame: Optional[np.ndarray]
    inference_seconds: float


class AsyncDetector:
    """Run inference in one worker and always discard obsolete queued frames."""

    def __init__(self, detector: DetectorProtocol) -> None:
        self._detector = detector
        self._condition = threading.Condition()
        self._pending: Optional[tuple[int, np.ndarray]] = None
        self._next_sequence = 0
        self._snapshot = DetectionSnapshot(-1, [], None, 0.0)
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run,
            name="yolo-worker",
            daemon=True,
        )
        self._thread.start()

    def submit(self, frame: np.ndarray) -> int:
        """Replace any waiting frame with the newest one and return its id."""
        with self._condition:
            sequence = self._next_sequence
            self._next_sequence += 1
            self._pending = (sequence, frame.copy())
            self._condition.notify()
            return sequence

    def snapshot(self) -> DetectionSnapshot:
        with self._condition:
            return self._snapshot

    def stop(self, timeout: float = 5.0) -> None:
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify_all()
        self._thread.join(timeout=timeout)

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                sequence, frame = self._pending
                self._pending = None
            started = time.monotonic()
            detections = self._detector.detect(frame)
            elapsed = time.monotonic() - started
            with self._condition:
                self._snapshot = DetectionSnapshot(
                    sequence, detections, frame, elapsed
                )


def _detector_process_main(input_queue, output_queue, stopping) -> None:
    """Own YOLO in a dedicated process so ARM Torch never shares UI threads."""
    from detector import get_detector

    detector = get_detector()
    while not stopping.is_set():
        try:
            sequence, jpeg = input_queue.get(timeout=.2)
        except queue.Empty:
            continue
        encoded = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            continue
        started = time.monotonic()
        detections = detector.detect(frame)
        elapsed = time.monotonic() - started
        result = (sequence, detections, jpeg, elapsed)
        try:
            output_queue.put_nowait(result)
        except queue.Full:
            try:
                output_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                output_queue.put_nowait(result)
            except queue.Full:
                pass


class ProcessAsyncDetector:
    """Latest-frame detector isolated in a spawned process.

    JPEG transport is deliberate: it normalizes Picamera2-backed arrays and
    moves about 40 KB instead of pickling a 900 KB raw frame for every job.
    """

    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self._input = context.Queue(maxsize=1)
        self._output = context.Queue(maxsize=1)
        self._stopping = context.Event()
        self._next_sequence = 0
        self._snapshot = DetectionSnapshot(-1, [], None, 0.0)
        self._process = context.Process(
            target=_detector_process_main,
            args=(self._input, self._output, self._stopping),
            name="yolo-process",
            # Keep this a normal child process. PyTorch/OpenMP on ARM can
            # produce corrupt tensors inside a daemonized multiprocessing
            # child even though the same model is stable standalone.
            daemon=False,
        )
        self._process.start()

    def submit(self, frame: np.ndarray) -> int:
        sequence = self._next_sequence
        self._next_sequence += 1
        ok, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
        if not ok:
            return sequence
        item = (sequence, encoded.tobytes())
        try:
            self._input.put_nowait(item)
        except queue.Full:
            try:
                self._input.get_nowait()
            except queue.Empty:
                pass
            try:
                self._input.put_nowait(item)
            except queue.Full:
                pass
        return sequence

    def snapshot(self) -> DetectionSnapshot:
        newest = None
        while True:
            try:
                newest = self._output.get_nowait()
            except queue.Empty:
                break
        if newest is not None:
            sequence, detections, jpeg, elapsed = newest
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            self._snapshot = DetectionSnapshot(sequence, detections, frame, elapsed)
        return self._snapshot

    def stop(self, timeout: float = 5.0) -> None:
        self._stopping.set()
        self._process.join(timeout=timeout)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)
        self._input.close()
        self._output.close()
