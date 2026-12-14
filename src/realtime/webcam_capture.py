"""Real‑time webcam capture utilities."""
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import Config


class WebcamCapture:
    """
    Thin wrapper around ``cv2.VideoCapture`` that provides:

    * ``read_frame()`` – returns the latest BGR frame as ``np.ndarray`` or ``None``.
    * ``should_process(frame, previous_frame)`` – decides whether the new frame
      is sufficiently different from the previously processed one **or** whether
      the configured time interval has elapsed.
    * Context‑manager support (``with WebcamCapture() as cap: …``) for automatic
      resource cleanup.
    """

    def __init__(
        self,
        device_index: int = 0,
        diff_threshold: float = None,
        interval_seconds: float = None,
    ):
        """
        Parameters
        ----------
        device_index : int
            Index of the video capture device (default ``0``).
        diff_threshold : float, optional
            Mean absolute pixel difference (0‑255) above which a frame is
            considered "different enough". If ``None`` falls back to
            ``Config.frame_diff_threshold`` (default ``30.0``).
        interval_seconds : float, optional
            Minimum time (seconds) between two processed frames. If ``None`` falls
            back to ``Config.frame_capture_interval_seconds`` (default ``1.0``).
        """
        self.device_index = device_index
        self.cap = cv2.VideoCapture(device_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open webcam device {device_index}")

        # Configurable thresholds with sensible defaults (respect explicit 0.0)
        self.diff_threshold = (
            diff_threshold if diff_threshold is not None else getattr(Config, "frame_diff_threshold", 30.0)
        )
        self.interval_seconds = (
            interval_seconds if interval_seconds is not None else getattr(Config, "frame_capture_interval_seconds", 1.0)
        )

        self._last_processed_time: float = 0.0
        self._previous_frame: Optional[np.ndarray] = None

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def read_frame(self) -> Optional[np.ndarray]:
        """
        Grab a single frame from the camera.

        Returns
        -------
        np.ndarray | None
            BGR image (height, width, 3) or ``None`` if the read failed.
        """
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def should_process(self, frame: np.ndarray, previous_frame: Optional[np.ndarray] = None) -> bool:
        """
        Decide whether *frame* should be sent to the captioning model.

        A frame is processed when **either**

        * the mean absolute pixel difference to *previous_frame* exceeds
          ``diff_threshold``, **or**
        * ``interval_seconds`` have passed since the last processed frame.

        Parameters
        ----------
        frame : np.ndarray
            Current BGR frame.
        previous_frame : np.ndarray | None
            The frame that was last sent to the model. If ``None`` the internal
            ``_previous_frame`` is used.

        Returns
        -------
        bool
            ``True`` if the frame should be processed.
        """
        now = time.time()
        time_elapsed = now - self._last_processed_time

        # Always process the very first frame
        if previous_frame is None and self._previous_frame is None:
            self._previous_frame = frame.copy()
            self._last_processed_time = now
            return True

        ref_frame = previous_frame if previous_frame is not None else self._previous_frame

        if frame.shape != ref_frame.shape:
            self._previous_frame = frame.copy()
            self._last_processed_time = now
            return True

        # Mean absolute difference (0‑255)
        diff = np.mean(cv2.absdiff(frame, ref_frame))
        enough_diff = diff >= self.diff_threshold
        enough_time = time_elapsed >= self.interval_seconds

        if enough_diff or enough_time:
            self._previous_frame = frame.copy()
            self._last_processed_time = now
            return True
        return False

    # ---------------------------------------------------------------------
    # Context‑manager / cleanup
    # ---------------------------------------------------------------------
    def release(self) -> None:
        """Release the camera and close any OpenCV windows."""
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()

    def __enter__(self) -> "WebcamCapture":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


# -------------------------------------------------------------------------
# Simple sanity‑check when run directly
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("Opening webcam… press 'q' to quit.")
    with WebcamCapture() as cam:
        while True:
            frame = cam.read_frame()
            if frame is None:
                print("Failed to read frame.")
                break

            cv2.imshow("Webcam preview (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    print("Webcam test finished.")