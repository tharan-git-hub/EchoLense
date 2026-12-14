#!/usr/bin/env python
"""Real‑time captioning + TTS from webcam."""
import argparse
import signal
import sys
import time
import cv2
import torch

from src.config import Config
from src.realtime.webcam_capture import WebcamCapture
from src.realtime.caption_worker import CaptionWorker
from src.realtime.tts_speaker import TTSSpeaker


def parse_args():
    parser = argparse.ArgumentParser(description="Real‑time image captioning with speech")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pth) – required only when not using pretrained model")
    parser.add_argument("--camera-index", type=int, default=0,
                        help="Webcam device index")
    parser.add_argument("--interval", type=float, default=None,
                        help="Minimum seconds between processed frames (overrides config)")
    parser.add_argument("--diff-threshold", type=float, default=None,
                        help="Mean absolute pixel diff threshold (overrides config)")
    parser.add_argument("--use-pretrained", action="store_true", default=None,
                        help="Force use of pretrained HF model (default: config.use_pretrained_model)")
    parser.add_argument("--no-pretrained", action="store_false", dest="use_pretrained",
                        help="Force use of custom trained model")
    return parser.parse_args()


class GracefulExit(Exception):
    pass


def _signal_handler(signum, frame):
    raise GracefulExit()


def main():
    args = parse_args()

    # Determine whether to use pretrained model
    use_pretrained = args.use_pretrained
    if use_pretrained is None:
        use_pretrained = getattr(Config, "use_pretrained_model", True)
    # Override config for CaptionWorker
    Config.use_pretrained_model = use_pretrained

    if not use_pretrained and args.checkpoint is None:
        raise SystemExit("--checkpoint is required when not using a pretrained model (use --use-pretrained to skip)")

    # Install signal handlers for Ctrl+C / SIGTERM
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Pretrained model: {use_pretrained}")

    # Initialise components
    cam = WebcamCapture(
        device_index=args.camera_index,
        diff_threshold=args.diff_threshold,
        interval_seconds=args.interval,
    )
    worker = CaptionWorker(args.checkpoint, device=device)
    tts = TTSSpeaker()

    last_spoken_caption = None
    window_name = "Real‑time Captioning (press q to quit)"

    try:
        while True:
            frame = cam.read_frame()
            if frame is None:
                print("Failed to read frame, retrying…")
                time.sleep(0.05)
                continue

            # Decide whether to run inference on this frame
            if cam.should_process(frame):
                caption = worker.process_frame(frame)
                if caption:
                    # Speak only if meaningfully different from last spoken
                    if caption != last_spoken_caption:
                        tts.speak(caption)
                        last_spoken_caption = caption

            # Overlay caption for visual debugging
            display_caption = last_spoken_caption or "…"
            cv2.putText(
                frame,
                display_caption,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    except GracefulExit:
        print("\nInterrupted – shutting down…")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        tts.shutdown()
        cam.release()
        cv2.destroyAllWindows()
        print("Cleanup complete.")


if __name__ == "__main__":
    main()