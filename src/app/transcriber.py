"""EchoLens real‑time transcriber page for Gradio."""
import io
import threading
import time
import wave

import cv2
import gradio as gr
import numpy as np

from src.realtime.caption_worker import CaptionWorker
from src.realtime.tts_speaker import EdgeTTSSpeaker, Pyttsx3Speaker
from src.config import Config

# ----------------------------------------------------------------------
# Frame‑selection logic (mirrors WebcamCapture.should_process)
# ----------------------------------------------------------------------
DIFF_THRESHOLD = getattr(Config, "frame_diff_threshold", 30.0)
INTERVAL_SEC = getattr(Config, "frame_capture_interval_seconds", 1.0)
COOLDOWN_SEC = getattr(Config, "tts_cooldown_seconds", 5.0)

def _should_process(frame, prev_frame, last_processed_time):
    """Return True if *frame* differs enough from *prev_frame* or enough time passed."""
    if frame is None:
        return False
    now = time.time()
    if prev_frame is None or frame.shape != prev_frame.shape:
        return True
    diff = np.mean(cv2.absdiff(frame, prev_frame))
    enough_diff = diff >= DIFF_THRESHOLD
    enough_time = (now - last_processed_time) >= INTERVAL_SEC
    return enough_diff or enough_time


# ----------------------------------------------------------------------
# Helper: generate a tiny silent WAV (0.1 s, 22050 Hz, 16‑bit mono)
# ----------------------------------------------------------------------
def _silent_wav_bytes() -> bytes:
    """Return a minimal WAV containing ~0.1 s of silence."""
    sample_rate = 22050
    duration = 0.1                     # seconds
    n_frames = int(sample_rate * duration)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)             # 16‑bit
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


# ----------------------------------------------------------------------
# TTS helper using EdgeTTSSpeaker (async, returns WAV bytes)
# ----------------------------------------------------------------------
try:
    _edge_tts = EdgeTTSSpeaker()
except Exception:
    _edge_tts = None

async def _synthesize_to_bytes(text: str) -> bytes:
    """Generate WAV bytes via edge‑tts, with pyttsx3 fallback if needed."""
    if _edge_tts is not None:
        try:
            return await _edge_tts.synthesize_bytes(text)
        except Exception as exc:
            print(f"[TTS] edge-tts failed, falling back to pyttsx3: {exc}")
    try:
        speaker = Pyttsx3Speaker()
        return await speaker.synthesize_bytes(text)
    except Exception as exc:
        print(f"[TTS] pyttsx3 fallback failed: {exc}")
        return _silent_wav_bytes()


# ----------------------------------------------------------------------
# Main streaming callback (async)
# ----------------------------------------------------------------------
_caption_worker = None
_worker_lock = threading.Lock()


def get_caption_worker() -> CaptionWorker:
    """Lazily instantiate and cache the shared CaptionWorker."""
    global _caption_worker
    if _caption_worker is None:
        with _worker_lock:
            if _caption_worker is None:
                _caption_worker = CaptionWorker()
    return _caption_worker


async def _process_stream(frame, prev_frame, last_proc_time,
                          last_spoken_caption, last_spoken_time,
                          audio_enabled, debug_log):
    """
    Gradio streaming callback (async).
    Returns:
        caption_text (str or gr.skip),
        audio_bytes (bytes or gr.skip),
        new_prev_frame,
        new_last_proc_time,
        new_last_spoken_caption,
        new_last_spoken_time,
        debug_log_update (str or gr.skip)
    """
    caption_out = gr.skip()
    audio_out = gr.skip()
    new_prev = prev_frame
    new_proc_time = last_proc_time
    new_spoken_caption = last_spoken_caption
    new_spoken_time = last_spoken_time
    debug_out = gr.skip()

    if frame is None:
        return (caption_out, audio_out,
                new_prev, new_proc_time,
                new_spoken_caption, new_spoken_time,
                "[FrameSelect] empty frame")

    if _should_process(frame, prev_frame, last_proc_time):
        new_prev = frame.copy()
        new_proc_time = time.time()

        # Gradio webcam gr.Image yields RGB numpy arrays
        caption = get_caption_worker().process_frame(frame, color_order="rgb")
        if caption:
            caption_out = caption
            now = time.time()
            if (last_spoken_caption is None or
                caption != last_spoken_caption or
                (now - last_spoken_time) >= COOLDOWN_SEC):
                if audio_enabled:
                    wav_bytes = await _synthesize_to_bytes(caption)
                    audio_out = wav_bytes
                    new_spoken_caption = caption
                    new_spoken_time = now
                    debug_out = f"[TTS] sent {len(wav_bytes)} bytes for caption: {caption[:40]}"
                else:
                    debug_out = "[TTS] skipped – audio not yet enabled"
            else:
                debug_out = "[TTS] skipped – cooldown / duplicate caption"
        else:
            debug_out = "[CaptionWorker] returned None"
    else:
        debug_out = "[FrameSelect] skipped"

    return (caption_out, audio_out,
            new_prev, new_proc_time,
            new_spoken_caption, new_spoken_time,
            debug_out)


# ----------------------------------------------------------------------
# Page builder
# ----------------------------------------------------------------------
def build_transcriber_page():
    """Create and return the transcriber Gradio components + wiring."""
    with gr.Group(elem_id="transcriber-page", elem_classes=["page-wrapper", "transcriber-card"]) as transcriber_group:
        gr.Markdown("## 🎙️ Live Transcriber")

        # ---- Enable Audio button (unlocks autoplay) ----
        enable_btn = gr.Button("Enable Audio", variant="primary", elem_id="enable-audio-btn", elem_classes=["enable-audio-btn"])
        audio_status = gr.Markdown("", elem_id="audio-status")
        audio_enabled_state = gr.State(value=False)

        # ---- Webcam feed ----
        webcam = gr.Image(sources=["webcam"], streaming=True, label="Camera", elem_id="webcam-feed", elem_classes=["camera-frame"])

        # ---- Live caption display ----
        caption_box = gr.Textbox(label="Live caption", interactive=False,
                                 elem_id="caption-box", elem_classes=["caption-box"], lines=2, max_lines=3)

        # ---- Audio player (visible so autoplay works reliably) ----
        audio_player = gr.Audio(label="TTS output", autoplay=True, streaming=False,
                                elem_id="audio-player", visible=True)

        # ---- Hidden debug log textbox (visible in dev if you flip `visible=True`) ----
        debug_box = gr.Textbox(label="Debug log", visible=False, elem_id="debug-log", elem_classes=["debug-log"])

        # ---- Back button ----
        back_btn = gr.Button("← Back to Home", variant="secondary", elem_id="back-btn")

    # ------------------------------------------------------------------
    # Wire Enable Audio button: play a tiny silent clip to unlock autoplay
    # ------------------------------------------------------------------
    def _enable_audio():
        return (_silent_wav_bytes(),
                gr.update(value=True),          # audio_enabled_state
                "✅ Audio enabled – you should now hear captions",
                gr.update(interactive=False))   # disable button after use

    enable_btn.click(
        _enable_audio,
        inputs=None,
        outputs=[audio_player, audio_enabled_state, audio_status, enable_btn],
    )

    # ------------------------------------------------------------------
    # State variables for frame selection, TTS dedup, and audio‑enabled flag
    # ------------------------------------------------------------------
    prev_frame_state = gr.State(value=None)
    last_proc_time_state = gr.State(value=0.0)
    last_spoken_caption_state = gr.State(value=None)
    last_spoken_time_state = gr.State(value=0.0)

    # ------------------------------------------------------------------
    # Wire streaming: every webcam frame triggers callback
    # ------------------------------------------------------------------
    webcam.stream(
        fn=_process_stream,
        inputs=[
            webcam,
            prev_frame_state,
            last_proc_time_state,
            last_spoken_caption_state,
            last_spoken_time_state,
            audio_enabled_state,
            debug_box,
        ],
        outputs=[
            caption_box,
            audio_player,
            prev_frame_state,
            last_proc_time_state,
            last_spoken_caption_state,
            last_spoken_time_state,
            debug_box,
        ],
    )

    return transcriber_group, back_btn