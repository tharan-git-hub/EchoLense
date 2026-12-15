"""EchoLens real‑time transcriber studio page for Gradio."""
from datetime import datetime
import io
import threading
import time
import wave

import cv2
import gradio as gr
import numpy as np

from src.config import Config
from src.realtime.caption_worker import CaptionWorker
from src.realtime.tts_speaker import EdgeTTSSpeaker, Pyttsx3Speaker

# ----------------------------------------------------------------------
# Default pipeline thresholds (can be tuned live via Studio controls)
# ----------------------------------------------------------------------
DIFF_THRESHOLD = getattr(Config, "frame_diff_threshold", 30.0)
INTERVAL_SEC = getattr(Config, "frame_capture_interval_seconds", 1.0)
COOLDOWN_SEC = getattr(Config, "tts_cooldown_seconds", 5.0)
MAX_HISTORY_ITEMS = 12


def _should_process(
    frame,
    prev_frame,
    last_processed_time,
    diff_threshold: float = DIFF_THRESHOLD,
    interval_sec: float = INTERVAL_SEC,
):
    """Return True if *frame* differs enough from *prev_frame* or enough time passed."""
    if frame is None:
        return False
    now = time.time()
    if prev_frame is None or frame.shape != prev_frame.shape:
        return True
    diff = np.mean(cv2.absdiff(frame, prev_frame))
    enough_diff = diff >= diff_threshold
    enough_time = (now - last_processed_time) >= interval_sec
    return enough_diff or enough_time


# ----------------------------------------------------------------------
# Helper: generate a tiny silent WAV (0.1 s, 22050 Hz, 16-bit mono)
# ----------------------------------------------------------------------
def _silent_wav_bytes() -> bytes:
    """Return a minimal WAV containing ~0.1 s of silence."""
    sample_rate = 22050
    duration = 0.1
    n_frames = int(sample_rate * duration)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


# ----------------------------------------------------------------------
# TTS helper using EdgeTTSSpeaker (async, returns audio bytes)
# ----------------------------------------------------------------------
try:
    _edge_tts = EdgeTTSSpeaker()
except Exception:
    _edge_tts = None


async def _synthesize_to_bytes(text: str) -> bytes:
    """Generate audio bytes via edge-tts, with pyttsx3 fallback if needed."""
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
# Lazy shared CaptionWorker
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


def _format_history(entries: list[tuple[str, str]]) -> str:
    if not entries:
        return ""
    return "\n".join(f"[{ts}]  {text}" for ts, text in reversed(entries))


# ----------------------------------------------------------------------
# Main streaming callback (async)
# ----------------------------------------------------------------------
async def _process_stream(
    frame,
    prev_frame,
    last_proc_time,
    last_spoken_caption,
    last_spoken_time,
    audio_enabled,
    debug_log,
    history=None,
    diff_threshold: float = DIFF_THRESHOLD,
    interval_sec: float = INTERVAL_SEC,
    cooldown_sec: float = COOLDOWN_SEC,
    mute_tts: bool = False,
):
    """Gradio streaming callback (async)."""
    caption_out = gr.skip()
    audio_out = gr.skip()
    new_prev = prev_frame
    new_proc_time = last_proc_time
    new_spoken_caption = last_spoken_caption
    new_spoken_time = last_spoken_time
    debug_out = gr.skip()
    history_list = list(history) if history else []
    history_out = gr.skip()

    if frame is None:
        return (
            caption_out,
            audio_out,
            new_prev,
            new_proc_time,
            new_spoken_caption,
            new_spoken_time,
            "[FrameSelect] empty frame",
            history_out,
            history_list,
        )

    if _should_process(
        frame,
        prev_frame,
        last_proc_time,
        diff_threshold=diff_threshold,
        interval_sec=interval_sec,
    ):
        new_prev = frame.copy()
        new_proc_time = time.time()

        t0 = time.perf_counter()
        caption = get_caption_worker().process_frame(frame, color_order="rgb")
        latency_ms = int((time.perf_counter() - t0) * 1000)

        if caption:
            caption_out = caption
            if not history_list or history_list[-1][1] != caption:
                ts = datetime.now().strftime("%H:%M:%S")
                history_list.append((ts, caption))
                history_list = history_list[-MAX_HISTORY_ITEMS:]
                history_out = _format_history(history_list)

            now = time.time()
            if (
                last_spoken_caption is None
                or caption != last_spoken_caption
                or (now - last_spoken_time) >= cooldown_sec
            ):
                if audio_enabled and not mute_tts:
                    audio_bytes = await _synthesize_to_bytes(caption)
                    audio_out = audio_bytes
                    new_spoken_caption = caption
                    new_spoken_time = now
                    debug_out = (
                        f"[OK {latency_ms}ms] TTS {len(audio_bytes):,} B → {caption[:48]}"
                    )
                elif mute_tts:
                    debug_out = f"[OK {latency_ms}ms] TTS muted"
                else:
                    debug_out = f"[OK {latency_ms}ms] TTS waiting for Enable Audio"
            else:
                debug_out = f"[OK {latency_ms}ms] TTS skipped (cooldown {cooldown_sec:.1f}s)"
        else:
            debug_out = f"[CaptionWorker {latency_ms}ms] returned None"
    else:
        debug_out = "[FrameSelect] skipped (below threshold & interval)"

    return (
        caption_out,
        audio_out,
        new_prev,
        new_proc_time,
        new_spoken_caption,
        new_spoken_time,
        debug_out,
        history_out,
        history_list,
    )


def _status_badge_html(active: bool) -> str:
    if active:
        return (
            "<div class='el-status-pill el-status-pill--active'>"
            "<span class='el-status-dot'></span>Audio Active"
            "</div>"
        )
    return (
        "<div class='el-status-pill el-status-pill--locked'>"
        "<span class='el-status-dot'></span>Audio Locked — Click Enable Audio"
        "</div>"
    )


# ----------------------------------------------------------------------
# Page builder
# ----------------------------------------------------------------------
def build_transcriber_page():
    """Create and return the transcriber Gradio components + wiring."""
    with gr.Group(
        elem_id="transcriber-page",
        elem_classes=["el-page-wrapper", "el-studio-shell"],
    ) as transcriber_group:
        # ---- Studio Top Bar ----
        with gr.Row(elem_classes=["el-studio-bar"]):
            back_btn = gr.Button(
                "← Back to Home",
                variant="secondary",
                size="sm",
                elem_id="back-btn",
                scale=0,
            )
            gr.HTML(
                """
                <div class="el-studio-heading">
                  <h2>Live Vision Studio</h2>
                  <p>Stream camera frames for real-time descriptions and spoken narration</p>
                </div>
                """,
                container=False,
                padding=False,
                apply_default_css=False,
            )
            audio_status_html = gr.HTML(
                _status_badge_html(False),
                elem_id="audio-status",
                container=False,
                padding=False,
                apply_default_css=False,
            )

        audio_enabled_state = gr.State(value=False)
        history_state = gr.State(value=[])

        # ---- 2-Column Studio Grid ----
        with gr.Row(elem_classes=["el-studio-grid"]):
            # Left: Camera & primary controls
            with gr.Column(scale=7, min_width=340, elem_classes=["el-camera-panel"]):
                webcam = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    label="Camera Feed",
                    elem_id="webcam-feed",
                    elem_classes=["el-camera-frame"],
                )
                with gr.Row(elem_classes=["el-action-bar"]):
                    enable_btn = gr.Button(
                        "🔊 Enable Audio",
                        variant="primary",
                        elem_id="enable-audio-btn",
                        elem_classes=["el-enable-audio-btn"],
                        scale=2,
                    )
                    mute_toggle = gr.Checkbox(
                        value=False,
                        label="Mute Speech",
                        elem_id="mute-tts-toggle",
                        scale=1,
                    )
                    clear_btn = gr.Button(
                        "Clear Log",
                        variant="secondary",
                        elem_id="clear-history-btn",
                        scale=1,
                    )

            # Right: Caption, audio output, history & pipeline controls
            with gr.Column(scale=5, min_width=300, elem_classes=["el-narration-panel"]):
                caption_box = gr.Textbox(
                    label="Live Scene Caption",
                    placeholder="Start your camera stream to see scene descriptions…",
                    interactive=False,
                    elem_id="caption-box",
                    elem_classes=["el-caption-box"],
                    lines=3,
                    max_lines=4,
                )

                audio_player = gr.Audio(
                    label="Spoken Output",
                    autoplay=True,
                    streaming=False,
                    elem_id="audio-player",
                    elem_classes=["el-audio-player"],
                    visible=True,
                )

                history_box = gr.Textbox(
                    label="Recent Narration History",
                    placeholder="Timestamped scene history will appear here…",
                    interactive=False,
                    elem_id="history-log",
                    elem_classes=["el-history-box"],
                    lines=5,
                    max_lines=7,
                )

                with gr.Accordion("Pipeline Controls", open=False, elem_classes=["el-accordion"]):
                    diff_slider = gr.Slider(
                        minimum=5,
                        maximum=80,
                        value=DIFF_THRESHOLD,
                        step=1,
                        label="Scene Change Threshold",
                        info="Mean pixel diff (0–255) to trigger immediate captioning",
                    )
                    interval_slider = gr.Slider(
                        minimum=0.5,
                        maximum=5.0,
                        value=INTERVAL_SEC,
                        step=0.25,
                        label="Max Capture Interval (s)",
                        info="Fallback cadence when the scene stays static",
                    )
                    cooldown_slider = gr.Slider(
                        minimum=1.0,
                        maximum=15.0,
                        value=COOLDOWN_SEC,
                        step=0.5,
                        label="Speech Repeat Cooldown (s)",
                        info="Wait time before repeating an identical caption",
                    )

                with gr.Accordion("Telemetry & Debug Log", open=False, elem_classes=["el-accordion"]):
                    debug_box = gr.Textbox(
                        label="Latest Frame Event",
                        interactive=False,
                        elem_id="debug-log",
                        elem_classes=["el-debug-log"],
                        lines=2,
                        max_lines=3,
                    )

    # ------------------------------------------------------------------
    # Unlock browser autoplay via silent WAV clip
    # ------------------------------------------------------------------
    def _enable_audio():
        return (
            _silent_wav_bytes(),
            True,
            _status_badge_html(True),
            gr.update(value="✓ Audio Enabled", interactive=False),
        )

    enable_btn.click(
        _enable_audio,
        inputs=None,
        outputs=[audio_player, audio_enabled_state, audio_status_html, enable_btn],
    )

    # ------------------------------------------------------------------
    # Frame-selection & dedup state
    # ------------------------------------------------------------------
    prev_frame_state = gr.State(value=None)
    last_proc_time_state = gr.State(value=0.0)
    last_spoken_caption_state = gr.State(value=None)
    last_spoken_time_state = gr.State(value=0.0)

    # ------------------------------------------------------------------
    # Clear narration history & reset spoken cache
    # ------------------------------------------------------------------
    def _clear_history():
        return "", "", [], None, 0.0, "[History] cleared"

    clear_btn.click(
        _clear_history,
        inputs=None,
        outputs=[
            caption_box,
            history_box,
            history_state,
            last_spoken_caption_state,
            last_spoken_time_state,
            debug_box,
        ],
    )

    # ------------------------------------------------------------------
    # Streaming handler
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
            history_state,
            diff_slider,
            interval_slider,
            cooldown_slider,
            mute_toggle,
        ],
        outputs=[
            caption_box,
            audio_player,
            prev_frame_state,
            last_proc_time_state,
            last_spoken_caption_state,
            last_spoken_time_state,
            debug_box,
            history_box,
            history_state,
        ],
    )

    return transcriber_group, back_btn
