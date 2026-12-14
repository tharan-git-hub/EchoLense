#!/usr/bin/env python3
"""
Minimal Gradio app to verify that a generated audio file can be played
via gr.Audio(autoplay=True) when a button is clicked.
"""

import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.realtime.tts_speaker import EdgeTTSSpeaker

TEST_TEXT = "Gradio audio playback test."
OUT_PATH = ROOT / "test_gradio_audio.mp3"

_speaker = EdgeTTSSpeaker()


async def _ensure_test_file():
    """Generate the test audio once (cached)."""
    if not OUT_PATH.exists():
        audio = await _speaker.synthesize_bytes(TEST_TEXT)
        OUT_PATH.write_bytes(audio)
        print(f"Generated test file {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


async def play_test():
    """Called when the button is clicked – returns the path to the audio file."""
    await _ensure_test_file()
    # Gradio will serve this file and autoplay because the component has autoplay=True
    return str(OUT_PATH)


with gr.Blocks() as demo:
    gr.Markdown("## Minimal Gradio audio playback test")
    btn = gr.Button("Play Test Sound", variant="primary")
    audio = gr.Audio(label="Test output", autoplay=True, visible=True)

    btn.click(fn=play_test, inputs=None, outputs=audio)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, share=False)