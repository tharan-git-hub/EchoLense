#!/usr/bin/env python3
"""
Standalone TTS synthesis sanity check.
Runs the same synthesis path used in production (EdgeTTSSpeaker -> pyttsx3 fallback)
and writes a WAV file to the project root so you can play it with any media player.
"""

import asyncio
import sys
from pathlib import Path

# Ensure src is on the path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.realtime.tts_speaker import EdgeTTSSpeaker

TEST_TEXT = "This is a test of the EchoLens text‑to‑speech pipeline."
OUT_STEM = ROOT / "test_tts_output"


async def main():
    speaker = EdgeTTSSpeaker()  # outputs MP3 bytes
    print("Synthesising…")
    audio_bytes = await speaker.synthesize_bytes(TEST_TEXT)

    if not audio_bytes:
        print("❌  synthesize_bytes returned empty bytes")
        return 1

    is_wav = audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"
    is_mp3 = audio_bytes[:3] == b"ID3" or (len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0)
    ext = ".wav" if is_wav else ".mp3"
    out_path = OUT_STEM.with_suffix(ext)

    out_path.write_bytes(audio_bytes)
    size = out_path.stat().st_size
    print(f"✅  Wrote {size:,} bytes to {out_path}")

    if is_wav:
        print("✅  WAV header looks correct")
    elif is_mp3:
        print("✅  MP3 header looks correct")
    else:
        print("⚠️  Unrecognised audio header")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))