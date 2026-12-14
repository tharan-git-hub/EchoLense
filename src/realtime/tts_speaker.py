"""Text‑to‑speech utilities with pluggable back‑ends."""
import asyncio
import concurrent.futures
import os
import platform
import shutil
import subprocess
import tempfile
import time
import warnings
from abc import ABC, abstractmethod
from typing import Optional

from src.config import Config


def _run_async(coro):
    """Run a coroutine synchronously, even if an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

# Optional backend imports
try:
    import pyttsx3
    _PYTTSX3_AVAILABLE = True
except ImportError:
    pyttsx3 = None
    _PYTTSX3_AVAILABLE = False

try:
    import edge_tts
    _EDGE_TTS_AVAILABLE = True
except ImportError:
    edge_tts = None
    _EDGE_TTS_AVAILABLE = False


# ----------------------------------------------------------------------
# Shared dedup / cooldown logic
# ----------------------------------------------------------------------
class BaseSpeaker(ABC):
    """Base class that implements cooldown / deduplication."""

    def __init__(self, cooldown_seconds: float = None):
        self.cooldown = (
            cooldown_seconds
            if cooldown_seconds is not None
            else getattr(Config, "tts_cooldown_seconds", 5.0)
        )
        self._last_spoken: Optional[str] = None
        self._last_time: float = 0.0

    def speak(self, text: str) -> None:
        """Speak *text* unless it is a duplicate within the cooldown window."""
        now = time.time()
        norm = " ".join(text.strip().lower().split())
        if self._last_spoken == norm and (now - self._last_time) < self.cooldown:
            return
        self._last_spoken = norm
        self._last_time = now
        self._synthesize_and_play(text)

    @abstractmethod
    def _synthesize_and_play(self, text: str) -> None:
        """Backend‑specific synthesis + playback (blocking)."""
        ...

    async def synthesize_bytes(self, text: str) -> bytes:
        """Return raw WAV bytes for the given text."""
        raise NotImplementedError("This speaker does not support synthesize_bytes().")

    def stop(self) -> None:
        """Interrupt any ongoing utterance (best effort)."""
        pass

    def shutdown(self) -> None:
        """Clean‑up resources."""
        pass


# ----------------------------------------------------------------------
# pyttsx3 backend (offline, used by desktop app)
# ----------------------------------------------------------------------
class Pyttsx3Speaker(BaseSpeaker):
    def __init__(self, cooldown_seconds: float = None):
        if not _PYTTSX3_AVAILABLE:
            raise ImportError("pyttsx3 is not installed")
        super().__init__(cooldown_seconds)
        self._engine = pyttsx3.init()

    def _synthesize_and_play(self, text: str) -> None:
        self._engine.say(text)
        self._engine.runAndWait()

    async def synthesize_bytes(self, text: str) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            engine = pyttsx3.init()
            engine.save_to_file(text, tmp_path)
            engine.runAndWait()
            with open(tmp_path, "rb") as f:
                return f.read()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def stop(self) -> None:
        try:
            self._engine.stop()
        except Exception:
            pass

    def shutdown(self) -> None:
        try:
            self._engine.stop()
        except Exception:
            pass


# ----------------------------------------------------------------------
# edge‑tts backend (online, natural voices)
# ----------------------------------------------------------------------
class EdgeTTSSpeaker(BaseSpeaker):
    """Uses Microsoft edge‑tts (requires internet)."""

    def __init__(self, voice: str = None, cooldown_seconds: float = None):
        if not _EDGE_TTS_AVAILABLE:
            raise ImportError("edge-tts is not installed")
        super().__init__(cooldown_seconds)
        self.voice = voice or getattr(Config, "tts_voice", "en-US-AriaNeural")

    def _synthesize_and_play(self, text: str) -> None:
        _run_async(self._save_to_temp_and_play(text))

    async def _save_to_temp_and_play(self, text: str) -> None:
        communicate = edge_tts.Communicate(text, self.voice)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            await communicate.save(tmp_path)
            self._play_audio(tmp_path, text)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _play_audio(self, path: str, text: str) -> None:
        system = platform.system()
        try:
            if system == "Linux":
                for cmd in (
                    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
                    ["mpg123", "-q", path],
                    ["cvlc", "--play-and-exit", "--quiet", path],
                    ["gst-play-1.0", "--quiet", path],
                    ["paplay", path],
                ):
                    if shutil.which(cmd[0]):
                        subprocess.run(cmd, check=True, timeout=15)
                        return
                raise RuntimeError("No MP3-capable audio player found on Linux")
            elif system == "Darwin":
                subprocess.run(["afplay", path], check=True, timeout=15)
            elif system == "Windows":
                ps_script = (
                    "Add-Type -AssemblyName presentationCore; "
                    "$player = New-Object System.Windows.Media.MediaPlayer; "
                    f"$player.Open([Uri]'{path}'); $player.Play(); "
                    "Start-Sleep -Seconds 5"
                )
                subprocess.run(["powershell", "-c", ps_script], check=True, timeout=15)
            else:
                raise RuntimeError("Unsupported OS")
        except Exception:
            if _PYTTSX3_AVAILABLE:
                fallback = pyttsx3.init()
                fallback.say(text)
                fallback.runAndWait()
            else:
                raise

    # Backward-compatible alias
    _play_wav = _play_audio

    async def synthesize_bytes(self, text: str) -> bytes:
        communicate = edge_tts.Communicate(text, self.voice)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            await communicate.save(tmp_path)
            with open(tmp_path, "rb") as f:
                return f.read()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ----------------------------------------------------------------------
# Factory used by desktop realtime script
# ----------------------------------------------------------------------
def create_speaker() -> BaseSpeaker:
    if _EDGE_TTS_AVAILABLE:
        try:
            speaker = EdgeTTSSpeaker()
            _run_async(speaker.synthesize_bytes("test"))
            return speaker
        except Exception as exc:
            warnings.warn(f"edge-tts unavailable ({exc}), falling back to pyttsx3")
    if _PYTTSX3_AVAILABLE:
        return Pyttsx3Speaker()
    raise RuntimeError("No TTS backend available; install edge-tts or pyttsx3")


def TTSSpeaker() -> BaseSpeaker:
    return create_speaker()
