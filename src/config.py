"""Configuration constants for the captioning pipeline."""
from dataclasses import dataclass
import torch


@dataclass
class Config:
    # Data
    vocab_size: int = 10000          # will be overwritten after vocab is built
    # Model
    embedding_dim: int = 512
    hidden_dim: int = 512
    attention_dim: int = 512
    use_attention: bool = False
    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    num_epochs: int = 10
    # Paths
    processed_dir: str = "data/processed"
    # Real‑time
    frame_diff_threshold: float = 30.0
    frame_capture_interval_seconds: float = 1.0
    tts_cooldown_seconds: float = 5.0
    # TTS voice for edge-tts
    tts_voice: str = "en-US-AriaNeural"
    # Pretrained model switch
    use_pretrained_model: bool = True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


Config = Config()