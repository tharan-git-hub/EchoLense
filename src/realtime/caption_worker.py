"""Caption inference worker – loads model once, runs per‑frame inference."""
from pathlib import Path
import torch
import cv2
import numpy as np
from PIL import Image

from src.config import Config
from src.vocabulary import Vocabulary
from src.model.captioning_model import ImageCaptioningModel
from src.dataset import IMG_TRANSFORM
from src.realtime.pretrained_caption_model import PretrainedCaptioner


class CaptionWorker:
    """
    Heavy model / vocab are loaded in __init__ so that process_frame()
    only does a forward pass.
    """

    def __init__(self, checkpoint_path: str = None, device: torch.device = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_pretrained = getattr(Config, "use_pretrained_model", True)

        if self.use_pretrained:
            # Pretrained HF model
            self.pretrained = PretrainedCaptioner()
            self.vocab = None
            self.model = None
        else:
            # Custom trained model
            if checkpoint_path is None:
                raise ValueError("checkpoint_path required when not using pretrained model")
            self.vocab = Vocabulary.load(str(Path(Config.processed_dir) / "vocab.pkl"))
            Config.vocab_size = len(self.vocab)

            self.model = ImageCaptioningModel().to(self.device)
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.pretrained = None

    def _preprocess(self, frame: np.ndarray, color_order: str = "bgr") -> torch.Tensor:
        """
        Convert numpy image (BGR or RGB) -> PIL RGB -> training transform tensor.
        """
        if color_order.lower() == "bgr":
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif color_order.lower() == "rgb":
            frame_rgb = frame
        else:
            raise ValueError(f"Unsupported color_order: {color_order}")
        pil_img = Image.fromarray(frame_rgb)
        tensor = IMG_TRANSFORM(pil_img)          # (3, 224, 224)
        return tensor.unsqueeze(0).to(self.device)   # (1, 3, 224, 224)

    def _clean_caption(self, words) -> str:
        specials = {"<pad>", "<start>", "<end>", "<unk>"}
        return " ".join(w for w in words if w not in specials)

    def process_frame(self, frame: np.ndarray, color_order: str = "bgr") -> str | None:
        """
        Run the full captioning pipeline on a single frame.

        Returns
        -------
        str | None
            Clean caption string, or None if something went wrong.
        """
        try:
            if self.use_pretrained:
                caption = self.pretrained.caption(frame, color_order=color_order)
                return caption if caption else None
            else:
                img_tensor = self._preprocess(frame, color_order=color_order)
                with torch.no_grad():
                    words = self.model.caption_image(img_tensor, self.vocab, max_len=20)
                caption = self._clean_caption(words)
                return caption if caption else None
        except Exception as e:
            # Log and continue – caller decides what to do
            print(f"[CaptionWorker] inference error: {e}")
            return None