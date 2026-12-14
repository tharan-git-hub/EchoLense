"""Wrapper around a HuggingFace pretrained image captioning model."""
import torch
import cv2
from PIL import Image
import numpy as np
from transformers import BlipProcessor, BlipForConditionalGeneration
from src.config import Config


class PretrainedCaptioner:
    """
    Loads a pretrained captioning model (default Salesforce/blip-image-captioning-base)
    and provides a simple caption(frame) -> str interface.
    """

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base"):
        self.device = Config.device if hasattr(Config, "device") else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(
            self.device
        )
        self.model.eval()

    @torch.no_grad()
    def caption(self, frame: np.ndarray, color_order: str = "bgr") -> str:
        """
        Generate a caption for a single image frame.

        Parameters
        ----------
        frame : np.ndarray
            Image array in BGR (OpenCV) or RGB (Gradio/PIL) format.
        color_order : str
            ``"bgr"`` (default) or ``"rgb"``.

        Returns
        -------
        str
            Generated caption (no special tokens).
        """
        if color_order.lower() == "bgr":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif color_order.lower() == "rgb":
            rgb = frame
        else:
            raise ValueError(f"Unsupported color_order: {color_order}")
        pil_image = Image.fromarray(rgb)

        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        output_ids = self.model.generate(**inputs, max_new_tokens=30)
        caption = self.processor.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()