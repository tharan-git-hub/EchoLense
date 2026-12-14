"""Inference on a single image."""
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from PIL import Image

from src.config import Config
from src.vocabulary import Vocabulary
from src.model.captioning_model import ImageCaptioningModel
from src.dataset import IMG_TRANSFORM  # reuse the exact training transform


def load_model_and_vocab(checkpoint_path: Path, device: torch.device):
    """Load vocab and model weights from checkpoint."""
    vocab = Vocabulary.load(str(Path(Config.processed_dir) / "vocab.pkl"))
    Config.vocab_size = len(vocab)

    model = ImageCaptioningModel().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, vocab


def preprocess_image(image_path: Path) -> torch.Tensor:
    """Load image, apply the same transform used during training."""
    img = Image.open(image_path).convert("RGB")
    tensor = IMG_TRANSFORM(img)          # (3, 224, 224)
    return tensor


def clean_caption(words):
    """Remove special tokens for pretty printing."""
    specials = {"<pad>", "<start>", "<end>", "<unk>"}
    return " ".join(w for w in words if w not in specials)


def main():
    parser = argparse.ArgumentParser(description="Generate a caption for a single image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--show", action="store_true", help="Display the image with the caption as title")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, vocab = load_model_and_vocab(Path(args.checkpoint), device)

    img_tensor = preprocess_image(Path(args.image)).to(device)

    # Generate caption (list of words including special tokens)
    words = model.caption_image(img_tensor, vocab, max_len=20)

    caption = clean_caption(words)
    print(f"\nGenerated caption:\n{caption}\n")

    if args.show:
        img = Image.open(args.image).convert("RGB")
        plt.imshow(img)
        plt.axis("off")
        plt.title(caption, wrap=True)
        plt.show()


if __name__ == "__main__":
    main()