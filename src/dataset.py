"""Flickr8k dataset preprocessing and PyTorch Dataset."""
import argparse
import json
import os
import pickle
import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from src.vocabulary import Vocabulary
from src.model.encoder import EncoderCNN

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_IMAGES = ROOT / "data" / "raw" / "Images"
RAW_CAPTIONS = ROOT / "data" / "raw" / "captions.txt"
PROCESSED_DIR = ROOT / "data" / "processed"
VOCAB_PATH = PROCESSED_DIR / "vocab.pkl"
SPLIT_PATH = PROCESSED_DIR / "train_val_split.json"
FEATURES_PATH = PROCESSED_DIR / "image_features.pkl"

# ---------------------------------------------------------------------------
# Image preprocessing for ResNet
# ---------------------------------------------------------------------------
IMG_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
)


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------
def load_captions_df() -> pd.DataFrame:
    """Load captions.txt into a DataFrame with columns ['image', 'caption'].""" 
    lines = RAW_CAPTIONS.read_text(encoding="utf-8").strip().splitlines()
    # Skip header if present
    if lines and lines[0].startswith("image,caption"):
        lines = lines[1:]
    data = [line.split(",", 1) for line in lines if line]
    df = pd.DataFrame(data, columns=["image", "caption"])
    return df


def build_vocab(df: pd.DataFrame, min_freq: int = 5) -> Vocabulary:
    """Create and return a Vocabulary from all captions."""
    vocab = Vocabulary(min_freq=min_freq)
    vocab.build(df["caption"].tolist())
    return vocab


def split_filenames(df: pd.DataFrame, train_ratio: float = 0.9, seed: int = 42) -> Tuple[List[str], List[str]]:
    """Return (train_files, val_files) lists."""
    filenames = df["image"].unique().tolist()
    random.Random(seed).shuffle(filenames)
    split_idx = int(len(filenames) * train_ratio)
    return filenames[:split_idx], filenames[split_idx:]


def extract_image_features(
    filenames: List[str], batch_size: int = 32, spatial: bool = False
) -> Dict[str, torch.Tensor]:
    """Run frozen ResNet50 on the given image filenames and return a dict
    mapping filename -> feature tensor (CPU tensor).

    When *spatial* is False (default), returns raw pooled 2048-d backbone
    features so ``ImageCaptioningModel`` can train ``encoder.projection``.
    When *spatial* is True, returns ``(2048, 7, 7)`` spatial feature maps for
    ``AttentionDecoder``.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = EncoderCNN().to(device).eval()

    features: Dict[str, torch.Tensor] = {}
    for i in tqdm(range(0, len(filenames), batch_size), desc="Extracting features"):
        batch_files = filenames[i : i + batch_size]
        batch_imgs = []
        for fname in batch_files:
            img_path = RAW_IMAGES / fname
            img = IMG_TRANSFORM(Image.open(img_path).convert("RGB"))
            batch_imgs.append(img)
        batch_tensor = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            if spatial:
                feats = encoder.extract_spatial_features(batch_tensor)
            else:
                feats = encoder.extract_backbone_features(batch_tensor)
        for fname, feat in zip(batch_files, feats):
            features[fname] = feat
    return features


def preprocess(
    min_freq: int = 5,
    train_ratio: float = 0.9,
    batch_size: int = 32,
    spatial: bool = False,
) -> None:
    """Full preprocessing pipeline."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading captions …")
    df = load_captions_df()

    print("Building vocabulary …")
    vocab = build_vocab(df, min_freq=min_freq)
    vocab.save(VOCAB_PATH)
    print(f"Vocabulary saved to {VOCAB_PATH} (size={len(vocab)})")

    print("Splitting train / val …")
    train_files, val_files = split_filenames(df, train_ratio=train_ratio)
    split_dict = {"train": train_files, "val": val_files}
    SPLIT_PATH.write_text(json.dumps(split_dict))
    print(f"Split saved to {SPLIT_PATH}")

    print("Extracting image features …")
    all_files = train_files + val_files
    features = extract_image_features(all_files, batch_size=batch_size, spatial=spatial)
    with open(FEATURES_PATH, "wb") as f:
        pickle.dump(features, f)
    print(f"Features saved to {FEATURES_PATH} ({len(features)} images)")


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------
class FlickrCaptionDataset(Dataset):
    """Dataset returning (image_feature_tensor, caption_tensor) pairs."""

    def __init__(
        self,
        split: str = "train",
        vocab: Vocabulary = None,
        features: Dict[str, torch.Tensor] = None,
        captions_df: pd.DataFrame = None,
    ):
        assert split in {"train", "val"}
        self.split = split
        self.vocab = vocab
        self.features = features
        self.captions_df = captions_df

        # Load split files
        split_dict = json.loads(SPLIT_PATH.read_text())
        self.file_list = split_dict[split]

        # Filter captions for this split
        self.caption_pairs = self.captions_df[
            self.captions_df["image"].isin(self.file_list)
        ][["image", "caption"]].values.tolist()

    def __len__(self) -> int:
        return len(self.caption_pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        fname, caption = self.caption_pairs[idx]
        img_feat = self.features[fname]                # (2048,)
        cap_idx = self.vocab.numericalize(caption)     # list[int]
        return img_feat, torch.tensor(cap_idx, dtype=torch.long)


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad captions in a batch to the same length."""
    img_feats, caps = zip(*batch)
    img_feats = torch.stack(img_feats, dim=0)          # (B, 2048)

    # Pad captions
    lengths = [len(c) for c in caps]
    max_len = max(lengths)
    pad_idx = 0  # <pad> token index
    padded = torch.full((len(caps), max_len), pad_idx, dtype=torch.long)
    for i, c in enumerate(caps):
        padded[i, : lengths[i]] = c
    return img_feats, padded


def get_dataloader(
    split: str,
    vocab: Vocabulary,
    features: Dict[str, torch.Tensor],
    captions_df: pd.DataFrame,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    dataset = FlickrCaptionDataset(split, vocab, features, captions_df)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def _cli():
    parser = argparse.ArgumentParser(description="Flickr8k preprocessing")
    parser.add_argument("--preprocess", action="store_true", help="Run full preprocessing")
    parser.add_argument("--min-freq", type=int, default=5, help="Minimum word frequency")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train split ratio")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for feature extraction")
    parser.add_argument("--spatial", action="store_true", help="Extract (2048, 7, 7) spatial features for AttentionDecoder")
    args = parser.parse_args()

    if args.preprocess:
        preprocess(
            min_freq=args.min_freq,
            train_ratio=args.train_ratio,
            batch_size=args.batch_size,
            spatial=args.spatial,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    # Import PIL here to avoid heavy import at module load time
    from PIL import Image
    _cli()