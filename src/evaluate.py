"""Evaluation script for the image captioning model."""
import argparse
import json
import random
from pathlib import Path

import torch
import cv2
import numpy as np
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from PIL import Image
from tqdm import tqdm

from src.config import Config
from src.dataset import load_captions_df, SPLIT_PATH, RAW_IMAGES, IMG_TRANSFORM
from src.vocabulary import Vocabulary
from src.model.captioning_model import ImageCaptioningModel
from src.model.decoder import AttentionDecoder


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    """Load model, optimizer state is not needed for evaluation."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = ImageCaptioningModel().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def gather_references(captions_df, val_filenames):
    """Return dict {filename: [reference_token_lists]}."""
    refs = {}
    for fname in val_filenames:
        caps = captions_df[captions_df["image"] == fname]["caption"].tolist()
        tokenized = [Vocabulary._tokenize(c) for c in caps]
        refs[fname] = tokenized
    return refs


def generate_caption(model, image_path, vocab, device, max_len=20):
    """Generate a caption (list of words) for a single image file."""
    img = Image.open(image_path).convert("RGB")
    img_tensor = IMG_TRANSFORM(img).unsqueeze(0).to(device)  # (1,3,224,224)
    words = model.caption_image(img_tensor, vocab, max_len=max_len)
    # Remove <start> and <end>
    if words and words[0] == "<start>":
        words = words[1:]
    if words and words[-1] == "<end>":
        words = words[:-1]
    return words


def compute_bleu(references_dict, hypotheses_dict):
    """Compute corpus BLEU-1..4 with and without smoothing."""
    refs = []
    hyps = []
    for fname in references_dict:
        refs.append(references_dict[fname])
        hyps.append(hypotheses_dict[fname])

    # raw
    bleu1 = corpus_bleu(refs, hyps, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(refs, hyps, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(refs, hyps, weights=(1/3, 1/3, 1/3, 0))
    bleu4 = corpus_bleu(refs, hyps, weights=(0.25, 0.25, 0.25, 0.25))

    # smoothed
    smoothie = SmoothingFunction().method1
    bleu1_s = corpus_bleu(refs, hyps, weights=(1.0, 0, 0, 0), smoothing_function=smoothie)
    bleu2_s = corpus_bleu(refs, hyps, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
    bleu3_s = corpus_bleu(refs, hyps, weights=(1/3, 1/3, 1/3, 0), smoothing_function=smoothie)
    bleu4_s = corpus_bleu(refs, hyps, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)

    return (bleu1, bleu2, bleu3, bleu4), (bleu1_s, bleu2_s, bleu3_s, bleu4_s)


def smoke_test_features(model, val_filenames, device, k=3):
    """Print first 10 values of pooled image features for k validation images."""
    print("\n=== Smoke test: pooled image features (first 10 dims) ===")
    for fname in val_filenames[:k]:
        img_path = RAW_IMAGES / fname
        img = Image.open(img_path).convert("RGB")
        img_tensor = IMG_TRANSFORM(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feats = model.encoder.extract_features(img_tensor).to(device)  # (1, embed_dim)
        print(f"{fname}: {feats[0, :10].cpu().numpy()}")


def print_examples(references_dict, hypotheses_dict, val_filenames, k=5):
    """Print k random qualitative examples."""
    samples = random.sample(val_filenames, min(k, len(val_filenames)))
    print("\n=== Qualitative Examples ===")
    for fname in samples:
        refs = references_dict[fname]
        hyp = hypotheses_dict[fname]
        print(f"\nImage: {fname}")
        print(f"  Generated : {' '.join(hyp)}")
        print(f"  Reference : {' '.join(refs[0])}")  # show first reference


def visualize_attention(image_path: Path, tokens, alphas, out_dir: Path):
    """
    Save attention heatmaps for each generated token (excluding <start>).

    tokens : list of words (including <start>, <end>)
    alphas : list of (1, L) tensors where L = H*W (e.g., 49)
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    img = cv2.resize(img, (224, 224))
    H, W = img.shape[:2]
    L = alphas[0].numel()
    # infer spatial grid
    grid = int(np.sqrt(L))
    for idx, (token, alpha) in enumerate(zip(tokens[1:], alphas)):  # skip <start>
        if token == "<end>":
            break
        attn = alpha.squeeze().numpy().reshape(grid, grid)
        attn = cv2.resize(attn, (W, H))
        attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
        heatmap = cv2.applyColorMap(np.uint8(255 * attn), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        cv2.putText(overlay, token, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        out_path = out_dir / f"{image_path.stem}_step{idx}_{token}.jpg"
        cv2.imwrite(str(out_path), overlay)


def main():
    parser = argparse.ArgumentParser(description="Evaluate image captioning model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--max-len", type=int, default=20, help="Maximum generation length")
    parser.add_argument("--visualize-attention", action="store_true",
                        help="Save attention heatmaps for a few validation images")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load vocab
    vocab = Vocabulary.load(str(Path(Config.processed_dir) / "vocab.pkl"))
    Config.vocab_size = len(vocab)

    # Load model
    model = load_checkpoint(Path(args.checkpoint), device)

    # Print checkpoint loss if present
    ckpt = torch.load(args.checkpoint, map_location=device)
    if "best_val_loss" in ckpt:
        print(f"Checkpoint best_val_loss: {ckpt['best_val_loss']:.4f} (epoch {ckpt.get('best_epoch', '?')})")
    if "epoch" in ckpt:
        print(f"Checkpoint epoch: {ckpt['epoch']}")

    # Load split
    split = json.loads(SPLIT_PATH.read_text())
    val_filenames = split["val"]

    # Smoke test: show that image features differ
    smoke_test_features(model, val_filenames, device, k=3)

    # Load captions df
    captions_df = load_captions_df()

    # Gather references
    references = gather_references(captions_df, val_filenames)

    # Generate hypotheses
    hypotheses = {}
    print("Generating captions for validation set …")
    for fname in tqdm(val_filenames, desc="Generating"):
        img_path = RAW_IMAGES / fname
        hyp = generate_caption(model, img_path, vocab, device, max_len=args.max_len)
        hypotheses[fname] = hyp

    # Compute BLEU (raw + smoothed)
    (bleu1, bleu2, bleu3, bleu4), (bleu1_s, bleu2_s, bleu3_s, bleu4_s) = compute_bleu(references, hypotheses)

    # Summary table
    print("\n=== Corpus BLEU Scores (raw) ===")
    print(f"{'BLEU-1':>8} : {bleu1*100:.2f}%")
    print(f"{'BLEU-2':>8} : {bleu2*100:.2f}%")
    print(f"{'BLEU-3':>8} : {bleu3*100:.2f}%")
    print(f"{'BLEU-4':>8} : {bleu4*100:.2f}%")

    print("\n=== Corpus BLEU Scores (smoothed) ===")
    print(f"{'BLEU-1':>8} : {bleu1_s*100:.2f}%")
    print(f"{'BLEU-2':>8} : {bleu2_s*100:.2f}%")
    print(f"{'BLEU-3':>8} : {bleu3_s*100:.2f}%")
    print(f"{'BLEU-4':>8} : {bleu4_s*100:.2f}%")

    # Qualitative examples
    print_examples(references, hypotheses, val_filenames, k=5)

    # Attention visualization
    if args.visualize_attention:
        if not isinstance(model.decoder, AttentionDecoder):
            print("Model does not use AttentionDecoder; skipping visualization.")
        else:
            out_dir = Path("attention_vis")
            out_dir.mkdir(exist_ok=True)
            print("\nGenerating attention visualizations for first 5 val images…")
            for fname in val_filenames[:5]:
                img_path = RAW_IMAGES / fname
                img = Image.open(img_path).convert("RGB")
                img_tensor = IMG_TRANSFORM(img).unsqueeze(0).to(device)
                # get spatial features
                spatial_feats = model.encoder.extract_spatial_features(img_tensor).to(device)
                tokens, alphas = model.decoder.generate_with_attention(spatial_feats, vocab, max_len=args.max_len)
                # convert tokens to words
                words = [vocab.idx2word.get(idx, "<unk>") for idx in tokens]
                visualize_attention(img_path, words, alphas, out_dir)
            print(f"Saved visualizations to {out_dir.resolve()}")


if __name__ == "__main__":
    main()