"""Training script for the image captioning model."""
import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.config import Config
from src.dataset import (
    load_captions_df,
    FlickrCaptionDataset,
    get_dataloader,
    VOCAB_PATH,
    FEATURES_PATH,
    SPLIT_PATH,
)
from src.vocabulary import Vocabulary
from src.model.captioning_model import ImageCaptioningModel


def parse_args():
    parser = argparse.ArgumentParser(description="Train image captioning model")
    parser.add_argument("--epochs", type=int, default=Config.num_epochs, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=Config.batch_size, help="Batch size")
    parser.add_argument("--lr", type=float, default=Config.learning_rate, help="Learning rate")
    parser.add_argument("--resume-from", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--checkpoint-interval", type=int, default=5, help="Save checkpoint every N epochs")
    return parser.parse_args()


def load_data(batch_size: int, num_workers: int = 0):
    """Load vocab, features, captions DataFrame and build train/val dataloaders."""
    print("Loading vocabulary …")
    vocab = Vocabulary.load(VOCAB_PATH)
    Config.vocab_size = len(vocab)          # update config for model init

    print("Loading image features …")
    import pickle
    with open(FEATURES_PATH, "rb") as f:
        features = pickle.load(f)   # dict {fname: tensor}

    print("Loading captions …")
    captions_df = load_captions_df()

    train_loader = get_dataloader(
        split="train",
        vocab=vocab,
        features=features,
        captions_df=captions_df,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = get_dataloader(
        split="val",
        vocab=vocab,
        features=features,
        captions_df=captions_df,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return vocab, train_loader, val_loader


def save_checkpoint(state, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    running_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for step, (img_feats, caps) in enumerate(pbar):
        img_feats = img_feats.to(device)          # (B, embed_dim)
        caps = caps.to(device)                    # (B, seq_len)

        optimizer.zero_grad()
        logits = model(img_feats, caps)           # (B, seq_len, vocab_size)

        # Shift targets: we predict next token, so targets are caps[:,1:]
        targets = caps[:, 1:].contiguous().view(-1)            # (B*(seq_len-1),)
        logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))  # (B*(seq_len-1), vocab)

        loss = criterion(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

        global_step = epoch * len(loader) + step
        writer.add_scalar("Loss/train_step", loss.item(), global_step)

    avg_loss = running_loss / len(loader)
    return avg_loss


@torch.no_grad()
def validate(model, loader, criterion, device, epoch, writer):
    model.eval()
    running_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [val]  ", leave=False)
    for step, (img_feats, caps) in enumerate(pbar):
        img_feats = img_feats.to(device)
        caps = caps.to(device)

        logits = model(img_feats, caps)

        targets = caps[:, 1:].contiguous().view(-1)
        logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))

        loss = criterion(logits, targets)
        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

        global_step = epoch * len(loader) + step
        writer.add_scalar("Loss/val_step", loss.item(), global_step)

    avg_loss = running_loss / len(loader)
    return avg_loss


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    vocab, train_loader, val_loader = load_data(batch_size=args.batch_size)

    # Model
    model = ImageCaptioningModel().to(device)

    # Validate precomputed feature dimensions against model configuration
    sample_feat = next(iter(train_loader.dataset.features.values()))
    if getattr(Config, "use_attention", False):
        if sample_feat.dim() != 3:
            raise ValueError(
                f"Config.use_attention=True requires 3D spatial features (C, H, W) per image, "
                f"got {tuple(sample_feat.shape)}. Re-run: python -m src.dataset --preprocess --spatial"
            )
    else:
        if sample_feat.dim() != 1 or sample_feat.size(0) != model.encoder.cnn_out_dim:
            raise ValueError(
                f"Expected {model.encoder.cnn_out_dim}-d raw backbone features per image so "
                f"encoder.projection is trained end-to-end, got {tuple(sample_feat.shape)}. "
                "Re-run: python -m src.dataset --preprocess"
            )

    # Loss & optimizer
    pad_idx = vocab.word2idx["<pad>"]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # TensorBoard
    run_dir = Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir=run_dir)

    # Resume
    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    if args.resume_from:
        print(f"Resuming from {args.resume_from}")
        ckpt = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", best_val_loss)
        best_epoch = ckpt.get("best_epoch", best_epoch)

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    total_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss = validate(model, val_loader, criterion, device, epoch, writer)

        writer.add_scalar("Loss/train_epoch", train_loss, epoch)
        writer.add_scalar("Loss/val_epoch", val_loss, epoch)

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch:3d}/{args.epochs} | train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | time: {epoch_time:.1f}s")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                },
                checkpoint_dir / "best_model.pth",
            )
            print(f"  → New best model saved (val_loss={best_val_loss:.4f})")

        # Periodic checkpoint
        if epoch % args.checkpoint_interval == 0:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                },
                checkpoint_dir / f"epoch_{epoch}.pth",
            )

    total_time = time.time() - total_start
    writer.close()

    print("\n=== Training Summary ===")
    print(f"Total epochs run      : {args.epochs - start_epoch + 1}")
    print(f"Best epoch            : {best_epoch}")
    print(f"Best validation loss  : {best_val_loss:.4f}")
    print(f"Total training time   : {total_time/60:.1f} min")
    print(f"Checkpoints saved to  : {checkpoint_dir.resolve()}")
    print(f"TensorBoard logs      : {run_dir.resolve()}")


if __name__ == "__main__":
    main()