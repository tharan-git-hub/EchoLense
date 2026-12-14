"""Full image captioning model combining encoder and decoder."""
import torch
import torch.nn as nn
from typing import List
from src.vocabulary import Vocabulary
from src.model.encoder import CNNEncoder
from src.model.decoder import LSTMDecoder, AttentionDecoder
from src.config import Config


class ImageCaptioningModel(nn.Module):
    """
    End‑to‑end model: CNNEncoder -> (LSTMDecoder | AttentionDecoder).

    The forward() method is used for training (teacher forcing).
    caption_image() runs the encoder in eval mode and calls the decoder's
    greedy generate() for inference.
    """

    def __init__(
        self,
        encoder: CNNEncoder = None,
        decoder=None,
    ):
        super().__init__()
        self.encoder = encoder or CNNEncoder()
        use_attn = getattr(Config, "use_attention", False)
        if decoder is None:
            if use_attn:
                self.decoder = AttentionDecoder(vocab_size=Config.vocab_size)
            else:
                self.decoder = LSTMDecoder(vocab_size=Config.vocab_size)
        else:
            self.decoder = decoder

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Training forward pass using precomputed image features.

        Parameters
        ----------
        features : torch.Tensor
            Precomputed image features. Shape (batch_size, cnn_out_dim) or
            (batch_size, embed_dim) for non-attention decoder, or
            (batch_size, C, H, W) for attention decoder.
        captions : torch.Tensor
            Ground-truth caption indices, shape (batch_size, seq_len).

        Returns
        -------
        torch.Tensor
            Logits for each time step, shape (batch_size, seq_len, vocab_size).
        """
        if isinstance(self.decoder, AttentionDecoder):
            if features.dim() != 4:
                raise ValueError(
                    f"AttentionDecoder expects 4D spatial features (B, C, H, W), got shape {tuple(features.shape)}. "
                    "Re-run preprocessing with --spatial."
                )
        else:
            if features.dim() == 2 and features.size(1) == self.encoder.cnn_out_dim:
                features = self.encoder.projection(features)
            elif features.dim() == 2 and features.size(1) == self.encoder.embedding_dim:
                pass
            else:
                raise ValueError(
                    f"LSTMDecoder expects 2D features of dim {self.encoder.cnn_out_dim} (raw) or "
                    f"{self.encoder.embedding_dim} (projected), got shape {tuple(features.shape)}."
                )
        logits = self.decoder(features, captions)
        return logits

    @torch.no_grad()
    def caption_image(
        self,
        image_tensor: torch.Tensor,
        vocab: Vocabulary,
        max_len: int = 20,
    ) -> List[str]:
        """
        Generate a caption for a single image.

        Parameters
        ----------
        image_tensor : torch.Tensor
            Preprocessed image tensor, shape (3, H, W) or (1, 3, H, W).
        vocab : Vocabulary
            Vocabulary for converting indices to words.
        max_len : int
            Maximum caption length (including <end>).

        Returns
        -------
        List[str]
            List of words (including <start> and <end> tokens).
        """
        self.eval()
        device = next(self.parameters()).device

        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)   # (1, 3, H, W)

        image_tensor = image_tensor.to(device)

        if isinstance(self.decoder, AttentionDecoder):
            features = self.encoder.extract_spatial_features(image_tensor).to(device)  # (1, C, H, W)
        else:
            features = self.encoder.extract_features(image_tensor).to(device)          # (1, embed_dim)

        idx_seq = self.decoder.generate(features, vocab, max_len=max_len)

        words = [vocab.idx2word.get(idx, "<unk>") for idx in idx_seq]
        return words