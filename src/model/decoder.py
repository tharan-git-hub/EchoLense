"""LSTM Decoder with teacher‑forcing training and greedy generation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Protocol
from src.vocabulary import Vocabulary
from src.config import Config


class DecoderInterface(Protocol):
    """Protocol so that an attention‑based decoder can be swapped later."""
    def forward(self, features: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        ...

    def generate(self, features: torch.Tensor, vocab: Vocabulary, max_len: int = 20) -> List[int]:
        ...


class LSTMDecoder(nn.Module):
    """
    Standard LSTM decoder for image captioning.

    Parameters
    ----------
    embed_dim : int
        Dimension of word embeddings (should match encoder output).
    hidden_dim : int
        LSTM hidden size.
    vocab_size : int
        Size of the vocabulary (including special tokens).
    num_layers : int, optional
        Number of LSTM layers (default 1).
    dropout : float, optional
        Dropout between LSTM layers (default 0.0).
    """

    def __init__(
        self,
        embed_dim: int = None,
        hidden_dim: int = None,
        vocab_size: int = None,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim or Config.embedding_dim
        self.hidden_dim = hidden_dim or Config.hidden_dim
        self.vocab_size = vocab_size or Config.vocab_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=0)  # <pad> = 0
        self.lstm = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(self.hidden_dim, self.vocab_size)

    def forward(
        self, features: torch.Tensor, captions: torch.Tensor
    ) -> torch.Tensor:
        """
        Teacher‑forcing forward pass.

        Parameters
        ----------
        features : torch.Tensor
            Image features from encoder, shape (batch_size, embed_dim).
        captions : torch.Tensor
            Ground‑truth token indices, shape (batch_size, seq_len).  Includes
            <start> at position 0 and <end> at the last position.

        Returns
        -------
        torch.Tensor
            Logits for each time step, shape (batch_size, seq_len, vocab_size).
        """
        batch_size = features.size(0)

        # (batch, embed_dim) -> (batch, 1, embed_dim)  : treat image feature as first input
        features = features.unsqueeze(1)                     # (B, 1, embed_dim)

        # Embed captions (excluding the last token because we predict next token)
        # captions[:, :-1] shape (B, seq_len-1)
        embeddings = self.embedding(captions[:, :-1])        # (B, seq_len-1, embed_dim)

        # Concatenate image feature as the first "token"
        inputs = torch.cat([features, embeddings], dim=1)    # (B, seq_len, embed_dim)

        # LSTM
        # h0, c0 default zeros
        lstm_out, _ = self.lstm(inputs)                     # (B, seq_len, hidden_dim)

        # Project to vocab logits
        logits = self.fc(lstm_out)                          # (B, seq_len, vocab_size)
        return logits

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        vocab: Vocabulary,
        max_len: int = 20,
    ) -> List[int]:
        """
        Greedy decoding for a single image (batch_size == 1).

        Parameters
        ----------
        features : torch.Tensor
            Image features, shape (1, embed_dim) or (embed_dim,).
        vocab : Vocabulary
            Vocabulary instance to map indices <-> tokens.
        max_len : int
            Maximum length of generated caption (including <end>).

        Returns
        -------
        List[int]
            List of token indices (including <start> and <end>).
        """
        self.eval()
        device = features.device

        # Ensure batch dimension
        if features.dim() == 1:
            features = features.unsqueeze(0)                # (1, embed_dim)

        # Start token
        start_idx = vocab.word2idx["<start>"]
        end_idx = vocab.word2idx["<end>"]
        input_token = torch.tensor([[start_idx]], device=device, dtype=torch.long)  # (1,1)

        # Initial hidden / cell states
        h = torch.zeros(self.num_layers, 1, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, 1, self.hidden_dim, device=device)

        generated = [start_idx]

        for _ in range(max_len - 1):
            # Embed current token
            emb = self.embedding(input_token)               # (1,1,embed_dim)

            # For the very first step, prepend image feature
            if len(generated) == 1:
                # features: (1, embed_dim) -> (1,1,embed_dim)
                feat = features.unsqueeze(1)
                lstm_input = torch.cat([feat, emb], dim=1)  # (1,2,embed_dim)
            else:
                lstm_input = emb                             # (1,1,embed_dim)

            # LSTM step
            out, (h, c) = self.lstm(lstm_input, (h, c))    # out: (1, seq_len, hidden_dim)

            # Take the last time step output
            last_out = out[:, -1, :]                         # (1, hidden_dim)

            # Logits -> next token
            logits = self.fc(last_out)                       # (1, vocab_size)
            next_token = logits.argmax(dim=-1)               # (1,)

            idx = next_token.item()
            generated.append(idx)

            if idx == end_idx:
                break

            # Prepare next input token
            input_token = next_token.unsqueeze(0)            # (1,1)

        return generated


class AttentionDecoder(nn.Module):
    """
    Bahdanau (additive) attention decoder – “Show, Attend and Tell”.

    Expects *spatial* image features of shape (B, C, H, W) from the encoder.
    The attention is computed over the L = H*W spatial locations at each decoding step.
    """

    def __init__(
        self,
        embed_dim: int = None,
        hidden_dim: int = None,
        vocab_size: int = None,
        encoder_dim: int = 2048,          # channels of spatial feature map
        att_dim: int = None,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim or Config.embedding_dim
        self.hidden_dim = hidden_dim or Config.hidden_dim
        self.vocab_size = vocab_size or Config.vocab_size
        self.encoder_dim = encoder_dim
        self.att_dim = att_dim or getattr(Config, "attention_dim", 512)
        self.num_layers = num_layers

        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=0)

        # Attention layers
        self.W_h = nn.Linear(self.hidden_dim, self.att_dim)
        self.W_s = nn.Linear(self.encoder_dim, self.att_dim)
        self.v = nn.Linear(self.att_dim, 1)

        self.lstm = nn.LSTM(
            input_size=self.embed_dim + self.encoder_dim,  # embedding + context vector
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(self.hidden_dim, self.vocab_size)

    def _attention(self, hidden: torch.Tensor, encoder_feats: torch.Tensor):
        """
        Compute context vector and attention weights for one time step.

        hidden      : (B, hidden_dim)   – last hidden state of top LSTM layer
        encoder_feats: (B, L, encoder_dim)  – flattened spatial features
        Returns:
            context   : (B, encoder_dim)
            alpha     : (B, L)   attention weights (softmax)
        """
        B, L, _ = encoder_feats.size()
        # hidden -> (B, 1, att_dim)
        h_proj = self.W_h(hidden).unsqueeze(1)          # (B,1,att_dim)
        # encoder_feats -> (B, L, att_dim)
        s_proj = self.W_s(encoder_feats)                # (B,L,att_dim)
        # score
        scores = self.v(torch.tanh(h_proj + s_proj)).squeeze(2)  # (B, L)
        alpha = F.softmax(scores, dim=1)                # (B, L)
        # context = sum_l alpha_l * encoder_feats_l
        context = (alpha.unsqueeze(2) * encoder_feats).sum(dim=1)  # (B, encoder_dim)
        return context, alpha

    def forward(
        self, features: torch.Tensor, captions: torch.Tensor
    ) -> torch.Tensor:
        """
        Teacher‑forcing forward pass.

        features : (B, C, H, W) spatial feature map
        captions : (B, seq_len) token indices (including <start> and <end>)
        Returns logits (B, seq_len, vocab_size)
        """
        B, C, H, W = features.size()
        L = H * W
        # flatten spatial dims
        encoder_feats = features.view(B, C, L).permute(0, 2, 1)   # (B, L, C)

        seq_len = captions.size(1)
        # embed all caption tokens except last (teacher forcing)
        embed = self.embedding(captions[:, :-1])                 # (B, seq_len-1, embed_dim)

        # initial hidden / cell zeros
        h = torch.zeros(self.num_layers, B, self.hidden_dim, device=features.device)
        c = torch.zeros(self.num_layers, B, self.hidden_dim, device=features.device)

        logits_list = []
        # first input uses a zero context (or could use mean feature)
        context = torch.zeros(B, self.encoder_dim, device=features.device)

        for t in range(seq_len - 1):
            # attention using top layer hidden state
            hidden_top = h[-1]                     # (B, hidden_dim)
            context, _ = self._attention(hidden_top, encoder_feats)  # (B, encoder_dim)

            # LSTM input: concat embedding_t and context
            lstm_input = torch.cat([embed[:, t, :], context], dim=1).unsqueeze(1)  # (B,1,embed+enc)
            out, (h, c) = self.lstm(lstm_input, (h, c))   # out (B,1,hidden)

            logits = self.fc(out.squeeze(1))               # (B, vocab)
            logits_list.append(logits)

        logits = torch.stack(logits_list, dim=1)           # (B, seq_len-1, vocab)
        # To keep same shape as LSTMDecoder (seq_len), pad a zero at end (not used in loss)
        pad = torch.zeros(B, 1, self.vocab_size, device=features.device)
        logits = torch.cat([logits, pad], dim=1)           # (B, seq_len, vocab)
        return logits

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        vocab: Vocabulary,
        max_len: int = 20,
    ) -> List[int]:
        """
        Greedy decoding with attention for a single image (batch_size == 1).
        features : (1, C, H, W) or (C, H, W)
        """
        self.eval()
        device = features.device
        if features.dim() == 3:
            features = features.unsqueeze(0)               # (1,C,H,W)

        B, C, H, W = features.size()
        L = H * W
        encoder_feats = features.view(B, C, L).permute(0, 2, 1)   # (1, L, C)

        start_idx = vocab.word2idx["<start>"]
        end_idx = vocab.word2idx["<end>"]

        input_token = torch.tensor([[start_idx]], device=device, dtype=torch.long)

        h = torch.zeros(self.num_layers, 1, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, 1, self.hidden_dim, device=device)

        generated = [start_idx]

        for _ in range(max_len - 1):
            hidden_top = h[-1]                         # (1, hidden_dim)
            context, _ = self._attention(hidden_top, encoder_feats)  # (1, C)

            emb = self.embedding(input_token)          # (1,1,embed_dim)
            lstm_input = torch.cat([emb.squeeze(1), context], dim=1).unsqueeze(1)  # (1,1,embed+enc)
            out, (h, c) = self.lstm(lstm_input, (h, c))
            logits = self.fc(out.squeeze(1))
            next_token = logits.argmax(dim=-1)         # (1,)
            idx = next_token.item()
            generated.append(idx)
            if idx == end_idx:
                break
            input_token = next_token.unsqueeze(0)

        return generated

    @torch.no_grad()
    def generate_with_attention(
        self,
        features: torch.Tensor,
        vocab: Vocabulary,
        max_len: int = 20,
    ):
        """
        Greedy decoding returning both token list and attention weights per step.

        Returns
        -------
        tokens : List[int]
        alphas : List[torch.Tensor] each (1, L) on CPU
        """
        self.eval()
        device = features.device
        if features.dim() == 3:
            features = features.unsqueeze(0)

        B, C, H, W = features.size()
        L = H * W
        encoder_feats = features.view(B, C, L).permute(0, 2, 1)   # (1, L, C)

        start_idx = vocab.word2idx["<start>"]
        end_idx = vocab.word2idx["<end>"]

        input_token = torch.tensor([[start_idx]], device=device, dtype=torch.long)

        h = torch.zeros(self.num_layers, 1, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, 1, self.hidden_dim, device=device)

        generated = [start_idx]
        alphas = []

        for _ in range(max_len - 1):
            hidden_top = h[-1]
            context, alpha = self._attention(hidden_top, encoder_feats)
            alphas.append(alpha.cpu())          # (1, L)

            emb = self.embedding(input_token)
            lstm_input = torch.cat([emb.squeeze(1), context], dim=1).unsqueeze(1)
            out, (h, c) = self.lstm(lstm_input, (h, c))
            logits = self.fc(out.squeeze(1))
            next_token = logits.argmax(dim=-1)
            idx = next_token.item()
            generated.append(idx)
            if idx == end_idx:
                break
            input_token = next_token.unsqueeze(0)

        return generated, alphas