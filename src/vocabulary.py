"""Vocabulary building utilities."""
import re
import pickle
from collections import Counter
from typing import List, Dict, Iterable


class Vocabulary:
    """Map words <-> indices with special tokens and frequency filtering."""

    SPECIAL_TOKENS = ["<pad>", "<start>", "<end>", "<unk>"]

    def __init__(self, min_freq: int = 5):
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self._add_special_tokens()

    def _add_special_tokens(self) -> None:
        for token in self.SPECIAL_TOKENS:
            self._add_token(token)

    def _add_token(self, token: str) -> None:
        if token not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[token] = idx
            self.idx2word[idx] = token

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Lowercase, strip punctuation, split on whitespace."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)  # remove punctuation
        return text.split()

    def build(self, captions: Iterable[str]) -> None:
        """Build vocabulary from an iterable of caption strings."""
        counter = Counter()
        for cap in captions:
            counter.update(self._tokenize(cap))

        for word, freq in counter.items():
            if freq >= self.min_freq:
                self._add_token(word)

    def numericalize(self, text: str) -> List[int]:
        """Convert a raw caption string to a list of token indices
        wrapped with <start> and <end> tokens."""
        tokens = self._tokenize(text)
        indices = [self.word2idx["<start>"]]
        for tok in tokens:
            indices.append(self.word2idx.get(tok, self.word2idx["<unk>"]))
        indices.append(self.word2idx["<end>"])
        return indices

    def __len__(self) -> int:
        return len(self.word2idx)

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)

    def save(self, path: str) -> None:
        """Pickle the vocabulary to *path*."""
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """Load a pickled vocabulary from *path*."""
        with open(path, "rb") as f:
            return pickle.load(f)