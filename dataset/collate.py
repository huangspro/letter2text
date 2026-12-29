"""Collate text pairs into padded encoder inputs and decoder targets."""

import torch
from torch import Tensor

from dataset.tokenizer import tokenizer


class SequenceCollator:
    """Encode and pad a batch for sequence-to-sequence training.

    Example:
        collator = SequenceCollator(max_length=50)
        src, decoder_inputs, targets = collator([("nihao", "你好")])
    """

    def __init__(self, max_length: int) -> None:
        self.max_length: int = max_length
        self.pad_id: int = tokenizer.pad_id

    def __call__(self, batch: list[tuple[str, str]]) -> tuple[Tensor, Tensor, Tensor]:
        sources: list[list[int]] = []
        decoder_inputs: list[list[int]] = []
        targets: list[list[int]] = []

        source: str
        target: str
        for source, target in batch:
            source_ids: list[int] = tokenizer.encode(source)[: self.max_length - 1]
            source_ids.append(tokenizer.eos_id)

            target_ids: list[int] = tokenizer.encode(target)[: self.max_length - 1]
            target_ids.append(tokenizer.eos_id)

            decoder_ids: list[int] = [tokenizer.bos_id] + target_ids[:-1]
            sources.append(source_ids)
            decoder_inputs.append(decoder_ids)
            targets.append(target_ids)

        return self._pad(sources), self._pad(decoder_inputs), self._pad(targets)

    def _pad(self, sequences: list[list[int]]) -> Tensor:
        max_length: int = max(len(ids) for ids in sequences)
        padded: list[list[int]] = [
            ids + [self.pad_id] * (max_length - len(ids)) for ids in sequences
        ]
        return torch.tensor(padded, dtype=torch.long)
