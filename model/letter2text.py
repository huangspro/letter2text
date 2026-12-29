"""Transformer model for converting noisy input text into clean text."""

import math

import torch
from torch import Tensor, nn

from dataset.tokenizer import tokenizer
from utils.config_loader import ConfigLoader


class TransformerModel(nn.Module):
    """Encode noisy characters and decode clean characters.

    Example:
        config = ConfigLoader("data/config_medium.yaml")
        model = TransformerModel(config)
    """

    def __init__(self, config: ConfigLoader) -> None:
        super().__init__()

        self.vocab_size: int = int(tokenizer.vocab_size)
        self.embed_dim: int = int(config.get("model.embed_dim"))
        self.num_heads: int = int(config.get("model.num_heads"))
        self.num_layers: int = int(config.get("model.num_layers"))
        self.max_seq_len: int = int(config.get("model.max_seq_len"))
        self.pad_id: int = tokenizer.pad_id

        self.dropout: float = float(config.get("model.dropout", 0.1))

        # Padding stays zero and does not contribute to the output.
        self.embedding: nn.Embedding = nn.Embedding(
            self.vocab_size, self.embed_dim, padding_idx=self.pad_id
        )

        # Sinusoidal positional encoding.
        pe: Tensor = torch.zeros(self.max_seq_len, self.embed_dim)
        position: Tensor = torch.arange(self.max_seq_len).unsqueeze(1)
        div_term: Tensor = torch.exp(
            torch.arange(0, self.embed_dim, 2) * (-math.log(10000.0) / self.embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        cos_terms: Tensor = div_term[: pe[:, 1::2].shape[1]]
        pe[:, 1::2] = torch.cos(position * cos_terms)
        self.register_buffer("pe", pe.unsqueeze(0))

        # Transformer encoder-decoder.
        self.transformer: nn.Transformer = nn.Transformer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            num_encoder_layers=self.num_layers,
            num_decoder_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout,
        )

        # Convert hidden states into vocabulary scores.
        self.fc: nn.Linear = nn.Linear(self.embed_dim, self.vocab_size)

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        """Return vocabulary scores for each decoder position.

        Example:
            logits = model(source_ids, shifted_target_ids)
        """

        # Embedding plus positional encoding.
        src_emb: Tensor = self.embedding(src) + self.pe[:, : src.size(1), :]
        tgt_emb: Tensor = self.embedding(tgt) + self.pe[:, : tgt.size(1), :]

        # Masks hide padded tokens and future target tokens.
        src_padding_mask: Tensor = src.eq(self.pad_id)
        tgt_padding_mask: Tensor = tgt.eq(self.pad_id)
        tgt_mask: Tensor = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1), device=tgt.device
        )

        # Run encoder and decoder.
        output: Tensor = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )

        return self.fc(output)
