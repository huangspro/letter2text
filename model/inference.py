"""Count model parameters and generate text from real input."""

import torch
from torch import Tensor, nn

from dataset.tokenizer import tokenizer
from model.letter2text import TransformerModel


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable model parameters.

    Example:
        total: int = count_parameters(model)
    """

    parameter_count: int = 0
    parameter: nn.Parameter
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter_count += parameter.numel()
    return parameter_count


def generate_text(
    model: TransformerModel,
    text: str,
    max_length: int | None = None,
) -> str:
    """Generate clean text from real input with greedy decoding.

    Args:
        model: Trained transformer model.
        text: Noisy pinyin or English input.
        max_length: Maximum source and target length. Defaults to the model limit.

    Returns:
        Generated text without the end token.

    Raises:
        ValueError: If max_length is less than 2.

    Example:
        output: str = generate_text(model, "nihaozhongguo")
    """

    requested_length: int = (
        model.max_seq_len if max_length is None else max_length
    )
    limit: int = min(requested_length, model.max_seq_len)
    if limit < 2:
        raise ValueError("max_length must be at least 2.")

    source_ids: list[int] = tokenizer.encode(text)[: limit - 1]
    source_ids.append(tokenizer.eos_id)
    device: torch.device = next(model.parameters()).device
    source: Tensor = torch.tensor(
        [source_ids], dtype=torch.long, device=device
    )
    decoder_input: Tensor = torch.tensor(
        [[tokenizer.bos_id]], dtype=torch.long, device=device
    )
    generated: list[int] = []
    was_training: bool = model.training

    model.eval()
    with torch.no_grad():
        step: int
        for step in range(limit - 1):
            logits: Tensor = model(source, decoder_input)
            next_logits: Tensor = logits[0, -1]

            # Padding and another start token are invalid generated characters.
            next_logits[tokenizer.pad_id] = float("-inf")
            next_logits[tokenizer.bos_id] = float("-inf")
            next_id: int = int(next_logits.argmax().item())

            if next_id == tokenizer.eos_id:
                break

            generated.append(next_id)
            next_token: Tensor = torch.tensor(
                [[next_id]], dtype=torch.long, device=device
            )
            decoder_input = torch.cat((decoder_input, next_token), dim=1)

    model.train(was_training)
    return tokenizer.decode(generated)
