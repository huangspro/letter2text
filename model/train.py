"""Train the transformer on noisy English and pinyin text."""

from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset.collate import SequenceCollator
from dataset.dataset import TextDataset
from dataset.tokenizer import tokenizer
from model.inference import count_parameters, generate_text
from model.letter2text import TransformerModel
from utils.config_loader import ConfigLoader

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = PROJECT_ROOT / "data" / "config_small.yaml"
DATASET_DIR: Path = PROJECT_ROOT / "data" / "dataset"
DATASET_PATHS: tuple[Path, Path] = (
    DATASET_DIR / "en.txt",
    DATASET_DIR / "cn.txt",
)
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataset() -> TextDataset:
    """Load all configured text files into one dataset."""

    dataset: TextDataset = TextDataset()
    path: Path
    for path in DATASET_PATHS:
        dataset.load(str(path))
    return dataset


def build_dataloader(config: ConfigLoader, dataset: TextDataset) -> DataLoader:
    """Create a shuffled data loader with sequence padding."""

    batch_size: int = int(config.get("training.batch_size"))
    max_length: int = int(config.get("model.max_seq_len"))
    collator: SequenceCollator = SequenceCollator(max_length=max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )


def train_epoch(
    model: TransformerModel,
    dataloader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Adam,
) -> float:
    """Train for one epoch and return the average batch loss.

    Example:
        average_loss = train_epoch(model, dataloader, criterion, optimizer)
    """

    model.train()
    total_loss: float = 0.0
    sources: torch.Tensor
    decoder_inputs: torch.Tensor
    targets: torch.Tensor

    for sources, decoder_inputs, targets in dataloader:
        sources = sources.to(DEVICE)
        decoder_inputs = decoder_inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        # Predict the shifted clean target from the noisy source.
        logits: torch.Tensor = model(sources, decoder_inputs)
        flat_logits: torch.Tensor = logits.reshape(-1, model.vocab_size)
        flat_targets: torch.Tensor = targets.reshape(-1)
        loss: torch.Tensor = criterion(flat_logits, flat_targets)

        # Update model weights.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)


def main() -> None:
    """Build the model and run all configured training epochs."""

    config: ConfigLoader = ConfigLoader(CONFIG_PATH)
    model: TransformerModel = TransformerModel(config).to(DEVICE)
    dataset: TextDataset = build_dataset()
    dataloader: DataLoader = build_dataloader(config, dataset)
    criterion: nn.CrossEntropyLoss = nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_id
    )
    learning_rate: float = float(config.get("training.learning_rate"))
    optimizer: torch.optim.Adam = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )
    epochs: int = int(config.get("training.epochs"))
    print(f"Trainable parameters: {count_parameters(model):,}")

    progress: tqdm = tqdm(range(epochs), desc="Training", unit="epoch")
    epoch: int
    for epoch in progress:
        average_loss: float = train_epoch(model, dataloader, criterion, optimizer)
        progress.set_postfix(loss=f"{average_loss:.4f}")

    sample_input: str = "nihaozhongguo"
    sample_output: str = generate_text(model, sample_input)
    print(f"Sample: {sample_input} -> {sample_output}")


if __name__ == "__main__":
    main()
