"""Train the transformer on noisy English and pinyin text."""

from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split

from dataset.collate import SequenceCollator
from dataset.dataset import TextDataset
from dataset.tokenizer import tokenizer
from model.inference import count_parameters, generate_text
from model.letter2text import TransformerModel
from utils.config_loader import ConfigLoader


PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = PROJECT_ROOT / "data" / "config_very_small.yaml"
DATASET_DIR: Path = PROJECT_ROOT / "data" / "dataset"
MODEL_PATH: Path = PROJECT_ROOT / "data" / "models" / "model.pth"
DATASET_PATHS: tuple[Path] = (DATASET_DIR / "cn.txt",)
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataset() -> TextDataset:
    """Load all configured text files."""
    dataset: TextDataset = TextDataset()
    for path in DATASET_PATHS:
        dataset.load(str(path), min_line=0, max_line=400000)
    print(f"Loaded {len(dataset)} samples")
    return dataset


def build_dataloader(config: ConfigLoader, dataset, shuffle: bool) -> DataLoader:
    """Create a data loader with sequence padding."""
    return DataLoader(
        dataset,
        batch_size=int(config.get("training.batch_size")),
        shuffle=shuffle,
        collate_fn=SequenceCollator(max_length=int(config.get("model.max_seq_len"))),
    )


def split_dataset(dataset: TextDataset, ratio: float) -> tuple:
    """Split dataset into training and testing subsets."""
    if not 0 < ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    size: int = int(len(dataset) * ratio)
    return random_split(
        dataset,
        [size, len(dataset) - size],
        generator=torch.Generator().manual_seed(42),
    )


def run_epoch(
    model: TransformerModel,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Adam | None = None,
) -> float:
    """Train or evaluate for one epoch."""
    training: bool = optimizer is not None
    model.train(training)
    total_loss: float = 0.0

    with torch.set_grad_enabled(training):
        progress = tqdm(
            loader,
            desc="Train" if training else "Test",
            unit="batch",
            leave=False,
            position=1,
            dynamic_ncols=True,
        )

        for sources, decoder_inputs, targets in progress:
            sources, decoder_inputs, targets = (
                sources.to(DEVICE),
                decoder_inputs.to(DEVICE),
                targets.to(DEVICE),
            )
            logits: torch.Tensor = model(sources, decoder_inputs)
            loss: torch.Tensor = criterion(
                logits.reshape(-1, model.vocab_size),
                targets.reshape(-1),
            )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

            progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(len(loader), 1)


def main() -> None:
    """Load model and run training."""
    config: ConfigLoader = ConfigLoader(CONFIG_PATH)
    model: TransformerModel = (
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        if MODEL_PATH.exists()
        else TransformerModel(config)
    ).to(DEVICE)

    train_data, test_data = split_dataset(
        build_dataset(),
        float(config.get("training.train_ratio")),
    )

    train_loader = build_dataloader(config, train_data, True)
    test_loader = build_dataloader(config, test_data, False)

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config.get("training.learning_rate")),
    )

    print(f"Training samples: {len(train_data)} | Testing samples: {len(test_data)}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    progress = tqdm(
        range(int(config.get("training.epochs"))), desc="Training", unit="epoch"
    )

    for epoch in progress:
        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        test_loss = run_epoch(model, test_loader, criterion)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, MODEL_PATH)

        progress.set_postfix(
            train_loss=f"{train_loss:.4f}", test_loss=f"{test_loss:.4f}"
        )

    model.eval()
    test_samples = [
        "zhebuenngchimawojuedexsgehwnhoxhia"
    ]

    print("\nTesting noisy pinyin:")
    for sample in test_samples:
        result = generate_text(model, sample)
        print(f"Input:  {sample}")
        print(f"Output: {result}")
        print("-" * 60)


if __name__ == "__main__":
    main()
