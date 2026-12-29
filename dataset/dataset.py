"""Load clean text lines and create noisy source text for training."""

from torch.utils.data import Dataset

import utils.pinyin as pinyin


class TextDataset(Dataset[tuple[str, str]]):
    """Store noisy inputs and clean text targets.

    Example:
        dataset = TextDataset()
        dataset.load("data/dataset/en.txt")
        source, target = dataset[0]
    """

    def __init__(self) -> None:
        super().__init__()
        self.sources: list[str] = []
        self.targets: list[str] = []

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[str, str]:
        return self.sources[index], self.targets[index]

    def load(self, path: str) -> None:
        """Load clean target lines and generate noisy input text."""

        with open(path, "r", encoding="utf-8") as file:
            line: str
            for line in file:
                sentence: str = line.strip()

                if not sentence:
                    continue

                source: str = pinyin.process(sentence)
                self.sources.append(source)
                self.targets.append(sentence)
