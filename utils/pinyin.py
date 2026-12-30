"""Convert clean text into noisy pinyin or noisy English input."""

import random
from string import ascii_lowercase

from pypinyin import Style, lazy_pinyin


def process(text: str, noise_prob: float = 0.1) -> str:
    """Convert Chinese to pinyin and inject random noise.

    Args:
        text: Input sentence.
        noise_prob: Probability of applying noise to each letter.
            Must be in the range [0.0, 1.0].

    Returns:
        Processed text with random character noise.

    Raises:
        ValueError: If noise_prob is outside [0.0, 1.0].

    Example:
        source = process("你好")
    """
    if not 0.0 <= noise_prob <= 1.0:
        raise ValueError("noise_prob must be between 0.0 and 1.0.")

    # Check whether the input contains Chinese characters.
    has_chinese: bool = any(
        "\u3400" <= char <= "\u4dbf"
        or "\u4e00" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
        for char in text
    )

    # Convert Chinese characters to tone-free pinyin.
    if has_chinese:
        chars: list[str] = lazy_pinyin(text, style=Style.NORMAL, errors="default")
        text = "".join(chars)

    # Remove spaces from the text.
    text = text.replace(" ", "")

    # Define available noise operations.
    operations: tuple[str, ...] = (
        "delete",
        "insert",
        "replace",
        "punctuation",
    )

    punctuation: tuple[str, ...] = (" ", ".", "。", ",", "，")

    result: list[str] = []
    char: str

    for char in text:
        # Only apply noise to ASCII letters.
        if not (char.isascii() and char.isalpha()):
            result.append(char)
            continue

        # Decide whether to apply noise.
        if random.random() >= noise_prob:
            result.append(char)
            continue

        operation: str = random.choice(operations)

        if operation == "delete":
            # Delete the current character.
            continue

        elif operation == "insert":
            # Insert a random lowercase letter.
            random_char: str = random.choice(ascii_lowercase)
            result.append(random_char)
            result.append(char)

        elif operation == "replace":
            # Replace the current character.
            random_char = random.choice(ascii_lowercase)
            result.append(random_char)

        elif operation == "punctuation":
            # Insert a random space or punctuation mark.
            random_punctuation: str = random.choice(punctuation)
            result.append(char)
            result.append(random_punctuation)

    return "".join(result)


def random_split(text: str) -> list[str]:
    """Randomly split a Chinese sentence into multiple segments.

    Args:
        text: Input Chinese sentence.

    Returns:
        A list of randomly segmented text.
        The average segment length is approximately 3 characters.
    """
    if not text:
        return []

    # Determine the number of segments.
    num_segments: int = max(1, round(len(text) / 3))

    # Randomly select split positions.
    positions: list[int] = sorted(
        random.sample(
            range(1, len(text)),
            min(num_segments - 1, len(text) - 1),
        )
    )

    # Split the sentence.
    boundaries: list[int] = [0] + positions + [len(text)]

    result: list[str] = [
        text[boundaries[i] : boundaries[i + 1]] for i in range(len(boundaries) - 1)
    ]

    return result
