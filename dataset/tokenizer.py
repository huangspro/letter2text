"""Build a character vocabulary shared by the encoder and decoder."""

from collections.abc import Iterable


class Tokenizer:
    """Convert characters to token IDs and back.

    Example:
        tokenizer = Tokenizer()
        ids = tokenizer.encode("hello")
        text = tokenizer.decode(ids)
    """

    PAD_TOKEN: str = "<PAD>"
    UNK_TOKEN: str = "<UNK>"
    BOS_TOKEN: str = "<BOS>"
    EOS_TOKEN: str = "<EOS>"

    def __init__(self) -> None:
        self.token2idx: dict[str, int] = {}
        self.idx2token: dict[int, str] = {}

        # Special tokens mark padding, unknown text, and sequence boundaries.
        special_tokens: list[str] = [
            self.PAD_TOKEN,
            self.UNK_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
        ]

        # English letters.
        english: list[str] = [chr(i) for i in range(ord("a"), ord("z") + 1)] + [
            chr(i) for i in range(ord("A"), ord("Z") + 1)
        ]

        # Digits.
        digits: list[str] = [str(i) for i in range(10)]

        # Chinese punctuation and common symbols.
        punctuation: list[str] = list(
            "，。！？；：、"
            "（）【】《》〈〉「」『』"
            "〔〕〖〗〘〙〚〛"
            "—…·～﹏"
            "“”‘’"
            ".,!?;:()[]{}<>"
            "\"'`~@#$%^&*-_=+\\/|"
            "￥$€£¥"
        )

        # Space characters.
        spaces: list[str] = [
            " ",
            "\t",
            "\n",
            "\r",
            "\u3000",
        ]

        # CJK Unicode ranges.
        cjk_ranges: list[tuple[int, int]] = [
            (0x3400, 0x4DBF),
            (0x4E00, 0x9FFF),
            (0xF900, 0xFAFF),
            (0x20000, 0x2A6DF),
            (0x2A700, 0x2B73F),
            (0x2B740, 0x2B81F),
            (0x2B820, 0x2CEAF),
            (0x2CEB0, 0x2EBEF),
            (0x2EBF0, 0x2EE5F),
            (0x2F800, 0x2FA1F),
            (0x30000, 0x3134F),
            (0x31350, 0x323AF),
        ]

        chinese: list[str] = []
        cjk_range: tuple[int, int]
        for cjk_range in cjk_ranges:
            start: int = cjk_range[0]
            end: int = cjk_range[1]
            chinese.extend(chr(i) for i in range(start, end + 1))

        # Remove duplicate characters while preserving order.
        vocab: list[str] = (
            special_tokens + english + digits + punctuation + spaces + chinese
        )
        vocab = list(dict.fromkeys(vocab))

        self.token2idx = {token: idx for idx, token in enumerate(vocab)}
        self.idx2token = {idx: token for token, idx in self.token2idx.items()}

    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def encode(self, text: str) -> list[int]:
        unk_id: int = self.token2idx[self.UNK_TOKEN]
        return [self.token2idx.get(token, unk_id) for token in self.tokenize(text)]

    def decode(self, indices: Iterable[int]) -> str:
        return "".join(self.idx2token.get(int(idx), self.UNK_TOKEN) for idx in indices)

    def batch_encode(
        self, texts: list[str], max_length: int | None = None
    ) -> list[list[int]]:
        encoded: list[list[int]] = [self.encode(text) for text in texts]

        if max_length is None:
            max_length = max((len(ids) for ids in encoded), default=0)

        pad_id: int = self.pad_id
        result: list[list[int]] = []
        ids: list[int]
        for ids in encoded:
            ids = ids[:max_length]
            ids += [pad_id] * (max_length - len(ids))
            result.append(ids)

        return result

    @property
    def pad_id(self) -> int:
        return self.token2idx[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token2idx[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token2idx[self.EOS_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token2idx)


tokenizer: Tokenizer = Tokenizer()
