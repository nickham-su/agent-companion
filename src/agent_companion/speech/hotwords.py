"""从有序的回复正文快照中选出即时热词，不管理通话状态。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
import re
from threading import Lock
from typing import TYPE_CHECKING
from unicodedata import category, name, normalize

if TYPE_CHECKING:
    from jieba import Tokenizer


_ASCII_TERM = re.compile(r"[A-Za-z0-9]+")
_TERMS = re.compile(
    r"(?P<han>[\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\U00020000-\U0002fa1f\U00030000-\U000323af]+)|" + _ASCII_TERM.pattern
)
HOTWORD_REPLY_WINDOW = 20
_CHINESE_FLOOR = 3
_ENGLISH_FLOOR = 563


@dataclass(frozen=True, slots=True)
class HotwordSnapshot:
    chinese: tuple[str, ...] = ()
    english: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Resources:
    tokenizer: Tokenizer
    english: Mapping[str, int] | None


_resources: _Resources | None = None
_resource_lock = Lock()


def _load_english() -> dict[str, int]:
    with files(__package__).joinpath("hotword_data", "en_50k.txt").open(encoding="utf-8") as source:
        frequencies = {}
        for line in source:
            term, frequency = line.rstrip("\n").rsplit(" ", 1)
            frequencies[term] = int(frequency)
        return frequencies


def _get_resources() -> _Resources:
    global _resources
    with _resource_lock:
        if _resources is None:
            from jieba import Tokenizer

            # 固定版 jieba 内置词典；不读写 initialize() 的共享磁盘缓存。
            tokenizer = Tokenizer()
            with tokenizer.get_dict_file() as source:
                tokenizer.FREQ, tokenizer.total = tokenizer.gen_pfdict(source)
            tokenizer.initialized = True
            try:
                english = _load_english()
            except Exception:
                # 英文是可选资源；不保留部分词表或重试，也不记录原始异常。
                english = None
            # 只发布已初始化的资源，之后不再修改词典或分词配置。
            _resources = _Resources(tokenizer, english)
        return _resources


def _non_ascii_latin(char: str) -> bool:
    return not char.isascii() and name(char, "").startswith("LATIN ")


def _mask_latin_fragments(text: str) -> str:
    """在 jieba 拆词前略过非 ASCII 拉丁词中的 ASCII 片段。"""
    if text.isascii():
        return text

    def replace(match: re.Match[str]) -> str:
        start, end = match.span()
        if end < len(text) and (_non_ascii_latin(text[end]) or category(text[end]).startswith("M")):
            return " "

        # 向左越过尚未合成的组合符，按其基字符判断，不误伤紧邻汉字的英文。
        left = start - 1
        while left >= 0 and category(text[left]).startswith("M"):
            left -= 1
        if left >= 0:
            char = text[left]
            if _non_ascii_latin(char) or (left < start - 1 and char.isascii() and char.isalnum()):
                return " "
        return match[0]

    return _ASCII_TERM.sub(replace, text)


def _count_reply(tally: dict[str, tuple[int, int]], unique: set[str], index: int) -> None:
    for term in unique:
        count, _ = tally.get(term, (0, 0))
        tally[term] = (count + 1, index)


def _rank(tally: Mapping[str, tuple[int, int]], frequencies: Mapping[str, int],
          floor: int, limit: int) -> tuple[str, ...]:
    def key(term: str) -> tuple[float, int, str]:
        count, last_seen = tally[term]
        # jieba 的零词频前缀与未收录词都使用地板值。
        return -count / max(frequencies.get(term, floor), floor), -last_seen, term

    return tuple(sorted(tally, key=key)[:limit])


def select_hotwords(replies: Sequence[str]) -> HotwordSnapshot | None:
    """同步计算快照；传入稳定的已合格正文，按从旧到新排列。

    仅处理最近 HOTWORD_REPLY_WINDOW 条。首次非空调用会加载词表，调用方应在后台线程执行，
    不要在 ASR 启动路径上调用。初始化串行，之后多线程只读共享资源。
    返回 None 表示整体不可用；英文数据加载失败只省略英文。
    """
    if not replies:
        return HotwordSnapshot()
    try:
        resources = _get_resources()
        chinese: dict[str, tuple[int, int]] = {}
        english: dict[str, tuple[int, int]] = {}
        for index, reply in enumerate(replies[-HOTWORD_REPLY_WINDOW:]):
            han_terms: set[str] = set()
            english_terms: set[str] = set()
            text = normalize("NFKC", reply)
            if resources.english is not None:
                text = _mask_latin_fragments(text)
            for token in resources.tokenizer.cut(text):
                for match in _TERMS.finditer(token):
                    term = match[0]
                    if match.lastgroup == "han":
                        han_terms.add(term)
                    elif resources.english is not None and not term.isdecimal():
                        english_terms.add(term.lower())
            _count_reply(chinese, han_terms, index)
            _count_reply(english, english_terms, index)

        return HotwordSnapshot(
            chinese=_rank(chinese, resources.tokenizer.FREQ, _CHINESE_FLOOR, 40),
            english=() if resources.english is None else _rank(english, resources.english, _ENGLISH_FLOOR, 10),
        )
    except Exception:
        # 增强失败不能阻塞识别，也不要透出可能含有回复正文的异常。
        return None
