"""历史工具的公开正文投影与 FTS 分词，不改变模型回放格式。"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
import re
from unicodedata import combining, name, normalize

import jieba

from ..images import UNAVAILABLE_IMAGE
from ..protocol import OMITTED_INPUT_IMAGE, Image, Message, Text


_HAN = re.compile(r"([\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f\U00030000-\U000323af]+)")
# 查询只取文字和数字（含 unicode61 所支持的私用区）；非汉字索引文本由 FTS5 自己分词。
_WORD = re.compile(r"(?:[^\W_]|[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd])+")
_TOKENIZER = jieba.Tokenizer()
_EXCERPT_SCAN_BLOCK = 4096


def initialize_tokenizer() -> None:
    # jieba 固定在 0.42.1：沿用其内置词典和前缀表构建，绕过 initialize() 的磁盘缓存。
    if not _TOKENIZER.initialized:
        with _TOKENIZER.lock:
            if not _TOKENIZER.initialized:
                _TOKENIZER.FREQ, _TOKENIZER.total = _TOKENIZER.gen_pfdict(_TOKENIZER.get_dict_file())
                _TOKENIZER.initialized = True


def _parts_text(message: Message) -> str:
    chunks: list[str] = []
    image_boundary = False
    for part in message.parts:
        # 系统占位在序列化前仍可用对象身份与用户输入的相同文字区分。
        if isinstance(part, Image) or part is OMITTED_INPUT_IMAGE or part is UNAVAILABLE_IMAGE:
            image_boundary = bool(chunks)
        elif isinstance(part, Text) and part.text:
            if image_boundary and not (chunks[-1][-1].isspace() or part.text[0].isspace()):
                chunks.append("\n")
            chunks.append(part.text)
            image_boundary = False
    return "".join(chunks)


def history_text(message: Message) -> str:
    if message.async_result is not None:
        body = message.async_result.text
    elif message.kind in ("user", "assistant", "state_event") and (
            message.source is None or message.source.kind != "internal"):
        body = _parts_text(message)
    else:
        return ""
    # 存储原有协议 JSON 仍能回放非法 UTF-8 代理项；展示正文不将其交给 SQLite TEXT。
    return body.encode("utf-8", "backslashreplace").decode("utf-8") if body.strip() else ""


def _segments(text: str, *, for_index: bool) -> Iterator[str]:
    # 捕获的汉字段处于奇数位。NFC 只应用于索引/查询副本，不改原文或其分页偏移。
    for index, part in enumerate(_HAN.split(normalize("NFC", text))):
        if not part:
            continue
        if index % 2:
            initialize_tokenizer()
            yield from (_TOKENIZER.cut_for_search(part) if for_index else _TOKENIZER.cut(part))
        else:
            yield part


def index_body(text: str) -> str:
    return " ".join(_segments(text, for_index=True)) if _WORD.search(text) else ""


def query_terms(keyword: str) -> tuple[str, ...]:
    # 查询用精确模式，不把复合词和所有重叠子词强制 AND 在一起。
    return tuple(dict.fromkeys(word for segment in _segments(keyword, for_index=False) for word in _WORD.findall(segment)))


def match_expression(terms: tuple[str, ...]) -> str:
    # MATCH 参数在 SQL 层仍是绑定值；每个词再作为 FTS 字面量引用。
    return " AND ".join('"' + term.replace('"', '""') + '"' for term in terms)


@dataclass(frozen=True, slots=True)
class _ExcerptPattern:
    direct: re.Pattern[str]
    folded: re.Pattern[str]
    overlap: int


def _literal_pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True)), re.IGNORECASE)


def _folded_characters(text: str) -> Iterator[tuple[str, int]]:
    """逐字分解并忽略拉丁基字上的组合重音；仅用于定位摘录。"""
    latin_base = False
    for position, char in enumerate(text):
        if char.isascii():
            latin_base = char.isalpha()
            yield char, position
            continue
        for part in normalize("NFD", char):
            if combining(part):
                if latin_base:
                    continue
            else:
                latin_base = part.isalpha() and (part.isascii() or name(part, "").startswith("LATIN "))
            yield part, position


def excerpts_pattern(terms: tuple[str, ...]) -> _ExcerptPattern:
    folded = tuple(dict.fromkeys("".join(char for char, _ in _folded_characters(term)) for term in terms))
    overlap = max(map(len, folded), default=1) - 1
    return _ExcerptPattern(_literal_pattern(terms), _literal_pattern(folded), overlap)


def _folded_match_start(text: str, pattern: _ExcerptPattern) -> int | None:
    if text.isascii():
        match = pattern.folded.search(text)
        return match.start() if match else None

    # 只保留一块及能跨块命中的尾部；不为整条长消息构建副本和位置表。
    characters = _folded_characters(text)
    tail: list[tuple[str, int]] = []
    while block := list(islice(characters, _EXCERPT_SCAN_BLOCK)):
        window = tail + block
        match = pattern.folded.search("".join(char for char, _ in window))
        if match:
            return window[match.start()][1]
        tail = window[-pattern.overlap:] if pattern.overlap else []
    return None


def excerpt(text: str, pattern: _ExcerptPattern, length: int) -> str:
    if len(text) <= length:
        return text
    match = pattern.direct.search(text)
    position = match.start() if match else _folded_match_start(text, pattern)
    start = min(max(0, position - length // 4), len(text) - length) if position is not None else 0
    return text[start:start + length]
