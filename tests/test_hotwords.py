from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from hashlib import sha256
from importlib.resources import files
from io import BytesIO, StringIO, TextIOWrapper
import unittest
from unittest.mock import Mock, patch

from agent_companion.speech import hotwords
from agent_companion.speech.hotwords import HotwordSnapshot, select_hotwords


class _SpaceTokenizer:
    def __init__(self, frequencies):
        self.FREQ = frequencies

    def cut(self, text):
        return text.split()


class HotwordTests(unittest.TestCase):
    def _fake_resources(self, chinese, english):
        resources = hotwords._Resources(_SpaceTokenizer(chinese), english)
        return self.enterContext(patch.object(hotwords, "_get_resources", return_value=resources))

    def test_frequency_floors_include_missing_and_zero_prefix(self):
        self._fake_resources(
            {"低频": 1, "前缀": 0, "边界": 3, "普通": 6},
            {"low": 100, "floor": 563, "common": 1126},
        )
        result = select_hotwords(("前缀 低频 未录 边界 普通 low floor unknown common",))
        self.assertEqual(result, HotwordSnapshot(
            chinese=("低频", "前缀", "未录", "边界", "普通"),
            english=("floor", "low", "unknown", "common"),
        ))

    def test_count_replies_not_occurrences_and_break_score_ties_by_recency(self):
        self._fake_resources({"甲": 6, "乙": 3, "丙": 3}, {"common": 1126, "rare": 563, "old": 563})
        result = select_hotwords(("甲 乙 乙 乙 COMMON rare rare ＲＡＲＥ", "甲 common", "丙 old"))
        self.assertEqual(result, HotwordSnapshot(chinese=("丙", "甲", "乙"), english=("old", "common", "rare")))

    def test_limits_are_independent_and_results_are_frozen(self):
        self._fake_resources({}, {})
        han = tuple(chr(0x4e00 + i) for i in range(45))
        english = tuple(f"kw{i:02d}" for i in range(12))
        result = select_hotwords((" ".join((*han, *english)),))
        self.assertEqual(result, HotwordSnapshot(chinese=han[:40], english=english[:10]))
        with self.assertRaises(FrozenInstanceError):
            result.chinese = ()
        self.assertEqual(select_hotwords((" ".join(han),)), HotwordSnapshot(chinese=han[:40]))
        self.assertEqual(select_hotwords(("brief",)), HotwordSnapshot(english=("brief",)))

    def test_uses_only_latest_twenty_replies(self):
        self._fake_resources({}, {})
        result = select_hotwords(("过时 ancient", "保留 retained") + ("现在 now",) * 19)
        self.assertEqual(result, HotwordSnapshot(chinese=("现在", "保留"), english=("now", "retained")))

    def test_english_resource_failures_keep_and_reuse_chinese(self):
        cases = {
            "missing": Mock(side_effect=FileNotFoundError),
            "unreadable": Mock(side_effect=PermissionError),
            "invalid_utf8": Mock(return_value=TextIOWrapper(BytesIO(b"\xff"), encoding="utf-8")),
            "invalid_frequency": Mock(return_value=StringIO("python 3000\nbroken invalid\n")),
        }
        expected = HotwordSnapshot(chinese=("分词", "结巴"))
        for kind, open_resource in cases.items():
            with self.subTest(kind=kind):
                package = Mock()
                package.joinpath.return_value.open = open_resource
                with patch.object(hotwords, "_resources", None), patch.object(hotwords, "files", return_value=package):
                    self.assertEqual(select_hotwords(("结巴分词 Python",)), expected)
                    cached = hotwords._resources
                    self.assertIsNotNone(cached)
                    self.assertEqual(select_hotwords(("结巴分词 English",)), expected)
                    self.assertIs(hotwords._resources, cached)
                open_resource.assert_called_once_with(encoding="utf-8")

    def test_accented_words_do_not_create_ascii_fragments(self):
        cases = (
            ("résumé café nai\u0308ve caf\u0338e", ()),
            ("用Python编程 résumé café ａｇｅｎｔ-companion", ("agent", "companion", "python")),
            ("用\U000e0100Python编程 micro-café", ("micro", "python")),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                result = select_hotwords((text,))
                self.assertEqual(set(result.english), set(expected))
                if "编程" in text:
                    self.assertIn("编程", result.chinese)

    def test_real_words_and_thread_safe_lazy_initialization(self):
        self.enterContext(patch.object(hotwords, "_resources", None))
        loader = self.enterContext(patch.object(hotwords, "_load_english", wraps=hotwords._load_english))
        text = ("结巴分词 agent-companion ＰＹＴＨＯＮ python １２３ ！",)
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(select_hotwords, [text] * 8))
        loader.assert_called_once_with()
        result = results[0]
        self.assertTrue(all(other == result for other in results))
        self.assertEqual(set(result.chinese), {"结巴", "分词"})
        self.assertEqual(set(result.english), {"python", "agent", "companion"})

    def test_empty_input_does_not_initialize_and_failure_returns_none(self):
        with patch.object(hotwords, "_get_resources", side_effect=RuntimeError) as load:
            self.assertEqual(select_hotwords(()), HotwordSnapshot())
            load.assert_not_called()
            self.assertIsNone(select_hotwords(("ignored",)))

    def test_packaged_english_data_is_unmodified(self):
        data = files(hotwords.__package__).joinpath("hotword_data")
        digest = sha256(data.joinpath("en_50k.txt").read_bytes()).hexdigest()
        self.assertEqual(digest, "5351ff405b1126ef555791dd4d9798a48e3e9a501a9fc481a9da957752cfb458")
        self.assertIn("CC BY-SA 4.0", data.joinpath("FrequencyWords.md").read_text(encoding="utf-8"))
        self.assertTrue(data.joinpath("CC-BY-SA-4.0.txt").is_file())
