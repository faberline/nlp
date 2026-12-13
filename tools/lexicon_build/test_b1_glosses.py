"""Check the B1 gloss source.

For the B1 acceptance replay, use a full-history checkout of the B1 candidate:

    NLP_B1_AUDIT=1 python3 -m unittest discover -s tools/lexicon_build -p test_b1_glosses.py

The replay uses the exact pre-B1 lexicon and compares the full generated file.
Future overlays can change the generated file, so run that replay on the B1
candidate or a commit with the same lexicon inputs and output.
"""

import os
import subprocess
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import apply_ja_glosses as build


PRE_B1 = "53af88d4876b432d532a0d0d5412ac4e4e90ef68"


def rows(content):
    return [
        line.split("\t")
        for line in content.splitlines()
        if line and not line.startswith("#")
    ]


def lexicon_key(row):
    return row[0], row[1], row[3], row[4]


def read_b1():
    header, *source_rows = rows(build.B1_GLOSS_TSV.read_text(encoding="utf-8"))
    if header != ["surface", "variant", "decided_upos", "upos_mask", "counterpart"]:
        raise ValueError("Unexpected B1 header")
    source = {}
    for surface, variant, decided, mask, gloss in source_rows:
        key = surface, variant, decided, mask
        if key in source or gloss in ("", "-") or gloss != gloss.strip():
            raise ValueError(f"Duplicate key or empty/unclean B1 gloss: {key!r}")
        source[key] = gloss
    return source


class B1GlossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = read_b1()

    def test_reviewed_potentials_keep_their_meaning(self):
        for surface, gloss in {
            "曲がれる": "能轉彎",
            "尊べる": "能敬重",
            "奮い起せる": "能鼓起",
            "差出せる": "能遞交",
            "縛れる": "能綁",
            "推せる": "可以推薦",
            "ほりおこせる": "能挖出",
            "追いつける": "能追上",
            "とびこめる": "能跳入",
            "飛べる": "能飛",
            "濯げる": "能沖洗",
            "たもてる": "能保持",
            "洗える": "能洗",
            "まもれる": "能守住",
            "とりつげる": "能轉達",
        }.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "VERB", "VERB")), gloss)

    def test_independent_ichidan_verbs_keep_ordinary_meaning(self):
        for surface, gloss in {
            "にえる": "煮熟",
            "失せる": "消失",
            "似せる": "模仿",
            "爆ぜる": "爆裂",
            "立ち遅れる": "落後",
            "砕ける": "破碎",
            "聞き入れる": "聽從",
            "泡立てる": "打出泡沫",
            "就ける": "任命",
        }.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "VERB", "VERB")), gloss)

    def test_reviewed_glosses_are_specific(self):
        for surface, pos, gloss in (
            ("扱使う", "VERB", "過度使喚"),
            ("敵前", "NOUN", "敵軍面前"),
            ("ハンザキ", "NOUN", "日本大鯢"),
        ):
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", pos, pos)), gloss)

    def test_reciprocal_glosses_cover_written_variants(self):
        for surface, gloss in {
            "さぐりあう": "互相試探",
            "さぐり合う": "互相試探",
            "探り合う": "互相試探",
            "探合う": "互相試探",
            "囁き合う": "互相低語",
            "だきあえる": "能相擁",
            "抱き合う": "相擁",
            "請け合う": "保證",
            "向かい合う": "相對",
            "出合う": "遇到",
        }.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "VERB", "VERB")), gloss)

    def test_glosses_keep_repetition_or_completion(self):
        for surface, decided, mask, gloss in (
            ("しばたたく", "VERB", "VERB", "連連眨眼"),
            ("しばたく", "VERB", "VERB", "連連眨眼"),
            ("まばたく", "VERB", "VERB", "眨眼"),
            ("ふりしきる", "VERB", "VERB", "下個不停"),
            ("歌いまくる", "VERB", "VERB", "唱個不停"),
            ("読過", "-", "NOUN|VERB", "讀完"),
        ):
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", decided, mask)), gloss)

    def test_more_reviewed_glosses_are_specific(self):
        for surface, decided, mask, gloss in (
            ("売り飛ばす", "VERB", "VERB", "索性賣掉"),
            ("売飛ばす", "VERB", "VERB", "索性賣掉"),
            ("売り飛ばせる", "VERB", "VERB", "可以索性賣掉"),
            ("メガネヘビ", "NOUN", "NOUN", "印度眼鏡蛇"),
            ("慣熟", "-", "NOUN|VERB", "熟練"),
            ("こき下ろす", "VERB", "VERB", "痛批"),
            ("ひっかつぐ", "VERB", "VERB", "一把扛起"),
            ("吹きかける", "VERB", "VERB", "對著吹氣"),
        ):
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", decided, mask)), gloss)

    def test_degree_adverbs_leave_negation_to_the_sentence(self):
        for surface, gloss in {
            "もうとう": "絲毫",
            "毛頭": "絲毫",
            "いっこうに": "一點也",
            "何ら": "絲毫",
            "なんにも": "什麼都",
            "びくとも": "一動也",
        }.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "ADV", "ADV")), gloss)
        self.assertEqual(self.source.get(("毛頭ない", "ja", "ADJ", "ADJ")), "毫無")

    def test_beginning_of_an_action_is_retained(self):
        for surface, gloss in {
            "あばれだす": "開始大鬧",
            "暴れだす": "開始大鬧",
            "暴れ出す": "開始大鬧",
            "さわぎだす": "鬧起來",
            "よみだす": "開始讀",
            "読み出す": "開始讀",
            "鳴り出す": "響起",
            "聞出す": "問出",
            "差出す": "遞交",
            "飛びだす": "衝出",
        }.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "VERB", "VERB")), gloss)

    def test_newly_reviewed_glosses_keep_their_specific_action(self):
        for surface, pos, gloss in (
            ("振かざす", "VERB", "高舉"),
            ("振りかざす", "VERB", "高舉"),
            ("振り翳す", "VERB", "高舉"),
            ("振り回す", "VERB", "揮舞"),
            ("ふくまる", "VERB", "包含在內"),
            ("そめわける", "VERB", "分別染成不同顏色"),
            ("染め分ける", "VERB", "分別染成不同顏色"),
        ):
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", pos, pos)), gloss)

    def test_dobatto_gloss_leaves_the_action_to_the_verb(self):
        self.assertEqual(self.source.get(("ドバっと", "ja", "ADV", "ADV")), "一下子大量")

    def test_other_reviewed_glosses_keep_the_common_sense(self):
        for surface, decided, mask, gloss in (
            ("消飛ぶ", "VERB", "VERB", "消失無蹤"),
            ("大昔", "-", "ADV|NOUN", "很久以前"),
            ("献杯", "-", "NOUN|VERB", "舉杯悼念"),
            ("うらがれる", "VERB", "VERB", "枝葉從尖端枯萎"),
            ("待ち侘る", "VERB", "VERB", "苦苦等候"),
            ("にょきにょき", "ADV", "ADV", "接連冒出"),
            ("ピカッと", "ADV", "ADV", "閃一下"),
            ("グツグツ", "ADV", "ADV", "咕嘟"),
            ("トビ", "NOUN", "NOUN", "老鷹"),
            ("ワークブック", "NOUN", "NOUN", "習作簿"),
        ):
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", decided, mask)), gloss)

    def test_deferred_entries_keep_their_original_lexicon_rows(self):
        for surface in ("まんざら", "あながち", "かならずしも", "滅多に", "浜", "濱", "石垣"):
            with self.subTest(surface=surface):
                self.assertFalse(any(key[0] == surface for key in self.source))

    def test_short_glosses_also_work_in_place_names(self):
        for surface, gloss in {"櫻": "櫻", "稲": "稻", "縄": "繩", "宝": "寶"}.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "NOUN", "NOUN")), gloss)


@unittest.skipUnless(os.environ.get("NLP_B1_AUDIT") == "1", "B1 acceptance replay is opt-in")
class B1AcceptanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = subprocess.check_output(
            ["git", "show", f"{PRE_B1}:{build.JA_TSV.relative_to(build.REPO_ROOT)}"],
            cwd=build.REPO_ROOT,
        )
        cls.generated = build.JA_TSV.read_bytes()
        cls.source = read_b1()

    def test_b1_only_fills_unique_empty_rows_with_first_party_glosses(self):
        before = rows(self.original.decode("utf-8"))
        after = rows(self.generated.decode("utf-8"))
        self.assertEqual(len(before), len(after))
        applied_keys = Counter()
        for old, new in zip(before, after):
            key = lexicon_key(old)
            self.assertEqual(old[:6], new[:6], key)
            if key in self.source:
                self.assertEqual(old[6], "-", key)
                self.assertEqual(new[6], self.source[key], key)
                expected_meta = old[7] if old[7] != "-" else ""
                if "src=first_party_mit" not in expected_meta.split(";"):
                    expected_meta = ";".join(filter(None, (expected_meta, "src=first_party_mit")))
                self.assertEqual(new[7], expected_meta, key)
                applied_keys[key] += 1
            else:
                self.assertEqual(old, new, key)
        self.assertEqual(applied_keys, Counter({key: 1 for key in self.source}))

    def test_rebuild_from_pre_b1_is_byte_identical_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "ja.tsv"
            target.write_bytes(self.original)
            with patch.object(build, "JA_TSV", target), redirect_stdout(StringIO()) as output:
                self.assertEqual(build.main(), 0)
                self.assertEqual(target.read_bytes(), self.generated)
                output.seek(0)
                output.truncate()
                self.assertEqual(build.main(), 0)
                self.assertIn("updated=0, inserted=0", output.getvalue())
            self.assertEqual(target.read_bytes(), self.generated)


if __name__ == "__main__":
    unittest.main()
