#!/usr/bin/env python3
"""Derive Japanese-to-Traditional-Chinese kango glosses using Unicode-3.0 Unihan
shinjitai-to-Traditional glyph mappings in `crates/faberline-nlp/src/lexicon/ja.rs`.

Reads `ja.tsv` and `zh_hant.tsv`, finds pure-Han entries (length >= 2) with
`counterpart == '-'`, maps shinjitai glyphs to Traditional Han, verifies that
the resulting word exists in `zh_hant.tsv` with a compatible UPOS, and excludes
known Japanese-Chinese false friends.

Outputs `tools/lexicon_build/data/unihan_kango_glosses.tsv`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
JA_RS_PATH = REPO_ROOT / "crates/faberline-nlp/src/lexicon/ja.rs"
JA_TSV_PATH = REPO_ROOT / "crates/faberline-nlp/lexicon/data/ja.tsv"
ZH_HANT_TSV_PATH = REPO_ROOT / "crates/faberline-nlp/lexicon/data/zh_hant.tsv"
OUT_TSV_PATH = REPO_ROOT / "tools/lexicon_build/data/unihan_kango_glosses.tsv"

PURE_HAN_RE = re.compile(r"^[\u4E00-\u9FFF\u3400-\u4DBF]{2,}$")

# Japanese-Chinese false friends (and their Traditional Han forms) where the
# Japanese kango meaning diverges from modern Traditional Chinese usage.
FALSE_FRIEND_BLOCKLIST: frozenset[str] = frozenset(
    {
        "手紙",
        "勉強",
        "娘",
        "大丈夫",
        "新聞",
        "汽車",
        "邪魔",
        "湯",
        "床",
        "猪",
        "豬",
        "人参",
        "人參",
        "怪我",
        "我慢",
        "大家",
        "愛人",
        "老婆",
        "先生",
        "高校",
        "暗算",
        "必死",
        "結構",
        "適当",
        "適當",
        "都合",
        "無理",
        "迷惑",
        "得意",
        "夢中",
        "一生",
        "人間",
        "世間",
        "小人",
        "大人",
        "子供",
        "留守",
        "料理",
        "工作",
        "行事",
        "約束",
        "階段",
        "天井",
        "風邪",
        "味方",
        "元気",
        "元氣",
        "気分",
        "氣分",
        "気持ち",
        "油断",
        "油斷",
        "冗談",
        "喧嘩",
        "丁寧",
        "大切",
        "真面目",
        "切手",
        "文句",
        "非常",
        "普通",
        "丈夫",
        "地道",
        "出世",
        "化粧",
        "土産",
        "工夫",
        "風呂",
        "泥棒",
        "弁当",
        "弁當",
        "辨當",
        "写真",
        "寫真",
        "映画",
        "映畫",
        "返事",
        "心配",
        "残念",
        "殘念",
        "大変",
        "大變",
        "病気",
        "病氣",
        "交番",
        "苗字",
        "出張",
        "残業",
        "殘業",
        "遅刻",
        "遲刻",
        "欠席",
        "缺席",
        "卒業",
        "卒學",
        "授業",
        "机",
        "湯呑",
        "湯沸",
        "着物",
        "着物",
        "足袋",
        "下駄",
        "草履",
        "布団",
        "畳",
        "疊",
        "襖",
        "障子",
        "玄関",
        "玄關",
        "台所",
        "臺所",
        "便所",
        "廊下",
        "階段",
        "屋上",
        "地下",
        "駅",
        "驛",
        "電車",
        "列車",
        "乗車",
        "乘車",
        "切符",
        "定期",
        "改札",
        "特急",
        "急行",
        "普通",
        "各駅",
        "各驛",
        "終点",
        "終點",
        "始発",
        "始發",
        "乗換",
        "乘換",
        "見舞",
        "見合",
        "見当",
        "見當",
        "見本",
        "見物",
        "見事",
        "見込",
        "見知",
        "見習",
        "見捨",
        "見守",
        "見送",
        "見直",
        "見返",
        "見分",
        "見抜",
        "見失",
        "見落",
        "見過",
        "見忘",
        "見覚",
        "見覺",
        "見慣",
        "見飽",
        "見極",
        "見定",
        "見破",
        "見抜",
        "見透",
        "見通",
        "見渡",
        "見晴",
        "見下",
        "見上",
        "見回",
        "見廻",
        "見入",
        "見出",
        "見付",
        "見着",
        "見当",
        "見舞",
        "挨拶",
        "御飯",
        "ご飯",
        "食事",
        "朝食",
        "昼食",
        "晝食",
        "夕食",
        "晩飯",
        "晚飯",
        "夜食",
        "飲物",
        "食物",
        "買物",
        "荷物",
        "建物",
        "果物",
        "着物",
        "履物",
        "乗物",
        "讀物",
        "読物",
        "書物",
        "見物",
        "偽物",
        "僞物",
        "本物",
        "宝物",
        "寶物",
        "贈物",
        "忘物",
        "落物",
        "拾物",
        "預物",
        "借物",
        "貸物",
        "売物",
        "賣物",
        "買物",
        "代物",
        "品物",
        "荷物",
        "獲物",
        "怪物",
        "魔物",
        "化け物",
        "生き物",
        "食べ物",
        "飲み物",
        "乗り物",
        "建物",
        "着物",
        "買い物",
        "贈り物",
        "忘れ物",
        "落とし物",
        "拾い物",
        "預かり物",
        "借り物",
        "貸し物",
        "売り物",
    }
)


def load_shinjitai_table(ja_rs_path: Path) -> dict[str, str]:
    text = ja_rs_path.read_text(encoding="utf-8")
    m = re.search(
        r"pub fn map_ja_shinjitai_char\(c: char\) -> char \{(.*?)\n\}",
        text,
        re.DOTALL,
    )
    if not m:
        raise RuntimeError(f"Could not find map_ja_shinjitai_char in {ja_rs_path}")
    pairs = re.findall(r"'(.)' => '(.)',", m.group(1))
    if not pairs:
        raise RuntimeError(f"No pairs parsed from map_ja_shinjitai_char in {ja_rs_path}")
    return dict(pairs)


def map_shinjitai(s: str, table: dict[str, str]) -> str:
    return "".join(table.get(c, c) for c in s)


def load_zh_hant_upos(zh_hant_path: Path) -> dict[str, set[str]]:
    zh_upos: dict[str, set[str]] = {}
    with zh_hant_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 5:
                continue
            surf, upos_mask = cols[0], cols[4]
            zh_upos.setdefault(surf, set()).update(upos_mask.split("|"))
    return zh_upos


def derive_glosses() -> list[tuple[str, str, str, str]]:
    table = load_shinjitai_table(JA_RS_PATH)
    zh_upos = load_zh_hant_upos(ZH_HANT_TSV_PATH)

    results: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    with JA_TSV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 8:
                continue
            surf, _var, _cost, dupos, mask, _lemma, cp, _meta = cols[:8]
            if cp != "-":
                continue
            if not PURE_HAN_RE.match(surf):
                continue
            if surf in FALSE_FRIEND_BLOCKLIST:
                continue
            trad = map_shinjitai(surf, table)
            if trad in FALSE_FRIEND_BLOCKLIST:
                continue
            if trad not in zh_upos:
                continue

            ja_pos = set(mask.split("|"))
            if not (ja_pos & zh_upos[trad]):
                continue

            key = (surf, dupos)
            if key in seen:
                continue
            seen.add(key)
            results.append((surf, dupos, trad, "unihan_zh_hant"))

    results.sort()
    return results


def write_glosses(rows: list[tuple[str, str, str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# surface\tdecided_upos\tcounterpart\tsrc\n")
        for surf, dupos, trad, src in rows:
            f.write(f"{surf}\t{dupos}\t{trad}\t{src}\n")


def apply_glosses(gloss_path: Path, ja_tsv_path: Path) -> int:
    glosses: dict[tuple[str, str], tuple[str, str]] = {}
    with gloss_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            surf, dupos, cp, src = line.split("\t")
            glosses[(surf, dupos)] = (cp, src)

    updated = 0
    out_lines: list[str] = []
    with ja_tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw or raw.startswith("#"):
                out_lines.append(line)
                continue
            cols = raw.split("\t")
            if len(cols) < 8:
                out_lines.append(line)
                continue
            key = (cols[0], cols[3])
            if cols[6] == "-" and key in glosses:
                cp, src = glosses[key]
                cols[6] = cp
                src_tag = f"src={src}"
                if cols[7] == "-":
                    cols[7] = src_tag
                elif src_tag not in cols[7].split(";"):
                    cols[7] = f"{cols[7]};{src_tag}"
                updated += 1
                out_lines.append("\t".join(cols) + "\n")
            else:
                out_lines.append(line)

    with ja_tsv_path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(out_lines)
    return updated


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply generated glosses to crates/faberline-nlp/lexicon/data/ja.tsv",
    )
    args = parser.parse_args(argv)

    rows = derive_glosses()
    write_glosses(rows, OUT_TSV_PATH)
    print(f"Wrote {len(rows)} entries to {OUT_TSV_PATH.relative_to(REPO_ROOT)}")

    if args.apply:
        updated = apply_glosses(OUT_TSV_PATH, JA_TSV_PATH)
        print(f"Applied {updated} glosses to {JA_TSV_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
