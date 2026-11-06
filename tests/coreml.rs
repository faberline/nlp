#![cfg(all(target_os = "macos", feature = "coreml"))]

use std::{env, path::PathBuf};

use anyhow::{Context, Result};
use faberline_nlp::{
    models::{ComputeUnits, SemanticIndex, Tagger},
    text::Locale,
};

fn assets() -> Result<PathBuf> {
    env::var_os("NLP_COREML_ASSETS")
        .map(PathBuf::from)
        .context("set NLP_COREML_ASSETS")
}

#[test]
#[ignore = "requires the compiled Core ML models"]
fn tags_three_locales_and_preserves_byte_ranges() -> Result<()> {
    for (locale, source, verb, names) in [
        (
            Locale::English,
            "📍 Note. Tim Cook joined Apple in California.",
            "joined",
            [("Tim Cook", "PER"), ("California", "LOC"), ("Apple", "ORG")],
        ),
        (
            Locale::ChineseTaiwan,
            "馬英九到臺北參加國立臺灣大學的活動。工程師使用電腦。",
            "使用",
            [("馬英九", "PER"), ("臺北", "LOC"), ("國立臺灣大學", "ORG")],
        ),
        (
            Locale::ChineseChina,
            "马云在杭州创办了阿里巴巴。工程师使用电脑。",
            "使用",
            [("马云", "PER"), ("杭州", "LOC"), ("阿里巴巴", "ORG")],
        ),
    ] {
        let tagger = Tagger::load(locale, &assets()?, ComputeUnits::CPUOnly)?;
        let tags = tagger.tag(source)?;
        assert!(tagger.tag(" \t\n")?.parts_of_speech.is_empty());
        assert!(
            tags.parts_of_speech
                .iter()
                .any(|tag| tag.text == verb && tag.label.starts_with('V')),
            "{locale:?}: {tags:?}"
        );
        for (name, kind) in names {
            assert!(
                tags.entities
                    .iter()
                    .any(|tag| tag.text == name && tag.label == kind),
                "{locale:?}: {tags:?}"
            );
        }
        for tag in tags.parts_of_speech.iter().chain(&tags.entities) {
            assert_eq!(source.get(tag.bytes.clone()), Some(tag.text));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the compiled Core ML models"]
fn ranks_passages_across_all_three_locales() -> Result<()> {
    let mut index = SemanticIndex::load(&assets()?, ComputeUnits::CPUOnly)?;
    let backup = "定期備份資料庫可在硬碟故障後還原資料。";
    index.insert("backup", backup)?;
    index.insert("ice", "冰川融化会推高海平面，威胁沿海城市。")?;
    index.insert(
        "health",
        "Regular exercise can reduce blood pressure and improve heart health.",
    )?;

    for (query, expected) in [
        (
            "How can I recover data after a hard drive failure?",
            "backup",
        ),
        ("硬盘损坏后怎样找回数据库内容？", "backup"),
        ("What causes sea levels to rise?", "ice"),
        ("海平面上升和冰河有什麼關係？", "ice"),
        ("怎樣做能降低血壓？", "health"),
        ("什么活动对心脏有益？", "health"),
    ] {
        let hits = index.search(query, 1)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, expected, "{query}: {hits:?}");
        assert!(hits[0].score.is_finite());
    }

    assert!(index.insert("backup", &"too long ".repeat(300)).is_err());
    assert!(index.search(" ", 1).is_err());
    assert_eq!(index.search("restore data", 1)?[0].text, backup);
    Ok(())
}
