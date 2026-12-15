use crate::{TargetVariant, TranslateOptions, TranslateUnknownKind, TranslationGlossary, analyze_and_translate};
use faberline_nlp::doc::model::Backend;

#[test]
fn ambiguous_kana_address_preserves_source_and_phone_roles() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    for (source, name, time, recipient) in [
        ("はなさんは先週、店長に電話しました。", "はなさん", "上週", "店長"),
        ("つばささんは来週、担当者に電話します。", "つばささん", "下週", "擔當者"),
        ("あきらさんは明日、店員に電話します。", "あきらさん", "明天", "店員"),
    ] {
        let out = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(out.target_text.starts_with(name), "{source}: {}", out.target_text);
        assert!(out.target_text.contains(time) && out.target_text.contains(recipient)
            && out.target_text.contains("打電話"), "{source}: {}", out.target_text);
        assert!(out.unknown.iter().any(|u| u.kind == TranslateUnknownKind::LowConfidence
            && u.source_span.start_char == 0 && u.source_span.end_char == name.chars().count()),
            "{source}: {:?}", out.unknown);
    }
}
