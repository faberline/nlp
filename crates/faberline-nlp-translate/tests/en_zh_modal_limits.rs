use faberline_nlp::doc::model::Backend;
use faberline_nlp_translate::{
    GlossaryEntry, TargetVariant, TranslateOptions, TranslatedDocument, TranslationGlossary,
    TranslationTrack, analyze_and_translate,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    source_text: String,
}

fn source(fixture: &str, id: &str) -> String {
    serde_json::from_str::<Fixture>(fixture)
        .unwrap()
        .cases
        .into_iter()
        .find(|case| case.id == id)
        .unwrap_or_else(|| panic!("Missing public case {id}"))
        .source_text
}

fn broad(id: &str) -> String {
    source(include_str!("data/en_zh/broad_comparison_v1.json"), id)
}

fn translate(
    source: &str,
    hint: Option<TargetVariant>,
    glossary: &TranslationGlossary,
) -> TranslatedDocument {
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    options.source_hint = hint;
    analyze_and_translate(source, &options, glossary, None, Backend::Onnx).unwrap()
}

fn check_target(source: &str, fragments: &[&str]) {
    let glossary = TranslationGlossary::new();
    let automatic = translate(source, None, &glossary);
    let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(
        serde_json::to_value(&automatic).unwrap(),
        serde_json::to_value(&explicit).unwrap()
    );
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
    for fragment in fragments {
        assert!(
            automatic.target_text.contains(fragment),
            "{source}: missing {fragment}"
        );
    }
}

#[test]
fn keeps_the_permission_question_and_answer_independent() {
    let faq = broad("GEN-MOD-02");
    let (question, answer) = faq.split_once("? ").unwrap();
    let question = format!("{question}?");
    check_target(&question, &["我可以在海灘上開自己的車嗎？"]);
    check_target(
        answer,
        &["僅限政府車輛和緊急車輛行駛", "這兩類車輛都須獲得授權"],
    );
    check_target(
        &faq,
        &["我可以在海灘上開自己的車嗎？", "這兩類車輛都須獲得授權"],
    );
}

#[test]
fn keeps_each_site_and_limits_consecutive_rather_than_total_stays() {
    check_target(
        &broad("GEN-TIME-03"),
        &["第 113 號營地", "任何一座避難小屋", "連住"],
    );
    let combined = source(
        include_str!("data/en_zh/consecutive_stays_v1.json"),
        "MODAL-SCOPE-NPS-CONSECUTIVE-NIGHTS-01",
    );
    check_target(
        &combined,
        &["連住超過 3 晚", "任何偏遠地區的營地", "第 113 號營地"],
    );
}

#[test]
fn leaves_unproved_exceptions_and_term_locks_intact() {
    let glossary = TranslationGlossary::new();
    let stay = broad("GEN-TIME-03");
    for other in [
        stay.replace("may not", "may"),
        stay.replace("consecutive nights", "one night"),
        format!("{} unless otherwise posted.", stay.trim_end_matches('.')),
    ] {
        assert_eq!(translate(&other, None, &glossary).target_text, other);
    }

    let mut glossary = TranslationGlossary::new();
    glossary.objects.push(GlossaryEntry {
        canonical: "government vehicles".to_owned(),
        surfaces: vec!["government".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定政府".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let faq = broad("GEN-MOD-02");
    let (_, answer) = faq.split_once("? ").unwrap();
    let ambiguous = answer.replace(
        "government and emergency vehicles",
        "government vehicles and emergency vehicles",
    );
    assert_eq!(
        translate(&ambiguous, None, &TranslationGlossary::new()).target_text,
        ambiguous
    );
    check_target(
        "Only authorized emergency vehicles may be driven on park roads.",
        &["只有獲得授權的緊急車輛", "園區道路"],
    );
    let locked = translate(answer, None, &glossary);
    assert_ne!(locked.track, TranslationTrack::VariantRule);
    assert_eq!(locked.glossary_hits.len(), 1);
    assert!(locked.target_text.contains("指定政府"));
}

#[test]
fn preserves_independent_permission_conditions_and_passive_prohibitions() {
    let fixture = include_str!("data/en_zh/modal_limits_v1.json");
    let equipment = source(fixture, "MODAL-SCOPE-NARA-SCANNER-01");
    check_target(&equipment, &["個人電腦", "打字機", "檢查", "其他研究人員"]);
    let card = source(fixture, "MODAL-SCOPE-USGS-CHARGECARD-01");
    check_target(&card, &["不得", "政府公務卡", "任何個人旅行費用"]);
    let control = source(fixture, "MODAL-SCOPE-NWS-EAS-CONTROL-01");
    let output = translate(&control, None, &TranslationGlossary::new());
    assert_eq!(output.target_text, control);
}
