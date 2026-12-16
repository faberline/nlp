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
    #[serde(rename = "zh_Hant", alias = "proposed_zh_Hant")]
    zh_hant: String,
}

fn adopted_cases() -> Vec<Case> {
    serde_json::from_str::<Fixture>(include_str!("data/en_zh/compensation_transfer_v1.json"))
        .unwrap()
        .cases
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

fn check_translation(source: &str, expected: &str) {
    let glossary = TranslationGlossary::new();
    let automatic = translate(source, None, &glossary);
    let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(
        serde_json::to_value(&automatic).unwrap(),
        serde_json::to_value(&explicit).unwrap()
    );
    assert_eq!(automatic.target_text, expected);
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
}

#[test]
fn keeps_expressed_payer_and_passive_receipt_distinct() {
    let references = serde_json::from_str::<Fixture>(include_str!(
        "data/en_zh/compensation_benchmark_addendum_v1.json"
    ))
    .unwrap();
    assert_eq!(references.cases.len(), 2);
    for case in references.cases {
        check_translation(&case.source_text, &case.zh_hant);
    }
    check_translation(
        "I will compensate you for joining us for this interview.",
        "你和我們一起參加這次訪談，我會給你報酬。",
    );
}

#[test]
fn respects_entitlement_after_termination_and_award_after_release() {
    for case in adopted_cases() {
        match case.id.as_str() {
            "COMP-TRANSFER-01" | "COMP-TRANSFER-02" => {
                check_translation(&case.source_text, &case.zh_hant);
            }
            "COMP-TRANSFER-03" => {
                let control = translate(&case.source_text, None, &TranslationGlossary::new());
                assert_eq!(control.target_text, case.source_text);
            }
            id => panic!("unexpected adopted case {id}"),
        }
    }
}

#[test]
fn preserves_the_term_lock_and_does_not_upgrade_negative_outcomes() {
    let mut glossary = TranslationGlossary::new();
    let source = "You’d still receive compensation if you end the session early.";
    glossary.objects.push(GlossaryEntry {
        canonical: "compensation".to_owned(),
        surfaces: vec!["compensation".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定津貼".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let locked = translate(source, None, &glossary);
    assert_ne!(locked.track, TranslationTrack::VariantRule);
    assert_eq!(locked.glossary_hits.len(), 1);
    assert!(locked.target_text.contains("指定津貼"));

    let source = source.replace("still receive", "not receive");
    let fallback = translate(&source, None, &TranslationGlossary::new());
    assert_eq!(fallback.target_text, source);
}
