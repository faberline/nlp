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
    role: Option<String>,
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

fn cases(data: &str) -> Vec<Case> {
    serde_json::from_str::<Fixture>(data).unwrap().cases
}

fn adopted() -> Vec<Case> {
    cases(include_str!("data/en_zh/coordinate_clauses_v1.json"))
}

fn broad(id: &str) -> String {
    cases(include_str!("data/en_zh/broad_comparison_v1.json"))
        .into_iter()
        .find(|case| case.id == id)
        .unwrap_or_else(|| panic!("Missing public benchmark case {id}"))
        .source_text
}

fn check_target(source: &str, phrases: &[&str]) {
    let glossary = TranslationGlossary::new();
    let automatic = translate(source, None, &glossary);
    let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(
        serde_json::to_value(&automatic).unwrap(),
        serde_json::to_value(&explicit).unwrap()
    );
    for phrase in phrases {
        assert!(
            automatic.target_text.contains(phrase),
            "{source}: missing {phrase}"
        );
    }
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
}

#[test]
fn aligns_each_subject_with_its_own_action_and_time() {
    let census = broad("CENSUS-TIME-ONGOING");
    check_target(
        &census,
        &["2020 年人口普查正在進行", "全美每天都有更多家庭回覆"],
    );
    for case in adopted() {
        match case.id.as_str() {
            "COORD-CLAUSE-DENALI-01" => check_target(
                &case.source_text,
                &["道路", "清雪", "遊客", "4 月下旬", "最多 30 英里"],
            ),
            "COORD-CLAUSE-USGS-01" => check_target(
                &case.source_text,
                &["90%", "6 月", "9 月", "但湖水", "11 月才"],
            ),
            _ => assert_eq!(case.role.as_deref(), Some("control")),
        }
    }
}

#[test]
fn declines_a_same_subject_control_and_keeps_a_term_lock() {
    let control = adopted()
        .into_iter()
        .find(|case| case.role.as_deref() == Some("control"))
        .unwrap();
    assert_eq!(
        translate(&control.source_text, None, &TranslationGlossary::new()).target_text,
        control.source_text
    );

    let ambiguous = broad("18F-LINK-BUT");
    assert_eq!(
        translate(&ambiguous, None, &TranslationGlossary::new()).target_text,
        ambiguous
    );

    let mut glossary = TranslationGlossary::new();
    glossary.objects.push(GlossaryEntry {
        canonical: "households".to_owned(),
        surfaces: vec!["households".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定住戶".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let locked = translate(&broad("CENSUS-TIME-ONGOING"), None, &glossary);
    assert_ne!(locked.track, TranslationTrack::VariantRule);
    assert_eq!(locked.glossary_hits.len(), 1);
    assert!(locked.target_text.contains("指定住戶"));
}
