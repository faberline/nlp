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

fn case(data: &str, id: &str) -> String {
    serde_json::from_str::<Fixture>(data)
        .unwrap()
        .cases
        .into_iter()
        .find(|case| case.id == id)
        .unwrap_or_else(|| panic!("Missing public case {id}"))
        .source_text
}

fn broad(id: &str) -> String {
    case(include_str!("data/en_zh/broad_comparison_v1.json"), id)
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

fn check(source: &str, expected: &str) {
    let glossary = TranslationGlossary::new();
    let automatic = translate(source, None, &glossary);
    let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(
        serde_json::to_value(&automatic).unwrap(),
        serde_json::to_value(&explicit).unwrap()
    );
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
    assert_eq!(automatic.target_text, expected);
}

#[test]
fn the_forecast_reason_belongs_to_the_passive_clause() {
    check(
        &broad("NWS-CAUSE-FORECAST"),
        "因此，預報非劇烈天氣在不少情況下可能更困難，但這類預報會因天氣仍然溫和、影響小而被忽視。",
    );
}

#[test]
fn nested_relatives_keep_their_respective_human_hosts() {
    check(
        &broad("18F-LINK-RELATIVES"),
        "我們有出色的設計師和策略師，他們擅長滿足日後會使用你的產品或服務的人的需求。",
    );
}

#[test]
fn a_cause_with_a_different_scope_or_a_locked_host_uses_the_previous_path() {
    let forecast = broad("NWS-CAUSE-FORECAST");
    let other = forecast.replace(
        "can often be more difficult, but is overlooked because the weather remains benign and low impact",
        "can often be more difficult because the weather remains benign and low impact, but is overlooked",
    );
    assert_eq!(
        translate(&other, None, &TranslationGlossary::new()).target_text,
        other
    );

    let mut glossary = TranslationGlossary::new();
    glossary.objects.push(GlossaryEntry {
        canonical: "weather".to_owned(),
        surfaces: vec!["weather".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定天候".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let locked = translate(&forecast, None, &glossary);
    assert_ne!(locked.track, TranslationTrack::VariantRule);
    assert!(!locked.glossary_hits.is_empty());
    assert!(locked.target_text.contains("指定天候"));
}

#[test]
fn relative_area_and_visitor_obligation_keep_distinct_subjects() {
    let fixture = include_str!("data/en_zh/relative_areas_v1.json");
    let source = case(fixture, "REL-SCOPE-NPS-AREAS-01");
    let glossary = TranslationGlossary::new();
    let automatic = translate(&source, None, &glossary);
    let explicit = translate(&source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(
        serde_json::to_value(&automatic).unwrap(),
        serde_json::to_value(&explicit).unwrap()
    );
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
    assert!(automatic.target_text.contains("遊客"));
    assert!(automatic.target_text.contains("自然、文化或遊憩環境"));
    assert!(automatic.target_text.contains("自身安全"));
    assert!(automatic.target_text.contains("相當程度"));

    let control = case(fixture, "REL-SCOPE-NPS-CONTENT-THAT-CONTROL-01");
    assert_eq!(translate(&control, None, &glossary).target_text, control);
}

#[test]
fn coordinated_records_keep_their_distinct_human_attachments() {
    let source = case(
        include_str!("data/en_zh/relative_records_v1.json"),
        "REL-SCOPE-NARA-COORD-HUMANS-01",
    );
    check(
        &source,
        "我們的歷史與權利不只見於憲法修正案和總統公告，也見於其他紀錄，例如曾為我們權利而戰者的退伍軍人檔案，以及夢想形塑了我們國家的人們的移民檔案。",
    );
    let different = source.replace("our rights, and immigration", "our rights and immigration");
    let glossary = TranslationGlossary::new();
    assert_eq!(
        translate(&different, None, &glossary).target_text,
        different
    );
}
