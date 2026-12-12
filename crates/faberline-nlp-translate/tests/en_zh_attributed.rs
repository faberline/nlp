use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{AttributionKind, analyze_english_attribution};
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
    #[serde(rename = "reference_zh_Hant", alias = "runtime_reference_zh_Hant")]
    reference: String,
}

fn case(id: &str) -> Case {
    [
        include_str!("data/en_zh/reported_evaluation_v1.json"),
        include_str!("data/en_zh/broad_comparison_v1.json"),
    ]
    .iter()
    .flat_map(|fixture| serde_json::from_str::<Fixture>(fixture).unwrap().cases)
    .find(|row| row.id == id)
    .unwrap_or_else(|| panic!("missing adopted case {id}"))
}

fn span(source: &str, part: Span) -> String {
    source
        .chars()
        .skip(part.start_char)
        .take(part.end_char - part.start_char)
        .collect()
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

#[test]
fn keeps_reporters_distinct_from_the_actors_in_the_statements() {
    let fixture = case("EIA-REPORT-INDIRECT").source_text;
    let speech = analyze_english_attribution(&fixture).unwrap();
    assert_eq!(speech.kind, AttributionKind::Speech);
    assert_eq!(span(&fixture, speech.reporter), "The Senator");
    assert_eq!(span(&fixture, speech.action), "said");
    assert_eq!(span(&fixture, speech.marker), "that");
    assert_eq!(
        span(&fixture, speech.content),
        "it is important to pass the legislation in this session"
    );
    assert!(speech.matrix.is_none());

    let legal = case("SC-CLAUSE-01").source_text;
    let conclusion = analyze_english_attribution(&legal).unwrap();
    assert_eq!(conclusion.kind, AttributionKind::PriorConclusion);
    assert_eq!(
        span(&legal, conclusion.reporter),
        "The Arizona Supreme Court"
    );
    assert_eq!(span(&legal, conclusion.matrix.unwrap()), "denied relief");
    assert_eq!(span(&legal, conclusion.temporal_marker.unwrap()), "after");
    assert_eq!(span(&legal, conclusion.action), "concluding");
    assert_eq!(
        span(&legal, conclusion.content),
        "Lynch was not a “significant change in the law.”"
    );

    let cbo = case("REPORT-EVAL-02").source_text;
    let estimate = analyze_english_attribution(&cbo).unwrap();
    assert_eq!(estimate.kind, AttributionKind::Estimate);
    assert_eq!(span(&cbo, estimate.reporter), "CBO");
    assert!(span(&cbo, estimate.content).ends_with("2025–2034 period (see Table 1)"));
}

#[test]
fn renders_the_four_adopted_targets_in_both_source_modes() {
    let glossary = TranslationGlossary::new();
    for id in [
        "EIA-REPORT-INDIRECT",
        "SC-CLAUSE-01",
        "REPORT-EVAL-01",
        "REPORT-EVAL-02",
    ] {
        let fixture = case(id);
        let auto = translate(&fixture.source_text, None, &glossary);
        let en = translate(&fixture.source_text, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&en).unwrap(),
            "{id}"
        );
        assert_eq!(auto.target_text, fixture.reference, "{id}");
        assert_eq!(auto.track, TranslationTrack::VariantRule, "{id}");
        assert!(auto.unknown.is_empty(), "{id}");
    }
}

#[test]
fn the_numeric_slots_preserve_value_and_conditional_scope() {
    let glossary = TranslationGlossary::new();
    let ga = case("REPORT-EVAL-01")
        .source_text
        .replace("$76.4", "$76.45");
    assert!(
        translate(&ga, None, &glossary)
            .target_text
            .contains("764.5 億美元")
    );
    let cbo = case("REPORT-EVAL-02")
        .source_text
        .replace("2025–2034", "2035–2034");
    assert_eq!(translate(&cbo, None, &glossary).target_text, cbo);
}

#[test]
fn does_not_promote_findings_or_override_a_locked_term() {
    let mut glossary = TranslationGlossary::new();
    let fixture = case("REPORT-EVAL-03").source_text;
    assert!(analyze_english_attribution(&fixture).is_none());
    assert_eq!(translate(&fixture, None, &glossary).target_text, fixture);

    let speech = case("EIA-REPORT-INDIRECT").source_text;
    glossary.objects.push(GlossaryEntry {
        canonical: "legislation".to_owned(),
        surfaces: vec!["legislation".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定法案".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let locked = translate(&speech, None, &glossary);
    assert_ne!(locked.track, TranslationTrack::VariantRule);
    assert_eq!(locked.glossary_hits.len(), 1);
    assert!(locked.target_text.contains("指定法案"));
}
