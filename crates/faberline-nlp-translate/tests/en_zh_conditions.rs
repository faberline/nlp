use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{ConditionalPlacement, split_english_conditional};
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

#[derive(Deserialize)]
struct ReferenceAddendum {
    cases: Vec<Reference>,
}

#[derive(Deserialize)]
struct Reference {
    id: String,
    #[serde(rename = "reference_zh_Hant")]
    wording: String,
}

fn case(id: &str) -> Case {
    [
        include_str!("data/en_zh/conditional_modality_v1.json"),
        include_str!("data/en_zh/broad_comparison_v1.json"),
    ]
    .iter()
    .flat_map(|fixture| serde_json::from_str::<Fixture>(fixture).unwrap().cases)
    .find(|row| row.id == id)
    .unwrap_or_else(|| panic!("missing adopted case {id}"))
}

fn surface(source: &str, span: Span) -> &str {
    assert!(source.is_ascii());
    &source[span.start_char..span.end_char]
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
fn condition_boundaries_include_whole_consequences() {
    let leading = case("COND-MOD-01").source_text;
    let form = split_english_conditional(&leading).unwrap();
    assert_eq!(form.placement, ConditionalPlacement::Leading);
    assert_eq!(surface(&leading, form.marker), "If");
    assert_eq!(
        surface(&leading, form.antecedent),
        "the eye of the storm passes over your area"
    );
    assert_eq!(surface(&leading, form.boundary.unwrap()), ",");
    let consequence = surface(&leading, form.consequence);
    assert!(consequence.starts_with("there will be a short period of calm"));
    assert!(consequence.ends_with("winds coming from the opposite direction"));

    let trailing = case("COND-MOD-02").source_text;
    let form = split_english_conditional(&trailing).unwrap();
    assert_eq!(form.placement, ConditionalPlacement::Trailing);
    assert_eq!(
        surface(&trailing, form.antecedent),
        "you need to leave your home"
    );
    assert_eq!(
        surface(&trailing, form.consequence),
        "Allow enough time to pack and inform friends and family"
    );
    assert!(form.boundary.is_none());
    assert_eq!(surface(&trailing, form.punctuation), ".");

    for unsupported in [
        "Check if you need to leave your home.",
        "If you need to leave your home, call if the office is open.",
        "If the eye of the storm, there will be calm.",
        "If the request passes\nits checks, please call.",
    ] {
        assert!(
            split_english_conditional(unsupported).is_none(),
            "{unsupported}"
        );
    }
}

#[test]
fn public_conditions_keep_participants_modality_and_coordination() {
    let glossary = TranslationGlossary::new();
    let addendum = serde_json::from_str::<ReferenceAddendum>(include_str!(
        "data/en_zh/conditional_reference_addendum_v1.json"
    ))
    .unwrap();
    for id in [
        "COND-MOD-01",
        "COND-MOD-02",
        "18F-COND-NOTETAKERS",
        "DOE-COND-BASEMENT",
    ] {
        let row = case(id);
        let auto = translate(&row.source_text, None, &glossary);
        let explicit = translate(&row.source_text, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{id}"
        );
        let reference = addendum
            .cases
            .iter()
            .find(|case| case.id == id)
            .map_or(row.reference.as_str(), |case| case.wording.as_str());
        assert_eq!(auto.target_text, reference, "{id}");
        assert_eq!(auto.track, TranslationTrack::VariantRule, "{id}");
        assert!(auto.unknown.is_empty(), "{id}");
    }
}

#[test]
fn unsupported_scope_and_locked_terms_keep_the_fallback() {
    let mut glossary = TranslationGlossary::new();
    let control = case("COND-MOD-03").source_text;
    let instruction = case("COND-MOD-02").source_text;
    let basement = case("DOE-COND-BASEMENT").source_text;
    for source in [
        control,
        instruction.replace("and inform", "or inform"),
        instruction.replace("if you need", "if you do not need"),
        basement.replace("should fully", "should not fully"),
    ] {
        assert_eq!(translate(&source, None, &glossary).target_text, source);
    }

    let recombined = "Reserve sufficient time to pack and notify friends and neighbors if you need to leave the building.";
    assert_eq!(
        translate(recombined, None, &glossary).target_text,
        "如果你需要離開這棟建築物，請預留足夠時間打包並通知朋友和鄰居。"
    );

    glossary.objects.push(GlossaryEntry {
        canonical: "insulation".to_owned(),
        surfaces: vec!["insulation".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定隔熱材料".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let output = translate(&basement, None, &glossary);
    assert_ne!(output.track, TranslationTrack::VariantRule);
    assert_eq!(output.glossary_hits.len(), 1);
    assert!(output.target_text.contains("指定隔熱材料"));
}

#[derive(Deserialize)]
struct BoundaryFixture {
    cases: Vec<BoundaryCase>,
}

#[derive(Deserialize)]
struct BoundaryCase {
    id: String,
    source_text: String,
    expected_boundary: ExpectedBoundary,
}

#[derive(Deserialize)]
struct ExpectedBoundary {
    marker: ExpectedRange,
    antecedent: ExpectedRange,
    boundary_comma: ExpectedRange,
    connector: Option<ExpectedRange>,
    consequence: ExpectedRange,
}

#[derive(Deserialize)]
struct ExpectedRange {
    start: usize,
    end: usize,
    text: String,
}

fn check_range(source: &str, actual: Span, expected: ExpectedRange) {
    assert_eq!(
        (actual.start_char, actual.end_char),
        (expected.start, expected.end)
    );
    assert_eq!(surface(source, actual), expected.text);
}

#[test]
fn written_then_preserves_internal_commas_and_the_implicit_control() {
    let adopted = serde_json::from_str::<BoundaryFixture>(include_str!(
        "data/en_zh/conditional_boundaries_v1.json"
    ))
    .unwrap();
    let glossary = TranslationGlossary::new();
    for row in adopted.cases {
        let source = &row.source_text;
        let form = split_english_conditional(source).unwrap_or_else(|| panic!("{}", row.id));
        let expected = row.expected_boundary;
        assert_eq!(form.placement, ConditionalPlacement::Leading, "{}", row.id);
        check_range(source, form.marker, expected.marker);
        check_range(source, form.antecedent, expected.antecedent);
        check_range(source, form.boundary.unwrap(), expected.boundary_comma);
        match (form.outcome_marker, expected.connector) {
            (Some(actual), Some(expected)) => check_range(source, actual, expected),
            (None, None) => {}
            _ => panic!("unexpected result marker for {}", row.id),
        }
        let result = Span {
            start_char: form.consequence.start_char,
            end_char: form.punctuation.end_char,
        };
        check_range(source, result, expected.consequence);
        assert_eq!(
            translate(source, None, &glossary).target_text,
            *source,
            "{}",
            row.id
        );
    }
}
