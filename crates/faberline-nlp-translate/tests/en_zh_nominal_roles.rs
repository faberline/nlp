use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{
    NominalModifierKind, NominalTimeScope, analyze_coordinated_event,
};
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
    role: Option<String>,
    source_text: String,
    #[serde(rename = "reference_zh_Hant", alias = "runtime_reference_zh_Hant")]
    reference: String,
    subject: Option<Range>,
    subject_members: Option<Vec<Range>>,
    predicate: Option<Range>,
    affected: Option<Range>,
    affected_head: Option<Range>,
}

#[derive(Deserialize)]
struct Range {
    start: usize,
    end: usize,
    text: String,
}

fn case(id: &str) -> Case {
    [
        include_str!("data/en_zh/compositional_nominals_v1.json"),
        include_str!("data/en_zh/broad_comparison_v1.json"),
    ]
    .iter()
    .flat_map(|fixture| serde_json::from_str::<Fixture>(fixture).unwrap().cases)
    .find(|case| case.id == id)
    .unwrap_or_else(|| panic!("missing adopted case {id}"))
}

fn surface(source: &str, span: Span) -> String {
    source
        .chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

fn assert_span(source: &str, actual: Span, expected: &Range) {
    assert_eq!(
        (actual.start_char, actual.end_char),
        (expected.start, expected.end)
    );
    assert_eq!(surface(source, actual), expected.text);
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
fn adopted_coordinated_events_preserve_full_meaning_and_existing_control() {
    let glossary = TranslationGlossary::new();
    for id in ["NOM-COMP-01", "NOM-COMP-02", "NOM-COMP-03", "NTSB-ROLE-01"] {
        let case = case(id);
        let source = &case.source_text;
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{id}"
        );
        let event =
            analyze_coordinated_event(source).unwrap_or_else(|| panic!("missing roles for {id}"));
        if let Some(expected) = case.subject.as_ref() {
            assert_span(source, event.subject.span, expected);
            let members = case.subject_members.as_ref().unwrap();
            assert_eq!(event.subject.members.len(), members.len());
            for (parsed, adopted) in event.subject.members.iter().zip(members) {
                assert_span(source, parsed.span, adopted);
            }
            assert_span(source, event.predicate, case.predicate.as_ref().unwrap());
            assert_span(source, event.affected, case.affected.as_ref().unwrap());
            assert_span(
                source,
                event.objects[0].members[0].head,
                case.affected_head.as_ref().unwrap(),
            );
        }
        if case.role.as_deref() == Some("control") {
            assert_eq!(&auto.target_text, source);
            assert_eq!(event.objects[0].members.len(), 2);
        } else {
            assert_eq!(auto.target_text, case.reference, "{id}");
            assert_eq!(auto.track, TranslationTrack::VariantRule);
            assert!(auto.unknown.is_empty());
        }
    }
}

#[test]
fn count_and_verified_subset_keep_their_own_group_scope() {
    let source = case("NOM-COMP-01").source_text;
    let event = analyze_coordinated_event(&source).unwrap();
    let [first, second] = event.objects.as_slice() else {
        panic!("expected two counted groups");
    };
    assert_eq!(first.quantity.as_ref().unwrap().value, 12);
    assert_eq!(first.verified_subset.as_ref().unwrap().value, 10);
    assert_eq!(
        surface(&source, first.verified_subset.as_ref().unwrap().span),
        "10 of which verified"
    );
    assert_eq!(second.quantity.as_ref().unwrap().value, 24);
    assert_eq!(second.members.len(), 2);
    assert_eq!(
        second
            .members
            .iter()
            .map(|p| surface(&source, p.head))
            .collect::<Vec<_>>(),
        ["NOWs", "SPSs"]
    );
    assert!(second.verified_subset.is_none());
    assert_eq!(event.table.unwrap().value, 2);
    assert_eq!(event.time_scope, Some(NominalTimeScope::MatrixEvent));
    let invalid_subset = source.replace("10 of which verified", "13 of which verified");
    assert!(analyze_coordinated_event(&invalid_subset).is_none());
}

#[test]
fn local_time_attaches_to_loss_or_purpose_instead_of_main_predicate() {
    let planting = case("NOM-COMP-02");
    let event = analyze_coordinated_event(&planting.source_text).unwrap();
    let [stabilize, hold] = event.purpose.as_slice() else {
        panic!("expected two purpose actions");
    };
    assert!(stabilize.time.is_none());
    assert!(event.time.is_none());
    assert_eq!(
        surface(&planting.source_text, hold.time.unwrap()),
        "during extreme weather"
    );
    let [quantity] = event.objects[0].members[0].modifiers.as_slice() else {
        panic!("missing nominal quantifier");
    };
    assert_eq!(quantity.kind, NominalModifierKind::Quantifier);
    assert_eq!(
        surface(&planting.source_text, quantity.span),
        "large numbers of"
    );

    let flight = case("NTSB-ROLE-01");
    let event = analyze_coordinated_event(&flight.source_text).unwrap();
    assert_eq!(event.time_scope, Some(NominalTimeScope::ReportedEvent));
    assert_eq!(
        surface(&flight.source_text, event.distributive.unwrap()),
        "both"
    );
    assert_eq!(
        surface(&flight.source_text, event.objects[0].members[0].head),
        "loss"
    );
    assert_eq!(
        event.objects[0].members[0].modifiers.last().unwrap().kind,
        NominalModifierKind::Of
    );
}

#[test]
fn a_protected_subject_member_keeps_existing_glossary_fallback() {
    let case = case("NOM-COMP-02");
    let mut glossary = TranslationGlossary::new();
    glossary.actors.push(GlossaryEntry {
        canonical: "Rangers".to_owned(),
        surfaces: vec!["Rangers".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定巡護員".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let translated = translate(&case.source_text, None, &glossary);
    assert_ne!(translated.track, TranslationTrack::VariantRule);
    assert_eq!(translated.glossary_hits.len(), 1);
    assert_eq!(
        surface(
            &translated.target_text,
            translated.glossary_hits[0].target_span
        ),
        "指定巡護員"
    );
}
