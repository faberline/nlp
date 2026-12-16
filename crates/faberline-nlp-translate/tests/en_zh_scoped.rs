use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{
    ScopeAttachment, ScopedAdjunctKind, ScopedClause, ScopedLink, ScopedLinkKind, ScopedVoice,
    analyze_english_scope,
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
    source_text: String,
    #[serde(rename = "reference_zh_Hant", alias = "runtime_reference_zh_Hant")]
    reference: String,
    reporter: Option<SourceSpan>,
    reported_event: Option<SourceSpan>,
    cause: Option<SourceSpan>,
}

#[derive(Deserialize)]
struct SourceSpan {
    start: usize,
    end: usize,
    text: String,
}

fn case(wanted: &str) -> Case {
    [
        include_str!("data/en_zh/event_scope_v1.json"),
        include_str!("data/en_zh/event_scope_supplement_v1.json"),
        include_str!("data/en_zh/broad_comparison_v1.json"),
    ]
    .iter()
    .flat_map(|fixture| serde_json::from_str::<Fixture>(fixture).unwrap().cases)
    .find(|case| case.id == wanted)
    .unwrap_or_else(|| panic!("missing adopted case {wanted}"))
}

fn surface(source: &str, span: Span) -> String {
    source
        .chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

fn assert_span(source: &str, actual: Span, expected: SourceSpan) {
    assert_eq!(
        (actual.start_char, actual.end_char),
        (expected.start, expected.end)
    );
    assert_eq!(surface(source, actual), expected.text);
}

fn link(node: &ScopedClause, kind: ScopedLinkKind) -> &ScopedLink {
    let mut matches = node.links.iter().filter(|link| link.kind == kind);
    let found = matches.next().expect("missing locally scoped link");
    assert!(matches.next().is_none());
    found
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
fn renders_the_three_adopted_meanings_in_both_source_modes() {
    let glossary = TranslationGlossary::new();
    for id in ["NTSB-ROLE-02", "NTSB-CAUSE-01", "SCOPE-DEV-01"] {
        let case = case(id);
        let source = &case.source_text;
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{id}"
        );
        assert_eq!(auto.target_text, case.reference, "{id}");
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        assert!(auto.unknown.is_empty(), "{id}");
    }
}

#[test]
fn scopes_a_negated_check_and_its_reason_inside_the_report() {
    let case = case("SCOPE-DEV-01");
    let source = &case.source_text;
    let root = analyze_english_scope(source).unwrap();
    assert_eq!(root.lemma, "report");
    assert_span(source, root.actor.unwrap(), case.reporter.unwrap());
    let report = link(&root, ScopedLinkKind::Report);
    assert_eq!(surface(source, report.connector.unwrap()), "that");
    let check = &report.clause;
    assert_eq!(check.lemma, "check");
    assert!(check.negative);
    let event = case.reported_event.unwrap();
    let reason = case.cause.unwrap();
    assert_eq!(
        surface(
            source,
            Span {
                start_char: check.subject.start_char,
                end_char: event.end
            }
        ),
        event.text
    );
    let cause = link(check, ScopedLinkKind::Reason);
    assert_eq!(cause.attachment, ScopeAttachment::Proven);
    assert_eq!(
        surface(
            source,
            Span {
                start_char: cause.connector.unwrap().start_char,
                end_char: cause.clause.span.end_char
            }
        ),
        reason.text
    );
    assert_eq!(
        check
            .adjuncts
            .iter()
            .map(|item| surface(source, item.span))
            .collect::<Vec<_>>(),
        [
            "during the accident flight the following day",
            "before takeoff",
        ]
    );
    let belief = link(&cause.clause, ScopedLinkKind::Thought);
    assert!(belief.connector.is_none());
    assert_eq!(belief.clause.voice, ScopedVoice::Property);
    assert_eq!(
        surface(source, belief.clause.adjuncts[0].span),
        "after his flight the previous day"
    );
    assert_eq!(
        surface(source, belief.clause.alternative.as_ref().unwrap().context),
        "after testing the autopilot on the ground after the flight"
    );
}

#[test]
fn a_believed_property_and_an_ambiguous_reason_stay_nested() {
    let thought = case("NTSB-ROLE-02");
    let root = analyze_english_scope(&thought.source_text).unwrap();
    assert_eq!(root.lemma, "abort");
    let cause = link(&root, ScopedLinkKind::Reason);
    assert_eq!(cause.clause.lemma, "think");
    let open = &link(&cause.clause, ScopedLinkKind::Thought).clause;
    assert_eq!(open.voice, ScopedVoice::Property);
    assert_eq!(
        surface(&thought.source_text, open.subject),
        "the passenger’s door"
    );
    assert!(open.actor.is_none());

    let selection = case("NTSB-CAUSE-01");
    let root = analyze_english_scope(&selection.source_text).unwrap();
    let reported = &link(&root, ScopedLinkKind::Report).clause;
    let reason = &link(reported, ScopedLinkKind::Reason).clause;
    assert!(!reason.negative);
    assert_eq!(
        surface(&selection.source_text, reason.subject_negation.unwrap()),
        "no"
    );
    assert_eq!(
        surface(&selection.source_text, reason.subject),
        "no airport"
    );

    let court = case("SCOPE-CAAF-01");
    let root = analyze_english_scope(&court.source_text).unwrap();
    let knowledge = &link(&root, ScopedLinkKind::Report).clause;
    assert!(knowledge.negative);
    assert_eq!(
        link(knowledge, ScopedLinkKind::Question).clause.lemma,
        "lie"
    );
    let reason = link(knowledge, ScopedLinkKind::Reason);
    assert_eq!(reason.attachment, ScopeAttachment::Ambiguous);
    assert!(reason.clause.negative);
    let authorization = &link(&reason.clause, ScopedLinkKind::Question).clause;
    assert_eq!(authorization.voice, ScopedVoice::Passive);
    assert_eq!(
        authorization.adjuncts[0].kind,
        ScopedAdjunctKind::Complement
    );
    assert_eq!(authorization.lemma, "authorize");
    assert!(authorization.actor.is_none());
    for case in [court, case("SCOPE-DEV-02")] {
        let result = translate(&case.source_text, None, &TranslationGlossary::new());
        assert_eq!(result.target_text, case.source_text);
    }
}

#[test]
fn a_protected_phrase_keeps_existing_fallback() {
    let source = case("NTSB-ROLE-02").source_text;
    let mut glossary = TranslationGlossary::new();
    glossary.actors.push(GlossaryEntry {
        canonical: "The pilot".to_owned(),
        surfaces: vec!["The pilot".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定飛行員".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let output = translate(&source, None, &glossary);
    assert_ne!(output.track, TranslationTrack::VariantRule);
    assert_eq!(output.glossary_hits.len(), 1);
    assert_eq!(
        surface(&output.target_text, output.glossary_hits[0].target_span),
        "指定飛行員"
    );
}
