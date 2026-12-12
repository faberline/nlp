use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{RoleAdjunctKind, analyze_shared_subject};
use faberline_nlp_translate::{
    TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    status: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    role: String,
    source_text: String,
    subject: SourceSpan,
    first_predicate: Option<SourceSpan>,
    #[serde(alias = "predicate")]
    second_predicate: Option<SourceSpan>,
    agent: Option<SourceSpan>,
    time: Option<SourceSpan>,
    #[serde(rename = "reference_zh_Hant")]
    reference: String,
}

#[derive(Deserialize)]
struct SourceSpan {
    start: usize,
    end: usize,
    text: String,
}

fn text(source: &str, span: Span) -> &str {
    // These public English source cases contain only ASCII.
    &source[span.start_char..span.end_char]
}

fn assert_span(source: &str, actual: Span, expected: SourceSpan) {
    assert_eq!(
        (actual.start_char, actual.end_char),
        (expected.start, expected.end)
    );
    assert_eq!(text(source, actual), expected.text);
}

#[test]
fn public_shared_subject_roles_and_translations() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/shared_subject_v1.json")).unwrap();
    assert_eq!(fixture.status, "independently_adopted");
    let glossary = TranslationGlossary::new();
    for case in fixture.cases {
        let source = &case.source_text;
        let translate = |hint| {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap()
        };
        let auto = translate(None);
        let explicit = translate(Some(TargetVariant::EnUs));
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{}",
            case.id
        );
        let roles = analyze_shared_subject(source);
        if case.role == "control" {
            assert!(roles.is_none(), "{}", case.id);
            assert_eq!(auto.target_text, *source);
            continue;
        }
        let roles = roles.unwrap_or_else(|| panic!("{}: missing shared subject", case.id));
        assert_span(source, roles.subject, case.subject);
        if let Some(expected) = case.first_predicate {
            assert_span(source, roles.first_predicate, expected);
        }
        assert_span(source, roles.passive, case.second_predicate.unwrap());
        assert_span(source, roles.actor.unwrap(), case.agent.unwrap());
        if case.role == "role_only" {
            assert_eq!(auto.target_text, *source);
            continue;
        }
        assert_eq!(auto.target_text, case.reference, "{}", case.id);
        assert!(!roles.copula_negative && !roles.passive_negative);
        if let Some(expected) = case.time {
            assert_span(source, roles.frequency.unwrap(), expected);
            assert_eq!(text(source, roles.emphasis.unwrap()), "primarily");
            assert_eq!(text(source, roles.contrast.unwrap()), "an income survey");
            assert_eq!(
                text(source, roles.beneficiary.unwrap()),
                "the Bureau of Labor Statistics"
            );
            assert_eq!(
                roles
                    .methods
                    .iter()
                    .map(|span| text(source, *span))
                    .collect::<Vec<_>>(),
                [
                    "Computer-Assisted Telephone Interviewing (CATI)",
                    "Computer-Assisted Personal Interviewing (CAPI)"
                ],
            );
        }
    }
}

#[test]
fn separate_written_subjects_and_misplaced_aliases_fail_closed() {
    for source in [
        "This is a form, and the form is managed by the Census Bureau.",
        "This is a form called the American (ACS) Community Survey, and is conducted by the Census Bureau.",
        "This (ABC) is a form, and is conducted by the Census Bureau.",
    ] {
        assert!(analyze_shared_subject(source).is_none(), "{source}");
    }
}

#[test]
fn local_negation_and_non_agent_by_phrases_keep_their_scope() {
    let first =
        analyze_shared_subject("This is not a form, and is managed by the Census Bureau.").unwrap();
    assert!(first.copula_negative && !first.passive_negative);
    let second =
        analyze_shared_subject("This is a form, and is not managed by the Census Bureau.").unwrap();
    assert!(!second.copula_negative && second.passive_negative);
    let deadline = analyze_shared_subject("This is a form, and is issued by Friday.").unwrap();
    assert!(deadline.actor.is_none());
    assert_eq!(
        deadline.by_modifier.unwrap().kind,
        RoleAdjunctKind::Deadline
    );
}
