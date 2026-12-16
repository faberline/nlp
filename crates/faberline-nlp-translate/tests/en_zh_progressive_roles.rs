use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{
    RoleAdjunctKind, RoleMode, RoleVoice, analyze_english_roles,
};
use faberline_nlp_translate::{
    GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslatedDocument,
    TranslationGlossary, TranslationTrack, analyze_and_translate,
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
    subject: AnnotatedSpan,
    finite_predicate: AnnotatedSpan,
    action: AnnotatedSpan,
    affected: AnnotatedSpan,
    tail: Option<AnnotatedSpan>,
    #[serde(rename = "reference_zh_Hant")]
    reference_zh_hant: String,
}

#[derive(Deserialize)]
struct AnnotatedSpan {
    start: usize,
    end: usize,
    text: String,
}

fn excerpt(text: &str, span: Span) -> String {
    text.chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

fn assert_span(id: &str, source: &str, expected: &AnnotatedSpan, actual: Span) {
    assert_eq!(
        (actual.start_char, actual.end_char),
        (expected.start, expected.end),
        "{id}"
    );
    assert_eq!(excerpt(source, actual), expected.text, "{id}");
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
fn public_progressives_preserve_the_subject_action_and_affected_phrase() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/progressive_roles_v1.json")).unwrap();
    assert_eq!(fixture.status, "independently_adopted");
    let glossary = TranslationGlossary::new();
    for case in fixture.cases {
        let id = &case.id;
        let source = &case.source_text;
        let output = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&output).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{id}"
        );
        let roles = analyze_english_roles(source);
        if case.role == "control" {
            assert_eq!(roles, None, "{id}");
            assert_eq!(output.target_text, *source, "{id}");
            continue;
        }
        let roles = roles.unwrap_or_else(|| panic!("{id}: subject and object were unresolved"));
        assert_eq!(roles.voice, RoleVoice::Active, "{id}");
        assert_eq!(roles.mode, RoleMode::PresentProgressive, "{id}");
        assert!(!roles.negative, "{id}");
        assert_span(id, source, &case.subject, roles.subject);
        assert_span(id, source, &case.finite_predicate, roles.predicate);
        assert_span(id, source, &case.action, roles.action);
        assert_span(id, source, &case.affected, roles.affected);
        if id == "PROG-01" {
            assert_eq!(roles.actor, None, "{id}");
        } else {
            assert_eq!(roles.actor, Some(roles.subject), "{id}");
        }
        if let Some(tail) = case.tail {
            assert_eq!(roles.adjuncts.len(), 1, "{id}");
            let adjunct = roles.adjuncts[0];
            assert_eq!(
                adjunct.kind,
                if id == "PROG-05" {
                    RoleAdjunctKind::Time
                } else {
                    RoleAdjunctKind::Context
                },
                "{id}"
            );
            assert_span(id, source, &tail, adjunct.span);
        } else {
            assert!(roles.adjuncts.is_empty(), "{id}");
        }
        if case.role == "role_only" {
            assert_eq!(output.target_text, *source, "{id}");
        } else {
            assert_eq!(case.role, "target", "{id}");
            assert_eq!(output.target_text, case.reference_zh_hant, "{id}");
            assert_eq!(output.track, TranslationTrack::VariantRule, "{id}");
            assert!(output.unknown.is_empty(), "{id}");
        }
    }
}

#[test]
fn progressive_keeps_whole_actor_and_object_glossary_hits() {
    let source = "The Census Bureau is collecting the data for NCES.";
    let term = |surface: &str, target: &str| GlossaryEntry {
        canonical: surface.into(),
        surfaces: vec![surface.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    let mut glossary = TranslationGlossary::new();
    glossary.actors.push(term("The Census Bureau", "指定機關"));
    glossary.objects.push(term("the data", "指定資料"));
    let output = translate(source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(output.target_text, "指定機關正在為 NCES 蒐集指定資料。");
    assert_eq!(output.glossary_hits.len(), 2);
    for hit in &output.glossary_hits {
        let (original, target) = match hit.kind {
            GlossaryKind::Actor => ("The Census Bureau", "指定機關"),
            GlossaryKind::Object => ("the data", "指定資料"),
            kind => panic!("unexpected role: {kind:?}"),
        };
        assert_eq!(excerpt(source, hit.source_span), original);
        assert_eq!(excerpt(&output.target_text, hit.target_span), target);
    }
}
