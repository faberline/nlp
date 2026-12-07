use faberline_nlp::{
    Span,
    doc::{Options, analyze_document_all_layers, model::Backend},
};
use faberline_nlp_translate::en_roles::{GroundedKind, RoleVoice, analyze_grounded_english};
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
    subject: Option<AnnotatedSpan>,
    predicate: Option<AnnotatedSpan>,
    direct_object: Option<AnnotatedSpan>,
    #[serde(rename = "reference_zh_Hant")]
    reference: String,
}

#[derive(Deserialize)]
struct AnnotatedSpan {
    start: usize,
    end: usize,
    text: String,
}

fn surface(source: &str, span: Span) -> String {
    source
        .chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

fn assert_span(source: &str, span: Span, expected: AnnotatedSpan) {
    assert_eq!(
        (span.start_char, span.end_char),
        (expected.start, expected.end)
    );
    assert_eq!(surface(source, span), expected.text);
}

fn translate(
    source: &str,
    hint: Option<TargetVariant>,
    glossary: &TranslationGlossary,
    localize_entities: bool,
) -> TranslatedDocument {
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    options.source_hint = hint;
    options.localize_entities = localize_entities;
    analyze_and_translate(source, &options, glossary, None, Backend::Onnx).unwrap()
}

#[test]
fn adopted_roles_validate_written_spans_and_all_meaning() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/grounded_roles_v1.json")).unwrap();
    assert_eq!(fixture.status, "independently_adopted");
    let glossary = TranslationGlossary::new();
    let options = Options {
        enrich_morphology: true,
        ..Options::default()
    };
    for case in fixture.cases {
        let source = &case.source_text;
        let doc = analyze_document_all_layers(source, &options);
        let output = translate(source, None, &glossary, false);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary, false);
        assert_eq!(
            serde_json::to_value(&output).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{}",
            case.id
        );
        let roles = analyze_grounded_english(source, 0, &doc);
        if case.role == "control" {
            assert!(roles.is_none(), "{}", case.id);
            assert_eq!(output.target_text, *source, "{}", case.id);
            continue;
        }

        let roles = roles.unwrap_or_else(|| panic!("{}: missing roles", case.id));
        assert_span(source, roles.matrix.subject, case.subject.unwrap());
        assert_span(source, roles.matrix.predicate, case.predicate.unwrap());
        if let Some(object) = case.direct_object {
            assert_eq!(roles.matrix.voice, RoleVoice::Active);
            assert_eq!(roles.matrix.actor, Some(roles.matrix.subject));
            assert_span(source, roles.matrix.affected, object);
        } else {
            assert_eq!(roles.matrix.voice, RoleVoice::Passive);
            assert_eq!(roles.matrix.affected, roles.matrix.subject);
            assert_eq!(roles.matrix.actor, None);
        }
        let modifiers: Vec<_> = roles
            .adjuncts
            .iter()
            .map(|entry| (entry.kind, surface(source, entry.span)))
            .collect();
        use GroundedKind::*;
        let expected: &[(GroundedKind, &str)] = match case.id.as_str() {
            "RT-01" => &[
                (Order, "in sequential order"),
                (Basis, "based on signing date"),
            ],
            "RT-02" => &[(
                Authority,
                "under the authority of Title 13, United States Code (U.S.C.), Section 8",
            )],
            "RT-03" => &[
                (Time, "currently"),
                (Cause, "mostly due to problems with timeliness"),
            ],
            "RT-04" => &[(
                Details,
                "with specific information on the job opening, duties, pay and location",
            )],
            _ => panic!("{}", case.id),
        };
        assert_eq!(
            modifiers
                .iter()
                .map(|(kind, text)| (*kind, text.as_str()))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(roles.matrix.negative, case.id == "RT-03");
        if case.id == "RT-04" {
            let condition = roles.condition.unwrap();
            assert_eq!(
                surface(source, condition.subject),
                "a job opening (vacancy)"
            );
            assert_eq!(surface(source, condition.action), "occurs");
            assert_eq!(
                surface(source, condition.location),
                "the National Weather Service"
            );
        } else {
            assert!(roles.condition.is_none());
        }
        assert_eq!(output.target_text, case.reference, "{}", case.id);
        assert_eq!(output.track, TranslationTrack::VariantRule, "{}", case.id);
        assert!(output.unknown.is_empty(), "{}", case.id);
    }
}

#[test]
fn grounded_roles_compose_terms_and_keep_absolute_locks() {
    let glossary = TranslationGlossary::new();
    for (source, expected) in [
        (
            "The NWS does not provide e-mailed warnings.",
            "美國國家氣象局不提供電子郵件警報。",
        ),
        (
            "A vacancy announcement is published by the Census Bureau.",
            "人口普查局發布職缺公告。",
        ),
    ] {
        assert_eq!(
            translate(source, None, &glossary, false).target_text,
            expected
        );
    }

    let source = "Read the notice. Census Bureau conducts this survey under the authority of Title 13, United States Code (U.S.C.), Section 8.";
    let mut glossary = TranslationGlossary::new();
    let term = |surface: &str, target: &str| GlossaryEntry {
        canonical: surface.into(),
        surfaces: vec![surface.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    glossary.actors.push(term("Census Bureau", "指定機關"));
    glossary.objects.push(term("this survey", "指定調查"));
    let output = translate(source, Some(TargetVariant::EnUs), &glossary, true);
    assert_eq!(
        output.sentences[1].target_text,
        "指定機關依美國法典第 13 編第 8 條的授權執行指定調查。"
    );
    assert_eq!(output.glossary_hits.len(), 2);
    for hit in &output.glossary_hits {
        let expected = match hit.kind {
            GlossaryKind::Actor => ("Census Bureau", "指定機關"),
            GlossaryKind::Object => ("this survey", "指定調查"),
            kind => panic!("unexpected glossary role {kind:?}"),
        };
        assert_eq!(surface(source, hit.source_span), expected.0);
        assert_eq!(surface(&output.target_text, hit.target_span), expected.1);
    }
}
