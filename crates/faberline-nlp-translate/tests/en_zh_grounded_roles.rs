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

#[test]
fn a_proved_nominal_keeps_its_full_source_range_and_written_modifiers() {
    use faberline_nlp_translate::en_roles::{NominalModifierKind, analyze_english_nominal};
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/grounded_roles_v1.json")).unwrap();
    assert_eq!(fixture.status, "independently_adopted");
    for case in fixture.cases {
        let checks = match case.id.as_str() {
            "RT-01" => ("numbers", NominalModifierKind::Descriptor, "public law"),
            "RT-02" => ("survey", NominalModifierKind::Determiner, "this"),
            "RT-03" => ("warnings", NominalModifierKind::Descriptor, "e-mailed"),
            "RT-04" => ("announcement", NominalModifierKind::Determiner, "a"),
            _ => continue,
        };
        let annotated = case.direct_object.or(case.subject).unwrap();
        let span = Span {
            start_char: annotated.start,
            end_char: annotated.end,
        };
        let proof = analyze_english_nominal(&case.source_text, span).unwrap();
        assert_eq!(proof.span, span);
        let [member] = proof.members.as_slice() else {
            panic!("expected one affected phrase");
        };
        assert_eq!(surface(&case.source_text, member.head), checks.0);
        assert_eq!(member.modifiers[0].kind, checks.1);
        assert_eq!(
            surface(&case.source_text, member.modifiers[0].span),
            checks.2
        );
        let split_head = Span {
            start_char: member.head.start_char,
            end_char: member.head.end_char - 1,
        };
        assert!(analyze_english_nominal(&case.source_text, split_head).is_none());
    }
}

#[test]
fn adopted_transfers_keep_the_written_actor_examples_and_destination() {
    use faberline_nlp_translate::en_roles::{analyze_entry_examples, analyze_passive_destination};
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/shared_realization_v1.json")).unwrap();
    assert_eq!(fixture["status"], "independently_adopted");
    let glossary = TranslationGlossary::new();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let source = case["source_text"].as_str().unwrap();
        let annotated = &case["source_spans"];
        let span = |key: &str| Span {
            start_char: annotated[key]["start"].as_u64().unwrap() as usize,
            end_char: annotated[key]["end"].as_u64().unwrap() as usize,
        };
        match id {
            "SHARED-REALIZATION-01" => {
                let proof = analyze_entry_examples(source).expect("written entry roles");
                assert_eq!(proof.actor, span("part_1"));
                assert_eq!(proof.predicate, span("part_2"));
                assert_eq!(proof.affected, span("part_3"));
                assert_eq!(proof.examples, span("part_4"));
                assert_eq!(proof.direction, span("part_5"));
                assert_eq!(surface(source, proof.example_members[0]), "job entries");
                assert_eq!(
                    surface(source, proof.example_members[1]),
                    "full text vacancy announcements"
                );
                assert_eq!(surface(source, proof.destination), "USAJOBS");
                assert!(
                    analyze_entry_examples(&source.replace("including", "excluding")).is_none()
                );
            }
            "SHARED-REALIZATION-02" => {
                let proof = analyze_passive_destination(source).expect("written transport roles");
                assert_eq!(proof.actor, None);
                assert_eq!(proof.affected, span("part_1"));
                assert_eq!(proof.predicate, span("part_2"));
                assert_eq!(proof.destination.start_char, span("part_3").start_char + 3);
                assert_eq!(proof.near.end_char, span("part_3").end_char);
                assert_eq!(proof.after, span("part_4"));
                assert!(
                    analyze_passive_destination(
                        &source.replace("were transported", "were transported by a technician")
                    )
                    .is_none()
                );
            }
            _ => panic!("unexpected adopted input {id}"),
        }
        let auto = translate(source, None, &glossary, false);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary, false);
        assert_eq!(auto, explicit, "{id}");
        assert_eq!(auto.track, TranslationTrack::VariantRule, "{id}");
        assert!(auto.unknown.is_empty(), "{id}");
        assert_eq!(
            auto.target_text,
            case["reference_zh_Hant"].as_str().unwrap(),
            "{id}"
        );
    }
}

#[test]
fn vehicle_means_remains_distinct_from_a_written_actor() {
    use faberline_nlp_translate::en_roles::analyze_transport_by;
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/transport_by_v1.json")).unwrap();
    assert_eq!(fixture["status"], "independently_adopted");
    let glossary = TranslationGlossary::new();
    for case in fixture["cases"].as_array().unwrap() {
        let source = case["source_text"].as_str().unwrap();
        let id = case["id"].as_str().unwrap();
        let auto = translate(source, None, &glossary, false);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary, false);
        assert_eq!(auto, explicit, "{id}");
        if case["role"] == "control" {
            assert!(analyze_transport_by(source).is_none(), "{id}");
            assert_eq!(auto.target_text, source, "{id}");
            continue;
        }
        let proof = analyze_transport_by(source).unwrap();
        assert_eq!(proof.actor, None);
        let span = |key: &str| Span {
            start_char: case["source_spans"][key]["start"].as_u64().unwrap() as usize,
            end_char: case["source_spans"][key]["end"].as_u64().unwrap() as usize,
        };
        assert_eq!(proof.affected, span("part_1"));
        assert_eq!(proof.predicate, span("part_2"));
        assert_eq!(proof.means, span("part_3"));
        assert_eq!(proof.destination, span("part_4"));
        assert_eq!(surface(source, proof.owner), "WSDOT’s");
        assert_eq!(surface(source, proof.locality), "Tumwater");
        assert_eq!(surface(source, proof.region), "Washington");
        assert_eq!(auto.track, TranslationTrack::VariantRule, "{id}");
        assert!(auto.unknown.is_empty(), "{id}");
        for phrase in [
            "所有樣本",
            "以卡車",
            "華盛頓州坦姆沃特",
            "WSDOT 州立材料實驗室",
        ] {
            assert!(auto.target_text.contains(phrase), "{id} {phrase}");
        }
    }
}
