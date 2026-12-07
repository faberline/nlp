use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{
    EmbeddedClause, EmbeddedMode, EmbeddedVoice, RoleAdjunctKind, RoleMode, RoleVoice,
    analyze_english_complement,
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
    subject: Option<AnnotatedSpan>,
    finite_predicate: Option<AnnotatedSpan>,
    affected: Option<AnnotatedSpan>,
    #[serde(rename = "reference_zh_Hant")]
    reference: String,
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

fn assert_span(source: &str, actual: Span, expected: AnnotatedSpan) {
    assert_eq!(
        (actual.start_char, actual.end_char),
        (expected.start, expected.end)
    );
    assert_eq!(excerpt(source, actual), expected.text);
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

fn assert_embedded(
    source: &str,
    clause: &EmbeddedClause,
    subject: &str,
    predicate: &str,
    argument: Option<&str>,
    mode: EmbeddedMode,
    voice: EmbeddedVoice,
) {
    assert_eq!(excerpt(source, clause.subject), subject);
    assert_eq!(excerpt(source, clause.predicate), predicate);
    assert_eq!(
        clause.argument.map(|span| excerpt(source, span)).as_deref(),
        argument
    );
    assert_eq!(clause.mode, mode);
    assert_eq!(clause.voice, voice);
    assert!(!clause.negative);
}

#[test]
fn public_complements_keep_separate_predicates_roles_and_modality() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/complement_roles_v1.json")).unwrap();
    assert_eq!(fixture.status, "independently_adopted");
    let glossary = TranslationGlossary::new();
    for case in fixture.cases {
        let source = &case.source_text;
        let output = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&output).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{}",
            case.id
        );
        let proof = analyze_english_complement(source);
        if case.role == "control" {
            assert!(proof.is_none(), "{}", case.id);
            assert_eq!(output.target_text, *source, "{}", case.id);
            continue;
        }
        let (outer, nested) = proof.unwrap_or_else(|| panic!("{}: missing roles", case.id));
        assert_eq!(outer.mode, RoleMode::PresentProgressive);
        assert_eq!(outer.voice, RoleVoice::Active);
        assert_eq!(outer.actor, Some(outer.subject));
        assert_eq!(excerpt(source, outer.action), "studying");
        assert_span(source, outer.subject, case.subject.unwrap());
        assert_span(source, outer.predicate, case.finite_predicate.unwrap());
        assert_span(source, outer.affected, case.affected.unwrap());

        match (case.id.as_str(), nested.clauses.as_slice()) {
            ("PROG-C01", [relative]) => {
                assert_eq!(excerpt(source, nested.head.unwrap()), "new kinds of homes");
                assert_embedded(
                    source,
                    relative,
                    "astronauts",
                    "could live",
                    None,
                    EmbeddedMode::Could,
                    EmbeddedVoice::Active,
                );
                assert_eq!(relative.actor, Some(relative.subject));
                assert_eq!(excerpt(source, relative.action), "live");
                assert_eq!(excerpt(source, relative.adjuncts[0].span), "in space");
                assert_eq!(
                    excerpt(source, relative.span),
                    "where astronauts could live in space"
                );
                assert_eq!(output.target_text, case.reference);
            }
            ("PROG-C02", [how]) => {
                assert!(nested.head.is_none());
                assert_embedded(
                    source,
                    how,
                    "people in space",
                    "could grow",
                    Some("plants"),
                    EmbeddedMode::Could,
                    EmbeddedVoice::Active,
                );
                assert_eq!(how.actor, Some(how.subject));
                assert_eq!(excerpt(source, how.action), "grow");
                assert_eq!(excerpt(source, how.adjuncts[0].span), "for food");
                assert_eq!(how.span, outer.affected);
                assert_eq!(
                    output.target_text,
                    "科學家正在研究太空中的人能如何種植植物作為食物。"
                );
            }
            ("COMP-02", [first, second]) => {
                assert!(nested.head.is_none());
                assert_embedded(
                    source,
                    first,
                    "nanoparticles",
                    "may be toxic",
                    Some("toxic"),
                    EmbeddedMode::May,
                    EmbeddedVoice::Property,
                );
                assert_embedded(
                    source,
                    second,
                    "exposures",
                    "can be controlled",
                    Some("exposures"),
                    EmbeddedMode::Can,
                    EmbeddedVoice::Passive,
                );
                assert_eq!(first.actor, None);
                assert_eq!(second.actor, None);
                assert_eq!(excerpt(source, second.action), "controlled");
                assert_eq!(excerpt(source, second.adjuncts[0].span), "to safe levels");
                assert_eq!(
                    excerpt(source, first.span),
                    "how nanoparticles may be toxic"
                );
                assert_eq!(
                    excerpt(source, second.span),
                    "how exposures can be controlled to safe levels"
                );
                assert_eq!(outer.adjuncts[0].kind, RoleAdjunctKind::Purpose);
                assert_eq!(
                    excerpt(source, outer.adjuncts[0].span),
                    "To protect worker health"
                );
                assert_eq!(output.target_text, case.reference);
            }
            _ => panic!("unexpected complement count: {}", case.id),
        }
        assert_eq!(output.track, TranslationTrack::VariantRule);
        assert!(output.unknown.is_empty(), "{}", case.id);
    }
}

#[test]
fn exact_outer_locks_can_supply_untranslated_terms() {
    let object = "how the staff could grow plants for food";
    let source = format!("The agency is studying {object}.");
    let term = |surface: &str, target: &str| GlossaryEntry {
        canonical: surface.into(),
        surfaces: vec![surface.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    let mut glossary = TranslationGlossary::new();
    glossary.actors.push(term("The agency", "指定機關"));
    glossary.objects.push(term(object, "指定事項"));
    let output = translate(&source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(output.target_text, "指定機關正在研究指定事項。");
    assert_eq!(output.glossary_hits.len(), 2);
    for hit in &output.glossary_hits {
        let (original, target) = match hit.kind {
            GlossaryKind::Actor => ("The agency", "指定機關"),
            GlossaryKind::Object => (object, "指定事項"),
            kind => panic!("unexpected glossary role: {kind:?}"),
        };
        assert_eq!(excerpt(&source, hit.source_span), original);
        assert_eq!(excerpt(&output.target_text, hit.target_span), target);
    }

    glossary.objects[0] = term("plants", "指定植物");
    let partial = translate(&source, Some(TargetVariant::EnUs), &glossary);
    assert_ne!(partial.track, TranslationTrack::VariantRule);
}

#[test]
fn one_verified_complement_cannot_hide_an_unresolved_neighbor() {
    for source in [
        "The agency studied how the staff could grow plants and how the board.",
        "The agency is studying where astronauts could live in space.",
        "The agency is studying how the staff could grow plants, and the board agreed.",
        "The agency is studying the reasons where astronauts could live in space.",
    ] {
        assert!(analyze_english_complement(source).is_none(), "{source}");
    }
}
