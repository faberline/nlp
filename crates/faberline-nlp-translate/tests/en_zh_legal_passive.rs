use faberline_nlp::{
    Span,
    doc::{Options, analyze_document_all_layers, model::Backend},
};
use faberline_nlp_translate::en_roles::{
    GroundedKind, RoleMode, RoleVoice, analyze_grounded_english,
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
    subject: Option<SourceSpan>,
    predicate: Option<SourceSpan>,
    agent: Option<SourceSpan>,
    time: Option<SourceSpan>,
    authority: Option<SourceSpan>,
    purpose: Option<SourceSpan>,
    #[serde(rename = "reference_zh_Hant")]
    reference: String,
}

#[derive(Deserialize)]
struct SourceSpan {
    start: usize,
    end: usize,
    text: String,
}

fn text_at(source: &str, span: Span) -> String {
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
    assert_eq!(text_at(source, actual), expected.text);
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
fn legal_passive_preserves_complete_event_and_authority() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/legal_passive_v1.json")).unwrap();
    assert_eq!(fixture.status, "independently_adopted");
    let glossary = TranslationGlossary::new();
    let options = Options {
        enrich_morphology: true,
        ..Options::default()
    };
    for case in fixture.cases {
        let source = &case.source_text;
        let document = analyze_document_all_layers(source, &options);
        let automatic = translate(source, None, &glossary, false);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary, false);
        assert_eq!(
            serde_json::to_value(&automatic).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{}",
            case.id
        );
        let proof = analyze_grounded_english(source, 0, &document);
        if case.role == "control" {
            assert!(proof.is_none(), "{}", case.id);
            assert_eq!(automatic.target_text, *source);
            continue;
        }
        assert_eq!(document.segmentation.sentences.len(), 1, "{}", case.id);
        let proof = proof.unwrap_or_else(|| panic!("{}: missing grounded roles", case.id));
        let matrix = proof.matrix;
        assert_span(source, matrix.subject, case.subject.unwrap());
        assert_eq!(matrix.affected, matrix.subject);
        assert_span(source, matrix.predicate, case.predicate.unwrap());
        assert_span(source, matrix.actor.unwrap(), case.agent.unwrap());
        assert_eq!(matrix.mode, RoleMode::Past);
        assert_eq!(matrix.voice, RoleVoice::Passive);
        assert_eq!(matrix.lemma, "establish");
        assert_eq!(text_at(source, matrix.action), "established");
        assert!(!matrix.negative);
        let expected = [
            (GroundedKind::Time, case.time),
            (GroundedKind::Authority, case.authority),
            (GroundedKind::Purpose, case.purpose),
        ];
        let expected: Vec<_> = expected
            .into_iter()
            .filter_map(|(kind, item)| Some((kind, item?)))
            .collect();
        assert_eq!(proof.adjuncts.len(), expected.len(), "{}", case.id);
        for (actual, (kind, span)) in proof.adjuncts.into_iter().zip(expected) {
            assert_eq!(actual.kind, kind);
            assert_span(source, actual.span, span);
        }
        assert_eq!(automatic.target_text, case.reference, "{}", case.id);
        assert_eq!(automatic.track, TranslationTrack::VariantRule);
        assert!(automatic.unknown.is_empty(), "{}", case.id);
    }
}

#[test]
fn legal_passive_conserves_exact_glossary_and_citation_entities_across_sentences() {
    let source = "Read the notice. The Thomas Jefferson Memorial Commission was established by Congress on June 26, 1934 through Pub. Res. 73-49, 48 Stat. 1243.";
    let term = |surface: &str, target: &str| GlossaryEntry {
        canonical: surface.into(),
        surfaces: vec![surface.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    let mut glossary = TranslationGlossary::new();
    glossary.actors.push(term("Congress", "指定機關"));
    glossary.objects.push(term(
        "The Thomas Jefferson Memorial Commission",
        "指定委員會",
    ));
    let automatic = translate(source, None, &glossary, true);
    let explicit = translate(source, Some(TargetVariant::EnUs), &glossary, true);
    assert_eq!(
        serde_json::to_value(&automatic).unwrap(),
        serde_json::to_value(&explicit).unwrap()
    );
    let sentence = &explicit.sentences[1];
    assert_eq!(sentence.track, TranslationTrack::VariantRule);
    assert_eq!(
        sentence.target_text.replace(' ', ""),
        "指定委員會由指定機關於1934年6月26日依第73-49號公共決議、法規彙編第48卷第1243頁設立。"
    );
    assert_eq!(explicit.glossary_hits.len(), 2);
    for hit in &explicit.glossary_hits {
        let (source_text, target_text) = match hit.kind {
            GlossaryKind::Actor => ("Congress", "指定機關"),
            GlossaryKind::Object => ("The Thomas Jefferson Memorial Commission", "指定委員會"),
            kind => panic!("unexpected glossary kind {kind:?}"),
        };
        assert_eq!(text_at(source, hit.source_span), source_text);
        assert_eq!(text_at(&explicit.target_text, hit.target_span), target_text);
    }
}
