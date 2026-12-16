use faberline_nlp::{
    Span,
    doc::{Options, analyze_document_all_layers, model::Backend},
};
use faberline_nlp_translate::en_roles::{RoleMode, analyze_english_transfer};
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
    source_text: String,
    actor: Option<SourceSpan>,
    predicate: SourceSpan,
    affected: SourceSpan,
    recipient: Option<SourceSpan>,
    condition: Option<SourceSpan>,
    #[serde(rename = "reference_zh_Hant")]
    reference: String,
}

#[derive(Deserialize)]
struct SourceSpan {
    start: usize,
    end: usize,
    text: String,
}

fn cases() -> Vec<Case> {
    [
        include_str!("data/en_zh/event_attachments_v1.json"),
        include_str!("data/en_zh/double_objects_v1.json"),
    ]
    .into_iter()
    .flat_map(|data| {
        let fixture: Fixture = serde_json::from_str(data).unwrap();
        assert_eq!(fixture.status, "independently_adopted");
        fixture.cases
    })
    .collect()
}

fn surface(source: &str, span: Span) -> &str {
    let offsets: Vec<_> = source
        .char_indices()
        .map(|(offset, _)| offset)
        .chain([source.len()])
        .collect();
    &source[offsets[span.start_char]..offsets[span.end_char]]
}

fn assert_span(source: &str, actual: Span, expected: SourceSpan) {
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
fn distinguishes_a_recipient_from_the_complete_theme() {
    for case in cases() {
        let source = &case.source_text;
        let document = analyze_document_all_layers(
            source,
            &Options {
                enrich_morphology: true,
                ..Options::default()
            },
        );
        let span = document.segmentation.sentences[0].span;
        let roles = analyze_english_transfer(source, span, &document.relations);
        let auto = translate(source, None, &TranslationGlossary::new());
        let en = translate(
            source,
            Some(TargetVariant::EnUs),
            &TranslationGlossary::new(),
        );
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&en).unwrap(),
            "{}",
            case.id
        );
        if !matches!(case.id.as_str(), "EVENT-ATT-01" | "DO-SUP-01") {
            // Other attachment structures and controls keep the previous behavior.
            assert_eq!(auto.target_text, *source);
            assert!(roles.is_none(), "{}", case.id);
            continue;
        }
        let roles = roles.unwrap_or_else(|| panic!("missing transfer roles for {}", case.id));
        assert_span(source, roles.subject, case.actor.unwrap());
        assert_span(source, roles.predicate, case.predicate);
        assert_span(source, roles.affected, case.affected);
        assert_span(source, roles.recipient, case.recipient.unwrap());
        assert_eq!(roles.mode, RoleMode::Will);
        assert!(!roles.negative);
        assert!(auto.unknown.is_empty());
        assert_eq!(auto.track, TranslationTrack::VariantRule);
        if let Some(condition) = case.condition {
            assert!(analyze_english_transfer(source, span, &[]).is_none());
            let evidence = roles.condition.unwrap();
            assert_span(source, evidence.span, condition);
            assert!(evidence.inability);
            assert_eq!(surface(source, evidence.affected), "the survey");
            assert_eq!(surface(source, evidence.manner.unwrap()), "online");
            assert_eq!(surface(source, roles.time.unwrap()), "in a few weeks");
            assert_eq!(auto.target_text, case.reference);
        } else {
            assert!(roles.condition.is_none());
            assert!(roles.time.is_none());
            let relative = roles.relative.unwrap();
            assert_eq!(
                surface(source, roles.object),
                "Vaccine Information Statements"
            );
            assert_eq!(surface(source, relative.related), "the vaccines");
            assert_eq!(surface(source, relative.subject), "your child");
            assert_eq!(surface(source, relative.predicate), "will be getting");
            assert_eq!(surface(source, relative.time.unwrap()), "that day");
            assert_eq!(
                auto.target_text,
                "孩子的醫師會給你疫苗資訊說明書，內容說明孩子當天將接種的疫苗。"
            );
        }
    }
}

#[test]
fn a_complete_theme_lock_preserves_the_rest_of_the_transfer() {
    let case = cases()
        .into_iter()
        .find(|case| case.id == "EVENT-ATT-01")
        .unwrap();
    let source = format!("Read the notice. {}", case.source_text);
    let mut glossary = TranslationGlossary::new();
    let entry = |source: &str, target: &str| GlossaryEntry {
        canonical: source.into(),
        surfaces: vec![source.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    glossary.actors.push(entry("we", "指定單位"));
    glossary
        .objects
        .push(entry("a paper questionnaire", "指定紙本問卷"));
    let output = translate(&source, None, &glossary);
    assert_eq!(
        output.sentences[1].target_text,
        "如果你無法在線上完成調查，指定單位將在幾週後寄給你指定紙本問卷。"
    );
    assert_eq!(output.glossary_hits.len(), 2);
    for hit in output.glossary_hits {
        let expected = match hit.kind {
            GlossaryKind::Actor => ("we", "指定單位"),
            GlossaryKind::Object => ("a paper questionnaire", "指定紙本問卷"),
            kind => panic!("unexpected glossary role {kind:?}"),
        };
        assert_eq!(surface(&source, hit.source_span), expected.0);
        assert_eq!(surface(&output.target_text, hit.target_span), expected.1);
    }
    glossary.actors.clear();
    glossary.objects[0] = entry("questionnaire", "指定問卷");
    let output = translate(&source, None, &glossary);
    assert_ne!(output.sentences[1].track, TranslationTrack::VariantRule);
}

#[test]
fn a_possessive_or_a_prepositional_phrase_does_not_supply_a_second_object() {
    let cases = [
        "We will send her application.",
        "We will give you a paper questionnaire and the doctor will file it.",
        "We will show the report to the doctor.",
    ];
    for source in cases {
        let span = Span {
            start_char: 0,
            end_char: source.len(),
        };
        assert!(
            analyze_english_transfer(source, span, &[]).is_none(),
            "{source}"
        );
    }
}
