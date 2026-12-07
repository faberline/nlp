use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::{
    EnglishClauseMode, GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions,
    TranslatedDocument, TranslationGlossary, TranslationTrack, analyze_and_translate,
    analyze_english_clause,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    role: String,
    source_text: String,
    annotation: Annotation,
}

#[derive(Deserialize)]
struct Annotation {
    subject: Option<String>,
    action: String,
    object: Option<String>,
    form: String,
}

fn slice(text: &str, span: Span) -> String {
    text.chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

fn translate(
    text: &str,
    source_hint: Option<TargetVariant>,
    glossary: &TranslationGlossary,
) -> TranslatedDocument {
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    options.source_hint = source_hint;
    analyze_and_translate(text, &options, glossary, None, Backend::Onnx).unwrap()
}

#[test]
fn adopted_public_roles_and_controls() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/complete_clause_v1.json")).unwrap();
    let glossary = TranslationGlossary::new();
    for case in fixture.cases {
        let text = &case.source_text;
        let label = &case.id;
        let automatic = translate(text, None, &glossary);
        let explicit = translate(text, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&automatic).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{label}"
        );

        let evidence = analyze_english_clause(text);
        if case.role == "control" {
            assert!(evidence.is_none(), "{label}");
            assert_eq!(automatic.track, TranslationTrack::Passthrough, "{label}");
            assert_eq!(automatic.target_text, *text, "{label}");
            continue;
        }
        let evidence =
            evidence.unwrap_or_else(|| panic!("{label}: missing complete role evidence"));
        let annotation = case.annotation;
        assert_eq!(
            evidence.subject.map(|span| slice(text, span)),
            annotation.subject,
            "{label}"
        );
        assert_eq!(slice(text, evidence.action), annotation.action, "{label}");
        assert_eq!(
            Some(slice(text, evidence.direct_object)),
            annotation.object,
            "{label}"
        );
        let form = match annotation.form.as_str() {
            "imperative" | "imperative negative" => EnglishClauseMode::Imperative,
            "modal" if text.contains(" must ") => EnglishClauseMode::Obligation,
            "modal" => EnglishClauseMode::Ability,
            "modal future" => EnglishClauseMode::Future,
            "present" => EnglishClauseMode::Present,
            other => panic!("{label}: unrecognized form {other}"),
        };
        assert_eq!(evidence.mode, form, "{label}");
        assert_eq!(
            evidence.negated,
            annotation.form == "imperative negative",
            "{label}"
        );
        assert_eq!(automatic.track, TranslationTrack::VariantRule, "{label}");
        assert_ne!(automatic.target_text, *text, "{label}");
        assert!(automatic.unknown.is_empty(), "{label}");
    }
}

#[test]
fn whole_role_glossaries_use_document_offsets() {
    let text = "We will provide blank paper and pencils. The Census Bureau maintains a national address file to support censuses and surveys.";
    let mut glossary = TranslationGlossary::new();
    let term = |source: &str, zh: &str| GlossaryEntry {
        canonical: source.into(),
        surfaces: vec![source.into()],
        targets: [(TargetVariant::ZhHant, zh.into())].into(),
        ..GlossaryEntry::default()
    };
    glossary.actors.push(term("The Census Bureau", "普查署"));
    glossary
        .objects
        .push(term("a national address file", "全國地址簿"));
    let output = translate(text, None, &glossary);
    assert_eq!(
        output.target_text,
        "我們會提供空白紙張和鉛筆。 普查署維護全國地址簿，以支援人口普查和調查。"
    );
    assert_eq!(output.glossary_hits.len(), 2);
    for (hit, (kind, en, zh)) in output.glossary_hits.iter().zip([
        (GlossaryKind::Actor, "The Census Bureau", "普查署"),
        (
            GlossaryKind::Object,
            "a national address file",
            "全國地址簿",
        ),
    ]) {
        assert_eq!(hit.kind, kind);
        assert_eq!(hit.sentence, Some(1));
        assert_eq!(slice(text, hit.source_span), en);
        assert_eq!(slice(&output.target_text, hit.target_span), zh);
    }
}
