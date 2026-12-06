use faberline_nlp::{
    Span,
    doc::{Lang, model::Backend},
};
use faberline_nlp_translate::{
    GlossaryEntry, TargetVariant, TranslateOptions, TranslateUnknownKind, TranslationGlossary,
    TranslationTrack, analyze_and_translate, sha256_hex,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Pilot {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    text: String,
    reference: Option<String>,
}

fn whole_span(text: &str) -> Span {
    Span {
        start_char: 0,
        end_char: text.chars().count(),
    }
}

#[test]
fn public_writing_instructions_translate_or_keep_their_fallback() {
    let pilot: Pilot = serde_json::from_str(include_str!("data/en_zh/plain_writing_v1.json"))
        .expect("valid public pilot fixture");
    let mut translation_cases = 0;
    let mut fallback_cases = 0;

    for case in pilot.cases {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let output = analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
            .expect("auto-detected CPU translation");
        options.source_hint = Some(TargetVariant::EnUs);
        let hinted = analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
            .expect("explicit English CPU translation");
        assert_eq!(output, hinted, "{}", case.id);
        assert_eq!(output.source_lang, Lang::En, "{}", case.id);
        assert_eq!(output.source_sha256, sha256_hex(&case.text), "{}", case.id);
        assert_eq!(output.sentences.len(), 1, "{}", case.id);
        let sentence = &output.sentences[0];
        assert_eq!(sentence.source_span, whole_span(&case.text), "{}", case.id);
        assert_eq!(
            sentence.target_span,
            whole_span(&output.target_text),
            "{}",
            case.id
        );
        assert_eq!(sentence.target_text, output.target_text, "{}", case.id);

        if let Some(reference) = case.reference {
            translation_cases += 1;
            assert_eq!(output.target_text, reference, "{}", case.id);
            assert_eq!(output.target_sha256, sha256_hex(&reference), "{}", case.id);
            assert_eq!(output.track, TranslationTrack::VariantRule, "{}", case.id);
            assert!(output.unknown.is_empty(), "{}", case.id);
        } else {
            fallback_cases += 1;
            assert_eq!(output.target_text, case.text, "{}", case.id);
            assert_eq!(output.track, TranslationTrack::Passthrough, "{}", case.id);
            assert_eq!(output.unknown.len(), 1, "{}", case.id);
            assert_eq!(
                output.unknown[0].kind,
                TranslateUnknownKind::NoModel,
                "{}",
                case.id
            );
            assert_eq!(
                output.unknown[0].source_span, sentence.source_span,
                "{}",
                case.id
            );
        }
    }

    assert_eq!((translation_cases, fallback_cases), (11, 6));
}

#[test]
fn compatible_sentence_rules_respect_target_source_hint_and_glossary() {
    let source = "Use active voice.";
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    let mut glossary = TranslationGlossary::new();

    for (target, hint) in [
        (TargetVariant::ZhHans, None),
        (TargetVariant::ZhHant, Some(TargetVariant::Ja)),
    ] {
        options.target = target;
        options.source_hint = hint;
        let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("run the existing fallback");
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }

    options.source_hint = Some(TargetVariant::EnGb);
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "active voice".into(),
        surfaces: vec!["active voice".into()],
        targets: [(TargetVariant::ZhHant, "指定語態".into())].into(),
        ..GlossaryEntry::default()
    });
    let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
        .expect("run with a caller glossary");
    assert_eq!(output.target_text, "Use 指定語態.");
    assert_eq!(output.track, TranslationTrack::Passthrough);
    assert_eq!(output.glossary_hits.len(), 1);
    let hit = &output.glossary_hits[0];
    assert_eq!(
        hit.source_span,
        Span {
            start_char: 4,
            end_char: 16
        }
    );
    assert_eq!(
        hit.target_span,
        Span {
            start_char: 4,
            end_char: 8
        }
    );
}

#[test]
fn translated_and_fallback_sentences_keep_document_spans() {
    let source = "USE SHORT SENTENCES. You cannot continue without signing in.";
    let output = analyze_and_translate(
        source,
        &TranslateOptions::new(TargetVariant::ZhHant),
        &TranslationGlossary::new(),
        None,
        Backend::Onnx,
    )
    .expect("translate a document with both kinds of sentences");

    assert_eq!(output.track, TranslationTrack::VariantRule);
    assert_eq!(output.sentences.len(), 2);
    assert_eq!(output.sentences[0].track, TranslationTrack::VariantRule);
    assert_eq!(output.sentences[1].track, TranslationTrack::Passthrough);
    assert_eq!(output.sentences[0].target_text, "句子要簡短。");
    assert_eq!(
        output.sentences[1].target_text,
        "You cannot continue without signing in."
    );
    assert_eq!(output.unknown.len(), 1);
    assert_eq!(output.unknown[0].sentence, Some(1));

    let target: Vec<_> = output.target_text.chars().collect();
    for sentence in &output.sentences {
        let span = sentence.target_span;
        assert_eq!(
            target[span.start_char..span.end_char]
                .iter()
                .collect::<String>(),
            sentence.target_text
        );
    }
}
