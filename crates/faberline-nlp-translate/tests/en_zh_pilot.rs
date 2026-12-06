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
    #[serde(alias = "source_text")]
    text: String,
    #[serde(alias = "zh_hant_reference")]
    reference: Option<String>,
    role: Option<String>,
}

fn whole_span(text: &str) -> Span {
    Span {
        start_char: 0,
        end_char: text.chars().count(),
    }
}

#[test]
fn public_english_cases_translate_or_keep_their_fallback() {
    let mut pilot: Pilot = serde_json::from_str(include_str!("data/en_zh/plain_writing_v1.json"))
        .expect("valid first public pilot fixture");
    for (fixture, promoted_id) in [
        (
            include_str!("data/en_zh/coordinated_writing_v1.json"),
            "ENP-C04",
        ),
        (
            include_str!("data/en_zh/shared_writing_modifier_v1.json"),
            "EN2-C02",
        ),
        (
            include_str!("data/en_zh/negative_prerequisite_v1.json"),
            "ENP-C05",
        ),
    ] {
        let adopted: Pilot = serde_json::from_str(fixture).expect("valid public pilot fixture");
        // Keep earlier fixtures intact. The next fixture can add a reference to the same source.
        let prior = pilot
            .cases
            .iter()
            .find(|case| case.id == promoted_id)
            .unwrap();
        let replacement = adopted
            .cases
            .iter()
            .find(|case| case.id == promoted_id)
            .unwrap();
        assert_eq!(prior.text, replacement.text);
        assert!(prior.reference.is_none() && replacement.reference.is_some());
        pilot.cases.retain(|case| case.id != promoted_id);
        pilot.cases.extend(adopted.cases);
    }
    let event_times: Pilot =
        serde_json::from_str(include_str!("data/en_zh/event_start_time_v1.json"))
            .expect("valid adopted event start time fixtures");
    pilot.cases.extend(event_times.cases);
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

        let reference = case
            .reference
            .filter(|_| case.role.as_deref().is_none_or(|role| role == "positive"));
        if let Some(reference) = reference {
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

    assert_eq!((translation_cases, fallback_cases), (28, 15));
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
    let source = "USE SHORT SENTENCES. Write in the active voice.";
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
        "Write in the active voice."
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

#[test]
fn coordinated_use_preserves_order_and_modifier_scope() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    let translate = |source| {
        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("CPU translation")
    };
    for (source, expected) in [
        ("USE TABLES AND HEADINGS.", "使用表格和標題。"),
        (
            "USE SHORT PARAGRAPHS AND SENTENCES.",
            "段落和句子都要簡短。",
        ),
        (
            "Use descriptive subheadings and headings",
            "子標題和標題都要能說明內容",
        ),
        ("Use short sentences and tables.", "使用簡短的句子和表格。"),
        ("Use simple words and tables.", "使用簡單的用字和表格。"),
    ] {
        let output = translate(source);
        assert_eq!(output.target_text, expected);
        assert!(output.unknown.is_empty());
    }

    for source in [
        "Use headings or subheadings.",
        "Use headings and subheadings?",
        "Do not use headings and subheadings.",
        "Use headings and subheadings and tables.",
        "Use headings and subheadings sparingly.",
        "Use headings and read tables.",
        "Use simple sentences.",
        "Use short sentences and paragraphs?",
        "Use short sentences and paragraphs and headings.",
        "Use short sentences or paragraphs.",
        "Do not use short sentences and paragraphs.",
        "Use short sentences and paragraphs when possible.",
        "Use overlong sentences and paragraphs.",
        "Use short sentences and  paragraphs.",
        "Use descriptive headings and lists.",
    ] {
        let output = translate(source);
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }
}

#[test]
fn coordinated_use_respects_a_glossary_lock_on_either_object() {
    let source = "Use plain language and simple sentences.";
    let options = TranslateOptions::new(TargetVariant::ZhHant);

    for (object, from, to, expected) in [
        ("plain language", 4, 18, "Use 指定詞 and simple sentences."),
        ("simple sentences", 23, 39, "Use plain language and 指定詞."),
    ] {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: object.into(),
            surfaces: vec![object.into()],
            targets: [(TargetVariant::ZhHant, "指定詞".into())].into(),
            ..GlossaryEntry::default()
        });
        let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("CPU translation with a protected object");
        assert_eq!(output.target_text, expected);
        assert_eq!(output.track, TranslationTrack::Passthrough);
        assert_eq!(output.glossary_hits.len(), 1);
        let hit = &output.glossary_hits[0];
        assert_eq!(
            hit.source_span,
            Span {
                start_char: from,
                end_char: to
            }
        );
        assert_eq!(
            hit.target_span,
            Span {
                start_char: from,
                end_char: from + 3
            }
        );
    }
}

#[test]
fn prerequisites_compose_and_respect_sentence_boundaries() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    let translate = |source| {
        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("run a CPU English prerequisite request")
    };

    let translated = translate("YOU CANNOT SUBMIT YOUR REQUEST WITHOUT SIGNING IN");
    assert_eq!(translated.target_text, "未登入就無法送出申請");
    assert_eq!(translated.track, TranslationTrack::VariantRule);
    assert!(translated.unknown.is_empty());

    for source in [
        "You can continue without signing in.",
        "You cannot continue without signing in?",
        "You cannot continue without signing in or paying.",
        "You cannot proceed until you get authorization.",
    ] {
        let output = translate(source);
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }
}

#[test]
fn event_start_times_keep_a_written_zone_and_sentence_geometry() {
    let source = "The meeting begins at 7:30 p.m. EST.";
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
        .expect("translate an event start notice");
    let [sentence] = output.sentences.as_slice() else {
        panic!("expected the time and its zone in one sentence");
    };
    assert_eq!(sentence.source_span, whole_span(source));
    assert_eq!(sentence.target_text, "會議於美東標準時間下午七點半開始。");
    assert_eq!(sentence.target_span, whole_span(&sentence.target_text));
    assert_eq!(output.track, TranslationTrack::VariantRule);
    assert!(output.unknown.is_empty());

    let unsupported = "The meeting ends at 7:30 p.m. EST.";
    let fallback = analyze_and_translate(unsupported, &options, &glossary, None, Backend::Onnx)
        .expect("keep a non-start notice");
    assert_eq!(fallback.target_text, unsupported);
    assert_eq!(fallback.track, TranslationTrack::Passthrough);
}
