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
    #[serde(alias = "zh_hant_reference", alias = "runtime_reference_zh_Hant")]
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
    let participant_roles: Pilot =
        serde_json::from_str(include_str!("data/en_zh/participant_roles_v1.json"))
            .expect("valid adopted participant roles");
    pilot.cases.extend(participant_roles.cases);
    let calendar_dates: Pilot =
        serde_json::from_str(include_str!("data/en_zh/calendar_dates_v1.json"))
            .expect("valid adopted calendar dates");
    pilot.cases.extend(calendar_dates.cases);
    let initial_conditions: Pilot =
        serde_json::from_str(include_str!("data/en_zh/initial_conditions_v1.json"))
            .expect("valid adopted initial condition examples");
    pilot.cases.extend(initial_conditions.cases);
    let dated_events: Pilot =
        serde_json::from_str(include_str!("data/en_zh/dated_event_boundaries_v1.json"))
            .expect("valid adopted dated event examples");
    pilot.cases.extend(dated_events.cases);
    let duration_ranges: Pilot =
        serde_json::from_str(include_str!("data/en_zh/closed_duration_ranges_v1.json"))
            .expect("valid adopted closed duration ranges");
    pilot.cases.extend(duration_ranges.cases);
    let locative_prohibitions: Pilot =
        serde_json::from_str(include_str!("data/en_zh/locative_prohibitions_v1.json"))
            .expect("valid adopted locative prohibitions");
    pilot.cases.extend(locative_prohibitions.cases);
    let protected_roles: Pilot =
        serde_json::from_str(include_str!("data/en_zh/protected_roles_v1.json"))
            .expect("valid adopted protected participant roles");
    pilot.cases.extend(protected_roles.cases);
    let voice_tone: Pilot =
        serde_json::from_str(include_str!("data/en_zh/voice_tone_distinctions_v1.json"))
            .expect("valid adopted voice and tone examples");
    pilot.cases.extend(voice_tone.cases);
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

    assert_eq!((translation_cases, fallback_cases), (55, 32));
}

#[test]
fn written_form_scope_keeps_both_success_factors() {
    let case: Case = serde_json::from_str(include_str!("data/en_zh/uswds_form_voice_v1.json"))
        .expect("adopted public form-writing case");
    let glossary = TranslationGlossary::new();
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    let automatic =
        analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx).unwrap();
    options.source_hint = Some(TargetVariant::EnUs);
    let explicit =
        analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx).unwrap();
    assert_eq!(automatic, explicit);
    assert_eq!(automatic.target_text, case.reference.unwrap());
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
    let [sentence] = automatic.sentences.as_slice() else {
        panic!("expected a complete form-writing sentence");
    };
    assert_eq!(sentence.source_span, whole_span(&case.text));
    assert_eq!(sentence.target_span, whole_span(&automatic.target_text));

    let source = case
        .text
        .replace("throughout the form", "throughout the recording");
    let unsupported =
        analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx).unwrap();
    assert_eq!(unsupported.target_text, source);
}

#[test]
fn english_voice_and_tone_use_both_caller_terms() {
    #[derive(Deserialize)]
    struct VoiceToneFixture {
        cases: Vec<Case>,
        glossary_cases: Vec<GlossaryCase>,
    }

    #[derive(Deserialize)]
    struct GlossaryCase {
        source_id: String,
        domain_terms: std::collections::BTreeMap<String, String>,
        #[serde(rename = "runtime_reference_zh_Hant")]
        reference: String,
    }

    let fixture: VoiceToneFixture =
        serde_json::from_str(include_str!("data/en_zh/voice_tone_distinctions_v1.json"))
            .expect("valid adopted voice and tone examples");
    for request in fixture.glossary_cases {
        let source = &fixture
            .cases
            .iter()
            .find(|case| case.id == request.source_id)
            .expect("request source is in the adopted fixture")
            .text;
        let mut glossary = TranslationGlossary::new();
        for (surface, target) in request.domain_terms {
            glossary.domain_terms.push(GlossaryEntry {
                canonical: surface.clone(),
                surfaces: vec![surface],
                targets: [(TargetVariant::ZhHant, target)].into(),
                ..GlossaryEntry::default()
            });
        }
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("translate the contrast with both caller terms");
        assert_eq!(output.target_text, request.reference);
        assert_eq!(output.track, TranslationTrack::VariantRule);
        assert_eq!(output.glossary_hits.len(), 2);
        assert!(output.unknown.is_empty());
    }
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
    assert_eq!(output.target_text, "使用指定語態。");
    assert_eq!(output.track, TranslationTrack::VariantRule);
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
            start_char: 2,
            end_char: 6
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
fn public_credit_report_statements_keep_each_provider_and_the_period() {
    let entitlement: Pilot =
        serde_json::from_str(include_str!("data/en_zh/recurring_credit_report_v1.json"))
            .expect("adopted public credit report data");
    let glossary = TranslationGlossary::new();

    assert_eq!(entitlement.cases.len(), 7);
    for case in entitlement.cases {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        let output = analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
            .expect("auto-detect English");
        options.source_hint = Some(TargetVariant::EnUs);
        let explicit = analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
            .expect("use explicit English");
        assert_eq!(output, explicit, "{}", case.id);

        let [sentence] = output.sentences.as_slice() else {
            panic!("expected a complete statement for {}", case.id);
        };
        assert_eq!(sentence.source_span, whole_span(&case.text), "{}", case.id);
        assert_eq!(
            sentence.target_span,
            whole_span(&output.target_text),
            "{}",
            case.id
        );
        if let Some(reference) = case.reference {
            assert_eq!(output.target_text, reference, "{}", case.id);
            assert_eq!(output.track, TranslationTrack::VariantRule, "{}", case.id);
            assert!(output.unknown.is_empty(), "{}", case.id);
        } else {
            assert_eq!(output.target_text, case.text, "{}", case.id);
            assert_eq!(output.track, TranslationTrack::Passthrough, "{}", case.id);
        }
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

#[test]
fn public_permission_exchanges_keep_the_conditions_and_sentence_spans() {
    let permission: Pilot = serde_json::from_str(include_str!("data/en_zh/permission_v1.json"))
        .expect("valid adopted permission exchanges");
    let glossary = TranslationGlossary::new();

    assert_eq!(permission.cases.len(), 6);
    for (case, count) in permission.cases.into_iter().zip([2, 3, 3, 2, 4, 1]) {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        let output = analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
            .expect("auto-detect English");
        options.source_hint = Some(TargetVariant::EnUs);
        let explicit = analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
            .expect("use explicit English");
        assert_eq!(output, explicit, "{}", case.id);
        assert_eq!(output.source_sha256, sha256_hex(&case.text), "{}", case.id);
        assert_eq!(output.sentences.len(), count, "{}", case.id);

        if let Some(reference) = case.reference {
            assert_eq!(output.target_text, reference, "{}", case.id);
            assert_eq!(output.track, TranslationTrack::VariantRule, "{}", case.id);
            assert!(output.unknown.is_empty(), "{}", case.id);

            let source: Vec<_> = case.text.chars().collect();
            let target: Vec<_> = reference.chars().collect();
            let mut source_end = 0;
            let mut target_end = 0;
            for sentence in output.sentences {
                let from = sentence.source_span;
                let to = sentence.target_span;
                assert!(from.start_char < from.end_char, "{}", case.id);
                assert!(
                    source[source_end..from.start_char]
                        .iter()
                        .all(|ch| ch.is_whitespace()),
                    "{}",
                    case.id
                );
                assert_eq!(to.start_char, target_end, "{}", case.id);
                assert_eq!(
                    target[to.start_char..to.end_char]
                        .iter()
                        .collect::<String>(),
                    sentence.target_text,
                    "{}",
                    case.id
                );
                assert_eq!(sentence.track, TranslationTrack::VariantRule, "{}", case.id);
                source_end = from.end_char;
                target_end = to.end_char;
            }
            assert_eq!(source_end, source.len(), "{}", case.id);
            assert_eq!(target_end, target.len(), "{}", case.id);
        } else {
            assert_eq!(output.target_text, case.text, "{}", case.id);
            assert_eq!(output.track, TranslationTrack::Passthrough, "{}", case.id);
            assert_eq!(output.unknown.len(), count, "{}", case.id);
        }
    }
}

#[test]
fn permission_rules_keep_answers_in_their_paragraph_and_respect_follow_up_locks() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let mut glossary = TranslationGlossary::new();
    let translate = |source: &str, glossary: &TranslationGlossary| {
        analyze_and_translate(source, &options, glossary, None, Backend::Onnx)
            .expect("translate an English permission exchange")
    };
    let recombined = translate("Can I feed the wildlife? Yes.", &glossary);
    assert_eq!(recombined.target_text, "我可以餵野生動物嗎？可以。");
    assert!(recombined.unknown.is_empty());

    for source in [
        "Do you allow snorkeling at the beach?\n\nYes.",
        "Do you allow snorkeling at the beach? Yes. The beach is closed on Fridays.",
    ] {
        assert_eq!(translate(source, &glossary).target_text, source);
    }

    let source = "Are wedding ceremonies allowed in the park? Yes, on a limited basis. A special use permit is required.";
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "special use permit".into(),
        surfaces: vec!["special use permit".into()],
        targets: [(TargetVariant::ZhHant, "指定許可".into())].into(),
        ..GlossaryEntry::default()
    });
    let locked = translate(source, &glossary);
    assert_eq!(
        locked.target_text,
        source.replace("special use permit", "指定許可")
    );
    assert_eq!(locked.track, TranslationTrack::Passthrough);
    assert_eq!(locked.glossary_hits.len(), 1);
}

#[test]
fn english_past_event_roles_follow_voice_and_leave_states_on_their_prior_route() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    let translate = |source| {
        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("translate a past event")
    };
    for (source, expected) in [
        ("We polluted the lake.", "我們污染了湖泊。"),
        ("The lake was polluted by us.", "湖泊被我們污染了。"),
    ] {
        let translated = translate(source);
        assert_eq!(translated.target_text, expected);
        assert!(translated.unknown.is_empty());
    }

    for source in [
        "The lake was polluted.",
        "The lake was calm.",
        "The company did not pollute the lake.",
        "The lake was polluted by the cat.",
        "The lake were polluted by the company.",
        "The lake was polluted by we.",
        "The cat was eating the mouse.",
        "The mouse was eaten near the cat.",
        "New regulations were proposed by a committee.",
    ] {
        let output = translate(source);
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }
}

#[test]
fn english_calendar_dates_use_their_exact_span_and_keep_unknown_forms() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    let translate = |source: &str| {
        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("translate a calendar statement")
    };

    let prefix = "Use active voice. ";
    let statement = "Census Day was February 29, 2000.";
    let source = format!("{prefix}{statement}");
    let output = translate(&source);
    assert_eq!(output.sentences.len(), 2);
    let date = &output.sentences[1];
    assert_eq!(
        date.source_span,
        Span {
            start_char: prefix.chars().count(),
            end_char: source.chars().count(),
        }
    );
    assert_eq!(date.target_text, "2000年2月29日是人口普查基準日。");
    let target: Vec<_> = output.target_text.chars().collect();
    assert_eq!(
        target[date.target_span.start_char..date.target_span.end_char]
            .iter()
            .collect::<String>(),
        date.target_text
    );
    assert!(output.unknown.is_empty());

    for source in [
        "Census Day was February 29, 1900.",
        "Census Day was April 31, 2020.",
        "Census Day was April 1, 2020, at noon.",
        "Census Day was April 1,",
        "We celebrate Independence Day on the first Monday in July.",
        "We celebrate Independence Day on July 2026.",
    ] {
        let output = translate(source);
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }
}

#[test]
fn english_conditions_require_complete_clauses_and_respect_glossary_locks() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let empty = TranslationGlossary::new();
    let translate = |source, glossary| {
        analyze_and_translate(source, &options, glossary, None, Backend::Onnx)
            .expect("translate in the CPU path")
    };

    let combined = translate(
        "Use active voice. If you have any questions, please contact us.",
        &empty,
    );
    assert_eq!(
        combined.sentences[1].target_text,
        "如果你有任何問題，請聯絡我們。"
    );

    let earlier = "工作人員就在這裡。";
    let condition = "If you have any questions as we go along, just ask them.";
    let document = format!("{earlier}\n\n{condition}");
    let contextual = translate(&document, &empty);
    let sentence = &contextual.sentences[1];
    assert_eq!(sentence.target_text, "如果過程中有任何問題，直接問就好。");
    let start = earlier.chars().count() + 2;
    assert_eq!(sentence.source_span.start_char, start);
    assert_eq!(sentence.source_span.end_char, start + condition.len());

    let code = "If you have any questions, please contact `us`.";
    let protected = translate(code, &empty);
    assert_eq!(protected.target_text, code);
    assert_eq!(protected.opaque_spans.len(), 1);

    for source in [
        "If you are looking for ways to contribute, just ask them.",
        "If you have any questions, please contact us, and we will help.",
        "If you do not have any questions, please contact us.",
        "Please contact us if you have any questions.",
    ] {
        assert_eq!(translate(source, &empty).target_text, source);
    }

    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "questions".into(),
        surfaces: vec!["questions".into()],
        targets: [(TargetVariant::ZhHant, "指定問題".into())].into(),
        ..GlossaryEntry::default()
    });
    let locked = translate("If you have any questions, please contact us.", &glossary);
    assert_eq!(locked.track, TranslationTrack::Passthrough);
    assert_eq!(
        locked.target_text,
        "If you have any 指定問題, please contact us."
    );
    assert_eq!(locked.glossary_hits.len(), 1);
}

#[test]
fn english_writing_preserves_exact_caller_terms_and_protected_controls() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/writing_instruction_locks_v1.json"))
            .expect("valid adopted writing lock cases");
    let fixture_span = |range: &serde_json::Value| Span {
        start_char: range[0].as_u64().unwrap() as usize,
        end_char: range[1].as_u64().unwrap() as usize,
    };
    for case in fixture["cases"].as_array().unwrap() {
        let source = case["source_text"].as_str().unwrap();
        let overlay = &case["overlay"];
        let mut glossary = TranslationGlossary::new();
        let entry = GlossaryEntry {
            canonical: overlay["canonical"].as_str().unwrap().to_owned(),
            surfaces: vec![overlay["surface"].as_str().unwrap().to_owned()],
            targets: [(
                TargetVariant::ZhHant,
                overlay["target_zh_Hant"].as_str().unwrap().to_owned(),
            )]
            .into(),
            ..GlossaryEntry::default()
        };
        if overlay["kind"] == "domain_term" {
            glossary.domain_terms.push(entry);
        } else {
            assert_eq!(overlay["kind"], "object");
            glossary.objects.push(entry);
        }
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("automatic English with the caller glossary");
        options.source_hint = Some(TargetVariant::EnUs);
        let explicit = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("explicit English with the caller glossary");
        assert_eq!(output, explicit, "{}", case["id"]);
        assert_eq!(
            output.target_text,
            overlay["expected_zh_Hant"].as_str().unwrap(),
            "{}",
            case["id"]
        );
        if overlay["expected_track"] == "variant_rule" {
            assert_eq!(output.track, TranslationTrack::VariantRule);
            assert!(output.unknown.is_empty());
        } else {
            assert_eq!(output.track, TranslationTrack::Passthrough);
        }
        if let Some(opaque) = case.get("opaque_span") {
            assert!(output.glossary_hits.is_empty());
            assert_eq!(output.opaque_spans.len(), 1);
            let source_span = fixture_span(&opaque["source_scalar_span"]);
            assert_eq!(output.opaque_spans[0].source_span, source_span);
            assert_eq!(output.opaque_spans[0].target_span, Some(source_span));
        } else {
            assert_eq!(output.glossary_hits.len(), 1);
            let hit = &output.glossary_hits[0];
            assert_eq!(serde_json::to_value(hit.kind).unwrap(), overlay["kind"]);
            assert_eq!(
                hit.source_span,
                fixture_span(&overlay["source_scalar_span"])
            );
            let target_range = overlay
                .get("target_scalar_span")
                .unwrap_or(&overlay["expected_hit_target_scalar_span"]);
            assert_eq!(hit.target_span, fixture_span(target_range));
        }
    }
}

#[test]
fn english_writing_requires_one_glossary_lock_on_the_whole_object() {
    let source = "Use active voice.";
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let term = |surface: &str, target: &str| GlossaryEntry {
        canonical: surface.into(),
        surfaces: vec![surface.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    let translate = |source: &str, glossary: &TranslationGlossary| {
        analyze_and_translate(source, &options, glossary, None, Backend::Onnx)
            .expect("English translation with a caller glossary")
    };
    let mut glossary = TranslationGlossary::new();
    for surface in ["voice", "Use active voice"] {
        glossary.domain_terms = vec![term(surface, "指定用語")];
        let output = translate(source, &glossary);
        assert_eq!(output.track, TranslationTrack::Passthrough);
        assert_eq!(output.target_text, source.replace(surface, "指定用語"));
    }

    glossary.domain_terms = vec![term("active voice", "指定語態"), term("voice", "指定語音")];
    let output = translate(source, &glossary);
    assert_eq!(output.target_text, "使用指定語態。");
    assert_eq!(output.glossary_hits.len(), 1);
    assert_eq!(output.glossary_hits[0].canonical, "active voice");

    let prefix = "這是前文。";
    let document = format!("{prefix}\n\n{source}");
    let output = translate(&document, &glossary);
    let hit = &output.glossary_hits[0];
    let source_start = prefix.chars().count() + 2 + 4;
    let target_start = output.sentences[1].target_span.start_char + 2;
    assert_eq!(
        hit.source_span,
        Span {
            start_char: source_start,
            end_char: source_start + 12
        }
    );
    assert_eq!(
        hit.target_span,
        Span {
            start_char: target_start,
            end_char: target_start + 4
        }
    );

    glossary.domain_terms[1] = term("Use", "指定動作");
    let output = translate(source, &glossary);
    assert_eq!(output.track, TranslationTrack::Passthrough);
    assert_eq!(output.target_text, "指定動作指定語態.");
    assert_eq!(output.glossary_hits.len(), 2);
}

#[test]
fn english_event_dates_keep_title_year_separate_and_require_a_valid_calendar_date() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    let translate = |source: &str| {
        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("CPU English calendar translation")
    };
    for (source, reference) in [
        (
            "The 2020 Census ended on October 15.",
            "2020年人口普查於10月15日結束。",
        ),
        (
            "The 2020 Census ended on February 29, 2024.",
            "2020年人口普查於2024年2月29日結束。",
        ),
    ] {
        assert_eq!(translate(source).target_text, reference);
    }
    for source in [
        "The 2020 Census ended on February 29, 2021.",
        "The 2020 Census ended on October 15, 2020, with a press conference.",
        "Data collection ended on October 15 or October 16.",
    ] {
        let output = translate(source);
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }
}

#[test]
fn english_duration_ranges_keep_line_breaks_and_absolute_character_spans() {
    let source =
        "Note: café.\n\nRoutine processing takes 4-6 weeks.\nExpedited processing takes 2-3 weeks.";
    let target = "Note: café.\n\n一般件處理需時4至6週。\n急件處理需時2至3週。";
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
        .expect("translate two supported duration ranges");
    assert_eq!(output.target_text, target);
    assert_eq!(output.sentences.len(), 3);
    for (sentence, (source_start, source_end, target_start, target_end)) in output.sentences[1..]
        .iter()
        .zip([(13, 48, 13, 25), (49, 86, 26, 37)])
    {
        assert_eq!(sentence.track, TranslationTrack::VariantRule);
        assert_eq!(
            sentence.source_span,
            Span {
                start_char: source_start,
                end_char: source_end,
            }
        );
        assert_eq!(
            sentence.target_span,
            Span {
                start_char: target_start,
                end_char: target_end,
            }
        );
    }

    for source in [
        "Routine processing takes 6-4 weeks.",
        "Routine processing takes up to 6 weeks.",
        "Routine processing takes 4-6 days.",
        "Routine processing takes 4-6 weeks, including mailing.",
    ] {
        let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
            .expect("keep unsupported duration statements");
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }
}

#[test]
fn english_past_event_glossaries_keep_the_exact_actor_and_object_ranges() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/protected_roles_v1.json"))
            .expect("valid adopted past event roles");
    let span_from = |range: &serde_json::Value| Span {
        start_char: range[0].as_u64().unwrap() as usize,
        end_char: range[1].as_u64().unwrap() as usize,
    };
    let mut configs = 0;
    for case in fixture["cases"].as_array().unwrap() {
        let Some(configurations) = case["overlay_expectations"].as_object() else {
            continue;
        };
        let source = case["source_text"].as_str().unwrap();
        let roles = &case["canonical_roles"];
        for (name, configuration) in configurations {
            configs += 1;
            let hits = configuration["installed_hits"].as_object().unwrap();
            let mut glossary = TranslationGlossary::new();
            for (kind, expected) in hits {
                let entry = GlossaryEntry {
                    canonical: roles[kind]["canonical"].as_str().unwrap().to_owned(),
                    surfaces: vec![roles[kind]["surface"].as_str().unwrap().to_owned()],
                    targets: [(
                        TargetVariant::ZhHant,
                        expected["target"].as_str().unwrap().to_owned(),
                    )]
                    .into(),
                    ..GlossaryEntry::default()
                };
                match kind.as_str() {
                    "actor" => glossary.actors.push(entry),
                    "object" => glossary.objects.push(entry),
                    _ => panic!("unknown role: {kind}"),
                }
            }
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            let output = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                .expect("automatic English with protected participants");
            options.source_hint = Some(TargetVariant::EnUs);
            let explicit = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                .expect("explicit English with protected participants");
            assert_eq!(output, explicit, "{} {name}", case["id"]);
            assert_eq!(
                output.target_text,
                configuration["expected_zh_Hant"].as_str().unwrap(),
                "{} {name}",
                case["id"]
            );
            assert_eq!(output.track, TranslationTrack::VariantRule);
            assert!(output.unknown.is_empty());
            assert_eq!(output.glossary_hits.len(), hits.len());
            for actual in output.glossary_hits {
                let kind = serde_json::to_value(actual.kind).unwrap();
                let kind = kind.as_str().unwrap();
                let expected = &hits[kind];
                assert_eq!(actual.canonical, roles[kind]["canonical"].as_str().unwrap());
                assert_eq!(
                    actual.source_span,
                    span_from(&expected["source_span_scalar"])
                );
                assert_eq!(
                    actual.target_span,
                    span_from(&expected["target_span_scalar_zh_Hant"])
                );
                assert_eq!(
                    output
                        .target_text
                        .chars()
                        .skip(actual.target_span.start_char)
                        .take(actual.target_span.end_char - actual.target_span.start_char)
                        .collect::<String>(),
                    expected["target"].as_str().unwrap()
                );
            }
        }
    }
    assert_eq!(configs, 6);
}

#[test]
fn english_past_event_protection_requires_the_complete_role_and_matching_kind() {
    let source = "Samples were collected by USGS personnel";
    for (surface, actor) in [("personnel", true), ("USGS personnel", false)] {
        let entry = GlossaryEntry {
            canonical: surface.to_owned(),
            surfaces: vec![surface.to_owned()],
            targets: [(TargetVariant::ZhHant, "指定詞".to_owned())].into(),
            ..GlossaryEntry::default()
        };
        let mut glossary = TranslationGlossary::new();
        if actor {
            glossary.actors.push(entry);
        } else {
            glossary.objects.push(entry);
        }
        let output = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .expect("use the prior path when a lock does not match a role");
        assert_eq!(output.track, TranslationTrack::Passthrough);
        assert_eq!(output.glossary_hits.len(), 1);
        assert!(output.target_text.starts_with("Samples were collected by "));
    }
}

#[test]
fn english_direct_speech_keeps_the_attribution_and_quote_setting() {
    let fixture: Pilot =
        serde_json::from_str(include_str!("data/en_zh/direct_reported_speech_v1.json"))
            .expect("valid adopted direct reported speech");
    let glossary = TranslationGlossary::new();
    let mut translated = 0;
    let mut controls = 0;
    for case in fixture.cases {
        for localization in [true, false] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.localize_quotes = localization;
            let output =
                analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
                    .expect("automatic English direct speech");
            options.source_hint = Some(TargetVariant::EnUs);
            let explicit =
                analyze_and_translate(&case.text, &options, &glossary, None, Backend::Onnx)
                    .expect("explicit English direct speech");
            assert_eq!(output, explicit, "{}", case.id);
            let [sentence] = output.sentences.as_slice() else {
                panic!("expected one source sentence for {}", case.id);
            };
            assert_eq!(sentence.source_span, whole_span(&case.text), "{}", case.id);
            assert_eq!(
                sentence.target_span,
                whole_span(&output.target_text),
                "{}",
                case.id
            );
            if let Some(reference) = &case.reference {
                translated += 1;
                let expected = if localization {
                    reference.clone()
                } else {
                    reference.replace('「', "“").replace('」', "”")
                };
                assert_eq!(output.target_text, expected, "{}", case.id);
                assert_eq!(output.track, TranslationTrack::VariantRule);
                assert!(output.unknown.is_empty(), "{}", case.id);
            } else {
                controls += 1;
                let prior = if localization {
                    case.text.replace('“', "「").replace('”', "」")
                } else {
                    case.text.clone()
                };
                assert_eq!(output.target_text, prior, "{}", case.id);
                assert_eq!(output.track, TranslationTrack::Passthrough);
                assert_eq!(output.unknown.len(), 1, "{}", case.id);
                assert_eq!(output.unknown[0].kind, TranslateUnknownKind::NoModel);
            }
        }
    }
    assert_eq!((translated, controls), (6, 4));

    let ambiguous = "“I can’t say enough good things about this program,” said Someone.";
    let output = analyze_and_translate(
        ambiguous,
        &TranslateOptions::new(TargetVariant::ZhHant),
        &glossary,
        None,
        Backend::Onnx,
    )
    .expect("fall back for an attribution that gives no named speaker");
    assert_eq!(output.track, TranslationTrack::Passthrough);
    assert_eq!(
        output.target_text,
        "「I can’t say enough good things about this program,」 said Someone."
    );
}
#[test]
fn local_written_style_requires_context_and_keeps_each_sentence_range() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/written_style_context_v1.json")).unwrap();
    assert_eq!(fixture["status"], "independently_adopted");
    let case = &fixture["cases"][0];
    let source = case["source_text"].as_str().unwrap();
    let glossary = TranslationGlossary::new();
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    let automatic =
        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
    options.source_hint = Some(TargetVariant::EnUs);
    let explicit = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
    assert_eq!(automatic, explicit);
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
    assert_eq!(automatic.sentences.len(), 4);
    for (sentence, plan) in automatic
        .sentences
        .iter()
        .zip(case["source_roles"].as_array().unwrap())
    {
        let slice = |text: &str, span: Span| -> String {
            text.chars()
                .skip(span.start_char)
                .take(span.end_char - span.start_char)
                .collect()
        };
        assert!(slice(source, sentence.source_span).starts_with(plan["text"].as_str().unwrap()));
        assert_eq!(
            slice(&automatic.target_text, sentence.target_span),
            sentence.target_text
        );
    }
    assert!(automatic.sentences[2].target_text.contains("口語化的文風"));
    assert!(automatic.sentences[3].target_text.contains("網頁寫作"));
    assert!(
        automatic.sentences[3]
            .target_text
            .contains("搜尋引擎最佳化")
    );

    let focus = case["source_roles"][2]["text"].as_str().unwrap();
    let separated = source.replace(" This is", "\n\nThis is");
    let quoted = format!("“{source}”");
    let quoted_across_boundary = format!("A reviewer wrote, “\n\n{source}\n\nThank you.”");
    let different_domain = source.replace("web writing", "an audio recording");
    for text in [
        focus,
        separated.as_str(),
        quoted.as_str(),
        quoted_across_boundary.as_str(),
        different_domain.as_str(),
    ] {
        let fallback =
            analyze_and_translate(text, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(fallback.target_text.contains(focus), "{text}");
        assert!(!fallback.target_text.contains("口語化的文風"), "{text}");
    }

    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "simple words".into(),
        surfaces: vec!["simple words".into()],
        targets: [(TargetVariant::ZhHant, "指定簡易用詞".into())].into(),
        ..GlossaryEntry::default()
    });
    let protected =
        analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
    assert_eq!(protected.sentences[2].target_text, focus);
    assert_eq!(protected.glossary_hits.len(), 1);
    assert!(protected.target_text.contains("指定簡易用詞"));
}
