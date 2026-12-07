use std::collections::BTreeMap;

use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::{
    GlossaryEntry, TargetVariant, TranslateOptions, TranslateUnknownKind, TranslationGlossary,
    TranslationTrack, analyze_and_translate, sha256_hex,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    source_text: String,
    role: String,
    #[serde(rename = "runtime_reference_zh_Hant")]
    reference: Option<String>,
    #[serde(default, rename = "allowed_wording_zh_Hant")]
    allowed: Vec<String>,
}

#[derive(Deserialize)]
struct WordingReview {
    fixture_sha256: String,
    additional_wording: BTreeMap<String, Vec<String>>,
}

#[test]
fn public_finite_clauses_preserve_the_adopted_meaning_and_ranges() {
    let bytes = include_str!("data/en_zh/finite_clauses_v1.json");
    let fixture: Fixture = serde_json::from_str(bytes).expect("valid adopted finite clause data");
    let review: WordingReview =
        serde_json::from_str(include_str!("data/en_zh/finite_clauses_v1_review.json"))
            .expect("valid independent wording review");
    assert_eq!(sha256_hex(bytes), review.fixture_sha256);
    let glossary = TranslationGlossary::new();
    for case in fixture.cases {
        let prefix = "公開說明。\n\n";
        let source = format!("{prefix}{}", case.source_text);
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        let automatic = analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx)
            .expect("automatic English source");
        options.source_hint = Some(TargetVariant::EnUs);
        let explicit = analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx)
            .expect("explicit English source");
        assert_eq!(automatic, explicit, "{}", case.id);
        let sentence = &automatic.sentences[1];
        assert_eq!(
            sentence.source_span,
            Span {
                start_char: prefix.chars().count(),
                end_char: source.chars().count()
            },
            "{}",
            case.id
        );
        let target: Vec<_> = automatic.target_text.chars().collect();
        let span = sentence.target_span;
        assert_eq!(
            target[span.start_char..span.end_char]
                .iter()
                .collect::<String>(),
            sentence.target_text,
            "{}",
            case.id
        );
        if let Some(reference) = case.reference {
            assert_eq!(case.role, "positive");
            let accepted = review.additional_wording.get(&case.id);
            assert!(
                sentence.target_text == reference
                    || case.allowed.contains(&sentence.target_text)
                    || accepted.is_some_and(|texts| texts.contains(&sentence.target_text)),
                "{}: {}",
                case.id,
                sentence.target_text
            );
            assert_eq!(sentence.track, TranslationTrack::VariantRule);
            assert!(
                !automatic
                    .unknown
                    .iter()
                    .any(|entry| entry.sentence == Some(1))
            );
        } else {
            assert_eq!(case.role, "fallback_control");
            assert_eq!(sentence.target_text, case.source_text);
            assert_eq!(sentence.track, TranslationTrack::Passthrough);
            assert!(automatic.unknown.iter().any(|entry| {
                entry.sentence == Some(1) && entry.kind == TranslateUnknownKind::NoModel
            }));
        }
    }
}

#[test]
fn the_same_terms_compose_across_agents_and_modals() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let empty = TranslationGlossary::new();
    let run = |source, glossary| {
        analyze_and_translate(source, &options, glossary, None, Backend::Onnx)
            .expect("translate the source")
    };
    for (source, target) in [
        ("The applicant submits the report.", "申請人送交報告。"),
        (
            "The applicants should not submit the reports.",
            "申請人不應該送交報告。",
        ),
        (
            "Employees can't open these files.",
            "員工不能打開這些檔案。",
        ),
        ("The employee carries a copy.", "員工攜帶一份副本。"),
        ("We can keep the records.", "我們可以保留紀錄。"),
    ] {
        assert_eq!(run(source, &empty).target_text, target, "{source}");
    }
    for source in [
        "Employees submits the reports.",
        "The agency will not submit the request.",
        "The applicant must not be given a report.",
        "You can not close the door.",
        "You must include.",
        "Keep important documents and records.",
        "Open the window, and the door must be closed.",
    ] {
        assert_eq!(run(source, &empty).target_text, source);
    }
    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "report".into(),
        surfaces: vec!["report".into()],
        targets: [(TargetVariant::ZhHant, "指定報告".into())].into(),
        ..GlossaryEntry::default()
    });
    let locked = run("The applicant submits the report.", &glossary);
    assert_eq!(locked.target_text, "The applicant submits the 指定報告.");
    assert_eq!(locked.track, TranslationTrack::Passthrough);
    assert_eq!(locked.glossary_hits.len(), 1);
}
