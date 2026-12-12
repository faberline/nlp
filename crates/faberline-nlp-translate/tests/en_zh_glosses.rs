use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::{
    GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, TranslationTrack,
    analyze_and_translate,
};

#[test]
fn nominal_and_clause_use_the_reviewed_roles_at_nonzero_offsets() {
    let empty = TranslationGlossary::new();
    // These are structure probes. Public review uses the separately adopted fixtures.
    for (english, chinese) in [
        ("Plain language", "淺白文字"),
        ("Visitor centers", "遊客中心"),
        ("Short sentences.", "簡短的句子。"),
        (
            "The company must not submit a report.",
            "公司不得送交報告。",
        ),
        ("Employees collect samples.", "員工採集樣本。"),
        ("The report includes statistics.", "報告包含統計資料。"),
        (
            "The Census Bureau collects information to produce statistics.",
            "人口普查局蒐集資訊，以編製統計資料。",
        ),
        ("Do not leave ropes in canyons.", "不要把繩索留在峽谷裡。"),
        ("Stay in the park.", "留在公園。"),
    ] {
        let prefix = "公開資料。\n\n";
        let source = format!("{prefix}{english}");
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        let auto = analyze_and_translate(&source, &options, &empty, None, Backend::Onnx).unwrap();
        options.source_hint = Some(TargetVariant::EnUs);
        let hinted = analyze_and_translate(&source, &options, &empty, None, Backend::Onnx).unwrap();
        assert_eq!(auto, hinted, "{english}");
        assert_eq!(auto.sentences.len(), 2);
        let entry = &auto.sentences[1];
        assert_eq!(entry.track, TranslationTrack::VariantRule, "{english}");
        assert_eq!(entry.target_text, chinese, "{english}");
        assert_eq!(
            entry.source_span,
            Span {
                start_char: prefix.chars().count(),
                end_char: source.chars().count()
            },
            "{english}"
        );
        let target: Vec<_> = auto.target_text.chars().collect();
        assert_eq!(
            target[entry.target_span.start_char..entry.target_span.end_char]
                .iter()
                .collect::<String>(),
            chinese,
            "{english}"
        );
    }
}

#[test]
fn incomplete_roles_and_existing_locks_keep_the_source_policy() {
    let opts = TranslateOptions::new(TargetVariant::ZhHant);
    let empty = TranslationGlossary::new();
    for source in [
        "Application.",
        "You can not submit a report.",
        "The company will not submit a report.",
        "Do not leave the document visible in the vehicle.",
        "Stay away from windows.",
        "Stay.",
        "The form is submitted.",
        "Employees collects data.",
        "The company must drive a camera.",
    ] {
        let output = analyze_and_translate(source, &opts, &empty, None, Backend::Onnx).unwrap();
        assert_eq!(output.target_text, source);
        assert_eq!(output.track, TranslationTrack::Passthrough);
    }
    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "contract".into(),
        surfaces: vec!["contract".into()],
        targets: [(TargetVariant::ZhHant, "指定合約".into())].into(),
        ..GlossaryEntry::default()
    });
    let output = analyze_and_translate(
        "You must read the contract.",
        &opts,
        &glossary,
        None,
        Backend::Onnx,
    )
    .unwrap();
    assert_eq!(output.target_text, "You must read the 指定合約.");
    assert_eq!(output.glossary_hits.len(), 1);
    assert_eq!(output.track, TranslationTrack::Passthrough);
}
