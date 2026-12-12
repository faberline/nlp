use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::{
    EnglishPassiveMode, GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions,
    TranslatedDocument, TranslationGlossary, TranslationTrack, analyze_and_translate,
    analyze_english_passive_clause,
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
    subject: AnnotatedSpan,
    predicate: AnnotatedSpan,
    explicit_agent: Option<AnnotatedSpan>,
}

#[derive(Deserialize)]
struct AnnotatedSpan {
    start: usize,
    end: usize,
}

impl From<AnnotatedSpan> for Span {
    fn from(value: AnnotatedSpan) -> Self {
        Self {
            start_char: value.start,
            end_char: value.end,
        }
    }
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
fn adopted_public_passive_roles_and_boundaries() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/passive_roles_v1.json")).unwrap();
    let glossary = TranslationGlossary::new();
    for case in fixture.cases {
        let label = case.id;
        let automatic = translate(&case.source_text, None, &glossary);
        let explicit = translate(&case.source_text, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&automatic).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{label}"
        );
        let roles = analyze_english_passive_clause(&case.source_text);

        if case.role == "control" {
            assert_eq!(roles, None, "{label}");
            assert_eq!(automatic.track, TranslationTrack::Passthrough, "{label}");
            assert_eq!(automatic.target_text, case.source_text, "{label}");
        } else {
            let roles = roles.unwrap_or_else(|| panic!("{label}: missing roles"));
            assert_eq!(roles.affected, case.subject.into(), "{label}");
            assert_eq!(roles.predicate, case.predicate.into(), "{label}");
            assert_eq!(roles.actor, case.explicit_agent.map(Into::into), "{label}");
            assert_eq!(automatic.track, TranslationTrack::VariantRule, "{label}");
            assert!(automatic.unknown.is_empty(), "{label}");
            match label.as_str() {
                "CDC-SUP-01" => {
                    assert_eq!(roles.mode, EnglishPassiveMode::Obligation);
                    assert!(automatic.target_text.ends_with("申請截止時提交。"));
                }
                "PASS-DRAFT-11" => assert_eq!(automatic.target_text, "首批 NNL 於 1964 年指定。"),
                _ => {}
            }
        }
    }
}

fn slice(text: &str, span: Span) -> String {
    text.chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

#[test]
fn passive_whole_role_terms_preserve_direction_and_location() {
    let source = "A warning is used for conditions posing a threat to life or property. A Severe Thunderstorm Watch is issued by the Storm Prediction Center in Norman, Oklahoma.";
    let mut glossary = TranslationGlossary::new();
    let term = |surface: &str, target: &str| GlossaryEntry {
        canonical: surface.into(),
        surfaces: vec![surface.into()],
        targets: [(TargetVariant::ZhHant, target.into())].into(),
        ..GlossaryEntry::default()
    };
    glossary
        .actors
        .push(term("the Storm Prediction Center", "指定預報中心"));
    glossary
        .objects
        .push(term("A Severe Thunderstorm Watch", "指定雷暴監視通報"));
    let output = translate(source, None, &glossary);
    assert!(
        output
            .target_text
            .ends_with("指定雷暴監視通報由奧克拉荷馬州諾曼市的指定預報中心發布。")
    );
    assert_eq!(output.glossary_hits.len(), 2);
    for hit in &output.glossary_hits {
        let (original, target) = match hit.kind {
            GlossaryKind::Actor => ("the Storm Prediction Center", "指定預報中心"),
            GlossaryKind::Object => ("A Severe Thunderstorm Watch", "指定雷暴監視通報"),
            kind => panic!("unexpected role: {kind:?}"),
        };
        assert_eq!(hit.sentence, Some(1));
        assert_eq!(slice(source, hit.source_span), original);
        assert_eq!(slice(&output.target_text, hit.target_span), target);
    }
}
