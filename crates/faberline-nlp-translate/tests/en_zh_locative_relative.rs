use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::{
    TargetVariant, TranslateOptions, TranslatedDocument, TranslationGlossary, TranslationTrack,
    analyze_and_translate,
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
}

fn translate(source: &str, hint: Option<TargetVariant>) -> TranslatedDocument {
    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    options.source_hint = hint;
    analyze_and_translate(
        source,
        &options,
        &TranslationGlossary::new(),
        None,
        Backend::Onnx,
    )
    .unwrap()
}

#[test]
fn place_relatives_keep_the_shared_visitor_and_scope() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/locative_relatives_v1.json")).unwrap();
    assert_eq!(fixture.cases.len(), 2);
    for case in fixture.cases {
        let expected = match case.id.as_str() {
            "WHERE-NPS-CENTER" => "遊客中心是遊客可以與保育員交談、取得地圖和使用廁所的地方。",
            "WHERE-NPS-EXCEPTION" => "除參加導覽行程外，這是遊客在園區內唯一能看到崖壁民居的地點。",
            _ => panic!("unexpected public case {}", case.id),
        };
        let result = translate(&case.source_text, None);
        assert_eq!(
            result,
            translate(&case.source_text, Some(TargetVariant::EnUs))
        );
        assert_eq!(result.track, TranslationTrack::VariantRule);
        assert!(result.unknown.is_empty());
        assert_eq!(result.target_text, expected);
        let [sentence] = result.sentences.as_slice() else {
            panic!("expected one sentence")
        };
        assert_eq!(
            sentence.source_span,
            Span {
                start_char: 0,
                end_char: case.source_text.chars().count()
            },
        );
        assert_eq!(
            sentence.target_span,
            Span {
                start_char: 0,
                end_char: expected.chars().count()
            },
        );

        let negative = case.source_text.replacen(" can ", " cannot ", 1);
        assert_eq!(translate(&negative, None).target_text, negative);
    }
}
