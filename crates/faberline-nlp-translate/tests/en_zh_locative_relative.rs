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

#[test]
fn place_roles_transfer_across_source_domains() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/locative_transfer_v1.json")).unwrap();
    assert_eq!(fixture.cases.len(), 3);
    for case in fixture.cases {
        let (expected, track) = match case.id.as_str() {
            "LOC-USGS-SURFACE-WATER-01" => (
                "水以泉水、滲水、沼澤或湖泊的形式出現在地表的區域，顯示有地下水。不過，地下水量未必多，水質也未必適合使用。",
                TranslationTrack::VariantRule,
            ),
            "LOC-CDC-RESIDENCE-VS-DEATH-01" => (
                "死亡資料依死亡者居住地所在的普查區呈現。這個居住地未必就是死亡地點。",
                TranslationTrack::VariantRule,
            ),
            "LOC-USGS-MAP-SHOW-WHERE-CONTROL" => {
                (case.source_text.as_str(), TranslationTrack::Passthrough)
            }
            _ => panic!("unexpected public case {}", case.id),
        };
        let result = translate(&case.source_text, None);
        assert_eq!(
            result,
            translate(&case.source_text, Some(TargetVariant::EnUs))
        );
        assert_eq!(result.track, track, "{}", case.id);
        assert_eq!(result.target_text, expected, "{}", case.id);
        if track == TranslationTrack::VariantRule {
            assert!(result.unknown.is_empty(), "{}", case.id);
        }
    }
}

#[test]
fn unknown_evidence_and_a_different_person_keep_the_existing_path() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/locative_transfer_v1.json")).unwrap();
    for case in fixture.cases {
        let control = match case.id.as_str() {
            "LOC-USGS-SURFACE-WATER-01" => case.source_text.replace("reflect", "cause"),
            "LOC-CDC-RESIDENCE-VS-DEATH-01" => case
                .source_text
                .replace("where the person", "where another person"),
            _ => continue,
        };
        assert_eq!(translate(&control, None).target_text, control);
    }
}
