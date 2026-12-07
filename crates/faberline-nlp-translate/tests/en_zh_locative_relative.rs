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

#[test]
fn copular_place_proof_preserves_disjunction_and_excluded_locations() {
    use faberline_nlp_translate::en_roles::analyze_english_copular_location_relative;

    let data: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/locative_coverage_v1.json")).unwrap();
    assert_eq!(data["status"], "independently_adopted");
    let cases = data["cases"].as_array().unwrap();
    let target = cases
        .iter()
        .find(|case| case["id"] == "LOC-CENSUS-GROUP-QUARTERS-01")
        .unwrap();
    let source = target["source_text"].as_str().unwrap();
    let proof = analyze_english_copular_location_relative(source).unwrap();
    let checked_span = |span: Span, name: &str| {
        assert_eq!(
            span.start_char as u64,
            target["source_spans"][name]["start"].as_u64().unwrap()
        );
        assert_eq!(
            span.end_char as u64,
            target["source_spans"][name]["end"].as_u64().unwrap()
        );
    };
    checked_span(proof.matrix_subject, "subject");
    checked_span(proof.copula, "copula");
    checked_span(proof.location, "location_head");
    checked_span(proof.subject, "relative_subject");
    let action = &proof.actions;
    assert_eq!(action.len(), 2);
    checked_span(
        Span {
            start_char: action[0].predicate.start_char,
            end_char: action[1].predicate.end_char,
        },
        "relative_predicate",
    );
    assert_eq!(
        action
            .iter()
            .map(|verb| verb.lemma.as_str())
            .collect::<Vec<_>>(),
        ["live", "stay"]
    );
    let slice = |span: Span| {
        source
            .chars()
            .skip(span.start_char)
            .take(span.end_char - span.start_char)
            .collect::<String>()
    };
    assert_eq!(slice(proof.join.unwrap()), "or");
    let exclusion = proof.exclusion.unwrap();
    checked_span(exclusion.span, "exclusion");
    assert_eq!(
        exclusion
            .members
            .iter()
            .copied()
            .map(slice)
            .collect::<Vec<_>>(),
        ["the usual house", "apartment", "mobile home"]
    );
    let result = translate(source, None);
    assert_eq!(result, translate(source, Some(TargetVariant::EnUs)));
    assert_eq!(result.track, TranslationTrack::VariantRule);
    assert!(result.unknown.is_empty());
    assert_eq!(
        result.target_text,
        target["reference_zh_Hant"].as_str().unwrap()
    );

    let control = cases
        .iter()
        .find(|case| case["id"] == "LOC-CDC-WHERE-COMPLEMENT-CONTROL")
        .unwrap();
    let source = control["source_text"].as_str().unwrap();
    assert!(analyze_english_copular_location_relative(source).is_none());
    assert_eq!(translate(source, None).target_text, source);
}
