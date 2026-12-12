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

#[test]
fn conditional_relatives_keep_the_antecedent_and_explicit_limitation() {
    use faberline_nlp_translate::en_roles::analyze_english_copular_location_relative;

    let data: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/locative_conditional_v1.json")).unwrap();
    assert_eq!(data["status"], "independently_adopted");
    for case in data["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let source = case["source_text"].as_str().unwrap();
        let output = translate(source, None);
        assert_eq!(output, translate(source, Some(TargetVariant::EnUs)), "{id}");
        match id {
            "LOC-FEMA-NEIGHBORHOOD-MEETING-01" => {
                let proof = analyze_english_copular_location_relative(source).unwrap();
                let checked_span = |span: Span, name: &str| {
                    assert_eq!(
                        span.start_char as u64,
                        case["source_spans"][name]["start"].as_u64().unwrap()
                    );
                    assert_eq!(
                        span.end_char as u64,
                        case["source_spans"][name]["end"].as_u64().unwrap()
                    );
                };
                checked_span(proof.location, "location_head");
                checked_span(proof.area.unwrap(), "location_modifier");
                checked_span(proof.subject, "relative_subject");
                checked_span(proof.actions[0].predicate, "relative_predicate");
                let condition = proof.condition.unwrap();
                checked_span(condition.span, "condition");
                checked_span(condition.event, "condition_event");
                checked_span(condition.required_departure, "condition_need");
                assert_eq!(output.track, TranslationTrack::VariantRule);
                assert_eq!(
                    output.target_text,
                    "這是你住家附近的一處集合地點；如果發生火災或其他緊急狀況，而且你必須離家，同住者會在這裡會合。",
                );
                assert!(output.unknown.is_empty());
            }
            "LOC-NWS-PET-SHELTER-01" => {
                assert_eq!(output.track, TranslationTrack::VariantRule);
                assert_eq!(
                    output.target_text,
                    case["reference_zh_Hant"].as_str().unwrap()
                );
                assert!(output.unknown.is_empty());
                let elsewhere = source.replace("shelters only allow", "shelters do not allow");
                assert_eq!(translate(&elsewhere, None).target_text, elsewhere);
            }
            "LOC-NWS-WHERE-COMPLEMENT-CONTROL" => {
                assert_eq!(output.target_text, source);
                assert!(analyze_english_copular_location_relative(source).is_none());
            }
            _ => panic!("unexpected independently adopted case {id}"),
        }
    }
}

#[test]
fn health_relatives_keep_the_report_and_every_location_condition() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("data/en_zh/locative_health_v1.json")).unwrap();
    assert_eq!(data["status"], "independently_adopted");
    for case in data["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let source = case["source_text"].as_str().unwrap();
        let output = translate(source, None);
        assert_eq!(output, translate(source, Some(TargetVariant::EnUs)), "{id}");
        assert_eq!(
            output.target_text,
            case["reference_zh_Hant"].as_str().unwrap(),
            "{id}"
        );
        assert_eq!(output.track, TranslationTrack::VariantRule, "{id}");
        assert!(output.unknown.is_empty(), "{id}");
        let [sentence] = output.sentences.as_slice() else {
            panic!("{id} must stay one translation unit");
        };
        assert_eq!(
            sentence.source_span,
            Span {
                start_char: 0,
                end_char: source.chars().count()
            }
        );
        assert_eq!(
            sentence.target_span,
            Span {
                start_char: 0,
                end_char: output.target_text.chars().count()
            }
        );

        let unsupported = match id {
            "LOC-CDC-USUAL-CARE-01" => source.replace("sick and need care", "sick or need care"),
            "LOC-CDC-HUQ-DOCTORS-OFFICE-01" => {
                source.replace("your medical records", "other medical records")
            }
            _ => panic!("unexpected independently adopted case {id}"),
        };
        assert_eq!(translate(&unsupported, None).target_text, unsupported);
    }
}

#[test]
fn recommended_choices_keep_both_reasons_and_both_equipment_options() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("data/en_zh/locative_coverage_v1.json")).unwrap();
    let case = fixture
        .cases
        .iter()
        .position(|c| c.id == "LOC-USFA-SLEEPING-PLACE-01")
        .unwrap();
    let source = &fixture.cases[case].source_text;
    let result = translate(source, None);
    assert_eq!(result, translate(source, Some(TargetVariant::EnUs)));
    assert_eq!(result.track, TranslationTrack::VariantRule);
    assert!(result.unknown.is_empty());
    for phrase in [
        "可能致命",
        "沒有人能預知",
        "USFA 建議",
        "每戶住家",
        "每個有人睡覺的場所",
        "離子式與光電式兩種煙霧警報器",
        "或裝設含離子式與光電式感測器的雙感測器煙霧警報器",
    ] {
        assert!(result.target_text.contains(phrase), "{phrase}");
    }
    let missing_reason = source.replacen("and because", "except when", 1);
    assert_eq!(translate(&missing_reason, None).target_text, missing_reason);
}

#[test]
fn only_complete_scopes_turn_into_translations() {
    let data = include_str!("data/en_zh/locative_causal_choice_v1.json");
    let fixture: Fixture = serde_json::from_str(data).unwrap();
    assert_eq!(fixture.cases.len(), 3);
    for case in fixture.cases {
        let result = translate(&case.source_text, None);
        assert_eq!(
            result,
            translate(&case.source_text, Some(TargetVariant::EnUs))
        );
        let phrases = match case.id.as_str() {
            "LOC-HUD-SMOKE-POWER-CHOICE-01" => ["必須", "主要電源", "次要電源", "或（二）"],
            "LOC-NWS-GYX-ZONE-AVERAGE-LIMIT-01" => ["預報區", "多種地形", "平均", "特定地點"],
            "LOC-FAA-135-SIGNS-PLACARDS-BOTH-CONTROL-01" => {
                assert_eq!(result.track, TranslationTrack::Passthrough);
                continue;
            }
            _ => panic!("unexpected adopted case {}", case.id),
        };
        assert_eq!(result.track, TranslationTrack::VariantRule, "{}", case.id);
        assert!(result.unknown.is_empty(), "{}", case.id);
        for phrase in phrases {
            assert!(result.target_text.contains(phrase), "{} {phrase}", case.id);
        }
    }
}
