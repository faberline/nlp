use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{
    CalendarDate, EnglishEventTime, EventDate, ReferenceKind, RoleMode, Unit,
    analyze_english_event_time,
};
use faberline_nlp_translate::{
    GlossaryEntry, TargetVariant, TranslateOptions, TranslatedDocument, TranslationGlossary,
    TranslationTrack, analyze_and_translate,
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
    #[serde(rename = "reference_zh_Hant", alias = "runtime_reference_zh_Hant")]
    reference: String,
    #[serde(default, rename = "allowed_wording_zh_Hant")]
    allowed: Vec<String>,
}

#[derive(Deserialize)]
struct ReferenceAddendum {
    cases: Vec<Reference>,
}

#[derive(Deserialize)]
struct Reference {
    id: String,
    #[serde(rename = "reference_zh_Hant")]
    wording: String,
}

fn case(id: &str) -> Case {
    [
        include_str!("data/en_zh/event_time_v1.json"),
        include_str!("data/en_zh/broad_comparison_v1.json"),
    ]
    .iter()
    .flat_map(|fixture| serde_json::from_str::<Fixture>(fixture).unwrap().cases)
    .find(|row| row.id == id)
    .unwrap_or_else(|| panic!("missing adopted case {id}"))
}

fn surface(source: &str, span: Span) -> &str {
    assert!(source.is_ascii());
    &source[span.start_char..span.end_char]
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
fn minimum_bound_keeps_reference_distinct_from_matrix_event() {
    let nara = case("NARA-REQ-RETURN").source_text;
    let EnglishEventTime::MinimumLead(roles) = analyze_english_event_time(&nara).unwrap() else {
        panic!("expected a minimum lead time");
    };
    assert_eq!(surface(&nara, roles.subject), "Researchers");
    assert_eq!(surface(&nara, roles.predicate), "must return");
    assert_eq!(surface(&nara, roles.action), "return");
    assert_eq!(surface(&nara, roles.affected), "all records");
    assert_eq!(roles.mode, RoleMode::Must);
    assert!(!roles.negative);
    assert_eq!(roles.bound.value, 5);
    assert_eq!(roles.bound.unit, Unit::Minute);
    assert_eq!(surface(&nara, roles.bound.quantity), "five");
    assert_eq!(surface(&nara, roles.bound.connector), "prior to");
    assert_eq!(surface(&nara, roles.bound.reference), "closing");
    assert_eq!(roles.bound.reference_kind, ReferenceKind::Closing);

    let epa = case("EVENT-TIME-01").source_text;
    let EnglishEventTime::MinimumLead(roles) = analyze_english_event_time(&epa).unwrap() else {
        panic!("expected a permit deadline");
    };
    assert_eq!(surface(&epa, roles.subject), "All TWTDS");
    assert_eq!(
        surface(&epa, roles.subject_qualifier.unwrap()),
        "with a currently effective sewage sludge permit"
    );
    assert_eq!(surface(&epa, roles.affected), "a new application");
    assert_eq!(roles.bound.value, 180);
    assert_eq!(roles.bound.unit, Unit::Day);
    assert_eq!(roles.bound.reference_kind, ReferenceKind::PermitExpiration);
    assert_eq!(
        surface(&epa, roles.bound.reference),
        "the expiration date of their existing permit"
    );
}

#[test]
fn onset_keeps_written_date_precision_and_complete_activity() {
    let census = case("CENSUS-DATE-CANVASS").source_text;
    let EnglishEventTime::Onset(roles) = analyze_english_event_time(&census).unwrap() else {
        panic!("expected an onset");
    };
    assert_eq!(surface(&census, roles.onset), "began");
    assert_eq!(surface(&census, roles.action), "canvassing");
    assert_eq!(surface(&census, roles.affected), "the Nation");
    assert_eq!(surface(&census, roles.time), "on April 15, 1910");
    assert_eq!(
        roles.date,
        EventDate::Day(CalendarDate {
            month: 4,
            day: 15,
            year: Some(1910)
        })
    );
    assert!(roles.context.is_none());

    let fcc = case("EVENT-TIME-02").source_text;
    let EnglishEventTime::Onset(roles) = analyze_english_event_time(&fcc).unwrap() else {
        panic!("expected a data collection onset");
    };
    assert_eq!(
        surface(&fcc, roles.affected),
        "data on broadband services, along with local telephone service and mobile telephony service"
    );
    assert_eq!(surface(&fcc, roles.time), "in 2000");
    assert_eq!(roles.date, EventDate::Year(2000));
    assert_eq!(
        surface(&fcc, roles.context.unwrap()),
        "with the establishment of the FCC Form 477 data collection"
    );
}

#[test]
fn public_targets_translate_fully_in_both_source_modes() {
    let glossary = TranslationGlossary::new();
    let addendum = serde_json::from_str::<ReferenceAddendum>(include_str!(
        "data/en_zh/event_time_reference_addendum_v1.json"
    ))
    .unwrap();
    for id in [
        "NARA-REQ-RETURN",
        "CENSUS-DATE-CANVASS",
        "EVENT-TIME-01",
        "EVENT-TIME-02",
    ] {
        let row = case(id);
        let auto = translate(&row.source_text, None, &glossary);
        let explicit = translate(&row.source_text, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{id}"
        );
        if let Some(reference) = addendum.cases.iter().find(|case| case.id == id) {
            assert_eq!(auto.target_text, reference.wording, "{id}");
        } else {
            assert!(
                auto.target_text == row.reference || row.allowed.contains(&auto.target_text),
                "{id}: {}",
                auto.target_text
            );
        }
        assert_eq!(auto.track, TranslationTrack::VariantRule, "{id}");
        assert!(auto.unknown.is_empty(), "{id}");
    }
}

#[test]
fn unsupported_constraints_and_locks_keep_other_routes_available() {
    let mut glossary = TranslationGlossary::new();
    let nara = case("NARA-REQ-RETURN").source_text;
    let census = case("CENSUS-DATE-CANVASS").source_text;
    for source in [
        case("EVENT-TIME-03").source_text,
        nara.replace("at least", "at most"),
        nara.replace("prior to", "after"),
        census.replace("April 15", "April 31"),
    ] {
        assert!(analyze_english_event_time(&source).is_none(), "{source}");
        assert_eq!(translate(&source, None, &glossary).target_text, source);
    }
    let varied = nara.replace("five minutes prior to", "six days before");
    assert_eq!(
        translate(&varied, None, &glossary).target_text,
        "研究者必須在閉館前至少六天交還所有檔案。"
    );

    glossary.objects.push(GlossaryEntry {
        canonical: "records".to_owned(),
        surfaces: vec!["records".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定檔案".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let translated = translate(&nara, None, &glossary);
    assert_ne!(translated.track, TranslationTrack::VariantRule);
    assert_eq!(translated.glossary_hits.len(), 1);
    assert!(translated.target_text.contains("指定檔案"));
}
