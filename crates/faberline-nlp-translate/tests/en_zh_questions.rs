use faberline_nlp::{Span, doc::model::Backend};
use faberline_nlp_translate::en_roles::{
    QuestionAdjunctKind, QuestionKind, analyze_english_question,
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
}

fn case(id: &str) -> Case {
    [
        include_str!("data/en_zh/compositional_questions_v1.json"),
        include_str!("data/en_zh/question_boundaries_v1.json"),
        include_str!("data/en_zh/broad_comparison_v1.json"),
    ]
    .iter()
    .flat_map(|fixture| serde_json::from_str::<Fixture>(fixture).unwrap().cases)
    .find(|case| case.id == id)
    .unwrap_or_else(|| panic!("missing adopted case {id}"))
}

fn surface(source: &str, span: Span) -> String {
    source
        .chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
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
fn written_questions_account_for_each_part() {
    let source = case("QUESTION-DEV-01").source_text;
    let q = analyze_english_question(&source).unwrap();
    assert_eq!(q.kind, QuestionKind::Object);
    assert_eq!(surface(&source, q.interrogative.unwrap()), "What");
    assert_eq!(surface(&source, q.auxiliary), "may");
    assert_eq!(surface(&source, q.subject.unwrap()), "I");
    assert_eq!(surface(&source, q.action.unwrap()), "bring");
    assert!(q.theme.is_none());
    let [adjunct] = q.adjuncts.as_slice() else {
        panic!("expected one adjunct")
    };
    assert_eq!(adjunct.kind, QuestionAdjunctKind::Accompaniment);
    assert_eq!(surface(&source, adjunct.span), "with me");
    assert_eq!(surface(&source, q.punctuation), "?");

    let source = case("QUESTION-DEV-02").source_text;
    let q = analyze_english_question(&source).unwrap();
    assert_eq!(q.kind, QuestionKind::Definition);
    let choice = q.choice.unwrap();
    assert_eq!(surface(&source, choice.left), "Severe Thunderstorm");
    assert_eq!(surface(&source, choice.right), "Tornado");
    assert_eq!(surface(&source, choice.head), "Watch");
    assert_eq!(surface(&source, choice.connector), "or");

    let answer = case("GEN-REQ-01");
    let (source, _) = answer.source_text.split_once("? ").unwrap();
    let source = format!("{source}?");
    let q = analyze_english_question(&source).unwrap();
    assert_eq!(q.kind, QuestionKind::Subject);
    assert_eq!(surface(&source, q.interrogative.unwrap()), "Who");
    assert!(q.subject.is_none());
    assert_eq!(surface(&source, q.theme.unwrap()), "Medicare Part D");

    assert!(
        analyze_english_question("What may I not bring with me?")
            .unwrap()
            .negative
    );
    for invalid in [
        "What may me bring with me?",
        "What may I bring with me.?",
        "What may I bring with me.",
    ] {
        assert!(analyze_english_question(invalid).is_none(), "{invalid}");
    }
}

#[test]
fn adopted_questions_and_written_answers_keep_their_meaning() {
    let glossary = TranslationGlossary::new();
    for id in [
        "QUESTION-DEV-01",
        "QUESTION-DEV-02",
        "NOAA-QA-SCHOOL-01",
        "GEN-Q-02",
        "GEN-REQ-01",
        "NASA-QUESTION-MISSION",
    ] {
        let case = case(id);
        let source = &case.source_text;
        let auto = translate(source, None, &glossary);
        let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{id}"
        );
        let expected = match id {
            "NOAA-QA-SCHOOL-01" => {
                "我能為學校專題訪問 NOAA 的科學家嗎？NOAA 常有人來請專家回答學生的問題。"
            }
            "GEN-Q-02" => {
                "我能在護照受理機構辦理換發嗎？不可以。使用 DS-82 表格換發護照時，受理據點不會收件。"
            }
            "GEN-REQ-01" => {
                "哪些人可以參加 Medicare Part D？擁有 Original Medicare（Part A 或 Part B）的人都符合 Medicare 處方藥承保資格。"
            }
            "NASA-QUESTION-MISSION" => "NASA 的使命是什麼？",
            _ => &case.reference,
        };
        assert_eq!(auto.target_text, expected, "{id}");
        assert_eq!(auto.track, TranslationTrack::VariantRule, "{id}");
        assert!(auto.unknown.is_empty(), "{id}");
    }
}

#[test]
fn unsupported_cases_keep_existing_boundaries_and_term_locks() {
    let mut glossary = TranslationGlossary::new();
    for id in ["QUESTION-DEV-03", "QA-SUP-01", "QA-SUP-02"] {
        let case = case(id);
        let auto = translate(&case.source_text, None, &glossary);
        let explicit = translate(&case.source_text, Some(TargetVariant::EnUs), &glossary);
        assert_eq!(
            serde_json::to_value(&auto).unwrap(),
            serde_json::to_value(&explicit).unwrap(),
            "{id}"
        );
        assert_eq!(auto.target_text, case.source_text, "{id}");
    }
    let passport = case("GEN-Q-02").source_text;
    let separate = passport.replacen("? ", "?\n", 1);
    assert_eq!(translate(&separate, None, &glossary).target_text, separate);

    for mismatch in [
        passport.replace("DS-82", "DS-11"),
        passport.replace("will not take", "will take"),
        passport.replace("No.", "Yes."),
        case("GEN-REQ-01")
            .source_text
            .replace("Part A or Part B", "Part A and Part B"),
        case("GEN-REQ-01")
            .source_text
            .replace("prescription drug", "hospital and drug"),
    ] {
        assert_eq!(translate(&mismatch, None, &glossary).target_text, mismatch);
    }

    glossary.objects.push(GlossaryEntry {
        canonical: "acceptance facility".to_owned(),
        surfaces: vec!["acceptance facility".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定受理機構".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let translated = translate(&passport, None, &glossary);
    assert!(translated.target_text.contains("指定受理機構"));
    assert!(!translated.target_text.contains("不可以。"));
    assert_eq!(translated.glossary_hits.len(), 1);
}
