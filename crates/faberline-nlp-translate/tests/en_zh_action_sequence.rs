use faberline_nlp::doc::model::Backend;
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
}

fn case(data: &str, id: &str) -> String {
    serde_json::from_str::<Fixture>(data)
        .unwrap()
        .cases
        .into_iter()
        .find(|case| case.id == id)
        .unwrap_or_else(|| panic!("Missing public case {id}"))
        .source_text
}

fn adopted(id: &str) -> String {
    case(include_str!("data/en_zh/sequential_actions_v1.json"), id)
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

fn complete(source: &str) -> TranslatedDocument {
    let glossary = TranslationGlossary::new();
    let automatic = translate(source, None, &glossary);
    let explicit = translate(source, Some(TargetVariant::EnUs), &glossary);
    assert_eq!(
        serde_json::to_value(&automatic).unwrap(),
        serde_json::to_value(&explicit).unwrap()
    );
    assert_eq!(automatic.track, TranslationTrack::VariantRule);
    assert!(automatic.unknown.is_empty());
    automatic
}

#[test]
fn keeps_the_first_action_before_each_following_action() {
    let nws = case(
        include_str!("data/en_zh/broad_comparison_v1.json"),
        "NWS-LINK-THEN",
    );
    assert_eq!(
        complete(&nws).target_text,
        "先把車停到路邊，再查看天氣情況並規劃接下來的行動。"
    );

    let nps = adopted("SEQ-ACT-NPS-WALK-01");
    assert_eq!(
        complete(&nps).target_text,
        "先選一個方向步行約 15 分鐘，再轉身掉頭。"
    );
    let two = nps.replace(
        "turn around.",
        "turn around and walk in one direction for 5 minutes.",
    );
    assert!(
        complete(&two)
            .target_text
            .ends_with("再轉身掉頭並朝一個方向步行5 分鐘。")
    );
}

#[test]
fn keeps_a_condition_and_an_alternative_within_the_three_sentence_procedure() {
    let water = adopted("SEQ-ACT-CDC-WATER-01");
    let output = complete(&water);
    assert_eq!(output.sentences.len(), 3);
    let target = output.target_text;
    assert!(target.contains("混濁") && target.contains("廚房紙巾") && target.contains("咖啡濾紙"));
    assert!(target.contains("沉澱") && target.contains("下列步驟"));
    assert!(!target.contains("煮沸"));
}

#[test]
fn leaves_conditional_then_and_unproved_context_on_the_previous_path() {
    let glossary = TranslationGlossary::new();
    for control in [
        adopted("SEQ-ACT-USGS-THEN-CONTROL-01"),
        "Another option is to let it settle.".to_owned(),
        adopted("SEQ-ACT-CDC-WATER-01").replacen(". Another", ".\n\nAnother", 1),
    ] {
        assert_eq!(translate(&control, None, &glossary).target_text, control);
    }

    let mut glossary = TranslationGlossary::new();
    glossary.objects.push(GlossaryEntry {
        canonical: "coffee filter".to_owned(),
        surfaces: vec!["coffee filter".to_owned()],
        targets: [(TargetVariant::ZhHant, "指定濾紙".to_owned())].into(),
        ..GlossaryEntry::default()
    });
    let water = adopted("SEQ-ACT-CDC-WATER-01");
    let locked = translate(&water, None, &glossary);
    assert_ne!(locked.track, TranslationTrack::VariantRule);
    assert_eq!(locked.glossary_hits.len(), 1);
    assert!(locked.target_text.contains("指定濾紙"));
}
