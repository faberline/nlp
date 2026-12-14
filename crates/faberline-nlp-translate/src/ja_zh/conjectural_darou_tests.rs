use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
use faberline_nlp::doc::model::Backend;

fn translate(source: &str, target: TargetVariant) -> String {
    analyze_and_translate(
        source,
        &TranslateOptions::new(target),
        &TranslationGlossary::new(),
        None,
        Backend::Onnx,
    )
    .expect("translate Japanese without a model")
    .target_text
}

#[test]
fn conjecture_statements_keep_polarity_and_do_not_become_questions() {
    for (source, expected) in [
        ("彼は明日来るのだろう。", "他明天大概會來吧。"),
        ("彼は明日来るだろう", "他明天大概會來吧。"),
        ("彼は明日来るでしょう。", "他明天大概會來吧。"),
        ("彼は明日来ないでしょう。", "他明天大概不會來吧。"),
        ("彼にも何か理由があるのだろう。", "他大概也有什麼理由吧。"),
    ] {
        assert_eq!(translate(source, TargetVariant::ZhHant), expected, "{source}");
    }
}

#[test]
fn conjectural_questions_and_plain_questions_keep_their_question_scope() {
    for (source, expected) in [
        ("彼は明日来るだろうか？", "他明天會來嗎？"),
        ("あれは何かの冗談だろうか？", "那是什麼玩笑嗎？"),
        ("「私に話があるのでしょう？」", "「你有話要跟我說吧？」"),
        ("彼は明日来るか？", "他明天來嗎？"),
    ] {
        assert_eq!(translate(source, TargetVariant::ZhHant), expected, "{source}");
    }
}

#[test]
fn causal_node_and_nonterminal_conjecture_do_not_take_a_final_modal() {
    let causal = translate("彼が来るので、私は帰る。", TargetVariant::ZhHant);
    assert!(!causal.contains("大概") && !causal.contains("吧？"), "{causal}");

    let continuing = translate("彼は明日来るだろうと思う。", TargetVariant::ZhHant);
    assert!(!continuing.ends_with("吧。"), "{continuing}");
}

#[test]
fn simplified_chinese_does_not_receive_the_hant_modal_rule() {
    let translated = translate("彼は明日来るでしょう。", TargetVariant::ZhHans);
    assert!(!translated.contains("吧"), "{translated}");
}
