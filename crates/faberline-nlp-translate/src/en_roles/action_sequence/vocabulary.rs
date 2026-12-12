use super::super::{Word, verb_lemma};

fn words_are(arguments: &[Word<'_>], phrase: &str) -> bool {
    arguments
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

pub(super) fn render(verb: &Word<'_>, arguments: &[Word<'_>]) -> Option<String> {
    let action = match verb_lemma(&verb.lower)? {
        "pull" if words_are(arguments, "off to the side of the road") => "把車停到路邊",
        "investigate" if words_are(arguments, "the weather situation") => "查看天氣情況",
        "plan" if words_are(arguments, "your course of action") => "規劃接下來的行動",
        "draw" | "pour" if words_are(arguments, "off the clear water") => "取出清水",
        "follow" if words_are(arguments, "the steps below") => "依照下列步驟處理",
        _ => return None,
    };
    Some(action.to_owned())
}
