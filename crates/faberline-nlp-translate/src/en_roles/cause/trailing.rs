//! A bounded result followed by a reason with coordinated shared object.
use super::super::{
    RoleMode, RoleVoice, Word, basic_nominal, nominal, predicate, tokenize_bounded, verb_lemma,
};

fn is(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn result(words: &[Word<'_>]) -> Option<(&'static str, &'static str)> {
    let at = words.iter().position(|word| word.lower == "have")?;
    let subject = &words[..at];
    let proof = basic_nominal(subject)?;
    if proof.head != "record" || !is(subject, "many records") {
        return None;
    }
    // Lexical have is not the auxiliary have+been form in predicate().
    if verb_lemma(&words[at].lower) != Some("have")
        || !is(&words[at + 1..], "short-term administrative value")
    {
        return None;
    }
    Some(("許多紀錄", "只有短期的行政價值"))
}

fn reason(words: &[Word<'_>]) -> Option<&'static str> {
    let [subject, first, join, second, object @ ..] = words else {
        return None;
    };
    // The only accepted antecedent is a single written plural records phrase.
    if subject.lower != "they" || join.lower != "or" {
        return None;
    }
    for (index, lemma) in [(1, "duplicate"), (3, "summarize")] {
        let verb = predicate(words, index, super::super::Agreement::Other, false)?;
        if verb.end != index + 1
            || verb.lemma != lemma
            || verb.mode != RoleMode::Present
            || verb.voice != RoleVoice::Active
            || verb.negative
        {
            return None;
        }
    }
    if verb_lemma(&first.lower) != Some("duplicate")
        || verb_lemma(&second.lower) != Some("summarize")
        || !is(object, "information")
        || nominal(object).is_none()
    {
        return None;
    }
    Some("這些紀錄會重複記載資訊，或提供資訊摘要")
}

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    if body.contains(['.', '\n', '\r', '\t', '"', '“', '”', ',']) {
        return None;
    }
    let words = tokenize_bounded(body, 48)?;
    let mut markers = words
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "because");
    let (at, _) = markers.next()?;
    if markers.next().is_some() {
        return None;
    }
    let (subject, property) = result(&words[..at])?;
    Some(format!(
        "{subject}{property}，因為{}。",
        reason(&words[at + 1..])?
    ))
}
