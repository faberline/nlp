//! Directives whose final list member carries its own passive requirement.

use super::super::{Agreement, Word, envelope, requirement::passive_relative, tokenize_bounded};
use super::words_are;

fn concern_modifier(word: &Word<'_>) -> Option<&'static str> {
    match word.lower.as_str() {
        "behavioral" | "behavioural" => Some("行為"),
        "clinical" => Some("臨床"),
        "psychosocial" => Some("心理社會"),
        _ => None,
    }
}

fn required_concern(words: &[Word<'_>]) -> Option<String> {
    let [
        any,
        other,
        first,
        comma1,
        second,
        comma2,
        or,
        third,
        head,
        relative @ ..,
    ] = words
    else {
        return None;
    };
    if any.lower != "any"
        || other.lower != "other"
        || comma1.lower != ","
        || comma2.lower != ","
        || or.lower != "or"
        || head.lower != "concerns"
        || !passive_relative(relative, Agreement::Other, "address")
    {
        return None;
    }

    let a = concern_modifier(first)?;
    let b = concern_modifier(second)?;
    let c = concern_modifier(third)?;
    if a == b || a == c || b == c {
        return None;
    }
    Some(format!("其他需要處理的{a}、{b}或{c}層面疑慮"))
}

fn care_topic(words: &[Word<'_>]) -> Option<&'static str> {
    let [modifier, head] = words else {
        return None;
    };
    match (modifier.lower.as_str(), head.lower.as_str()) {
        ("adherence", "barriers") => Some("依從治療的障礙"),
        ("risk", "behaviors" | "behaviours") => Some("風險行為"),
        ("disclosure", "issues") => Some("揭露問題"),
        ("housing", "issues") => Some("居住問題"),
        ("social", "issues") => Some("社會問題"),
        _ => None,
    }
}

pub(super) fn translate(source: &str) -> Option<String> {
    if !source
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("include")
    {
        return None;
    }
    let words = tokenize_bounded(source, 64)?;
    let [_, objects @ ..] = words.as_slice() else {
        return None;
    };
    if envelope(&words).end_char != source.strip_suffix('.').unwrap_or(source).chars().count() {
        return None;
    }

    let mut breaks = objects
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| words_are(pair, ", and"));
    let (at, _) = breaks.next()?;
    if at == 0 || breaks.next().is_some() {
        return None;
    }
    let final_topic = required_concern(&objects[at + 2..])?;
    let topics = objects[..at]
        .split(|word| word.lower == ",")
        .map(care_topic)
        .collect::<Option<Vec<_>>>()?;
    Some(format!("請納入{}，以及{final_topic}。", topics.join("、")))
}
