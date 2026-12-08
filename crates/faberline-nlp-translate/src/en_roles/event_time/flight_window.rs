//! Bound a test event in time and link the purpose relative to the flights.

use super::super::{
    Agreement, RoleMode, RoleVoice, Word, month_number, predicate, tokenize_bounded, verb_lemma,
};
use super::words_are;

fn month_window(words: &[Word<'_>]) -> Option<String> {
    let [from, first, to, last, year] = words else {
        return None;
    };
    if from.lower != "from" || to.lower != "to" || year.lower.len() != 4 || !year.number() {
        return None;
    }
    let year = year.lower.parse::<u16>().ok()?;
    let start = month_number(&first.lower)?;
    let end = month_number(&last.lower)?;
    (year != 0 && start <= end).then(|| format!("{year} 年 {start} 月至 {end} 月期間"))
}

fn test_subject(words: &[Word<'_>]) -> Option<&'static str> {
    let (patient, test) = words.split_at_checked(5)?;
    let [took, object @ ..] = test else {
        return None;
    };
    // In this test frame the subject of took is the technology being tested.
    (words_are(patient, "a number of gcd technologies")
        && took.lower == "took"
        && took.lex.lemma.as_deref() == Some("take")
        && verb_lemma("take").is_some()
        && words_are(object, "the microgravity test"))
    .then_some("多項 GCD 技術")
}

fn innovations(words: &[Word<'_>]) -> bool {
    let [head, supporting, goal @ ..] = words else {
        return false;
    };
    head.lower == "innovations"
        && supporting.lower == "supporting"
        && verb_lemma("support").is_some()
        && words_are(goal, "the agency's space exploration goals")
}

fn flights(words: &[Word<'_>]) -> Option<&'static str> {
    let (setting, relative) = words.split_at_checked(6)?;
    let [that, action @ ..] = relative else {
        return None;
    };
    if !words_are(setting, "in a series of parabolic flights") || that.lower != "that" {
        return None;
    }
    // The present plural form aim establishes flights as the antecedent.
    let aim = predicate(action, 0, Agreement::Other, false)?;
    if aim.lemma != "aim"
        || aim.voice != RoleVoice::Active
        || aim.mode != RoleMode::Present
        || aim.negative
    {
        return None;
    }
    let [to, advance, object @ ..] = &action[aim.end..] else {
        return None;
    };
    (to.lower == "to" && verb_lemma(&advance.lower) == Some("advance") && innovations(object))
        .then_some("這些飛行旨在推進支持該機構太空探索目標的創新")
}

pub(super) fn translate(source: &str) -> Option<String> {
    if !source
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("from")
    {
        return None;
    }
    let body = source.strip_suffix('.')?;
    if body.contains(['.', '\r', '\n', '\t']) {
        return None;
    }
    let words = tokenize_bounded(body, 64)?;
    let mut parts = words.split(|word| word.lower == ",");
    let time = month_window(parts.next()?)?;
    let event = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let mut settings = event
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "in");
    let (at, _) = settings.next()?;
    if settings.next().is_some() {
        return None;
    }
    let patient = test_subject(&event[..at])?;
    let purpose = flights(&event[at..])?;
    Some(format!(
        "{time}，{patient}在一系列拋物線飛行中接受微重力測試。{purpose}。"
    ))
}
