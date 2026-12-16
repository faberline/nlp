//! The reporting place and the event place have separate roles.

use super::super::{RoleMode, RoleVoice, Word, nominal, predicate};
use super::terms;

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let (matrix, criterion_and_comparison) = split_at(words, "by")?;
    let data = displayed_data(matrix)?;
    let (criterion, comparison) = split_at(criterion_and_comparison, ",")?;
    let (classification, person) = residence_criterion(criterion)?;
    let (resident, event_place) = possible_difference(comparison, person)?;
    Some(format!(
        "{data}依{classification}呈現。{resident}未必就是{event_place}。"
    ))
}

fn displayed_data(words: &[Word<'_>]) -> Option<&'static str> {
    let start = words
        .iter()
        .position(|word| matches!(word.lower.as_str(), "is" | "are"))?;
    let source = &words[..start];
    let agreement = nominal(source)?.agreement;
    let verb = predicate(words, start, agreement, false)?;
    if verb.voice != RoleVoice::Passive
        || verb.mode != RoleMode::Present
        || verb.negative
        || verb.lemma != "display"
        || verb.end != words.len()
    {
        return None;
    }
    if words_are(source, "death data") {
        Some("死亡資料")
    } else {
        None
    }
}

fn residence_criterion<'a, 's>(words: &'a [Word<'s>]) -> Option<(&'static str, &'a [Word<'s>])> {
    let (unit, residence) = split_at(words, "of")?;
    if !words_are(unit, "the census tract location") && !words_are(unit, "the census tract") {
        return None;
    }
    let (residence, described_person) = split_at(residence, "of")?;
    if !words_are(residence, "the residence") {
        return None;
    }
    let (person, event) = split_at(described_person, "who")?;
    if !words_are(person, "the person") || !words_are(event, "died") {
        return None;
    }
    Some(("死亡者居住地所在的普查區", person))
}

fn possible_difference(
    words: &[Word<'_>],
    described_person: &[Word<'_>],
) -> Option<(&'static str, &'static str)> {
    let (comparison, event) = split_at(words, "where")?;
    let [which, modal, not, necessarily, copula, place @ ..] = comparison else {
        return None;
    };
    if which.lower != "which"
        || !matches!(modal.lower.as_str(), "might" | "may")
        || not.lower != "not"
        || necessarily.lower != "necessarily"
        || copula.lower != "be"
        || terms::location(place).is_none()
    {
        return None;
    }
    let (verb, subject) = event.split_last()?;
    if verb.lower != "died"
        || !subject
            .iter()
            .map(|word| &word.lower)
            .eq(described_person.iter().map(|word| &word.lower))
    {
        return None;
    }
    Some(("這個居住地", "死亡地點"))
}

fn split_at<'a, 's>(
    words: &'a [Word<'s>],
    marker: &str,
) -> Option<(&'a [Word<'s>], &'a [Word<'s>])> {
    let index = words.iter().position(|word| word.lower == marker)?;
    Some((&words[..index], &words[index + 1..]))
}

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}
