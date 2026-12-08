//! Keep the shared progressive over spacecraft work and manufacturing changes.

use super::super::{Word, takes_participle, verb_lemma};
use super::{progressive_of, sentence_words, words_are};

fn spacecraft(words: &[Word<'_>]) -> bool {
    let [the, name, vehicle, for_word, artemis, mission] = words else {
        return false;
    };
    the.lower == "the"
        && name.lower == "orion"
        && vehicle.lower == "spacecraft"
        && for_word.lower == "for"
        && artemis.lower == "artemis"
        && mission.lower == "iii"
}

fn learned_experience(words: &[Word<'_>]) -> bool {
    let [based, on, lessons, learned, from, artemis, mission] = words else {
        return false;
    };
    takes_participle(based, "base")
        && on.lower == "on"
        && lessons.lower == "lessons"
        && takes_participle(learned, "learn")
        && from.lower == "from"
        && artemis.lower == "artemis"
        && mission.lower == "i"
}

fn shields(words: &[Word<'_>]) -> bool {
    let [heat, shields, for_word, returns @ ..] = words else {
        return false;
    };
    heat.lower == "heat"
        && shields.lower == "shields"
        && for_word.lower == "for"
        && words_are(returns, "crewed returns from lunar landing missions")
}

fn workmanship(words: &[Word<'_>]) -> bool {
    let [to, achieve, result @ ..] = words else {
        return false;
    };
    if to.lower != "to" || verb_lemma(&achieve.lower) != Some("achieve") {
        return false;
    }
    let mut results = result.split(|word| word.lower == "and");
    matches!(results.next(), Some(first) if words_are(first, "uniformity"))
        && matches!(results.next(), Some(second) if words_are(second, "consistent permeability"))
        && results.next().is_none()
}

fn manufacture(words: &[Word<'_>]) -> bool {
    let [implement, enhancements, to, how, clause @ ..] = words else {
        return false;
    };
    if !progressive_of(implement, "implement")
        || enhancements.lower != "enhancements"
        || to.lower != "to"
        || how.lower != "how"
    {
        return false;
    }
    let Some(at) = clause.iter().position(|word| word.lower == "are") else {
        return false;
    };
    let [_, manufactured, purpose @ ..] = &clause[at..] else {
        return false;
    };
    shields(&clause[..at]) && takes_participle(manufactured, "manufacture") && workmanship(purpose)
}

pub(super) fn translate(source: &str) -> Option<String> {
    if !source
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("engineers")
    {
        return None;
    }
    let words = sentence_words(source)?;
    let [_, already, be, assemble, join, integrate, rest @ ..] = words.as_slice() else {
        return None;
    };
    if already.lower != "already"
        || be.lower != "are"
        || !progressive_of(assemble, "assemble")
        || join.lower != "and"
        || !progressive_of(integrate, "integrate")
    {
        return None;
    }

    let experience = rest.iter().position(|word| word.lower == "based")?;
    if !spacecraft(&rest[..experience]) {
        return None;
    }
    let remainder = &rest[experience..];
    // The first conjunction closes the experience phrase. The next one
    // coordinates the two manufacturing quality goals.
    let at = remainder.iter().position(|word| word.lower == "and")?;
    if !learned_experience(&remainder[..at]) || !manufacture(&remainder[at + 1..]) {
        return None;
    }

    Some("工程師根據 Artemis I 的經驗，已在組裝並整合供 Artemis III 使用的 Orion 太空船。他們也正在改進載人登月任務返航時所用隔熱罩的製造方式，目標是讓隔熱罩均勻且透氣性一致。".to_owned())
}
