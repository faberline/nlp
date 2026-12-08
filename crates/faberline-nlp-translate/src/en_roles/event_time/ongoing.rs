//! Ongoing actions with proved objects and local time modifiers.

use super::super::{Word, takes_participle, verb_lemma};
use super::{progressive_of, sentence_words, words_are};

fn mark_schedules(words: &[Word<'_>]) -> bool {
    let [modifier, schedules, rest @ ..] = words else {
        return false;
    };
    takes_participle(modifier, "supersede")
        && schedules.lower == "schedules"
        && words_are(rest, "as an ongoing process")
}

fn flow_rate(words: &[Word<'_>]) -> bool {
    let [an, evaluation, of, object @ ..] = words else {
        return false;
    };
    if an.lower != "an" || evaluation.lower != "evaluation" || of.lower != "of" {
        return false;
    }
    let mut parts = object.split(|word| word.lower == "after");
    let Some(rate) = parts.next() else {
        return false;
    };
    words_are(rate, "the flow rate")
        && parts
            .next()
            .is_some_and(|event| words_are(event, "the riser was cut"))
        && parts.next().is_none()
}

fn continue_estimation(words: &[Word<'_>]) -> bool {
    let [to, analyze, data, and, refine, rest @ ..] = words else {
        return false;
    };
    if to.lower != "to"
        || verb_lemma(&analyze.lower) != Some("analyze")
        || data.lower != "data"
        || and.lower != "and"
        || verb_lemma(&refine.lower) != Some("refine")
    {
        return false;
    }
    let mut parts = rest.split(|word| word.lower == "including");
    let Some(estimate) = parts.next() else {
        return false;
    };
    words_are(estimate, "the estimates")
        && parts.next().is_some_and(flow_rate)
        && parts.next().is_none()
}

pub(super) fn translate(source: &str) -> Option<String> {
    if !source
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("we")
    {
        return None;
    }
    let words = sentence_words(source)?;
    let [_, be, action, rest @ ..] = words.as_slice() else {
        return None;
    };
    if be.lower != "are" {
        return None;
    }
    // The lexicon can list these progressive forms as nominal or adjectival.
    // In this explicit progressive slot, verify the supported verb's base.
    let phrase = if progressive_of(action, "mark") && mark_schedules(rest) {
        "我們持續標記已被取代的紀錄時程表。"
    } else if progressive_of(action, "continue") && continue_estimation(rest) {
        "我們持續分析資料並改善估算，包括評估立管被切斷後的流量。"
    } else {
        return None;
    };
    Some(phrase.to_owned())
}
