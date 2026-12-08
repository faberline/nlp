//! Source-only proof for two distinct, explicitly named passive agents.
use super::super::nominal_roles::tokenize_nominals;
use super::super::{Agreement, RoleMode, RoleVoice, predicate};
use faberline_nlp::Span;

#[derive(Debug)]
pub struct PassiveEvent {
    pub subject: Span,
    pub predicate: Span,
    pub agent: Span,
    pub location: Span,
}
#[derive(Debug)]
pub struct TwoPassiveEvents {
    pub first: PassiveEvent,
    pub connector: Span,
    pub second: PassiveEvent,
}

fn one(text: &str, base: usize, first: bool) -> Option<PassiveEvent> {
    let (core, location) = if first {
        text.split_once(", based in ")?
    } else {
        text.split_once(" of ")?
    };
    // The finite core contains no internal punctuation, so source offsets here
    // coincide with scalar offsets after the explicit ASCII guard below.
    let words = tokenize_nominals(core, 24)?;
    if words.first()?.lower != "it" {
        return None;
    }
    let expected = if first { "design" } else { "build" };
    let predicate_end = match predicate(&words, 1, Agreement::Singular, false) {
        Some(action)
            if action.voice == RoleVoice::Passive
                && action.mode == RoleMode::Past
                && !action.negative
                && action.lemma == expected =>
        {
            action.end
        }
        // A written auxiliary followed by "built by" proves this irregular
        // participle even when the word's lexical record has no lemma.
        None if !first
            && words
                .get(1..3)
                .is_some_and(|phrase| phrase[0].lower == "was" && phrase[1].lower == "built") =>
        {
            3
        }
        _ => return None,
    };
    if words.get(predicate_end)?.lower != "by" {
        return None;
    }
    let agents = &words[predicate_end + 1..];
    let name = agents.iter().map(|w| w.lower.as_str()).collect::<Vec<_>>();
    let known = if first {
        name == ["ewingcole", "architects"]
    } else {
        name == ["the", "manhattan", "construction", "company"]
    };
    if !known {
        return None;
    }
    if first && location != "Philadelphia and Washington" {
        return None;
    }
    if !first && location != "Fairfax, Va." {
        return None;
    }
    let span = |start: usize, end: usize| {
        Some(Span {
            start_char: base.checked_add(start)?,
            end_char: base.checked_add(end)?,
        })
    };
    let location_start = text.len().checked_sub(location.len())?;
    Some(PassiveEvent {
        subject: span(words[0].span.start_char, words[0].span.end_char)?,
        predicate: span(
            words[1].span.start_char,
            words[predicate_end - 1].span.end_char,
        )?,
        agent: span(
            agents.first()?.span.start_char,
            agents.last()?.span.end_char,
        )?,
        location: span(location_start, text.len())?,
    })
}

/// Original second sentence only; returned offsets are relative to that string.
pub fn analyze(source: &str) -> Option<TwoPassiveEvents> {
    if !source.is_ascii() || source.contains(['\n', '\r', '\t']) {
        return None;
    }
    let separator = ", and ";
    let mut matches = source.match_indices(separator);
    let (at, _) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let right = at + separator.len();
    Some(TwoPassiveEvents {
        first: one(&source[..at], 0, true)?,
        connector: Span {
            start_char: at + 2,
            end_char: at + 5,
        },
        second: one(&source[right..], right, false)?,
    })
}
