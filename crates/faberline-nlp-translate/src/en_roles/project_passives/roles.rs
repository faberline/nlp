//! Source-only proof for two distinct, explicitly named passive agents.
use super::super::nominal_roles::tokenize_nominals;
use super::super::{Agreement, RoleMode, coordinated_passive, nominal};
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
    let head = coordinated_passive::written_head(&words, 1, Agreement::Singular)?;
    if head.mode != RoleMode::Past || head.lemma != expected {
        return None;
    }
    let predicate_end = head.end;
    let actor = coordinated_passive::actor(&words[predicate_end..])?;
    let location_proved = if first {
        let (left, right) = location.split_once(" and ")?;
        named_place(left) && named_place(right)
    } else {
        let (city, state) = location.split_once(", ")?;
        state == "Va." && named_place(city)
    };
    if !location_proved {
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
        agent: span(actor.start_char, actor.end_char)?,
        location: span(location_start, text.len())?,
    })
}

fn named_place(source: &str) -> bool {
    tokenize_nominals(source, 8).is_some_and(|words| {
        words
            .iter()
            .all(|word| word.original.as_bytes()[0].is_ascii_uppercase() && !word.possessive)
            && nominal(&words).is_some()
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
