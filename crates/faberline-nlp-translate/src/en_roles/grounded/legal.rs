//! Typed authority and purpose spans in explicit English passive clauses.

use faberline_nlp::Span;

use super::super::{Nominal, Word, basic_nominal, coordinated, passive_tail, purpose, tokenize};
use super::{GroundedAdjunct, GroundedKind, kind, shifted, span};

#[derive(Clone, Copy)]
pub(super) enum Instrument {
    Resolution,
    PublicLaw,
}

pub(super) struct Field<'a> {
    pub text: &'a str,
    pub start: usize,
}

pub(super) struct Citation<'a> {
    pub kind: Instrument,
    pub congress: Field<'a>,
    pub number: Field<'a>,
    pub statute: Option<(Field<'a>, Field<'a>)>,
}

fn field(text: &str, start: usize, end: usize) -> Option<Field<'_>> {
    let value = text.get(start..end)?;
    (!value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()))
        .then_some(Field { text: value, start })
}

/// Parses a public law or resolution, with an optional volume and page pair.
pub(super) fn parse_authority(text: &str) -> Option<Citation<'_>> {
    let lower = text.to_ascii_lowercase();
    let intro = ["through ", "under "]
        .into_iter()
        .find(|prefix| lower.starts_with(prefix))?;
    let instrument = &lower[intro.len()..];
    let (kind, label) = [
        (Instrument::Resolution, "pub. res. "),
        (Instrument::Resolution, "public resolution "),
        (Instrument::PublicLaw, "pub. l. "),
        (Instrument::PublicLaw, "public law "),
    ]
    .into_iter()
    .find(|(_, label)| instrument.starts_with(label))?;
    let start = intro.len() + label.len();
    let start = start + usize::from(lower[start..].starts_with("no. ")) * "no. ".len();
    let (identifier, suffix) = lower[start..]
        .split_once(", ")
        .unwrap_or((&lower[start..], ""));
    let hyphen = identifier.find('-')?;
    let congress = field(text, start, start + hyphen)?;
    let number = field(text, start + hyphen + 1, start + identifier.len())?;
    let statute = if suffix.is_empty() {
        if start + identifier.len() != text.len() {
            return None;
        }
        None
    } else {
        let marker = " stat. ";
        let label_start = suffix.find(marker)?;
        let volume_start = start + identifier.len() + ", ".len();
        let page_start = volume_start + label_start + marker.len();
        Some((
            field(text, volume_start, volume_start + label_start)?,
            field(text, page_start, text.len())?,
        ))
    };
    Some(Citation {
        kind,
        congress,
        number,
        statute,
    })
}

fn nominal_chain<'a>(words: &'a [Word<'_>]) -> Option<Nominal<'a>> {
    let mut members = words.split(|word| word.lower == "of").map(basic_nominal);
    let head = members.next()??;
    members.all(|part| part.is_some()).then_some(head)
}

fn purpose_phrase(text: &str) -> bool {
    let Some(words) = tokenize(text) else {
        return false;
    };
    if purpose(&words) {
        return true;
    }
    let Some(marker) = words.windows(3).position(|slice| {
        slice[0].lower == "in" && slice[1].lower == "honor" && slice[2].lower == "of"
    }) else {
        return false;
    };
    if !purpose(&words[..marker]) {
        return false;
    }
    let described = &words[marker + 3..];
    let Some(comma) = described.iter().position(|word| word.lower == ",") else {
        return coordinated(described, nominal_chain).is_some();
    };
    let name = &described[comma + 1..];
    coordinated(&described[..comma], nominal_chain).is_some()
        && name.len() >= 2
        && basic_nominal(name).is_some()
        && name
            .iter()
            .all(|word| word.original.as_bytes()[0].is_ascii_uppercase())
}

/// Uses the existing passive parser for the actor and date. The literal
/// authority and purpose each require an independent complete source span.
pub(super) fn passive_suffix(
    text: &str,
    offset: usize,
) -> Option<(Option<Span>, Vec<GroundedAdjunct>)> {
    let lower = text.to_ascii_lowercase();
    let start = if lower.starts_with("through ") || lower.starts_with("under ") {
        0
    } else {
        lower.find(" through ").or_else(|| lower.find(" under "))? + 1
    };
    let after = &text[start..];
    let (authority, ending) = match lower[start..].find(" to ") {
        Some(at) => (&after[..at], Some(&after[at + 1..])),
        None => (after, None),
    };
    parse_authority(authority)?;

    let prefix = text[..start].trim_end();
    let prefix = prefix.strip_suffix(',').unwrap_or(prefix).trim_end();
    let (actor, mut adjuncts) = if prefix.is_empty() {
        (None, Vec::new())
    } else {
        let words = tokenize(prefix)?;
        let proof = passive_tail(&words)?;
        (
            proof.actor.map(|value| shifted(value, offset)),
            proof
                .adjuncts
                .into_iter()
                .map(|item| GroundedAdjunct {
                    kind: kind(item.kind),
                    span: shifted(item.span, offset),
                })
                .collect(),
        )
    };
    if ending.is_some_and(|text| !purpose_phrase(text)) {
        return None;
    }
    adjuncts.push(GroundedAdjunct {
        kind: GroundedKind::Authority,
        span: span(offset + start, offset + start + authority.len()),
    });
    if let Some(ending) = ending {
        adjuncts.push(GroundedAdjunct {
            kind: GroundedKind::Purpose,
            span: span(offset + text.len() - ending.len(), offset + text.len()),
        });
    }
    Some((actor, adjuncts))
}
