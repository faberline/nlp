//! Preserves an unwritten actor and attaches location and time to the transport.

use faberline_nlp::Span;

use super::super::{
    RoleMode, RoleVoice, Word, envelope, nominal,
    nominal_roles::{analyze_english_nominal, tokenize_nominals},
    part, predicate,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassiveDestinationRoles {
    pub affected: Span,
    pub predicate: Span,
    pub actor: Option<Span>,
    pub destination: Span,
    pub near: Span,
    pub after: Span,
}

pub fn analyze(source: &str) -> Option<PassiveDestinationRoles> {
    if !source.ends_with('.') {
        return None;
    }
    let words = tokenize_nominals(source, 48)?;
    let mut candidates = (1..words.len()).filter_map(|start| at(source, &words, start));
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn at(source: &str, words: &[Word<'_>], start: usize) -> Option<PassiveDestinationRoles> {
    let subject = nominal(&words[..start])?;
    let verb = predicate(words, start, subject.agreement, false)?;
    if verb.voice != RoleVoice::Passive
        || verb.mode != RoleMode::Past
        || verb.negative
        || verb.lemma != "transport"
    {
        return None;
    }
    let [to, remainder @ ..] = &words[verb.end..] else {
        return None;
    };
    if to.lower != "to" {
        return None;
    }
    let near_at = remainder.iter().position(|word| word.lower == "near")?;
    let time_at = remainder.iter().position(|word| word.lower == "as")?;
    if near_at == 0 || time_at <= near_at {
        return None;
    }

    let affected = envelope(&words[..start]);
    let destination = envelope(&remainder[..near_at]);
    let item = analyze_english_nominal(source, affected)?;
    let place = analyze_english_nominal(source, destination)?;
    if item.members.len() != 1 || place.members.len() != 1 {
        return None;
    }

    let [_, spatial @ ..] = &remainder[near_at..time_at] else {
        return None;
    };
    nominal(spatial)?;
    let [a, soon, after, event @ .., b, possible] = &remainder[time_at..] else {
        return None;
    };
    if a.lower != "as"
        || soon.lower != "soon"
        || after.lower != "after"
        || b.lower != "as"
        || possible.lower != "possible"
    {
        return None;
    }
    nominal(event)?;
    Some(PassiveDestinationRoles {
        affected,
        predicate: envelope(&words[start..verb.end]),
        actor: None,
        destination,
        near: envelope(&remainder[near_at..time_at]),
        after: envelope(&remainder[time_at..]),
    })
}

pub(super) fn translate(source: &str) -> Option<String> {
    let proof = analyze(source)?;
    let item = super::nominal_text(source, proof.affected)?;
    let location = super::nominal_text(source, proof.destination)?;
    let area = match part(source, proof.near)?.to_ascii_lowercase().as_str() {
        "near the middle of each study reach" => "各研究河段中部附近",
        _ => return None,
    };
    let time = match part(source, proof.after)?.to_ascii_lowercase().as_str() {
        "as soon after collection as possible" => "在採集後儘快",
        _ => return None,
    };
    Some(format!("{item}{time}運送至{area}的{location}。"))
}
