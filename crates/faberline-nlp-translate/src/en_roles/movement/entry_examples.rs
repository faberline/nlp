//! Attach the examples to the object and the direction to the entry event.

use faberline_nlp::Span;

use super::super::{
    RoleMode, RoleVoice, analyze_english_roles, envelope,
    nominal_roles::{analyze_english_nominal, tokenize_nominals},
    part,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryRoles {
    pub actor: Span,
    pub predicate: Span,
    pub affected: Span,
    pub examples: Span,
    pub example_members: [Span; 2],
    pub destination: Span,
    pub direction: Span,
    pub directly: Span,
}

/// Proves every constituent of a supported entry clause, using source scalar offsets.
pub fn analyze(source: &str) -> Option<EntryRoles> {
    if !source.ends_with('.') {
        return None;
    }
    let words = tokenize_nominals(source, 48)?;
    let mut clauses = words.split(|word| word.lower == ",");
    let (main, examples, direction) = (clauses.next()?, clauses.next()?, clauses.next()?);
    if main.is_empty() || clauses.next().is_some() {
        return None;
    }

    let matrix = envelope(main);
    let proof = analyze_english_roles(part(source, matrix)?)?;
    if proof.voice != RoleVoice::Active
        || proof.mode != RoleMode::Present
        || proof.negative
        || proof.lemma != "enter"
        || proof.actor != Some(proof.subject)
        || !proof.adjuncts.is_empty()
    {
        return None;
    }

    let [including, members @ ..] = examples else {
        return None;
    };
    if including.lower != "including" || members.is_empty() {
        return None;
    }
    let group = analyze_english_nominal(source, envelope(members))?;
    let [first, last] = group.members.as_slice() else {
        return None;
    };
    if group.quantity.is_some() || group.verified_subset.is_some() || group.joins.len() != 1 {
        return None;
    }

    let [directly, into, place @ ..] = direction else {
        return None;
    };
    if directly.lower != "directly" || into.lower != "into" || place.is_empty() {
        return None;
    }
    let destination = envelope(place);
    let place = analyze_english_nominal(source, destination)?;
    if place.members.len() != 1 || place.quantity.is_some() {
        return None;
    }

    let rebase = |part: Span| Span {
        start_char: matrix.start_char + part.start_char,
        end_char: matrix.start_char + part.end_char,
    };
    Some(EntryRoles {
        actor: rebase(proof.subject),
        predicate: rebase(proof.predicate),
        affected: rebase(proof.affected),
        examples: envelope(examples),
        example_members: [first.span, last.span],
        destination,
        direction: envelope(direction),
        directly: directly.span,
    })
}

pub(super) fn translate(source: &str) -> Option<String> {
    let proof = analyze(source)?;
    let actor = super::nominal_text(source, proof.actor)?;
    let affected = super::nominal_text(source, proof.affected)?;
    let first = super::nominal_text(source, proof.example_members[0])?;
    let last = super::nominal_text(source, proof.example_members[1])?;
    let destination = part(source, proof.destination)?;
    if !destination.eq_ignore_ascii_case("USAJOBS") {
        return None;
    }
    Some(format!(
        "{actor}會直接將{affected}輸入 {destination}，包括{first}及{last}。"
    ))
}
