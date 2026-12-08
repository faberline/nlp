//! The previous sentence's named building and the two later references.

use faberline_nlp::{Span, doc::Document};

use super::super::{RoleMode, RoleVoice, envelope, nominal, part, predicate, tokenize};

pub(super) struct BuildingStatement {
    pub subject: Span,
    pub owner: Span,
    pub east: Span,
    pub west: Span,
}

pub(super) fn analyze(source: &str) -> Option<BuildingStatement> {
    if !source.ends_with('.') {
        return None;
    }
    let words = tokenize(source)?;
    let [the, new, building, _, owner, east, and, west, campus] = words.as_slice() else {
        return None;
    };
    if the.lower != "the"
        || new.lower != "new"
        || building.lower != "building"
        || !owner.possessive
        || east.lower != "east"
        || and.lower != "and"
        || west.lower != "west"
        || campus.lower != "campus"
    {
        return None;
    }
    let subject = &words[..3];
    let subject_analysis = nominal(subject)?;
    let verb = predicate(&words, 3, subject_analysis.agreement, false)?;
    if verb.end != 4
        || verb.lemma != "unify"
        || verb.mode != RoleMode::Present
        || verb.voice != RoleVoice::Active
        || verb.negative
    {
        return None;
    }
    Some(BuildingStatement {
        subject: envelope(subject),
        owner: owner.span,
        east: east.span,
        west: west.span,
    })
}

pub(super) fn reference_chain(
    doc: &Document,
    first_index: usize,
    lead: Span,
    first_subject: Span,
    second_subject: Span,
) -> Option<()> {
    let sentences = doc
        .segmentation
        .sentences
        .get(first_index..first_index + 2)?;
    let first_start = sentences[0].span.start_char;
    let second_start = sentences[1].span.start_char;
    let absolute = |source: Span, start: usize| Span {
        start_char: start + source.start_char,
        end_char: start + source.end_char,
    };
    let expected = [
        (first_index, absolute(lead, first_start)),
        (first_index + 1, absolute(first_subject, second_start)),
        (first_index + 1, absolute(second_subject, second_start)),
    ];
    let mut chains = doc.coref.iter().filter(|chain| {
        expected.iter().all(|&(sentence, span)| {
            chain
                .iter()
                .any(|mention| mention.sentence == sentence && mention.span == span)
        })
    });
    chains.next()?;
    chains.next().is_none().then_some(())
}

pub(super) fn translate(source: &str, proof: &BuildingStatement) -> Option<String> {
    let campus = match part(source, proof.owner)? {
        "Goddard’s" | "Goddard's" => "戈達德中心",
        _ => return None,
    };
    let directions = match (part(source, proof.east)?, part(source, proof.west)?) {
        ("east", "west") => "東、西兩區",
        _ => return None,
    };
    Some(format!("這棟新大樓連結{campus}{directions}。"))
}
