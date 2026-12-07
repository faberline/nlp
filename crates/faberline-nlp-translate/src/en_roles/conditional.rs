//! Source boundaries for written English conditions and their consequences.

mod coordinated;
mod locations;
mod purposes;

use faberline_nlp::{
    Span,
    doc::{Relation, RelationKind, RelationLevel, Upos},
};

use super::{
    RoleMode, RoleVoice, Word, envelope, nominal, part, predicate, tokenize_bounded, verb_lemma,
};
use crate::lock::SpanLockTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionalPlacement {
    Leading,
    Trailing,
}

/// Candidate clause boundaries in source Unicode scalar offsets.
/// Each renderer must still prove the complete consequence and its scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conditional {
    pub placement: ConditionalPlacement,
    pub marker: Span,
    pub antecedent: Span,
    pub consequence: Span,
    pub boundary: Option<Span>,
    pub punctuation: Span,
}

/// Splits a sentence with a single written `if` after checking clause boundaries.
pub fn split_english_conditional(source: &str) -> Option<Conditional> {
    let end = source.strip_suffix('.')?.chars().count();
    if source.contains(['\t', '\n', '\r']) {
        return None;
    }
    let words = tokenize_bounded(source, 72)?;
    let mut markers = words.iter().enumerate().filter(|(_, w)| w.lower == "if");
    let (at, marker) = markers.next()?;
    if markers.next().is_some() {
        return None;
    }

    let (placement, antecedent, consequence, boundary) = if at == 0 {
        let divide = words.iter().position(|word| word.lower == ",")?;
        (
            ConditionalPlacement::Leading,
            words.get(1..divide)?,
            words.get(divide + 1..)?,
            Some(words[divide].span),
        )
    } else {
        let main = &words[..at];
        let first = main.first()?;
        // A bare imperative can carry a trailing condition. Embedded questions
        // such as "check if ..." need a different proof of the complement.
        if !matches!(
            first.lower.as_str(),
            "allow"
                | "reserve"
                | "leave"
                | "stay"
                | "keep"
                | "wait"
                | "move"
                | "call"
                | "go"
                | "take"
        ) {
            return None;
        }
        (ConditionalPlacement::Trailing, &words[at + 1..], main, None)
    };
    if antecedent.is_empty() || consequence.is_empty() || !antecedent_is_finite(antecedent) {
        return None;
    }

    Some(Conditional {
        placement,
        marker: marker.span,
        antecedent: envelope(antecedent),
        consequence: envelope(consequence),
        boundary,
        punctuation: Span {
            start_char: end,
            end_char: end + 1,
        },
    })
}

fn antecedent_is_finite(words: &[Word<'_>]) -> bool {
    if let [there, copula, remainder @ ..] = words
        && there.lower == "there"
        && matches!(copula.lower.as_str(), "are" | "is")
    {
        return !remainder.is_empty();
    }
    let mut matches = (1..words.len() - 1).filter_map(|start| finite_at(words, start));
    matches.next().is_some() && matches.next().is_none()
}

impl Conditional {
    pub(super) fn full_document_edge(&self, relations: &[Relation], sentence: Span) -> bool {
        self.placement == ConditionalPlacement::Leading
            && self.document_edge(
                relations,
                sentence,
                &[self.consequence.end_char, self.punctuation.end_char],
            )
    }

    fn document_edge(
        &self,
        relations: &[Relation],
        sentence: Span,
        allowed_ends: &[usize],
    ) -> bool {
        let offset = sentence.start_char;
        let mut found = relations.iter().filter(|edge| {
            edge.kind == RelationKind::Condition
                && edge.level == RelationLevel::Clause
                && edge.correlate.is_none()
                && edge.connector.start_char == offset + self.marker.start_char
                && edge.connector.end_char == offset + self.marker.end_char
                && edge.arg1.start_char == offset + self.marker.start_char
                && edge.arg1.end_char == offset + self.antecedent.end_char
                && edge.arg2.start_char == offset + self.consequence.start_char
                && allowed_ends
                    .iter()
                    .any(|end| edge.arg2.end_char == offset + end)
        });
        found.next().is_some() && found.next().is_none()
    }
}

fn words_at(source: &str, local: Span) -> Option<Vec<Word<'_>>> {
    let mut words = tokenize_bounded(part(source, local)?, 72)?;
    for word in &mut words {
        word.span.start_char += local.start_char;
        word.span.end_char += local.start_char;
    }
    Some(words)
}

struct Finite {
    start: usize,
    end: usize,
    mode: RoleMode,
    negative: bool,
    lemma: String,
    manner: Option<usize>,
}

fn finite_at(words: &[Word<'_>], start: usize) -> Option<Finite> {
    let actor = &words[..start];
    if matches!(actor, [word] if matches!(word.lower.as_str(), "me" | "him" | "her" | "us" | "them"))
    {
        return None;
    }
    let person = nominal(actor)?;
    let word = words.get(start)?;
    // The shared parser treats has/have as perfect auxiliaries. A noun after
    // possessive have supports a finite lexical verb in this condition grammar.
    if matches!(word.lower.as_str(), "have" | "has")
        && (word.lower == "have" || person.agreement != super::Agreement::Other)
        && (word.lower == "has" || person.agreement != super::Agreement::Singular)
        && words
            .get(start + 1)
            .is_some_and(|next| next.lower != "been")
    {
        return Some(Finite {
            start,
            end: start + 1,
            mode: RoleMode::Present,
            negative: false,
            lemma: "have".to_owned(),
            manner: None,
        });
    }
    // A single adverb can follow a modal or precede an inflected active verb.
    // Keep its position so the renderer can preserve the modifier's scope.
    let modal = match word.lower.as_str() {
        "should" => Some(RoleMode::Should),
        "will" => Some(RoleMode::Will),
        "must" => Some(RoleMode::Must),
        "may" => Some(RoleMode::May),
        "can" => Some(RoleMode::Can),
        _ => None,
    };
    let after_aux = start + 1;
    let negated = modal.is_some() && words.get(after_aux).is_some_and(|w| w.lower == "not");
    let modifier = after_aux + usize::from(negated);
    if let Some(mode) = modal
        && words.get(modifier).is_some_and(is_manner)
    {
        let lemma = verb_lemma(&words.get(modifier + 1)?.lower)?;
        return Some(Finite {
            start,
            end: modifier + 2,
            mode,
            negative: negated,
            lemma: lemma.to_owned(),
            manner: Some(modifier),
        });
    }
    let manner = is_manner(word).then_some(start);
    let verb = predicate(
        words,
        start + usize::from(manner.is_some()),
        person.agreement,
        false,
    )?;
    (verb.voice == RoleVoice::Active).then_some(Finite {
        start,
        end: verb.end,
        mode: verb.mode,
        negative: verb.negative,
        lemma: verb.lemma,
        manner,
    })
}

fn is_manner(word: &Word<'_>) -> bool {
    word.is(Upos::Adv) && word.lower.ends_with("ly")
}

pub(crate) fn translate(
    source: &str,
    span: Span,
    relations: &[Relation],
    locks: &SpanLockTable,
) -> Option<String> {
    if !locks.is_empty() || source.chars().count() != span.end_char.checked_sub(span.start_char)? {
        return None;
    }
    let form = split_english_conditional(source)?;
    match form.placement {
        ConditionalPlacement::Leading => locations::render(source, &form, relations, span)
            .or_else(|| coordinated::render(source, &form, relations, span)),
        ConditionalPlacement::Trailing => purposes::render(source, &form),
    }
}
