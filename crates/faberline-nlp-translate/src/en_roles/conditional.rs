//! Source boundaries for written English conditions and their consequences.

mod advice;
mod choice;
mod coordinated;
mod locations;
mod necessity;
mod ordered_help;
mod purposes;
mod relay_report;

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
    pub outcome_marker: Option<Span>,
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

    let (placement, antecedent, consequence, boundary, outcome_marker) = if at == 0 {
        let (divide, outcome_marker) = leading_boundary(&words)?;
        (
            ConditionalPlacement::Leading,
            words.get(1..divide)?,
            words.get(divide + 1 + usize::from(outcome_marker.is_some())..)?,
            Some(words[divide].span),
            outcome_marker,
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
        if !antecedent_is_finite(&words[at + 1..]) {
            return None;
        }
        (
            ConditionalPlacement::Trailing,
            &words[at + 1..],
            main,
            None,
            None,
        )
    };
    if antecedent.is_empty() || consequence.is_empty() {
        return None;
    }

    Some(Conditional {
        placement,
        marker: marker.span,
        antecedent: envelope(antecedent),
        consequence: envelope(consequence),
        boundary,
        outcome_marker,
        punctuation: Span {
            start_char: end,
            end_char: end + 1,
        },
    })
}

fn antecedent_is_finite(words: &[Word<'_>]) -> bool {
    match words {
        [there, copula, _, ..]
            if there.lower == "there" && matches!(copula.lower.as_str(), "are" | "is") =>
        {
            return true;
        }
        [there, modal, be, _, ..]
            if there.lower == "there" && modal.lower == "will" && be.lower == "be" =>
        {
            return true;
        }
        _ => {}
    }
    if let Some(complement) = copular_complement(words)
        && (locative(complement)
            || nominal(complement).is_some()
            || matches!(complement, [property] if property.is(Upos::Adj)))
    {
        return true;
    }
    let mut matches = (1..words.len()).filter_map(|start| {
        let action = finite_at(words, start)?;
        // An adjacent finite auxiliary can rule out an earlier noun/verb
        // ambiguity, as in "the weather radio has ...".
        (!words.get(action.end).is_some_and(|next| {
            matches!(
                next.lower.as_str(),
                "be" | "is" | "are" | "has" | "have" | "can" | "must" | "should" | "will"
            )
        }))
        .then_some(action)
    });
    matches.next().is_some() && matches.next().is_none()
}

fn written_outcomes<'words>(
    words: &'words [Word<'_>],
) -> impl Iterator<Item = (usize, Span)> + use<'words> {
    words.windows(2).enumerate().filter_map(|(index, pair)| {
        (pair[0].lower == "," && pair[1].lower == "then").then_some((index, pair[1].span))
    })
}

fn leading_boundary(words: &[Word<'_>]) -> Option<(usize, Option<Span>)> {
    let mut explicit = written_outcomes(words);
    if let Some((index, connector)) = explicit.next() {
        if index < 2 || explicit.next().is_some() {
            return None;
        }
        let starting_clause = first_condition_clause(&words[1..index]);
        return (antecedent_is_finite(starting_clause) && consequence_starts(&words[index + 2..]))
            .then_some((index, Some(connector)));
    }

    let mut delimiters = words.iter().enumerate().filter_map(|(index, comma)| {
        if comma.lower != "," || index < 2 {
            return None;
        }
        let antecedent = &words[1..index];
        let consequence = &words[index + 1..];
        (condition_group(antecedent) && consequence_starts(consequence)).then_some(index)
    });
    let delimiter = delimiters.next()?;
    delimiters.next().is_none().then_some((delimiter, None))
}

fn first_condition_clause<'a, 'source>(words: &'a [Word<'source>]) -> &'a [Word<'source>] {
    let words = match words {
        [marker, comma, rest @ ..] if marker.lower == "however" && comma.lower == "," => rest,
        _ => words,
    };
    words
        .split(|word| word.lower == ",")
        .next()
        .unwrap_or_default()
}

fn consequence_starts(words: &[Word<'_>]) -> bool {
    let first = words
        .split(|word| word.lower == ",")
        .next()
        .unwrap_or_default();
    let first = if first.first().is_some_and(|word| word.lower == "then") {
        &first[1..]
    } else {
        first
    };
    if antecedent_is_finite(first) || advice::is_tentative_reversal(first) {
        return true;
    }
    // A written directive has a bare verb and a complement, or an explicit
    // polite marker. Do not use a lone noun/verb to resolve a comma in a list.
    match first {
        [please, verb, ..] if please.lower == "please" => verb_lemma(&verb.lower).is_some(),
        [verb, _, ..] => verb_lemma(&verb.lower).is_some(),
        _ => false,
    }
}

fn condition_group(words: &[Word<'_>]) -> bool {
    let mut chunks = words.split(|word| word.lower == ",");
    let Some(first) = chunks.next() else {
        return false;
    };
    let parts = chunks.collect::<Vec<_>>();
    let Some((last, middle)) = parts.split_last() else {
        return antecedent_is_finite(first);
    };
    let Some((join, last)) = last.split_first() else {
        return false;
    };
    if !matches!(join.lower.as_str(), "and" | "or") {
        return false;
    }
    if antecedent_is_finite(first)
        && middle.iter().all(|group| antecedent_is_finite(group))
        && antecedent_is_finite(last)
    {
        return true;
    }
    if let Some(place) = copular_complement(first)
        && locative(place)
        && middle.iter().all(|group| locative(group))
        && locative(last)
    {
        return true;
    }
    // One verb can also govern a comma-separated list of complete objects.
    // Keep the whole list in the condition when its last noun has a conjunction.
    let Some(action) = (1..first.len()).find_map(|start| finite_at(first, start)) else {
        return false;
    };
    nominal(&first[action.end..]).is_some()
        && middle.iter().all(|group| nominal(group).is_some())
        && nominal(last).is_some()
}

fn copular_complement<'a, 'source>(words: &'a [Word<'source>]) -> Option<&'a [Word<'source>]> {
    let index = words
        .iter()
        .position(|word| matches!(word.lower.as_str(), "is" | "are" | "was" | "were"))?;
    let subject = nominal(&words[..index])?;
    let singular = matches!(words[index].lower.as_str(), "is" | "was");
    if (singular && subject.agreement == super::Agreement::Other)
        || (!singular && subject.agreement == super::Agreement::Singular)
    {
        return None;
    }
    Some(&words[index + 1..])
}

fn locative(words: &[Word<'_>]) -> bool {
    match words {
        [adverb]
            if matches!(
                adverb.lower.as_str(),
                "indoors" | "outdoors" | "outside" | "inside"
            ) =>
        {
            true
        }
        [preposition, location @ ..]
            if matches!(
                preposition.lower.as_str(),
                "in" | "on" | "at" | "under" | "inside" | "outside" | "near"
            ) =>
        {
            nominal(location).is_some()
        }
        _ => false,
    }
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
        self.document_edge_with_correlate(relations, sentence, allowed_ends, None)
    }

    fn document_edge_with_correlate(
        &self,
        relations: &[Relation],
        sentence: Span,
        allowed_ends: &[usize],
        correlate: Option<Span>,
    ) -> bool {
        let offset = sentence.start_char;
        let absolute_correlate = correlate.map(|range| Span {
            start_char: offset + range.start_char,
            end_char: offset + range.end_char,
        });
        let mut found = relations.iter().filter(|edge| {
            edge.kind == RelationKind::Condition
                && edge.level == RelationLevel::Clause
                && edge.correlate == absolute_correlate
                && edge.connector.start_char == offset + self.marker.start_char
                && edge.connector.end_char == offset + self.marker.end_char
                && edge.arg1.start_char == offset + self.marker.start_char
                && edge.arg1.end_char == offset + self.antecedent.end_char
                && match absolute_correlate {
                    Some(marker) => edge.arg2.start_char == marker.start_char,
                    None => {
                        edge.arg2.start_char == offset + self.consequence.start_char
                            || self.outcome_marker.is_some_and(|marker| {
                                edge.arg2.start_char == offset + marker.start_char
                            })
                    }
                }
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
    split_english_conditional(source)
        .and_then(|form| match form.placement {
            ConditionalPlacement::Leading => locations::render(source, &form, relations, span)
                .or_else(|| coordinated::render(source, &form, relations, span))
                .or_else(|| advice::render(source, &form, relations, span))
                .or_else(|| ordered_help::render(source, &form, relations, span))
                .or_else(|| relay_report::render(source, &form, relations, span)),
            ConditionalPlacement::Trailing => purposes::render(source, &form),
        })
        .or_else(|| choice::render(source, relations, span))
        .or_else(|| necessity::render(source, relations, span))
}
