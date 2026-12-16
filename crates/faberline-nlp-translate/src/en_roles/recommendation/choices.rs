//! Source boundaries for a recommendation's place and labeled alternatives.
use super::super::locative_relative::copular::prove_location_phrase;
use super::super::{RoleMode, RoleVoice, SemanticClass, nominal, tokenize_bounded};
use super::labeled;
use faberline_nlp::Span;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquipmentRecommendation {
    pub subject: Span,
    pub hosts: [Span; 2],
    pub location_head: Span,
    pub relative: Span,
    pub relative_subject: Span,
    pub relative_predicate: Span,
    pub passive: Span,
    pub options: [Span; 2],
    pub second_explanation: Option<Span>,
}

fn span(start: usize, end: usize, base: usize) -> Option<Span> {
    Some(Span {
        start_char: base.checked_add(start)?,
        end_char: base.checked_add(end)?,
    })
}
fn range(source: &str, needle: &str) -> Option<usize> {
    let mut matches = source.match_indices(needle);
    let (start, _) = matches.next()?;
    matches.next().is_none().then_some(start)
}

/// ASCII-only input is the exact complement after `that`, with no final period.
/// All returned spans are rebased to the original sentence's scalar offsets.
pub(super) fn prove(source: &str, start_char: usize) -> Option<EquipmentRecommendation> {
    if !source.is_ascii() || source.len() > 512 || source.contains(['\n', '\r', '\t']) {
        return None;
    }
    let passive_text = " be equipped with either ";
    let passive_at = range(source, passive_text)?;
    let subject = &source[..passive_at];
    let words = tokenize_bounded(subject, 48)?;
    let and = words.iter().position(|w| w.lower == "and")?;
    if and < 2 || words[0].lower != "every" {
        return None;
    }
    let first = &words[1..and];
    let first_nominal = nominal(first)?;
    let first_head = first.last()?;
    if first_head.lex.sem_class != Some(SemanticClass::Location)
        && !matches!(
            first_nominal.head,
            "home" | "house" | "place" | "site" | "room"
        )
    {
        return None;
    }
    let second = &words[and + 1..];
    let marker = second.iter().position(|word| word.lower == "where")?;
    if second[..marker]
        .iter()
        .any(|word| matches!(word.lower.as_str(), "and" | "or"))
    {
        return None;
    }
    let location = prove_location_phrase(second)?;
    if location.area.is_some()
        || location.condition.is_some()
        || location.exclusion.is_some()
        || location.actions.len() != 1
        || location.join.is_some()
    {
        return None;
    }
    let action = &location.actions[0];
    if action.mode != RoleMode::Present
        || action.voice != RoleVoice::Active
        || action.negative
        || action.object.is_some()
        || action.agent.is_some()
        || !action.adjuncts.is_empty()
    {
        return None;
    }
    let prefix = passive_at + passive_text.len();
    let choices = &source[prefix..];
    let options = labeled::split(choices, ["a", "b"], ',')?;
    let a = options.first;
    let b_full = options.second;
    let explanation_at = b_full.find(" (");
    let (b, explanation) = match explanation_at {
        Some(i) => {
            let e = &b_full[i + 2..];
            let inner = e.strip_suffix(')')?;
            if inner.contains(['(', ')']) {
                return None;
            }
            let proof = tokenize_bounded(inner, 48)?;
            if proof.first().is_none_or(|w| w.lower != "which") {
                return None;
            }
            (&b_full[..i], Some((i + 1, b_full.len())))
        }
        None => (b_full, None),
    };
    if b.is_empty() || a.contains(['(', ')']) || b.contains(['(', ')']) {
        return None;
    }
    let _ = tokenize_bounded(a, 48)?;
    let _ = tokenize_bounded(b, 48)?;
    let a_start = prefix + options.first_start;
    let b_start = prefix + options.second_start;
    let shift = |s: Span| span(s.start_char, s.end_char, start_char);
    Some(EquipmentRecommendation {
        subject: span(0, passive_at, start_char)?,
        hosts: [
            span(
                first.first()?.span.start_char,
                first.last()?.span.end_char,
                start_char,
            )?,
            shift(location.location)?,
        ],
        location_head: shift(location.location)?,
        relative: span(
            location.marker.start_char,
            action.predicate.end_char,
            start_char,
        )?,
        relative_subject: shift(location.subject)?,
        relative_predicate: shift(action.predicate)?,
        passive: span(
            passive_at + 1,
            passive_at + 1 + "be equipped with".len(),
            start_char,
        )?,
        options: [
            span(a_start, a_start + a.len(), start_char)?,
            span(b_start, b_start + b.len(), start_char)?,
        ],
        second_explanation: match explanation {
            Some((a, b)) => Some(span(b_start + a, b_start + b, start_char)?),
            None => None,
        },
    })
}
