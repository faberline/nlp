//! Parse an explicit minimum lead time before a written reference event/date.
//!
//! This parser accepts a deadline adjunct, not a whole sentence. Its caller must
//! already have identified the complete matrix event and separated the adjunct
//! from the event's affected phrase. The only bound supported here is `at least`;
//! therefore `RelativeBound` always means a minimum amount of lead time.

use faberline_nlp::Span;

use super::super::{Word, envelope, nominal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Minute,
    Hour,
    Day,
    Week,
    Month,
    Year,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceKind {
    /// A named closing event, as in "prior to closing".
    Closing,
    /// A permit expiration date, as in "before the expiration date of ...".
    PermitExpiration,
}

/// A minimum lead-time phrase. `quantity` is the amount token span; `unit` is
/// its normalized English time unit. `span` includes "at least" through the
/// end of the complete reference phrase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelativeBound {
    pub span: Span,
    pub quantity: Span,
    pub value: u64,
    pub unit: Unit,
    pub connector: Span,
    pub reference: Span,
    pub reference_kind: ReferenceKind,
}

/// Parse the complete adjunct `at least <amount> <unit> before/prior to <reference>`.
///
/// The slice must contain only the adjunct words, without a sentence-final
/// punctuation token. Returning `None` is required for unsupported bounds,
/// units, references, trailing material, or ambiguous reference phrases.
pub(super) fn parse(words: &[Word<'_>]) -> Option<RelativeBound> {
    let [at, least, amount, unit_word, rest @ ..] = words else {
        return None;
    };
    if at.lower != "at" || least.lower != "least" {
        return None;
    }

    let (value, unit) = quantity(amount, unit_word)?;

    let (connector_words, reference_words) = match rest {
        [before, reference @ ..] if before.lower == "before" => (&rest[..1], reference),
        [prior, to, reference @ ..] if prior.lower == "prior" && to.lower == "to" => {
            (&rest[..2], reference)
        }
        _ => return None,
    };
    let reference_kind = reference_kind(reference_words)?;

    Some(RelativeBound {
        span: envelope(words),
        quantity: amount.span,
        value,
        unit,
        connector: envelope(connector_words),
        reference: envelope(reference_words),
        reference_kind,
    })
}

pub(super) fn quantity(amount: &Word<'_>, unit_word: &Word<'_>) -> Option<(u64, Unit)> {
    let value = number_value(amount)?;
    let unit = unit(&unit_word.lower)?;
    (value > 0 && unit_agrees(value, &unit_word.lower)).then_some((value, unit))
}

pub(super) fn number_value(word: &Word<'_>) -> Option<u64> {
    if word.number() {
        // `parse` rejects overflow; reject long spellings before conversion.
        if word.lower.len() > 20 {
            return None;
        }
        return word.lower.parse::<u64>().ok();
    }
    Some(match word.lower.as_str() {
        "one" => 1,
        "two" => 2,
        "three" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "eight" => 8,
        "nine" => 9,
        "ten" => 10,
        "eleven" => 11,
        "twelve" => 12,
        "thirteen" => 13,
        "fourteen" => 14,
        "fifteen" => 15,
        "sixteen" => 16,
        "seventeen" => 17,
        "eighteen" => 18,
        "nineteen" => 19,
        "twenty" => 20,
        _ => return None,
    })
}

fn unit(word: &str) -> Option<Unit> {
    Some(match word {
        "minute" | "minutes" => Unit::Minute,
        "hour" | "hours" => Unit::Hour,
        "day" | "days" => Unit::Day,
        "week" | "weeks" => Unit::Week,
        "month" | "months" => Unit::Month,
        "year" | "years" => Unit::Year,
        _ => return None,
    })
}

fn unit_agrees(value: u64, surface: &str) -> bool {
    // All supported units have the regular plural ending, and `unit` has
    // already checked that the full token belongs to this set.
    surface.ends_with('s') == (value != 1)
}

fn reference_kind(words: &[Word<'_>]) -> Option<ReferenceKind> {
    // This is a phrase-level event label, not an exact sentence template.
    // After the written time connector, the standalone gerund `closing` is
    // an explicit event reference even if its token tag is verbal.
    let closing = match words {
        [word] if word.lower == "closing" => true,
        [the, word] if the.lower == "the" && word.lower == "closing" => true,
        _ => false,
    };
    if closing {
        return Some(ReferenceKind::Closing);
    }

    // Require an expiration-date head with a permit in its written `of` phrase.
    // Keep the complete nominal span so possessors/modifiers are not discarded.
    nominal(words)?;
    let of_at = words.iter().position(|word| word.lower == "of")?;
    let left = &words[..of_at];
    let right = &words[of_at + 1..];
    if left.len() < 3
        || left[left.len() - 2].lower != "expiration"
        || left[left.len() - 1].lower != "date"
        || !right.iter().any(|word| word.lower == "permit")
        || nominal(left).is_none()
        || nominal(right).is_none()
    {
        return None;
    }
    Some(ReferenceKind::PermitExpiration)
}
