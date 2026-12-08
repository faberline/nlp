//! English matrix events with source-proved timing and full clause coverage.

mod dates_amounts;
mod flight_window;
mod lead_time;
mod ongoing;
mod onset;
mod orion;
mod relative_bound;
mod submission_window;

use faberline_nlp::Span;

use super::{RoleMode, Word, calendar_prefix, month_number, tokenize_bounded, verb_lemma};
use crate::lock::SpanLockTable;

pub use relative_bound::{ReferenceKind, RelativeBound, Unit};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalendarDate {
    pub month: usize,
    pub day: u8,
    pub year: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventDate {
    Year(u16),
    Day(CalendarDate),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeadTimeRoles {
    pub subject: Span,
    pub subject_qualifier: Option<Span>,
    pub predicate: Span,
    pub action: Span,
    pub affected: Span,
    pub mode: RoleMode,
    pub negative: bool,
    pub bound: RelativeBound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnsetRoles {
    pub subject: Span,
    pub onset: Span,
    pub action: Span,
    pub affected: Span,
    pub time: Span,
    pub date: EventDate,
    pub context: Option<Span>,
}

/// Supported timing relations. Spans are relative to the source sentence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnglishEventTime {
    MinimumLead(LeadTimeRoles),
    Onset(OnsetRoles),
}

/// Analyze an event with an explicit lead time or an action that starts at a written time.
pub fn analyze_english_event_time(source: &str) -> Option<EnglishEventTime> {
    let words = sentence_words(source)?;
    lead_time::analyze(&words)
        .map(EnglishEventTime::MinimumLead)
        .or_else(|| onset::analyze(&words).map(EnglishEventTime::Onset))
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    analyze_english_event_time(source)
        .and_then(|roles| match roles {
            EnglishEventTime::MinimumLead(roles) => lead_time::render(source, &roles),
            EnglishEventTime::Onset(roles) => onset::render(source, &roles),
        })
        .or_else(|| submission_window::translate(source))
        .or_else(|| ongoing::translate(source))
        .or_else(|| flight_window::translate(source))
        .or_else(|| orion::translate(source))
        .or_else(|| dates_amounts::translate(source))
}

fn sentence_words(source: &str) -> Option<Vec<Word<'_>>> {
    let body = source.strip_suffix('.')?;
    if body.ends_with('.') || !source.is_ascii() || source.contains(['\r', '\n', '\t']) {
        return None;
    }
    tokenize_bounded(source, 72)
}

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn progressive_of(word: &Word<'_>, lemma: &str) -> bool {
    let stem = lemma.strip_suffix('e').unwrap_or(lemma);
    !word.possessive && word.lower.strip_suffix("ing") == Some(stem) && verb_lemma(lemma).is_some()
}

pub(super) fn calendar_date(words: &[Word<'_>]) -> Option<CalendarDate> {
    if calendar_prefix(words)? != words.len() {
        return None;
    }
    let month = month_number(&words[0].lower)?;
    let day = words[1].lower.parse::<u8>().ok()?;
    let year = match words {
        [_, _] => None,
        [_, _, _, year] if year.lower != "0000" => Some(year.lower.parse::<u16>().ok()?),
        _ => return None,
    };
    Some(CalendarDate { month, day, year })
}
