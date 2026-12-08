//! Keep noun-attached clauses and causal predicates within their proved scopes.

mod areas;
mod comparison;
mod data_relative;
mod definition;
mod finite;
mod forecast;
mod forecast_reason;
mod people;
mod records;
mod required_concerns;

use super::{Word, nominal, tokenize_bounded};
use crate::lock::SpanLockTable;

struct Attached<'slice, 'source> {
    host: &'slice [Word<'source>],
    clause: &'slice [Word<'source>],
}

fn attached<'slice, 'source>(
    words: &'slice [Word<'source>],
    marker: &str,
) -> Option<Attached<'slice, 'source>> {
    let separator = words.iter().position(|word| word.lower == marker)?;
    let host = &words[..separator];
    let clause = words.get(separator + 1..)?;
    nominal(host)?;
    if clause.is_empty() {
        return None;
    }
    Some(Attached { host, clause })
}

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || source.contains(['\r', '\n', '\t', '"', '“', '”']) {
        return None;
    }
    if let Some(rendered) = required_concerns::translate(source) {
        return Some(rendered);
    }
    source.strip_suffix('.')?;
    if let Some(rendered) = comparison::translate_survey(source) {
        return Some(rendered);
    }
    tokenize_bounded(source, 64)
        .and_then(|words| {
            people::translate(&words)
                .or_else(|| forecast::translate(&words))
                .or_else(|| areas::translate(&words))
                .or_else(|| records::translate(&words))
                .or_else(|| forecast_reason::translate(&words))
                .or_else(|| definition::translate(&words))
                .or_else(|| comparison::translate(&words))
                .or_else(|| data_relative::translate(&words))
        })
        .or_else(|| finite::translate(source))
}
