//! English limits on activities and permission for specific objects.

mod absence;
mod card;
mod equipment;
mod stay;
mod until;
mod vehicle;

use super::Word;
use crate::lock::SpanLockTable;

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || source.len() > 512 || source.contains(['\r', '\n', '\t', '"', '“', '”'])
    {
        return None;
    }
    stay::translate(source)
        .or_else(|| vehicle::translate(source))
        .or_else(|| equipment::translate(source))
        .or_else(|| card::translate(source))
        .or_else(|| until::translate(source))
        .or_else(|| absence::translate(source))
}
