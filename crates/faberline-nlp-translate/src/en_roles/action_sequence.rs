//! Resolve written "then" as an ordered imperative only after parsing all actions.

mod guidance;
pub(crate) mod portal;
mod vocabulary;
mod walk;
mod water;

use super::{Word, envelope, part, tokenize_bounded};
use crate::en_zh::translate_plain_instruction;
use crate::lock::SpanLockTable;

fn action(source: &str, words: &[Word<'_>]) -> Option<String> {
    let (first, arguments) = words.split_first()?;
    let raw = part(source, envelope(words))?;
    let translated = vocabulary::render(first, arguments)
        .or_else(|| walk::render(first, arguments))
        .or_else(|| translate_plain_instruction(raw))?;
    Some(translated)
}

fn following_actions(source: &str, words: &[Word<'_>]) -> Option<String> {
    let single = action(source, words);
    let coordinated = words
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "and")
        .filter_map(|(index, _)| {
            let left = action(source, &words[..index])?;
            let right = action(source, &words[index + 1..])?;
            Some(format!("{left}並{right}"))
        });
    let mut proof = single.into_iter().chain(coordinated);
    let translated = proof.next()?;
    proof.next().is_none().then_some(translated)
}

fn boundary<'a, 'text>(words: &'a [Word<'text>]) -> Option<(&'a [Word<'text>], &'a [Word<'text>])> {
    let mut connectors = words
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "then");
    let (index, _) = connectors.next()?;
    if connectors.next().is_some() {
        return None;
    }
    let (before, after) = (&words[..index], &words[index + 1..]);
    let before = match before {
        [prior @ .., comma, connector] if comma.lower == "," && connector.lower == "and" => prior,
        [prior @ .., marker] if matches!(marker.lower.as_str(), "," | "and") => prior,
        _ => before,
    };
    let after = match after {
        [marker, actions @ ..] if marker.lower == "," => actions,
        _ => after,
    };
    Some((before, after))
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || !source.ends_with('.') {
        return None;
    }
    if let Some(directive) = guidance::translate(source) {
        return Some(directive);
    }
    let words = tokenize_bounded(source, 64)?;
    let (before, after) = boundary(&words)?;
    let before = action(source, before)?;
    let after = following_actions(source, after)?;
    Some(format!("先{before}，再{after}。"))
}

pub(crate) fn translate_context(group: &[&str]) -> Option<Vec<String>> {
    water::render(group)
}
