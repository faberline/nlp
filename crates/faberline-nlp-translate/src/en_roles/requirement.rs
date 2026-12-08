//! Prove a noun-bound present requirement with an unwritten passive actor.

use super::{Agreement, Word, inflected, predicate, verb_lemma};

pub(super) fn passive_relative(words: &[Word<'_>], agreement: Agreement, lemma: &str) -> bool {
    let [marker, need, to, be, action] = words else {
        return false;
    };
    if !matches!(marker.lower.as_str(), "that" | "which")
        || !matches!(need.lower.as_str(), "need" | "needs")
        || to.lower != "to"
        || be.lower != "be"
        || predicate(&words[1..], 0, agreement, false).is_none_or(|form| form.lemma != "need")
    {
        return false;
    }

    // Some regular participles are absent from the lexicon or listed only as
    // adjectives. In this complete passive slot, check the regular spelling
    // against the supported verb and its base entry.
    if inflected(action, true).as_deref() == Some(lemma) {
        return true;
    }
    let stem = if lemma.ends_with('e') {
        action.lower.strip_suffix('d')
    } else {
        action.lower.strip_suffix("ed")
    };
    stem == Some(lemma) && verb_lemma(lemma).is_some()
}
