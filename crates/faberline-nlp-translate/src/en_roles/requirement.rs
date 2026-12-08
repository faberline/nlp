//! Prove a noun-bound present requirement with an unwritten passive actor.

use super::{Agreement, Word, predicate, takes_participle};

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

    takes_participle(action, lemma)
}
