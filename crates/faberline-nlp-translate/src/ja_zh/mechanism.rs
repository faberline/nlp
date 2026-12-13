//! Read しくみ and 仕組み in a noun position as a structure or mechanism, not as
//! the verb 仕組む.
use faberline_nlp::doc::Upos;

use super::{Atom, is_transport_term, translate_single_ja_term};

const STRUCTURE: &str = "__ja_mechanism_structure";
const MECHANISM: &str = "__ja_mechanism_general";

pub(super) fn gloss(lemma: Option<&str>) -> Option<&'static str> {
    match lemma {
        Some(STRUCTURE) => Some("構造"),
        Some(MECHANISM) => Some("機制"),
        _ => None,
    }
}

/// Whether the owner is a thing with moving parts.
fn has_parts(owner: &Atom) -> bool {
    matches!(
        owner.surface.as_str(),
        "時計" | "機械" | "装置" | "エンジン"
    ) || is_transport_term(&translate_single_ja_term(
        &owner.surface,
        owner.lemma.as_deref(),
        owner.upos,
    ))
}

fn is_word(atom: Option<&Atom>, words: &[&str]) -> bool {
    atom.is_some_and(|a| !a.is_locked && words.contains(&a.surface.as_str()))
}

/// A case particle or copula after the word, or a modifier before it with no
/// verb ending after it, makes it a noun.
pub(super) fn mark(atoms: &mut [Atom]) {
    for index in 0..atoms.len() {
        let term = &atoms[index];
        if term.is_locked || !matches!(term.surface.as_str(), "しくみ" | "仕組み") {
            continue;
        }
        let next = atoms.get(index + 1);
        let takes_case = is_word(
            next,
            &["を", "が", "は", "も", "に", "の", "だ", "です", "や", "と"],
        );
        let previous = index.checked_sub(1).map(|i| &atoms[i]);
        let ends_phrase = next.is_none() || is_word(next, &["。", "？", "！"]);
        if !takes_case && !(ends_phrase && is_word(previous, &["の", "この", "その", "あの"]))
        {
            continue;
        }
        let owner = index
            .checked_sub(2)
            .filter(|_| is_word(previous, &["の"]))
            .map(|i| &atoms[i]);
        let reading = if owner.is_some_and(has_parts) {
            STRUCTURE
        } else {
            MECHANISM
        };
        atoms[index].upos = Some(Upos::Noun);
        atoms[index].lemma = Some(reading.to_owned());
        // Read as a verb, the word can leave its この on the main predicate.
        let id = atoms[index].doc_tok_idx;
        if let Some(pointer) = index.checked_sub(1).map(|i| &mut atoms[i])
            && !pointer.is_locked
            && pointer.upos == Some(Upos::Det)
        {
            pointer.head = id;
        }
    }
}
