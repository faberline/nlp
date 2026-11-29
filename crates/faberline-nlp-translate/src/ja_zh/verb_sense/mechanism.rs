//! Resolve nominal しくみ where its own case and modifier prove the reading.

use super::{
    Aspect, Atom, Upos, aspect, core_non_punct, dasu_case_link, linked, negative_past,
    read_nominal, translate_single_ja_term,
};
use crate::ja_zh::is_transport_term;

const STRUCTURE: &str = "__ja_mechanism_structure";
const MECHANISM: &str = "__ja_mechanism_general";

pub(in crate::ja_zh) fn reading(lemma: Option<&str>) -> Option<&'static str> {
    match lemma {
        Some(STRUCTURE) => Some("構造"),
        Some(MECHANISM) => Some("機制"),
        _ => None,
    }
}

pub(super) fn physical_owner(owner: &Atom) -> bool {
    matches!(
        owner.surface.as_str(),
        "時計" | "機械" | "装置" | "エンジン"
    ) || is_transport_term(&translate_single_ja_term(
        &owner.surface,
        owner.lemma.as_deref(),
        owner.upos,
    ))
}

fn term_context(atoms: &[Atom], index: usize) -> Option<(usize, &'static str)> {
    let term = atoms.get(index)?;
    let case = atoms.get(index + 1)?;
    if term.is_locked
        || case.is_locked
        || !matches!(term.surface.as_str(), "しくみ" | "仕組み")
        || !(term.upos == Some(Upos::Noun)
            || term.upos == Some(Upos::Verb)
                && matches!(term.lemma.as_deref(), Some("しくむ" | "仕組む")))
        || !matches!(
            (case.surface.as_str(), term.deprel.as_str()),
            ("を", "obj") | ("が" | "は", "nsubj")
        )
        || !dasu_case_link(term, case)
        || term.span.end_char != case.span.start_char
    {
        return None;
    }
    let term_id = term.doc_tok_idx?;
    let predicate_id = term.head?;
    if !atoms[index + 2..].iter().any(|atom| {
        atom.doc_tok_idx == Some(predicate_id)
            && matches!(atom.upos, Some(Upos::Verb | Upos::Adj))
            && !atom.is_locked
    }) || atoms.iter().any(|atom| {
        atom.head == Some(term_id) && atom.deprel == "aux" && atom.upos == Some(Upos::Aux)
    }) {
        return None;
    }

    // The misread verb can attract its own modifier to the governing verb.
    // The exact word boundary and the two case links identify the noun phrase.
    let linked_to_term_or_predicate = |atom: &Atom| {
        !atom.is_locked && matches!(atom.head, Some(id) if id == term_id || id == predicate_id)
    };
    match &atoms[..index] {
        [.., owner, no]
            if owner.upos == Some(Upos::Noun)
                && owner.deprel == "nmod"
                && linked_to_term_or_predicate(owner)
                && !no.is_locked
                && no.surface == "の"
                && dasu_case_link(owner, no)
                && owner.span.end_char == no.span.start_char
                && no.span.end_char == term.span.start_char =>
        {
            Some((
                index - 2,
                if physical_owner(owner) {
                    STRUCTURE
                } else {
                    MECHANISM
                },
            ))
        }
        [.., pointer]
            if matches!(pointer.surface.as_str(), "この" | "その" | "あの")
                && pointer.upos == Some(Upos::Det)
                && pointer.deprel == "det"
                && linked_to_term_or_predicate(pointer)
                && pointer.span.end_char == term.span.start_char =>
        {
            Some((index - 1, MECHANISM))
        }
        _ => None,
    }
}

pub(in crate::ja_zh) fn bind(atoms: &mut [Atom]) {
    for index in 0..atoms.len() {
        let Some((modifier, gloss)) = term_context(atoms, index) else {
            continue;
        };
        atoms[modifier].head = atoms[index].doc_tok_idx;
        atoms[index].upos = Some(Upos::Noun);
        atoms[index].lemma = Some(gloss.to_owned());
    }
}

pub(in crate::ja_zh) fn render(atoms: &[Atom]) -> Option<String> {
    if atoms.iter().any(|atom| atom.is_locked) {
        return None;
    }
    let body = core_non_punct(atoms);
    let [period] = &atoms[body.len()..] else {
        return None;
    };
    let root = body.iter().position(|atom| atom.deprel == "root")?;
    let [words @ .., case] = &body[..root] else {
        return None;
    };
    let action = &body[root];
    let noun = read_nominal(words)?;
    let head = noun.head();
    let sense = reading(head.lemma.as_deref())?;
    if period.surface != "。" || !dasu_case_link(head, case) {
        return None;
    }
    let verb = match (action.lemma.as_deref(), case.surface.as_str()) {
        (Some("分かる"), "が") if linked(head, action, "nsubj") => "了解",
        (Some("使う"), "を") if linked(head, action, "obj") => "使用",
        _ => return None,
    };
    let object = match words {
        [pointer, _] if matches!(pointer.surface.as_str(), "この" | "その" | "あの") => {
            let deictic = if pointer.surface == "この" {
                "這"
            } else {
                "那"
            };
            format!("{deictic}個{sense}")
        }
        _ => noun.text(),
    };
    let tail = &body[root + 1..];
    let (leading, ending) = match aspect(action, tail) {
        Some(Aspect::Plain) => ("", ""),
        Some(Aspect::Past) => ("", "了"),
        Some(Aspect::Continuing) => ("正在", ""),
        None if negative_past(action, tail)? => ("沒有", ""),
        None => ("不", ""),
    };
    Some(format!("{leading}{verb}{ending}{object}。"))
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn a_mechanism_needs_its_own_case_and_governing_predicate() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        let translate = |source| {
            analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap()
            .target_text
        };
        for (source, expected) in [
            ("電車のしくみを説明しました。", "說明了電車的構造。"),
            ("電車のしくみが分かりました。", "了解了電車的構造。"),
            ("このしくみを使います。", "使用這個機制。"),
            (
                "子どもたちに電車のしくみを説明しました。",
                "給孩子們說明了電車的構造。",
            ),
        ] {
            assert_eq!(translate(source), expected, "{source}");
        }
        assert!(translate("このしくみは簡単です。").contains("機制"));
        for source in [
            "彼らは計画をしくみました。",
            "悪事をしくみ、町を去りました。",
        ] {
            let text = translate(source);
            assert!(
                !text.contains("機制") && !text.contains("構造"),
                "{source}: {text}"
            );
        }
    }
}
