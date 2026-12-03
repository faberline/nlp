//! Completed loans of personal items between two explicitly stated people.
use super::{
    Atom, Document, Upos, core_non_punct, is_person_like_atom, ordinary_quote,
    translate_single_ja_term,
};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn person(a: &Atom) -> bool {
    // A proper noun alone does not distinguish a person from a place.
    match a.upos {
        Some(Upos::Propn) => false,
        Some(Upos::Pron) => matches!(
            a.surface.as_str(),
            "私" | "僕" | "俺" | "あなた" | "彼" | "彼女" | "君"
        ),
        _ => is_person_like_atom(a),
    }
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    chars: &[char],
) -> Option<String> {
    let [
        subject,
        topic,
        partner,
        direction,
        item @ ..,
        accusative,
        verb,
        polite,
        past,
    ] = core_non_punct(atoms)
    else {
        return None;
    };
    let (object, modifiers) = item.split_last()?;
    if modifiers
        .iter()
        .any(|modifier| !linked(modifier, "compound", object))
    {
        return None;
    }
    let item_name: String = item.iter().map(|atom| atom.surface.as_str()).collect();
    let lend = match verb.lemma.as_deref() {
        Some("貸す") if direction.surface == "に" && linked(partner, "iobj", verb) => true,
        Some("借りる") if direction.surface == "から" && linked(partner, "obl", verb) => false,
        _ => return None,
    };
    if !doc.options.cpu_syntax
        || !doc.options.enrich_morphology
        || atoms.iter().any(|a| a.is_locked || a.doc_tok_idx.is_none())
        || !person(subject)
        || !person(partner)
        || !matches!(topic.surface.as_str(), "は" | "が")
        || !linked(topic, "case", subject)
        || !linked(subject, "nsubj", verb)
        || !linked(direction, "case", partner)
        || !matches!(object.upos, Some(Upos::Noun))
        // Limit this reading to common portable items. For other nouns,
        // retain the distinction between a loan and a possible rental.
        || !matches!(
            item_name.as_str(),
            "本" | "辞書" | "ノート" | "鉛筆" | "ペン" | "傘" | "消しゴム"
        )
        || accusative.surface != "を"
        || !linked(accusative, "case", object)
        || !linked(object, "obj", verb)
        || verb.deprel != "root"
        || verb.head.is_some()
        || polite.surface != "まし"
        || past.surface != "た"
        || !linked(polite, "aux", verb)
        || !linked(past, "aux", verb)
    {
        return None;
    }
    let sentence = doc.segmentation.sentences.get(sentence_idx)?;
    if ordinary_quote::sentence_touches_quote(chars, doc, sentence_idx)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, sentence.span.start_char)
    {
        return None;
    }
    let translate =
        |atom: &Atom| translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
    let subject = translate(subject);
    let partner = translate(partner);
    let item = translate_single_ja_term(&item_name, None, object.upos);
    if lend {
        Some(format!("{subject}把{item}借給{partner}了"))
    } else {
        Some(format!("{subject}向{partner}借了{item}"))
    }
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn a_personal_loan_keeps_the_two_roles_and_the_item() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            ("姉は妹に本を貸しました。", "姊姊把書借給妹妹了。"),
            ("妹は姉から本を借りました。", "妹妹向姊姊借了書。"),
            ("兄が弟に傘を貸しました。", "哥哥把傘借給弟弟了。"),
            ("弟は兄から鉛筆を借りました。", "弟弟向哥哥借了鉛筆。"),
            ("妹は図書館から本を借りました。", "妹妹從圖書館借用了書。"),
            ("妹は姉から部屋を借りました。", "妹妹從姊姊借用了房間。"),
            (
                "姉は妹に鉛筆を一本貸しました。",
                "姊姊給妹妹出借了一支鉛筆。",
            ),
            ("「姉は妹に本を貸しました。」", "「姊姊給妹妹出借了書。」"),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }
}
