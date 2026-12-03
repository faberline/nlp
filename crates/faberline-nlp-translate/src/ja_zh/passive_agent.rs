//! An explicit actor introduced by によって in an affirmative passive clause.
use super::{
    Atom, Bunsetsu, BunsetsuRole, Document, TargetVariant, Upos, apply_phrase_matches,
    core_non_punct, is_kana, normalize_ja_atoms, ordinary_quote, render_bunsetsu_np,
};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn nominal(words: &[Atom]) -> Option<String> {
    let (head, modifiers) = words.split_last()?;
    if !matches!(head.upos, Some(Upos::Noun | Upos::Propn))
        || modifiers
            .iter()
            .any(|a| !linked(a, "amod", head) && !linked(a, "compound", head))
    {
        return None;
    }
    let phrase = Bunsetsu {
        atoms: normalize_ja_atoms(&apply_phrase_matches(words)),
        role: BunsetsuRole::Other,
        case_particle: None,
        sconj_tail: None,
        sfp_tail: None,
    };
    let text = render_bunsetsu_np(&phrase, TargetVariant::ZhHant);
    if text.is_empty() || text.chars().any(is_kana) {
        return None;
    }
    Some(text)
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    chars: &[char],
) -> Option<String> {
    let core = core_non_punct(atoms);
    let [roles @ .., by, activity, do_verb, passive, polite, past] = core else {
        return None;
    };
    if by.surface != "によって"
        || do_verb.lemma.as_deref() != Some("する")
        || do_verb.surface != "さ"
        || do_verb.deprel != "root"
        || do_verb.head.is_some()
        || passive.lemma.as_deref() != Some("れる")
        || passive.surface != "れ"
        || polite.surface != "まし"
        || past.surface != "た"
        || !linked(activity, "obl", do_verb)
        || [passive, polite, past]
            .iter()
            .any(|atom| !linked(atom, "aux", do_verb))
        || atoms
            .iter()
            .any(|atom| atom.is_locked || atom.doc_tok_idx.is_none())
    {
        return None;
    }
    let topic = roles
        .iter()
        .position(|atom| matches!(atom.surface.as_str(), "は" | "が"))?;
    let (patient, rest) = roles.split_at(topic);
    let (topic_marker, actor) = rest.split_first()?;
    let patient_head = patient.last()?;
    let actor_head = actor.last()?;
    if !linked(topic_marker, "case", patient_head)
        || !linked(patient_head, "nsubj", do_verb)
        || !linked(by, "case", actor_head)
        || !linked(actor_head, "obl", do_verb)
    {
        return None;
    }
    // For repair and similar physical work, an occupational noun or an
    // organization is an explicit actor. Do not treat a means or cause as one.
    if !matches!(
        actor_head.surface.as_str(),
        "会社" | "業者" | "企業" | "員" | "職人" | "作業員" | "技師"
    ) {
        return None;
    }
    let action = match activity.surface.as_str() {
        "修理" => "修理",
        "製造" => "製造",
        "建設" => "興建",
        _ => return None,
    };
    let sentence = doc.segmentation.sentences.get(sentence_idx)?;
    if ordinary_quote::sentence_touches_quote(chars, doc, sentence_idx)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, sentence.span.start_char)
    {
        return None;
    }
    let patient_zh = nominal(patient)?;
    let older_noun = patient
        .first()
        .filter(|word| word.surface == "古い")
        .and_then(|_| patient_zh.strip_prefix("舊的"));
    let patient_zh = match older_noun {
        Some(noun) => format!("舊{noun}"),
        None => patient_zh,
    };
    Some(format!("{patient_zh}是由{}{action}的", nominal(actor)?))
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn completed_passive_distinguishes_an_actor_from_a_cause() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "古い橋は作業員によって修理されました。",
                "舊橋是由作業員修理的。",
            ),
            (
                "新しい機器は会社によって製造されました。",
                "新機器是由公司製造的。",
            ),
            ("道路は企業によって建設されました。", "道路是由企業興建的。"),
            (
                "橋は地震によって破壊されました。",
                "橋在地震下破壞されました。",
            ),
            (
                "橋は作業員によって修理されませんでした。",
                "橋讓在作業員下修理されま做了。",
            ),
            (
                "「古い橋は作業員によって修理されました。」",
                "「舊的橋在作業員下修理されました。」",
            ),
        ] {
            let output =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(output.target_text, expected, "{source}");
        }
    }
}
