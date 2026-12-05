//! Distinguish mentioning an abstract history from touching a physical surface.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, render_clause_parts,
    translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(a: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && a.head == parent.doc_tok_idx && a.deprel == relation
}
fn term(a: &Atom) -> Option<String> {
    let text = translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos);
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}
fn nominal(atoms: &[Atom]) -> Option<String> {
    let (head, modifiers) = atoms.split_last()?;
    if head.upos != Some(Upos::Noun)
        || head.doc_tok_idx.is_none()
        || modifiers
            .iter()
            .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
    {
        return None;
    }
    let mut text = String::new();
    for a in atoms {
        text.push_str(&term(a)?);
    }
    Some(text)
}
fn role(atoms: &[Atom], governor: &Atom, relation: &str) -> Option<String> {
    let [prefix @ .., kind, head] = atoms else {
        return None;
    };
    if head.surface != "者"
        || head.upos != Some(Upos::Noun)
        || !linked(head, relation, governor)
        || !linked(kind, "compound", head)
        || prefix.iter().any(|a| !linked(a, "compound", head))
    {
        return None;
    }
    let label = match kind.surface.as_str() {
        "担当" | "責任" => "負責人",
        _ => return None,
    };
    let mut text = String::new();
    for atom in prefix {
        text.push_str(&term(atom)?);
    }
    text.push_str(label);
    Some(text)
}

/// Render the owner only when it is attached to the explanation topic.
pub(super) fn explanation_topic(atoms: &[Atom], following: &[Atom]) -> Option<String> {
    let [person @ .., no, explanation, topic] = super::core_non_punct(atoms) else {
        return None;
    };
    let head = person.last()?;
    let [_, _] = person else {
        return None;
    };
    let acknowledgment = following
        .iter()
        .find(|a| a.lemma.as_deref() == Some("認める"))?;
    if no.surface != "の"
        || !linked(no, "case", head)
        || explanation.surface != "説明"
        || !linked(explanation, "nsubj", acknowledgment)
        || topic.surface != "は"
        || !linked(topic, "case", explanation)
    {
        return None;
    }
    Some(format!("{}的說明", role(person, explanation, "nmod")?))
}

/// This clause is used only after the existing appearance connector matched.
pub(super) fn appearance_rear(atoms: &[Atom]) -> Option<String> {
    let atoms = super::core_non_punct(atoms);
    let (body, touch, te, state, negative, past) = match atoms {
        [body @ .., touch, te, state, negative, past]
            if negative.lemma.as_deref() == Some("ない") && linked(negative, "aux", state) =>
        {
            (body, touch, te, state, true, past)
        }
        [body @ .., touch, te, state, past] => (body, touch, te, state, false, past),
        _ => return None,
    };
    let [modifier @ .., owner, no, history, ni, focus] = body else {
        return None;
    };
    if touch.lemma.as_deref() != Some("触れる")
        || !linked(touch, "advcl", state)
        || te.surface != "て"
        || !linked(te, "mark", touch)
        || state.lemma.as_deref() != Some("いる")
        || state.deprel != "root"
        || state.head.is_some()
        || past.surface != "た"
        || !linked(past, "aux", state)
        || history.surface != "経緯"
        || !linked(history, "nsubj", touch)
        || ni.surface != "に"
        || !linked(ni, "case", history)
        || focus.surface != if negative { "は" } else { "も" }
        || !linked(focus, "case", history)
        || owner.upos != Some(Upos::Noun)
        || !linked(owner, "nmod", history)
        || no.surface != "の"
        || !linked(no, "case", owner)
    {
        return None;
    }
    let prefix = match modifier {
        [] => "",
        [key, na]
            if key.surface == "肝心"
                && linked(key, "amod", owner)
                && na.surface == "な"
                && linked(na, "discourse", key) =>
        {
            "關鍵"
        }
        _ => return None,
    };
    let verb = if negative {
        "沒有提到"
    } else {
        "提到了"
    };
    Some(format!("{verb}{prefix}{}的經過", term(owner)?))
}

pub(super) fn meeting_sentence(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax
        || !doc.options.enrich_morphology
        || atoms.last()?.surface != "。"
        || !atoms.iter().any(|a| a.lemma.as_deref() == Some("触れる"))
        || !atoms
            .iter()
            .any(|a| matches!(a.surface.as_str(), "経緯" | "表面"))
    {
        return None;
    }
    let [meeting, de, comma, body @ ..] = atoms else {
        return None;
    };
    if meeting.surface != "会議" || de.surface != "で" || !linked(de, "case", meeting) {
        return None;
    }
    let idx = body.iter().position(|a| a.surface == "は")?;
    let (actor, rest) = body.split_at(idx);
    let [topic, owner @ .., no, head, ni, touch, past, end] = rest else {
        return None;
    };
    let actor_head = actor.last()?;
    let owner_head = owner.last()?;
    if !linked(meeting, "obl", touch)
        || !linked(comma, "punct", touch)
        || !linked(topic, "case", actor_head)
        || owner_head.upos != Some(Upos::Noun)
        || !linked(owner_head, "nmod", head)
        || no.surface != "の"
        || !linked(no, "case", owner_head)
        || head.upos != Some(Upos::Noun)
        || !linked(head, "obl", touch)
        || ni.surface != "に"
        || !linked(ni, "case", head)
        || touch.lemma.as_deref() != Some("触れる")
        || touch.deprel != "root"
        || touch.head.is_some()
        || past.surface != "た"
        || !linked(past, "aux", touch)
        || end.surface != "。"
        || !linked(end, "punct", touch)
    {
        return None;
    }
    let actor = role(actor, touch, "nsubj")?;
    let object = nominal(owner)?;
    let second = match head.surface.as_str() {
        "経緯" => format!("{actor}提到了{object}的來龍去脈。"),
        "表面"
            if owner.len() == 1
                && matches!(
                    owner_head.surface.as_str(),
                    "模型" | "机" | "壁" | "装置" | "機械" | "箱" | "ガラス"
                ) =>
        {
            format!("{actor}碰了{object}的表面。")
        }
        _ => return None,
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [
            (
                Span {
                    start_char: span.start_char,
                    end_char: comma.span.start_char,
                },
                "會議中，".to_owned(),
            ),
            (
                Span {
                    start_char: comma.span.end_char,
                    end_char: span.end_char,
                },
                second,
            ),
        ],
    )
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    #[test]
    fn abstract_history_and_physical_surface_keep_their_roles() {
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected, clauses) in [
                (
                    "会議で、責任者は計画の経緯に触れた。",
                    "會議中，負責人提到了計畫的來龍去脈。",
                    2,
                ),
                (
                    "会議で、担当者は箱の表面に触れた。",
                    "會議中，負責人碰了箱的表面。",
                    2,
                ),
                (
                    "責任者の説明は、事実関係を認めたうえで、肝心な計画の経緯にも触れていた。",
                    "負責人的說明，承認了事實，也提到了關鍵計畫的經過。",
                    3,
                ),
                (
                    "担当者の説明は、事実関係を認めたうえで、肝心な計画の経緯にも触れていた。",
                    "負責人的說明，承認了事實，也提到了關鍵計畫的經過。",
                    3,
                ),
                (
                    "山田責任者の説明は、事実関係を認めたうえで、肝心な判断の経緯にも触れていた。",
                    "山田責任者的說明，承認了事實，也提到了關鍵判斷的經過。",
                    3,
                ),
                (
                    "現場責任者の説明は、事実関係を認めたうえで、肝心な判断の経緯にも触れていた。",
                    "現場責任者的說明，承認了事實，也提到了關鍵判斷的經過。",
                    3,
                ),
                (
                    "責任者の説明は、事実関係を認めたようでいて、肝心な計画の経緯には触れていなかった。",
                    "負責人的說明，看似承認了事實，但沒有提到關鍵計畫的經過。",
                    3,
                ),
            ] {
                let result = analyze_and_translate(
                    source,
                    &options,
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap();
                assert_eq!(result.target_text, expected, "{source}");
                assert_eq!(result.clause_alignments.len(), clauses);
                let mut start = 0;
                for (part, alignment) in source.split('、').zip(&result.clause_alignments) {
                    let end = start + part.chars().count();
                    assert_eq!(
                        (
                            alignment.source_span.start_char,
                            alignment.source_span.end_char
                        ),
                        (start, end)
                    );
                    start = end + 1;
                }
                for pair in result.clause_alignments.windows(2) {
                    assert_eq!(pair[0].target_span.end_char, pair[1].target_span.start_char);
                }
            }
        }
    }

    #[test]
    fn negatives_ambiguous_surfaces_quotes_and_caller_terms_keep_their_path() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, expected) in [
            (
                "佐藤責任者の説明は、事実関係を認めたうえで、肝心な判断の経緯にも触れていた。",
                "佐藤責任者的說明，承認了事實，也提到了關鍵判斷的經過。",
            ),
            (
                "会議で、責任者は計画の経緯に触れなかった。",
                "在會議，責任者給計畫的經緯沒有觸摸。",
            ),
            (
                "会議で、担当者は問題の表面に触れた。",
                "在會議，擔當者給問題的表面觸摸了。",
            ),
            (
                "会議で、担当者は模型の表面に触れた？",
                "在會議，擔當者給模型的表面觸摸了？",
            ),
        ] {
            let result = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
        for source in [
            "主任は「会議で、責任者は計画の経緯に触れた。」と述べた。",
            "主任は「先に説明する。\n\n会議で、責任者は計画の経緯に触れた。\n\n以上。」と述べた。",
            "主任は「責任者の説明は、事実関係を認めたうえで、肝心な計画の経緯にも触れていた。」と述べた。",
            "主任は「先に話す。\n\n責任者の説明は、事実関係を認めたうえで、肝心な計画の経緯にも触れていた。\n\n以上。」と述べた。",
        ] {
            let result = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                !result.target_text.contains("提到了計畫的來龍去脈"),
                "{}",
                result.target_text
            );
            assert!(
                !result.target_text.contains("負責人的說明"),
                "{}",
                result.target_text
            );
        }
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "経緯".into(),
            surfaces: vec!["経緯".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定經過".into())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            "会議で、責任者は計画の経緯に触れた。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(result.target_text.contains("指定經過"));
        assert!(!result.target_text.contains("提到了計畫的來龍去脈"));

        let mut role_glossary = TranslationGlossary::new();
        role_glossary.domain_terms.push(GlossaryEntry {
            canonical: "責任者".into(),
            surfaces: vec!["責任者".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定主管".into())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            "責任者の説明は、事実関係を認めたうえで、肝心な計画の経緯にも触れていた。",
            &options,
            &role_glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(result.target_text.contains("指定主管"));
        assert!(!result.target_text.contains("負責人的說明"));
    }
}
