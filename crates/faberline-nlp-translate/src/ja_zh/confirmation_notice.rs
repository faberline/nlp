//! Distinguish a scheduled notice from the speaker's intent after a check.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, ordinary_quote, translate_single_ja_term,
};
use crate::lock::SpanLockTable;

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let comma_at = atoms.iter().position(|atom| atom.surface == "、")?;
    let [actor @ .., ga, check, once] = &atoms[..comma_at] else {
        return None;
    };
    let (comma, result) = atoms[comma_at..].split_first()?;
    let actor_head = actor.last()?;
    if !linked(actor_head, "nsubj", check)
        || ga.surface != "が"
        || !linked(ga, "case", actor_head)
        || check.upos != Some(Upos::Verb)
        || check.lemma.as_deref() != Some("確認する")
        || once.surface != "次第"
        || !linked(comma, "punct", check)
    {
        return None;
    }
    let wo_at = result.iter().position(|atom| atom.surface == "を")?;
    let (wo, after_wo) = result[wo_at..].split_first()?;
    let ni_at = after_wo.iter().position(|atom| atom.surface == "に")?;
    let [ni, tell, tail @ ..] = &after_wo[ni_at..] else {
        return None;
    };
    let object = &result[..wo_at];
    let recipient = &after_wo[..ni_at];
    let object_head = object.last()?;
    let recipient_head = recipient.last()?;
    if tell.upos != Some(Upos::Verb)
        || tell.surface != "知らせる"
        || !linked(check, "advcl", tell)
        || !linked(once, "advmod", tell)
        || !linked(object_head, "obj", tell)
        || !linked(wo, "case", object_head)
        || !linked(recipient_head, "obl", tell)
        || !linked(ni, "case", recipient_head)
    {
        return None;
    }
    let modal = match tail {
        [koto, ni, transition, te, state, polite, end]
            if koto.surface == "こと"
                && linked(tell, "acl", koto)
                && ni.surface == "に"
                && linked(ni, "case", koto)
                && transition.lemma.as_deref() == Some("なる")
                && linked(koto, "obl", transition)
                && te.surface == "て"
                && linked(te, "mark", transition)
                && state.lemma.as_deref() == Some("いる")
                && state.deprel == "root"
                && state.head.is_none()
                && linked(transition, "advcl", state)
                && polite.surface == "ます"
                && linked(polite, "aux", state)
                && end.surface == "。"
                && linked(end, "punct", state) =>
        {
            "就會依安排"
        }
        [intent, cop, end]
            if intent.surface == "つもり"
                && intent.deprel == "root"
                && intent.head.is_none()
                && linked(tell, "acl", intent)
                && cop.surface == "です"
                && linked(cop, "cop", intent)
                && end.surface == "。"
                && linked(end, "punct", intent) =>
        {
            "我打算"
        }
        _ => return None,
    };
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if atoms.iter().any(|atom| atom.is_locked)
        || !atoms
            .windows(2)
            .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
        || locks.locks.iter().any(|lock| {
            lock.source_span.start_char < span.end_char
                && span.start_char < lock.source_span.end_char
        })
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, span.start_char)
    {
        return None;
    }
    let mut clauses = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, clause)| clause.sentence == sentence);
    let (first_id, first) = clauses.next()?;
    let (second_id, second) = clauses.next()?;
    if clauses.next().is_some()
        || first.span.start_char != span.start_char
        || first.span.end_char != comma.span.start_char
        || second.span.start_char != comma.span.end_char
        || second.span.end_char != span.end_char
    {
        return None;
    }
    let actor = nominal(actor)?;
    let object = nominal(object)?;
    let recipient = nominal(recipient)?;
    let prefix = format!("{actor}一確認完，");
    let split = prefix.chars().count();
    let text = format!("{prefix}{modal}通知{recipient}{object}。");
    let alignments = [
        (first_id, first.span, 0, split),
        (second_id, second.span, split, text.chars().count()),
    ]
    .into_iter()
    .map(
        |(clause, source_span, start_char, end_char)| ClauseAlignment {
            clause,
            sentence,
            source_span,
            target_span: Span {
                start_char,
                end_char,
            },
        },
    )
    .collect();
    Some((text, alignments))
}

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn nominal(atoms: &[Atom]) -> Option<String> {
    let (head, modifiers) = atoms.split_last()?;
    if head.upos != Some(Upos::Noun)
        || !modifiers
            .iter()
            .all(|atom| atom.upos == Some(Upos::Noun) && linked(atom, "compound", head))
    {
        return None;
    }
    let surface: String = atoms.iter().map(|atom| atom.surface.as_str()).collect();
    let text = match surface.as_str() {
        "担当者" => "負責人".to_owned(),
        "関係者" => "相關人員".to_owned(),
        _ => translate_single_ja_term(&surface, None, head.upos),
    };
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    fn translate(source: &str) -> crate::TranslatedDocument {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn notice_preserves_the_trigger_and_distinguishes_the_two_modalities() {
        for (tail, result) in [
            ("ことになっています", "就會依安排通知學生結果。"),
            ("つもりです", "我打算通知學生結果。"),
        ] {
            let source = format!("職員が確認し次第、結果を学生に知らせる{tail}。");
            let text = translate(&source);
            assert_eq!(text.target_text, format!("職員一確認完，{result}"));
            let [before, after] = text.clause_alignments.as_slice() else {
                panic!("expected two aligned clauses");
            };
            assert_eq!(
                before.target_span.end_char,
                "職員一確認完，".chars().count()
            );
            assert_eq!(after.target_span.start_char, before.target_span.end_char);
        }
    }

    #[test]
    fn unrelated_completion_trigger_is_unchanged() {
        assert_eq!(
            translate("先生が戻り次第、手紙を書くつもりです。").target_text,
            "老師次第回來，本來打算寫信。"
        );
    }
}
