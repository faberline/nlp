//! A completed preparation can be the condition or the concession for another action.
use super::{Atom, Upos, is_kana, translate_single_ja_term};

pub(super) fn leading_clause(atoms: &[Atom]) -> Option<(usize, String)> {
    if atoms
        .iter()
        .any(|atom| atom.is_locked || atom.doc_tok_idx.is_none())
    {
        return None;
    }
    let comma_at = atoms.iter().position(|atom| atom.surface == "、")?;
    let comma = &atoms[comma_at];
    let before = &atoms[..comma_at];
    let following = &atoms[comma_at + 1..];
    if !before
        .windows(2)
        .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
        || before.last()?.span.end_char != comma.span.start_char
    {
        return None;
    }
    let (arguments, action, prep, connective) = match before {
        [arguments @ .., action, link, prep, marker]
            if matches!(link.surface.as_str(), "て" | "で")
                && linked(link, "mark", action)
                && prep.lemma.as_deref() == Some("おく")
                && prep.surface == "おけ"
                && prep.deprel == "advcl"
                && linked(action, "advcl", prep)
                && marker.surface == "ば"
                && linked(marker, "mark", prep)
                && linked(comma, "punct", prep) =>
        {
            (arguments, action, prep, "如果")
        }
        [arguments @ .., action, link, prep, te, mo]
            if matches!(link.surface.as_str(), "て" | "で")
                && linked(link, "mark", action)
                && prep.surface == "おい"
                && te.surface == "て"
                && linked(te, "mark", prep)
                && mo.surface == "も"
                && linked(mo, "case", prep)
                && action.deprel == "advcl"
                && action.head == prep.head
                && linked(comma, "punct", action) =>
        {
            (arguments, action, prep, "即使")
        }
        _ => return None,
    };
    if action.upos != Some(Upos::Verb)
        || !following
            .iter()
            .any(|atom| atom.upos == Some(Upos::Verb) && atom.doc_tok_idx == prep.head)
    {
        return None;
    }
    let (qualifier, arguments) = match arguments {
        [needed, na, object, ..]
            if needed.surface == "必要"
                && na.surface == "な"
                && linked(needed, "amod", object)
                && linked(na, "discourse", needed) =>
        {
            ("必要", &arguments[2..])
        }
        _ => ("", arguments),
    };
    let (object, case, time) = match arguments {
        [object, case, order] | [order, object, case]
            if order.surface == "先に" && linked(order, "advmod", action) =>
        {
            (object, case, "事先")
        }
        [object, case, day, until, ni]
            if day.surface == "前日"
                && linked(day, "obl", action)
                && until.surface == "まで"
                && linked(until, "case", day)
                && ni.surface == "に"
                && linked(ni, "case", day) =>
        {
            (object, case, "最晚在前一天")
        }
        _ => return None,
    };
    if object.upos != Some(Upos::Noun)
        || !linked(object, "obj", action)
        || case.surface != "を"
        || !linked(case, "case", object)
    {
        return None;
    }
    let (verb, object) = match (action.lemma.as_deref()?, object.surface.as_str()) {
        ("そろえる", "書類") => ("備齊", "文件".to_owned()),
        ("共有する", _) => (
            "分享",
            translate_single_ja_term(&object.surface, object.lemma.as_deref(), object.upos),
        ),
        _ => return None,
    };
    if object.is_empty() || object.chars().any(is_kana) {
        return None;
    }
    Some((
        comma_at,
        format!("{connective}{time}{verb}{qualifier}{object}"),
    ))
}

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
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
    fn preparation_relations_follow_the_same_action() {
        for (suffix, expected) in [
            ("おけば", "如果事先分享資訊，"),
            ("おいても", "即使事先分享資訊，"),
        ] {
            let source = format!("情報を先に共有して{suffix}、職員は内容を読みます。");
            let out = translate(&source);
            assert_eq!(out.target_text, format!("{expected}職員讀內容。"));
            let [first, second] = out.clause_alignments.as_slice() else {
                panic!("expected two clause alignments");
            };
            assert_eq!(first.target_span.end_char, expected.chars().count());
            assert_eq!(second.target_span.start_char, first.target_span.end_char);
        }
    }

    #[test]
    fn literal_placement_and_an_unmarked_sequence_keep_their_rendering() {
        assert_eq!(
            translate("資料を机の上に置いても、職員は内容を読みません。").target_text,
            "在書桌上面放置也資料，職員不讀內容。"
        );
        assert_eq!(
            translate("資料を先に共有して、職員は結果を知らせました。").target_text,
            "先に分享資料，職員通知了結果。"
        );
    }
}
