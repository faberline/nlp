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

/// Render the result of a proven preparation condition when a meeting
/// provides the setting and the finite clause states whether a check is needed.
pub(super) fn meeting_result(atoms: &[Atom], conditional: bool) -> Option<String> {
    if atoms.iter().any(|atom| atom.is_locked)
        || !atoms
            .windows(2)
            .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
    {
        return None;
    }
    if conditional && let Some(text) = meeting_necessity(atoms) {
        return Some(text);
    }
    meeting_spend_time(atoms, conditional)
}

fn meeting_necessity(atoms: &[Atom]) -> Option<String> {
    let [
        meeting,
        de,
        wa,
        object @ ..,
        wo,
        action,
        need,
        marker,
        finite,
    ] = atoms
    else {
        return None;
    };
    if !meeting_setting(meeting, de, wa, action)
        || action.upos != Some(Upos::Verb)
        || action.lemma.as_deref().unwrap_or(&action.surface) != "確認する"
        || !matches!(action.deprel.as_str(), "acl" | "advcl")
        || action.head != need.doc_tok_idx
        || need.surface != "必要"
        || need.head != finite.doc_tok_idx
        || !linked(marker, "case", need)
        || finite.deprel != "root"
        || finite.head.is_some()
    {
        return None;
    }
    let modal = match (marker.surface.as_str(), finite.surface.as_str()) {
        ("が", "ある") => "有必要",
        ("は" | "が", "ない") => "不必",
        _ => return None,
    };
    let noun = object.last()?;
    if !linked(noun, "obj", action) || wo.surface != "を" || !linked(wo, "case", noun) {
        return None;
    }
    let target = noun_text(object)?;
    Some(format!("開會時就{modal}確認{target}"))
}

fn meeting_spend_time(atoms: &[Atom], conditional: bool) -> Option<String> {
    let [
        meeting,
        de,
        wa,
        object @ ..,
        no,
        confirm,
        ni,
        time,
        wo,
        spend,
        a,
        b,
        root,
    ] = atoms
    else {
        return None;
    };
    let noun = object.last()?;
    if !meeting_setting(meeting, de, wa, spend)
        || no.surface != "の"
        || !linked(no, "case", noun)
        || !linked(noun, "nmod", confirm)
        || confirm.surface != "確認"
        || !linked(confirm, "obl", spend)
        || ni.surface != "に"
        || !linked(ni, "case", confirm)
        || time.surface != "時間"
        || !linked(time, "obj", spend)
        || wo.surface != "を"
        || !linked(wo, "case", time)
        || spend.upos != Some(Upos::Verb)
        || spend.lemma.as_deref().unwrap_or(&spend.surface) != "かける"
        || root.deprel != "root"
        || root.head.is_some()
    {
        return None;
    }
    let modal = match (
        conditional,
        a.surface.as_str(),
        b.surface.as_str(),
        root.surface.as_str(),
    ) {
        (true, "ず", "に", "済む")
            if linked(a, "aux", spend)
                && linked(b, "case", spend)
                && linked(spend, "obl", root) =>
        {
            "就不必"
        }
        (false, "必要", "が", "ある")
            if linked(spend, "advcl", a) && linked(b, "case", a) && linked(a, "advcl", root) =>
        {
            "仍有必要"
        }
        _ => return None,
    };
    Some(format!("開會時{modal}花時間確認{}", noun_text(object)?))
}

fn meeting_setting(meeting: &Atom, de: &Atom, wa: &Atom, action: &Atom) -> bool {
    meeting.surface == "会議"
        && matches!(meeting.deprel.as_str(), "nsubj" | "obl")
        && action.doc_tok_idx.is_some()
        && meeting.head == action.doc_tok_idx
        && de.surface == "で"
        && wa.surface == "は"
        && linked(de, "case", meeting)
        && linked(wa, "case", meeting)
}

fn noun_text(object: &[Atom]) -> Option<String> {
    let (noun, modifiers) = object.split_last()?;
    if noun.upos != Some(Upos::Noun)
        || !modifiers
            .iter()
            .all(|atom| atom.upos == Some(Upos::Noun) && linked(atom, "compound", noun))
    {
        return None;
    }
    let surface: String = object.iter().map(|atom| atom.surface.as_str()).collect();
    let target = match surface.as_str() {
        "細部" => "細節".to_owned(),
        _ => translate_single_ja_term(&surface, None, noun.upos),
    };
    (!target.is_empty() && !target.chars().any(is_kana)).then_some(target)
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

    #[test]
    fn meeting_necessity_does_not_negate_the_check() {
        for (tail, expected) in [
            ("確認する必要がある", "開會時就有必要確認內容。"),
            ("確認する必要はない", "開會時就不必確認內容。"),
            ("確認しない", "在會議不確認內容。"),
        ] {
            let source = format!("情報を先に共有しておけば、会議では内容を{tail}。");
            assert_eq!(
                translate(&source).target_text,
                format!("如果事先分享資訊，{expected}")
            );
        }
    }

    #[test]
    fn spending_time_is_governed_by_the_result() {
        for (preparation, result, expected) in [
            (
                "おけば",
                "時間をかけずに済む",
                "如果事先分享資訊，開會時就不必花時間確認內容。",
            ),
            (
                "おいても",
                "時間をかける必要がある",
                "即使事先分享資訊，開會時仍有必要花時間確認內容。",
            ),
            (
                "おけば",
                "費用をかけずに済む",
                "如果事先分享資訊，在會議給內容的確認不掛上在了結費用。",
            ),
        ] {
            let source = format!("情報を先に共有して{preparation}、会議では内容の確認に{result}。");
            assert_eq!(translate(&source).target_text, expected);
        }
    }
}
