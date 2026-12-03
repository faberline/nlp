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
    if let Some(text) = counter_checking_result(atoms, conditional) {
        return Some(text);
    }
    if conditional && let Some(text) = meeting_necessity(atoms) {
        return Some(text);
    }
    meeting_spend_time(atoms, conditional)
}

/// Render the adopted affirmative counter-check result after a proven
/// preparation condition or concession.
fn counter_checking_result(atoms: &[Atom], conditional: bool) -> Option<String> {
    let [counter, de, wa, object @ .., wo, action] = atoms else {
        return None;
    };
    if counter.surface != "窓口"
        || counter.upos != Some(Upos::Noun)
        || !(linked(counter, "nsubj", action) || linked(counter, "obl", action))
        || de.surface != "で"
        || wa.surface != "は"
        || !linked(de, "case", counter)
        || !linked(wa, "case", counter)
        || action.upos != Some(Upos::Verb)
        || action.surface != "確認する"
        || action
            .lemma
            .as_deref()
            .is_some_and(|lemma| lemma != "確認する")
        || action.deprel != "root"
        || action.head.is_some()
    {
        return None;
    }
    let noun = object.last()?;
    if !linked(noun, "obj", action) || wo.surface != "を" || !linked(wo, "case", noun) {
        return None;
    }
    let target = noun_text(object)?;
    let result = if conditional { "就會" } else { "仍會" };
    Some(format!("櫃檯{result}確認{target}"))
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
    use super::{Atom, Upos, meeting_result};
    use crate::{
        Span, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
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

    fn counter_atom(
        surface: &str,
        upos: Upos,
        index: usize,
        head: Option<usize>,
        deprel: &str,
        start: usize,
    ) -> Atom {
        Atom {
            span: Span {
                start_char: start,
                end_char: start + surface.chars().count(),
            },
            surface: surface.to_owned(),
            lemma: None,
            upos: Some(upos),
            doc_tok_idx: Some(index),
            head,
            deprel: deprel.to_owned(),
            is_locked: false,
        }
    }

    fn counter_clause() -> Vec<Atom> {
        vec![
            counter_atom("窓口", Upos::Noun, 0, Some(6), "nsubj", 0),
            counter_atom("で", Upos::Adp, 1, Some(0), "case", 2),
            counter_atom("は", Upos::Adp, 2, Some(0), "case", 3),
            counter_atom("申請", Upos::Noun, 3, Some(4), "compound", 4),
            counter_atom("内容", Upos::Noun, 4, Some(6), "obj", 6),
            counter_atom("を", Upos::Adp, 5, Some(4), "case", 8),
            counter_atom("確認する", Upos::Verb, 6, None, "root", 9),
        ]
    }

    #[test]
    fn counter_checking_requires_one_linked_root_and_complete_object() {
        let atoms = counter_clause();
        assert_eq!(
            meeting_result(&atoms, true).as_deref(),
            Some("櫃檯就會確認申請內容")
        );
        assert_eq!(
            meeting_result(&atoms, false).as_deref(),
            Some("櫃檯仍會確認申請內容")
        );

        let mut detached_counter = atoms.clone();
        detached_counter[0].head = Some(99);
        assert_eq!(meeting_result(&detached_counter, true), None);

        let mut detached_object = atoms.clone();
        detached_object[4].deprel = "nmod".to_owned();
        assert_eq!(meeting_result(&detached_object, true), None);

        let mut detached_modifier = atoms.clone();
        detached_modifier[3].head = Some(6);
        assert_eq!(meeting_result(&detached_modifier, true), None);

        let mut unowned_role = atoms.clone();
        unowned_role.insert(
            3,
            counter_atom("担当者", Upos::Noun, 7, Some(6), "nsubj", 4),
        );
        for atom in &mut unowned_role[4..] {
            atom.span.start_char += 3;
            atom.span.end_char += 3;
        }
        assert_eq!(meeting_result(&unowned_role, true), None);

        let mut detached_case = atoms.clone();
        detached_case[5].head = Some(6);
        assert_eq!(meeting_result(&detached_case, true), None);

        let mut non_root = atoms.clone();
        non_root[6].deprel = "advcl".to_owned();
        non_root[6].head = Some(8);
        assert_eq!(meeting_result(&non_root, true), None);

        let mut past = atoms.clone();
        past[6].surface = "確認した".to_owned();
        past[6].lemma = Some("確認する".to_owned());
        past[6].span.end_char = 11;
        assert_eq!(meeting_result(&past, true), None);

        let mut negative = atoms.clone();
        negative[6].surface = "確認しない".to_owned();
        negative[6].lemma = Some("確認する".to_owned());
        negative[6].span.end_char = 14;
        assert_eq!(meeting_result(&negative, true), None);

        let mut locked = atoms;
        locked[4].is_locked = true;
        assert_eq!(meeting_result(&locked, true), None);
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
    fn affirmative_counter_check_follows_the_proven_preparation_mode() {
        for (source, expected) in [
            (
                "必要な書類を前日までにそろえておけば、窓口では申請内容を確認する。",
                "如果最晚在前一天備齊必要文件，櫃檯就會確認申請內容。",
            ),
            (
                "必要な書類を前日までにそろえておいても、窓口では申請内容を確認する。",
                "即使最晚在前一天備齊必要文件，櫃檯仍會確認申請內容。",
            ),
            (
                "資料を先に共有しておけば、会議では細部を確認する必要がある。",
                "如果事先分享資料，開會時就有必要確認細節。",
            ),
            (
                "資料を先に共有しておけば、会議では細部を確認する必要はない。",
                "如果事先分享資料，開會時就不必確認細節。",
            ),
            (
                "資料を先に共有しておけば、会議では細部の確認に時間をかけずに済む。",
                "如果事先分享資料，開會時就不必花時間確認細節。",
            ),
            (
                "資料を先に共有しておいても、会議では細部の確認に時間をかける必要がある。",
                "即使事先分享資料，開會時仍有必要花時間確認細節。",
            ),
        ] {
            assert_eq!(translate(source).target_text, expected, "{source}");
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
