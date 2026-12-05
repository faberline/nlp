//! Preserve the proposition whose confirmation controls an action.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, render_clause_parts,
    translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}
fn term(atom: &Atom) -> Option<String> {
    let text = translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}
fn nominal(atoms: &[Atom]) -> Option<String> {
    let (head, modifiers) = atoms.split_last()?;
    if head.upos != Some(Upos::Noun)
        || modifiers
            .iter()
            .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
    {
        return None;
    }
    if atoms.len() == 2 && atoms[0].surface == "申請" && head.surface == "書" {
        return Some("申請表".to_owned());
    }
    if atoms.len() == 2 && atoms[0].surface == "参加" && head.surface == "者" {
        return Some("參與者".to_owned());
    }
    let mut text = String::new();
    for atom in atoms {
        text.push_str(&term(atom)?);
    }
    Some(text)
}

fn filled_proposition(atoms: &[Atom]) -> Option<(String, &Atom)> {
    let [
        all,
        no,
        form @ ..,
        ni,
        required,
        item_modifier,
        item,
        ga,
        fill,
        sa,
        passive,
        past,
    ] = atoms
    else {
        return None;
    };
    let form_head = form.last()?;
    if all.surface != "すべて"
        || !linked(all, "nmod", form_head)
        || no.surface != "の"
        || !linked(no, "case", all)
        || !linked(form_head, "obl", required)
        || ni.surface != "に"
        || !linked(ni, "case", form_head)
        || required.surface != "必要"
        || !linked(required, "amod", item)
        || !linked(item_modifier, "compound", item)
        || item.upos != Some(Upos::Noun)
        || ga.surface != "が"
        || !linked(ga, "case", item)
        || !linked(item, "nsubj", sa)
        || fill.surface != "記入"
        || !linked(fill, "obl", sa)
        || sa.surface != "さ"
        || sa.lemma.as_deref() != Some("する")
        || passive.surface != "れ"
        || passive.lemma.as_deref() != Some("れる")
        || !linked(passive, "aux", sa)
        || past.surface != "た"
        || !linked(past, "aux", sa)
    {
        return None;
    }
    let item_text = nominal(&[item_modifier.clone(), item.clone()])?;
    Some((
        format!("所有{}的必要{item_text}都已填寫", nominal(form)?),
        sa,
    ))
}

fn understanding_proposition(atoms: &[Atom]) -> Option<(String, &Atom)> {
    let [
        people @ ..,
        all,
        ga,
        reason_owner,
        no,
        reason,
        wo,
        understand,
        past,
    ] = atoms
    else {
        return None;
    };
    if people.is_empty()
        || all.surface != "全員"
        || people.iter().any(|a| !linked(a, "compound", all))
        || ga.surface != "が"
        || !linked(ga, "case", all)
        || !linked(all, "nsubj", understand)
        || reason_owner.upos != Some(Upos::Noun)
        || !linked(reason_owner, "nmod", reason)
        || no.surface != "の"
        || !linked(no, "case", reason_owner)
        || reason.surface != "理由"
        || !linked(reason, "obj", understand)
        || wo.surface != "を"
        || !linked(wo, "case", reason)
        || understand.lemma.as_deref() != Some("理解する")
        || past.surface != "た"
        || !linked(past, "aux", understand)
    {
        return None;
    }
    // The parser attaches each member of the human compound to 全員.
    let people_text =
        if people.len() == 2 && people[0].surface == "参加" && people[1].surface == "者" {
            "參與者".to_owned()
        } else if people.len() == 1 {
            term(&people[0])?
        } else {
            return None;
        };
    Some((
        format!("所有{people_text}都已理解{}的理由", term(reason_owner)?),
        understand,
    ))
}

fn condition(atoms: &[Atom], comma: &Atom) -> Option<(String, bool, usize)> {
    let (body, to, check, ability, negative, governor) = match atoms {
        [body @ .., to, check, ability, not, limit]
            if not.surface == "ない"
                && linked(not, "aux", ability)
                && matches!(limit.surface.as_str(), "限り" | "かぎり")
                && limit.upos == Some(Upos::Verb)
                && matches!(limit.lemma.as_deref(), Some("限る" | "かぎる"))
                && limit.deprel == "advcl"
                && linked(ability, "advcl", limit)
                && linked(comma, "punct", limit)
                && check.surface == "確認"
                && linked(check, "compound", ability) =>
        {
            (body, to, check, ability, true, limit.head?)
        }
        [body @ .., to, check, ability, ba]
            if ba.surface == "ば"
                && ability.deprel == "advcl"
                && linked(ba, "mark", ability)
                && linked(comma, "punct", ability)
                && check.surface == "確認"
                && linked(check, "obl", ability) =>
        {
            (body, to, check, ability, false, ability.head?)
        }
        _ => return None,
    };
    if ability.upos != Some(Upos::Verb)
        || ability.lemma.as_deref() != Some("できる")
        || to.surface != "と"
        || check.surface != "確認"
    {
        return None;
    }
    let (proposition, embedded) =
        filled_proposition(body).or_else(|| understanding_proposition(body))?;
    if !linked(to, "case", embedded) || !linked(embedded, "obl", ability) {
        return None;
    }
    Some((
        format!(
            "{}能確認{proposition}，",
            if negative { "除非" } else { "如果" }
        ),
        negative,
        governor,
    ))
}

fn conclusion(atoms: &[Atom], negative: bool) -> Option<String> {
    let (object, case, action_root, terminal) = if negative {
        match atoms {
            [object @ .., wo, finish, su, beki, de, wa, nai, end]
                if finish.surface == "終了"
                    && su.surface == "す"
                    && linked(finish, "compound", su)
                    && beki.surface == "べき"
                    && linked(beki, "aux", su)
                    && de.surface == "で"
                    && linked(de, "mark", su)
                    && wa.surface == "は"
                    && linked(wa, "case", su)
                    && nai.surface == "ない"
                    && linked(su, "nsubj", nai)
                    && nai.deprel == "root"
                    && nai.head.is_none()
                    && end.surface == "。"
                    && linked(end, "punct", nai) =>
            {
                (object, wo, nai, "否則不應")
            }
            [object @ .., wo, finish, beki, de, wa, nai, end]
                if finish.surface == "終える"
                    && beki.surface == "べき"
                    && linked(beki, "aux", finish)
                    && de.surface == "で"
                    && linked(de, "mark", finish)
                    && wa.surface == "は"
                    && linked(wa, "case", finish)
                    && nai.surface == "ない"
                    && linked(finish, "nsubj", nai)
                    && nai.deprel == "root"
                    && nai.head.is_none()
                    && end.surface == "。"
                    && linked(end, "punct", nai) =>
            {
                (object, wo, finish, "否則不應")
            }
            _ => return None,
        }
    } else {
        let [object @ .., wo, finish, te, good, end] = atoms else {
            return None;
        };
        if finish.lemma.as_deref() != Some("終了する")
            || !linked(finish, "advcl", good)
            || te.surface != "て"
            || !linked(te, "mark", finish)
            || good.surface != "よい"
            || good.deprel != "root"
            || good.head.is_some()
            || end.surface != "。"
            || !linked(end, "punct", good)
        {
            return None;
        }
        (object, wo, finish, "就可以")
    };
    let head = object.last()?;
    if case.surface != "を" || !linked(case, "case", head) || !linked(head, "obj", action_root) {
        return None;
    }
    let text = if object.len() == 1 && head.surface == "受付" {
        "停止受理".to_owned()
    } else {
        format!("結束{}", nominal(object)?)
    };
    Some(format!("{terminal}{text}。"))
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    // Reject unrelated clauses before the full token/quote verification.
    if !atoms.iter().any(|a| a.surface == "確認")
        || !atoms.iter().any(|a| a.lemma.as_deref() == Some("できる"))
        || atoms.last()?.surface != "。"
    {
        return None;
    }
    let comma_index = atoms.iter().position(|a| a.surface == "、")?;
    let (before, rest) = atoms.split_at(comma_index);
    let (comma, after) = rest.split_first()?;
    let (first, negative, governor) = condition(before, comma)?;
    if !after.iter().any(|a| a.doc_tok_idx == Some(governor)) {
        return None;
    }
    let second = conclusion(after, negative)?;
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
                first,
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

    fn translate(
        source: &str,
        glossary: &TranslationGlossary,
    ) -> crate::schema::TranslatedDocument {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn confirmation_conditions_keep_the_complete_proposition_and_modal() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "すべての登録書に必要事項が記入されたと確認できない限り、受付を終了すべきではない。",
                "除非能確認所有登錄書的必要事項都已填寫，否則不應停止受理。",
            ),
            (
                "すべての登録書に必要事項が記入されたと確認できれば、受付を終了してよい。",
                "如果能確認所有登錄書的必要事項都已填寫，就可以停止受理。",
            ),
            (
                "職員全員が修正の理由を理解したと確認できないかぎり、会議を終えるべきではない。",
                "除非能確認所有職員都已理解修正的理由，否則不應結束會議。",
            ),
        ] {
            let result = translate(source, &glossary);
            assert_eq!(result.target_text, expected, "{source}");
            let comma = source.chars().position(|c| c == '、').unwrap();
            let target = expected.chars().position(|c| c == '，').unwrap() + 1;
            assert_eq!(result.clause_alignments.len(), 2);
            assert_eq!(
                result.clause_alignments[0].source_span,
                super::Span {
                    start_char: 0,
                    end_char: comma
                }
            );
            assert_eq!(
                result.clause_alignments[1].source_span,
                super::Span {
                    start_char: comma + 1,
                    end_char: source.chars().count()
                }
            );
            assert_eq!(
                result.clause_alignments[0].target_span,
                super::Span {
                    start_char: 0,
                    end_char: target
                }
            );
            assert_eq!(
                result.clause_alignments[1].target_span,
                super::Span {
                    start_char: target,
                    end_char: expected.chars().count()
                }
            );
        }
    }

    #[test]
    fn other_modals_limits_questions_quotes_and_locks_keep_their_path() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "すべての登録書に必要事項が記入されたと確認できない限り、受付を終了してよい。",
                "必要的事項給すべて的登錄書記入された和確認不能夠限度，結束受付，好。",
            ),
            (
                "すべての登録書に必要事項が記入されたと確認できれば、受付を終了すべきではない。",
                "如果必要的事項給すべて的登錄書記入された和確認能夠，終了す應當沒有受付。",
            ),
            ("受付を終了してよい。", "結束受付，好。"),
            ("人数を二十人に限る。", "給十人二限於人數。"),
            (
                "職員全員が修正の理由を理解したと確認できないかぎり、会議を終えるべきではない？",
                "職員全員理解了修正的理由的確認不能夠かぎり，不是結束應當是會議？",
            ),
            (
                "彼は「職員全員が修正の理由を理解したと確認できないかぎり、会議を終えるべきではない。」と言った。",
                "他「職員全員理解了修正的理由的確認不能夠かぎり，不是結束應當是會議。」說了。",
            ),
            (
                "彼は“職員全員が修正の理由を理解したと確認できないかぎり、会議を終えるべきではない。”と言った。",
                "他職員全員理解了修正的理由的確認不能夠かぎり，不是結束應當是會議。說了。",
            ),
            (
                "彼は\"職員全員が修正の理由を理解したと確認できないかぎり、会議を終えるべきではない。\"と言った。",
                "他職員全員理解了修正的理由的確認不能夠かぎり，不是結束應當是會議。說了。",
            ),
            (
                "彼は話した。「\n\n職員全員が修正の理由を理解したと確認できないかぎり、会議を終えるべきではない。\n\n以上。」",
                "他說了。「\n\n職員全員理解了修正的理由的確認不能夠かぎり，不是結束應當是會議。\n\n以上。」",
            ),
        ] {
            assert_eq!(
                translate(source, &glossary).target_text,
                expected,
                "{source}"
            );
        }
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "修正".into(),
            surfaces: vec!["修正".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定變更".into())]),
            ..GlossaryEntry::default()
        });
        let result = translate(
            "職員全員が修正の理由を理解したと確認できないかぎり、会議を終えるべきではない。",
            &locked,
        );
        assert!(result.target_text.contains("指定變更"));
        assert!(!result.target_text.contains("除非能確認"));
    }
}
