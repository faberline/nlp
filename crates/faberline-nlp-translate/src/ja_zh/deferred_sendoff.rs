//! Distinguish a deferred proposal from a person being seen off.
use super::{
    Atom, ClauseAlignment, Document, Upos, is_kana, is_motion_actor, render_clause_parts,
    translate_single_ja_term, verb_sense, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn nominal_valid(atoms: &[Atom]) -> Option<()> {
    if verb_sense::read_nominal(atoms).is_some() {
        return Some(());
    }
    let groups: Vec<_> = atoms.split(|a| a.surface == "の").collect();
    if groups.len() < 2 || groups.iter().any(|group| group.is_empty()) {
        return None;
    }
    let mut offset = 0;
    for (index, group) in groups.iter().enumerate() {
        let (head, modifiers) = group.split_last()?;
        if head.upos != Some(Upos::Noun)
            || head.doc_tok_idx.is_none()
            || modifiers
                .iter()
                .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
        {
            return None;
        }
        offset += group.len();
        if let Some(next) = groups.get(index + 1) {
            let marker = atoms.get(offset)?;
            if !linked(marker, "case", head) || !linked(head, "nmod", next.last()?) {
                return None;
            }
            offset += 1;
        }
    }
    Some(())
}

fn nominal_text(atoms: &[Atom]) -> Option<String> {
    nominal_valid(atoms)?;
    let mut text = String::new();
    for (index, atom) in atoms.iter().enumerate() {
        let next = atoms.get(index + 1).map(|a| a.surface.as_str());
        let part = match (atom.surface.as_str(), next) {
            ("の", _) => "的".to_owned(),
            ("利用", Some("規則")) => "使用".to_owned(),
            ("改訂", Some("案")) => "修訂".to_owned(),
            ("建物", _) => "建築物".to_owned(),
            ("玄関", _) => "入口".to_owned(),
            _ => translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos),
        };
        if part.is_empty() || part.chars().any(is_kana) {
            return None;
        }
        text.push_str(&part);
    }
    Some(text)
}

fn fiscal_time(atoms: &[Atom], verb: &Atom, until: &Atom) -> Option<&'static str> {
    let (head, text) = match atoms {
        [next, year]
            if next.surface == "次" && year.surface == "年度" && linked(next, "compound", year) =>
        {
            (year, "下一年度")
        }
        [year] if year.surface == "来年度" => (year, "下年度"),
        _ => return None,
    };
    (until.surface == "まで" && linked(until, "case", head) && linked(head, "obl", verb))
        .then_some(text)
}

fn proposal(atoms: &[Atom], verb: &Atom) -> Option<String> {
    nominal_valid(atoms)?;
    let subject = atoms.last()?;
    if subject.surface != "案" || !linked(subject, "nsubj", verb) {
        return None;
    }
    nominal_text(atoms)
}

// The reported route already proves its frame; share the same proposal/time
// checks and do not add an actor or a promise of resumption.
pub(super) fn reported_future(
    subject: &[Atom],
    time: &Atom,
    until: &Atom,
    verb: &Atom,
    passive: &Atom,
) -> Option<String> {
    if verb.lemma.as_deref() != Some("見送る")
        || passive.surface != "れる"
        || !linked(passive, "aux", verb)
    {
        return None;
    }
    let subject = proposal(subject, verb)?;
    let endpoint = fiscal_time(std::slice::from_ref(time), verb, until)?;
    Some(format!("{subject}將暫緩至{endpoint}，"))
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [roles @ .., verb, passive, past, end] = atoms else {
        return None;
    };
    if verb.lemma.as_deref() != Some("見送る")
        || verb.deprel != "root"
        || verb.head.is_some()
        || verb.doc_tok_idx.is_none()
        || passive.surface != "れ"
        || passive.lemma.as_deref() != Some("れる")
        || !linked(passive, "aux", verb)
        || past.surface != "た"
        || !linked(past, "aux", verb)
        || end.surface != "。"
        || !linked(end, "punct", verb)
    {
        return None;
    }
    let [before @ .., until] = roles else {
        return None;
    };
    if until.surface != "まで" {
        return None;
    }
    let case_index = before
        .iter()
        .position(|a| matches!(a.surface.as_str(), "は" | "が"))?;
    let (subject, rest) = before.split_at(case_index);
    let (topic, mut endpoint) = rest.split_first()?;
    let subject_head = subject.last()?;
    if !linked(topic, "case", subject_head) || !linked(subject_head, "nsubj", verb) {
        return None;
    }
    let comma = endpoint.first().filter(|a| a.surface == "、");
    if comma.is_some() {
        endpoint = &endpoint[1..];
    }
    let (first, second) = if let Some(person) = proposal(subject, verb) {
        let time = fiscal_time(endpoint, verb, until)?;
        (person, format!("已暫緩至{time}。"))
    } else {
        let subject_node = verb_sense::read_nominal(subject)?;
        if !subject_node.person()
            || (subject_node.head().upos == Some(Upos::Pron)
                && !is_motion_actor(subject_node.head()))
        {
            return None;
        }
        let place = verb_sense::read_nominal(endpoint)?;
        if !place.place()
            || !linked(place.head(), "obl", verb)
            || !linked(until, "case", place.head())
        {
            return None;
        }
        let person = nominal_text(subject)?;
        let location = nominal_text(endpoint)?;
        (String::new(), format!("有人陪{person}到{location}道別了。"))
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    match (comma, clauses.as_slice()) {
        (Some(comma), [(_, first_clause), (_, second_clause)])
            if !first.is_empty()
                && linked(comma, "punct", verb)
                && first_clause.span.start_char == span.start_char
                && first_clause.span.end_char == comma.span.start_char
                && second_clause.span.start_char == comma.span.end_char
                && second_clause.span.end_char == span.end_char =>
        {
            render_clause_parts(
                doc,
                sentence,
                [(first_clause.span, first), (second_clause.span, second)],
            )
        }
        (None, [(_, clause)]) if clause.span == span => {
            render_clause_parts(doc, sentence, [(span, format!("{first}{second}"))])
        }
        _ => None,
    }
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
    fn passive_proposal_time_and_person_place_are_distinct() {
        let glossary = TranslationGlossary::new();
        for (source, expected, clauses) in [
            (
                "計画案は、来年度まで見送られた。",
                "計畫案已暫緩至下年度。",
                2,
            ),
            ("彼女は駅まで見送られた。", "有人陪她到車站道別了。", 1),
        ] {
            let result = translate(source, &glossary);
            assert_eq!(result.target_text, expected);
            assert_eq!(result.clause_alignments.len(), clauses);
            assert_eq!(
                result
                    .clause_alignments
                    .first()
                    .unwrap()
                    .target_span
                    .start_char,
                0
            );
            assert_eq!(
                result
                    .clause_alignments
                    .last()
                    .unwrap()
                    .target_span
                    .end_char,
                expected.chars().count()
            );
            assert!(
                result
                    .clause_alignments
                    .windows(2)
                    .all(|w| w[0].target_span.end_char == w[1].target_span.start_char)
            );
            if clauses == 2 {
                let comma = source.chars().position(|c| c == '、').unwrap();
                assert_eq!(
                    result.clause_alignments[0].source_span,
                    super::super::Span {
                        start_char: 0,
                        end_char: comma
                    }
                );
                assert_eq!(
                    result.clause_alignments[1].source_span,
                    super::super::Span {
                        start_char: comma + 1,
                        end_char: source.chars().count()
                    }
                );
            }
        }
    }

    #[test]
    fn active_uncertain_negative_quotes_and_locks_keep_their_path() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "担当者が計画案を来年度まで見送った。",
                "擔當者連明年度都目送了計畫案。",
            ),
            ("計画案は見送られた。", "計畫案被目送了。"),
            ("荷物は駅まで見送られた。", "荷物被連車站都目送了。"),
            ("作業は来年度まで見送られた。", "作業被連明年度都目送了。"),
            (
                "計画案は、来年度まで見送られなかった。",
                "計畫案，被連明年度都沒有目送。",
            ),
            (
                "彼は「計画案は、来年度まで見送られた。」と言った。",
                "他「計畫案，被連明年度都目送了。」說了。",
            ),
            (
                "彼は“計画案は、来年度まで見送られた。”と言った。",
                "他計畫案，被連明年度都目送了。說了。",
            ),
            (
                "彼は\"計画案は、来年度まで見送られた。\"と言った。",
                "他計畫案，被連明年度都目送了。說了。",
            ),
            (
                "彼は話した。「\n\n計画案は、来年度まで見送られた。\n\n以上。」",
                "他說了。「\n\n計畫案，被連明年度都目送了。\n\n以上。」",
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
            canonical: "計画案".into(),
            surfaces: vec!["計画案".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定提案".into())]),
            ..GlossaryEntry::default()
        });
        let result = translate("計画案は、来年度まで見送られた。", &locked);
        assert!(result.target_text.contains("指定提案"));
        assert!(!result.target_text.contains("暫緩"));
    }
}
