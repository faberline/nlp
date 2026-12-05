//! Keep appearance attached to the proposition it qualifies.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, translate_single_ja_term,
    verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}
fn term(a: &Atom) -> Option<String> {
    let text = translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos);
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}

// The object is the established 事実関係 collocation, not an arbitrary
// occurrence of 事実 as an adverb. Preserve appearance versus assertion.
pub(super) fn acknowledgment(atoms: &[Atom]) -> Option<(&'static str, bool, usize)> {
    let atoms = super::core_non_punct(atoms);
    let [fact, relation, wo, verb, past, rest @ ..] = atoms else {
        return None;
    };
    if fact.surface != "事実"
        || relation.surface != "関係"
        || !linked(fact, "advmod", verb)
        || !linked(relation, "obj", verb)
        || wo.surface != "を"
        || !linked(wo, "case", relation)
        || verb.lemma.as_deref() != Some("認める")
        || verb.deprel != "advcl"
        || past.surface != "た"
        || !linked(past, "aux", verb)
        || atoms.iter().any(|a| a.is_locked || a.doc_tok_idx.is_none())
        || atoms
            .windows(2)
            .any(|w| w[0].span.end_char != w[1].span.start_char)
    {
        return None;
    }
    match rest {
        [you, de, i, te]
            if you.surface == "よう"
                && linked(you, "aux", verb)
                && de.surface == "で"
                && linked(de, "mark", verb)
                && i.lemma.as_deref() == Some("いる")
                && i.deprel == "advcl"
                && te.surface == "て"
                && linked(te, "mark", i) =>
        {
            Some(("看似承認了事實", true, i.head?))
        }
        [u, e, de]
            if u.surface == "う"
                && linked(u, "aux", verb)
                && e.surface == "え"
                && e.deprel == "obl"
                && de.surface == "で"
                && linked(de, "case", e) =>
        {
            Some(("承認了事實", false, e.head?))
        }
        _ => None,
    }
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
    let mut result = String::new();
    for atom in atoms {
        result.push_str(&term(atom)?);
    }
    Some(result)
}

// The appearance applies to coverage; the second clause independently
// denies that the conditions forming a comparison premise were documented.
pub(super) fn coverage_sentence(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let comma_index = atoms.iter().position(|a| a.surface == "、")?;
    let (front, rest) = atoms.split_at(comma_index);
    let (comma, rear) = rest.split_first()?;
    let topic_index = front.iter().position(|a| a.surface == "は")?;
    let (subject, rest) = front.split_at(topic_index);
    let [
        topic,
        glance,
        do_glance,
        to,
        object @ ..,
        wo,
        cover,
        do_cover,
        te,
        state,
        you,
        copula,
        ga,
    ] = rest
    else {
        return None;
    };
    let subject_head = subject.last()?;
    let object_head = object.last()?;
    if !linked(topic, "case", subject_head)
        || !linked(subject_head, "nsubj", do_glance)
        || glance.surface != "一見"
        || !linked(glance, "advmod", do_glance)
        || do_glance.surface != "する"
        || !linked(do_glance, "obl", cover)
        || to.surface != "と"
        || !linked(to, "case", do_glance)
        || wo.surface != "を"
        || !linked(wo, "case", object_head)
        || !linked(object_head, "obj", cover)
        || cover.surface != "網羅"
        || !linked(cover, "advcl", do_cover)
        || do_cover.lemma.as_deref() != Some("する")
        || !linked(do_cover, "advcl", state)
        || te.surface != "て"
        || !linked(te, "mark", do_cover)
        || state.surface != "いる"
        || you.surface != "よう"
        || !linked(you, "aux", state)
        || copula.surface != "だ"
        || !linked(copula, "aux", state)
        || ga.surface != "が"
        || !linked(ga, "case", state)
        || !linked(comma, "punct", state)
    {
        return None;
    }
    let [
        comparison @ ..,
        no,
        premise,
        to,
        becomes,
        condition,
        wa,
        write,
        sa,
        passive,
        te,
        be,
        negative,
        end,
    ] = rear
    else {
        return None;
    };
    let comparison_head = comparison.last()?;
    if !linked(state, "nsubj", becomes)
        || no.surface != "の"
        || !linked(no, "case", comparison_head)
        || !linked(comparison_head, "nmod", premise)
        || premise.surface != "前提"
        || !linked(premise, "obl", becomes)
        || to.surface != "と"
        || !linked(to, "case", premise)
        || becomes.lemma.as_deref().unwrap_or(&becomes.surface) != "なる"
        || !linked(becomes, "acl", condition)
        || condition.upos != Some(Upos::Noun)
        || !linked(condition, "nsubj", sa)
        || wa.surface != "は"
        || !linked(wa, "case", condition)
        || write.surface != "明記"
        || !linked(write, "obl", sa)
        || sa.surface != "さ"
        || sa.lemma.as_deref() != Some("する")
        || !linked(sa, "advcl", be)
        || passive.surface != "れ"
        || passive.lemma.as_deref() != Some("れる")
        || !linked(passive, "aux", sa)
        || te.surface != "て"
        || !linked(te, "mark", sa)
        || be.surface != "い"
        || be.deprel != "root"
        || be.head.is_some()
        || negative.surface != "ない"
        || !linked(negative, "aux", be)
        || end.surface != "。"
        || !linked(end, "punct", be)
    {
        return None;
    }
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let first = format!("{}乍看似乎涵蓋了{}，", nominal(subject)?, nominal(object)?);
    let second = format!(
        "但作為{}前提的{}未明確記載。",
        nominal(comparison)?,
        term(condition)?
    );
    super::render_clause_parts(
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

// 目を通す is an idiom for reading the material, not moving an eye.
pub(super) fn reading_sentence(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [
        occasion,
        during,
        first_comma,
        actor,
        topic,
        distributed,
        material,
        ni,
        eye,
        wo,
        read,
        read_past,
        rest @ ..,
    ] = atoms
    else {
        return None;
    };
    if occasion.upos != Some(Upos::Noun)
        || during.surface != "中"
        || !linked(occasion, "compound", during)
        || first_comma.surface != "、"
        || actor.upos != Some(Upos::Pron)
        || !matches!(actor.surface.as_str(), "彼" | "彼女")
        || topic.surface != "は"
        || !linked(topic, "case", actor)
        || distributed.surface != "配布"
        || material.upos != Some(Upos::Noun)
        || !linked(distributed, "compound", material)
        || ni.surface != "に"
        || !linked(ni, "case", material)
        || !linked(material, "obl", read)
        || eye.surface != "目"
        || !linked(eye, "obj", read)
        || wo.surface != "を"
        || !linked(wo, "case", eye)
        || read.lemma.as_deref() != Some("通す")
        || !linked(actor, "nsubj", read)
        || read_past.surface != "た"
        || !linked(read_past, "aux", read)
    {
        return None;
    }
    let (appearance, contrast, second_comma, rear) = match rest {
        [you, ni, see, past, ga, comma, rear @ ..]
            if you.surface == "よう"
                && linked(you, "aux", read)
                && ni.surface == "に"
                && linked(ni, "case", read)
                && see.lemma.as_deref() == Some("見える")
                && linked(read, "obl", see)
                && past.surface == "た"
                && linked(past, "aux", see)
                && ga.surface == "が"
                && linked(ga, "case", see) =>
        {
            (true, see, comma, rear)
        }
        [ga, comma, rear @ ..] if ga.surface == "が" && linked(ga, "case", read) => {
            (false, read, comma, rear)
        }
        _ => return None,
    };
    let [question, to, wa, answer, negative, past, end] = rear else {
        return None;
    };
    if second_comma.surface != "、"
        || !linked(second_comma, "punct", contrast)
        || !linked(first_comma, "punct", answer)
        || answer.lemma.as_deref() != Some("答える")
        || answer.deprel != "root"
        || answer.head.is_some()
        || answer.doc_tok_idx.is_none()
        || question.upos != Some(Upos::Noun)
        || !linked(question, "nsubj", answer)
        || to.surface != "に"
        || !linked(to, "case", question)
        || wa.surface != "は"
        || !linked(wa, "case", question)
        || negative.lemma.as_deref() != Some("ない")
        || !linked(negative, "aux", answer)
        || past.surface != "た"
        || !linked(past, "aux", answer)
        || end.surface != "。"
        || !linked(end, "punct", answer)
    {
        return None;
    }
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    if clauses.len() != 3
        || clauses[0].1.span.start_char != span.start_char
        || clauses[0].1.span.end_char != first_comma.span.start_char
        || clauses[1].1.span.start_char != first_comma.span.end_char
        || clauses[1].1.span.end_char != second_comma.span.start_char
        || clauses[2].1.span.start_char != second_comma.span.end_char
        || clauses[2].1.span.end_char != span.end_char
    {
        return None;
    }
    let prefix = format!("{}中，", term(occasion)?);
    let reading = format!(
        "{}{}看過發下的{}，",
        term(actor)?,
        if appearance { "看起來像是" } else { "" },
        term(material)?
    );
    let question_text = if question.surface == "質問" {
        "問題".to_owned()
    } else {
        term(question)?
    };
    let ending = format!("但沒有回答{question_text}。");
    let first_end = prefix.chars().count();
    let second_end = first_end + reading.chars().count();
    let text = format!("{prefix}{reading}{ending}");
    let len = text.chars().count();
    let spans = [(0, first_end), (first_end, second_end), (second_end, len)];
    let alignments = clauses
        .into_iter()
        .zip(spans)
        .map(|((clause, c), (start_char, end_char))| ClauseAlignment {
            clause,
            sentence,
            source_span: c.span,
            target_span: Span {
                start_char,
                end_char,
            },
        })
        .collect();
    Some((text, alignments))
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
    fn appearance_and_fact_keep_the_same_reading_and_negative_rear() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "会議中、彼女は配布資料に目を通したように見えたが、質問には答えなかった。",
                "會議中，她看起來像是看過發下的資料，但沒有回答問題。",
            ),
            (
                "会議中、彼女は配布資料に目を通したが、質問には答えなかった。",
                "會議中，她看過發下的資料，但沒有回答問題。",
            ),
        ] {
            let result = translate(source, &glossary);
            assert_eq!(result.target_text, expected);
            assert_eq!(result.clause_alignments.len(), 3);
            let commas: Vec<_> = source
                .chars()
                .enumerate()
                .filter_map(|(i, ch)| (ch == '、').then_some(i))
                .collect();
            assert_eq!(
                result.clause_alignments[0].source_span,
                super::Span {
                    start_char: 0,
                    end_char: commas[0]
                }
            );
            assert_eq!(
                result.clause_alignments[1].source_span,
                super::Span {
                    start_char: commas[0] + 1,
                    end_char: commas[1]
                }
            );
            assert_eq!(
                result.clause_alignments[2].source_span,
                super::Span {
                    start_char: commas[1] + 1,
                    end_char: source.chars().count()
                }
            );
            assert!(
                result
                    .clause_alignments
                    .windows(2)
                    .all(|pair| pair[0].target_span.end_char == pair[1].target_span.start_char)
            );
            assert_eq!(result.clause_alignments[0].target_span.start_char, 0);
            assert_eq!(
                result.clause_alignments[2].target_span.end_char,
                expected.chars().count()
            );
        }
        for (source, expected) in [
            (
                "会議中、彼は配布資料を見たが、質問には答えなかった。",
                "會議裡面，他看的了配布資料，給質問沒有答案。",
            ),
            (
                "会議中、彼は配布資料に目を通したように見えたが、質問には答えた。",
                "會議裡面，他給配布資料讓過在看得見的了眼睛，給質問答案た。",
            ),
            (
                "彼は「会議中、彼女は配布資料に目を通したように見えたが、質問には答えなかった。」と話した。",
                "他「會議裡面，她給配布資料讓過在看得見的了眼睛，給質問沒有答案。」說了。",
            ),
            (
                "彼は“会議中、彼女は配布資料に目を通したように見えたが、質問には答えなかった。”と言った。",
                "他會議裡面，她給配布資料讓過在看得見的了眼睛，給質問沒有答案。說了。",
            ),
            (
                "彼は話した。「\n\n会議中、彼女は配布資料に目を通したように見えたが、質問には答えなかった。\n\n以上。」",
                "他說了。「\n\n會議裡面，她給配布資料讓過在看得見的了眼睛，給質問沒有答案。\n\n以上。」",
            ),
        ] {
            assert_eq!(translate(source, &glossary).target_text, expected);
        }
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "配布資料".into(),
            surfaces: vec!["配布資料".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定資料".into())]),
            ..GlossaryEntry::default()
        });
        let result = translate(
            "会議中、彼女は配布資料に目を通したように見えたが、質問には答えなかった。",
            &locked,
        );
        assert!(result.target_text.contains("指定資料"));
        assert!(!result.target_text.contains("看起來像是看過發下的"));
    }

    #[test]
    fn apparent_acknowledgment_and_coverage_do_not_assert_facts() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "担当者の説明は、事実関係を認めたようでいて、重要な点には触れていなかった。",
                "擔當者的說明，看似承認了事實，但給重要的點沒有觸摸。",
            ),
            (
                "担当者の説明は、事実関係を認めたうえで、重要な点にも触れていた。",
                "擔當者的說明，承認了事實，也給重要的點正在觸摸。",
            ),
            (
                "案内資料は一見すると論点を網羅しているようだが、比較の前提となる条件は明記されていない。",
                "說明資料乍看似乎涵蓋了論點，但作為比較前提的條件未明確記載。",
            ),
            (
                "説明資料は一見すると論点を網羅しているようだが、比較の前提となる条件は明記されていた。",
                "當說明資料乍看做時，正在網羅的論點，比較的前提和變成的條件被正在載明。",
            ),
        ] {
            assert_eq!(
                translate(source, &glossary).target_text,
                expected,
                "{source}"
            );
        }
        let quoted = "彼は「担当者の説明は、事実関係を認めたようでいて、重要な点には触れていなかった。」と話した。";
        assert!(
            !translate(quoted, &glossary)
                .target_text
                .contains("看似承認了事實")
        );
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "比較".into(),
            surfaces: vec!["比較".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定比較".into())]),
            ..GlossaryEntry::default()
        });
        let source = "案内資料は一見すると論点を網羅しているようだが、比較の前提となる条件は明記されていない。";
        let result = translate(source, &locked);
        assert!(result.target_text.contains("指定比較"));
        assert!(!result.target_text.contains("乍看似乎涵蓋了"));
    }
}
