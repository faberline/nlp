//! Resolve an available consultation partner in a verified existential clause.
use super::{
    Atom, ClauseAlignment, Document, Upos, is_kana, render_clause_parts, translate_single_ja_term,
    verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn render_topic(prefix: &[Atom], consult: &Atom, can: &Atom) -> Option<String> {
    let topic = match prefix {
        [] => String::new(),
        [noun, case]
            if noun.upos == Some(Upos::Noun)
                && matches!(case.surface.as_str(), "について" | "を")
                && linked(case, "case", noun)
                && (linked(noun, "obl", can)
                    || linked(noun, "obj", can)
                    || linked(noun, "obl", consult)
                    || linked(noun, "obj", consult)) =>
        {
            translate_single_ja_term(&noun.surface, noun.lemma.as_deref(), noun.upos)
        }
        [modifier, no, noun, case]
            if modifier.upos == Some(Upos::Noun)
                && noun.upos == Some(Upos::Noun)
                && no.surface == "の"
                && matches!(case.surface.as_str(), "について" | "を")
                && linked(modifier, "nmod", noun)
                && linked(no, "case", modifier)
                && linked(case, "case", noun)
                && (linked(noun, "obl", can)
                    || linked(noun, "obj", can)
                    || linked(noun, "obl", consult)
                    || linked(noun, "obj", consult)) =>
        {
            let abstract_noun = noun.surface == "こと";
            let modifier = translate_single_ja_term(
                &modifier.surface,
                modifier.lemma.as_deref(),
                modifier.upos,
            );
            let noun = translate_single_ja_term(&noun.surface, noun.lemma.as_deref(), noun.upos);
            if modifier.is_empty() || noun.is_empty() {
                return None;
            }
            if abstract_noun {
                modifier
            } else {
                format!("{modifier}的{noun}")
            }
        }
        _ => return None,
    };
    if (!prefix.is_empty() && topic.is_empty()) || topic.chars().any(is_kana) {
        return None;
    }
    Some(topic)
}

fn render_found(
    atoms: &[Atom],
    prefix: &[Atom],
    rest: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [consult, can, partner, wo, found, past, end] = rest else {
        return None;
    };
    if !linked(consult, "compound", can)
        || can.surface != "できる"
        || !linked(can, "acl", partner)
        || !matches!(partner.surface.as_str(), "相手" | "人")
        || partner.upos != Some(Upos::Noun)
        || !linked(partner, "obj", found)
        || wo.surface != "を"
        || !linked(wo, "case", partner)
        || found.surface != "見つけ"
        || found.deprel != "root"
        || found.head.is_some()
        || past.surface != "た"
        || !linked(past, "aux", found)
        || end.surface != "。"
        || !linked(end, "punct", found)
    {
        return None;
    }
    let [person, wa, topic @ ..] = prefix else {
        return None;
    };
    if wa.surface != "は"
        || !linked(wa, "case", person)
        || !(linked(person, "nsubj", found) || linked(person, "nsubj", can))
        || !super::is_person_like_atom(person)
    {
        return None;
    }
    let owner = translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos);
    if owner.is_empty() || owner.chars().any(is_kana) {
        return None;
    }
    let topic = render_topic(topic, consult, can)?;
    let relative = if topic.is_empty() {
        "可以商量的".to_owned()
    } else {
        format!("可以商量{topic}的")
    };
    let noun = if partner.surface == "相手" {
        "對象"
    } else {
        "人"
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}找到了{relative}{noun}。"))],
    )
}

fn render_search(
    atoms: &[Atom],
    prefix: &[Atom],
    rest: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [consult, can, partner, wo, search, te, root, tail @ ..] = rest else {
        return None;
    };
    if !linked(consult, "compound", can)
        || can.surface != "できる"
        || !linked(can, "acl", partner)
        || !matches!(partner.surface.as_str(), "相手" | "人")
        || partner.upos != Some(Upos::Noun)
        || !linked(partner, "obj", search)
        || wo.surface != "を"
        || !linked(wo, "case", partner)
        || search.surface != "探し"
        || !linked(search, "advcl", root)
        || te.surface != "て"
        || !linked(te, "mark", search)
        || !matches!(root.surface.as_str(), "いる" | "い")
        || root.deprel != "root"
        || root.head.is_some()
    {
        return None;
    }
    let (end, aux) = tail.split_last()?;
    if end.surface != "。"
        || !linked(end, "punct", root)
        || !(aux.is_empty() || matches!(aux, [a] if a.surface == "ます" && linked(a, "aux", root)))
    {
        return None;
    }
    let [person, wa, topic @ ..] = prefix else {
        return None;
    };
    if wa.surface != "は"
        || !linked(wa, "case", person)
        || !(linked(person, "nsubj", root) || linked(person, "nsubj", can))
        || !super::is_person_like_atom(person)
    {
        return None;
    }
    let owner = translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos);
    if owner.is_empty() || owner.chars().any(is_kana) {
        return None;
    }
    let topic = render_topic(topic, consult, can)?;
    let relative = if topic.is_empty() {
        "可以商量的".to_owned()
    } else {
        format!("可以商量{topic}的")
    };
    let noun = if partner.surface == "相手" {
        "對象"
    } else {
        "人"
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}正在找{relative}{noun}。"))],
    )
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax || !doc.options.enrich_morphology {
        return None;
    }
    let consult_index = atoms.iter().position(|a| a.surface == "相談")?;
    let (prefix, rest) = atoms.split_at(consult_index);
    if let Some(result) = render_found(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    if let Some(result) = render_search(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    let [consult, can, partner, ga, remainder @ ..] = rest else {
        return None;
    };
    if !linked(consult, "compound", can)
        || can.surface != "できる"
        || !linked(can, "acl", partner)
        || !matches!(partner.surface.as_str(), "相手" | "人")
        || partner.upos != Some(Upos::Noun)
        || ga.surface != "が"
        || !linked(ga, "case", partner)
    {
        return None;
    }
    let (still, remainder) = match remainder {
        [a, rest @ ..] if a.surface == "まだ" => (Some(a), rest),
        _ => (None, remainder),
    };
    let [exist, tail @ ..] = remainder else {
        return None;
    };
    if !linked(partner, "nsubj", exist)
        || !matches!(exist.surface.as_str(), "いる" | "い")
        || exist.deprel != "root"
        || exist.head.is_some()
        || still.is_some_and(|a| !linked(a, "advmod", exist))
    {
        return None;
    }
    let (end, auxiliaries) = tail.split_last()?;
    if end.surface != "。"
        || !linked(end, "punct", exist)
        || auxiliaries.iter().any(|a| !linked(a, "aux", exist))
    {
        return None;
    }
    let existence = match auxiliaries {
        [] => "有",
        [a] if a.surface == "ます" => "有",
        [a] if a.surface == "た" => "曾經有",
        [a] if a.surface == "ない" => "沒有",
        [a, b] if a.surface == "なかっ" && b.surface == "た" => "曾經沒有",
        [a, b] if a.surface == "まし" && b.surface == "た" => "曾經有",
        [a, b] if a.surface == "ませ" && b.surface == "ん" => "沒有",
        [a, b, c, d]
            if a.surface == "ませ"
                && b.surface == "ん"
                && c.surface == "でし"
                && d.surface == "た" =>
        {
            "曾經沒有"
        }
        _ => return None,
    };
    if still.is_some() && !matches!(existence, "沒有" | "曾經沒有") {
        return None;
    }
    let (owner, prefix) = match prefix {
        [person, ni, wa, rest @ ..]
            if ni.surface == "に"
                && wa.surface == "は"
                && linked(ni, "case", person)
                && linked(wa, "case", person)
                && (linked(person, "nsubj", consult) || linked(person, "nsubj", can))
                && super::is_person_like_atom(person) =>
        {
            (
                translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos),
                rest,
            )
        }
        [person, topic, rest @ ..]
            if matches!(topic.surface.as_str(), "は" | "が")
                && linked(topic, "case", person)
                && (linked(person, "nsubj", consult) || linked(person, "nsubj", can))
                && super::is_person_like_atom(person) =>
        {
            (
                translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos),
                rest,
            )
        }
        _ => (String::new(), prefix),
    };
    if owner.chars().any(is_kana) {
        return None;
    }
    let (time, prefix) = match prefix {
        [time, wa, rest @ ..]
            if wa.surface == "は"
                && linked(wa, "case", time)
                && (linked(time, "nsubj", consult) || linked(time, "nsubj", can)) =>
        {
            let time = match time.surface.as_str() {
                "以前" => "以前",
                "昨年" => "去年",
                _ => return None,
            };
            (time, rest)
        }
        _ => ("", prefix),
    };
    let topic = render_topic(prefix, consult, can)?;
    let existence = if still.is_some() && existence == "曾經沒有" && time.is_empty() {
        "當時還沒有"
    } else if still.is_some() {
        "還沒有"
    } else if !time.is_empty() {
        match existence {
            "曾經有" => "有",
            "曾經沒有" => "沒有",
            other => other,
        }
    } else {
        existence
    };
    let relative = if topic.is_empty() {
        "可以商量的".to_owned()
    } else {
        format!("可以商量{topic}的")
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let noun = if partner.surface == "相手" {
        "對象"
    } else {
        "人"
    };
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{owner}{time}{existence}{relative}{noun}。"))],
    )
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    fn translate(source: &str, glossary: &TranslationGlossary) -> String {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn available_consultation_partner_keeps_existence_and_time() {
        let glossary = TranslationGlossary::new();
        for (source, existence, time) in [
            ("相談できる相手がいる。", "有", ""),
            ("相談できる人がいない。", "沒有", ""),
            ("相談できる相手がいた。", "有", "曾經"),
            ("相談できる相手がいなかった。", "沒有", "曾經"),
            ("相談できる相手がいました。", "有", "曾經"),
            ("相談できる相手がいませんでした。", "沒有", "曾經"),
        ] {
            let output = translate(source, &glossary);
            assert!(
                output.contains(existence) && output.contains("可以商量"),
                "{source}: {output}"
            );
            if !time.is_empty() {
                assert!(output.contains(time), "{source}: {output}");
            }
        }
    }

    #[test]
    fn explicit_consulting_person_remains_the_owner() {
        let output = translate("私には相談できる相手がいる。", &TranslationGlossary::new());
        assert!(
            output.contains("我有") && output.contains("可以商量的對象"),
            "{output}"
        );
    }

    #[test]
    fn consultation_topic_and_time_remain_in_the_relative_clause() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "私には研究について相談できる相手がいる。",
                "我有可以商量研究的對象",
            ),
            ("以前は相談できる人がいなかった。", "以前沒有可以商量的人"),
            ("昨年は相談できる相手がいました。", "去年有可以商量的對象"),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn searching_for_a_partner_keeps_the_searcher_and_progress() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "私は研究について相談できる相手を探しています。",
                "我正在找可以商量研究的對象",
            ),
            (
                "父は仕事のことを相談できる相手を探している。",
                "父親正在找可以商量工作的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn finding_a_partner_keeps_the_finder_and_past() {
        let output = translate(
            "私は研究について相談できる相手を見つけた。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("我找到了可以商量研究的對象"), "{output}");
    }

    #[test]
    fn still_negative_in_the_past_keeps_the_past_reference() {
        let output = translate(
            "私には相談できる相手がまだいなかった。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("我當時還沒有可以商量的對象"), "{output}");
    }

    #[test]
    fn actual_consulting_ability_and_explicit_recipient_remain_distinct() {
        let glossary = TranslationGlossary::new();
        for source in [
            "相談する人がいる。",
            "仕事ができる人がいる。",
            "彼に相談できる人がいる。",
        ] {
            let output = translate(source, &glossary);
            assert!(!output.contains("可以商量的對象"), "{source}: {output}");
        }
    }

    #[test]
    fn quotations_and_glossary_keep_priority() {
        let glossary = TranslationGlossary::new();
        let quoted = translate("「相談できる相手」という文字を入力した。", &glossary);
        assert!(quoted.contains("「相談できる相手」"), "{quoted}");
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "相談".into(),
            surfaces: vec!["相談".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定諮詢".into())]),
            ..GlossaryEntry::default()
        });
        let output = translate("相談できる相手がいる。", &glossary);
        assert!(output.contains("指定諮詢"), "{output}");
    }
}
