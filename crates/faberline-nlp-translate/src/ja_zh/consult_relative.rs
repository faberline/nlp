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
            let concern = noun.surface == "悩み";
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
            } else if concern {
                format!("{modifier}上的{noun}")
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

// Handle only the complete structures below. Each edge must agree with the
// source analysis before any part of the sentence is replaced.
fn render_context(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let output = match atoms {
        [
            trouble,
            past,
            when,
            ni,
            consult,
            can,
            partner,
            ga,
            near,
            place_ni,
            exist,
            end,
        ] if trouble.surface == "困っ"
            && linked(trouble, "acl", when)
            && past.surface == "た"
            && linked(past, "aux", trouble)
            && when.surface == "とき"
            && linked(when, "obl", can)
            && ni.surface == "に"
            && linked(ni, "case", when)
            && consult.surface == "相談"
            && linked(consult, "compound", can)
            && can.surface == "できる"
            && linked(can, "acl", partner)
            && partner.surface == "相手"
            && (linked(partner, "nsubj", exist) || linked(partner, "nsubj", near))
            && ga.surface == "が"
            && linked(ga, "case", partner)
            && near.surface == "近く"
            && linked(near, "advcl", exist)
            && place_ni.surface == "に"
            && linked(place_ni, "case", near)
            && exist.surface == "いる"
            && exist.deprel == "root"
            && exist.head.is_none()
            && end.surface == "。"
            && linked(end, "punct", exist) =>
        {
            "附近有遇到困難時可以商量的對象。".to_owned()
        }
        [
            person,
            ga,
            consult,
            can,
            partner,
            wa,
            adjacent,
            no,
            part,
            office,
            ni,
            exist,
            end,
        ] if super::is_person_like_atom(person)
            && linked(person, "nsubj", can)
            && ga.surface == "が"
            && linked(ga, "case", person)
            && consult.surface == "相談"
            && linked(consult, "compound", can)
            && can.surface == "できる"
            && linked(can, "acl", partner)
            && matches!(partner.surface.as_str(), "相手" | "人")
            && linked(partner, "nsubj", exist)
            && wa.surface == "は"
            && linked(wa, "case", partner)
            && adjacent.surface == "隣"
            && linked(adjacent, "nmod", office)
            && no.surface == "の"
            && linked(no, "case", adjacent)
            && part.surface == "部"
            && linked(part, "compound", office)
            && office.surface == "署"
            && linked(office, "obl", exist)
            && ni.surface == "に"
            && linked(ni, "case", office)
            && exist.surface == "いる"
            && exist.deprel == "root"
            && exist.head.is_none()
            && end.surface == "。"
            && linked(end, "punct", exist) =>
        {
            let person =
                translate_single_ja_term(&person.surface, person.lemma.as_deref(), person.upos);
            if person.is_empty() || person.chars().any(is_kana) {
                return None;
            }
            let noun = if partner.surface == "相手" {
                "對象"
            } else {
                "人"
            };
            format!("{person}可以商量的{noun}在隔壁部門。")
        }
        [
            consult,
            can,
            neg,
            past,
            partner,
            ni,
            phone,
            do_verb,
            matrix_past,
            end,
        ] if consult.surface == "相談"
            && linked(consult, "compound", can)
            && can.surface == "でき"
            && linked(can, "acl", partner)
            && neg.surface == "なかっ"
            && linked(neg, "aux", can)
            && past.surface == "た"
            && linked(past, "aux", can)
            && matches!(partner.surface.as_str(), "相手" | "人")
            && linked(partner, "obl", phone)
            && ni.surface == "に"
            && linked(ni, "case", partner)
            && phone.surface == "電話"
            && linked(phone, "advcl", do_verb)
            && do_verb.surface == "し"
            && do_verb.deprel == "root"
            && do_verb.head.is_none()
            && matrix_past.surface == "た"
            && linked(matrix_past, "aux", do_verb)
            && end.surface == "。"
            && linked(end, "punct", do_verb) =>
        {
            let noun = if partner.surface == "相手" {
                "對象"
            } else {
                "人"
            };
            format!("打了電話給當時無法商量的{noun}。")
        }
        [
            contact,
            ga,
            failed,
            neg,
            comma,
            consult,
            can,
            rel_neg,
            rel_past,
            partner,
            ni,
            later,
            phone,
            do_verb,
            past,
            end,
        ] if contact.surface == "連絡"
            && linked(contact, "nsubj", failed)
            && ga.surface == "が"
            && linked(ga, "case", contact)
            && failed.surface == "取れ"
            && linked(failed, "advcl", can)
            && neg.surface == "ず"
            && linked(neg, "aux", failed)
            && comma.surface == "、"
            && linked(comma, "punct", failed)
            && consult.surface == "相談"
            && linked(consult, "compound", can)
            && can.surface == "でき"
            && linked(can, "acl", partner)
            && rel_neg.surface == "なかっ"
            && linked(rel_neg, "aux", can)
            && rel_past.surface == "た"
            && linked(rel_past, "aux", can)
            && partner.surface == "相手"
            && linked(partner, "obl", phone)
            && ni.surface == "に"
            && linked(ni, "case", partner)
            && later.surface == "後で"
            && linked(later, "advmod", phone)
            && phone.surface == "電話"
            && linked(phone, "advcl", do_verb)
            && do_verb.surface == "し"
            && do_verb.deprel == "root"
            && do_verb.head.is_none()
            && past.surface == "た"
            && linked(past, "aux", do_verb)
            && end.surface == "。"
            && linked(end, "punct", do_verb) =>
        {
            let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
            let clauses: Vec<_> = doc
                .segmentation
                .clauses
                .iter()
                .filter(|c| c.sentence == sentence)
                .collect();
            let [first, second] = clauses.as_slice() else {
                return None;
            };
            if first.span.start_char != span.start_char
                || first.span.end_char != comma.span.start_char
                || second.span.start_char != comma.span.end_char
                || second.span.end_char != span.end_char
            {
                return None;
            }
            return render_clause_parts(
                doc,
                sentence,
                [
                    (first.span, "聯絡不上，".to_owned()),
                    (second.span, "後來打了電話給當時無法商量的對象。".to_owned()),
                ],
            );
        }
        _ => return None,
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(doc, sentence, [(span, output)])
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
    if let Some(result) = render_context(atoms, doc, sentence, locks, chars) {
        return Some(result);
    }
    let consult_index = atoms.iter().position(|a| a.surface == "相談")?;
    let (prefix, rest) = atoms.split_at(consult_index);
    if let Some(result) = render_found(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    if let Some(result) = render_search(atoms, prefix, rest, doc, sentence, locks, chars) {
        return Some(result);
    }
    let [consult, can, after_can @ ..] = rest else {
        return None;
    };
    let (ability, after_can) = match after_can {
        [negative, past, rest @ ..]
            if can.surface == "でき"
                && negative.surface == "なかっ"
                && past.surface == "た"
                && linked(negative, "aux", can)
                && linked(past, "aux", can) =>
        {
            ("當時無法商量", rest)
        }
        [negative, rest @ ..]
            if can.surface == "でき"
                && negative.surface == "ない"
                && linked(negative, "aux", can) =>
        {
            ("無法商量", rest)
        }
        _ if can.surface == "できる" => ("可以商量", after_can),
        _ => return None,
    };
    let [partner, ga, remainder @ ..] = after_can else {
        return None;
    };
    if !linked(consult, "compound", can)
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
    let relative = format!("{ability}{topic}的");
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
    fn compound_topic_preserves_the_concern() {
        let output = translate(
            "彼女には仕事の悩みについて相談できる人がいる。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("她有可以商量工作上的煩惱的人"), "{output}");
    }

    #[test]
    fn negative_relative_keeps_its_scope_and_time() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            ("私には相談できない相手がいる。", "我有無法商量的對象"),
            (
                "私には相談できなかった相手がいる。",
                "我有當時無法商量的對象",
            ),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn conditional_keeps_the_partner() {
        let output = translate(
            "困ったときに相談できる相手が近くにいる。",
            &TranslationGlossary::new(),
        );
        assert!(
            output.contains("附近有遇到困難時可以商量的對象"),
            "{output}"
        );
    }

    #[test]
    fn location_keeps_the_consultant_and_place() {
        let output = translate(
            "彼が相談できる相手は隣の部署にいる。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("他可以商量的對象在隔壁部門"), "{output}");
    }

    #[test]
    fn past_unavailable_partner_is_the_phone_recipient() {
        let output = translate(
            "相談できなかった相手に電話した。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("打了電話給當時無法商量的對象"), "{output}");
    }

    #[test]
    fn failed_contact_precedes_calling_the_partner() {
        let output = translate(
            "連絡が取れず、相談できなかった相手に後で電話した。",
            &TranslationGlossary::new(),
        );
        assert!(
            output.contains("聯絡不上") && output.contains("後來打了電話給當時無法商量的對象"),
            "{output}"
        );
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
