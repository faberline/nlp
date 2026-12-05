//! Attribute a reported plan without inventing its formal status or actor.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, deferred_sendoff, is_kana, render_clause_parts,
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
    let mut text = String::new();
    for atom in atoms {
        if atom.surface == "記録" {
            text.push_str("紀錄");
        } else if atom.surface == "手順" {
            text.push_str("流程");
        } else {
            text.push_str(&term(atom)?);
        }
    }
    Some(text)
}

fn source_record(atoms: &[Atom]) -> Option<String> {
    let [source @ .., by, to] = atoms else {
        return None;
    };
    let head = source.last()?;
    if !matches!(head.surface.as_str(), "記録" | "資料" | "議事録")
        || head.deprel != "obl"
        || head.head.is_none()
        || by.surface != "による"
        || to.surface != "と"
        || !linked(by, "case", head)
        || !linked(to, "case", head)
    {
        return None;
    }
    Some(format!("根據{}，", nominal(source)?))
}

fn source_people(atoms: &[Atom], comma: &Atom) -> Option<String> {
    let [many, no, relation, person, ni, yore, ba] = atoms else {
        return None;
    };
    if many.surface != "複数"
        || !linked(many, "nmod", person)
        || no.surface != "の"
        || !linked(no, "case", many)
        || !matches!(relation.surface.as_str(), "関係" | "担当")
        || !linked(relation, "compound", person)
        || person.surface != "者"
        || ni.surface != "に"
        || !linked(ni, "case", person)
        || !linked(person, "obl", yore)
        || yore.lemma.as_deref() != Some("よる")
        || ba.surface != "ば"
        || !linked(ba, "mark", yore)
        || !linked(comma, "punct", yore)
    {
        return None;
    }
    Some(format!(
        "據多位{}轉述，",
        if relation.surface == "関係" {
            "相關人士"
        } else {
            "負責人員"
        }
    ))
}

fn introduction(atoms: &[Atom]) -> Option<(String, &Atom)> {
    let [prefix @ .., ni, introduce, do_verb] = atoms else {
        return None;
    };
    let wo_index = prefix.iter().position(|a| a.surface == "を")?;
    let (object_part, tail) = prefix.split_at(wo_index);
    let (wo, time) = tail.split_first()?;
    let (first, rest) = object_part.split_first()?;
    let (new, object) = if first.surface == "新しい" {
        (Some(first), rest)
    } else {
        (None, object_part)
    };
    let object_head = object.last()?;
    let (time_head, time_text) = match time {
        [next, year]
            if next.surface == "次" && year.surface == "年度" && linked(next, "compound", year) =>
        {
            (year, "下一年度")
        }
        [year] if year.surface == "来年度" => (year, "下年度"),
        [year] if year.surface == "来年" => (year, "明年"),
        [month] if month.surface == "来月" => (month, "下個月"),
        _ => return None,
    };
    if new.is_some_and(|new| !linked(new, "amod", object_head))
        || wo.surface != "を"
        || !linked(wo, "case", object_head)
        || !linked(object_head, "obj", do_verb)
        || ni.surface != "に"
        || !linked(ni, "case", time_head)
        || !linked(time_head, "obl", do_verb)
        || introduce.surface != "導入"
        || !linked(introduce, "compound", do_verb)
        || do_verb.surface != "する"
    {
        return None;
    }
    Some((
        format!(
            "{time_text}導入{}{}",
            if new.is_some() { "新的" } else { "" },
            nominal(object)?
        ),
        do_verb,
    ))
}

fn status_unknown(atoms: &[Atom]) -> bool {
    let [formal, decision, ka, how, ka2, wa, still, know, neg, end] = atoms else {
        return false;
    };
    formal.surface == "正式"
        && decision.surface == "決定"
        && linked(formal, "amod", decision)
        && linked(decision, "obl", know)
        && ka.surface == "か"
        && linked(ka, "discourse", decision)
        && how.surface == "どう"
        && ka2.surface == "か"
        && linked(ka2, "discourse", how)
        && wa.surface == "は"
        && linked(wa, "case", how)
        && still.surface == "まだ"
        && linked(still, "advmod", know)
        && linked(how, "advmod", still)
        && know.lemma.as_deref() == Some("分かる")
        && know.deprel == "root"
        && know.head.is_none()
        && neg.surface == "ない"
        && linked(neg, "aux", know)
        && end.surface == "。"
        && linked(end, "punct", know)
}

fn status_unknown_clear(atoms: &[Atom]) -> bool {
    let [
        formal,
        decision,
        ka,
        how,
        ka2,
        wa,
        first,
        last,
        part,
        de,
        neg,
        end,
    ] = atoms
    else {
        return false;
    };
    formal.surface == "正式"
        && decision.surface == "決定"
        && linked(formal, "amod", decision)
        && linked(decision, "obl", neg)
        && ka.surface == "か"
        && linked(ka, "discourse", decision)
        && how.surface == "どう"
        && linked(how, "advmod", neg)
        && ka2.surface == "か"
        && linked(ka2, "discourse", how)
        && wa.surface == "は"
        && linked(wa, "case", how)
        && first.surface == "明"
        && last.surface == "ら"
        && part.surface == "か"
        && de.surface == "で"
        && linked(first, "compound", last)
        && linked(last, "obl", neg)
        && linked(part, "discourse", last)
        && linked(de, "case", last)
        && neg.surface == "ない"
        && neg.deprel == "root"
        && neg.head.is_none()
        && end.surface == "。"
        && linked(end, "punct", neg)
}

fn planned(atoms: &[Atom], comma: &Atom) -> Option<String> {
    let [body @ .., plan, copula, ga] = atoms else {
        return None;
    };
    let (event, predicate) = introduction(body)?;
    if plan.surface != "予定"
        || !linked(predicate, "advcl", plan)
        || copula.surface != "だ"
        || !linked(copula, "aux", plan)
        || ga.surface != "が"
        || !linked(ga, "case", plan)
        || !linked(comma, "punct", plan)
    {
        return None;
    }
    Some(format!("預計{event}，"))
}
fn decided(atoms: &[Atom]) -> Option<String> {
    let [body @ .., nominalizer, ga, formal, ni, decision, past, end] = atoms else {
        return None;
    };
    let (event, predicate) = introduction(body)?;
    if nominalizer.surface != "こと"
        || !linked(predicate, "acl", nominalizer)
        || ga.surface != "が"
        || !linked(ga, "case", nominalizer)
        || !linked(nominalizer, "nsubj", formal)
        || formal.surface != "正式"
        || !linked(formal, "advcl", decision)
        || ni.surface != "に"
        || !linked(ni, "case", formal)
        || decision.lemma.as_deref() != Some("決定する")
        || decision.deprel != "root"
        || decision.head.is_some()
        || past.surface != "た"
        || !linked(past, "aux", decision)
        || end.surface != "。"
        || !linked(end, "punct", decision)
    {
        return None;
    }
    Some(format!("已正式決定於{event}。"))
}

fn reported_passive(atoms: &[Atom], comma: &Atom) -> Option<String> {
    let [
        subject @ ..,
        wa,
        time,
        until,
        verb,
        passive,
        to,
        no,
        koto,
        da,
        ga,
    ] = atoms
    else {
        return None;
    };
    let subject_head = subject.last()?;
    if wa.surface != "は"
        || !linked(wa, "case", subject_head)
        || !linked(subject_head, "nsubj", verb)
        || time.surface != "来年度"
        || !linked(time, "obl", verb)
        || until.surface != "まで"
        || !linked(until, "case", time)
        || verb.upos != Some(Upos::Verb)
        || verb.lemma.as_deref() != Some("見送る")
        || !linked(verb, "nmod", koto)
        || passive.surface != "れる"
        || passive.upos != Some(Upos::Aux)
        || !linked(passive, "aux", verb)
        || to.surface != "と"
        || !linked(to, "case", verb)
        || no.surface != "の"
        || !linked(no, "case", verb)
        || koto.surface != "こと"
        || !linked(da, "cop", koto)
        || da.surface != "だ"
        || ga.surface != "が"
        || !linked(ga, "case", koto)
        || !linked(comma, "punct", koto)
    {
        return None;
    }
    deferred_sendoff::reported_future(subject, time, until, verb, passive)
}

fn uncertain_decision(atoms: &[Atom]) -> Option<&Atom> {
    let [
        subject,
        ga,
        decision,
        past,
        to,
        limit,
        focus,
        judgment,
        ability,
        negation,
        end,
    ] = atoms
    else {
        return None;
    };
    (subject.upos == Some(Upos::Noun)
        && ga.surface == "が"
        && linked(ga, "case", subject)
        && linked(subject, "nsubj", decision)
        && decision.lemma.as_deref() == Some("決まる")
        && ability.doc_tok_idx.is_some()
        && decision.head == ability.doc_tok_idx
        && past.surface == "た"
        && linked(past, "aux", decision)
        && to.surface == "と"
        && limit.surface == "まで"
        && focus.surface == "は"
        && [to, limit, focus]
            .into_iter()
            .all(|marker| linked(marker, "case", decision))
        && judgment.surface == "判断"
        && linked(judgment, "compound", ability)
        && ability.lemma.as_deref() == Some("できる")
        && ability.deprel == "root"
        && ability.head.is_none()
        && negation.surface == "ない"
        && linked(negation, "aux", ability)
        && end.surface == "。"
        && linked(end, "punct", ability))
    .then_some(subject)
}

fn missing_minutes_entry<'a>(atoms: &'a [Atom], comma: &Atom, subject: &Atom) -> Option<&'a Atom> {
    let [
        publication,
        passive,
        past,
        minutes @ ..,
        ni,
        field,
        no,
        entry,
        ga,
        missing,
        premise_prefix,
        premise_head,
    ] = atoms
    else {
        return None;
    };
    let (minutes_head, parts) = minutes.split_last()?;
    (publication.lemma.as_deref() == Some("公開する")
        && linked(publication, "acl", minutes_head)
        && passive.lemma.as_deref() == Some("れる")
        && linked(passive, "aux", publication)
        && past.surface == "た"
        && linked(past, "aux", publication)
        && minutes
            .iter()
            .map(|part| part.surface.as_str())
            .collect::<String>()
            == "議事録"
        && parts
            .iter()
            .all(|part| linked(part, "compound", minutes_head))
        && ni.surface == "に"
        && linked(ni, "case", minutes_head)
        && linked(minutes_head, "obl", missing)
        && field.upos == Some(Upos::Noun)
        && linked(field, "nmod", entry)
        && no.surface == "の"
        && linked(no, "case", field)
        && entry.surface == "記載"
        && linked(entry, "nsubj", missing)
        && ga.surface == "が"
        && linked(ga, "case", entry)
        && missing.surface == "ない"
        && linked(missing, "amod", premise_head)
        && premise_prefix.surface == "以"
        && linked(premise_prefix, "compound", premise_head)
        && premise_head.surface == "上"
        && linked(premise_head, "nmod", subject)
        && linked(comma, "punct", missing))
    .then_some(field)
}

fn missing_evidence(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let conclusion_start = atoms.len().checked_sub(11)?;
    let (comma, premise) = atoms[..conclusion_start].split_last()?;
    if comma.surface != "、" {
        return None;
    }
    let subject = uncertain_decision(&atoms[conclusion_start..])?;
    let field = missing_minutes_entry(premise, comma, subject)?;
    verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let field_text = if field.surface == "日程" {
        "時程".to_owned()
    } else {
        term(field)?
    };
    render_clause_parts(
        doc,
        sentence,
        vec![
            (
                Span {
                    start_char: premise.first()?.span.start_char,
                    end_char: comma.span.start_char,
                },
                format!("既然公開的會議紀錄沒有記載{field_text}，"),
            ),
            (
                Span {
                    start_char: comma.span.end_char,
                    end_char: atoms.last()?.span.end_char,
                },
                format!("就還不能判斷{}已經定案。", term(subject)?),
            ),
        ],
    )
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if let Some(result) = missing_evidence(atoms, doc, sentence, locks, chars) {
        return Some(result);
    }
    // Cheap frame checks precede whole-document quote verification.
    if !atoms
        .iter()
        .any(|a| matches!(a.surface.as_str(), "による" | "よれ"))
        || !atoms.iter().any(|a| a.surface == "正式")
        || atoms.last()?.surface != "。"
    {
        return None;
    }
    let commas: Vec<_> = atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.surface == "、")
        .collect();
    if !(commas.len() == 1 || commas.len() == 2) {
        return None;
    }
    let (first_index, first_comma) = commas[0];
    let prefix = if let Some(text) = source_record(&atoms[..first_index]) {
        let source_head = atoms.get(first_index.checked_sub(3)?)?;
        let root = atoms
            .iter()
            .find(|a| a.deprel == "root" && a.head.is_none())?;
        if !linked(first_comma, "punct", root)
            || !atoms[first_index + 1..]
                .iter()
                .any(|a| a.doc_tok_idx == source_head.head)
        {
            return None;
        }
        text
    } else {
        source_people(&atoms[..first_index], first_comma)?
    };
    let mut parts = vec![(
        Span {
            start_char: atoms.first()?.span.start_char,
            end_char: first_comma.span.start_char,
        },
        prefix,
    )];
    if commas.len() == 1 {
        let text = decided(&atoms[first_index + 1..])?;
        parts.push((
            Span {
                start_char: first_comma.span.end_char,
                end_char: atoms.last()?.span.end_char,
            },
            text,
        ));
    } else {
        let (second_index, second_comma) = commas[1];
        let mid = &atoms[first_index + 1..second_index];
        let rear = &atoms[second_index + 1..];
        let (middle, ending) = if let Some(text) = planned(mid, second_comma) {
            let plan = mid.iter().find(|a| a.surface == "予定")?;
            if !status_unknown(rear) || !linked(plan, "nsubj", rear.first()?) {
                return None;
            }
            (text, "但是否已正式決定仍不清楚。")
        } else {
            let report = mid.iter().find(|a| a.surface == "こと")?;
            let report_verb = mid.iter().find(|a| a.lemma.as_deref() == Some("見送る"))?;
            let attribution = atoms[..first_index]
                .iter()
                .find(|a| a.lemma.as_deref() == Some("よる"))?;
            if !status_unknown_clear(rear)
                || !linked(report, "nsubj", rear.first()?)
                || !linked(attribution, "advcl", report_verb)
            {
                return None;
            }
            (
                reported_passive(mid, second_comma)?,
                "但是否已正式決定仍不明確。",
            )
        };
        parts.push((
            Span {
                start_char: first_comma.span.end_char,
                end_char: second_comma.span.start_char,
            },
            middle,
        ));
        parts.push((
            Span {
                start_char: second_comma.span.end_char,
                end_char: atoms.last()?.span.end_char,
            },
            ending.to_owned(),
        ));
    }
    verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(doc, sentence, parts)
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
    fn attributed_plan_keeps_formal_status_and_unresolved_predicate() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "点検記録によると、新しい受付手順を来年度に導入する予定だが、正式決定かどうかはまだ分からない。",
                "根據檢查紀錄，預計下年度導入新的受付流程，但是否已正式決定仍不清楚。",
            ),
            (
                "点検記録によると、新しい受付手順を来年に導入することが正式に決定した。",
                "根據檢查紀錄，已正式決定於明年導入新的受付流程。",
            ),
            (
                "資料によると、申請手順を来年に導入することが正式に決定した。",
                "根據資料，已正式決定於明年導入申請流程。",
            ),
            (
                "資料によると、申請手順を来年度に導入する予定だが、正式決定かどうかはまだ分からない。",
                "根據資料，預計下年度導入申請流程，但是否已正式決定仍不清楚。",
            ),
            (
                "複数の関係者によれば、改築案は来年度まで見送られるとのことだが、正式決定かどうかは明らかでない。",
                "據多位相關人士轉述，改築案將暫緩至下年度，但是否已正式決定仍不明確。",
            ),
            (
                "複数の担当者によれば、改築案は来年度まで見送られるとのことだが、正式決定かどうかは明らかでない。",
                "據多位負責人員轉述，改築案將暫緩至下年度，但是否已正式決定仍不明確。",
            ),
            (
                "公開された議事録に日程の記載がない以上、延期が決まったとまでは判断できない。",
                "既然公開的會議紀錄沒有記載時程，就還不能判斷延期已經定案。",
            ),
        ] {
            let result = translate(source, &glossary);
            assert_eq!(result.target_text, expected, "{source}");
            let commas: Vec<_> = source
                .chars()
                .enumerate()
                .filter_map(|(i, c)| (c == '、').then_some(i))
                .collect();
            assert_eq!(result.clause_alignments.len(), commas.len() + 1);
            for (index, alignment) in result.clause_alignments.iter().enumerate() {
                assert_eq!(
                    alignment.source_span.start_char,
                    if index == 0 { 0 } else { commas[index - 1] + 1 }
                );
                assert_eq!(
                    alignment.source_span.end_char,
                    if index == commas.len() {
                        source.chars().count()
                    } else {
                        commas[index]
                    }
                );
            }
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
        }
    }

    #[test]
    fn other_passives_conditions_quotes_and_locks_keep_their_path() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "参加者が50人に達している以上、受付窓口を二つ設ける必要がある。",
                "既然參加者已達50人，需要設立兩個受理櫃檯。",
            ),
            (
                "複数の関係者によれば、改築案は来年度まで審査されるとのことだが、正式決定かどうかは明らかでない。",
                "如果給複數的關係者依據，改築案連明年度都審查される的是事情的，在明ら正式的決定沒有怎麼嗎。",
            ),
            (
                "点検記録によると、新しい受付手順を次年度に導入する予定なら、確認する。",
                "跟檢查記錄による，如果給次年度引進預定新受付手順，確認。",
            ),
            (
                "点検記録によると、新しい受付手順を次年度に導入する予定だが、正式決定かどうかはまだ分からない？",
                "跟檢查記錄による，給次年度引進預定的新受付手順，怎麼還正式的決定不明白嗎？",
            ),
            (
                "彼は「点検記録によると、新しい受付手順を次年度に導入する予定だが、正式決定かどうかはまだ分からない。」と言った。",
                "他「跟檢查記錄による，給次年度引進預定的新受付手順，怎麼還正式的決定不明白嗎。」說了。",
            ),
            (
                "彼は“資料によると、申請手順を来年に導入することが正式に決定した。”と言った。",
                "他跟資料による，給來年引進申請手順正式在決定了。說了。",
            ),
            (
                "彼は\"資料によると、申請手順を来年に導入することが正式に決定した。\"と言った。",
                "他跟資料による，給來年引進申請手順正式在決定了。說了。",
            ),
            (
                "彼は話した。「\n\n資料によると、申請手順を来年に導入することが正式に決定した。\n\n以上。」",
                "他說了。「\n\n跟資料による，給來年引進申請手順正式在決定了。\n\n以上。」",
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
            canonical: "受付手順".into(),
            surfaces: vec!["受付手順".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定流程".into())]),
            ..GlossaryEntry::default()
        });
        let source = "点検記録によると、新しい受付手順を来年度に導入する予定だが、正式決定かどうかはまだ分からない。";
        let result = translate(source, &locked);
        assert!(result.target_text.contains("指定流程"));
        assert!(!result.target_text.contains("根據檢查紀錄"));
    }
}
