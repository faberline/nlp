//! Preserve the scope of exclusivity on a permitted or arranged method.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, render_clause_parts,
    translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(a: &Atom, rel: &str, b: &Atom) -> bool {
    b.doc_tok_idx.is_some() && a.head == b.doc_tok_idx && a.deprel == rel
}
fn term(a: &Atom) -> Option<String> {
    let text = translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos);
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}
fn nominal(atoms: &[Atom]) -> Option<String> {
    let groups: Vec<_> = atoms.split(|a| a.surface == "の").collect();
    let mut text = String::new();
    let mut offset = 0;
    for (i, group) in groups.iter().enumerate() {
        let (head, mods) = group.split_last()?;
        if head.upos != Some(Upos::Noun)
            || head.doc_tok_idx.is_none()
            || mods
                .iter()
                .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
        {
            return None;
        }
        if i > 0 {
            text.push('的');
        }
        for a in *group {
            text.push_str(&term(a)?);
        }
        offset += group.len();
        if let Some(next) = groups.get(i + 1) {
            if !linked(atoms.get(offset)?, "case", head) || !linked(head, "nmod", next.last()?) {
                return None;
            }
            offset += 1;
        }
    }
    Some(text)
}
fn method<'a>(atoms: &'a [Atom], verb: &Atom) -> Option<(bool, &'a Atom, &'a Atom)> {
    let (body, only) = match atoms {
        [body @ .., only] if only.surface == "のみ" => (body, Some(only)),
        _ => (atoms, None),
    };
    let [record, marker, remain, method, de] = body else {
        return None;
    };
    if record.surface != "記録"
        || !matches!(marker.surface.as_str(), "が" | "に")
        || !linked(marker, "case", record)
        || !(linked(record, "nsubj", remain) || linked(record, "obl", remain))
        || remain.surface != "残る"
        || !linked(remain, "acl", method)
        || method.surface != "方法"
        || !linked(method, "obl", verb)
        || de.surface != "で"
        || !linked(de, "case", method)
        || only.is_some_and(|x| !linked(x, "discourse", method))
    {
        return None;
    }
    Some((only.is_some(), remain, record))
}
fn permission(before: &[Atom], comma: &Atom, after: &[Atom]) -> Option<(String, String)> {
    let [subject @ .., topic] = before else {
        return None;
    };
    let subject_head = subject.last()?;
    let [method_atoms @ .., send, te, may, end] = after else {
        return None;
    };
    let (exclusive, remain, _) = method(method_atoms, send)?;
    if topic.surface != "は"
        || !linked(topic, "case", subject_head)
        || !linked(subject_head, "nsubj", remain)
        || !linked(comma, "punct", may)
        || send.lemma.as_deref() != Some("送る")
        || !linked(send, "advcl", may)
        || te.surface != "て"
        || !linked(te, "mark", send)
        || may.surface != "よい"
        || may.deprel != "root"
        || may.head.is_some()
        || end.surface != "。"
        || !linked(end, "punct", may)
    {
        return None;
    }
    let subject_text = if let [prefix @ .., no, contact] = subject
        && contact.surface == "連絡"
        && no.surface == "の"
        && let Some(head) = prefix.last()
        && linked(no, "case", head)
        && linked(head, "nmod", contact)
    {
        format!("{}通知", nominal(prefix)?)
    } else {
        nominal(subject)?
    };
    let only = if exclusive { "只能" } else { "可以" };
    Some((
        format!("{subject_text}，"),
        format!("{only}透過能留下紀錄的方式發送。"),
    ))
}
fn arrangement(before: &[Atom], comma: &Atom, after: &[Atom]) -> Option<(String, String)> {
    let [handover, ga, necessary, na, items @ .., topic] = before else {
        return None;
    };
    let item_head = items.last()?;
    let [oral, de, wa, not, rest @ ..] = after else {
        return None;
    };
    let [method_atoms @ .., tell, koto, ni, becomes, te, iru, end] = rest else {
        return None;
    };
    let (exclusive, _, record) = method(method_atoms, tell)?;
    if handover.lemma.as_deref() != Some("引き継ぐ")
        || !linked(handover, "nsubj", necessary)
        || ga.surface != "が"
        || !linked(ga, "case", handover)
        || necessary.surface != "必要"
        || !linked(necessary, "amod", item_head)
        || na.surface != "な"
        || !linked(na, "discourse", necessary)
        || topic.surface != "は"
        || !linked(topic, "case", item_head)
        || !linked(item_head, "nsubj", not)
        || !linked(comma, "punct", necessary)
        || oral.surface != "口頭"
        || !linked(oral, "nsubj", not)
        || de.surface != "で"
        || !linked(de, "case", oral)
        || wa.surface != "は"
        || !linked(wa, "case", oral)
        || not.lemma.as_deref() != Some("ない")
        || !linked(not, "amod", record)
        || tell.surface != "伝える"
        || !linked(tell, "acl", koto)
        || koto.surface != "こと"
        || !linked(koto, "obl", becomes)
        || ni.surface != "に"
        || !linked(ni, "case", koto)
        || becomes.lemma.as_deref() != Some("なる")
        || !linked(becomes, "advcl", iru)
        || te.surface != "て"
        || !linked(te, "mark", becomes)
        || iru.surface != "いる"
        || iru.deprel != "root"
        || iru.head.is_some()
        || end.surface != "。"
        || !linked(end, "punct", iru)
    {
        return None;
    }
    let only = if exclusive { "只能" } else { "要" };
    Some((
        format!("需要交接的{}，", nominal(items)?),
        format!("依照安排，{only}透過能留下紀錄的方式傳達，而非口頭傳達。"),
    ))
}
pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax
        || !doc.options.enrich_morphology
        || atoms.last()?.surface != "。"
        || !atoms.iter().any(|a| a.surface == "方法")
        || !atoms.iter().any(|a| a.surface == "記録")
    {
        return None;
    }
    let i = atoms.iter().position(|a| a.surface == "、")?;
    let (before, tail) = atoms.split_at(i);
    let (comma, after) = tail.split_first()?;
    let (first, second) =
        permission(before, comma, after).or_else(|| arrangement(before, comma, after))?;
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
    fn method_focus_and_existing_arrangement() {
        let glossary = TranslationGlossary::new();
        let notice = translate(
            "日程変更の連絡は、記録が残る方法でのみ送ってよい。",
            &glossary,
        );
        assert!(
            notice.target_text.starts_with("日程變更通知，"),
            "{}",
            notice.target_text
        );
        let ordinary = translate("日程変更の連絡を待つ。", &glossary);
        assert!(
            ordinary.target_text.contains("聯絡"),
            "{}",
            ordinary.target_text
        );
        for (source, only, arrangement) in [
            (
                "日程変更の通知は、記録が残る方法でのみ送ってよい。",
                true,
                false,
            ),
            (
                "日程変更の通知は、記録が残る方法で送ってよい。",
                false,
                false,
            ),
            (
                "引き継ぎが必要な資料は、口頭ではなく記録に残る方法でのみ伝えることになっている。",
                true,
                true,
            ),
        ] {
            let result = translate(source, &glossary);
            assert!(
                result.target_text.contains("留下紀錄"),
                "{source}: {}",
                result.target_text
            );
            assert_eq!(result.target_text.contains("只能"), only, "{source}");
            assert_eq!(
                result.target_text.contains("依照安排"),
                arrangement,
                "{source}"
            );
            if arrangement {
                assert!(result.target_text.contains("而非口頭傳達"));
            } else {
                assert!(result.target_text.contains("發送"));
            }
            let comma = source.chars().position(|c| c == '、').unwrap();
            assert_eq!(result.clause_alignments.len(), 2);
            assert_eq!(result.clause_alignments[0].source_span.end_char, comma);
            assert_eq!(
                result.clause_alignments[1].source_span.start_char,
                comma + 1
            );
            assert_eq!(
                result.clause_alignments[0].target_span.end_char,
                result.clause_alignments[1].target_span.start_char
            );
        }
    }

    #[test]
    fn unrelated_actions_quotes_and_locks_do_not_enter() {
        let glossary = TranslationGlossary::new();
        for source in [
            "日程変更の通知は、記録が残る方法でのみ送った。",
            "日程変更の通知は、記録が残る方法でのみ送ってよい？",
            "彼は「日程変更の通知は、記録が残る方法でのみ送ってよい。」と言った。",
            "彼は話した。「\n\n日程変更の通知は、記録が残る方法でのみ送ってよい。\n\n以上。」",
        ] {
            let result = translate(source, &glossary);
            assert!(
                !result.target_text.contains("透過能留下紀錄"),
                "{source}: {}",
                result.target_text
            );
        }
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "記録".into(),
            surfaces: vec!["記録".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定紀要".into())]),
            ..GlossaryEntry::default()
        });
        let result = translate(
            "日程変更の通知は、記録が残る方法でのみ送ってよい。",
            &locked,
        );
        assert!(result.target_text.contains("指定紀要"));
        assert!(!result.target_text.contains("透過能留下紀錄"));
    }
}
