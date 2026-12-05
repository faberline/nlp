//! Preserve completion time and the scope of an approval.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, render_clause_parts,
    translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}
fn term(atom: &Atom) -> Option<String> {
    let text = if atom.surface == "点検" {
        "檢查".to_owned()
    } else {
        translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos)
    };
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}
fn completion(before: &[Atom], comma: &Atom, approval: &Atom) -> Option<String> {
    let [modifiers @ .., noun, ga, finish, past, time, de] = before else {
        return None;
    };
    if noun.upos != Some(Upos::Noun)
        || !linked(noun, "nsubj", finish)
        || ga.surface != "が"
        || !linked(ga, "case", noun)
        || !matches!(finish.lemma.as_deref(), Some("済む" | "終わる"))
        || !linked(finish, "acl", time)
        || !matches!(past.surface.as_str(), "た" | "だ")
        || !linked(past, "aux", finish)
        || time.surface != "時点"
        || !linked(time, "obl", approval)
        || de.surface != "で"
        || !linked(de, "case", time)
        || !linked(comma, "punct", finish)
        || modifiers.iter().any(|a| {
            !matches!(a.upos, Some(Upos::Noun | Upos::Adj))
                || !(linked(a, "compound", noun) || linked(a, "amod", noun))
        })
    {
        return None;
    }
    let mut text = String::new();
    for a in modifiers.iter().chain(std::iter::once(noun)) {
        text.push_str(&term(a)?);
    }
    Some(format!("{text}完成時，"))
}
fn role(atoms: &[Atom], approval: &Atom) -> Option<String> {
    let (head, modifiers) = atoms.split_last()?;
    if head.surface != "者"
        || head.upos != Some(Upos::Noun)
        || !linked(head, "nsubj", approval)
        || modifiers
            .iter()
            .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
    {
        return None;
    }
    let (kind, prefix) = modifiers.split_last()?;
    let label = match kind.surface.as_str() {
        "責任" => "負責人",
        "担当" => "負責人員",
        _ => return None,
    };
    let mut text = String::new();
    for a in prefix {
        text.push_str(&term(a)?);
    }
    text.push_str(label);
    Some(text)
}
fn decision(after: &[Atom]) -> Option<(&Atom, String)> {
    let (body, approval, obligation) = match after {
        [body @ .., approval, nai, ba, nara, nai2, end]
            if nai.surface == "なけれ"
                && nai.lemma.as_deref() == Some("ない")
                && linked(nai, "aux", approval)
                && ba.surface == "ば"
                && linked(ba, "mark", approval)
                && nara.surface == "なら"
                && linked(nara, "mark", approval)
                && nai2.surface == "ない"
                && linked(nai2, "aux", approval)
                && end.surface == "。"
                && linked(end, "punct", approval) =>
        {
            (body, approval, true)
        }
        [body @ .., approval, past, end]
            if past.surface == "た"
                && linked(past, "aux", approval)
                && end.surface == "。"
                && linked(end, "punct", approval) =>
        {
            (body, approval, false)
        }
        _ => return None,
    };
    if approval.lemma.as_deref() != Some("許可する")
        || approval.upos != Some(Upos::Verb)
        || approval.deprel != "root"
        || approval.head.is_some()
        || approval.doc_tok_idx.is_none()
    {
        return None;
    }
    let i = body.iter().position(|a| a.surface == "は")?;
    let (actor, rest) = body.split_at(i);
    let [topic, object @ .., no, resume, wo] = rest else {
        return None;
    };
    let head = actor.last()?;
    let object_head = object.last()?;
    if !linked(topic, "case", head)
        || no.surface != "の"
        || !linked(no, "case", object_head)
        || object_head.upos != Some(Upos::Noun)
        || !linked(object_head, "nmod", resume)
        || resume.surface != "再開"
        || !linked(resume, "obj", approval)
        || wo.surface != "を"
        || !linked(wo, "case", resume)
        || object[..object.len() - 1]
            .iter()
            .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", object_head))
    {
        return None;
    }
    let mut target = String::new();
    for a in object {
        target.push_str(&term(a)?);
    }
    let decision = if obligation {
        "必須核准"
    } else {
        "核准了"
    };
    Some((
        approval,
        format!("{}{decision}恢復{target}。", role(actor, approval)?),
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
        || !atoms.iter().any(|a| a.surface == "時点")
        || !atoms.iter().any(|a| a.lemma.as_deref() == Some("許可する"))
    {
        return None;
    }
    let i = atoms.iter().position(|a| a.surface == "、")?;
    let (before, rest) = atoms.split_at(i);
    let (comma, after) = rest.split_first()?;
    let (approval, second) = decision(after)?;
    let first = completion(before, comma, approval)?;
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

    #[test]
    fn completion_time_distinguishes_obligation_from_actual_approval() {
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                (
                    "設備点検が終わった時点で、担当者は会議の再開を許可した。",
                    "設備檢查完成時，負責人員核准了恢復會議。",
                ),
                (
                    "設備点検が終わった時点で、担当者は会議の再開を許可しなければならない。",
                    "設備檢查完成時，負責人員必須核准恢復會議。",
                ),
            ] {
                let result = analyze_and_translate(
                    source,
                    &options,
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap();
                assert_eq!(result.target_text, expected);
                let comma = source.chars().position(|c| c == '、').unwrap();
                let split = expected.chars().position(|c| c == '，').unwrap() + 1;
                assert_eq!(result.clause_alignments.len(), 2);
                assert_eq!(
                    (
                        result.clause_alignments[0].source_span.start_char,
                        result.clause_alignments[0].source_span.end_char
                    ),
                    (0, comma)
                );
                assert_eq!(
                    (
                        result.clause_alignments[1].source_span.start_char,
                        result.clause_alignments[1].source_span.end_char
                    ),
                    (comma + 1, source.chars().count())
                );
                assert_eq!(
                    (
                        result.clause_alignments[0].target_span.start_char,
                        result.clause_alignments[0].target_span.end_char
                    ),
                    (0, split)
                );
                assert_eq!(
                    (
                        result.clause_alignments[1].target_span.start_char,
                        result.clause_alignments[1].target_span.end_char
                    ),
                    (split, expected.chars().count())
                );
            }
        }
    }

    #[test]
    fn noncompleted_negative_question_quotes_and_locks_keep_their_path() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, expected) in [
            (
                "設備点検が終わる時点で、担当者は会議の再開を許可した。",
                "在設備檢查結束的時點，擔當者允許了會議的再開。",
            ),
            (
                "設備点検が終わった時点で、担当者は会議の再開を許可しなかった。",
                "在設備檢查結束的時點，擔當者沒有允許會議的再開。",
            ),
            (
                "設備点検が終わった時点で、担当者は会議の再開を許可した？",
                "在設備檢查結束的時點，擔當者允許了會議的再開？",
            ),
        ] {
            let result = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
        for source in [
            "彼は「設備点検が終わった時点で、担当者は会議の再開を許可した。」と話した。",
            "彼は話した。「\n\n設備点検が終わった時点で、担当者は会議の再開を許可した。\n\n以上。」",
        ] {
            let result = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                !result.target_text.contains("設備檢查完成時"),
                "{}",
                result.target_text
            );
        }
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "設備".into(),
            surfaces: vec!["設備".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定裝置".into())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            "設備点検が終わった時点で、担当者は会議の再開を許可した。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(result.target_text.contains("指定裝置"));
        assert!(!result.target_text.contains("核准了恢復"));
    }
}
