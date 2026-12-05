//! Preserve a completion deadline and the people covered by a prohibition.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, ordinary_quote, translate_single_ja_term,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn term(atom: &Atom) -> Option<String> {
    let text = translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}

// Render a source-linked human role and retain any preceding nominal modifier.
fn role(atoms: &[Atom]) -> Option<String> {
    let (head, modifiers) = atoms.split_last()?;
    if head.surface != "者"
        || head.upos != Some(Upos::Noun)
        || modifiers.is_empty()
        || modifiers
            .iter()
            .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
    {
        return None;
    }
    let (kind, prefix) = modifiers.split_last()?;
    let suffix = match kind.surface.as_str() {
        "責任" => "負責人",
        "担当" => "負責人員",
        "関係" => "相關人員",
        _ => return None,
    };
    let mut out = String::new();
    for atom in prefix {
        out.push_str(&term(atom)?);
    }
    out.push_str(suffix);
    Some(out)
}

fn deadline(before: &[Atom], comma: &Atom) -> Option<String> {
    let [condition @ .., made, topic] = before else {
        return None;
    };
    let finish = condition.last()?;
    if made.surface != "まで"
        || topic.surface != "は"
        || !linked(made, "case", finish)
        || !linked(topic, "case", finish)
        || !linked(comma, "punct", finish)
    {
        return None;
    }
    let base = if finish.surface == "済む" {
        &condition[..condition.len() - 1]
    } else if finish.surface == "する" && condition.len() >= 2 {
        let completion = &condition[condition.len() - 2];
        if completion.surface != "完了" || !linked(completion, "compound", finish) {
            return None;
        }
        &condition[..condition.len() - 2]
    } else {
        return None;
    };
    let [modifiers @ .., head, ga] = base else {
        return None;
    };
    if head.upos != Some(Upos::Noun)
        || !linked(head, "nsubj", finish)
        || ga.surface != "が"
        || !linked(ga, "case", head)
        || modifiers
            .iter()
            .any(|m| !linked(m, "amod", head) && !linked(m, "compound", head))
    {
        return None;
    }
    let mut value = String::new();
    for a in modifiers.iter().chain(std::iter::once(head)) {
        value.push_str(&term(a)?);
    }
    Some(format!("{value}完成前，"))
}

fn prohibition(after: &[Atom]) -> Option<String> {
    let [
        roles @ ..,
        object,
        object_case,
        activity,
        do_verb,
        te,
        topic,
        nara,
        nai,
        end,
    ] = after
    else {
        return None;
    };
    if end.surface != "。"
        || do_verb.surface != "し"
        || do_verb.lemma.as_deref() != Some("する")
        || do_verb.deprel != "root"
        || do_verb.head.is_some()
        || do_verb.doc_tok_idx.is_none()
        || te.surface != "て"
        || !linked(te, "mark", do_verb)
        || topic.surface != "は"
        || !linked(topic, "case", do_verb)
        || nara.surface != "なら"
        || !linked(nara, "mark", do_verb)
        || nai.surface != "ない"
        || !linked(nai, "aux", do_verb)
        || !linked(end, "punct", do_verb)
        || object.upos != Some(Upos::Noun)
        || !linked(object, "obj", activity)
        || object_case.surface != "を"
        || !linked(object_case, "case", object)
        || !linked(activity, "advcl", do_verb)
    {
        return None;
    }
    let action = match activity.surface.as_str() {
        "再開" => "恢復",
        "開始" => "開始",
        "使用" => "使用",
        "実施" => "實施",
        _ => return None,
    };
    let covered = if let [person @ .., de, atte, te, mo] = roles
        && de.surface == "で"
        && atte.surface == "あっ"
        && atte.lemma.as_deref() == Some("ある")
        && te.surface == "て"
        && mo.surface == "も"
        && person
            .last()
            .is_some_and(|p| linked(p, "obl", atte) && linked(de, "case", p))
        && linked(atte, "nsubj", activity)
        && linked(te, "mark", atte)
        && linked(mo, "case", atte)
    {
        format!("即使是{}也", role(person)?)
    } else {
        let split = roles
            .iter()
            .position(|a| matches!(a.surface.as_str(), "含む" | "除く"))?;
        let (specified, rest) = roles.split_at(split);
        let (verb, rest) = rest.split_first()?;
        let [specified @ .., wo] = specified else {
            return None;
        };
        let [group @ .., wa] = rest else {
            return None;
        };
        let person = specified.last()?;
        let group_head = group.last()?;
        if wo.surface != "を"
            || !linked(wo, "case", person)
            || !linked(person, "obj", verb)
            || !linked(verb, "acl", group_head)
            || !linked(group_head, "nsubj", activity)
            || wa.surface != "は"
            || !linked(wa, "case", group_head)
        {
            return None;
        }
        let person = role(specified)?;
        let group = role(group)?;
        if verb.surface == "含む" {
            format!("包括{person}在內的{group}")
        } else {
            format!("{person}以外的{group}")
        }
    };
    Some(format!("{covered}不得{action}{}。", term(object)?))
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
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if atoms.first()?.span.start_char != span.start_char
        || atoms.last()?.span.end_char != span.end_char
        || atoms.iter().any(|a| {
            a.is_locked
                || a.doc_tok_idx
                    .and_then(|i| doc.tokens.get(i))
                    .is_none_or(|t| t.span != a.span || t.sentence != sentence)
        })
        || atoms
            .windows(2)
            .any(|w| w[0].span.end_char != w[1].span.start_char)
        || locks.locks.iter().any(|l| {
            l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
        })
        || doc
            .segmentation
            .opaque
            .iter()
            .any(|o| o.span.start_char < span.end_char && span.start_char < o.span.end_char)
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
    {
        return None;
    }
    let comma_at = atoms.iter().position(|a| a.surface == "、")?;
    let (comma, after) = atoms[comma_at..].split_first()?;
    let prefix = deadline(&atoms[..comma_at], comma)?;
    let suffix = prohibition(after)?;
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    if clauses.len() != 2
        || clauses[0].1.span.start_char != span.start_char
        || clauses[0].1.span.end_char != comma.span.start_char
        || clauses[1].1.span.start_char != comma.span.end_char
        || clauses[1].1.span.end_char != span.end_char
    {
        return None;
    }
    let split = prefix.chars().count();
    let text = format!("{prefix}{suffix}");
    let len = text.chars().count();
    let alignment = clauses
        .into_iter()
        .enumerate()
        .map(|(part, (clause, c))| ClauseAlignment {
            clause,
            sentence,
            source_span: c.span,
            target_span: Span {
                start_char: if part == 0 { 0 } else { split },
                end_char: if part == 0 { split } else { len },
            },
        })
        .collect();
    Some((text, alignment))
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    #[test]
    fn completion_deadline_preserves_people_and_binding_prohibition() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "作業確認が完了するまでは、工場責任者を含む関係者は機械を使用してはならない。",
                "作業確認完成前，包括工場負責人在內的相關人員不得使用機械。",
            ),
            (
                "作業確認が済むまでは、担当者であっても機械を使用してはならない。",
                "作業確認完成前，即使是負責人員也不得使用機械。",
            ),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
            let comma = source.chars().position(|c| c == '、').unwrap();
            let split = expected.chars().position(|c| c == '，').unwrap() + 1;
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
                    end_char: split
                }
            );
            assert_eq!(
                result.clause_alignments[1].target_span,
                super::Span {
                    start_char: split,
                    end_char: expected.chars().count()
                }
            );
        }
        for (source, expected) in [
            (
                "安全確認が済むまでは、担当者であっても作業を再開したほうがいい。",
                "安全的確認了結到是，在擔當者有也，再開作業的做比較好。",
            ),
            (
                "安全確認が済むまでは、担当者であっても作業を再開してもよい。",
                "安全的確認了結到是，在擔當者有也，再開也好作業。",
            ),
            (
                "安全確認が済んだ時点で、担当者は作業を再開しなければならない。",
                "安全的確認在時點了結了，擔當者必須再開作業。",
            ),
            (
                "安全確認が済むまでは、担当者であっても作業を再開してはならない？",
                "安全的確認了結到是，在擔當者有也，如果不再開是作業？",
            ),
            (
                "彼は「安全確認が済むまでは、担当者であっても作業を再開してはならない。」と話した。",
                "他「安全的確認了結到是，在擔當者有也，如果不再開是作業。」說了。",
            ),
            (
                "彼は“作業確認が済むまでは、担当者であっても機械を使用してはならない。”と話した。",
                "他作業確認了結到是，在擔當者有也，如果不使用是機械。說了。",
            ),
            (
                "彼は\"作業確認が済むまでは、担当者であっても機械を使用してはならない。\"と話した。",
                "他作業確認了結到是，在擔當者有也，如果不使用是機械。說了。",
            ),
            (
                "彼は話した。「\n\n作業確認が済むまでは、担当者であっても機械を使用してはならない。\n\n以上。」",
                "他說了。「\n\n作業確認了結到是，在擔當者有也，如果不使用是機械。\n\n以上。」",
            ),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "作業".into(),
            surfaces: vec!["作業".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定作業".into())]),
            ..GlossaryEntry::default()
        });
        let source = "安全確認が済むまでは、担当者であっても作業を再開してはならない。";
        let result = analyze_and_translate(source, &options, &locked, None, Backend::Onnx).unwrap();
        assert!(result.target_text.contains("指定作業"));
        assert!(!result.target_text.contains("不得恢復指定作業"));
    }
}
