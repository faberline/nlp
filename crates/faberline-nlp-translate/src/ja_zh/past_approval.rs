//! Render source-linked past approval ability and acknowledgement of a fact.

use super::{Atom, ClauseAlignment, Document, Span, Upos, ordinary_quote, regulatory_preface};
use crate::lock::SpanLockTable;

enum Reading {
    Approval(&'static str),
    Acknowledgement,
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let (period, body) = atoms.split_last()?;
    if period.surface != "。" {
        return None;
    }
    let (arguments, verb, reading) = match body {
        [args @ .., action, verb, polite, neg, copula, past]
            if approval_head(action, verb)
                && auxiliary_tail(
                    verb,
                    &[polite, neg, copula, past],
                    &["ませ", "ん", "でし", "た"],
                ) =>
        {
            (args, verb, Reading::Approval("無法核准"))
        }
        [args @ .., action, verb, polite, past]
            if approval_head(action, verb)
                && auxiliary_tail(verb, &[polite, past], &["まし", "た"]) =>
        {
            (args, verb, Reading::Approval("能夠核准"))
        }
        [args @ .., verb, polite, past]
            if verb.lemma.as_deref() == Some("承認する")
                && auxiliary_tail(verb, &[polite, past], &["まし", "た"]) =>
        {
            (args, verb, Reading::Acknowledgement)
        }
        _ => return None,
    };
    if verb.upos != Some(Upos::Verb)
        || verb.deprel != "root"
        || verb.head.is_some()
        || !linked(period, "punct", verb)
    {
        return None;
    }

    let span = doc.segmentation.sentences.get(sentence)?.span;
    if !source_matches(atoms, doc, sentence, span, chars)
        || locks.locks.iter().any(|lock| {
            lock.source_span.start_char < span.end_char
                && span.start_char < lock.source_span.end_char
        })
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, span.start_char)
    {
        return None;
    }

    let mut rendered = String::new();
    let mut breaks = Vec::new();
    let arguments = if let [_, _, comma, rest @ ..] = arguments
        && linked(comma, "punct", verb)
        && regulatory_preface(&arguments[..2], atoms, span.start_char)
    {
        rendered.push_str("依規定，");
        breaks.push((comma.span, rendered.chars().count()));
        rest
    } else {
        arguments
    };

    let topic_index = arguments
        .iter()
        .position(|atom| matches!(atom.surface.as_str(), "は" | "が"))?;
    let (actor, topic_and_rest) = arguments.split_at(topic_index);
    let [topic, date, rest @ ..] = topic_and_rest else {
        return None;
    };
    let actor_head = actor.last()?;
    if !case_marker(topic, actor_head)
        || !linked(actor_head, "nsubj", verb)
        || date.upos != Some(Upos::Adv)
        || !linked(date, "advmod", verb)
    {
        return None;
    }
    rendered.push_str(match noun_name(actor)?.as_str() {
        "担当者" => "承辦人",
        "委員会" => "委員會",
        "会社" => "公司",
        _ => return None,
    });
    rendered.push_str(match date.surface.as_str() {
        "昨日" => "昨天",
        "一昨日" => "前天",
        "先週" => "上週",
        "先月" => "上個月",
        "昨年" => "去年",
        _ => return None,
    });
    let rest = if let [comma, remaining @ ..] = rest
        && matches!(comma.surface.as_str(), "、" | "，" | ",")
        && linked(comma, "punct", verb)
    {
        breaks.push((comma.span, rendered.chars().count()));
        remaining
    } else {
        rest
    };

    let (case, object) = rest.split_last()?;
    let (head, modifiers) = object.split_last()?;
    if case.surface != "を"
        || !case_marker(case, head)
        || !linked(head, "obj", verb)
        || head.upos != Some(Upos::Noun)
    {
        return None;
    }
    let (determiner, modifier) = object_modifiers(modifiers, head)?;
    match (reading, head.surface.as_str(), modifier.as_deref()) {
        (Reading::Approval(modal), "申請", None | Some("助成金")) => {
            rendered.push_str(modal);
            rendered.push_str(determiner.map_or("", |near| if near { "這項" } else { "那項" }));
            if modifier.is_some() {
                rendered.push_str("補助款");
            }
            rendered.push_str("申請");
        }
        (Reading::Acknowledgement, "存在", Some("債務")) => {
            rendered.push_str("承認");
            rendered.push_str(determiner.map_or("", |near| if near { "這筆" } else { "那筆" }));
            rendered.push_str("債務存在");
        }
        _ => return None,
    }
    rendered.push('。');

    let mut source_start = span.start_char;
    let mut target_start = 0;
    let mut doc_clauses = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, clause)| clause.sentence == sentence);
    let mut alignments = Vec::new();
    let end = Span {
        start_char: span.end_char,
        end_char: span.end_char,
    };
    for (boundary, target_end) in breaks.into_iter().chain([(end, rendered.chars().count())]) {
        let (clause, item) = doc_clauses.next()?;
        let source = Span {
            start_char: source_start,
            end_char: boundary.start_char,
        };
        if item.span != source {
            return None;
        }
        alignments.push(ClauseAlignment {
            clause,
            sentence,
            source_span: source,
            target_span: Span {
                start_char: target_start,
                end_char: target_end,
            },
        });
        source_start = boundary.end_char;
        target_start = target_end;
    }
    doc_clauses
        .next()
        .is_none()
        .then_some((rendered, alignments))
}

fn linked(child: &Atom, relation: &str, head: &Atom) -> bool {
    head.doc_tok_idx.is_some() && child.head == head.doc_tok_idx && child.deprel == relation
}

fn case_marker(case: &Atom, head: &Atom) -> bool {
    case.upos == Some(Upos::Adp) && linked(case, "case", head)
}

fn approval_head(action: &Atom, verb: &Atom) -> bool {
    action.surface == "承認"
        && action.upos == Some(Upos::Noun)
        && verb.lemma.as_deref() == Some("できる")
        && linked(action, "compound", verb)
}

fn auxiliary_tail(verb: &Atom, atoms: &[&Atom], expected: &[&str]) -> bool {
    atoms.iter().zip(expected).all(|(atom, surface)| {
        atom.surface == *surface && atom.upos == Some(Upos::Aux) && linked(atom, "aux", verb)
    })
}

fn noun_name(atoms: &[Atom]) -> Option<String> {
    let (head, modifiers) = atoms.split_last()?;
    (head.upos == Some(Upos::Noun)
        && modifiers
            .iter()
            .all(|atom| atom.upos == Some(Upos::Noun) && linked(atom, "compound", head)))
    .then(|| atoms.iter().map(|atom| atom.surface.as_str()).collect())
}

fn object_modifiers(prefix: &[Atom], head: &Atom) -> Option<(Option<bool>, Option<String>)> {
    let (determiner, parts) = if let [det, rest @ ..] = prefix
        && det.upos == Some(Upos::Det)
    {
        let proximal = match det.surface.as_str() {
            "この" => true,
            "その" => false,
            _ => return None,
        };
        (Some((det, proximal)), rest)
    } else {
        (None, prefix)
    };
    let (owner, modifier) = if parts.is_empty() {
        (head, None)
    } else {
        let (of, noun) = parts.split_last()?;
        let owner = noun.last()?;
        if of.surface != "の" || !case_marker(of, owner) || !linked(owner, "nmod", head) {
            return None;
        }
        (owner, Some(noun_name(noun)?))
    };
    if determiner.is_some_and(|(det, _)| !linked(det, "det", owner)) {
        return None;
    }
    Some((determiner.map(|(_, proximal)| proximal), modifier))
}

fn source_matches(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    span: Span,
    chars: &[char],
) -> bool {
    atoms
        .first()
        .is_some_and(|atom| atom.span.start_char == span.start_char)
        && atoms
            .last()
            .is_some_and(|atom| atom.span.end_char == span.end_char)
        && atoms
            .windows(2)
            .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
        && atoms.iter().all(|atom| {
            let Some(index) = atom.doc_tok_idx else {
                return false;
            };
            !atom.is_locked
                && doc
                    .tokens
                    .get(index)
                    .is_some_and(|token| token.span == atom.span && token.sentence == sentence)
                && doc
                    .syntax
                    .get(doc.syntax.partition_point(|edge| edge.token < index))
                    .is_some_and(|edge| {
                        edge.token == index && edge.head == atom.head && edge.deprel == atom.deprel
                    })
                && chars
                    .get(atom.span.start_char..atom.span.end_char)
                    .is_some_and(|source| source.iter().copied().eq(atom.surface.chars()))
        })
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn past_application_approval_and_acknowledgement_keep_their_objects() {
        for (source, expected) in [
            (
                "規定上、担当者は昨日この申請を承認できませんでした。",
                "依規定，承辦人昨天無法核准這項申請。",
            ),
            (
                "委員会は昨日、その助成金の申請を承認できました。",
                "委員會昨天能夠核准那項補助款申請。",
            ),
            (
                "会社は昨日、その債務の存在を承認しました。",
                "公司昨天承認那筆債務存在。",
            ),
        ] {
            let translation = analyze_and_translate(
                source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(translation.target_text, expected, "{source}");
            let [first, second] = translation.clause_alignments.as_slice() else {
                panic!("expected two source clauses in {source}");
            };
            assert_eq!(first.target_span.end_char, second.target_span.start_char);
        }
    }
}
