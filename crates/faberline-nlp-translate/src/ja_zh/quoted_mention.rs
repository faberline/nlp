//! Literal mentions in verified membership clauses.
use super::*;

#[derive(Clone, Copy)]
enum TextKind {
    Literal,
    Noun,
    Part,
}

fn translate_piece(source: &str, kind: TextKind) -> Option<String> {
    if source.is_empty() {
        return Some(String::new());
    }
    let text = match kind {
        TextKind::Literal => source.to_owned(),
        TextKind::Part if source == "一部" => "一部分".to_owned(),
        TextKind::Part if source == "部" => "部分".to_owned(),
        TextKind::Noun if source == "例文" => "例句".to_owned(),
        TextKind::Noun if source == "例" => "範例".to_owned(),
        TextKind::Noun if source.ends_with('例') => {
            let prefix = source.strip_suffix('例')?;
            format!(
                "{}範例",
                translate_single_ja_term(prefix, None, Some(Upos::Noun))
            )
        }
        _ => translate_single_ja_term(source, None, Some(Upos::Noun)),
    };
    (!text.is_empty() && (matches!(kind, TextKind::Literal) || !text.chars().any(is_kana)))
        .then_some(text)
}

fn render_span(
    span: Span,
    kind: TextKind,
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<String> {
    let mut out = String::new();
    let mut cursor = span.start_char;
    for lock in &locks.locks {
        if lock.source_span.end_char <= span.start_char
            || lock.source_span.start_char >= span.end_char
        {
            continue;
        }
        if lock.source_span.start_char < cursor
            || lock.source_span.end_char > span.end_char
            || !(matches!(lock.origin, LockOrigin::Glossary { .. })
                || (matches!(kind, TextKind::Literal)
                    && lock.origin == LockOrigin::QuotedSource
                    && lock.source_span == span))
        {
            return None;
        }
        let piece: String = chars
            .get(cursor..lock.source_span.start_char)?
            .iter()
            .collect();
        out.push_str(&translate_piece(&piece, kind)?);
        out.push_str(&lock.placeholder);
        cursor = lock.source_span.end_char;
    }
    let piece: String = chars.get(cursor..span.end_char)?.iter().collect();
    out.push_str(&translate_piece(&piece, kind)?);
    Some(out)
}

// A quoted expression used as a member of a set is a literal mention.
pub(super) fn render(
    doc: &Document,
    sentence: usize,
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<(String, Vec<ClauseAlignment>)> {
    let span = doc.segmentation.sentences.get(sentence)?.span;
    let source = chars.get(span.start_char..span.end_char)?;
    let (open, close) = match source.first()? {
        '「' => ('「', '」'),
        '『' => ('『', '』'),
        _ => return None,
    };
    let close_index = source.iter().position(|c| *c == close)?;
    if close_index <= 1
        || source[1..close_index]
            .iter()
            .any(|c| matches!(c, '「' | '」' | '『' | '』'))
    {
        return None;
    }
    let inner = Span {
        start_char: span.start_char + 1,
        end_char: span.start_char + close_index,
    };
    let after_quote = inner.end_char + 1;
    let tokens: Vec<_> = doc
        .tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.sentence == sentence
                && t.span.start_char >= after_quote
                && t.span.end_char <= span.end_char
        })
        .collect();
    let (wa, rest) = tokens.split_first()?;
    let no_index = rest.iter().position(|(_, t)| {
        chars
            .get(t.span.start_char..t.span.end_char)
            .is_some_and(|c| c == ['の'])
    })?;
    let (nouns, suffix) = rest.split_at(no_index);
    let [no, part, tail @ ..] = suffix else {
        return None;
    };
    let head = nouns.last()?;
    let (end, tail) = tail.split_last()?;
    let surface = |t: &Token| -> Option<String> {
        Some(
            chars
                .get(t.span.start_char..t.span.end_char)?
                .iter()
                .collect(),
        )
    };
    let edge = |index: usize, relation: &str, parent: usize| {
        doc.syntax
            .iter()
            .any(|s| s.token == index && s.deprel == relation && s.head == Some(parent))
    };
    let root = tokens.iter().find(|(i, _)| {
        doc.syntax
            .iter()
            .any(|s| s.token == *i && s.deprel == "root" && s.head.is_none())
    })?;
    if wa.1.span.start_char != after_quote
        || surface(wa.1)? != "は"
        || !doc
            .syntax
            .iter()
            .any(|s| s.token == wa.0 && s.head == Some(root.0))
        || surface(no.1)? != "の"
        || !edge(no.0, "case", head.0)
        || !(edge(head.0, "nmod", part.0) || (root.0 == head.0 && edge(part.0, "advmod", head.0)))
        || !nouns
            .iter()
            .all(|(_, t)| matches!(t.upos, Some(Upos::Noun | Upos::Propn)))
        || !nouns[..nouns.len() - 1]
            .iter()
            .all(|(i, _)| edge(*i, "compound", head.0))
        || surface(part.1)? != "一部"
        || surface(end.1)? != "。"
        || !edge(end.0, "punct", root.0)
    {
        return None;
    }
    if ordinary_quote::prefix_touches_quote(chars, doc, 0, span.start_char) {
        return None;
    }
    let mut tail = tail;
    let question = tail
        .last()
        .is_some_and(|(i, t)| surface(t).as_deref() == Some("か") && edge(*i, "discourse", root.0));
    if question {
        tail = &tail[..tail.len() - 1];
    }
    let forms: Vec<_> = tail
        .iter()
        .map(|(_, t)| surface(t))
        .collect::<Option<_>>()?;
    let forms: Vec<_> = forms.iter().map(String::as_str).collect();
    let copula = match forms.as_slice() {
        ["です" | "だ"] if root.0 == part.0 && edge(tail[0].0, "cop", part.0) => "是",
        ["だった"] if root.0 == head.0 && edge(tail[0].0, "aux", part.0) => "曾是",
        ["で", "は", "ない"]
            if root.0 == tail[2].0
                && edge(tail[0].0, "case", part.0)
                && edge(tail[1].0, "case", part.0)
                && edge(part.0, "nsubj", root.0) =>
        {
            "不是"
        }
        ["で", "し", "た"]
            if root.0 == tail[1].0
                && surface(root.1)?.as_str() == "し"
                && edge(tail[0].0, "case", part.0)
                && edge(part.0, "obl", root.0)
                && edge(tail[2].0, "aux", root.0) =>
        {
            "曾是"
        }
        ["で", "は", "あり", "ませ", "ん"] | ["で", "は", "あり", "ませ", "ん", "でし", "た"]
            if root.0 == tail[2].0
                && surface(root.1)?.as_str() == "あり"
                && edge(tail[0].0, "case", part.0)
                && edge(tail[1].0, "case", part.0)
                && edge(part.0, "nsubj", root.0)
                && tail[3..].iter().all(|(i, _)| edge(*i, "aux", root.0)) =>
        {
            if tail.len() == 7 {
                "當時不是"
            } else {
                "不是"
            }
        }
        _ => return None,
    };
    let noun_span = Span {
        start_char: nouns[0].1.span.start_char,
        end_char: head.1.span.end_char,
    };
    let part_span = part.1.span;
    for lock in &locks.locks {
        if lock.source_span.start_char >= span.end_char
            || lock.source_span.end_char <= span.start_char
        {
            continue;
        }
        if ![inner, noun_span, part_span].iter().any(|s| {
            lock.source_span.start_char >= s.start_char && lock.source_span.end_char <= s.end_char
        }) {
            return None;
        }
    }
    let literal = render_span(inner, TextKind::Literal, chars, locks)?;
    let noun = render_span(noun_span, TextKind::Noun, chars, locks)?;
    let part = render_span(part_span, TextKind::Part, chars, locks)?;
    let ending = if question { "嗎？" } else { "。" };
    render_clause_parts(
        doc,
        sentence,
        [(
            span,
            format!("{open}{literal}{close}{copula}{noun}的{part}{ending}"),
        )],
    )
}
