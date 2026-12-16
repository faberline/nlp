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

fn membership_piece(start: usize, end: usize, no: Span, chars: &[char]) -> Option<String> {
    let mut out = String::new();
    if start < no.start_char {
        let piece: String = chars.get(start..end.min(no.start_char))?.iter().collect();
        out.push_str(&translate_piece(&piece, TextKind::Noun)?);
    }
    if start < no.end_char && end > no.start_char {
        out.push('的');
    }
    if end > no.end_char {
        let piece: String = chars.get(start.max(no.end_char)..end)?.iter().collect();
        out.push_str(&translate_piece(&piece, TextKind::Part)?);
    }
    Some(out)
}

fn render_membership(
    span: Span,
    no: Span,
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
        if !matches!(lock.origin, LockOrigin::Glossary { .. })
            || lock.source_span.start_char < cursor
        {
            return None;
        }
        out.push_str(&membership_piece(
            cursor,
            lock.source_span.start_char,
            no,
            chars,
        )?);
        out.push_str(&lock.placeholder);
        cursor = lock.source_span.end_char.min(span.end_char);
    }
    out.push_str(&membership_piece(cursor, span.end_char, no, chars)?);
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
    let mut closers = vec![close];
    let mut close_index = None;
    for (index, ch) in source.iter().copied().enumerate().skip(1) {
        match ch {
            '「' => closers.push('」'),
            '『' => closers.push('』'),
            '」' | '』' => {
                if closers.pop()? != ch {
                    return None;
                }
                if closers.is_empty() {
                    close_index = Some(index);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_index = close_index?;
    if close_index <= 1 {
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
    let root = doc.tokens.iter().enumerate().find(|(i, t)| {
        t.sentence == sentence
            && doc
                .syntax
                .iter()
                .any(|s| s.token == *i && s.deprel == "root" && s.head.is_none())
    })?;
    let root_in_quote =
        root.1.span.start_char >= inner.start_char && root.1.span.end_char <= inner.end_char;
    if wa.1.span.start_char != after_quote
        || surface(wa.1)? != "は"
        || !doc
            .syntax
            .iter()
            .any(|s| s.token == wa.0 && s.head == Some(root.0))
        || surface(no.1)? != "の"
        || !edge(no.0, "case", head.0)
        || !(edge(head.0, "nmod", part.0)
            || (root.0 == head.0 && edge(part.0, "advmod", head.0))
            || (root_in_quote && edge(head.0, "nmod", root.0) && edge(part.0, "advmod", root.0)))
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
    let question_token = tail.last().map(|(_, t)| t.span);
    let question = tail.last().is_some_and(|(i, t)| {
        surface(t).as_deref() == Some("か")
            && (edge(*i, "discourse", root.0) || edge(*i, "discourse", part.0))
    });
    if question {
        tail = &tail[..tail.len() - 1];
    }
    let copula_span = Span {
        start_char: tail.first()?.1.span.start_char,
        end_char: tail.last()?.1.span.end_char,
    };
    let forms: Vec<_> = tail
        .iter()
        .map(|(_, t)| surface(t))
        .collect::<Option<_>>()?;
    let forms: Vec<_> = forms.iter().map(String::as_str).collect();
    let copula = match forms.as_slice() {
        ["です" | "だ"] if root.0 == part.0 && edge(tail[0].0, "cop", part.0) => "是",
        ["だった"] if (root.0 == head.0 || root_in_quote) && edge(tail[0].0, "aux", part.0) => {
            "曾是"
        }
        ["ではなかった"] if root_in_quote && edge(tail[0].0, "aux", part.0) => "當時不是",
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
    let membership = Span {
        start_char: noun_span.start_char,
        end_char: part.1.span.end_char,
    };
    if noun_span.end_char != no.1.span.start_char || no.1.span.end_char != part.1.span.start_char {
        return None;
    }
    let predicate = Span {
        start_char: membership.start_char,
        end_char: end.1.span.end_char,
    };
    let mut copula_text = copula.to_owned();
    let mut question_text = if question {
        "嗎".to_owned()
    } else {
        String::new()
    };
    let mut punctuation = "。".to_owned();
    let mut punctuation_locked = false;
    for lock in &locks.locks {
        if lock.source_span.start_char >= span.end_char
            || lock.source_span.end_char <= span.start_char
        {
            continue;
        }
        if ![inner, predicate].iter().any(|s| {
            lock.source_span.start_char >= s.start_char && lock.source_span.end_char <= s.end_char
        }) {
            return None;
        }
        if lock.source_span.start_char < copula_span.end_char
            && lock.source_span.end_char > copula_span.start_char
        {
            if lock.source_span.start_char > copula_span.start_char
                || lock.source_span.end_char < copula_span.end_char
            {
                return None;
            }
            // A lock that starts in the membership is emitted there once.
            copula_text = if lock.source_span.start_char < membership.end_char {
                String::new()
            } else {
                lock.placeholder.clone()
            };
        }
        if question
            && question_token.is_some_and(|q| {
                lock.source_span.start_char <= q.start_char
                    && lock.source_span.end_char >= q.end_char
            })
        {
            question_text.clear();
            if lock.source_span.start_char >= copula_span.end_char
                && lock.source_span.end_char < end.1.span.end_char
            {
                question_text = lock.placeholder.clone();
                if lock
                    .replacement
                    .chars()
                    .last()
                    .is_some_and(|c| matches!(c, '？' | '?' | '！' | '!' | '。' | '.'))
                {
                    punctuation.clear();
                    punctuation_locked = true;
                }
            }
        }
        if lock.source_span.start_char <= end.1.span.start_char
            && lock.source_span.end_char >= end.1.span.end_char
        {
            punctuation_locked = true;
            punctuation = if lock.source_span.start_char < copula_span.end_char {
                String::new()
            } else {
                lock.placeholder.clone()
            };
        }
    }
    let literal = render_span(inner, TextKind::Literal, chars, locks)?;
    let membership = render_membership(membership, no.1.span, chars, locks)?;
    if question && !punctuation_locked {
        punctuation = "？".to_owned();
    }
    render_clause_parts(
        doc,
        sentence,
        [(
            span,
            format!("{open}{literal}{close}{copula_text}{membership}{question_text}{punctuation}"),
        )],
    )
}
