//! Literal mentions in verified membership clauses.
use super::*;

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
    let [wa, nouns @ .., no, part, cop, end] = tokens.as_slice() else {
        return None;
    };
    let head = nouns.last()?;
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
    let root = doc
        .syntax
        .iter()
        .any(|s| s.token == part.0 && s.deprel == "root" && s.head.is_none());
    if wa.1.span.start_char != after_quote
        || surface(wa.1)? != "は"
        || !doc
            .syntax
            .iter()
            .any(|s| s.token == wa.0 && s.head == Some(part.0))
        || surface(no.1)? != "の"
        || !edge(no.0, "case", head.0)
        || !edge(head.0, "nmod", part.0)
        || !nouns
            .iter()
            .all(|(_, t)| matches!(t.upos, Some(Upos::Noun | Upos::Propn)))
        || !nouns[..nouns.len() - 1]
            .iter()
            .all(|(i, _)| edge(*i, "compound", head.0))
        || surface(part.1)? != "一部"
        || !root
        || !matches!(surface(cop.1)?.as_str(), "です" | "だ")
        || !edge(cop.0, "cop", part.0)
        || surface(end.1)? != "。"
        || !edge(end.0, "punct", part.0)
    {
        return None;
    }
    if ordinary_quote::prefix_touches_quote(chars, doc, 0, span.start_char) {
        return None;
    }
    let mut literal = String::new();
    let mut cursor = inner.start_char;
    let noun_span = Span {
        start_char: nouns[0].1.span.start_char,
        end_char: head.1.span.end_char,
    };
    let noun_surface: String = chars
        .get(noun_span.start_char..noun_span.end_char)?
        .iter()
        .collect();
    let mut noun = if noun_surface == "例文" {
        "例句".to_owned()
    } else if surface(head.1)? == "例" && nouns.len() > 1 {
        let prefix: String = chars
            .get(noun_span.start_char..head.1.span.start_char)?
            .iter()
            .collect();
        format!(
            "{}範例",
            translate_single_ja_term(&prefix, None, Some(Upos::Noun))
        )
    } else {
        translate_single_ja_term(&noun_surface, None, head.1.upos)
    };
    for lock in &locks.locks {
        if lock.source_span.start_char >= span.end_char
            || lock.source_span.end_char <= span.start_char
        {
            continue;
        }
        if lock.source_span.start_char >= inner.start_char
            && lock.source_span.end_char <= inner.end_char
            && (matches!(lock.origin, LockOrigin::Glossary { .. })
                || (lock.source_span == inner && lock.origin == LockOrigin::QuotedSource))
        {
            literal.extend(chars.get(cursor..lock.source_span.start_char)?.iter());
            literal.push_str(&lock.placeholder);
            cursor = lock.source_span.end_char;
        } else if lock.source_span == noun_span
            && matches!(lock.origin, LockOrigin::Glossary { .. })
        {
            noun.clone_from(&lock.placeholder);
        } else {
            return None;
        }
    }
    literal.extend(chars.get(cursor..inner.end_char)?.iter());
    if noun.is_empty() || noun.chars().any(is_kana) {
        return None;
    }
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("{open}{literal}{close}是{noun}的一部分。"))],
    )
}
