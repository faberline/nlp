//! A caller's term may take in the particle that follows its noun. The parser
//! still needs that particle to place the noun in the sentence.

use faberline_nlp::doc::SemanticClass;

use crate::lock::{LockOrigin, LockedSpan, SpanLockTable};
use crate::schema::GlossaryKind;

use super::{Document, Span, Upos};

/// A copy of the locks for rendering, with each such particle left unlocked.
/// The caller's own table still records the full match.
pub(super) fn give_back(
    chars: &[char],
    sentence: Span,
    doc: &Document,
    locks: &SpanLockTable,
) -> Option<SpanLockTable> {
    // Other sentence shapes have their own handling of these terms.
    let words = chars.get(sentence.start_char..sentence.end_char)?;
    let end = words
        .iter()
        .rposition(|ch| !matches!(ch, '。' | '！' | '!' | '\n' | ' ' | '\u{3000}'))?;
    let request = &words[..=end];
    // くださいね and くださいよ ask in the same way.
    let request = request
        .strip_suffix(&['ね'])
        .or_else(|| request.strip_suffix(&['よ']))
        .unwrap_or(request);
    if !request.ends_with(&['く', 'だ', 'さ', 'い']) {
        return None;
    }
    let mut render = locks.clone();
    let mut changed = false;
    for lock in &mut render.locks {
        if marks_argument(chars, doc, lock) {
            lock.source_span.end_char -= 1;
            changed = true;
        }
    }
    changed.then_some(render)
}

fn marks_argument(chars: &[char], doc: &Document, lock: &LockedSpan) -> bool {
    let LockOrigin::Glossary { kind, .. } = lock.origin else {
        return false;
    };
    let span = lock.source_span;
    if !lock.mandatory || span.end_char < span.start_char + 2 {
        return false;
    }
    let Some(particle) = doc.tokens.iter().position(|token| {
        token.span.start_char + 1 == span.end_char && token.span.end_char == span.end_char
    }) else {
        return false;
    };
    let Some(node) = doc
        .syntax
        .get(particle)
        .filter(|node| node.deprel == "case")
    else {
        return false;
    };
    let Some(noun) = node.head else {
        return false;
    };
    let (Some(token), Some(link)) = (doc.tokens.get(noun), doc.syntax.get(noun)) else {
        return false;
    };
    if token.span.end_char + 1 != span.end_char
        || token.span.start_char < span.start_char
        || !matches!(token.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron))
    {
        return false;
    }
    match (kind, chars.get(span.end_char - 1)) {
        (GlossaryKind::Object | GlossaryKind::DomainTerm, Some('を')) => link.deprel == "obj",
        // A label that already says "at" stands for the particle too. A tool
        // marked with で is not a venue.
        (GlossaryKind::Place, Some('で')) => {
            link.deprel == "obl"
                // 一人で says how, not where.
                && !chars
                    .get(token.span.start_char..token.span.end_char)
                    .is_some_and(|noun| noun.ends_with(&['人']))
                && !lock.replacement.trim_start().starts_with(['在', '於'])
                && token.sem_class != Some(SemanticClass::Artifact)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use faberline_nlp::doc::{Options, analyze_document};

    use super::*;
    use crate::TargetVariant;

    fn unhinted_lookups(text: &str, sentence: usize, term: Option<(&str, GlossaryKind)>) -> usize {
        let options = Options {
            cpu_syntax: true,
            enrich_morphology: true,
            ..Default::default()
        };
        let mut hinted = options.clone();
        let mut candidates = Vec::new();
        if let Some((term, kind)) = term {
            hinted.lexicon.push(term.to_owned());
            let start_char = text[..text.find(term).unwrap()].chars().count();
            candidates.push((
                1,
                Span {
                    start_char,
                    end_char: start_char + term.chars().count(),
                },
                "指定地點".to_owned(),
                LockOrigin::Glossary {
                    canonical: term.to_owned(),
                    kind,
                },
                true,
            ));
        }
        let doc = analyze_document(text, &hinted);
        let unhinted = analyze_document(text, &options);
        let chars: Vec<_> = text.chars().collect();
        let tokens: Vec<_> = doc
            .tokens
            .iter()
            .filter(|t| t.sentence == sentence)
            .collect();
        let calls = Cell::new(0);
        super::super::translate_ja_sentence(
            sentence,
            &chars,
            &doc,
            &tokens,
            &SpanLockTable::build(candidates),
            None,
            None,
            &|| {
                calls.set(calls.get() + 1);
                Some(&unhinted)
            },
            &mut Default::default(),
            TargetVariant::ZhHant,
            None,
            None,
            &mut Default::default(),
            None,
            &mut Default::default(),
        );
        calls.get()
    }

    #[test]
    fn only_a_request_with_an_applicable_lock_may_reparse() {
        let cases = [
            ("公園で待ちます。", 0, None, 0),
            ("公園で待ってください。", 0, None, 0),
            (
                "公園で待ちます。",
                0,
                Some(("公園で", GlossaryKind::Place)),
                0,
            ),
            (
                "公園で待ちます。ここで待ってください。",
                1,
                Some(("公園で", GlossaryKind::Place)),
                0,
            ),
            (
                "公園で待ってください。",
                0,
                Some(("公園", GlossaryKind::Place)),
                0,
            ),
            (
                "公園で待ってください。",
                0,
                Some(("公園で", GlossaryKind::DomainTerm)),
                0,
            ),
            (
                "公園で待ってください。",
                0,
                Some(("公園で", GlossaryKind::Place)),
                1,
            ),
        ];
        let differences: Vec<_> = cases
            .into_iter()
            .filter_map(|(text, sentence, term, expected)| {
                let actual = unhinted_lookups(text, sentence, term);
                (actual != expected).then_some((text, sentence, term, expected, actual))
            })
            .collect();
        assert!(differences.is_empty(), "{differences:?}");
    }
}
