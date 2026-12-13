//! A caller's term may take in the particle that follows its noun. The parser
//! still needs that particle to place the noun in the sentence.

use faberline_nlp::doc::SemanticClass;

use crate::lock::{LockOrigin, LockedSpan, SpanLockTable};
use crate::schema::GlossaryKind;

use super::{
    Atom, Document, Span, Upos, is_companion_person, is_instrument_bunsetsu, return_endpoint,
};

#[derive(Clone, Copy)]
enum Argument {
    Object,
    Venue,
}

/// Check the request and its locks before asking for an unhinted parse.
pub(super) fn may_restore(chars: &[char], sentence: Span, locks: &SpanLockTable) -> bool {
    if locks.is_empty() {
        return false;
    }
    let Some(words) = chars.get(sentence.start_char..sentence.end_char) else {
        return false;
    };
    let Some(end) = words
        .iter()
        .rposition(|ch| !matches!(ch, '。' | '！' | '!' | '\n' | ' ' | '\u{3000}'))
    else {
        return false;
    };
    let request = &words[..=end];
    // くださいね and くださいよ ask in the same way.
    let request = request
        .strip_suffix(&['ね'])
        .or_else(|| request.strip_suffix(&['よ']))
        .unwrap_or(request);
    request.ends_with(&['く', 'だ', 'さ', 'い'])
        && locks
            .locks
            .iter()
            .any(|lock| argument(chars, sentence, lock).is_some())
}

fn argument(chars: &[char], sentence: Span, lock: &LockedSpan) -> Option<Argument> {
    let LockOrigin::Glossary { kind, .. } = lock.origin else {
        return None;
    };
    let span = lock.source_span;
    if !lock.mandatory
        || span.end_char < span.start_char + 2
        || !return_endpoint::contains_span(sentence, span)
    {
        return None;
    }
    match (kind, chars.get(span.end_char - 1)) {
        (GlossaryKind::Object | GlossaryKind::DomainTerm, Some('を')) => Some(Argument::Object),
        (GlossaryKind::Place, Some('で')) if !replacement_covers_de(&lock.replacement) => {
            Some(Argument::Venue)
        }
        _ => None,
    }
}

fn replacement_covers_de(replacement: &str) -> bool {
    let replacement = replacement.trim_start();
    // A location or means marker supplied by the caller already covers で.
    // A bare 用 or 以 can also begin place names such as 用餐區 or 以色列.
    let has_location_marker = |label: &str| label.trim_start().starts_with(['在', '於']);
    has_location_marker(replacement)
        || ["就", "只", "先", "僅", "仍", "靜候", "等候", "等待", "停留"]
            .into_iter()
            .any(|prefix| {
                replacement
                    .strip_prefix(prefix)
                    .is_some_and(has_location_marker)
            })
        || ["透過", "通過", "經由", "藉由", "藉助", "借助", "憑藉"]
            .into_iter()
            .any(|preposition| replacement.starts_with(preposition))
}

/// A copy of the locks for rendering, with each such particle left unlocked.
/// The caller's own table still records the full match.
pub(super) fn give_back(
    chars: &[char],
    sentence: Span,
    doc: &Document,
    locks: &SpanLockTable,
) -> Option<SpanLockTable> {
    let mut render = locks.clone();
    let mut changed = false;
    for lock in &mut render.locks {
        if let Some(role) = argument(chars, sentence, lock)
            && marks_argument(chars, doc, lock.source_span, role)
        {
            lock.source_span.end_char -= 1;
            changed = true;
        }
    }
    changed.then_some(render)
}

fn marks_argument(chars: &[char], doc: &Document, span: Span, role: Argument) -> bool {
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
    match role {
        Argument::Object => link.deprel == "obj",
        // A caller's Place is evidence for location. Do not let an oblique
        // link turn clear manner or means into a venue.
        Argument::Venue => link.deprel == "obl" && !is_manner_or_means(chars, doc, span, noun),
    }
}

fn is_manner_or_means(chars: &[char], doc: &Document, span: Span, noun: usize) -> bool {
    let token = &doc.tokens[noun];
    let link = &doc.syntax[noun];
    let head = Atom {
        span: token.span,
        surface: chars[token.span.start_char..token.span.end_char]
            .iter()
            .collect(),
        lemma: token.lemma.clone(),
        upos: token.upos,
        doc_tok_idx: Some(noun),
        head: link.head,
        deprel: link.deprel.clone(),
        is_locked: false,
    };
    if matches!(
        token.sem_class,
        Some(SemanticClass::Person | SemanticClass::Artifact)
    ) || is_companion_person(&head)
        || head.surface.ends_with('人')
        || matches!(
            head.surface.as_str(),
            "自分"
                | "自身"
                | "全員"
                | "ひとり"
                | "ふたり"
                | "自力"
                | "独力"
                | "人力"
                | "急ぎ"
                | "大急ぎ"
                | "無料"
                | "無償"
        )
    {
        return true;
    }

    // A compound can end in an instrument word and still name a place:
    // 出口 ends in 口. Check the full locked expression.
    let phrase = Atom {
        surface: chars[span.start_char..token.span.end_char].iter().collect(),
        ..head
    };
    match phrase.surface.as_str() {
        "車" | "電車" | "バス" | "自転車" | "近道" => link
            .head
            .and_then(|id| doc.tokens.get(id))
            .and_then(|verb| verb.lemma.as_deref())
            .is_some_and(|verb| matches!(verb, "行く" | "来る" | "帰る" | "戻る" | "向かう")),
        "手作業" | "手動" | "手書き" | "手入力" | "手分け" | "機械" | "地図" | "大声"
        | "日本語" | "英語" | "中国語" => true,
        _ => is_instrument_bunsetsu(std::slice::from_ref(&phrase)),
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
