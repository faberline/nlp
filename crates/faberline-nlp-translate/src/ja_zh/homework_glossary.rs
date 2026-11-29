//! Preserve the original object relation when a glossary covers 宿題 or 宿題を.

use super::{
    Atom, Document, GlossaryKind, LOCKED_OBJECT_ATOM, LockOrigin, LockedSpan, SpanLockTable, Token,
    Upos, build_sentence_atoms, dasu_case_link, ordinary_quote, predicate_glossary,
};

pub(super) fn is_locked_homework(atom: &Atom, chars: &[char]) -> bool {
    atom.is_locked
        && atom.lemma.as_deref() == Some(LOCKED_OBJECT_ATOM)
        && atom.deprel == "obj"
        && chars.get(atom.span.start_char..atom.span.end_char) == Some(&['宿', '題'])
}

fn covers_homework(lock: &LockedSpan, chars: &[char], allow_domain: bool) -> bool {
    let spelling = chars.get(lock.source_span.start_char..lock.source_span.end_char);
    match predicate_glossary::kind(lock) {
        Some(GlossaryKind::Object) => spelling == Some(&['宿', '題', 'を']),
        Some(GlossaryKind::DomainTerm) if allow_domain => {
            matches!(spelling, Some(['宿', '題'] | ['宿', '題', 'を']))
        }
        _ => false,
    }
}

pub(crate) fn may_restore(text: &str, chars: &[char], locks: &SpanLockTable) -> bool {
    text.contains('出')
        && !text.contains(['「', '」', '『', '』', '"', '“', '”'])
        && locks
            .locks
            .iter()
            .any(|lock| covers_homework(lock, chars, locks.locks.len() == 1))
}

pub(crate) fn restore(
    sentence: usize,
    doc: &Document,
    tokens: &[&Token],
    chars: &[char],
    locks: &mut SpanLockTable,
) -> bool {
    let plain = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    let allow_domain = matches!(locks.locks.as_slice(), [lock]
        if predicate_glossary::kind(lock) == Some(GlossaryKind::DomainTerm))
        && !ordinary_quote::sentence_touches_quote(chars, doc, sentence);
    let mut restored = false;
    for lock in &mut locks.locks {
        if !covers_homework(lock, chars, allow_domain) {
            continue;
        }
        let Some(noun) = plain.windows(2).find_map(|pair| {
            let [noun, case] = pair else { return None };
            let action = noun.head?;
            (noun.span.start_char == lock.source_span.start_char
                && (noun.span.end_char == lock.source_span.end_char
                    || case.span.end_char == lock.source_span.end_char)
                && noun.surface == "宿題"
                && noun.upos == Some(Upos::Noun)
                && noun.deprel == "obj"
                && case.surface == "を"
                && dasu_case_link(noun, case)
                && plain.iter().any(|verb| {
                    verb.doc_tok_idx == Some(action)
                        && verb.upos == Some(Upos::Verb)
                        && verb.lemma.as_deref() == Some("出す")
                }))
            .then_some(noun)
        }) else {
            continue;
        };
        // The rendering lock supplies the proved object. The original lock reports the hit.
        lock.source_span = noun.span;
        if let LockOrigin::Glossary { kind, .. } = &mut lock.origin {
            *kind = GlossaryKind::Object;
        }
        restored = true;
    }
    restored
}

#[cfg(test)]
mod tests {
    use faberline_nlp::doc::model::Backend;

    use crate::{
        GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslatedDocument,
        TranslationGlossary, analyze_and_translate,
    };

    fn translate(source: &str, term: &str, kind: GlossaryKind) -> TranslatedDocument {
        let mut glossary = TranslationGlossary::new();
        let entries = match kind {
            GlossaryKind::DomainTerm => &mut glossary.domain_terms,
            GlossaryKind::Object => &mut glossary.objects,
            _ => panic!("expected a homework term"),
        };
        entries.push(GlossaryEntry {
            canonical: term.into(),
            surfaces: vec![term.into()],
            targets: [(TargetVariant::ZhHant, "課後作業".into())].into(),
            ..GlossaryEntry::default()
        });
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn homework_glossary_keeps_the_action_and_full_match() {
        for (source, expected) in [
            ("学生は先生に宿題を出します。", "學生把課後作業交給老師。"),
            ("教師は学生に宿題を出します。", "老師出課後作業給學生。"),
            ("私は引き出しから宿題を出します。", "我從抽屜拿出課後作業。"),
        ] {
            for (kind, term) in [
                (GlossaryKind::Object, "宿題"),
                (GlossaryKind::Object, "宿題を"),
                (GlossaryKind::DomainTerm, "宿題"),
                (GlossaryKind::DomainTerm, "宿題を"),
            ] {
                let result = translate(source, term, kind);
                assert_eq!(result.target_text, expected, "{source}: {term}");
                let [hit] = result.glossary_hits.as_slice() else {
                    panic!("expected one glossary hit for {source}: {term}");
                };
                assert_eq!(hit.kind, kind);
                let start = source.find(term).unwrap();
                let start_char = source[..start].chars().count();
                assert_eq!(hit.source_span.start_char, start_char);
                assert_eq!(hit.source_span.end_char, start_char + term.chars().count());
                let matched: String = result
                    .target_text
                    .chars()
                    .skip(hit.target_span.start_char)
                    .take(hit.target_span.end_char - hit.target_span.start_char)
                    .collect();
                assert_eq!(matched, "課後作業");
            }
        }
    }

    #[test]
    fn another_action_in_the_sentence_does_not_change_the_homework_match() {
        let result = translate(
            "生徒は宿題をして、先生が本を出します。",
            "宿題を",
            GlossaryKind::Object,
        );
        assert_eq!(result.target_text, "生徒課後作業，老師拿出書。");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one glossary hit");
        };
        assert_eq!(hit.source_span.end_char - hit.source_span.start_char, 3);
    }

    #[test]
    fn a_domain_term_requires_homework_to_be_the_object_of_dasu() {
        let result = translate(
            "生徒は先生に本を出して宿題を読みます。",
            "宿題を",
            GlossaryKind::DomainTerm,
        );
        assert_eq!(result.target_text, "生徒給老師拿出書，課後作業讀。");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one glossary hit");
        };
        assert_eq!(hit.kind, GlossaryKind::DomainTerm);
        assert_eq!(hit.source_span.end_char - hit.source_span.start_char, 3);
    }
}
