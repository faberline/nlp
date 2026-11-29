//! Preserve the original object relation when a glossary covers 宿題を.

use super::{
    Atom, Document, GlossaryKind, LOCKED_OBJECT_ATOM, LockedSpan, SpanLockTable, Token, Upos,
    build_sentence_atoms, dasu_case_link, predicate_glossary,
};

pub(super) fn is_locked_homework(atom: &Atom, chars: &[char]) -> bool {
    atom.is_locked
        && atom.lemma.as_deref() == Some(LOCKED_OBJECT_ATOM)
        && atom.deprel == "obj"
        && chars.get(atom.span.start_char..atom.span.end_char) == Some(&['宿', '題'])
}

fn covers_case(lock: &LockedSpan, chars: &[char]) -> bool {
    predicate_glossary::kind(lock) == Some(GlossaryKind::Object)
        && chars.get(lock.source_span.start_char..lock.source_span.end_char)
            == Some(&['宿', '題', 'を'])
}

pub(crate) fn may_restore(text: &str, chars: &[char], locks: &SpanLockTable) -> bool {
    text.contains('出')
        && !text.contains(['「', '」', '『', '』', '"', '“', '”'])
        && locks.locks.iter().any(|lock| covers_case(lock, chars))
}

pub(crate) fn restore(
    sentence: usize,
    doc: &Document,
    tokens: &[&Token],
    chars: &[char],
    locks: &mut SpanLockTable,
) -> bool {
    let plain = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    let mut restored = false;
    for lock in &mut locks.locks {
        if !covers_case(lock, chars) {
            continue;
        }
        let Some(noun) = plain.windows(2).find_map(|pair| {
            let [noun, case] = pair else { return None };
            let action = noun.head?;
            (noun.span.start_char == lock.source_span.start_char
                && case.span.end_char == lock.source_span.end_char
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
        // Shorten only the rendering lock. The public match still covers を.
        lock.source_span = noun.span;
        restored = true;
    }
    restored
}

#[cfg(test)]
mod tests {
    use faberline_nlp::doc::model::Backend;

    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslatedDocument, TranslationGlossary,
        analyze_and_translate,
    };

    fn translate(source: &str, term: &str) -> TranslatedDocument {
        let glossary = TranslationGlossary {
            objects: vec![GlossaryEntry {
                canonical: term.into(),
                surfaces: vec![term.into()],
                targets: [(TargetVariant::ZhHant, "課後作業".into())].into(),
                ..GlossaryEntry::default()
            }],
            ..TranslationGlossary::new()
        };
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
    fn homework_object_keeps_the_action_and_full_glossary_match() {
        for term in ["宿題", "宿題を"] {
            for (source, expected) in [
                ("学生は先生に宿題を出します。", "學生把課後作業交給老師。"),
                ("教師は学生に宿題を出します。", "老師出課後作業給學生。"),
                ("私は引き出しから宿題を出します。", "我從抽屜拿出課後作業。"),
            ] {
                let result = translate(source, term);
                assert_eq!(result.target_text, expected, "{source}: {term}");
                let [hit] = result.glossary_hits.as_slice() else {
                    panic!("expected one glossary hit for {source}: {term}");
                };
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
        let result = translate("生徒は宿題をして、先生が本を出します。", "宿題を");
        assert_eq!(result.target_text, "生徒課後作業，老師拿出書。");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one glossary hit");
        };
        assert_eq!(hit.source_span.end_char - hit.source_span.start_char, 3);
    }
}
