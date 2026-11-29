//! A simple deadline bounds completion of the letter-writing action.

use super::{
    Atom, Bunsetsu, BunsetsuRole, Document, GlossaryKind, LOCKED_OBJECT_ATOM, LockedSpan,
    SpanLockTable, Token, Upos, build_sentence_atoms, clock_case_governor, core_non_punct,
    deadline_governor, explicit_clock_case, group_into_bunsetsus, linked_letter_case,
    normalize_clock_atoms, predicate_glossary,
};

fn case_inclusive_lock<'a>(chars: &[char], locks: &'a SpanLockTable) -> Option<&'a LockedSpan> {
    let [lock] = locks.locks.as_slice() else {
        return None;
    };
    (predicate_glossary::kind(lock) == Some(GlossaryKind::Object)
        && chars.get(lock.source_span.start_char..lock.source_span.end_char)
            == Some(&['手', '紙', 'を']))
    .then_some(lock)
}

pub(crate) fn may_restore(text: &str, chars: &[char], locks: &SpanLockTable) -> bool {
    text.contains('書')
        && text.contains('に')
        && !text.contains(['「', '」', '『', '』', '"', '“', '”'])
        && case_inclusive_lock(chars, locks).is_some()
}

pub(crate) fn restore(
    sentence: usize,
    doc: &Document,
    tokens: &[&Token],
    chars: &[char],
    locks: &mut SpanLockTable,
) -> bool {
    let Some(lock) = case_inclusive_lock(chars, locks) else {
        return false;
    };
    let original = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    let original = normalize_clock_atoms(&original);
    let groups = group_into_bunsetsus(&original, doc, sentence);
    let predicates = groups
        .iter()
        .filter(|group| group.role == BunsetsuRole::Predicate);
    let Some(action) = writing_action(&groups, predicates, &original) else {
        return false;
    };
    let Some((letter, case)) = letter_object(&original, chars, action) else {
        return false;
    };
    if lock.source_span.start_char != letter.span.start_char
        || lock.source_span.end_char != case.span.end_char
        || !groups.iter().any(|group| {
            simple_deadline(group, doc, action)
                || explicit_clock_case(group).is_some_and(|(clock, case)| {
                    case.surface == "に" && clock_case_governor(clock, case, doc) == Some(action)
                })
        })
    {
        return false;
    }
    // Expose を only for rendering. Public glossary hits use the original table.
    locks.locks[0].source_span = letter.span;
    true
}

pub(super) fn completion_object<'a>(
    groups: &[Bunsetsu],
    predicates: &[Bunsetsu],
    source: &'a [Atom],
    doc: &Document,
    chars: &[char],
) -> Option<&'a str> {
    let action = writing_action(groups, predicates.iter(), source)?;
    if !groups
        .iter()
        .any(|group| simple_deadline(group, doc, action))
    {
        return None;
    }
    let (letter, _) = letter_object(source, chars, action)?;
    Some(if letter.is_locked {
        letter.surface.as_str()
    } else {
        "信"
    })
}

fn simple_deadline(group: &Bunsetsu, doc: &Document, action: usize) -> bool {
    group.atoms.len() == 3 && deadline_governor(group, doc) == Some(action)
}

fn writing_action<'p>(
    groups: &[Bunsetsu],
    mut predicates: impl Iterator<Item = &'p Bunsetsu>,
    source: &[Atom],
) -> Option<usize> {
    let predicate = predicates.next()?;
    if predicates.next().is_some()
        || predicate.sconj_tail.is_some()
        || predicate.sfp_tail.is_some()
        || groups.iter().any(|group| group.role == BunsetsuRole::IObj)
        || source
            .iter()
            .any(|atom| matches!(atom.surface.as_str(), "？" | "?"))
    {
        return None;
    }
    let verb = match core_non_punct(&predicate.atoms) {
        [verb] if verb.surface == "書く" => verb,
        [verb, polite]
            if !polite.is_locked
                && polite.surface == "ます"
                && polite.deprel == "aux"
                && polite.head == verb.doc_tok_idx =>
        {
            verb
        }
        _ => return None,
    };
    if verb.is_locked
        || verb.upos != Some(Upos::Verb)
        || verb.lemma.as_deref() != Some("書く")
        || verb.deprel != "root"
    {
        return None;
    }
    verb.doc_tok_idx
}

fn letter_object<'a>(
    source: &'a [Atom],
    chars: &[char],
    action: usize,
) -> Option<(&'a Atom, &'a Atom)> {
    source.windows(2).find_map(|pair| {
        let [letter, case] = pair else { return None };
        let is_letter = if letter.is_locked {
            letter.lemma.as_deref() == Some(LOCKED_OBJECT_ATOM)
                && chars.get(letter.span.start_char..letter.span.end_char) == Some(&['手', '紙'])
        } else {
            letter.surface == "手紙"
        };
        (is_letter
            && letter.deprel == "obj"
            && letter.head == Some(action)
            && case.surface == "を"
            && linked_letter_case(letter, case))
        .then_some((letter, case))
    })
}

#[cfg(test)]
mod tests {
    use faberline_nlp::Span;
    use faberline_nlp::doc::model::Backend;

    use crate::{
        GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslationGlossary,
        analyze_and_translate,
    };

    fn span_text(text: &str, span: Span) -> String {
        text.chars()
            .skip(span.start_char)
            .take(span.end_char - span.start_char)
            .collect()
    }

    #[test]
    fn letter_deadlines_preserve_completion_and_object_terms() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (source, prefix) in [
            ("私は六時までに手紙を書きます。", "我最晚在六點寫完"),
            ("私は日曜日までに手紙を書きます。", "我最晚在星期日寫完"),
            ("私は六時に手紙を書きます。", "我在六點寫"),
        ] {
            for term in [None, Some("手紙"), Some("手紙を")] {
                let mut glossary = TranslationGlossary::new();
                if let Some(term) = term {
                    glossary.objects.push(GlossaryEntry {
                        canonical: term.into(),
                        surfaces: vec![term.into()],
                        targets: [(TargetVariant::ZhHant, "信函".into())].into(),
                        ..GlossaryEntry::default()
                    });
                }
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                let label = if term.is_some() { "信函" } else { "信" };
                assert_eq!(result.target_text, format!("{prefix}{label}。"));
                if let Some(term) = term {
                    let [hit] = result.glossary_hits.as_slice() else {
                        panic!("expected one glossary hit for {term}");
                    };
                    assert_eq!(hit.kind, GlossaryKind::Object);
                    assert_eq!(span_text(source, hit.source_span), term);
                    assert_eq!(span_text(&result.target_text, hit.target_span), label);
                } else {
                    assert!(result.glossary_hits.is_empty());
                }
            }
        }
    }
}
