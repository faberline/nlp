//! Keep the original case of a verified clock covered by a domain glossary.

use super::{
    Atom, CLOCK_ATOM, Document, GlossaryKind, LockedSpan, SpanLockTable, Token, Upos,
    clock_case_governor, has_temporal_deadline, is_event_boundary, normalized_sentence_atoms,
    predicate_glossary, render_clock_surface, selects_time_value,
};

const VERIFIED_CLOCK: &str = "__ja_verified_glossary_clock";

pub(super) fn is_verified(atom: &Atom) -> bool {
    atom.lemma.as_deref() == Some(VERIFIED_CLOCK)
}

pub(super) fn verified_lock<'a>(
    atoms: &[Atom],
    locks: Option<&'a SpanLockTable>,
) -> Option<&'a LockedSpan> {
    let [lock] = locks?.locks.as_slice() else {
        return None;
    };
    atoms
        .iter()
        .any(|atom| is_verified(atom) && atom.surface == lock.placeholder)
        .then_some(lock)
}

fn clock_lock<'a>(chars: &[char], locks: &'a SpanLockTable) -> Option<&'a LockedSpan> {
    let [lock] = locks.locks.as_slice() else {
        return None;
    };
    if predicate_glossary::kind(lock) != Some(GlossaryKind::DomainTerm) {
        return None;
    }
    let raw: String = chars
        .get(lock.source_span.start_char..lock.source_span.end_char)?
        .iter()
        .collect();
    let clock = raw
        .strip_suffix("までに")
        .or_else(|| raw.strip_suffix("まで"))
        .or_else(|| raw.strip_suffix('に'))
        .unwrap_or(&raw);
    render_clock_surface(clock)
        .is_some_and(|(_, has_case)| !has_case)
        .then_some(lock)
}

pub(super) fn may_restore(chars: &[char], sentence: &[char], locks: &SpanLockTable) -> bool {
    !sentence
        .iter()
        .any(|c| matches!(c, '「' | '」' | '『' | '』' | '"' | '“' | '”'))
        && clock_lock(chars, locks).is_some()
}

pub(super) fn render_atoms(
    sentence: usize,
    chars: &[char],
    doc: &Document,
    tokens: &[&Token],
    locks: &SpanLockTable,
) -> Option<Vec<Atom>> {
    let lock = clock_lock(chars, locks)?;
    // The unlocked view retains the clock and every native particle, including fused 時に.
    let mut atoms =
        normalized_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    let (index, point) = atoms.windows(2).enumerate().find_map(|(index, pair)| {
        let [clock, case] = pair else { return None };
        if clock.lemma.as_deref() != Some(CLOCK_ATOM)
            || clock.span.start_char != lock.source_span.start_char
            || clock.span.end_char != case.span.start_char
            || case.is_locked
            || case.upos != Some(Upos::Adp)
        {
            return None;
        }
        let original_end = lock.source_span.end_char;
        let covered = match (case.surface.as_str(), atoms.get(index + 2)) {
            ("まで", Some(ni))
                if ni.surface == "に" && ni.span.start_char == case.span.end_char =>
            {
                // A complete clock-only deadline already renders correctly.
                has_temporal_deadline(&atoms[index..=index + 2], doc)
                    && (original_end == case.span.end_char || original_end == ni.span.end_char)
            }
            ("に" | "まで", _) => {
                original_end == clock.span.end_char || original_end == case.span.end_char
            }
            _ => false,
        };
        if !covered {
            return None;
        }
        let governor = clock_case_governor(clock, case, doc)?;
        let action = atoms.iter().find(|atom| {
            atom.doc_tok_idx == Some(governor) && !atom.is_locked && atom.upos == Some(Upos::Verb)
        })?;
        let point = case.surface == "に";
        let lemma = action.lemma.as_deref().unwrap_or(&action.surface);
        // Scheduled starts and ends already render clock points without an added 在.
        if point && is_event_boundary(lemma) {
            return None;
        }
        // Plain transitive する can set a value without a separate lexical verb.
        if point
            && (selects_time_value(lemma)
                || lemma == "する"
                    && atoms
                        .iter()
                        .any(|atom| atom.head == Some(governor) && atom.deprel == "obj"))
        {
            return None;
        }
        Some((index, point))
    })?;
    let clock = &mut atoms[index];
    clock.lemma = Some(VERIFIED_CLOCK.to_owned());
    clock.surface.clone_from(&lock.placeholder);
    if point && !lock.replacement.starts_with('在') {
        clock.surface.insert(0, '在');
    }
    Some(atoms)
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

    fn check_clock_term(source: &str, term: &str, replacement: &str, expected: &str) {
        let glossary = TranslationGlossary {
            domain_terms: vec![GlossaryEntry {
                canonical: term.into(),
                surfaces: vec![term.into()],
                targets: [(TargetVariant::ZhHant, replacement.into())].into(),
                ..GlossaryEntry::default()
            }],
            ..TranslationGlossary::new()
        };
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.target_text, expected, "{source}: {term}");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one glossary hit for {term}");
        };
        assert_eq!(hit.kind, GlossaryKind::DomainTerm);
        assert_eq!(span_text(source, hit.source_span), term);
        assert_eq!(span_text(&result.target_text, hit.target_span), replacement);
    }

    #[test]
    fn clock_term_keeps_deadline_point_and_continuation_distinct() {
        for (source, terms, expected) in [
            (
                "私は六時まで日本語を勉強します。",
                &["六時", "六時まで"][..],
                "我學習日本語到六點整。",
            ),
            (
                "私は六時までに手紙を書きます。",
                &["六時", "六時まで", "六時までに"][..],
                "我最晚在六點整寫完信。",
            ),
            (
                "私は六時に手紙を書きます。",
                &["六時", "六時に"][..],
                "我在六點整寫信。",
            ),
        ] {
            for term in terms {
                check_clock_term(source, term, "六點整", expected);
            }
        }
    }

    #[test]
    fn event_boundary_clock_points_keep_the_native_format() {
        for term in ["午後二時半", "午後二時半に"] {
            check_clock_term(
                "会議は午後二時半に始まります。",
                term,
                "下午兩點半",
                "會議下午兩點半開始。",
            );
        }
        for term in ["六時", "六時に"] {
            check_clock_term(
                "会議は六時に終わります。",
                term,
                "六點整",
                "會議六點整結束。",
            );
        }
    }

    #[test]
    fn clock_point_retains_the_callers_preposition() {
        check_clock_term(
            "私は六時に手紙を書きます。",
            "六時に",
            "在六點整",
            "我在六點整寫信。",
        );
    }

    #[test]
    fn clock_boundaries_retain_the_callers_existing_markers() {
        for (source, term, replacement, expected) in [
            (
                "私は六時までに手紙を書きます。",
                "六時までに",
                "最晚在六點整",
                "我最晚在六點整寫完信。",
            ),
            (
                "私は六時までに手紙を書きます。",
                "六時までに",
                "在六點整",
                "我最晚在六點整寫完信。",
            ),
            (
                "私は六時まで日本語を勉強します。",
                "六時まで",
                "到六點整",
                "我學習日本語到六點整。",
            ),
        ] {
            check_clock_term(source, term, replacement, expected);
        }
    }

    #[test]
    fn a_selected_clock_value_keeps_its_existing_rendering() {
        check_clock_term(
            "私は会議の時間を六時にします。",
            "六時に",
            "六點整",
            "我六點整會議的時間。",
        );
    }
}
