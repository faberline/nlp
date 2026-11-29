//! Keep the original case of a clock or weekday covered by a domain glossary.

use super::{
    Atom, CLOCK_ATOM, Document, GlossaryKind, LockedSpan, SpanLockTable, Token, Upos,
    clock_case_governor, deadline_weekday, has_temporal_deadline, is_event_boundary,
    letter_deadline, normalized_sentence_atoms, predicate_glossary, render_clock_surface,
    selects_time_value,
};

const VERIFIED_CLOCK: &str = "__ja_verified_glossary_clock";
const VERIFIED_WEEKDAY: &str = "__ja_verified_glossary_weekday";

#[derive(Clone, Copy, PartialEq, Eq)]
enum TimeKind {
    Clock,
    Weekday,
}

pub(super) fn is_verified_clock(atom: &Atom) -> bool {
    atom.lemma.as_deref() == Some(VERIFIED_CLOCK)
}

pub(super) fn is_verified_weekday(atom: &Atom) -> bool {
    atom.lemma.as_deref() == Some(VERIFIED_WEEKDAY)
}

pub(super) fn is_verified(atom: &Atom) -> bool {
    is_verified_clock(atom) || is_verified_weekday(atom)
}

pub(super) fn verified_lock<'a>(
    atoms: &[Atom],
    locks: Option<&'a SpanLockTable>,
) -> Option<&'a LockedSpan> {
    let locks = locks?;
    if locks.locks.is_empty() {
        return None;
    }
    let time = atoms.iter().find(|atom| is_verified(atom))?;
    locks
        .locks
        .iter()
        .find(|lock| lock.placeholder == time.surface)
}

struct TimeTerms<'a> {
    time: &'a LockedSpan,
    kind: TimeKind,
    letter: Option<&'a LockedSpan>,
}

fn time_terms<'a>(chars: &[char], locks: &'a SpanLockTable) -> Option<TimeTerms<'a>> {
    let is_letter = |lock| {
        matches!(
            letter_deadline::object_spelling(chars, lock),
            Some(['手', '紙'] | ['手', '紙', 'を'])
        )
    };
    let (lock, letter) = match locks.locks.as_slice() {
        [time] => (time, None),
        [object, time] if is_letter(object) => (time, Some(object)),
        [time, object] if is_letter(object) => (time, Some(object)),
        _ => return None,
    };
    if predicate_glossary::kind(lock) != Some(GlossaryKind::DomainTerm) {
        return None;
    }
    let raw: String = chars
        .get(lock.source_span.start_char..lock.source_span.end_char)?
        .iter()
        .collect();
    let time = raw
        .strip_suffix("までに")
        .or_else(|| raw.strip_suffix("まで"))
        .or_else(|| raw.strip_suffix('に'))
        .unwrap_or(&raw);
    let kind = if render_clock_surface(time).is_some_and(|(_, has_case)| !has_case) {
        TimeKind::Clock
    } else if deadline_weekday(time).is_some()
        && chars[lock.source_span.start_char + time.chars().count()..].starts_with(&['ま', 'で'])
    {
        TimeKind::Weekday
    } else {
        return None;
    };
    Some(TimeTerms {
        time: lock,
        kind,
        letter,
    })
}

pub(super) fn may_restore(chars: &[char], sentence: &[char], locks: &SpanLockTable) -> bool {
    !sentence
        .iter()
        .any(|c| matches!(c, '「' | '」' | '『' | '』' | '"' | '“' | '”'))
        && time_terms(chars, locks).is_some()
}

pub(super) fn render_atoms(
    sentence: usize,
    chars: &[char],
    doc: &Document,
    tokens: &[&Token],
    locks: &SpanLockTable,
) -> Option<Vec<Atom>> {
    let TimeTerms {
        time: lock,
        kind,
        letter,
    } = time_terms(chars, locks)?;
    // The unlocked view retains the time and its original particles, including fused 時に.
    let mut atoms =
        normalized_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    let (index, point, governor) = atoms.windows(2).enumerate().find_map(|(index, pair)| {
        let [time, case] = pair else { return None };
        let recognized = match kind {
            TimeKind::Clock => time.lemma.as_deref() == Some(CLOCK_ATOM),
            TimeKind::Weekday => {
                // A standalone weekday takes only its own case particles.
                // Leave modified and focused expressions on the native path.
                !time.is_locked
                    && time.deprel == "obl"
                    && deadline_weekday(&time.surface).is_some()
                    && time.doc_tok_idx.is_some_and(|weekday| {
                        case.head == Some(weekday)
                            && atoms.iter().filter(|a| a.head == Some(weekday)).all(|a| {
                                a.span == case.span
                                    || a.surface == "に" && a.span.start_char == case.span.end_char
                            })
                    })
            }
        };
        if !recognized
            || time.span.start_char != lock.source_span.start_char
            || time.span.end_char != case.span.start_char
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
                // A bare clock needs no repair unless the letter is also protected.
                has_temporal_deadline(&atoms[index..=index + 2], doc)
                    && (original_end == case.span.end_char
                        || original_end == ni.span.end_char
                        || (kind == TimeKind::Weekday || letter.is_some())
                            && original_end == time.span.end_char)
            }
            ("まで", _) if letter.is_none() => {
                original_end == time.span.end_char || original_end == case.span.end_char
            }
            ("に", _) if kind == TimeKind::Clock => {
                original_end == time.span.end_char || original_end == case.span.end_char
            }
            _ => false,
        };
        if !covered {
            return None;
        }
        let governor = clock_case_governor(time, case, doc)?;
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
        Some((index, point, governor))
    })?;
    if let Some(letter) = letter {
        letter_deadline::lock_timed_letter(&mut atoms, chars, doc, sentence, letter, governor)?;
    }
    let time = &mut atoms[index];
    time.lemma = Some(
        match kind {
            TimeKind::Clock => VERIFIED_CLOCK,
            TimeKind::Weekday => VERIFIED_WEEKDAY,
        }
        .to_owned(),
    );
    time.is_locked = true;
    time.surface.clone_from(&lock.placeholder);
    if point && !lock.replacement.starts_with('在') {
        time.surface.insert(0, '在');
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

    fn check_time_term(source: &str, term: &str, replacement: &str, expected: &str) {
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
                check_time_term(source, term, "六點整", expected);
            }
        }
    }

    #[test]
    fn weekday_term_keeps_continuation_and_deadline_distinct() {
        for term in ["日曜日", "日曜日まで"] {
            check_time_term(
                "私は日曜日まで日本語を勉強します。",
                term,
                "星期日",
                "我學習日本語到星期日。",
            );
        }
        for term in ["日曜日", "日曜日まで", "日曜日までに"] {
            check_time_term(
                "私は日曜日までに手紙を書きます。",
                term,
                "星期日",
                "我最晚在星期日寫完信。",
            );
        }
    }

    #[test]
    fn weekday_terms_leave_other_weekday_roles_on_the_native_path() {
        for (source, term, expected) in [
            (
                "私は日曜日に手紙を書きます。",
                "日曜日に",
                "我寫星期日的信。",
            ),
            (
                "私は次の日曜日まで日本語を勉強します。",
                "日曜日まで",
                "我學習次的星期日的日本語。",
            ),
            (
                "私は日曜日までしか日本語を勉強しません。",
                "日曜日まで",
                "我星期日只有不學習日本語。",
            ),
        ] {
            check_time_term(source, term, "星期日", expected);
        }
    }

    #[test]
    fn event_boundary_clock_points_keep_the_native_format() {
        for term in ["午後二時半", "午後二時半に"] {
            check_time_term(
                "会議は午後二時半に始まります。",
                term,
                "下午兩點半",
                "會議下午兩點半開始。",
            );
        }
        for term in ["六時", "六時に"] {
            check_time_term(
                "会議は六時に終わります。",
                term,
                "六點整",
                "會議六點整結束。",
            );
        }
    }

    #[test]
    fn clock_point_retains_the_callers_preposition() {
        check_time_term(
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
            check_time_term(source, term, replacement, expected);
        }
    }

    #[test]
    fn a_selected_clock_value_keeps_its_existing_rendering() {
        check_time_term(
            "私は会議の時間を六時にします。",
            "六時に",
            "六點整",
            "我六點整會議的時間。",
        );
    }
}
