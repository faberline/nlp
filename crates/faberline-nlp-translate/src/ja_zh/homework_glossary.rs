//! Preserve the original object relation when a glossary covers 宿題 or 宿題を.

use super::{
    Atom, ClassroomRole, Document, GlossaryKind, LOCKED_OBJECT_ATOM, LockOrigin, LockedSpan, Span,
    SpanLockTable, Token, Upos, build_sentence_atoms, classroom_role, dasu_case_link,
    ordinary_quote, predicate_glossary,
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

/// Render a complete ordinary classroom quote with one protected homework object.
/// Keep the caller's whole lock for reporting; only the native atoms prove its case.
pub(super) fn render_ordinary_quote<'source>(
    sentence: usize,
    chars: &[char],
    span: Span,
    locks: &SpanLockTable,
    unhinted_source: &dyn Fn() -> Option<&'source Document>,
) -> Option<String> {
    let [lock] = locks.locks.as_slice() else {
        return None;
    };
    let text = chars.get(span.start_char..span.end_char)?;
    if !text.contains(&'「')
        || !covers_homework(lock, chars, true)
        || chars.get(lock.source_span.start_char..lock.source_span.end_char)? != ['宿', '題', 'を']
    {
        return None;
    }
    // Built-in analysis supplies the original object and quote punctuation.
    // A glossary hint can merge the object and its particle into a verb.
    let doc = unhinted_source()?;
    let first = doc
        .tokens
        .partition_point(|token| token.sentence < sentence);
    let end = doc
        .tokens
        .partition_point(|token| token.sentence <= sentence);
    let tokens = doc.tokens[first..end].iter().collect::<Vec<_>>();
    let atoms = build_sentence_atoms(sentence, chars, doc, &tokens, &SpanLockTable::default());
    if atoms.first()?.span.start_char != span.start_char
        || atoms.last()?.span.end_char != span.end_char
        || atoms.iter().any(|a| a.is_locked)
        || atoms
            .windows(2)
            .any(|p| p[0].span.end_char != p[1].span.start_char)
    {
        return None;
    }
    let open = atoms.iter().position(|a| a.surface == "「")?;
    let close = atoms.iter().position(|a| a.surface == "」")?;
    let [opening, inner @ .., closing] = atoms.get(open..=close)? else {
        return None;
    };
    let before = &atoms[..open];
    let after = &atoms[close + 1..];
    let (clause, inner_period) = match inner.split_last()? {
        (period, clause) if period.surface == "。" => (clause, Some(period)),
        _ => (inner, None),
    };
    let [actor, topic, recipient, ni, homework, wo, action, polite] = clause else {
        return None;
    };
    let owner = action.doc_tok_idx?;
    let quote_links = |head| {
        [opening, closing].iter().all(|atom| {
            atom.upos == Some(Upos::Punct) && atom.deprel == "punct" && atom.head == Some(head)
        })
    };
    if !classroom_argument(actor, topic, owner, "nsubj", "は")
        || !classroom_argument(recipient, ni, owner, "obl", "に")
        || !classroom_argument(homework, wo, owner, "obj", "を")
        || homework.surface != "宿題"
        || homework.upos != Some(Upos::Noun)
        || homework.span.start_char != lock.source_span.start_char
        || wo.span.end_char != lock.source_span.end_char
        || action.lemma.as_deref() != Some("出す")
        || action.upos != Some(Upos::Verb)
        || polite.surface != "ます"
        || polite.upos != Some(Upos::Aux)
        || polite.deprel != "aux"
        || polite.head != Some(owner)
    {
        return None;
    }
    let term = &lock.placeholder;
    if before.is_empty() && after.is_empty() {
        let period = inner_period?;
        if action.deprel != "root"
            || !quote_links(owner)
            || period.deprel != "punct"
            || period.head != Some(owner)
        {
            return None;
        }
        let student = classroom_text(actor, ClassroomRole::Student)?;
        let teacher = classroom_text(recipient, ClassroomRole::Teacher)?;
        return Some(format!("「{student}把{term}交給{teacher}。」"));
    }

    // The teacher reports the quote; the explicitly spoken 私 has its own
    // subject relation inside it. Correct the outer attachment only here.
    let [reporter, reporter_topic, audience, audience_ni] = before else {
        return None;
    };
    let [report @ .., period] = after else {
        return None;
    };
    let (remaining, tell) = ordinary_quote::polite_delivery_report(report)?;
    let tell_id = tell.doc_tok_idx?;
    let outer_owner = reporter.head?;
    if !remaining.is_empty()
        || inner_period.is_some()
        || tell.upos != Some(Upos::Verb)
        || tell.deprel != "root"
        || !quote_links(tell_id)
        || period.surface != "。"
        || period.deprel != "punct"
        || period.head != Some(tell_id)
        || action.deprel != "advcl"
        || action.head != Some(tell_id)
        || actor.upos != Some(Upos::Pron)
        || actor.surface != "私"
        || (outer_owner != owner && outer_owner != tell_id)
        || !classroom_argument(reporter, reporter_topic, outer_owner, "nsubj", "は")
        || !classroom_argument(audience, audience_ni, outer_owner, "obl", "に")
    {
        return None;
    }
    let teacher = classroom_text(reporter, ClassroomRole::Teacher)?;
    let listener = classroom_text(audience, ClassroomRole::Student)?;
    let student = classroom_text(recipient, ClassroomRole::Student)?;
    Some(format!(
        "{teacher}告訴{listener}：「我會布置{term}給{student}。」"
    ))
}

fn classroom_argument(
    noun: &Atom,
    case: &Atom,
    owner: usize,
    relation: &str,
    marker: &str,
) -> bool {
    noun.head == Some(owner)
        && noun.deprel == relation
        && case.surface == marker
        && dasu_case_link(noun, case)
}

fn classroom_text(atom: &Atom, expected: ClassroomRole) -> Option<&'static str> {
    let (role, name) = classroom_role(&[], atom)?;
    (role == expected).then_some(name)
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
    fn ordinary_homework_quotes_keep_the_roles_and_the_full_term_inside() {
        let submission = "「生徒は先生に宿題を出します。」";
        let submitted = "「學生把課後作業交給老師。」";
        for (source, kind, expected) in [
            (submission, GlossaryKind::Object, submitted),
            (submission, GlossaryKind::DomainTerm, submitted),
            (
                "先生は生徒に「私は生徒に宿題を出します」と伝えました。",
                GlossaryKind::Object,
                "老師告訴學生：「我會布置課後作業給學生。」",
            ),
        ] {
            let result = translate(source, "宿題を", kind);
            assert_eq!(result.target_text, expected, "{source}");
            let [hit] = result.glossary_hits.as_slice() else {
                panic!("expected one homework term in {source}");
            };
            assert_eq!(hit.kind, kind);
            for (text, span, term) in [
                (source, hit.source_span, "宿題を"),
                (&result.target_text, hit.target_span, "課後作業"),
            ] {
                let chars: Vec<_> = text.chars().collect();
                let open = chars.iter().position(|&ch| ch == '「').unwrap();
                let close = chars.iter().position(|&ch| ch == '」').unwrap();
                assert!(open < span.start_char && span.end_char <= close);
                assert_eq!(
                    chars[span.start_char..span.end_char]
                        .iter()
                        .collect::<String>(),
                    term
                );
                assert_eq!(text.matches(term).count(), 1);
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
