//! Narrow source-linked handling for ordinary reported speech.

use super::*;

/// Render the manner of an explicitly literal copying action.
pub(super) fn copy_manner(atoms: &[Atom]) -> Option<String> {
    if atoms.iter().any(|a| a.is_locked) {
        return None;
    }
    let (manner, verb, past) = match atoms {
        [original, text, no, mama, verb, past]
            if original.surface == "原"
                && text.surface == "文"
                && original.head == text.doc_tok_idx
                && original.deprel == "compound"
                && no.surface == "の"
                && no.head == text.doc_tok_idx
                && mama.surface == "まま"
                && mama.head == text.doc_tok_idx =>
        {
            ("照原文", verb, past)
        }
        [mama, verb, past]
            if mama.surface == "そのまま"
                && mama.deprel == "advmod"
                && mama.head == verb.doc_tok_idx =>
        {
            ("原樣", verb, past)
        }
        _ => return None,
    };
    (verb.lemma.as_deref() == Some("書き写す")
        && past.surface == "た"
        && past.head == verb.doc_tok_idx
        && past.deprel == "aux")
        .then(|| format!("{manner}抄寫了"))
}

// A quoted written reading is source text, not a number to be translated.
pub(super) fn written_number_reading(
    chars: &[char],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
) -> Option<(String, Vec<ClauseAlignment>)> {
    let span = doc.segmentation.sentences.get(sentence)?.span;
    let source: String = chars.get(span.start_char..span.end_char)?.iter().collect();
    let after = source.strip_prefix("数字の")?;
    let (number, after) = after.split_once("の読みを")?;
    if number.chars().count() != 1 || !is_japanese_numeral(number) {
        return None;
    }
    let quote = after.strip_prefix("ひらがなで書くと")?;
    let (open, close) = match quote.chars().next()? {
        '「' => ('「', '」'),
        '『' => ('『', '』'),
        _ => return None,
    };
    let inner = quote
        .strip_prefix(open)?
        .strip_suffix("です。")?
        .strip_suffix(close)?;
    if inner.is_empty()
        || !inner
            .chars()
            .all(|c| matches!(c, '\u{3041}'..='\u{309f}' | 'ー'))
    {
        return None;
    }
    if prefix_touches_quote(chars, doc, 0, span.start_char) {
        return None;
    }
    // The raw source joins 数字の + NUM + の読み; this boundary supplies the
    // relationship the morphology incorrectly attaches to a script fragment.
    let n = span.start_char + "数字の".chars().count();
    let reading = n + number.chars().count() + "の".chars().count();
    let script = reading + "読みを".chars().count();
    let write = script + "ひらがなで".chars().count();
    let inner_span = Span {
        start_char: write + "書くと「".chars().count(),
        end_char: write + "書くと「".chars().count() + inner.chars().count(),
    };
    let token = |start: usize, end: usize| {
        let (index, tok) = doc.tokens.iter().enumerate().find(|(_, t)| {
            t.sentence == sentence
                && t.span
                    == Span {
                        start_char: start,
                        end_char: end,
                    }
        })?;
        let syn = doc
            .syntax
            .iter()
            .find(|s| s.token == index && s.sentence == sentence && s.span == tok.span)?;
        Some((index, tok, syn))
    };
    let (_, digit, _) = token(n, n + number.chars().count())?;
    let (word_i, word, word_syn) = token(reading, reading + 2)?;
    let (_, marker, marker_syn) = token(reading + 2, reading + 3)?;
    let (script_i, _, _) = token(script + 1, script + 2)?;
    let (_, by, by_syn) = token(script + 4, script + 5)?;
    let (verb_i, verb, verb_syn) = token(write, write + 2)?;
    let (_, to, to_syn) = token(write + 2, write + 3)?;
    if digit.upos != Some(Upos::Num)
        || word.lemma.as_deref() != Some("読む")
        || word_syn.deprel != "obj"
        || word_syn.head != Some(verb_i)
        || marker.upos != Some(Upos::Adp)
        || marker_syn.deprel != "case"
        || marker_syn.head != Some(word_i)
        || by.upos != Some(Upos::Adp)
        || by_syn.deprel != "case"
        || by_syn.head != Some(script_i)
        || verb.upos != Some(Upos::Verb)
        || verb_syn.deprel != "root"
        || verb_syn.head.is_some()
        || to.upos != Some(Upos::Adp)
        || to_syn.head != Some(verb_i)
    {
        return None;
    }
    let mut literal = inner.to_owned();
    for lock in &locks.locks {
        if lock.source_span.start_char >= span.end_char
            || lock.source_span.end_char <= span.start_char
        {
            continue;
        }
        if lock.origin != LockOrigin::QuotedSource || lock.source_span != inner_span {
            return None;
        }
        literal.clone_from(&lock.placeholder);
    }
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    if clauses.len() != 1 || clauses[0].1.span != span {
        return None;
    }
    let number_zh = translate_single_ja_term(number, None, Some(Upos::Num));
    if number_zh.is_empty() || number_zh.chars().any(is_kana) {
        return None;
    }
    let text = format!("數字{number_zh}的讀音用平假名寫是{open}{literal}{close}。");
    let align = ClauseAlignment {
        sentence,
        clause: clauses[0].0,
        source_span: span,
        target_span: Span {
            start_char: 0,
            end_char: text.chars().count(),
        },
    };
    Some((text, vec![align]))
}

// A sentence can be inside a quotation even when its delimiters are in other sentences.
// Opaque spans do not open or close quotations.
pub(super) fn sentence_touches_quote(chars: &[char], doc: &Document, sentence_idx: usize) -> bool {
    let Some(sentence) = doc.segmentation.sentences.get(sentence_idx) else {
        return true;
    };
    let Some(paragraph) = doc.segmentation.paragraphs.get(sentence.paragraph) else {
        return true;
    };
    let Some(current) = chars.get(sentence.span.start_char..sentence.span.end_char) else {
        return true;
    };
    if current
        .iter()
        .any(|c| matches!(c, '「' | '」' | '『' | '』' | '“' | '”' | '"'))
    {
        return true;
    }
    prefix_touches_quote(
        chars,
        doc,
        paragraph.span.start_char,
        sentence.span.start_char,
    )
}

pub(super) fn prefix_touches_quote(
    chars: &[char],
    doc: &Document,
    start: usize,
    end: usize,
) -> bool {
    let mut closers = Vec::new();
    !advance_quote_stack(chars, doc, start, end, &mut closers) || !closers.is_empty()
}

// Advance an existing matched-closer stack over one nonoverlapping source span.
// A malformed delimiter or invalid span is a conservative failure.
pub(super) fn advance_quote_stack(
    chars: &[char],
    doc: &Document,
    start: usize,
    end: usize,
    closers: &mut Vec<char>,
) -> bool {
    let Some(before) = chars.get(start..end) else {
        return false;
    };
    for (offset, ch) in before.iter().enumerate() {
        let index = start + offset;
        if doc
            .segmentation
            .opaque
            .iter()
            .any(|o| o.span.start_char <= index && index < o.span.end_char)
        {
            continue;
        }
        match ch {
            '「' => closers.push('」'),
            '『' => closers.push('』'),
            '“' => closers.push('”'),
            '"' if closers.last() == Some(&'"') => {
                closers.pop();
            }
            '"' => closers.push('"'),
            '」' | '』' | '”' if closers.pop() != Some(*ch) => return false,
            _ => {}
        }
    }
    true
}

/// Recognize a completed direct report ending in と…伝えました.
pub(super) fn polite_delivery_report(atoms: &[Atom]) -> Option<(&[Atom], &Atom)> {
    let [marker, args @ .., verb, polite, past] = atoms else {
        return None;
    };
    if marker.is_locked
        || marker.surface != "と"
        || verb.is_locked
        || verb.lemma.as_deref() != Some("伝える")
        || verb.doc_tok_idx.is_none()
        || marker.head != verb.doc_tok_idx
        || polite.surface != "まし"
        || past.surface != "た"
        || [polite, past]
            .iter()
            .any(|aux| aux.is_locked || aux.upos != Some(Upos::Aux) || aux.head != verb.doc_tok_idx)
    {
        return None;
    }
    Some((args, verb))
}

/// A standalone 特価です announces that a special price is available.
/// Preserve the caller's noun replacement, if present.
pub(super) fn retail_offer(
    atoms: &[Atom],
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<String> {
    let (copula, noun) = atoms.split_last()?;
    let (first, last) = (noun.first()?, noun.last()?);
    if copula.is_locked
        || copula.surface != "です"
        || last.span.end_char != copula.span.start_char
        || chars.get(first.span.start_char..last.span.end_char)? != ['特', '価']
    {
        return None;
    }
    if let [term] = noun
        && term.is_locked
        && locks.locks.iter().any(|lock| {
            lock.source_span == term.span
                && matches!(
                    lock.origin,
                    LockOrigin::Glossary {
                        kind: GlossaryKind::DomainTerm,
                        ..
                    }
                )
        })
    {
        return Some(format!("有{}", term.surface));
    }
    noun.iter()
        .all(|atom| !atom.is_locked && atom.upos == Some(Upos::Noun))
        .then(|| "有特價".to_owned())
}

/// Move a simple 「...」と言う report ahead of its quotation.
///
/// The quotation itself remains with the caller, which renders it with the
/// existing locks. Reject shapes with extra arguments or nested quotations.
pub(super) fn reported_speech(
    segments: &[Segment],
    doc: &Document,
    locks: &SpanLockTable,
) -> Option<(String, Span, usize)> {
    let quote_index = segments
        .iter()
        .take(3)
        .position(|segment| matches!(segment, Segment::Quote { .. }))?;
    let [
        Segment::Quote { inner_atoms, .. },
        Segment::Clause {
            atoms: report,
            span,
            ..
        },
        ..,
    ] = &segments[quote_index..]
    else {
        return None;
    };
    if inner_atoms.iter().any(is_quote_mark) {
        return None;
    }
    let (marker, rest) = report.split_first()?;
    if marker.is_locked || marker.surface != "と" {
        return None;
    }
    let verb_index = rest
        .iter()
        .position(|atom| !atom.is_locked && atom.lemma.as_deref() == Some("言う"))?;
    let (after, verb_and_tail) = rest.split_at(verb_index);
    let (verb, tail) = verb_and_tail.split_first()?;
    if verb.doc_tok_idx.is_none()
        || (!verb.surface.ends_with('た') && tail.last().is_none_or(|atom| atom.surface != "た"))
        || marker.head != verb.doc_tok_idx
        || tail.iter().any(|atom| {
            atom.is_locked || !matches!(atom.surface.as_str(), "ます" | "まし" | "た" | "だ")
        })
    {
        return None;
    }
    let mut roles = DirectQuoteRoles::default();
    for before in &segments[..quote_index] {
        let Segment::Clause {
            atoms,
            trailing_punct,
            ..
        } = before
        else {
            return None;
        };
        if !is_direct_quote_prefix_separator(trailing_punct.as_deref()) {
            return None;
        }
        read_direct_quote_roles(atoms, doc, locks, None, &mut roles)?;
    }
    read_direct_quote_roles(after, doc, locks, Some(verb), &mut roles)?;
    let speaker = roles.speaker?;
    let listener = roles.listener?;
    let time = roles.time.unwrap_or_default();
    let listener = if listener == "客" {
        "客人"
    } else {
        &listener
    };
    Some((
        format!("{speaker}{time}對{listener}說："),
        *span,
        quote_index,
    ))
}

/// Ask an addressee because the speaker wants to know a quoted term's meaning.
/// Translate the term normally. Keep the desire and the asking in their own clauses.
pub(super) fn question_about_quoted_term(
    segments: &[Segment],
    doc: &Document,
    sentence: usize,
    chars: &[char],
    locks: &SpanLockTable,
    clauses: &[(usize, Span)],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [
        Segment::Clause {
            atoms: topic,
            trailing_punct: None,
            ..
        },
        Segment::Quote {
            open_q,
            inner_atoms,
            close_q,
            ..
        },
        Segment::Clause {
            atoms: reason,
            trailing_punct: Some(comma),
            ..
        },
        Segment::Clause {
            atoms: question,
            trailing_punct: Some(period),
            ..
        },
    ] = segments
    else {
        return None;
    };
    if clauses.len() != 2
        || !matches!(comma.as_str(), "、" | "，")
        || period != "。"
        || inner_atoms.is_empty()
        || !inner_atoms.iter().all(|atom| {
            matches!(atom.upos, Some(Upos::Noun | Upos::Propn))
                && (!atom.is_locked
                    || locks.locks.iter().any(|lock| {
                        lock.source_span == atom.span
                            && matches!(lock.origin, LockOrigin::Glossary { .. })
                    }))
        })
    {
        return None;
    }
    let (topic_particle, asker) = topic.split_last()?;
    let [recipient @ .., dative, asked, polite, past] = question.as_slice() else {
        return None;
    };
    let [genitive, meaning, object, know, desire, connective] = reason.as_slice() else {
        return None;
    };
    if reason.iter().any(|atom| atom.is_locked)
        || [topic_particle, dative, asked, polite, past]
            .iter()
            .any(|atom| atom.is_locked)
        || topic_particle.surface != "は"
        || genitive.surface != "の"
        || meaning.surface != "意味"
        || object.surface != "を"
        || know.lemma.as_deref() != Some("知る")
        || meaning.head != know.doc_tok_idx
        || desire.surface != "たく"
        || connective.surface != "て"
        || know.head != desire.doc_tok_idx
        || connective.head != desire.doc_tok_idx
        || desire.head != asked.doc_tok_idx
        || asked.lemma.as_deref() != Some("質問する")
        || asked.deprel != "root"
        || asked.doc_tok_idx.is_none()
        || dative.surface != "に"
        || polite.surface != "まし"
        || past.surface != "た"
        || [polite, past]
            .iter()
            .any(|aux| aux.upos != Some(Upos::Aux) || aux.head != asked.doc_tok_idx)
        || !recipient.iter().any(|atom| {
            atom.head == asked.doc_tok_idx
                && matches!(atom.deprel.split(':').next(), Some("iobj" | "obl"))
        })
    {
        return None;
    }

    let asker = render_direct_quote_person(asker, doc, locks)?;
    let recipient = render_direct_quote_person(recipient, doc, locks)?;
    let asker = if asker == "客" { "客人" } else { &asker };
    let recipient = if recipient == "客" {
        "客人"
    } else {
        &recipient
    };
    let (term, _) = translate_clause_atoms(
        inner_atoms,
        doc,
        sentence,
        None,
        false,
        &ClauseDiscourseCtx {
            source_chars: chars,
            source_locks: Some(locks),
            inside_quote: true,
            ..Default::default()
        },
        TargetVariant::ZhHant,
    );
    let reason = format!("{asker}想知道{open_q}{term}{close_q}的意思，");
    let reason_end = reason.chars().count();
    let translated = format!("{reason}便向{recipient}詢問。");
    let translated_end = translated.chars().count();
    let alignments = clauses
        .iter()
        .zip([0..reason_end, reason_end..translated_end])
        .map(|((clause, source_span), range)| ClauseAlignment {
            clause: *clause,
            sentence,
            source_span: *source_span,
            target_span: Span {
                start_char: range.start,
                end_char: range.end,
            },
        })
        .collect();
    Some((translated, alignments))
}

/// Reading a quoted sentence to understand its meaning uses the normal quoted
/// clause translation. Move the reading verb ahead of its quoted object.
pub(super) fn reading_for_meaning(
    segments: &[Segment],
    doc: &Document,
    sentence: usize,
    chars: &[char],
    locks: &SpanLockTable,
    clauses: &[(usize, Span)],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [
        Segment::Clause { atoms: topic, .. },
        Segment::Quote {
            open_q,
            inner_atoms,
            close_q,
            span: quote,
        },
        Segment::Clause {
            atoms: reading,
            trailing_punct: Some(comma),
            ..
        },
        Segment::Clause {
            atoms: result,
            trailing_punct,
            ..
        },
    ] = segments
    else {
        return None;
    };
    let [first, second] = clauses else {
        return None;
    };
    if !matches!(comma.as_str(), "、" | "，")
        || inner_atoms.iter().any(is_quote_mark)
        || locks.locks.iter().any(|lock| {
            lock.origin == LockOrigin::QuotedSource
                || (lock.source_span.start_char >= quote.end_char)
        })
    {
        return None;
    }

    let (topic_particle, actor) = topic.split_last()?;
    if topic_particle.is_locked || topic_particle.surface != "は" {
        return None;
    }
    let person = render_direct_quote_person(actor, doc, locks)?;
    let [label, text, object, verb, conjunctive] = reading.as_slice() else {
        return None;
    };
    if reading.iter().any(|atom| atom.is_locked)
        || label.surface != "という"
        || !matches!(text.surface.as_str(), "文" | "文章" | "一文")
        || object.surface != "を"
        || object.head != text.doc_tok_idx
        || text.head != verb.doc_tok_idx
        || verb.lemma.as_deref() != Some("読む")
        || conjunctive.head != verb.doc_tok_idx
        || !matches!(conjunctive.surface.as_str(), "て" | "で")
    {
        return None;
    }
    let [meaning, subject, understood, polite, past] = result.as_slice() else {
        return None;
    };
    if result.iter().any(|atom| atom.is_locked)
        || meaning.surface != "意味"
        || subject.surface != "が"
        || understood.lemma.as_deref() != Some("分かる")
        || meaning.head != understood.doc_tok_idx
        || verb.head != understood.doc_tok_idx
        || polite.surface != "まし"
        || past.surface != "た"
    {
        return None;
    }

    let quoted = match split_atoms_into_segments(inner_atoms, doc, *quote).as_slice() {
        [
            Segment::Clause {
                atoms,
                trailing_punct,
                ..
            },
        ] => {
            let (mut text, _) = translate_clause_atoms(
                atoms,
                doc,
                sentence,
                None,
                false,
                &ClauseDiscourseCtx {
                    source_chars: chars,
                    source_locks: Some(locks),
                    inside_quote: true,
                    ..Default::default()
                },
                TargetVariant::ZhHant,
            );
            if future_confirmation(atoms) {
                text.insert(0, '會');
            }
            if let Some(punct) = trailing_punct {
                text.push_str(&localize_punct(punct));
            }
            text
        }
        _ => return None,
    };
    let mut translated = format!("{person}讀了{open_q}{quoted}{close_q}這句話，");
    let result_start = translated.chars().count();
    translated.push_str("明白了它的意思");
    if let Some(punct) = trailing_punct {
        translated.push_str(&localize_punct(punct));
    }
    let result_end = translated.chars().count();
    let alignments = [
        (
            first,
            Span {
                start_char: 0,
                end_char: result_start,
            },
        ),
        (
            second,
            Span {
                start_char: result_start,
                end_char: result_end,
            },
        ),
    ]
    .iter()
    .map(|((clause, source_span), target_span)| ClauseAlignment {
        clause: *clause,
        sentence,
        source_span: *source_span,
        target_span: *target_span,
    })
    .collect();
    Some((translated, alignments))
}

/// A complete short confirmation announcement in polite nonpast expresses
/// a commitment to check. Leave longer or modified quoted clauses alone.
pub(super) fn future_confirmation(atoms: &[Atom]) -> bool {
    let [object, case, verb, polite] = core_non_punct(atoms) else {
        return false;
    };
    (matches!(object.upos, Some(Upos::Noun | Upos::Propn)) || object.is_locked)
        && !case.is_locked
        && case.surface == "を"
        && !verb.is_locked
        && verb.lemma.as_deref() == Some("確認する")
        && !polite.is_locked
        && polite.surface == "ます"
}

#[cfg(test)]
mod written_number_tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn preserves_quoted_written_reading() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let out = analyze_and_translate(
            "数字の三の読みをひらがなで書くと「さん」です。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(out.target_text, "數字三的讀音用平假名寫是「さん」。");
        assert!(out.unknown.is_empty());
        assert_eq!(out.clause_alignments.len(), 1);
        let mut literal_quotes = options.clone();
        literal_quotes.localize_quotes = false;
        let out = analyze_and_translate(
            "数字の三の読みをひらがなで書くと「さん」です。",
            &literal_quotes,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(out.target_text, "數字三的讀音用平假名寫是「さん」。");
        let out = analyze_and_translate(
            "参加者は三人です。三人とも電話に出ました。",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(out.target_text, "參加者有三人。三個人都接了電話。");
    }
}

#[cfg(test)]
mod attribution_tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    fn translate(source: &str, glossary: &TranslationGlossary) -> crate::TranslatedDocument {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        analyze_and_translate(source, &options, glossary, None, Backend::Onnx).unwrap()
    }

    #[test]
    fn quoted_plan_and_unconfirmed_status_keep_their_speakers() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "佐藤は田中に「中村が来週、資料を公開する予定だ」と伝えた。ただ、その予定が正式に決まったかどうかはまだ明らかではない。",
                "佐藤告訴田中：「中村預計下週公開資料。」不過，這項安排是否已正式定案，目前還不清楚。",
            ),
            (
                "田中は佐藤に「中村が来週、資料を公開する予定だ」と伝えた。ただ、その予定が正式に決まったかどうかはまだ明らかではない。",
                "田中告訴佐藤：「中村預計下週公開資料。」不過，這項安排是否已正式定案，目前還不清楚。",
            ),
            (
                "佐藤は田中に「中村が来週、資料を公開する予定だ。ただ、その予定が正式に決まったかどうかはまだ明らかではない」と伝えた。",
                "佐藤告訴田中：「中村預計下週公開資料。不過，這項安排是否已正式定案，目前還不清楚。」",
            ),
        ] {
            assert_eq!(
                translate(source, &glossary).target_text,
                expected,
                "{source}"
            );
        }
        assert_eq!(
            translate(
                "鈴木は山田に「山田が来月、結果を発表する予定だ」と伝えた。ただ、その予定が正式に決まったかどうかはまだ明らかではない。",
                &glossary,
            )
            .target_text,
            "鈴木告訴山田：「山田預計下個月發表結果。」不過，這項安排是否已正式定案，目前還不清楚。"
        );
    }

    #[test]
    fn real_questions_and_glossary_keep_their_scope() {
        let glossary = TranslationGlossary::new();
        let question = translate("その予定は正式に決まりましたか？", &glossary);
        assert!(
            question.target_text.contains('嗎') || question.target_text.contains('？'),
            "{}",
            question.target_text
        );
        assert!(!question.target_text.contains("不清楚"));
        let quoted_question = translate(
            "佐藤は田中に「中村が来週、資料を公開する予定ですか？」と尋ねた。",
            &glossary,
        );
        assert!(
            quoted_question.target_text.contains('嗎')
                || quoted_question.target_text.contains('？'),
            "{}",
            quoted_question.target_text
        );
        assert!(!quoted_question.target_text.contains("不清楚"));

        let mut locked = TranslationGlossary::new();
        for (source, target) in [("中村", "中村代表"), ("資料", "檔案")] {
            locked.domain_terms.push(GlossaryEntry {
                canonical: source.to_owned(),
                surfaces: vec![source.to_owned()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
                ..GlossaryEntry::default()
            });
        }
        let result = translate(
            "佐藤は田中に「中村が来週、資料を公開する予定だ」と伝えた。ただ、その予定が正式に決まったかどうかはまだ明らかではない。",
            &locked,
        );
        assert_eq!(result.glossary_hits.len(), 2);
        assert_eq!(
            result.target_text,
            "佐藤告訴田中：「中村代表預計下週公開檔案。」不過，這項安排是否已正式定案，目前還不清楚。"
        );
    }

    #[test]
    fn outer_judgments_preserve_their_proposition() {
        let glossary = TranslationGlossary::new();
        for (ending, expected) in [
            ("とは言えない", "還不能說這項安排是否已正式定案仍不清楚"),
            ("とは限らない", "這項安排是否已正式定案，未必仍不清楚"),
            ("と言える", "可以說這項安排是否已正式定案仍不清楚"),
        ] {
            let source = format!(
                "佐藤は田中に「中村が来週、資料を公開する予定だ」と伝えた。ただ、その予定が正式に決まったかどうかはまだ明らかではない{ending}。"
            );
            let text = translate(&source, &glossary).target_text;
            assert!(
                text.starts_with("佐藤告訴田中：「中村預計下週公開資料。」不過，"),
                "{text}"
            );
            assert!(text.ends_with(&format!("{expected}。")), "{source}: {text}");
        }
        assert_eq!(
            translate(
                "佐藤は田中に「中村が来週、資料を公開する予定だ。ただ、その予定が正式に決まったかどうかはまだ明らかではないとは限らない」と伝えた。",
                &glossary,
            )
            .target_text,
            "佐藤告訴田中：「中村預計下週公開資料。不過，這項安排是否已正式定案，未必仍不清楚。」"
        );
    }

    #[test]
    fn explicit_copy_keeps_the_quoted_plan_in_japanese() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "「中村が来週、資料を公開する予定だ」と原文のまま書き写した。",
                "「中村が来週、資料を公開する予定だ」照原文抄寫了。",
            ),
            (
                "「中村が来週、資料を公開する予定だ」とそのまま書き写した。",
                "「中村が来週、資料を公開する予定だ」原樣抄寫了。",
            ),
        ] {
            let text = translate(source, &glossary).target_text;
            assert_eq!(text, expected, "{source}");
        }
    }
}
