//! Preserve the person or time restricted by a telephone-answering clause.
use super::{Atom, ordinary_quote};
use crate::{lock::SpanLockTable, schema::ClauseAlignment};
use faberline_nlp::{
    Span,
    doc::{Document, Upos},
};

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax || !doc.options.enrich_morphology {
        return None;
    }
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if atoms.first()?.span.start_char != span.start_char
        || atoms.last()?.span.end_char != span.end_char
        || atoms
            .windows(2)
            .any(|p| p[0].span.end_char != p[1].span.start_char)
        || atoms.iter().any(|a| {
            a.is_locked
                || a.doc_tok_idx
                    .and_then(|i| doc.tokens.get(i))
                    .is_none_or(|t| t.span != a.span || t.sentence != sentence)
        })
    {
        return None;
    }
    // Recognize only positive, nonpast potential 出られる, and only 電話に出る.
    let atom_count = atoms.len();
    if atom_count < 10 {
        return None;
    }
    let (phone_index, phone_particle_index, verb_index, potential_index, end_index) = (
        atom_count - 5,
        atom_count - 4,
        atom_count - 3,
        atom_count - 2,
        atom_count - 1,
    );
    let is_linked = |i: usize, rel: &str, head: usize| {
        atoms[i].deprel == rel
            && atoms[head].doc_tok_idx.is_some()
            && atoms[i].head == atoms[head].doc_tok_idx
    };
    if atoms[phone_index].surface != "電話"
        || atoms[phone_particle_index].surface != "に"
        || atoms[verb_index].surface != "出"
        || atoms[verb_index].lemma.as_deref() != Some("出る")
        || atoms[verb_index].upos != Some(Upos::Verb)
        || atoms[verb_index].deprel != "root"
        || atoms[verb_index].head.is_some()
        || atoms[potential_index].surface != "られる"
        || atoms[end_index].surface != "。"
        || !is_linked(phone_index, "obl", verb_index)
        || !is_linked(phone_particle_index, "case", phone_index)
        || !is_linked(potential_index, "aux", verb_index)
        || !is_linked(end_index, "punct", verb_index)
    {
        return None;
    }
    let comma_index = atoms.iter().position(|a| a.surface == "、")?;
    if !is_linked(comma_index, "punct", verb_index) {
        return None;
    }
    // Skip document-wide quote checks for sentences outside this phone construction.
    if locks.locks.iter().any(|lock| lock.source_span.start_char < span.end_char && span.start_char < lock.source_span.end_char)
        || doc.segmentation.opaque.iter().any(|o| o.span.start_char < span.end_char && span.start_char < o.span.end_char)
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
        // The sentence helper starts at the paragraph boundary. A quote may
        // also begin in an earlier paragraph, so check its entire prefix.
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, span.start_char)
    {
        return None;
    }
    // Time values are deliberately bounded to known temporal nouns.
    let render_time = |i: usize| -> Option<&'static str> {
        match atoms.get(i)?.surface.as_str() {
            "昼休み" => Some("午休時"),
            "午後" => Some("下午"),
            "午前" => Some("上午"),
            "朝" => Some("早上"),
            "夕方" => Some("傍晚"),
            _ => None,
        }
    };
    // Resolve only source-linked person nouns, with an optional reception modifier.
    let render_person = |start: usize, stop: usize, action: usize| -> Option<String> {
        let (head, word, prefix) = match &atoms.get(start..stop)? {
            [a] if a.surface == "職員" => (start, "職員", ""),
            [a] if a.surface == "店員" => (start, "店員", ""),
            [a] if a.surface == "先生" => (start, "老師", ""),
            [a, b]
                if a.surface == "担当"
                    && b.surface == "者"
                    && is_linked(start, "compound", start + 1) =>
            {
                (start + 1, "承辦人", "")
            }
            [a, b, c]
                if a.surface == "受付"
                    && b.surface == "の"
                    && c.surface == "職員"
                    && is_linked(start, "nmod", start + 2)
                    && is_linked(start + 1, "case", start) =>
            {
                (start + 2, "職員", "櫃台")
            }
            [a, b, c, d]
                if a.surface == "受付"
                    && b.surface == "の"
                    && c.surface == "担当"
                    && d.surface == "者"
                    && is_linked(start, "nmod", start + 3)
                    && is_linked(start + 1, "case", start)
                    && is_linked(start + 2, "compound", start + 3) =>
            {
                (start + 3, "承辦人", "櫃台")
            }
            _ => return None,
        };
        is_linked(head, "nsubj", action).then(|| format!("{prefix}{word}"))
    };
    let (text, target_split) =
        if comma_index == 3 && atoms[1].surface == "に" && atoms[2].surface == "は" {
            // 昼休み + に + は, subject + だけ + が, telephone + に + potential.
            if phone_index < comma_index + 4
                || atoms[phone_index - 2].surface != "だけ"
                || atoms[phone_index - 1].surface != "が"
                || !is_linked(0, "nsubj", verb_index)
                || !is_linked(1, "case", 0)
                || !is_linked(2, "case", 0)
                || !is_linked(phone_index - 2, "discourse", phone_index - 3)
                || !is_linked(phone_index - 1, "case", phone_index - 3)
            {
                return None;
            }
            let time_text = render_time(0)?;
            let person_text = render_person(comma_index + 1, phone_index - 2, verb_index)?;
            let prefix = format!("{time_text}，");
            let target_split = prefix.chars().count();
            (format!("{prefix}只有{person_text}能接電話。"), target_split)
        } else {
            // subject + は, time + に + 限って, telephone + に + potential.
            if comma_index < 2
                || phone_index != comma_index + 5
                || atoms[comma_index - 1].surface != "は"
                || atoms[comma_index + 2].surface != "に"
                || atoms[comma_index + 3].surface != "限っ"
                || atoms[comma_index + 3].lemma.as_deref() != Some("限る")
                || atoms[comma_index + 4].surface != "て"
                || !is_linked(comma_index - 1, "case", comma_index - 2)
                || !is_linked(comma_index + 1, "obl", comma_index + 3)
                || !is_linked(comma_index + 2, "case", comma_index + 1)
                || !is_linked(comma_index + 3, "advcl", verb_index)
                || !is_linked(comma_index + 4, "mark", comma_index + 3)
            {
                return None;
            }
            // The adopted parser attaches the sole person topic to 限る.
            // Do not broaden to the phone predicate until that parse is verified.
            let person_text = render_person(0, comma_index - 1, comma_index + 3)?;
            let time_text = render_time(comma_index + 1)?;
            let target_split = person_text.chars().count();
            (
                format!("{person_text}只有在{time_text}才能接電話。"),
                target_split,
            )
        };
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    let [(first_id, first), (second_id, second)] = clauses.as_slice() else {
        return None;
    };
    let comma_index = &atoms[comma_index];
    if first.span.start_char != span.start_char
        || first.span.end_char != comma_index.span.start_char
        || second.span.start_char != comma_index.span.end_char
        || second.span.end_char != span.end_char
    {
        return None;
    }
    let total = text.chars().count();
    Some((
        text,
        vec![
            ClauseAlignment {
                clause: *first_id,
                sentence,
                source_span: first.span,
                target_span: Span {
                    start_char: 0,
                    end_char: target_split,
                },
            },
            ClauseAlignment {
                clause: *second_id,
                sentence,
                source_span: second.span,
                target_span: Span {
                    start_char: target_split,
                    end_char: total,
                },
            },
        ],
    ))
}

#[cfg(test)]
mod tests {
    use super::super::{GlossaryKind, LockOrigin, normalized_sentence_atoms};
    use super::render;
    use crate::{lock::SpanLockTable, schema::TargetVariant};
    use faberline_nlp::{
        Span,
        doc::{Options, analyze_document_all_layers},
    };
    fn translate(text: &str, target: TargetVariant) -> String {
        crate::analyze_and_translate(
            text,
            &crate::TranslateOptions::new(target),
            &crate::TranslationGlossary::new(),
            None,
            faberline_nlp::doc::model::Backend::Onnx,
        )
        .unwrap()
        .target_text
    }
    #[test]
    fn focus_and_existing_controls() {
        assert_eq!(
            translate(
                "昼休みには、受付の担当者だけが電話に出られる。",
                TargetVariant::ZhHant
            ),
            "午休時，只有櫃台承辦人能接電話。"
        );
        assert_eq!(
            translate(
                "受付の担当者は、昼休みに限って電話に出られる。",
                TargetVariant::ZhHant
            ),
            "櫃台承辦人只有在午休時才能接電話。"
        );
        for (source, expected) in [
            (
                "昼休みには、受付の職員だけが会議に出られる。",
                "給昼休み，櫃檯的職員只被會議出去。",
            ),
            (
                "昼休みには、受付の職員だけが電話に出られました。",
                "給昼休み，櫃檯的職員只被電話出去了。",
            ),
            (
                "昼休みには、受付の職員だけが電話に出られない。",
                "給昼休み，櫃檯的職員只被電話不出去。",
            ),
            (
                "昼休みには、受付の職員だけが電話に出られます。",
                "給昼休み，櫃檯的職員只被電話出去。",
            ),
            (
                "昼休みには、受付の職員だけが電話に出られる。",
                "午休時，只有櫃台職員能接電話。",
            ),
            (
                "午後には、受付の担当者だけが電話に出られる。",
                "下午，只有櫃台承辦人能接電話。",
            ),
            (
                "午前には、店員だけが電話に出られる。",
                "上午，只有店員能接電話。",
            ),
            (
                "受付の職員は、午後に限って電話に出られる。",
                "櫃台職員只有在下午才能接電話。",
            ),
            (
                "先生は、朝に限って電話に出られる。",
                "老師只有在早上才能接電話。",
            ),
        ] {
            assert_eq!(
                translate(source, TargetVariant::ZhHant),
                expected,
                "{source}"
            );
        }
        assert_eq!(
            translate(
                "昼休みには、受付の担当者だけが電話に出られる。",
                TargetVariant::ZhHans
            ),
            "给昼休み，受付的担当者只被电话出去。"
        );
        assert_eq!(
            translate(
                "受付の担当者は、昼休みに限って電話に出られる。",
                TargetVariant::ZhHans
            ),
            "受付的担当者，给昼休み限于，被电话出去。"
        );
        for (source, expected) in [
            (
                "昼休みには、受付の担当者だけが電話に出られない。",
                "給昼休み，櫃檯的擔當者只被電話不出去。",
            ),
            (
                "受付の担当者は、昼休みに限って電話に出られた。",
                "櫃檯的擔當者，給昼休み限於，被電話出去了。",
            ),
            (
                "「昼休みには、受付の担当者だけが電話に出られる。」",
                "「給昼休み，櫃檯的擔當者只被電話出去。」",
            ),
            (
                "参加者は三人です。三人とも店長に電話しました。",
                "參加者有三人。三個人都打電話給店長。",
            ),
        ] {
            assert_eq!(
                translate(source, TargetVariant::ZhHant),
                expected,
                "{source}"
            );
        }
    }
    #[test]
    fn only_locks_in_the_sentence_block_rendering() {
        let sentence_text = "昼休みには、受付の担当者だけが電話に出られる。";
        let text = format!("猫。{sentence_text}");
        let chars: Vec<char> = text.chars().collect();
        let doc = analyze_document_all_layers(
            &text,
            &Options {
                cpu_syntax: true,
                enrich_morphology: true,
                ..Options::default()
            },
        );
        let origin = LockOrigin::Glossary {
            canonical: "猫".into(),
            kind: GlossaryKind::DomainTerm,
        };
        let outside = SpanLockTable::build(vec![(
            1,
            Span {
                start_char: 0,
                end_char: 1,
            },
            "貓".into(),
            origin.clone(),
            true,
        )]);
        let tokens: Vec<_> = doc.tokens.iter().filter(|t| t.sentence == 1).collect();
        let atoms = normalized_sentence_atoms(1, &chars, &doc, &tokens, &outside);
        assert_eq!(
            render(&atoms, &doc, 1, &outside, &chars).unwrap().0,
            "午休時，只有櫃台承辦人能接電話。"
        );
        let span = doc.segmentation.sentences[1].span;
        let inside = SpanLockTable::build(vec![(
            1,
            Span {
                start_char: span.start_char,
                end_char: span.start_char + 3,
            },
            "午休".into(),
            origin,
            true,
        )]);
        let locked_atoms = normalized_sentence_atoms(1, &chars, &doc, &tokens, &inside);
        assert!(render(&locked_atoms, &doc, 1, &inside, &chars).is_none());
    }
    #[test]
    fn quote_starting_in_previous_paragraph_is_not_rendered() {
        let text = "「猫。\n昼休みには、受付の担当者だけが電話に出られる。\n猫。」";
        let chars: Vec<char> = text.chars().collect();
        let doc = analyze_document_all_layers(
            text,
            &Options {
                cpu_syntax: true,
                enrich_morphology: true,
                ..Options::default()
            },
        );
        let index = doc
            .segmentation
            .sentences
            .iter()
            .position(|s| {
                chars[s.span.start_char..s.span.end_char]
                    .iter()
                    .collect::<String>()
                    .starts_with("昼休み")
            })
            .unwrap();
        let tokens: Vec<_> = doc.tokens.iter().filter(|t| t.sentence == index).collect();
        let locks = SpanLockTable::new();
        let atoms = normalized_sentence_atoms(index, &chars, &doc, &tokens, &locks);
        assert!(render(&atoms, &doc, index, &locks, &chars).is_none());
    }
}
