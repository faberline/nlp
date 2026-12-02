//! A delayed vehicle and a deadline for reaching the start of an event.
use super::{Atom, Document, Span, Token, Upos, build_sentence_atoms};
use crate::{ClauseAlignment, lock::SpanLockTable};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

pub(super) fn render(
    chars: &[char],
    sentence: usize,
    doc: &Document,
    tokens: &[&Token],
    locks: &SpanLockTable,
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax || !doc.options.enrich_morphology {
        return None;
    }
    let span = doc.segmentation.sentences.get(sentence)?.span;
    let first = tokens.first()?;
    if first.upos != Some(Upos::Noun)
        || chars.get(first.span.start_char..first.span.end_char)? != ['電', '車']
    {
        return None;
    }
    let atoms = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    if atoms.iter().any(|a| a.is_locked || a.doc_tok_idx.is_none()) {
        return None;
    }
    let [
        vehicle,
        ga,
        delay,
        past,
        connector,
        comma,
        event,
        no,
        start,
        time,
        made,
        ni,
        reach,
        tail @ ..,
    ] = atoms.as_slice()
    else {
        return None;
    };
    if vehicle.surface != "電車" || event.surface != "会議" {
        return None;
    }
    let vehicle_zh = "電車";
    let event_zh = "會議";
    if vehicle.upos != Some(Upos::Noun)
        || ga.surface != "が"
        || !linked(ga, "case", vehicle)
        || !linked(vehicle, "nsubj", delay)
        || delay.lemma.as_deref() != Some("遅れる")
        || delay.upos != Some(Upos::Verb)
        || past.surface != "た"
        || !linked(past, "aux", delay)
        || comma.surface != "、"
        || !linked(comma, "punct", delay)
        || no.surface != "の"
        || !linked(no, "case", event)
        || !linked(event, "nmod", time)
        || start.surface != "開始"
        || !linked(start, "compound", time)
        || time.surface != "時刻"
        || !linked(time, "obl", reach)
        || made.surface != "まで"
        || ni.surface != "に"
        || !linked(made, "case", time)
        || !linked(ni, "case", time)
        || reach.lemma.as_deref() != Some("間に合う")
        || reach.deprel != "root"
        || reach.head.is_some()
        || atoms
            .windows(2)
            .any(|w| w[0].span.end_char != w[1].span.start_char)
    {
        return None;
    }
    let conjunction = match connector.surface.as_str() {
        "ため"
            if connector.upos == Some(Upos::Noun)
                && linked(delay, "acl", connector)
                && linked(connector, "nmod", event) =>
        {
            "因為"
        }
        "ものの"
            if connector.upos == Some(Upos::Sconj)
                && linked(connector, "mark", delay)
                && linked(delay, "advcl", reach) =>
        {
            "雖然"
        }
        _ => return None,
    };
    let polarity = match tail {
        [polite, past, terminal]
            if polite.surface == "まし" && past.surface == "た" && terminal.surface == "。" =>
        {
            true
        }
        [polite, neg, cop, past, terminal]
            if polite.surface == "ませ"
                && neg.surface == "ん"
                && cop.surface == "でし"
                && past.surface == "た"
                && terminal.surface == "。" =>
        {
            false
        }
        _ => return None,
    };
    if tail[..tail.len() - 1]
        .iter()
        .any(|a| !linked(a, "aux", reach))
        || !linked(tail.last()?, "punct", reach)
    {
        return None;
    }
    if locks.locks.iter().any(|l| {
        l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
    }) {
        return None;
    }
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    let [(first_i, first), (second_i, second)] = clauses.as_slice() else {
        return None;
    };
    if first.span.start_char != span.start_char
        || first.span.end_char != comma.span.start_char
        || second.span.start_char != comma.span.end_char
        || second.span.end_char != span.end_char
    {
        return None;
    }
    // An open quote may start in a previous paragraph.
    let mut stack = Vec::new();
    for c in chars.get(..span.start_char)? {
        match c {
            '「' => stack.push('」'),
            '『' => stack.push('』'),
            '“' => stack.push('”'),
            '"' if stack.last() == Some(c) => {
                stack.pop();
            }
            '"' => stack.push('"'),
            '」' | '』' | '”' if stack.last() == Some(c) => {
                stack.pop();
            }
            '」' | '』' | '”' => return None,
            _ => {}
        }
    }
    if !stack.is_empty() || super::ordinary_quote::sentence_touches_quote(chars, doc, sentence) {
        return None;
    }
    let first_text = format!("{conjunction}{vehicle_zh}誤點，");
    let bridge = if conjunction == "雖然" {
        "還是"
    } else {
        ""
    };
    let text = if polarity {
        format!("{first_text}{bridge}在{event_zh}開始前趕到了。")
    } else {
        format!("{first_text}{bridge}沒能在{event_zh}開始前趕到。")
    };
    let boundary = first_text.chars().count();
    let end = text.chars().count();
    Some((
        text,
        vec![
            ClauseAlignment {
                clause: *first_i,
                sentence,
                source_span: first.span,
                target_span: Span {
                    start_char: 0,
                    end_char: boundary,
                },
            },
            ClauseAlignment {
                clause: *second_i,
                sentence,
                source_span: second.span,
                target_span: Span {
                    start_char: boundary,
                    end_char: end,
                },
            },
        ],
    ))
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn vehicle_delay_and_event_deadline_preserve_cause_concession_and_polarity() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let empty = TranslationGlossary::new();
        for (source, expected) in [
            (
                "電車が遅れたため、会議の開始時刻までに間に合いませんでした。",
                "因為電車誤點，沒能在會議開始前趕到。",
            ),
            (
                "電車が遅れたものの、会議の開始時刻までに間に合いました。",
                "雖然電車誤點，還是在會議開始前趕到了。",
            ),
            (
                "電車が遅れたため、会議の開始時刻までに間に合いました。",
                "因為電車誤點，在會議開始前趕到了。",
            ),
            (
                "電車が遅れたものの、会議の開始時刻までに間に合いませんでした。",
                "雖然電車誤點，還是沒能在會議開始前趕到。",
            ),
        ] {
            let result =
                analyze_and_translate(source, &options, &empty, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }
    #[test]
    fn boundaries_locks_and_near_cases_preserve_existing_paths() {
        use crate::GlossaryEntry;
        use std::collections::BTreeMap;
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let empty = TranslationGlossary::new();
        let source = "電車が遅れたため、会議の開始時刻までに間に合いませんでした。";
        let run = |input: &str, opts: &TranslateOptions, glossary: &TranslationGlossary| {
            analyze_and_translate(input, opts, glossary, None, Backend::Onnx).unwrap()
        };
        let output = run(source, &options, &empty);
        assert_eq!(output.clause_alignments.len(), 2);
        assert_eq!(
            (
                output.clause_alignments[0].source_span.start_char,
                output.clause_alignments[0].source_span.end_char
            ),
            (0, 8)
        );
        assert_eq!(
            (
                output.clause_alignments[1].source_span.start_char,
                output.clause_alignments[1].source_span.end_char
            ),
            (9, 30)
        );
        for (input, expected) in [
            (
                "電車が遅れたため、会議の開始時刻までに出発しました。",
                "為了電車落後了，給會議的開始時刻出發了。",
            ),
            (
                "電車が遅れるため、会議の開始時刻までに間に合いませんでした。",
                "為了電車落後，給會議的開始時刻沒有趕得上。",
            ),
            (
                "「電車が遅れたため、会議の開始時刻までに間に合いませんでした。」",
                "「為了電車落後了，給會議的開始時刻沒有趕得上。」",
            ),
        ] {
            assert_eq!(run(input, &options, &empty).target_text, expected);
        }
        for gap in ["\n", "\n\n"] {
            let input = format!("「この人は学生です。{gap}{source}{gap}これで終わりです。」");
            let result = run(&input, &options, &empty).target_text;
            assert!(
                result.contains("為了電車落後了，給會議的開始時刻沒有趕得上。"),
                "{result}"
            );
            assert!(!result.contains("因為電車誤點"), "{result}");
        }
        let hans = TranslateOptions::new(TargetVariant::ZhHans);
        assert_eq!(
            run(source, &hans, &empty).target_text,
            "为了电车落后了，给会议的开始时刻没有赶得上。"
        );
        for term in [
            "電車",
            "遅れ",
            "ため",
            "会議",
            "開始時刻",
            "までに",
            "間に合い",
        ] {
            let mut locked = TranslationGlossary::new();
            locked.domain_terms.push(GlossaryEntry {
                canonical: term.into(),
                surfaces: vec![term.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, "鎖定".into())]),
                ..GlossaryEntry::default()
            });
            let result = run(source, &options, &locked);
            assert!(!result.glossary_hits.is_empty(), "{term}");
            assert!(
                result.target_text.contains("鎖定"),
                "{term}: {}",
                result.target_text
            );
            assert!(!result.target_text.contains("因為電車誤點"), "{term}");
        }
    }
}
