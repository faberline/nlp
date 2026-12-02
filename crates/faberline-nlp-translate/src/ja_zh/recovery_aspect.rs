//! Distinguish gradual improvement from recovery after a prior medication event.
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
    if first.upos != Some(Upos::Det)
        || !matches!(
            chars.get(first.span.start_char..first.span.end_char)?,
            ['こ', 'の'] | ['そ', 'の']
        )
    {
        return None;
    }
    let second = tokens.get(1)?;
    if chars.get(second.span.start_char..second.span.end_char)? != ['薬'] {
        return None;
    }
    let atoms = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    if atoms.iter().any(|a| a.is_locked || a.doc_tok_idx.is_none())
        || atoms
            .windows(2)
            .any(|p| p[0].span.end_char != p[1].span.start_char)
    {
        return None;
    }
    let [
        demonstrative,
        medicine,
        object_case,
        drink,
        te,
        kara,
        comma,
        cough,
        subject_case,
        rest @ ..,
    ] = atoms.as_slice()
    else {
        return None;
    };
    let medicine_zh = match demonstrative.surface.as_str() {
        "この" => "這種藥",
        "その" => "那種藥",
        _ => return None,
    };
    if medicine.surface != "薬"
        || medicine.upos != Some(Upos::Noun)
        || !linked(demonstrative, "det", medicine)
        || object_case.surface != "を"
        || !linked(object_case, "case", medicine)
        || !linked(medicine, "obj", drink)
        || drink.lemma.as_deref() != Some("飲む")
        || drink.upos != Some(Upos::Verb)
        || !linked(drink, "obl", cough)
        || te.surface != "で"
        || !linked(te, "mark", drink)
        || kara.surface != "から"
        || !linked(kara, "case", drink)
        || comma.surface != "、"
        || !linked(comma, "punct", drink)
        || cough.surface != "せき"
        || subject_case.surface != "が"
        || !linked(subject_case, "case", cough)
    {
        return None;
    }
    let result = match rest {
        [little, each, recover, link, come, polite, past, terminal]
            if little.surface == "少し"
                && linked(little, "advmod", recover)
                && each.surface == "ずつ"
                && linked(each, "discourse", little)
                && recover.lemma.as_deref() == Some("治る")
                && linked(cough, "nsubj", recover)
                && linked(recover, "advcl", come)
                && link.surface == "て"
                && linked(link, "mark", recover)
                && come.lemma.as_deref() == Some("来る")
                && come.deprel == "root"
                && come.head.is_none()
                && polite.surface == "まし"
                && linked(polite, "aux", come)
                && past.surface == "た"
                && linked(past, "aux", come)
                && terminal.surface == "。"
                && linked(terminal, "punct", come) =>
        {
            "咳嗽逐漸好轉。"
        }
        [recover, polite, past, terminal]
            if recover.lemma.as_deref() == Some("治る")
                && recover.deprel == "root"
                && recover.head.is_none()
                && linked(cough, "nsubj", recover)
                && polite.surface == "まし"
                && linked(polite, "aux", recover)
                && past.surface == "た"
                && linked(past, "aux", recover)
                && terminal.surface == "。"
                && linked(terminal, "punct", recover) =>
        {
            "咳嗽痊癒了。"
        }
        _ => return None,
    };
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
    // An open quote can start in a previous paragraph.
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
    let first_text = format!("服用{medicine_zh}之後，");
    let boundary = first_text.chars().count();
    let text = format!("{first_text}{result}");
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
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    #[test]
    fn sequence_distinguishes_gradual_improvement_and_recovery() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let empty = TranslationGlossary::new();
        for (source, expected, end) in [
            (
                "この薬を飲んでから、せきが少しずつ治ってきました。",
                "服用這種藥之後，咳嗽逐漸好轉。",
                25,
            ),
            (
                "この薬を飲んでから、せきが治りました。",
                "服用這種藥之後，咳嗽痊癒了。",
                19,
            ),
            (
                "その薬を飲んでから、せきが治りました。",
                "服用那種藥之後，咳嗽痊癒了。",
                19,
            ),
        ] {
            let doc = analyze_and_translate(source, &options, &empty, None, Backend::Onnx).unwrap();
            assert_eq!(doc.target_text, expected);
            assert_eq!(doc.clause_alignments.len(), 2);
            assert_eq!(
                (
                    doc.clause_alignments[0].source_span.start_char,
                    doc.clause_alignments[0].source_span.end_char
                ),
                (0, 9)
            );
            assert_eq!(
                (
                    doc.clause_alignments[1].source_span.start_char,
                    doc.clause_alignments[1].source_span.end_char
                ),
                (10, end)
            );
            assert_eq!(doc.clause_alignments[0].target_span.start_char, 0);
            assert_eq!(
                doc.clause_alignments[0].target_span.end_char,
                doc.clause_alignments[1].target_span.start_char
            );
            assert_eq!(
                doc.clause_alignments[1].target_span.end_char,
                expected.chars().count()
            );
        }
    }

    #[test]
    fn protected_quotes_locks_and_near_cases_keep_their_existing_path() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let empty = TranslationGlossary::new();
        let run = |input: &str, opts: &TranslateOptions, glossary: &TranslationGlossary| {
            analyze_and_translate(input, opts, glossary, None, Backend::Onnx).unwrap()
        };
        let source = "この薬を飲んでから、せきが治りました。";
        for (input, expected) in [
            (
                "この薬を飲んでから、せきが治りませんでした。",
                "喝這個藥後，沒有せき的康復。",
            ),
            (
                "この水を飲んでから、せきが治りました。",
                "喝這水後，せき的康復了。",
            ),
            (
                "「この薬を飲んでから、せきが治りました。」",
                "「喝這個藥後，せき的康復了。」",
            ),
        ] {
            assert_eq!(run(input, &options, &empty).target_text, expected);
        }
        for gap in ["\n", "\n\n"] {
            let input = format!("「この人は学生です。{gap}{source}{gap}これで終わりです。」");
            let result = run(&input, &options, &empty).target_text;
            assert!(result.contains("喝這個藥後，せき的康復了。"), "{result}");
            assert!(!result.contains("服用這種藥"), "{result}");
        }
        let hans = TranslateOptions::new(TargetVariant::ZhHans);
        assert_eq!(
            run(source, &hans, &empty).target_text,
            "喝这个药后，せき的康复了。"
        );
        for term in ["この", "薬", "飲ん", "から", "せき", "治り"] {
            let mut glossary = TranslationGlossary::new();
            glossary.domain_terms.push(GlossaryEntry {
                canonical: term.into(),
                surfaces: vec![term.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, "鎖定".into())]),
                ..GlossaryEntry::default()
            });
            let result = run(source, &options, &glossary);
            assert!(!result.glossary_hits.is_empty(), "{term}");
            assert!(
                result.target_text.contains("鎖定"),
                "{term}: {}",
                result.target_text
            );
            assert!(!result.target_text.contains("服用這種藥"), "{term}");
        }
    }
}
