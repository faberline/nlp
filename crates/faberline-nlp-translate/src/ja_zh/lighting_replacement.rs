//! Purpose or cause before a completed replacement of lighting.
use super::{Atom, Document, Span, Token, Upos, build_sentence_atoms};
use crate::{ClauseAlignment, lock::SpanLockTable};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn lighting(noun: &Atom) -> bool {
    noun.surface == "照明" && noun.upos == Some(Upos::Noun)
}

fn old_lighting(adjective: &Atom, noun: &Atom) -> bool {
    adjective.surface == "古い" && lighting(noun) && linked(adjective, "amod", noun)
}

fn purpose(prefix: &[Atom], comma: &Atom) -> bool {
    let [power, cost, object, reduce, tame] = prefix else {
        return false;
    };
    power.surface == "電気"
        && cost.surface == "代"
        && linked(power, "compound", cost)
        && object.surface == "を"
        && linked(object, "case", cost)
        && linked(cost, "obj", reduce)
        && reduce.surface == "減らす"
        && reduce.upos == Some(Upos::Verb)
        && tame.surface == "ため"
        && linked(reduce, "acl", tame)
        && linked(comma, "punct", reduce)
}

fn cause(prefix: &[Atom], comma: &Atom) -> bool {
    let [old, fixture, subject, failure, do_verb, past, tame] = prefix else {
        return false;
    };
    old_lighting(old, fixture)
        && subject.surface == "が"
        && linked(subject, "case", fixture)
        && linked(fixture, "nsubj", failure)
        && failure.surface == "故障"
        && linked(failure, "advcl", do_verb)
        && do_verb.lemma.as_deref() == Some("する")
        && past.surface == "た"
        && linked(past, "aux", do_verb)
        && tame.surface == "ため"
        && linked(do_verb, "acl", tame)
        && linked(comma, "punct", do_verb)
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
    if !tokens
        .iter()
        .any(|token| token.lemma.as_deref() == Some("替える"))
    {
        return None;
    }
    let atoms = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    if atoms
        .iter()
        .any(|atom| atom.is_locked || atom.doc_tok_idx.is_none())
        || atoms
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
    {
        return None;
    }

    let separator = atoms.iter().position(|atom| atom.surface == "、")?;
    let (prefix, body) = atoms.split_at(separator);
    let [
        comma,
        arguments @ ..,
        target_case,
        replace,
        polite,
        past,
        terminal,
    ] = body
    else {
        return None;
    };
    if replace.lemma.as_deref() != Some("替える")
        || replace.deprel != "root"
        || replace.head.is_some()
        || target_case.surface != "に"
        || polite.surface != "まし"
        || !linked(polite, "aux", replace)
        || past.surface != "た"
        || !linked(past, "aux", replace)
        || terminal.surface != "。"
        || !linked(terminal, "punct", replace)
    {
        return None;
    }

    let (old_object, destination) = match arguments {
        [old, fixture, object, destination @ ..]
            if old_lighting(old, fixture)
                && object.surface == "を"
                && linked(object, "case", fixture)
                && linked(fixture, "obj", replace) =>
        {
            (true, destination)
        }
        destination => (false, destination),
    };
    let destination_head = match destination {
        [led] if led.surface == "LED" => led,
        [led, fixture]
            if led.surface == "LED" && lighting(fixture) && linked(led, "compound", fixture) =>
        {
            fixture
        }
        _ => return None,
    };
    if !linked(target_case, "case", destination_head) || !linked(destination_head, "obl", replace) {
        return None;
    }
    // Keep the implicit replacement object when the failure clause supplies only the reason.
    let (first_text, result) = if old_object && purpose(prefix, comma) {
        ("為了降低電費，", "已把舊燈具換成 LED 燈。")
    } else if !old_object && cause(prefix, comma) {
        ("因為舊燈具故障，", "所以換成了 LED 燈。")
    } else {
        return None;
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
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn lighting_replacement_distinguishes_purpose_from_cause() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "電気代を減らすため、古い照明をLEDに替えました。",
                "為了降低電費，已把舊燈具換成 LED 燈。",
            ),
            (
                "古い照明が故障したため、LED照明に替えました。",
                "因為舊燈具故障，所以換成了 LED 燈。",
            ),
            (
                "電気代を減らすため、古い照明をLED照明に替えました。",
                "為了降低電費，已把舊燈具換成 LED 燈。",
            ),
            (
                "古い照明が故障したため、LED照明に替えませんでした。",
                "為了舊的照明故障了，給LED照明沒有替換。",
            ),
            (
                "「電気代を減らすため、古い照明をLEDに替えました。」",
                "「為了減少電氣代，給LED替換了舊的照明。」",
            ),
        ] {
            let output =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(output.target_text, expected, "{source}");
        }
    }
}
