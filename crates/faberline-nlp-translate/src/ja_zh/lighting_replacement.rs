//! Purpose or cause before a completed replacement.
use super::{Atom, Document, Span, Token, Upos, build_sentence_atoms};
use crate::{ClauseAlignment, lock::SpanLockTable};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn nominal(words: &[Atom]) -> Option<String> {
    let head = words.last()?;
    if head.upos != Some(Upos::Noun) {
        return None;
    }
    let mut compounds = words;
    let adjective = match words.first().filter(|word| linked(word, "amod", head)) {
        Some(word) => {
            compounds = &words[1..];
            match word.surface.as_str() {
                "古い" => "舊",
                "新しい" => "新",
                _ => return None,
            }
        }
        None => "",
    };
    if compounds[..compounds.len() - 1]
        .iter()
        .any(|word| !linked(word, "compound", head))
    {
        return None;
    }
    let source: String = compounds.iter().map(|word| word.surface.as_str()).collect();
    let noun = match source.as_str() {
        "電気代" => "電費",
        "費用" => "費用",
        "時間" => "時間",
        "照明" => "燈具",
        "電球" => "燈泡",
        "LED" | "LED照明" => "LED 燈",
        "部品" => "零件",
        "機器" => "機器",
        "設備" => "設備",
        "新品" => "新的",
        _ => return None,
    };
    Some(format!("{adjective}{noun}"))
}

// The action immediately preceding ため determines the relation. A
// controllable action in dictionary form can express a goal. A past
// failure with its own subject supplies an already established reason.
fn premise(prefix: &[Atom], comma: &Atom) -> Option<(&'static str, String, &'static str)> {
    if let [object @ .., case, action, tame] = prefix
        && tame.surface == "ため"
        && action.surface == "減らす"
        && action.upos == Some(Upos::Verb)
        && linked(action, "acl", tame)
        && linked(comma, "punct", action)
        && let Some(head) = object.last()
        && case.surface == "を"
        && linked(case, "case", head)
        && linked(head, "obj", action)
    {
        let affected = nominal(object)?;
        let verb = match affected.as_str() {
            "電費" | "費用" => "降低",
            "時間" => "縮短",
            _ => "減少",
        };
        return Some(("為了", format!("{verb}{affected}"), ""));
    }
    let [subject @ .., case, condition, do_verb, past, tame] = prefix else {
        return None;
    };
    let head = subject.last()?;
    if case.surface != "が"
        || !linked(case, "case", head)
        || !linked(head, "nsubj", condition)
        || !linked(condition, "advcl", do_verb)
        || do_verb.lemma.as_deref() != Some("する")
        || past.surface != "た"
        || !linked(past, "aux", do_verb)
        || tame.surface != "ため"
        || !linked(do_verb, "acl", tame)
        || !linked(comma, "punct", do_verb)
    {
        return None;
    }
    let event = match condition.surface.as_str() {
        "故障" => "故障",
        "破損" => "損壞",
        _ => return None,
    };
    Some(("因為", format!("{}{event}", nominal(subject)?), "所以"))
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

    let (introducer, premise, consequence) = premise(prefix, comma)?;
    let (object, destination) =
        if let Some(marker) = arguments.iter().position(|atom| atom.surface == "を") {
            let (object, rest) = arguments.split_at(marker);
            let head = object.last()?;
            if !linked(&rest[0], "case", head) || !linked(head, "obj", replace) {
                return None;
            }
            (Some(nominal(object)?), &rest[1..])
        } else {
            (None, arguments)
        };
    let destination_head = destination.last()?;
    if !linked(target_case, "case", destination_head) || !linked(destination_head, "obl", replace) {
        return None;
    }
    let destination = nominal(destination)?;
    let first_text = format!("{introducer}{premise}，");
    let separator = if destination.starts_with(|ch: char| ch.is_ascii_alphanumeric()) {
        " "
    } else {
        ""
    };
    let result = match object {
        Some(object) => format!("{consequence}已把{object}換成{separator}{destination}。"),
        None => format!("{consequence}換成了{separator}{destination}。"),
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
                "費用を減らすため、古い電球を新品に替えました。",
                "為了降低費用，已把舊燈泡換成新的。",
            ),
            (
                "機器が故障したため、新品に替えました。",
                "因為機器故障，所以換成了新的。",
            ),
            (
                "設備が破損したため、部品を新品に替えました。",
                "因為設備損壞，所以已把零件換成新的。",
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
