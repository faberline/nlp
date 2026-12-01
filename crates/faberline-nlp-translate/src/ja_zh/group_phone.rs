use super::*;

fn joined(atoms: &[Atom]) -> String {
    atoms.iter().map(|a| a.surface.as_str()).collect()
}

// Cheap shape filter before constructing either sentence's lock table.
pub(crate) fn may_pair(chars: &[char], doc: &Document, first: usize) -> bool {
    let Some(a) = doc.segmentation.sentences.get(first) else {
        return false;
    };
    let Some(b) = doc.segmentation.sentences.get(first + 1) else {
        return false;
    };
    if a.paragraph != b.paragraph || a.span.end_char != b.span.start_char {
        return false;
    }
    let Some(left) = chars.get(a.span.start_char..a.span.end_char) else {
        return false;
    };
    let Some(right) = chars.get(b.span.start_char..b.span.end_char) else {
        return false;
    };
    if !left.ends_with(&['で', 'す', '。']) {
        return false;
    }
    let right: String = right.iter().collect();
    right.contains("とも")
        && (right.contains("に電話しました。") || right.contains("電話に出ました。"))
}

pub(crate) fn render_pair(
    chars: &[char],
    doc: &Document,
    first: usize,
    first_tokens: &[&Token],
    second_tokens: &[&Token],
    first_locks: &SpanLockTable,
    second_locks: &SpanLockTable,
) -> Option<[(String, usize, Span); 2]> {
    if !may_pair(chars, doc, first) || !first_locks.is_empty() || !second_locks.is_empty() {
        return None;
    }
    let a = doc.segmentation.sentences.get(first)?;
    let b = doc.segmentation.sentences.get(first + 1)?;
    if doc
        .segmentation
        .opaque
        .iter()
        .any(|o| o.span.start_char < b.span.end_char && a.span.start_char < o.span.end_char)
    {
        return None;
    }
    let mut closers = Vec::new();
    for ch in chars.get(..a.span.start_char)? {
        match ch {
            '「' => closers.push('」'),
            '『' => closers.push('』'),
            '“' => closers.push('”'),
            '"' if closers.last() == Some(&'"') => {
                closers.pop();
            }
            '"' => closers.push('"'),
            '」' | '』' | '”' if closers.pop() != Some(*ch) => return None,
            _ => {}
        }
    }
    if !closers.is_empty() {
        return None;
    }
    let clauses: Vec<_> = [first, first + 1]
        .into_iter()
        .map(|index| {
            doc.segmentation
                .clauses
                .iter()
                .enumerate()
                .filter(|(_, c)| c.sentence == index)
                .collect::<Vec<_>>()
        })
        .collect();
    for (offset, index) in [first, first + 1].into_iter().enumerate() {
        if clauses[offset].len() != 1
            || clauses[offset][0].1.span != doc.segmentation.sentences[index].span
        {
            return None;
        }
    }
    let left = normalized_sentence_atoms(first, chars, doc, first_tokens, first_locks);
    let right = normalized_sentence_atoms(first + 1, chars, doc, second_tokens, second_locks);
    if left.first()?.span.start_char != a.span.start_char
        || left.last()?.span.end_char != a.span.end_char
        || right.first()?.span.start_char != b.span.start_char
        || right.last()?.span.end_char != b.span.end_char
        || left
            .windows(2)
            .chain(right.windows(2))
            .any(|p| p[0].span.end_char != p[1].span.start_char)
    {
        return None;
    }
    if left.iter().chain(&right).any(|a| {
        a.is_locked
            || a.doc_tok_idx
                .and_then(|i| doc.tokens.get(i))
                .is_none_or(|t| t.span != a.span)
    }) {
        return None;
    }
    let kana = chars
        .get(a.span.start_char..a.span.end_char)?
        .iter()
        .collect::<String>()
        .contains("さんにん");
    let (la, lb, ra, rb, recipient_index) = if kana {
        (3, 6, 0, 3, 5)
    } else {
        (3, 5, 0, 2, 4)
    };
    let receiving = !kana && right.len() == 10;
    if left.len() != if kana { 8 } else { 7 }
        || right.len()
            != if kana {
                12
            } else if receiving {
                10
            } else {
                11
            }
    {
        return None;
    }
    let lhead = &left[if kana { 3 } else { 4 }];
    let rhead = &right[if kana { 0 } else { 1 }];
    let phone_index = if receiving {
        recipient_index
    } else {
        recipient_index + 2
    };
    let phone = &right[phone_index];
    let verb = &right[phone_index + if receiving { 2 } else { 1 }];
    let polite = &right[phone_index + if receiving { 3 } else { 2 }];
    let past = &right[phone_index + if receiving { 4 } else { 3 }];
    let end = &right[phone_index + if receiving { 5 } else { 4 }];
    let numeral = if kana {
        if joined(&left[la..lb]) != "さんにん" || joined(&right[ra..rb]) != "さんにん" {
            return None;
        }
        "三"
    } else {
        if left[3].surface != right[0].surface
            || left[3].surface.chars().count() != 1
            || !"二三四五六七八九".contains(left[3].surface.as_str())
            || lhead.surface != "人"
            || rhead.surface != "人"
        {
            return None;
        }
        left[3].surface.as_str()
    };
    if left[0].surface != "参加"
        || left[1].surface != "者"
        || left[0].head != left[1].doc_tok_idx
        || left[1].deprel != "nsubj"
        || left[1].head != lhead.doc_tok_idx
        || left[2].surface != "は"
        || left[2].head != left[1].doc_tok_idx
        || left[2].deprel != "case"
        || lhead.deprel != "root"
        || left[lb].surface != "です"
        || left[lb].head != lhead.doc_tok_idx
        || left[lb + 1].surface != "。"
        || (!kana
            && (left[3].upos != Some(Upos::Num)
                || left[3].deprel != "nummod"
                || left[3].head != lhead.doc_tok_idx
                || right[0].upos != Some(Upos::Num)
                || right[0].deprel != "nummod"
                || right[0].head != rhead.doc_tok_idx))
        || (kana
            && (left[4].head != lhead.doc_tok_idx
                || left[5].head != lhead.doc_tok_idx
                || right[1].head != rhead.doc_tok_idx
                || right[2].head != rhead.doc_tok_idx))
        || right[rb].surface != "と"
        || right[rb + 1].surface != "も"
        || [&right[rb], &right[rb + 1]]
            .iter()
            .any(|x| x.deprel != "case" || x.head != rhead.doc_tok_idx)
        || rhead.deprel != "nsubj"
        || rhead.head
            != if receiving {
                verb.doc_tok_idx
            } else {
                phone.doc_tok_idx
            }
        || phone.surface != "電話"
        || verb.deprel != "root"
        || polite.surface != "まし"
        || past.surface != "た"
        || [polite, past]
            .iter()
            .any(|x| x.upos != Some(Upos::Aux) || x.deprel != "aux" || x.head != verb.doc_tok_idx)
        || end.surface != "。"
        || end.deprel != "punct"
        || end.head != verb.doc_tok_idx
    {
        return None;
    }
    let action = if receiving {
        let ni = &right[phone_index + 1];
        if phone.upos != Some(Upos::Noun)
            || phone.deprel != "obl"
            || phone.head != verb.doc_tok_idx
            || ni.surface != "に"
            || ni.deprel != "case"
            || ni.head != phone.doc_tok_idx
            || verb.lemma.as_deref() != Some("出る")
        {
            return None;
        }
        "都接了電話。".to_owned()
    } else {
        let recipient = &right[recipient_index];
        let ni = &right[recipient_index + 1];
        if recipient.upos != Some(Upos::Noun)
            || recipient.deprel != "obl"
            || recipient.head != phone.doc_tok_idx
            || ni.surface != "に"
            || ni.deprel != "case"
            || ni.head != recipient.doc_tok_idx
            || phone.deprel != "advcl"
            || phone.head != verb.doc_tok_idx
            || verb.lemma.as_deref() != Some("する")
        {
            return None;
        }
        let target = translate_single_ja_term(
            &recipient.surface,
            recipient.lemma.as_deref(),
            recipient.upos,
        );
        if target.is_empty() || target.chars().any(is_kana) {
            return None;
        }
        format!("都打電話給{target}。")
    };
    let mut first_text = "參加者有".to_owned();
    counted_object::push_quantity(&mut first_text, numeral, "人");
    first_text.push('。');
    let mut second_text = String::new();
    counted_object::push_quantity(&mut second_text, numeral, "個人");
    second_text.push_str(&action);
    Some([
        (first_text, clauses[0][0].0, clauses[0][0].1.span),
        (second_text, clauses[1][0].0, clauses[1][0].1.span),
    ])
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn linked_three_people_distinguish_outgoing_and_answering_calls() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for source in [
            "参加者は三人です。三人とも店長に電話しました。",
            "参加者はさんにんです。さんにんとも店長に電話しました。",
        ] {
            let out =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(out.target_text, "參加者有三人。三個人都打電話給店長。");
            assert_eq!(out.clause_alignments.len(), 2);
        }
        let source = "参加者は三人です。三人とも電話に出ました。";
        let out = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(out.target_text, "參加者有三人。三個人都接了電話。");
    }
}
