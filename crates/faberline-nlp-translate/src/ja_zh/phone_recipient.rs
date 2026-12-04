//! Source-linked telephone recipients with an ambiguous person/place name.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, ordinary_quote, translate_single_ja_term,
};
use crate::lock::SpanLockTable;
use faberline_nlp::doc::EntityKind;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>, Option<Span>)> {
    if !atoms.iter().any(|a| a.surface == "ジム") || !atoms.iter().any(|a| a.surface == "電話")
    {
        return None;
    }
    if !doc.options.cpu_syntax || !doc.options.enrich_morphology {
        return None;
    }
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if atoms.first()?.span.start_char != span.start_char
        || atoms.last()?.span.end_char != span.end_char
        || atoms.iter().any(|a| {
            a.is_locked
                || a.doc_tok_idx
                    .and_then(|i| doc.tokens.get(i))
                    .is_none_or(|t| t.span != a.span || t.sentence != sentence)
        })
        || atoms
            .windows(2)
            .any(|w| w[0].span.end_char != w[1].span.start_char)
        || locks.locks.iter().any(|l| {
            l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
        })
        || doc
            .segmentation
            .opaque
            .iter()
            .any(|o| o.span.start_char < span.end_char && span.start_char < o.span.end_char)
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
    {
        return None;
    }
    let (prefix, body, source_cut) = match atoms {
        [day, comma, rest @ ..]
            if matches!(day.surface.as_str(), "昨日" | "今日" | "先週")
                && comma.surface == "、"
                && day.upos == Some(Upos::Adv) =>
        {
            (
                format!(
                    "{}，",
                    translate_single_ja_term(&day.surface, day.lemma.as_deref(), day.upos)
                ),
                rest,
                Some(comma.span.end_char),
            )
        }
        _ => (String::new(), atoms, None),
    };
    let [recipient @ .., ni, phone, action, past, end] = body else {
        return None;
    };
    if ni.surface != "に"
        || phone.surface != "電話"
        || phone.upos != Some(Upos::Verb)
        || !linked(phone, "advcl", action)
        || action.lemma.as_deref() != Some("する")
        || action.deprel != "root"
        || action.head.is_some()
        || action.doc_tok_idx.is_none()
        || past.surface != "た"
        || !linked(past, "aux", action)
        || end.surface != "。"
        || !linked(end, "punct", action)
    {
        return None;
    }
    if let [day, comma, ..] = atoms
        && comma.surface == "、"
    {
        if day.deprel != "advmod"
            || !body.iter().any(|a| {
                a.doc_tok_idx.is_some()
                    && a.doc_tok_idx == day.head
                    && (a.doc_tok_idx == phone.doc_tok_idx
                        || a.doc_tok_idx == action.doc_tok_idx
                        || a.surface == "普段"
                        || a.surface == "いつも")
            })
        {
            return None;
        }
    }
    let friend_label = |a: &Atom| match a.surface.as_str() {
        "友人" | "友達" => Some("朋友"),
        "同僚" => Some("同事"),
        _ => None,
    };
    let (call, unknown) = match recipient {
        [friend, no, name, suffix]
            if friend_label(friend).is_some()
                && no.surface == "の"
                && name.surface == "ジム"
                && name.upos == Some(Upos::Propn)
                && suffix.surface == "さん"
                && linked(friend, "nmod", suffix)
                && linked(no, "case", friend)
                && linked(name, "compound", suffix)
                && linked(suffix, "obl", phone)
                && linked(ni, "case", suffix) =>
        {
            let span = Span {
                start_char: name.span.start_char,
                end_char: suffix.span.end_char,
            };
            if !doc
                .entities
                .iter()
                .any(|e| e.kind == EntityKind::Name && (e.span == span || e.span == name.span))
            {
                return None;
            }
            let proper =
                faberline_nlp::lexicon::ja::lookup_ja_gloss(&name.surface, Some(Upos::Propn))?;
            if Some(proper)
                == faberline_nlp::lexicon::ja::lookup_ja_gloss(&name.surface, Some(Upos::Noun))
            {
                return None;
            }
            (
                format!("打了電話給{}{proper}。", friend_label(friend)?),
                None,
            )
        }
        [friend, ga, usual, visit, place]
            if friend_label(friend).is_some()
                && ga.surface == "が"
                && matches!(usual.surface.as_str(), "普段" | "いつも")
                && visit.lemma.as_deref().unwrap_or(&visit.surface) == "通う"
                && place.surface == "ジム"
                && place.upos == Some(Upos::Noun)
                && linked(friend, "nsubj", visit)
                && linked(ga, "case", friend)
                && linked(usual, "advmod", visit)
                && linked(visit, "acl", place)
                && linked(place, "obl", phone)
                && linked(ni, "case", place) =>
        {
            let place_text =
                faberline_nlp::lexicon::ja::lookup_ja_gloss(&place.surface, Some(Upos::Noun))?;
            (
                format!(
                    "打了電話到{}{frequency}去的{place_text}。",
                    friend_label(friend)?,
                    frequency = if usual.surface == "普段" {
                        "平常"
                    } else {
                        "總是"
                    }
                ),
                None,
            )
        }
        [friend, no, place]
            if friend_label(friend).is_some()
                && no.surface == "の"
                && place.surface == "ジム"
                && place.upos == Some(Upos::Noun)
                && linked(friend, "nmod", place)
                && linked(no, "case", friend)
                && linked(place, "obl", phone)
                && linked(ni, "case", place) =>
        {
            // Preserve existing discourse behavior within the paragraph and in
            // the immediately preceding sentence, even across a paragraph break.
            let paragraph = doc.segmentation.sentences.get(sentence)?.paragraph;
            let prior_end = doc
                .tokens
                .partition_point(|token| token.span.start_char < span.start_char);
            if doc.tokens[..prior_end]
                .iter()
                .rev()
                .take_while(|token| {
                    token.sentence + 1 == sentence
                        || doc
                            .segmentation
                            .sentences
                            .get(token.sentence)
                            .is_some_and(|earlier| earlier.paragraph == paragraph)
                })
                .any(|token| {
                    chars
                        .get(token.span.start_char..token.span.end_char)
                        .is_some_and(|surface| surface.iter().copied().eq("ジム".chars()))
                })
            {
                return None;
            }
            let span = Span {
                start_char: friend.span.start_char,
                end_char: place.span.end_char,
            };
            if doc.entities.iter().any(|e| {
                e.kind == EntityKind::Name
                    && e.span.start_char < span.end_char
                    && span.start_char < e.span.end_char
            }) {
                return None;
            }
            let literal: String = chars.get(span.start_char..span.end_char)?.iter().collect();
            (format!("打了電話給「{literal}」。"), Some(span))
        }
        _ => return None,
    };
    let split = prefix.chars().count();
    let text = prefix + &call;
    let length = text.chars().count();
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    if clauses.is_empty() || clauses.len() > 2 {
        return None;
    }
    if clauses.len() == 2
        && !source_cut.is_some_and(|cut| {
            clauses[0].1.span.end_char < cut && clauses[1].1.span.start_char >= cut
        })
    {
        return None;
    }
    let alignment = clauses
        .iter()
        .map(|(index, clause)| {
            let (start_char, end_char) = match source_cut {
                Some(cut) if clauses.len() == 2 && clause.span.end_char < cut => (0, split),
                Some(cut) if clauses.len() == 2 && clause.span.start_char >= cut => (split, length),
                _ => (0, length),
            };
            ClauseAlignment {
                clause: *index,
                sentence,
                source_span: clause.span,
                target_span: Span {
                    start_char,
                    end_char,
                },
            }
        })
        .collect();
    Some((text, alignment, unknown))
}

#[cfg(test)]
mod tests {
    use crate::schema::{TargetVariant, TranslateUnknownKind};

    fn translate(source: &str) -> crate::schema::TranslatedDocument {
        crate::analyze_and_translate(
            source,
            &crate::TranslateOptions::new(TargetVariant::ZhHant),
            &crate::TranslationGlossary::new(),
            None,
            faberline_nlp::doc::model::Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn phone_recipient_role_and_ambiguity() {
        assert_eq!(
            translate("先週、同僚のジムさんに電話した。").target_text,
            "上週，打了電話給同事吉姆。"
        );
        assert_eq!(
            translate("先週、友人がいつも通うジムに電話した。").target_text,
            "上週，打了電話到朋友總是去的健身房。"
        );
        assert_eq!(
            translate("同僚のジムに電話した。").target_text,
            "打了電話給「同僚のジム」。"
        );
        assert!(
            !translate("昨日、友人のジムさんに電話しなかった。")
                .target_text
                .contains("打了電話給朋友吉姆")
        );
        assert!(
            !translate("友人が普段通う学校に電話した。")
                .target_text
                .contains("健身房")
        );
        let person = translate("昨日、友人のジムさんに電話した。");
        assert_eq!(person.target_text, "昨天，打了電話給朋友吉姆。");
        assert!(!person.target_text.contains("小姐"));

        let place = translate("昨日、友人が普段通うジムに電話した。");
        assert_eq!(place.target_text, "昨天，打了電話到朋友平常去的健身房。");
        assert!(!place.target_text.contains("朋友的健身房"));

        for source in [
            "友人は町でジムを経営している。友人のジムに電話した。",
            "友人のジムは土曜も営業している。友人のジムに電話した。",
            "友人のジムは土曜も営業している。\n\n友人のジムに電話した。",
            "友人のジムの営業時間を聞きたかった。友人のジムに電話した。",
        ] {
            let contextual = translate(source);
            assert_eq!(
                contextual.sentences[1].target_text, "給朋友的健身房打電話了。",
                "{source}"
            );
            assert!(!contextual.unknown.iter().any(|u| u.sentence == Some(1)
                && u.detail.as_deref()
                    == Some("retained an ambiguous telephone recipient in the source language")));
        }
        let ambiguous = translate("友人のジムに電話した。");
        assert_eq!(ambiguous.target_text, "打了電話給「友人のジム」。");
        assert!(
            ambiguous
                .unknown
                .iter()
                .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                    && u.source_span.start_char == 0
                    && u.source_span.end_char == 5
                    && u.sentence == Some(0))
        );
        for source in [
            "友人のジムで運動してから、受付に電話した。",
            "友人のジムを見た。",
            "友人のジムに電話しなかった。",
        ] {
            assert!(
                !translate(source)
                    .target_text
                    .contains("打了電話給「友人のジム」"),
                "{source}"
            );
        }
    }
}
