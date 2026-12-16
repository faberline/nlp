//! Resolve a collective address only when location and all-members scope agree.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, render_clause_parts,
    translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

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
    let [place, ni, exists, rest @ ..] = atoms else {
        return None;
    };
    let topic_index = rest
        .iter()
        .position(|a| matches!(a.surface.as_str(), "は" | "が"))?;
    let (group, tail) = rest.split_at(topic_index);
    let [
        topic,
        all,
        comma,
        recipient,
        to,
        phone,
        do_verb,
        polite,
        past,
        end,
    ] = tail
    else {
        return None;
    };
    let group_head = group.last()?;
    let collective = match group {
        [one] => {
            matches!(one.surface.as_str(), "みなさん" | "皆さん")
                && matches!(one.upos, Some(Upos::Pron | Upos::Noun))
        }
        [stem, suffix] => {
            matches!(stem.surface.as_str(), "皆" | "みな")
                && suffix.surface == "さん"
                && linked(stem, "compound", suffix)
        }
        _ => false,
    };
    let location = match place.surface.as_str() {
        "ここ" => "這裡",
        "そこ" => "那裡",
        "あそこ" => "那裡",
        _ => return None,
    };
    if !collective
        || !linked(place, "obl", exists)
        || ni.surface != "に"
        || !linked(ni, "case", place)
        || exists.surface != "いる"
        || exists.upos != Some(Upos::Verb)
        || !linked(exists, "acl", group_head)
        || !linked(group_head, "nsubj", phone)
        || !linked(topic, "case", group_head)
        || all.surface != "全員"
        || !linked(all, "advmod", phone)
        || comma.surface != "、"
        || !(linked(comma, "punct", exists) || linked(comma, "punct", do_verb))
        || recipient.upos != Some(Upos::Noun)
        || !linked(recipient, "obl", phone)
        || to.surface != "に"
        || !linked(to, "case", recipient)
        || phone.surface != "電話"
        || !linked(phone, "advcl", do_verb)
        || do_verb.lemma.as_deref() != Some("する")
        || do_verb.deprel != "root"
        || do_verb.head.is_some()
        || polite.surface != "まし"
        || !linked(polite, "aux", do_verb)
        || past.surface != "た"
        || !linked(past, "aux", do_verb)
        || end.surface != "。"
        || !linked(end, "punct", do_verb)
    {
        return None;
    }
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let recipient = translate_single_ja_term(
        &recipient.surface,
        recipient.lemma.as_deref(),
        recipient.upos,
    );
    if recipient.is_empty() || recipient.chars().any(is_kana) {
        return None;
    }
    render_clause_parts(
        doc,
        sentence,
        [
            (
                Span {
                    start_char: span.start_char,
                    end_char: comma.span.start_char,
                },
                format!("在{location}的各位全都"),
            ),
            (
                Span {
                    start_char: comma.span.end_char,
                    end_char: span.end_char,
                },
                format!("打電話給{recipient}了。"),
            ),
        ],
    )
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn group_address_preserves_location_members_and_recipient() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "ここにいるみなさんは全員、店長に電話しました。",
                "在這裡的各位全都打電話給店長了。",
            ),
            (
                "ここにいる皆さんは全員、店長に電話しました。",
                "在這裡的各位全都打電話給店長了。",
            ),
            (
                "あそこにいる皆さんは全員、先生に電話しました。",
                "在那裡的各位全都打電話給老師了。",
            ),
            (
                "そこにいる皆さんが全員、店長に電話しました。",
                "在那裡的各位全都打電話給店長了。",
            ),
        ] {
            let out =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(out.target_text, expected, "{source}");
        }
    }

    #[test]
    fn unrelated_names_counts_negation_and_quotes_do_not_trigger() {
        use crate::lock::SpanLockTable;
        use faberline_nlp::doc::{Options, analyze_document_all_layers};
        for source in [
            "ここにいる山田さんは全員、店長に電話しました。",
            "ここにいるみなさんは二人、店長に電話しました。",
            "ここにいるみなさんは一人も店長に電話しませんでした。",
            "店長がここにいるみなさんに電話しました。",
            "ここにいるみなさんは全員、店長に電話しませんでした。",
            "ここにいるみなさんは全員、店長に電話しますか。",
            "「ここにいるみなさんは全員、店長に電話しました。」",
            "みなさんは店長に電話しました。",
            "このお客さんは店長に電話しました。",
        ] {
            let chars: Vec<_> = source.chars().collect();
            let doc = analyze_document_all_layers(
                source,
                &Options {
                    cpu_syntax: true,
                    enrich_morphology: true,
                    ..Options::default()
                },
            );
            let locks = SpanLockTable::new();
            let tokens: Vec<_> = doc.tokens.iter().filter(|t| t.sentence == 0).collect();
            let atoms = super::super::normalized_sentence_atoms(0, &chars, &doc, &tokens, &locks);
            assert!(
                super::render(&atoms, &doc, 0, &locks, &chars).is_none(),
                "{source}"
            );
        }
    }

    #[test]
    fn collective_inside_a_quote_from_an_earlier_paragraph_is_untouched() {
        use crate::lock::SpanLockTable;
        use faberline_nlp::doc::{Options, analyze_document_all_layers};
        let source = "「前の文。\nここにいるみなさんは全員、店長に電話しました。\n終わり。」";
        let chars: Vec<_> = source.chars().collect();
        let doc = analyze_document_all_layers(
            source,
            &Options {
                cpu_syntax: true,
                enrich_morphology: true,
                ..Options::default()
            },
        );
        let sentence = doc
            .segmentation
            .sentences
            .iter()
            .position(|s| {
                chars[s.span.start_char..s.span.end_char]
                    .iter()
                    .collect::<String>()
                    .contains("ここにいるみなさん")
            })
            .unwrap();
        let tokens: Vec<_> = doc
            .tokens
            .iter()
            .filter(|t| t.sentence == sentence)
            .collect();
        let locks = SpanLockTable::new();
        let atoms =
            super::super::normalized_sentence_atoms(sentence, &chars, &doc, &tokens, &locks);
        assert!(super::render(&atoms, &doc, sentence, &locks, &chars).is_none());
    }

    #[test]
    fn glossary_and_simplified_target_keep_their_own_rendering() {
        use crate::GlossaryEntry;
        use std::collections::BTreeMap;
        let source = "ここにいるみなさんは全員、店長に電話しました。";
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "店長".into(),
            surfaces: vec!["店長".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定主管".into())]),
            ..GlossaryEntry::default()
        });
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let out = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert!(out.target_text.contains("指定主管"), "{}", out.target_text);
        let hans = TranslateOptions::new(TargetVariant::ZhHans);
        let out = analyze_and_translate(
            source,
            &hans,
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_ne!(out.target_text, "在这里的各位全都打电话给店长了。");
    }
}
