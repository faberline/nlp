//! Distinguish abstract aspects marked by 上 from physical positions.

use super::{Atom, Document, SpanLockTable, Upos, ordinary_quote, translate_single_ja_term};

// These domains take the aspect suffix 上. A preceding の instead marks
// a possessor of the spatial or hierarchical noun 上.
fn aspect_domain(surface: &str) -> bool {
    matches!(
        surface,
        "安全"
            | "技術"
            | "法律"
            | "法令"
            | "制度"
            | "規制"
            | "運用"
            | "品質"
            | "衛生"
            | "経済"
            | "教育"
            | "医学"
            | "契約"
    )
}

// Render a nominal modifier from complete source words. Prefer a known
// multi-token word over the individual tokenizer pieces.
fn nominal_text(atoms: &[Atom], chars: &[char]) -> Option<String> {
    let mut result = String::new();
    let mut i = 0;
    while i < atoms.len() {
        if atoms[i].surface == "の" {
            result.push('的');
            i += 1;
            continue;
        }
        let mut word = None;
        for end in (i + 2..=atoms.len()).rev() {
            let parts = &atoms[i..end];
            if parts.iter().any(|a| a.surface == "の")
                || parts
                    .windows(2)
                    .any(|p| p[0].span.end_char != p[1].span.start_char)
            {
                continue;
            }
            let source: String = chars
                .get(parts.first()?.span.start_char..parts.last()?.span.end_char)?
                .iter()
                .collect();
            let translation = translate_single_ja_term(&source, None, Some(Upos::Noun));
            if translation != source
                && !translation
                    .chars()
                    .any(|c| ('\u{3040}'..='\u{30ff}').contains(&c))
            {
                word = Some((end, translation));
                break;
            }
        }
        if let Some((end, text)) = word {
            result.push_str(&text);
            i = end;
        } else {
            let atom = &atoms[i];
            let text = translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
            result.push_str(&text);
            i += 1;
        }
    }
    Some(result)
}

pub(super) fn bind(
    atoms: &mut Vec<Atom>,
    doc: &Document,
    sentence: usize,
    chars: &[char],
    locks: Option<&SpanLockTable>,
) {
    if ordinary_quote::sentence_touches_quote(chars, doc, sentence)
        || doc
            .segmentation
            .sentences
            .get(sentence)
            .is_some_and(|s| ordinary_quote::prefix_touches_quote(chars, doc, 0, s.span.start_char))
    {
        return;
    }
    for i in (0..atoms.len().saturating_sub(3)).rev() {
        let [domain, upper, case, ..] = &atoms[i..] else {
            continue;
        };
        if domain.is_locked
            || upper.is_locked
            || case.is_locked
            || !aspect_domain(&domain.surface)
            || !matches!(domain.deprel.as_str(), "compound" | "amod")
            || domain.doc_tok_idx.is_none()
            || upper.doc_tok_idx.is_none()
            || upper.head.is_none()
            || domain.head != upper.doc_tok_idx
            || upper.surface != "上"
            || upper.deprel != "nmod"
            || case.surface != "の"
            || case.deprel != "case"
            || case.head != upper.doc_tok_idx
            || domain.span.end_char != upper.span.start_char
            || upper.span.end_char != case.span.start_char
            || case.span.end_char != atoms[i + 3].span.start_char
            || !atoms
                .iter()
                .any(|head| head.doc_tok_idx == upper.head && head.upos == Some(Upos::Noun))
        {
            continue;
        }
        // Collect only adjacent nominal dependents of the aspect or of a
        // collected modifier. Keep の with the noun it marks.
        let mut start = i;
        while start > 0 {
            let prev = &atoms[start - 1];
            let linked = |a: &Atom| {
                a.head.is_some()
                    && (a.head == upper.doc_tok_idx
                        || atoms[start..=i].iter().any(|b| b.doc_tok_idx == a.head))
            };
            if prev.span.end_char != atoms[start].span.start_char {
                break;
            }
            if prev.upos == Some(Upos::Noun) && prev.deprel == "compound" && linked(prev) {
                start -= 1;
                continue;
            }
            if start >= 2 && prev.surface == "の" && prev.deprel == "case" {
                let noun = &atoms[start - 2];
                if noun.upos == Some(Upos::Noun)
                    && noun.deprel == "nmod"
                    && linked(noun)
                    && prev.head == noun.doc_tok_idx
                    && noun.span.end_char == prev.span.start_char
                {
                    start -= 2;
                    continue;
                }
            }
            // Some tokenizations split a noun and label its final piece
            // obl. Require a contiguous Han compound and a spelling
            // conversion before joining the pieces.
            if start >= 2 && prev.deprel == "obl" && linked(prev) {
                let first = &atoms[start - 2];
                if first.deprel == "compound"
                    && first.head == prev.doc_tok_idx
                    && first.span.end_char == prev.span.start_char
                    && first.upos == Some(Upos::Noun)
                    && prev.upos == Some(Upos::Noun)
                {
                    let word: String = chars[first.span.start_char..prev.span.end_char]
                        .iter()
                        .collect();
                    if word.chars().all(super::is_han)
                        && translate_single_ja_term(&word, None, Some(Upos::Noun)) != word
                    {
                        start -= 2;
                        continue;
                    }
                }
            }
            break;
        }
        if atoms[start..=i + 2].iter().any(|a| a.is_locked)
            || locks.is_some_and(|table| {
                table.locks.iter().any(|lock| {
                    (lock.source_span.start_char < case.span.end_char
                        && atoms[start].span.start_char <= lock.source_span.end_char)
                        || (lock.source_span.end_char <= atoms[start].span.start_char
                            && matches!(
                                chars.get(lock.source_span.end_char..atoms[start].span.start_char),
                                Some([] | ['の'])
                            ))
                })
            })
        {
            continue;
        }
        let Some(mut text) = nominal_text(&atoms[start..=i], chars) else {
            continue;
        };
        text.push_str("方面");
        let mut aspect = upper.clone();
        aspect.span.start_char = atoms[start].span.start_char;
        aspect.surface = text;
        aspect.lemma = None;
        aspect.upos = Some(Upos::Noun);
        aspect.is_locked = true;
        atoms.splice(start..=i + 1, [aspect]);
    }
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    fn translate(source: &str) -> String {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        analyze_and_translate(
            source,
            &options,
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn abstract_aspects_keep_their_predicates_and_polarity() {
        for (source, expected) in [
            (
                "職員は安全上の問題を確認した。",
                "職員確認了安全方面的問題。",
            ),
            (
                "職員は技術上の問題を確認しなかった。",
                "職員沒有確認技術方面的問題。",
            ),
            (
                "職員は法律上の問題を確認します。",
                "職員確認法律方面的問題。",
            ),
            (
                "担当者は工事の安全上の問題を確認しました。",
                "工事的安全方面的問題",
            ),
        ] {
            let output = translate(source);
            assert!(output.contains(expected), "{source}: {output}");
        }
    }

    #[test]
    fn spatial_prefaces_and_quotes_do_not_become_abstract_aspects() {
        for source in [
            "机の上の本を読みました。",
            "机の上に本があります。",
            "屋上で植物に水をやりました。",
            "規定上、職員は申請を確認します。",
            "職員は「安全上の問題」を読みました。",
            "職員は社長の上の人を確認しました。",
        ] {
            let output = translate(source);
            assert!(!output.contains("方面"), "{source}: {output}");
        }
    }

    #[test]
    fn glossary_and_sentence_boundaries_keep_their_owners() {
        use crate::GlossaryEntry;
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (surface, replacement) in [("安全", "指定安全"), ("安全上", "指定領域")] {
            let glossary = TranslationGlossary {
                domain_terms: vec![GlossaryEntry {
                    canonical: surface.to_owned(),
                    surfaces: vec![surface.to_owned()],
                    targets: [(TargetVariant::ZhHant, replacement.to_owned())].into(),
                    ..GlossaryEntry::default()
                }],
                ..TranslationGlossary::new()
            };
            let result = analyze_and_translate(
                "職員は安全上の問題を確認した。",
                &options,
                &glossary,
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                result.target_text.contains(replacement),
                "{surface}: {}",
                result.target_text
            );
            assert!(
                !result.target_text.contains("方面"),
                "{surface}: {}",
                result.target_text
            );
            assert!(
                result
                    .glossary_hits
                    .iter()
                    .any(|hit| hit.canonical == surface)
            );
        }
        for (source, surface, replacement) in [
            ("職員は食品衛生上の問題を確認した。", "食品", "指定食品"),
            ("職員は食品衛生上の問題を確認した。", "食品衛生", "指定衛生"),
            ("職員は食品の衛生上の問題を確認した。", "食品", "指定食品"),
            ("職員は安全上の問題を確認した。", "安全上", "指定領域"),
        ] {
            let glossary = TranslationGlossary {
                domain_terms: vec![GlossaryEntry {
                    canonical: surface.to_owned(),
                    surfaces: vec![surface.to_owned()],
                    targets: [(TargetVariant::ZhHant, replacement.to_owned())].into(),
                    ..GlossaryEntry::default()
                }],
                ..TranslationGlossary::new()
            };
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                result
                    .glossary_hits
                    .iter()
                    .any(|hit| hit.canonical == surface),
                "{source}"
            );
            assert!(
                result.target_text.contains(replacement),
                "{source}: {}",
                result.target_text
            );
            assert!(
                !result.target_text.contains("方面"),
                "{source}: {}",
                result.target_text
            );
        }
        let output = translate("職員は安全上の問題を確認した。机の上に本があります。");
        assert!(output.contains("安全方面的問題"), "{output}");
        assert!(
            output.contains(&translate("机の上に本があります。")),
            "{output}"
        );
        assert!(!translate("三人以上の職員が来ました。").contains("方面"));
    }
    #[test]
    fn compound_domains_keep_their_modifiers() {
        for (source, expected) in [
            (
                "担当者は食品衛生上の問題を確認しました。",
                "食品衛生方面的問題",
            ),
            (
                "職員はシステム運用上の問題を確認した。",
                "系統運用方面的問題",
            ),
            (
                "担当者は建設工事の安全上の問題を確認しました。",
                "建設工事的安全方面的問題",
            ),
            (
                "職員は医療安全上の問題を確認しなかった。",
                "醫療安全方面的問題",
            ),
        ] {
            let output = translate(source);
            assert!(output.contains(expected), "{source}: {output}");
            if source.contains("しなかった") {
                assert!(output.contains("沒有確認"), "{source}: {output}");
            }
        }
    }
}
