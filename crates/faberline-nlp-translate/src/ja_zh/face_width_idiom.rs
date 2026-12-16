//! Resolve 顔が広い when a social domain supplies evidence for the idiom.
use super::{Atom, ClauseDiscourseCtx, Document, Span, Upos, ordinary_quote};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn social_domain(atom: &Atom) -> bool {
    if atom.is_locked || atom.upos != Some(Upos::Noun) {
        return false;
    }
    // Names of social settings, occupations and communities can supply the
    // domain of someone's connections. A bare location alone cannot.
    let word = atom.lemma.as_deref().unwrap_or(&atom.surface);
    word.ends_with("業界")
        || word.ends_with("政界")
        || word.ends_with("学界")
        || word.ends_with("文壇")
        || word.ends_with("芸能界")
        || matches!(
            word,
            "町" | "街"
                | "近所"
                | "商店街"
                | "学校"
                | "職場"
                | "会社"
                | "地域"
                | "地域社会"
                | "地元"
                | "社内"
                | "業種"
                | "職域"
        )
}

// Accept only a simple person subject, its direct modifiers, a time adverb,
// and modifiers of the social domain. Other dependency shapes can carry
// focus or exclusion that the ordinary clause reorder cannot preserve.
fn simple_prefix(atoms: &[Atom], domain_index: usize, predicate: &Atom, chars: &[char]) -> bool {
    let domain = &atoms[domain_index];
    let mut start = domain_index;
    while start > 0 {
        let previous = &atoms[start - 1];
        if !previous.is_locked
            && ["det", "amod", "compound"]
                .iter()
                .any(|relation| linked(previous, relation, domain))
        {
            start -= 1;
        } else if start >= 2
            && previous.surface == "の"
            && !previous.is_locked
            && atoms[start - 2].surface == "地元"
            && !atoms[start - 2].is_locked
            && linked(previous, "case", &atoms[start - 2])
            && linked(&atoms[start - 2], "nmod", domain)
        {
            start -= 2;
        } else {
            break;
        }
    }
    let prefix = &atoms[..start];
    let subject = prefix.iter().enumerate().find(|(i, atom)| {
        linked(atom, "nsubj", predicate)
            && (super::is_person_like_atom(atom)
                || super::direct_prohibition::is_person(atom, chars)
                || matches!(atom.surface.as_str(), "店長" | "記者"))
            && !matches!(atom.surface.as_str(), "誰" | "だれ" | "どなた")
            && prefix.get(i + 1).is_some_and(|case| {
                matches!(case.surface.as_str(), "は" | "が") && linked(case, "case", atom)
            })
    });
    prefix.iter().enumerate().all(|(i, atom)| {
        !atom.is_locked
            && (subject.is_some_and(|(subject_index, subject)| {
                i == subject_index
                    || i == subject_index + 1
                    || (i < subject_index
                        && ["det", "amod"]
                            .iter()
                            .any(|relation| linked(atom, relation, subject)))
            }) || (matches!(
                atom.surface.as_str(),
                "以前" | "まだ" | "昔" | "今" | "かつて"
            ) && linked(atom, "advmod", predicate)))
    })
}

// Keep the original predicate and its dependency index on the replacement.
// The source span covers only the idiom and the verified auxiliaries.
pub(super) fn normalize(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    ctx: &ClauseDiscourseCtx,
) -> Option<Vec<Atom>> {
    if ctx.inside_quote
        || !doc.options.cpu_syntax
        || !doc.options.enrich_morphology
        || ordinary_quote::sentence_touches_quote(ctx.source_chars, doc, sentence)
    {
        return None;
    }
    let sentence_span = doc.segmentation.sentences.get(sentence)?.span;
    let source: String = ctx
        .source_chars
        .get(sentence_span.start_char..sentence_span.end_char)?
        .iter()
        .collect();
    if ["写真", "画像", "横に", "顔幅", "写っ", "写る", "見え"]
        .iter()
        .any(|cue| source.contains(cue))
    {
        return None;
    }
    let locks = ctx.source_locks?;
    for (index, face) in atoms.iter().enumerate() {
        if index < 2 || face.is_locked || face.surface != "顔" {
            continue;
        }
        let Some(case) = atoms.get(index + 1) else {
            continue;
        };
        let Some(adj) = atoms.get(index + 2) else {
            continue;
        };
        if !linked(face, "nsubj", adj)
            || case.surface != "が"
            || !linked(case, "case", face)
            || adj.upos != Some(Upos::Adj)
            || adj.is_locked
            || !matches!(adj.surface.as_str(), "広い" | "広く" | "広かっ")
            || !(matches!(adj.deprel.as_str(), "root" | "advcl")
                || (adj.deprel == "nsubj"
                    && atoms
                        .get(index + 3)
                        .is_some_and(|a| a.surface == "た" && linked(a, "aux", adj))
                    && atoms
                        .get(index + 4)
                        .is_some_and(|a| a.surface == "が" && linked(a, "case", adj))))
        {
            continue;
        }
        // The domain must be attached to this predicate and marked by で or に.
        let mut case_end = index;
        while case_end > 0 && atoms[case_end - 1].surface == "は" {
            case_end -= 1;
        }
        if case_end < 2 {
            continue;
        }
        let domain = &atoms[case_end - 2];
        let marker = &atoms[case_end - 1];
        if !simple_prefix(atoms, case_end - 2, adj, ctx.source_chars) {
            continue;
        }
        if !social_domain(domain)
            || domain.head != adj.doc_tok_idx
            || !matches!(domain.deprel.as_str(), "obl" | "nsubj")
            || !matches!(marker.surface.as_str(), "で" | "に")
            || !linked(marker, "case", domain)
            || atoms[case_end..index]
                .iter()
                .any(|a| a.is_locked || !linked(a, "case", domain))
        {
            continue;
        }
        // A possessive face or an explicit photographic description remains literal.
        if index > 0 && atoms[index - 1].surface == "の" {
            continue;
        }
        if atoms.iter().any(|a| {
            matches!(
                a.surface.as_str(),
                "写真" | "画像" | "横" | "顔幅" | "写る" | "見える"
            )
        }) {
            continue;
        }
        let mut end = index + 3;
        let mut meaning = "人脈很廣";
        let explicit_past = atoms[..index].iter().any(|atom| {
            !atom.is_locked
                && linked(atom, "advmod", adj)
                && matches!(atom.surface.as_str(), "かつて" | "以前" | "昔")
        });
        let mut scoped_limit = false;
        // Keep the uncertainty on the predicate. The outer 限らない
        // governs the complete proposition, including its subject.
        if let [to, topic, limit, negative, ..] = &atoms[end..]
            && adj.deprel == "advcl"
            && to.surface == "と"
            && linked(to, "case", adj)
            && topic.surface == "は"
            && linked(topic, "case", adj)
            && limit.surface == "限ら"
            && limit.deprel == "root"
            && adj.head == limit.doc_tok_idx
            && negative.surface == "ない"
            && linked(negative, "aux", limit)
            && adj.surface == "広い"
            && [to, topic, limit, negative].iter().all(|a| !a.is_locked)
        {
            meaning = "人脈未必很廣";
            end += 4;
            scoped_limit = true;
        }
        if !scoped_limit
            && let Some(aux) = atoms.get(end)
            && !aux.is_locked
            && linked(aux, "aux", adj)
        {
            match aux.surface.as_str() {
                "ない" => {
                    meaning = "人脈不廣";
                    end += 1;
                }
                "なかっ"
                    if atoms.get(end + 1).is_some_and(|past| {
                        !past.is_locked && past.surface == "た" && linked(past, "aux", adj)
                    }) =>
                {
                    meaning = if explicit_past {
                        "人脈不廣"
                    } else {
                        "人脈過去不廣"
                    };
                    end += 2;
                }
                "た" => {
                    meaning = if explicit_past {
                        "人脈很廣"
                    } else {
                        "人脈曾經很廣"
                    };
                    end += 1;
                }
                "らしい" => {
                    meaning = "人脈似乎很廣";
                    end += 1;
                }
                _ => continue,
            }
        }
        if adj.surface == "広く"
            && end == index + 3
            && atoms
                .get(end)
                .is_some_and(|a| !matches!(a.surface.as_str(), "、" | "ので"))
        {
            continue;
        }
        if !scoped_limit
            && atoms
                .get(end)
                .is_some_and(|a| a.surface == "と" && linked(a, "case", adj))
        {
            continue;
        }
        // Leave unhandled inflections and outer questions to the normal path.
        if (adj.surface == "広かっ" && end == index + 3)
            || atoms.get(end).is_some_and(|a| {
                a.head == adj.doc_tok_idx
                    && matches!(a.deprel.as_str(), "aux" | "cop" | "discourse")
            })
        {
            continue;
        }
        if adj.deprel == "nsubj"
            && let Some(contrast) = atoms.get(end)
            && contrast.surface == "が"
            && linked(contrast, "case", adj)
            && !contrast.is_locked
        {
            meaning = if explicit_past {
                "人脈很廣但是"
            } else {
                "人脈曾經很廣但是"
            };
            end += 1;
        }
        if atoms[index..end].iter().any(|a| a.is_locked)
            || atoms[index..end]
                .windows(2)
                .any(|p| p[0].span.end_char != p[1].span.start_char)
        {
            continue;
        }
        let span = Span {
            start_char: face.span.start_char,
            end_char: atoms[end - 1].span.end_char,
        };
        if locks.locks.iter().any(|l| {
            l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
                || l.source_span.start_char < marker.span.end_char
                    && domain.span.start_char < l.source_span.end_char
        }) {
            continue;
        }
        let mut replacement = adj.clone();
        replacement.span = span;
        replacement.surface = meaning.to_owned();
        replacement.lemma = None;
        replacement.is_locked = true;
        if scoped_limit {
            replacement.deprel = "root".to_owned();
            replacement.head = None;
        }
        let shopping_street = domain.surface == "街"
            && case_end >= 3
            && atoms[case_end - 3].surface == "商店"
            && !atoms[case_end - 3].is_locked
            && linked(&atoms[case_end - 3], "compound", domain)
            && atoms[case_end - 3].span.end_char == domain.span.start_char
            && !locks.locks.iter().any(|l| {
                l.source_span.start_char < domain.span.end_char
                    && atoms[case_end - 3].span.start_char < l.source_span.end_char
            });
        let mut result = atoms.to_vec();
        // In this social-domain frame に marks the domain, as で does.
        // Keep the source span and dependency while using the locative reading.
        if domain.surface == "近所" {
            result[case_end - 2].surface = "鄰里".to_owned();
            result[case_end - 2].lemma = None;
            result[case_end - 2].is_locked = true;
        }
        if marker.surface == "に" {
            result[case_end - 1].surface = "で".to_owned();
            result[case_end - 1].lemma = None;
        }
        result.splice(index..end, [replacement]);
        if shopping_street {
            let mut compound = result[case_end - 2].clone();
            compound.span.start_char = result[case_end - 3].span.start_char;
            compound.surface = "商店街".to_owned();
            compound.lemma = None;
            compound.is_locked = true;
            result.splice(case_end - 3..case_end - 1, [compound]);
        }
        return Some(result);
    }
    None
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    fn translate(source: &str, glossary: &TranslationGlossary) -> String {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn explicit_social_domains_preserve_subject_polarity_and_time() {
        let glossary = TranslationGlossary::new();
        for (source, subject, marker) in [
            ("彼はこの町で顔が広い。", "他", "人脈"),
            ("彼女は職場で顔が広くない。", "她", "不"),
            ("父はこの業界で顔が広かった。", "父", "曾經"),
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains(subject), "{source}: {output}");
            assert!(
                output.contains("人脈") || output.contains("認識"),
                "{source}: {output}"
            );
            assert!(output.contains(marker), "{source}: {output}");
        }
    }

    #[test]
    fn shopping_street_keeps_compound_order() {
        let output = translate("彼は商店街に顔が広い。", &TranslationGlossary::new());
        assert!(
            output.contains("商店街") && !output.contains("街商店"),
            "{output}"
        );
    }

    #[test]
    fn complex_subject_and_additive_scopes_keep_the_existing_path() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            ("二人ともこの町で顔が広い。", "臉在這個城鎮跟二人寬廣。"),
            (
                "彼らのうち一人はこの町で顔が広い。",
                "一人臉在這個城鎮他們的家裡寬廣。",
            ),
            ("誰もがこの町で顔が広い。", "誰臉在這個城鎮寬廣。"),
            (
                "すべての人がこの町で顔が広い。",
                "すべて的人臉在這個城鎮寬廣。",
            ),
            ("全ての人がこの町で顔が広い。", "全て的人臉在這個城鎮寬廣。"),
            ("彼もこの町で顔が広い。", "他臉在這個城鎮也寬廣。"),
        ] {
            assert_eq!(translate(source, &glossary), expected, "{source}");
        }
    }

    #[test]
    fn unhandled_quantifier_scopes_keep_the_existing_path() {
        // These are the existing main outputs. They retain known limitations.
        // The idiom rule must not move a quantifier to another constituent.
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "彼だけがこの町で顔が広いとは限らない。",
                "未必他只臉在這個城鎮寬廣。",
            ),
            ("彼だけはこの町で顔が広い。", "他只臉在這個城鎮寬廣。"),
            ("彼女以外はこの町で顔が広い。", "以外面臉在這個城鎮她寬廣。"),
            ("彼ら全員がこの町で顔が広い。", "全員臉在這個城鎮他們寬廣。"),
            ("彼はこの町だけで顔が広い。", "他臉在這個城鎮只寬廣。"),
            ("彼はこの町で顔が広いだけだ。", "他臉在這個城鎮寬廣。"),
            (
                "彼はこの町でしか顔が広くない。",
                "他臉在這個城鎮只有不寬廣。",
            ),
            ("彼女のみが職場で顔が広い。", "她のみ臉在職場寬廣。"),
        ] {
            assert_eq!(translate(source, &glossary), expected, "{source}");
        }
    }

    #[test]
    fn compound_domain_keeps_its_modifier_and_subject() {
        let output = translate(
            "彼女は地元の商店街に顔が広い。",
            &TranslationGlossary::new(),
        );
        assert!(output.contains("她在當地的商店街人脈很廣"), "{output}");
    }

    #[test]
    fn uncertainty_scopes_over_connections() {
        let glossary = TranslationGlossary::new();
        for source in [
            "彼はこの町で顔が広いとは限らない。",
            "彼女は職場で顔が広いとは限らない。",
            "彼がこの町で顔が広いとは限らない。",
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains("人脈未必很廣"), "{source}: {output}");
            assert!(
                !output.contains("未必是他") && !output.contains("未必是她"),
                "{source}: {output}"
            );
        }
    }

    #[test]
    fn unhandled_outer_and_polite_negation_never_become_positive() {
        let glossary = TranslationGlossary::new();
        for source in [
            "彼はこの町で顔が広くありません。",
            "彼はこの町で顔が広いわけではない。",
            "彼はこの町で顔が広くないとは限らない。",
        ] {
            let output = translate(source, &glossary);
            assert!(!output.contains("人脈很廣"), "{source}: {output}");
        }
    }

    #[test]
    fn explicit_past_time_is_not_repeated() {
        let glossary = TranslationGlossary::new();
        for source in [
            "彼女はかつてこの町で顔が広かった。",
            "彼は以前この業界で顔が広かった。",
            "彼女はかつて職場で顔が広くなかった。",
        ] {
            let output = translate(source, &glossary);
            assert!(output.contains("人脈"), "{source}: {output}");
            assert!(
                output.contains("曾經") || output.contains("以前"),
                "{source}: {output}"
            );
            assert!(
                output.matches("曾經").count() <= 1
                    && !(output.contains("以前") && output.contains("曾經"))
                    && !(output.contains("曾經") && output.contains("過去")),
                "{source}: {output}"
            );
        }
        let positive = translate("彼女は職場で顔が広かった。", &glossary);
        assert!(positive.contains("人脈曾經很廣"), "{positive}");
        let negative = translate("彼女は職場で顔が広くなかった。", &glossary);
        assert!(negative.contains("人脈過去不廣"), "{negative}");
        let explicit_negative = translate("彼女はかつて職場で顔が広くなかった。", &glossary);
        assert!(
            explicit_negative.contains("人脈不廣"),
            "{explicit_negative}"
        );
        assert!(
            !explicit_negative.contains("過去不廣"),
            "{explicit_negative}"
        );
        let still = translate("彼女はまだ職場で顔が広くない。", &glossary);
        assert!(
            still.contains("還") && still.contains("人脈不廣"),
            "{still}"
        );
    }

    #[test]
    fn past_negative_preserves_both_polarity_and_time() {
        let output = translate(
            "彼女は職場で顔が広くなかった。",
            &TranslationGlossary::new(),
        );
        assert!(
            output.contains("她")
                && output.contains("人脈")
                && output.contains("不廣")
                && output.contains("過去"),
            "{output}"
        );
    }

    #[test]
    fn domain_and_contrast_keep_their_roles() {
        let glossary = TranslationGlossary::new();
        let neighborhood = translate("父は近所に顔が広い。", &glossary);
        assert!(
            neighborhood.contains("鄰里") || neighborhood.contains("附近"),
            "{neighborhood}"
        );
        let contrast = translate(
            "彼はこの業界で顔が広かったが、転職してから知り合いが減った。",
            &glossary,
        );
        assert!(
            contrast.contains("人脈") && contrast.contains("但"),
            "{contrast}"
        );
    }

    #[test]
    fn literal_ambiguous_and_quoted_faces_keep_their_reading() {
        let glossary = TranslationGlossary::new();
        for source in [
            "彼の顔が横に広く見える。",
            "この写真では顔が広く見える。",
            "彼は顔が大きい。",
            "彼は顔が広い。",
            "「彼はこの町で顔が広い。」",
        ] {
            let output = translate(source, &glossary);
            assert!(
                !output.contains("人脈") && !output.contains("認識很多人"),
                "{source}: {output}"
            );
        }
    }

    #[test]
    fn caller_glossary_keeps_priority() {
        use crate::GlossaryEntry;
        use std::collections::BTreeMap;
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "顔".into(),
            surfaces: vec!["顔".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定面容".into())]),
            ..GlossaryEntry::default()
        });
        let output = translate("彼はこの町で顔が広い。", &glossary);
        assert!(output.contains("指定面容"), "{output}");
        assert!(!output.contains("人脈"), "{output}");
    }
}
