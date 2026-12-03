//! Source-linked rendering for the adopted N2 appearance/installation contrast.

use super::*;

#[derive(Clone)]
struct Node<'a> {
    index: usize,
    surface: String,
    token: &'a Token,
    syntax: &'a faberline_nlp::doc::SyntaxToken,
}

fn nodes<'a>(
    chars: &[char],
    doc: &'a Document,
    sentence: usize,
    atoms: &[Atom],
) -> Option<Vec<Node<'a>>> {
    // CPU syntax is ordered by token id but may omit earlier tokens.
    atoms
        .iter()
        .map(|atom| {
            let index = atom.doc_tok_idx?;
            let token = doc.tokens.get(index)?;
            let syntax_index = doc.syntax.partition_point(|entry| entry.token < index);
            let syntax = doc.syntax.get(syntax_index)?;
            if syntax.token != index
                || syntax.sentence != sentence
                || syntax.span != token.span
                || syntax.head != atom.head
                || syntax.deprel != atom.deprel
                || doc
                    .syntax
                    .get(syntax_index + 1)
                    .is_some_and(|next| next.token == index)
            {
                return None;
            }
            if token.sentence != sentence || token.span != atom.span || atom.is_locked {
                return None;
            }
            let surface = chars
                .get(token.span.start_char..token.span.end_char)?
                .iter()
                .collect();
            Some(Node {
                index,
                surface,
                token,
                syntax,
            })
        })
        .collect()
}

fn one<'a>(all: &'a [Node<'a>], surface: &str) -> Option<&'a Node<'a>> {
    let mut found = all.iter().filter(|node| node.surface == surface);
    let first = found.next()?;
    found.next().is_none().then_some(first)
}

fn one_linked<'a>(
    all: &'a [Node<'a>],
    surface: &str,
    head: usize,
    relation: &str,
) -> Option<&'a Node<'a>> {
    let mut found = all
        .iter()
        .filter(|node| node.surface == surface && linked(node, head, relation));
    let first = found.next()?;
    found.next().is_none().then_some(first)
}

fn linked(node: &Node<'_>, head: usize, relation: &str) -> bool {
    node.syntax.head == Some(head) && node.syntax.deprel == relation
}

fn adjacent(left: &Node<'_>, right: &Node<'_>) -> bool {
    left.token.span.end_char == right.token.span.start_char
}

fn installation_time<'a>(all: &'a [Node<'a>]) -> Option<(&'a Node<'a>, &'static str)> {
    let mut matches = [("先週", "上週"), ("昨日", "昨天"), ("先月", "上個月")]
        .into_iter()
        .filter_map(|(source, target)| one(all, source).map(|node| (node, target)));
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

fn recent_installation<'a>(all: &'a [Node<'a>]) -> Option<(&'a Node<'a>, &'a Node<'a>)> {
    let installed = one(all, "設置")?;
    let predicate = all.iter().find(|node| {
        node.index == installed.syntax.head.unwrap_or(usize::MAX)
            && node.token.upos == Some(Upos::Verb)
            && node.token.lemma.as_deref() == Some("する")
            && (node.syntax.deprel == "root" && node.syntax.head.is_none()
                || node.syntax.deprel == "nsubj"
                    && node
                        .syntax
                        .head
                        .and_then(|head| all.iter().find(|candidate| candidate.index == head))
                        .is_some_and(|head| {
                            head.surface == "多い"
                                && head.syntax.deprel == "root"
                                && head.syntax.head.is_none()
                        }))
    })?;
    if installed.token.upos != Some(Upos::Noun) || !linked(installed, predicate.index, "obl") {
        return None;
    }
    let (week, _) = installation_time(all)?;
    let just = one(all, "ばかり")?;
    let copula = one(all, "だ")?;
    if week.token.upos != Some(Upos::Adv)
        || !linked(week, predicate.index, "advmod")
        || just.token.upos != Some(Upos::Part)
        || !linked(just, predicate.index, "discourse")
        || copula.token.upos != Some(Upos::Aux)
        || !linked(copula, predicate.index, "aux")
    {
        return None;
    }
    let passive = one(all, "れ")?;
    let past = one(all, "た")?;
    let sa = one(all, "さ")?;
    if sa.index != predicate.index
        || !linked(passive, predicate.index, "aux")
        || !linked(past, predicate.index, "aux")
        || !(adjacent(installed, sa)
            && adjacent(sa, passive)
            && adjacent(passive, past)
            && adjacent(past, just)
            && adjacent(just, copula))
    {
        return None;
    }
    Some((installed, predicate))
}

struct Sign<'a> {
    head: &'a Node<'a>,
    compound: &'a Node<'a>,
    target: &'static str,
}

fn sign_topic<'a>(all: &'a [Node<'a>]) -> Option<Sign<'a>> {
    let sign = one(all, "板")?;
    let compound = ["案内", "看"].into_iter().find_map(|word| one(all, word))?;
    let target = match compound.surface.as_str() {
        "案内" => "指示牌",
        // Existing verb-sense rendering maps 看板 to 招牌.
        "看" => "招牌",
        _ => return None,
    };
    let new = one(all, "新しい")?;
    one_linked(all, "は", sign.index, "case")?;
    if sign.token.upos != Some(Upos::Noun)
        || compound.token.upos != Some(Upos::Noun)
        || new.token.upos != Some(Upos::Adj)
        || !linked(compound, sign.index, "compound")
        || !linked(new, sign.index, "amod")
    {
        return None;
    }
    Some(Sign {
        head: sign,
        compound,
        target,
    })
}

fn closed_sentence(
    chars: &[char],
    doc: &Document,
    sentence: usize,
    all: &[Node<'_>],
    roles: (&[usize], &[usize]),
    clause_ids: [usize; 2],
    final_head: usize,
) -> bool {
    let (first_roles, second_roles) = roles;
    let Some(sentence_span) = doc.segmentation.sentences.get(sentence).map(|s| s.span) else {
        return false;
    };
    let Some(sentence_text) = chars.get(sentence_span.start_char..sentence_span.end_char) else {
        return false;
    };
    let opaque_free = doc.segmentation.opaque.iter().all(|opaque| {
        opaque.span.start_char >= sentence_span.end_char
            || opaque.span.end_char <= sentence_span.start_char
    });
    let Some(first) = doc.segmentation.clauses.get(clause_ids[0]) else {
        return false;
    };
    let Some(second) = doc.segmentation.clauses.get(clause_ids[1]) else {
        return false;
    };
    let punct = all
        .iter()
        .filter(|node| node.token.upos == Some(Upos::Punct));
    let puncts: Vec<&Node<'_>> = punct.collect();
    let has_one_comma_and_final_stop = puncts.len() == 2
        && puncts[0].surface == "、"
        && puncts[1].surface == "。"
        && puncts[0].token.span.start_char == first.span.end_char
        && puncts[0].token.span.end_char == second.span.start_char
        && puncts[1].token.span.end_char == sentence_span.end_char
        && linked(puncts[1], final_head, "punct");
    let roles_cover = first_roles.len() + second_roles.len() + 2 == all.len()
        && all.iter().all(|node| {
            let first_count = first_roles.iter().filter(|&&id| id == node.index).count();
            let second_count = second_roles.iter().filter(|&&id| id == node.index).count();
            let punctuation_count = puncts.iter().filter(|p| p.index == node.index).count();
            first_count + second_count + punctuation_count == 1
                && (first_count == 0
                    || (node.token.span.start_char >= first.span.start_char
                        && node.token.span.end_char <= first.span.end_char))
                && (second_count == 0
                    || (node.token.span.start_char >= second.span.start_char
                        && node.token.span.end_char <= second.span.end_char))
        })
        && all
            .first()
            .is_some_and(|node| node.token.span.start_char == sentence_span.start_char)
        && all
            .last()
            .is_some_and(|node| node.token.span.end_char == sentence_span.end_char)
        && all.windows(2).all(|pair| adjacent(&pair[0], &pair[1]));
    let two_clause_cover = first.sentence == sentence
        && second.sentence == sentence
        && first.span.start_char == sentence_span.start_char
        && first.span.end_char
            == puncts
                .first()
                .map_or(usize::MAX, |p| p.token.span.start_char)
        && second.span.start_char == puncts.first().map_or(usize::MAX, |p| p.token.span.end_char)
        && second.span.end_char == sentence_span.end_char;
    opaque_free
        && !sentence_text.is_empty()
        && roles_cover
        && has_one_comma_and_final_stop
        && two_clause_cover
}

fn clauses(doc: &Document, sentence: usize) -> Option<[usize; 2]> {
    let found: Vec<usize> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, clause)| clause.sentence == sentence)
        .map(|(index, _)| index)
        .collect();
    let [first, second] = found.as_slice() else {
        return None;
    };
    Some([*first, *second])
}

fn aligned(
    doc: &Document,
    sentence: usize,
    clause_ids: [usize; 2],
    first: &str,
    second: &str,
) -> Option<(String, Vec<ClauseAlignment>)> {
    let first_clause = doc.segmentation.clauses.get(clause_ids[0])?;
    let second_clause = doc.segmentation.clauses.get(clause_ids[1])?;
    if first_clause.sentence != sentence || second_clause.sentence != sentence {
        return None;
    }
    let text = format!("{first}，{second}");
    let first_end = first.chars().count();
    let all_end = text.chars().count();
    Some((
        text,
        vec![
            ClauseAlignment {
                clause: clause_ids[0],
                sentence,
                source_span: first_clause.span,
                target_span: Span {
                    start_char: 0,
                    end_char: first_end,
                },
            },
            ClauseAlignment {
                clause: clause_ids[1],
                sentence,
                source_span: second_clause.span,
                target_span: Span {
                    start_char: first_end + 1,
                    end_char: all_end,
                },
            },
        ],
    ))
}

/// Render adopted D09 (appearance vs recent installation) or D10 (recent
/// installation vs actual surface scratches) only when every source relation
/// is present. Any lock, quotation, Han-Simplified request, or unmatched parse
/// falls through to the normal renderer.
pub(super) fn render(
    chars: &[char],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    target: TargetVariant,
    atoms: &[Atom],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let sentence_span = doc.segmentation.sentences.get(sentence)?.span;
    if target != TargetVariant::ZhHant {
        return None;
    }
    if locks.locks.iter().any(|lock| {
        lock.source_span.start_char < sentence_span.end_char
            && sentence_span.start_char < lock.source_span.end_char
    }) {
        return None;
    }
    let all = nodes(chars, doc, sentence, atoms)?;
    let sign = sign_topic(&all)?;
    let (installed, install_predicate) = recent_installation(&all)?;
    let (week, time_text) = installation_time(&all)?;
    let clause_ids = clauses(doc, sentence)?;

    let appearance = one(&all, "古く");
    if let Some(old_look) = appearance {
        let see = one(&all, "見える")?;
        let contrast = one(&all, "が")?;
        let comma = one(&all, "、")?;
        if old_look.token.upos != Some(Upos::Adv)
            || !linked(old_look, see.index, "advmod")
            || see.token.upos != Some(Upos::Verb)
            || !linked(sign.head, see.index, "nsubj")
            || !linked(contrast, see.index, "case")
            || !linked(comma, see.index, "punct")
            || !linked(week, install_predicate.index, "advmod")
            || installed.token.span.start_char <= see.token.span.start_char
        {
            return None;
        }
        // The parser's 見える→する subject edge is not a semantic coreference.
        // Render each clause independently; no omitted actor or patient is invented.
        let first_roles = [
            one(&all, "新しい")?.index,
            sign.compound.index,
            sign.head.index,
            one_linked(&all, "は", sign.head.index, "case")?.index,
            old_look.index,
            see.index,
            contrast.index,
        ];
        let second_roles = [
            week.index,
            installed.index,
            install_predicate.index,
            one(&all, "れ")?.index,
            one(&all, "た")?.index,
            one(&all, "ばかり")?.index,
            one(&all, "だ")?.index,
        ];
        if !closed_sentence(
            chars,
            doc,
            sentence,
            &all,
            (&first_roles, &second_roles),
            clause_ids,
            install_predicate.index,
        ) {
            return None;
        }
        if ordinary_quote::sentence_touches_quote(chars, doc, sentence)
            || ordinary_quote::prefix_touches_quote(chars, doc, 0, sentence_span.start_char)
        {
            return None;
        }
        return aligned(
            doc,
            sentence,
            clause_ids,
            &format!("這面新{}看起來很舊", sign.target),
            &format!("但其實是{time_text}才設置的。"),
        );
    }

    let surface = one(&all, "表面")?;
    let ni = one(&all, "に")?;
    let topic = one_linked(&all, "は", surface.index, "case")?;
    let scratches = one(&all, "傷")?;
    let ga = one_linked(&all, "が", scratches.index, "case")?;
    let many = one(&all, "多い")?;
    let contrast = one_linked(&all, "が", install_predicate.index, "case")?;
    let comma = one(&all, "、")?;
    if !linked(sign.head, install_predicate.index, "nsubj")
        || ni.surface != "に"
        || topic.surface != "は"
        || !linked(ni, surface.index, "case")
        || !linked(surface, many.index, "nsubj")
        || scratches.token.upos != Some(Upos::Noun)
        || !linked(scratches, many.index, "nsubj")
        || !linked(ga, scratches.index, "case")
        || many.token.upos != Some(Upos::Adj)
        || many.syntax.deprel != "root"
        || !linked(contrast, install_predicate.index, "case")
        || !linked(comma, install_predicate.index, "punct")
        || !linked(week, install_predicate.index, "advmod")
    {
        return None;
    }
    // Surface and scratches are a standalone assertion; do not infer an owner.
    let first_roles = [
        one(&all, "新しい")?.index,
        sign.compound.index,
        sign.head.index,
        one_linked(&all, "は", sign.head.index, "case")?.index,
        week.index,
        installed.index,
        install_predicate.index,
        one(&all, "れ")?.index,
        one(&all, "た")?.index,
        one(&all, "ばかり")?.index,
        one(&all, "だ")?.index,
        contrast.index,
    ];
    let second_roles = [
        surface.index,
        ni.index,
        topic.index,
        scratches.index,
        ga.index,
        many.index,
    ];
    if !closed_sentence(
        chars,
        doc,
        sentence,
        &all,
        (&first_roles, &second_roles),
        clause_ids,
        many.index,
    ) {
        return None;
    }
    if ordinary_quote::sentence_touches_quote(chars, doc, sentence)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, sentence_span.start_char)
    {
        return None;
    }
    aligned(
        doc,
        sentence,
        clause_ids,
        &format!("新的{}雖然是{time_text}才設置的", sign.target),
        "表面卻有不少傷痕。",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use faberline_nlp::doc::{Opaque, OpaqueKind, Options, analyze_document_all_layers};

    fn render_source(
        source: &str,
        target: TargetVariant,
        locks: &SpanLockTable,
    ) -> Option<(String, Vec<ClauseAlignment>)> {
        let doc = analyze_document_all_layers(
            source,
            &Options {
                cpu_syntax: true,
                enrich_morphology: true,
                ..Options::default()
            },
        );
        let chars: Vec<char> = source.chars().collect();
        let tokens: Vec<_> = doc.tokens.iter().filter(|t| t.sentence == 0).collect();
        let atoms = normalized_sentence_atoms(0, &chars, &doc, &tokens, locks);
        render(&chars, &doc, 0, locks, target, &atoms)
    }

    fn render_at_sentence(
        source: &str,
        needle: &str,
        locks: &SpanLockTable,
    ) -> Option<(String, Vec<ClauseAlignment>)> {
        let doc = analyze_document_all_layers(
            source,
            &Options {
                cpu_syntax: true,
                enrich_morphology: true,
                ..Options::default()
            },
        );
        let sentence = doc.segmentation.sentences.iter().position(|sentence| {
            source
                .chars()
                .skip(sentence.span.start_char)
                .take(sentence.span.end_char - sentence.span.start_char)
                .collect::<String>()
                .contains(needle)
        })?;
        render(
            &source.chars().collect::<Vec<_>>(),
            &doc,
            sentence,
            locks,
            TargetVariant::ZhHant,
            &normalized_sentence_atoms(
                sentence,
                &source.chars().collect::<Vec<_>>(),
                &doc,
                &doc.tokens
                    .iter()
                    .filter(|t| t.sentence == sentence)
                    .collect::<Vec<_>>(),
                locks,
            ),
        )
    }

    #[test]
    fn adopted_appearance_and_recent_installation_are_separately_aligned() {
        let source = "新しい案内板は古く見えるが、先週設置されたばかりだ。";
        let (output, alignment) =
            render_source(source, TargetVariant::ZhHant, &SpanLockTable::new()).unwrap();
        assert_eq!(output, "這面新指示牌看起來很舊，但其實是上週才設置的。");
        assert_eq!(alignment.len(), 2);
        assert_eq!(
            alignment[0].source_span,
            Span {
                start_char: 0,
                end_char: 13
            }
        );
        assert_eq!(
            alignment[1].source_span,
            Span {
                start_char: 14,
                end_char: 26
            }
        );
        assert_eq!(
            alignment[0].target_span,
            Span {
                start_char: 0,
                end_char: 11
            }
        );
        assert_eq!(
            alignment[1].target_span,
            Span {
                start_char: 12,
                end_char: 23
            }
        );
    }

    #[test]
    fn adopted_scratches_are_asserted_without_inferred_damage() {
        let source = "新しい案内板は先週設置されたばかりだが、表面には傷が多い。";
        let (output, alignment) =
            render_source(source, TargetVariant::ZhHant, &SpanLockTable::new()).unwrap();
        assert_eq!(output, "新的指示牌雖然是上週才設置的，表面卻有不少傷痕。");
        assert_eq!(alignment.len(), 2);
        assert_eq!(
            alignment[0].source_span,
            Span {
                start_char: 0,
                end_char: 19
            }
        );
        assert_eq!(
            alignment[1].source_span,
            Span {
                start_char: 20,
                end_char: 29
            }
        );
    }

    #[test]
    fn known_signboard_variant_uses_the_same_closed_role_frame() {
        let d09 = "新しい看板は古く見えるが、先週設置されたばかりだ。";
        let (output, alignment) =
            render_source(d09, TargetVariant::ZhHant, &SpanLockTable::new()).unwrap();
        assert_eq!(output, "這面新招牌看起來很舊，但其實是上週才設置的。");
        assert_eq!(alignment.len(), 2);

        let d10 = "新しい看板は先週設置されたばかりだが、表面には傷が多い。";
        let (output, alignment) =
            render_source(d10, TargetVariant::ZhHant, &SpanLockTable::new()).unwrap();
        assert_eq!(output, "新的招牌雖然是上週才設置的，表面卻有不少傷痕。");
        assert_eq!(alignment.len(), 2);
    }

    #[test]
    fn varied_time_and_noun_follow_the_same_roles() {
        for (source, expected) in [
            (
                "新しい看板は古く見えるが、昨日設置されたばかりだ。",
                "這面新招牌看起來很舊，但其實是昨天才設置的。",
            ),
            (
                "新しい案内板は先月設置されたばかりだが、表面には傷が多い。",
                "新的指示牌雖然是上個月才設置的，表面卻有不少傷痕。",
            ),
        ] {
            assert_eq!(
                render_source(source, TargetVariant::ZhHant, &SpanLockTable::new())
                    .unwrap()
                    .0,
                expected
            );
        }
    }

    #[test]
    fn full_translation_source_modes_match() {
        for source in [
            "新しい案内板は古く見えるが、先週設置されたばかりだ。",
            "新しい案内板は先週設置されたばかりだが、表面には傷が多い。",
        ] {
            let mut options = crate::TranslateOptions::new(TargetVariant::ZhHant);
            let automatic = crate::analyze_and_translate(
                source,
                &options,
                &crate::TranslationGlossary::new(),
                None,
                faberline_nlp::doc::model::Backend::Onnx,
            )
            .unwrap();
            options.source_hint = Some(TargetVariant::Ja);
            let explicit = crate::analyze_and_translate(
                source,
                &options,
                &crate::TranslationGlossary::new(),
                None,
                faberline_nlp::doc::model::Backend::Onnx,
            )
            .unwrap();
            assert_eq!(
                serde_json::to_value(&automatic).unwrap(),
                serde_json::to_value(&explicit).unwrap()
            );
            assert!(automatic.target_text.contains("上週才設置"));
        }
    }

    #[test]
    fn rejects_actual_age_and_missing_recentness_marker() {
        assert!(
            render_source(
                "新しい案内板は古いが、先週設置されたばかりだ。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は古く見えるが、先週設置された。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は古く見えるが、十年前に設置されたばかりだ。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は古く見えるが、先々週設置されたばかりだ。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は古く見えるが、別の看板は先週設置されたばかりだ。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は古く見えないが、先週設置されたばかりだ。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
    }

    #[test]
    fn rejects_different_surface_facts_and_incomplete_argument_links() {
        assert!(
            render_source(
                "新しい案内板は先週設置されたばかりだが、表面は汚れている。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は先週設置されたばかりだが、表面には傷がある。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は先週設置されたばかりだが、案内板の表面には傷が多い。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は先週設置されたばかりだが、表面には傷がない。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        assert!(
            render_source(
                "新しい案内板は先週設置されていないが、表面には傷が多い。",
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
    }

    #[test]
    fn quote_glossary_and_simplified_chinese_are_left_to_the_caller() {
        let source = "新しい案内板は古く見えるが、先週設置されたばかりだ。";
        assert!(
            render_source(
                &format!("「{source}」"),
                TargetVariant::ZhHant,
                &SpanLockTable::new()
            )
            .is_none()
        );
        let lock = SpanLockTable::build(vec![(
            1,
            Span {
                start_char: 0,
                end_char: 3,
            },
            "新牌".into(),
            LockOrigin::Glossary {
                canonical: "新しい".into(),
                kind: GlossaryKind::DomainTerm,
            },
            true,
        )]);
        assert!(render_source(source, TargetVariant::ZhHant, &lock).is_none());
        assert!(render_source(source, TargetVariant::ZhHans, &SpanLockTable::new()).is_none());
    }

    #[test]
    fn sparse_prior_syntax_is_allowed_and_duplicate_current_syntax_is_rejected() {
        let source = "猫。新しい案内板は古く見えるが、先週設置されたばかりだ。";
        let chars: Vec<char> = source.chars().collect();
        let mut doc = analyze_document_all_layers(
            source,
            &Options {
                cpu_syntax: true,
                enrich_morphology: true,
                ..Options::default()
            },
        );
        let sentence = 1;
        let first_current = doc
            .syntax
            .iter()
            .position(|edge| edge.sentence == sentence)
            .unwrap();
        assert!(first_current > 0);
        doc.syntax.remove(0);
        let locks = SpanLockTable::new();
        let make_atoms = |doc: &Document| {
            let tokens: Vec<_> = doc
                .tokens
                .iter()
                .filter(|token| token.sentence == sentence)
                .collect();
            normalized_sentence_atoms(sentence, &chars, doc, &tokens, &locks)
        };
        let atoms = make_atoms(&doc);
        let rendered = render(
            &chars,
            &doc,
            sentence,
            &locks,
            TargetVariant::ZhHant,
            &atoms,
        )
        .unwrap();
        assert_eq!(rendered.0, "這面新指示牌看起來很舊，但其實是上週才設置的。");
        let current = doc
            .syntax
            .iter()
            .position(|edge| edge.sentence == sentence)
            .unwrap();
        doc.syntax.insert(current, doc.syntax[current].clone());
        let atoms = make_atoms(&doc);
        assert!(
            render(
                &chars,
                &doc,
                sentence,
                &locks,
                TargetVariant::ZhHant,
                &atoms
            )
            .is_none()
        );
    }

    #[test]
    fn cross_line_quote_and_opaque_span_are_never_specialized() {
        let quoted =
            "前文「引文開始。\n新しい案内板は古く見えるが、先週設置されたばかりだ。\n引文結束。」";
        assert!(render_at_sentence(quoted, "新しい案内板", &SpanLockTable::new()).is_none());

        let source = "新しい案内板は古く見えるが、先週設置されたばかりだ。";
        let mut doc = analyze_document_all_layers(
            source,
            &Options {
                cpu_syntax: true,
                enrich_morphology: true,
                ..Options::default()
            },
        );
        doc.segmentation.opaque.push(Opaque {
            kind: OpaqueKind::Citation,
            span: Span {
                start_char: 4,
                end_char: 5,
            },
        });
        assert!(
            render(
                &source.chars().collect::<Vec<_>>(),
                &doc,
                0,
                &SpanLockTable::new(),
                TargetVariant::ZhHant,
                &normalized_sentence_atoms(
                    0,
                    &source.chars().collect::<Vec<_>>(),
                    &doc,
                    &doc.tokens
                        .iter()
                        .filter(|t| t.sentence == 0)
                        .collect::<Vec<_>>(),
                    &SpanLockTable::new()
                ),
            )
            .is_none()
        );
    }
}
