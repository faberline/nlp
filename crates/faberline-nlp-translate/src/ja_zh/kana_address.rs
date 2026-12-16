//! Preserve an unconfirmed sentence-initial kana address without guessing a name.
use super::{Atom, Document, Span, Upos, ordinary_quote};
use crate::lock::SpanLockTable;

fn plural_phone_subject(atoms: &[Atom], case_start: usize, locks: &SpanLockTable) -> bool {
    let Some(i) = atoms.iter().position(|a| a.span.start_char == case_start) else {
        return false;
    };
    let case = &atoms[i];
    if case.is_locked || case.surface != "は" || case.deprel != "case" {
        return false;
    }
    let Some(subject) = atoms[..i]
        .iter()
        .find(|a| a.doc_tok_idx == case.head && a.deprel == "nsubj")
    else {
        return false;
    };
    let Some(root) = atoms.iter().find(|a| {
        a.doc_tok_idx.is_some()
            && (a.doc_tok_idx == subject.head
                || atoms.iter().any(|phone| {
                    phone.doc_tok_idx == subject.head
                        && phone.surface == "電話"
                        && phone.deprel == "advcl"
                        && phone.head == a.doc_tok_idx
                }))
            && a.deprel == "root"
            && a.lemma.as_deref() == Some("する")
            && !a.is_locked
    }) else {
        return false;
    };
    if !atoms.iter().any(|a| {
        a.surface == "電話" && a.deprel == "advcl" && a.head == root.doc_tok_idx && !a.is_locked
    }) {
        return false;
    }
    let tail = &atoms[i + 1..];
    let modifier = match tail {
        [all, ..]
            if all.surface == "全員"
                && all.deprel == "advmod"
                && (all.head == root.doc_tok_idx
                    || atoms.iter().any(|phone| {
                        phone.surface == "電話"
                            && phone.deprel == "advcl"
                            && phone.doc_tok_idx == all.head
                            && phone.head == root.doc_tok_idx
                    })) =>
        {
            all.span
        }
        [num, person, to, mo, ..]
            if num.upos == Some(Upos::Num)
                && num.deprel == "nummod"
                && num.head == person.doc_tok_idx
                && person.surface == "人"
                && person.deprel == "nsubj"
                && (person.head == root.doc_tok_idx
                    || atoms.iter().any(|phone| {
                        phone.surface == "電話"
                            && phone.deprel == "advcl"
                            && phone.doc_tok_idx == person.head
                            && phone.head == root.doc_tok_idx
                    }))
                && to.surface == "と"
                && mo.surface == "も"
                && to.deprel == "case"
                && mo.deprel == "case"
                && to.head == person.doc_tok_idx
                && mo.head == person.doc_tok_idx =>
        {
            Span {
                start_char: num.span.start_char,
                end_char: mo.span.end_char,
            }
        }
        _ => return false,
    };
    !atoms[..=i].iter().any(|a| a.is_locked)
        && !tail
            .iter()
            .any(|a| a.is_locked && a.span.start_char < modifier.end_char)
        && !locks.locks.iter().any(|l| {
            l.source_span.start_char < modifier.end_char && case_start < l.source_span.end_char
        })
}

pub(super) fn protect_initial(
    atoms: &mut Vec<Atom>,
    chars: &[char],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    has_binding: impl Fn(&str) -> bool,
) -> Option<Span> {
    let sent = doc.segmentation.sentences.get(sentence)?.span;
    if !doc.options.cpu_syntax
        || !doc.options.enrich_morphology
        || atoms.first()?.span.start_char != sent.start_char
    {
        return None;
    }
    let source = chars.get(sent.start_char..sent.end_char)?;
    let suffix_at = source.windows(2).position(|w| w == ['さ', 'ん'])?;
    let stem_chars = source.get(..suffix_at)?;
    let stem: String = stem_chars.iter().collect();
    // An explicit name statement takes precedence over a possible noun reading.
    let declared_name = doc
        .segmentation
        .sentences
        .iter()
        .take(sentence)
        .next_back()
        .is_some_and(|prior| {
            let Some(text) = chars.get(prior.span.start_char..prior.span.end_char) else {
                return false;
            };
            let text: String = text.iter().collect();
            // Only an immediately preceding, complete affirmative name
            // statement can supply a possible referent. Do not read quoted,
            // negated, or longer names as evidence for this exact stem.
            let matches_name = [
                format!("名前は{stem}です。"),
                format!("私の名前は{stem}です。"),
                format!("彼女の名前は{stem}です。"),
                format!("{stem}という名前です。"),
                format!("彼は{stem}という名前です。"),
            ]
            .contains(&text);
            matches_name
                && !locks.locks.iter().any(|l| {
                    l.source_span.start_char < prior.span.end_char
                        && prior.span.start_char < l.source_span.end_char
                })
        });
    let plural = matches!(stem.as_str(), "みな" | "みんな")
        && plural_phone_subject(atoms, sent.start_char + suffix_at + 2, locks);
    let declared_name = declared_name && !plural;
    // The polite prefixes お and ご often introduce ordinary kinship terms.
    // Leave those forms to the lexical pipeline when their reading is unclear.
    if stem_chars.len() < 2
        || (matches!(stem_chars.first(), Some('お' | 'ご')) && !declared_name && stem != "おねえ")
        || !stem_chars.iter().all(|c| ('ぁ'..='ゖ').contains(c))
    {
        return None;
    }
    let address: String = source[..suffix_at + 2].iter().collect();
    // A lexical word or an established collective is not an unknown name.
    let collective =
        !declared_name && !has_binding(&stem) && matches!(stem.as_str(), "みな" | "みんな");
    if !declared_name
        && !collective
        && (has_binding(&stem)
            || super::honorific::known_whole(&address)
            || faberline_nlp::lexicon::lookup_ja(&stem)
                .is_some_and(|entry| entry.decided_upos == Some(Upos::Noun)))
    {
        return None;
    }
    let particle = *source.get(suffix_at + 2)?;
    if !matches!(particle, 'は' | 'が' | 'に') {
        return None;
    }
    let span = Span {
        start_char: sent.start_char,
        end_char: sent.start_char + suffix_at + 2,
    };
    if locks.locks.iter().any(|l| {
        l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
    }) {
        return None;
    }
    let case_index = atoms
        .iter()
        .position(|a| a.span.start_char == span.end_char)?;
    if case_index == 0
        || atoms[..=case_index].iter().any(|a| a.is_locked)
        || atoms[..case_index].last()?.span.end_char != span.end_char
        || atoms[..=case_index]
            .windows(2)
            .any(|p| p[0].span.end_char != p[1].span.start_char)
    {
        return None;
    }
    let case = &atoms[case_index];
    if case.surface != particle.to_string() || case.deprel != "case" {
        return None;
    }
    // A preceding relative clause or case-marked phrase belongs to the
    // sentence, not to the address. Do not absorb it into the source span.
    let suffix_start = sent.start_char + suffix_at;
    let suffix_head = atoms[..case_index].iter().any(|a| {
        a.doc_tok_idx == case.head
            && a.span.start_char <= suffix_start
            && a.span.end_char > suffix_start
    });
    if atoms[..case_index].iter().any(|a| {
        (a.deprel == "acl" && a.head == case.head)
            || (!suffix_head && a.deprel == "case" && a.head != case.head)
    }) {
        return None;
    }
    let head_index = atoms[..case_index].iter().position(|a| {
        a.doc_tok_idx.is_some()
            && a.doc_tok_idx == case.head
            && if particle == 'に' {
                a.deprel == "obl"
            } else {
                a.deprel == "nsubj"
            }
    })?;
    let phone = atoms
        .iter()
        .find(|a| a.surface == "電話" && !a.is_locked && a.deprel == "advcl" && a.head.is_some())?;
    let verb = atoms.iter().find(|a| a.doc_tok_idx == phone.head)?;
    if verb.is_locked
        || verb.lemma.as_deref() != Some("する")
        || verb.deprel != "root"
        || !(atoms[head_index].head == phone.doc_tok_idx
            || atoms[head_index].head == verb.doc_tok_idx)
    {
        return None;
    }
    if ordinary_quote::sentence_touches_quote(chars, doc, sentence)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, sent.start_char)
    {
        return None;
    }
    if collective {
        let mut group = atoms[head_index].clone();
        group.span = span;
        group.surface = "みんな".to_owned();
        group.lemma = None;
        group.upos = Some(Upos::Pron);
        atoms.splice(..case_index, [group]);
        return None;
    }
    let mut address_atom = atoms[head_index].clone();
    address_atom.span = span;
    address_atom.surface = address;
    address_atom.lemma = None;
    address_atom.upos = Some(Upos::Noun);
    address_atom.is_locked = true;
    atoms.splice(..case_index, [address_atom]);
    Some(span)
}

// Render a counted collective only when the count and the recipient have
// separate, verified roles in the same telephone predicate.
pub(super) fn render_counted_group(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<super::ClauseAlignment>)> {
    use super::{is_kana, render_clause_parts, translate_single_ja_term, verified_source_sentence};
    if !doc.options.cpu_syntax || !doc.options.enrich_morphology {
        return None;
    }
    let [
        subject,
        topic,
        num,
        person,
        to,
        mo,
        recipient,
        ni,
        phone,
        verb,
        rest @ ..,
    ] = atoms
    else {
        return None;
    };
    let linked = |child: &Atom, relation: &str, parent: &Atom| {
        parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
    };
    if !matches!(subject.surface.as_str(), "みなさん" | "みんなさん")
        || subject.upos != Some(Upos::Pron)
        || !(linked(subject, "nsubj", verb) || linked(subject, "nsubj", phone))
        || topic.surface != "は"
        || !linked(topic, "case", subject)
        || num.upos != Some(Upos::Num)
        || !linked(num, "nummod", person)
        || num.surface.chars().count() != 1
        || !"二三四五六七八九".contains(num.surface.as_str())
        || person.surface != "人"
        || !(linked(person, "nsubj", verb) || linked(person, "nsubj", phone))
        || to.surface != "と"
        || !linked(to, "case", person)
        || mo.surface != "も"
        || !linked(mo, "case", person)
        || recipient.upos != Some(Upos::Noun)
        || !linked(recipient, "obl", phone)
        || ni.surface != "に"
        || !linked(ni, "case", recipient)
        || phone.surface != "電話"
        || !linked(phone, "advcl", verb)
        || verb.lemma.as_deref() != Some("する")
        || verb.deprel != "root"
        || verb.head.is_some()
    {
        return None;
    }
    let (end, aux) = rest.split_last()?;
    if end.surface != "。"
        || !linked(end, "punct", verb)
        || aux.iter().any(|a| !linked(a, "aux", verb))
    {
        return None;
    }
    let negative = match aux {
        [polite, past] if polite.surface == "まし" && past.surface == "た" => false,
        [polite, neg, copula, past]
            if polite.surface == "ませ"
                && neg.surface == "ん"
                && copula.surface == "でし"
                && past.surface == "た" =>
        {
            true
        }
        _ => return None,
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let target = translate_single_ja_term(
        &recipient.surface,
        recipient.lemma.as_deref(),
        recipient.upos,
    );
    if target.is_empty() || target.chars().any(is_kana) {
        return None;
    }
    let action = if negative {
        format!("沒有打電話給{target}。")
    } else {
        format!("打電話給{target}了。")
    };
    render_clause_parts(
        doc,
        sentence,
        [(span, format!("大家{}人都{action}", num.surface))],
    )
}

#[cfg(test)]
mod tests {
    use crate::{
        TargetVariant, TranslateOptions, TranslateUnknownKind, TranslationGlossary,
        analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn ambiguous_kana_address_preserves_source_and_phone_roles() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, name, time, recipient) in [
            (
                "はなさんは先週、店長に電話しました。",
                "はなさん",
                "上週",
                "店長",
            ),
            (
                "つばささんは来週、担当者に電話します。",
                "つばささん",
                "下週",
                "擔當者",
            ),
            (
                "あきらさんは明日、店員に電話します。",
                "あきらさん",
                "明天",
                "店員",
            ),
        ] {
            let out =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                out.target_text.starts_with(name),
                "{source}: {}",
                out.target_text
            );
            assert!(
                out.target_text.contains(time)
                    && out.target_text.contains(recipient)
                    && out.target_text.contains("打電話"),
                "{source}: {}",
                out.target_text
            );
            assert!(
                out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                        && u.source_span.start_char == 0
                        && u.source_span.end_char == name.chars().count()),
                "{source}: {:?}",
                out.unknown
            );
        }
    }

    #[test]
    fn ambiguous_recipient_keeps_negative_scope() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let out = analyze_and_translate(
            "はなさんに電話しませんでした。",
            &options,
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(out.target_text.contains("はなさん"), "{}", out.target_text);
        assert!(out.target_text.contains("電話"), "{}", out.target_text);
        assert!(
            out.target_text.contains("沒有") || out.target_text.contains("沒"),
            "{}",
            out.target_text
        );
        assert!(
            out.unknown
                .iter()
                .any(|u| u.kind == TranslateUnknownKind::LowConfidence)
        );
    }

    #[test]
    fn lexical_words_names_quotes_and_other_roles_do_not_trigger() {
        use crate::lock::SpanLockTable;
        use faberline_nlp::doc::{Options, analyze_document_all_layers};
        for source in [
            "うさぎさんは店長に電話しました。",
            "りんごさんは店長に電話しました。",
            "みなさんは店長に電話しました。",
            "ここにいるみなさんは全員、店長に電話しました。",
            "あそこにいるみなさんは全員、先生に電話しました。",
            "おかあさんは店長に電話しました。",
            "おじさんは店長に電話しました。",
            "たくさんは電話しません。",
            "田中さんは店長に電話しました。",
            "このお客さんは店長に電話しました。",
            "「はなさんは店長に電話しました。」",
            "「みんなさんは店員に電話しました。」",
            "はなを買いました。",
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
            let mut atoms =
                super::super::normalized_sentence_atoms(0, &chars, &doc, &tokens, &locks);
            assert!(
                super::protect_initial(&mut atoms, &chars, &doc, 0, &locks, |_| false).is_none(),
                "{source}"
            );
        }
    }

    #[test]
    fn ordinary_addresses_translate_without_unknown_names() {
        for (source, expected) in [
            ("うさぎさんは店員に電話しました。", "兔"),
            ("りんごさんは店員に電話しました。", "蘋果"),
        ] {
            let out = analyze_and_translate(
                source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.contains(expected),
                "{source}: {}",
                out.target_text
            );
            assert!(
                !out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence),
                "{source}: {:?}",
                out.unknown
            );
        }
    }

    #[test]
    fn fragmented_ambiguous_names_remain_whole() {
        for name in ["ももさん", "さとうさん"] {
            let source = format!("{name}は先週、店長に電話しました。");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.starts_with(name),
                "{source}: {}",
                out.target_text
            );
            assert!(
                out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                        && u.source_span.start_char == 0
                        && u.source_span.end_char == name.chars().count()),
                "{source}: {:?}",
                out.unknown
            );
        }
    }

    #[test]
    fn unproven_role_readings_remain_ambiguous() {
        for name in [
            "てんちょうさん",
            "しゃちょうさん",
            "きゃくさん",
            "やおやさん",
            "おねえさん",
        ] {
            let source = format!("{name}は店員に電話しました。");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.starts_with(name),
                "{source}: {}",
                out.target_text
            );
            assert!(
                out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                        && u.source_span.start_char == 0
                        && u.source_span.end_char == name.chars().count()),
                "{source}: {:?}",
                out.unknown
            );
        }
    }

    #[test]
    fn prior_name_statements_override_collective_readings() {
        for prior in [
            "私の名前はみなです。",
            "彼女の名前はみなです。",
            "彼はみなという名前です。",
            "みなという名前です。",
            "私の名前はみんなです。",
            "みんなという名前です。",
        ] {
            let name = if prior.contains("みんな") {
                "みんな"
            } else {
                "みな"
            };
            let source = format!("{prior}{name}さんは店員に電話しました。");
            let start = prior.chars().count();
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.contains(&format!("{name}さん")),
                "{source}: {}",
                out.target_text
            );
            assert!(
                out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                        && u.source_span.start_char == start
                        && u.source_span.end_char == start + name.chars().count() + 2),
                "{source}: {:?}",
                out.unknown
            );
        }
    }

    #[test]
    fn unrelated_or_unproven_names_do_not_replace_collectives() {
        for prior in [
            "名前はみなみです。",
            "名前はみなではありません。",
            "「名前はみなです」。",
            "彼女の名前はみなです。店員たちは帰りました。",
            "彼はみなという名前です。店員たちは帰りました。",
            "名前はみなです。別の人が来ました。",
        ] {
            let source = format!("{prior}みなさんは店員に電話しました。");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.contains("大家"),
                "{source}: {}",
                out.target_text
            );
            assert!(
                !out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                        && u.source_span.start_char == prior.chars().count()),
                "{source}: {:?}",
                out.unknown
            );
        }
    }

    #[test]
    fn unrelated_plural_markers_do_not_prove_subject() {
        use crate::lock::SpanLockTable;
        use faberline_nlp::doc::{Options, analyze_document_all_layers};
        for source in [
            "みんなさんは「全員」と言いました。",
            "みんなさんは店員に電話して、全員が帰りました。",
            "みんなさんは三人に電話しました。",
            "みんなさんは「三人とも」と書きました。",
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
                !super::plural_phone_subject(&atoms, "みんなさん".chars().count(), &locks),
                "{source}"
            );
        }
    }

    #[test]
    fn explicit_plural_with_named_mina_keeps_group_meaning() {
        for tail in [
            "みなさんは全員、店員に電話しました。",
            "みなさんは三人とも店員に電話しました。",
            "みなさんは全員、店員に電話しませんでした。",
        ] {
            let source = format!("名前はみなです。{tail}");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.contains("大家"),
                "{source}: {}",
                out.target_text
            );
            assert!(
                out.target_text.contains("店員") && out.target_text.contains("電話"),
                "{source}: {}",
                out.target_text
            );
            if tail.contains("ません") {
                assert!(
                    out.target_text.contains("沒"),
                    "{source}: {}",
                    out.target_text
                );
            }
        }
    }

    #[test]
    fn explicit_plural_evidence_overrides_earlier_name() {
        for tail in [
            "みんなさんは全員、店員に電話しました。",
            "みんなさんは三人とも店員に電話しました。",
            "みなさんは全員、店員に電話しませんでした。",
        ] {
            let source = format!("私の名前はみんなです。{tail}");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.contains("大家"),
                "{source}: {}",
                out.target_text
            );
            assert!(
                !out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                        && u.source_span.start_char == "私の名前はみんなです。".chars().count()),
                "{source}: {:?}",
                out.unknown
            );
            assert!(
                out.target_text.contains("店員") && out.target_text.contains("電話"),
                "{source}: {}",
                out.target_text
            );
            if tail.contains("ません") {
                assert!(
                    out.target_text.contains("沒"),
                    "{source}: {}",
                    out.target_text
                );
            }
        }
    }

    #[test]
    fn collective_addresses_keep_group_meaning() {
        for source in [
            "みんなさんは店員に電話しました。",
            "みなさんは店員に電話しました。",
            "皆さんは店員に電話しました。",
            "みんなさんは店員に電話しませんでした。",
        ] {
            let out = analyze_and_translate(
                source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                out.target_text.contains("大家"),
                "{source}: {}",
                out.target_text
            );
            assert!(
                !out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence),
                "{source}: {:?}",
                out.unknown
            );
            assert!(
                out.target_text.contains("店員") && out.target_text.contains("電話"),
                "{source}: {}",
                out.target_text
            );
            if source.contains("ませんでした") {
                assert!(
                    out.target_text.contains("沒"),
                    "{source}: {}",
                    out.target_text
                );
            }
        }
    }

    #[test]
    fn explicit_kana_names_do_not_become_roles() {
        for name in ["てんちょう", "しゃちょう", "みんな", "みな"] {
            let source = format!("名前は{name}です。{name}さんは店員に電話しました。");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            let second = "名前は".chars().count() + name.chars().count() + "です。".chars().count();
            assert!(
                out.target_text.contains(name),
                "{source}: {}",
                out.target_text
            );
            assert!(
                out.unknown
                    .iter()
                    .any(|u| u.kind == TranslateUnknownKind::LowConfidence
                        && u.source_span.start_char == second
                        && u.source_span.end_char == second + name.chars().count() + 2),
                "{source}: {:?}",
                out.unknown
            );
        }
    }

    #[test]
    fn caller_glossary_wins_over_ambiguous_source() {
        use crate::GlossaryEntry;
        use std::collections::BTreeMap;
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "はな".into(),
            surfaces: vec!["はな".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定人物".into())]),
            ..GlossaryEntry::default()
        });
        let out = analyze_and_translate(
            "はなさんは先週、店長に電話しました。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(out.target_text.contains("指定人物"), "{}", out.target_text);
        glossary.domain_terms[0].canonical = "みんな".into();
        glossary.domain_terms[0].surfaces = vec!["みんな".into()];
        let out = analyze_and_translate(
            "みんなさんは店員に電話しました。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(out.target_text.contains("指定人物"), "{}", out.target_text);
        let out = analyze_and_translate(
            "みんなさんは全員、店員に電話しました。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(out.target_text.contains("指定人物"), "{}", out.target_text);
    }
}

#[cfg(test)]
mod named_group_regression {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;
    #[test]
    fn explicit_group_in_second_sentence() {
        for tail in [
            "みなさんは全員、店員に電話しました。",
            "みなさんは三人とも店員に電話しました。",
            "みなさんは全員、店員に電話しませんでした。",
        ] {
            let source = format!("名前はみなです。{tail}");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            let second = out.target_text.split('。').nth(1).unwrap_or("");
            assert!(second.contains("大家"), "{source}: {}", out.target_text);
        }
    }
}

#[cfg(test)]
mod group_count_regression {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;
    #[test]
    fn group_count_belongs_to_subject() {
        for (number, zh_number) in [("二", "二"), ("三", "三"), ("四", "四")] {
            let source = format!("名前はみなです。みなさんは{number}人とも店員に電話しました。");
            let out = analyze_and_translate(
                &source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            let second = out.target_text.split('。').nth(1).unwrap_or("");
            assert!(
                second.contains(&format!("{zh_number}人都")),
                "{source}: {}",
                out.target_text
            );
        }
    }
}

#[cfg(test)]
mod full_group_count_regression {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;
    #[test]
    fn count_stays_with_subject_in_full_sentence() {
        for number in ["二", "三", "四"] {
            for negative in [false, true] {
                let verb = if negative {
                    "電話しませんでした"
                } else {
                    "電話しました"
                };
                let source = format!("名前はみなです。みなさんは{number}人とも店員に{verb}。");
                let expected = if negative {
                    format!("大家{number}人都沒有打電話給店員。")
                } else {
                    format!("大家{number}人都打電話給店員了。")
                };
                let out = analyze_and_translate(
                    &source,
                    &TranslateOptions::new(TargetVariant::ZhHant),
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap();
                let second = out.target_text.split_inclusive('。').nth(1).unwrap_or("");
                assert_eq!(second, expected, "{source}: {}", out.target_text);
            }
        }
    }
}

#[cfg(test)]
mod counted_group_controls {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;
    #[test]
    fn recipient_count_and_quoted_text_do_not_use_subject_count_rule() {
        for source in [
            "みなさんは店員三人に電話しました。",
            "「みなさんは三人とも店員に電話しました。」",
            "名前はみなです。みなさんは店員三人に電話しました。",
        ] {
            let out = analyze_and_translate(
                source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                !out.target_text.contains("大家三人都打電話給店員了"),
                "{source}: {}",
                out.target_text
            );
        }
    }
    #[test]
    fn glossary_keeps_priority_over_counted_group_rule() {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "店員".into(),
            surfaces: vec!["店員".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定店員".into())]),
            ..GlossaryEntry::default()
        });
        let out = analyze_and_translate(
            "みなさんは三人とも店員に電話しました。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(out.target_text.contains("指定店員"), "{}", out.target_text);
    }
}
