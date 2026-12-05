//! An explicit actor introduced by によって in an affirmative passive clause.
use super::{
    Atom, Bunsetsu, BunsetsuRole, ClauseAlignment, Document, Span, TargetVariant, Upos,
    apply_phrase_matches, core_non_punct, is_clock_atom, is_daypart_surface, is_kana,
    normalize_ja_atoms, ordinary_quote, render_bunsetsu_np, translate_single_ja_term,
};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn nominal(words: &[Atom]) -> Option<String> {
    let (head, modifiers) = words.split_last()?;
    if !matches!(head.upos, Some(Upos::Noun | Upos::Propn))
        || modifiers
            .iter()
            .any(|a| !linked(a, "amod", head) && !linked(a, "compound", head))
    {
        return None;
    }
    let phrase = Bunsetsu {
        atoms: normalize_ja_atoms(&apply_phrase_matches(words)),
        role: BunsetsuRole::Other,
        case_particle: None,
        sconj_tail: None,
        sfp_tail: None,
    };
    let text = render_bunsetsu_np(&phrase, TargetVariant::ZhHant);
    if text.is_empty() || text.chars().any(is_kana) {
        return None;
    }
    Some(text)
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    chars: &[char],
) -> Option<String> {
    let core = core_non_punct(atoms);
    let [roles @ .., by, activity, do_verb, passive, polite, past] = core else {
        return None;
    };
    if by.surface != "によって"
        || do_verb.lemma.as_deref() != Some("する")
        || do_verb.surface != "さ"
        || do_verb.deprel != "root"
        || do_verb.head.is_some()
        || passive.lemma.as_deref() != Some("れる")
        || passive.surface != "れ"
        || polite.surface != "まし"
        || past.surface != "た"
        || !linked(activity, "obl", do_verb)
        || [passive, polite, past]
            .iter()
            .any(|atom| !linked(atom, "aux", do_verb))
        || atoms
            .iter()
            .any(|atom| atom.is_locked || atom.doc_tok_idx.is_none())
    {
        return None;
    }
    let topic = roles
        .iter()
        .position(|atom| matches!(atom.surface.as_str(), "は" | "が"))?;
    let (patient, rest) = roles.split_at(topic);
    let (topic_marker, actor) = rest.split_first()?;
    let patient_head = patient.last()?;
    let actor_head = actor.last()?;
    if !linked(topic_marker, "case", patient_head)
        || !linked(patient_head, "nsubj", do_verb)
        || !linked(by, "case", actor_head)
        || !linked(actor_head, "obl", do_verb)
    {
        return None;
    }
    // For repair and similar physical work, an occupational noun or an
    // organization is an explicit actor. Do not treat a means or cause as one.
    if !matches!(
        actor_head.surface.as_str(),
        "会社" | "業者" | "企業" | "員" | "職人" | "作業員" | "技師"
    ) {
        return None;
    }
    let action = match activity.surface.as_str() {
        "修理" => "修理",
        "製造" => "製造",
        "建設" => "興建",
        _ => return None,
    };
    let sentence = doc.segmentation.sentences.get(sentence_idx)?;
    if ordinary_quote::sentence_touches_quote(chars, doc, sentence_idx)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, sentence.span.start_char)
    {
        return None;
    }
    let patient_zh = nominal(patient)?;
    let older_noun = patient
        .first()
        .filter(|word| word.surface == "古い")
        .and_then(|_| patient_zh.strip_prefix("舊的"));
    let patient_zh = match older_noun {
        Some(noun) => format!("舊{noun}"),
        None => patient_zh,
    };
    Some(format!("{patient_zh}是由{}{action}的", nominal(actor)?))
}

// Render a linked abstract postponement while retaining an unstated actor.
pub(super) fn postponement(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<(String, String)> {
    let core = core_non_punct(atoms);
    if core.iter().any(|a| {
        a.is_locked
            || a.doc_tok_idx
                .and_then(|i| doc.tokens.get(i))
                .is_none_or(|t| t.span != a.span || t.sentence != sentence)
    }) || core
        .windows(2)
        .any(|w| w[0].span.end_char != w[1].span.start_char)
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
    {
        return None;
    }
    let [roles @ .., activity, verb, voice, past] = core else {
        return None;
    };
    if !matches!(activity.surface.as_str(), "延期" | "先送り")
        || activity.upos != Some(Upos::Noun)
        || !linked(activity, "obl", verb)
        || verb.lemma.as_deref() != Some("する")
        || verb.surface != "さ"
        || voice.surface != "れ"
        || voice.lemma.as_deref() != Some("れる")
        || !linked(voice, "aux", verb)
        || past.surface != "た"
        || !linked(past, "aux", verb)
    {
        return None;
    }
    if ordinary_quote::prefix_touches_quote(
        chars,
        doc,
        0,
        doc.segmentation.sentences.get(sentence)?.span.start_char,
    ) {
        return None;
    }
    let subject_end = roles
        .iter()
        .position(|a| matches!(a.surface.as_str(), "は" | "が"))?;
    let (subject, rest) = roles.split_at(subject_end);
    let (case, mut rest) = rest.split_first()?;
    let subject_head = subject.last()?;
    if !linked(subject_head, "nsubj", verb) || !linked(case, "case", subject_head) {
        return None;
    }
    let no = subject.iter().position(|a| a.surface == "の")?;
    let (modifier, tail) = subject.split_at(no);
    let (genitive, head) = tail.split_first()?;
    if head.len() != 1 || modifier.is_empty() || !linked(genitive, "case", modifier.last()?) {
        return None;
    }
    if head[0].upos != Some(Upos::Verb)
        && !faberline_nlp::lexicon::lookup_ja(&head[0].surface)
            .is_some_and(|entry| entry.upos_candidates.contains(&Upos::Verb))
    {
        return None;
    }
    let modifier_head = modifier.last()?;
    if modifier_head.deprel != "nmod"
        || (modifier_head.head != head[0].doc_tok_idx && modifier_head.head != activity.doc_tok_idx)
    {
        return None;
    }
    let modifier_text = nominal(modifier)?;
    let head_text =
        translate_single_ja_term(&head[0].surface, head[0].lemma.as_deref(), head[0].upos);
    if head_text.is_empty() || head_text.chars().any(is_kana) {
        return None;
    }
    let patient = if matches!(modifier, [system] if system.surface == "制度" && system.upos == Some(Upos::Noun))
        && head[0].surface == "見直し"
        && head[0].lemma.as_deref() == Some("見直す")
    {
        "制度檢討".to_owned()
    } else {
        format!("{modifier_text}的{head_text}")
    };
    if rest.first().is_some_and(|a| a.surface == "、") {
        rest = &rest[1..];
    }
    let mut actor = None;
    if let Some(by) = rest.iter().position(|a| a.surface == "によって") {
        let (actor_atoms, after) = rest.split_at(by);
        let (by, after) = after.split_first()?;
        let actor_head = actor_atoms.last()?;
        let organization = matches!(
            actor_head.surface.as_str(),
            "委員会" | "会社" | "企業" | "政府"
        ) || (actor_head.surface == "会"
            && actor_atoms.len() >= 2
            && matches!(
                actor_atoms[actor_atoms.len() - 2].surface.as_str(),
                "委員" | "役員"
            ));
        if !organization || !linked(actor_head, "obl", verb) || !linked(by, "case", actor_head) {
            return None;
        }
        actor = Some(nominal(actor_atoms)?);
        rest = after;
    }
    let time = match rest {
        [] => None,
        [time, ni]
            if (is_clock_atom(time)
                || is_daypart_surface(&time.surface)
                || matches!(
                    time.surface.as_str(),
                    "来週" | "今週" | "先週" | "来月" | "今月" | "先月" | "来年" | "今年" | "去年"
                ))
                && ni.surface == "に"
                && linked(time, "obl", verb)
                && linked(ni, "case", time) =>
        {
            let text = translate_single_ja_term(&time.surface, time.lemma.as_deref(), time.upos);
            if text.is_empty() || text.chars().any(is_kana) {
                return None;
            }
            Some(text)
        }
        _ => return None,
    };
    let no_destination = time.is_none();
    let destination = time.map(|t| format!("至{t}")).unwrap_or_default();
    let action = if activity.surface == "延期" && no_destination {
        "延期"
    } else {
        "延後"
    };
    let predicate = match actor {
        Some(actor) => format!("已由{actor}{action}{destination}"),
        None => format!("已{action}{destination}"),
    };
    Some((patient, predicate))
}

pub(super) fn postponement_sentence(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if atoms.first()?.span.start_char != span.start_char
        || atoms.last()?.span.end_char != span.end_char
        || atoms.last()?.surface != "。"
        || doc
            .segmentation
            .opaque
            .iter()
            .any(|o| o.span.start_char < span.end_char && span.start_char < o.span.end_char)
    {
        return None;
    }
    let comma = atoms.iter().find(|a| a.surface == "、")?;
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    if clauses.len() != 2
        || clauses[0].1.span.end_char != comma.span.start_char
        || clauses[1].1.span.start_char != comma.span.end_char
    {
        return None;
    }
    let (patient, predicate) = postponement(atoms, doc, sentence, chars)?;
    let patient_end = patient.chars().count();
    let output = format!("{patient}{predicate}。");
    let len = output.chars().count();
    let alignment = clauses
        .into_iter()
        .enumerate()
        .map(|(part, (id, c))| ClauseAlignment {
            clause: id,
            sentence,
            source_span: c.span,
            target_span: Span {
                start_char: if part == 0 { 0 } else { patient_end },
                end_char: if part == 0 { patient_end } else { len },
            },
        })
        .collect();
    Some((output, alignment))
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    #[test]
    fn abstract_postponement_preserves_patient_and_optional_actor() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "計画の公表は、来週に延期された。",
                "計畫的公布已延後至下週。",
            ),
            (
                "計画の公表は、会社によって来週に延期された。",
                "計畫的公布已由公司延後至下週。",
            ),
            (
                "計画の公表は、来週に延期された？",
                "計畫的公布，給下週延期された？",
            ),
            (
                "計画の公表は、時計に延期された。",
                "計畫的公布，給手錶延期された。",
            ),
            (
                "計画の公表は、来週に延期されなかった。",
                "計畫的公布，下週延期され沒有。",
            ),
            (
                "計画の公表は、学校に延期された。",
                "計畫的公布，在學校延期された。",
            ),
            (
                "計画の公表は来週に延期できる。",
                "計畫的公布給下週延期能夠。",
            ),
            (
                "担当者は計画の公表を来週に延期した。",
                "擔當者給下週延期了計畫的公布。",
            ),
            (
                "彼は「計画の公表は、来週に延期された。」と言った。",
                "他「計畫的公布，給下週延期された。」說了。",
            ),
            ("橋は職人によって修理されました。", "橋是由職人修理的。"),
        ] {
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, expected, "{source}");
            if source == "計画の公表は、来週に延期された。"
                || source == "計画の公表は、会社によって来週に延期された。"
            {
                let comma = source.chars().position(|c| c == '、').unwrap();
                assert_eq!(result.clause_alignments.len(), 2);
                assert_eq!(
                    result.clause_alignments[0].source_span,
                    super::Span {
                        start_char: 0,
                        end_char: comma
                    }
                );
                assert_eq!(
                    result.clause_alignments[1].source_span,
                    super::Span {
                        start_char: comma + 1,
                        end_char: source.chars().count()
                    }
                );
                let patient_end = "計畫的公布".chars().count();
                assert_eq!(
                    result.clause_alignments[0].target_span,
                    super::Span {
                        start_char: 0,
                        end_char: patient_end
                    }
                );
                assert_eq!(
                    result.clause_alignments[1].target_span,
                    super::Span {
                        start_char: patient_end,
                        end_char: expected.chars().count()
                    }
                );
            }
        }
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "計画".into(),
            surfaces: vec!["計画".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定計畫".into())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            "計画の公表は、来週に延期された。",
            &options,
            &locked,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(result.target_text.contains("指定計畫"));
        assert!(!result.target_text.contains("已延後至"));
    }

    #[test]
    fn completed_passive_distinguishes_an_actor_from_a_cause() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "古い橋は作業員によって修理されました。",
                "舊橋是由作業員修理的。",
            ),
            (
                "新しい機器は会社によって製造されました。",
                "新機器是由公司製造的。",
            ),
            ("道路は企業によって建設されました。", "道路是由企業興建的。"),
            (
                "橋は地震によって破壊されました。",
                "橋在地震下破壞されました。",
            ),
            (
                "橋は作業員によって修理されませんでした。",
                "橋讓在作業員下修理されま做了。",
            ),
            (
                "「古い橋は作業員によって修理されました。」",
                "「舊的橋在作業員下修理されました。」",
            ),
        ] {
            let output =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(output.target_text, expected, "{source}");
        }
    }
}
