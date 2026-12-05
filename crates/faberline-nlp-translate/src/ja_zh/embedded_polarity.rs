//! Keep qualifications and the scope of propositions inside rejected inferences.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, is_motion_actor, render_clause_parts,
    translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}
fn term(atom: &Atom) -> Option<String> {
    let result = translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
    (!result.is_empty() && !result.chars().any(is_kana)).then_some(result)
}
fn nominal(atoms: &[Atom]) -> Option<String> {
    let (head, modifiers) = atoms.split_last()?;
    if head.upos != Some(Upos::Noun)
        || modifiers
            .iter()
            .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
    {
        return None;
    }
    let mut text = String::new();
    for atom in atoms {
        text.push_str(&term(atom)?);
    }
    Some(text)
}

// A concrete attendance event has an overt participant and an event object.
fn attendance(atoms: &[Atom], comma: &Atom) -> Option<String> {
    let [person, ga, event @ .., ni, verb, past, marker] = atoms else {
        return None;
    };
    if person.upos != Some(Upos::Pron)
        || !is_motion_actor(person)
        || !linked(person, "nsubj", verb)
        || ga.surface != "が"
        || !linked(ga, "case", person)
        || ni.surface != "に"
        || !linked(ni, "case", event.last()?)
        || !linked(event.last()?, "obl", verb)
        || past.surface != "た"
        || !linked(past, "aux", verb)
        || marker.surface != "からといって"
        || !linked(marker, "mark", verb)
        || !linked(comma, "punct", verb)
    {
        return None;
    }
    let action = match verb.lemma.as_deref() {
        Some("出席する") => "出席",
        Some("参加する") => "參加",
        _ => return None,
    };
    Some(format!("{}{}了{}", term(person)?, action, nominal(event)?))
}

fn explicit_condition(atoms: &[Atom], comma: &Atom) -> Option<(String, String)> {
    let [
        subject @ ..,
        ga,
        activity,
        sa,
        passive,
        te,
        state,
        negative,
        marker,
    ] = atoms
    else {
        return None;
    };
    let subject_head = subject.last()?;
    if ga.surface != "が"
        || !linked(ga, "case", subject_head)
        || !linked(subject_head, "nsubj", sa)
        || activity.surface != "明記"
        || !linked(activity, "obl", sa)
        || sa.surface != "さ"
        || sa.lemma.as_deref() != Some("する")
        || !linked(sa, "advcl", state)
        || passive.surface != "れ"
        || passive.lemma.as_deref() != Some("れる")
        || !linked(passive, "aux", sa)
        || te.surface != "て"
        || !linked(te, "mark", sa)
        || state.lemma.as_deref() != Some("いる")
        || negative.surface != "ない"
        || !linked(negative, "aux", state)
        || marker.surface != "からといって"
        || !linked(marker, "mark", state)
        || !linked(comma, "punct", state)
    {
        return None;
    }
    let no = subject.iter().position(|a| a.surface == "の")?;
    let (owner, tail) = subject.split_at(no);
    let (no, matter) = tail.split_first()?;
    let owner_head = owner.last()?;
    if no.surface != "の"
        || !linked(no, "case", owner_head)
        || !linked(owner_head, "nmod", subject_head)
    {
        return None;
    }
    let matter_zh = nominal(matter)?;
    Some((
        format!("{}的{matter_zh}沒有明確記載", nominal(owner)?),
        subject_head.surface.clone(),
    ))
}

fn checked_proposition(atoms: &[Atom], to: &Atom, wa: &Atom, limit: &Atom) -> Option<String> {
    let (object, verb, negative, past) = match atoms {
        [object, wo, verb, neg, past] if wo.surface == "を" && linked(wo, "case", object) => {
            (object, verb, Some(neg), past)
        }
        [object, wo, verb, past] if wo.surface == "を" && linked(wo, "case", object) => {
            (object, verb, None, past)
        }
        _ => return None,
    };
    if object.upos != Some(Upos::Noun)
        || !linked(object, "obj", verb)
        || !linked(verb, "nsubj", limit)
        || !linked(to, "case", verb)
        || !linked(wa, "case", verb)
        || past.surface != "た"
        || !linked(past, "aux", verb)
        || negative.is_some_and(|n| n.lemma.as_deref() != Some("ない") || !linked(n, "aux", verb))
    {
        return None;
    }
    let action = match verb.lemma.as_deref() {
        Some("確認する") => "確認",
        Some("承認する") => "核准",
        Some("調べる") => "查閱",
        Some("読む") => "讀",
        _ => return None,
    };
    Some(format!(
        "{}{action}{}",
        if negative.is_some() { "沒有" } else { "已" },
        term(object)?
    ))
}

fn passive_condition(
    atoms: &[Atom],
    subject_surface: &str,
    to: &Atom,
    wa: &Atom,
    limit: &Atom,
) -> Option<String> {
    let (determiner, matter, ga, activity, sa, passive, negative, past) = match atoms {
        [
            determiner,
            matter,
            ga,
            activity,
            sa,
            passive,
            negative,
            past,
        ] => (
            determiner,
            matter,
            ga,
            activity,
            sa,
            passive,
            Some(negative),
            past,
        ),
        [determiner, matter, ga, activity, sa, passive, past] => {
            (determiner, matter, ga, activity, sa, passive, None, past)
        }
        _ => return None,
    };
    if determiner.surface != "その"
        || !linked(determiner, "det", matter)
        || matter.surface != subject_surface
        || ga.surface != "が"
        || !linked(ga, "case", matter)
        || !linked(matter, "nsubj", sa)
        || !linked(activity, "obl", sa)
        || sa.surface != "さ"
        || sa.lemma.as_deref() != Some("する")
        || passive.surface != "れ"
        || passive.lemma.as_deref() != Some("れる")
        || !linked(passive, "aux", sa)
        || past.surface != "た"
    {
        return None;
    }
    if let Some(negative) = negative {
        if !linked(sa, "advcl", negative)
            || negative.lemma.as_deref() != Some("ない")
            || !linked(negative, "advcl", limit)
            || !linked(past, "aux", negative)
            || !linked(to, "case", negative)
            || !linked(wa, "case", negative)
        {
            return None;
        }
    } else if !linked(sa, "nsubj", limit)
        || !linked(past, "aux", sa)
        || !linked(to, "case", sa)
        || !linked(wa, "case", sa)
    {
        return None;
    }
    let action = match activity.surface.as_str() {
        "検討" => "檢討",
        "審査" => "審查",
        _ => return None,
    };
    Some(format!(
        "該{}{}{action}",
        term(matter)?,
        if negative.is_some() {
            "未經"
        } else {
            "已經過"
        }
    ))
}

fn rejected_conclusion(
    premise: &[Atom],
    comma: &Atom,
    conclusion: &[Atom],
) -> Option<(String, String)> {
    let [proposition @ .., to, wa, limit, neg, end] = conclusion else {
        return None;
    };
    if to.surface != "と"
        || wa.surface != "は"
        || limit.lemma.as_deref() != Some("限る")
        || limit.surface != "限ら"
        || limit.deprel != "root"
        || limit.head.is_some()
        || limit.doc_tok_idx.is_none()
        || neg.surface != "ない"
        || !linked(neg, "aux", limit)
        || end.surface != "。"
        || !linked(end, "punct", limit)
    {
        return None;
    }
    let (source, target) = if let Some(source) = attendance(premise, comma) {
        (source, checked_proposition(proposition, to, wa, limit)?)
    } else {
        let (source, matter) = explicit_condition(premise, comma)?;
        (
            source,
            passive_condition(proposition, &matter, to, wa, limit)?,
        )
    };
    Some((format!("不能只因為{source}，"), format!("就認定{target}。")))
}

fn understanding_claim(atoms: &[Atom]) -> Option<(&Atom, String)> {
    let [
        audience @ ..,
        ga,
        matter,
        no,
        reason,
        wo,
        understand,
        past,
        to,
        wa,
        assertion,
        negation,
        end,
    ] = atoms
    else {
        return None;
    };
    let (all, participants) = audience.split_last()?;
    if participants.is_empty()
        || all.surface != "全員"
        || participants
            .iter()
            .any(|participant| !linked(participant, "compound", all))
        || ga.surface != "が"
        || !linked(ga, "case", all)
        || !linked(all, "nsubj", understand)
        || reason.surface != "理由"
        || !linked(matter, "nmod", reason)
        || no.surface != "の"
        || !linked(no, "case", matter)
        || wo.surface != "を"
        || !linked(wo, "case", reason)
        || !linked(reason, "obj", understand)
        || understand.lemma.as_deref() != Some("理解する")
        || !linked(understand, "nsubj", assertion)
        || past.surface != "た"
        || !linked(past, "aux", understand)
        || to.surface != "と"
        || !linked(to, "case", understand)
        || wa.surface != "は"
        || !linked(wa, "case", understand)
        || assertion.lemma.as_deref() != Some("言い切る")
        || assertion.deprel != "root"
        || assertion.head.is_some()
        || negation.surface != "ない"
        || !linked(negation, "aux", assertion)
        || end.surface != "。"
        || !linked(end, "punct", assertion)
    {
        return None;
    }
    let group = if participants
        .iter()
        .map(|participant| participant.surface.as_str())
        .collect::<String>()
        == "参加者"
    {
        "參與者".to_owned()
    } else {
        nominal(participants)?
    };
    Some((
        understand,
        format!("但不能斷言所有{group}都理解了{}的理由。", term(matter)?),
    ))
}

fn conceded_explanation(
    premise: &[Atom],
    comma: &Atom,
    conclusion: &[Atom],
) -> Option<(String, String)> {
    let [actors @ .., ga, manner, ni, explain, past, marker] = premise else {
        return None;
    };
    let actor = actors.last()?;
    let (understand, suffix) = understanding_claim(conclusion)?;
    if ga.surface != "が"
        || !linked(ga, "case", actor)
        || !(linked(actor, "nsubj", manner) || linked(actor, "nsubj", explain))
        || manner.surface != "慎重"
        || !linked(manner, "advcl", explain)
        || ni.surface != "に"
        || !linked(ni, "case", manner)
        || explain.lemma.as_deref() != Some("説明する")
        || !linked(explain, "advcl", understand)
        || past.surface != "た"
        || !linked(past, "aux", explain)
        || marker.surface != "とはいえ"
        || !linked(marker, "cc", understand)
        || !linked(comma, "punct", explain)
    {
        return None;
    }
    let translated_actor = nominal(actors)?;
    let actor = if actors
        .iter()
        .map(|part| part.surface.as_str())
        .collect::<String>()
        == "担当者"
    {
        "負責人"
    } else {
        translated_actor.as_str()
    };
    Some((format!("雖然{actor}說明得很審慎，"), suffix))
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let comma_index = atoms.iter().position(|a| a.surface == "、")?;
    let (premise, rest) = atoms.split_at(comma_index);
    let (comma, conclusion) = rest.split_first()?;
    let (prefix, suffix) = if premise.last()?.surface == "とはいえ" {
        conceded_explanation(premise, comma, conclusion)?
    } else {
        rejected_conclusion(premise, comma, conclusion)?
    };
    let span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [
            (
                Span {
                    start_char: span.start_char,
                    end_char: comma.span.start_char,
                },
                prefix,
            ),
            (
                Span {
                    start_char: comma.span.end_char,
                    end_char: span.end_char,
                },
                suffix,
            ),
        ],
    )
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    fn translate(
        source: &str,
        glossary: &TranslationGlossary,
    ) -> crate::schema::TranslatedDocument {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn conceding_an_explanation_preserves_uncertainty_about_understanding() {
        let result = translate(
            "担当者が慎重に説明したとはいえ、参加者全員が変更の理由を理解したとは言い切れない。",
            &TranslationGlossary::new(),
        );
        assert_eq!(
            result.target_text,
            "雖然負責人說明得很審慎，但不能斷言所有參與者都理解了變更的理由。"
        );
        assert_eq!(result.clause_alignments.len(), 2);
    }

    #[test]
    fn rejected_inference_keeps_the_inner_polarity_and_condition() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "彼女が研修に参加したからといって、報告を承認しなかったとは限らない。",
                "不能只因為她參加了研修，就認定沒有核准報告。",
            ),
            (
                "彼女が研修に参加したからといって、報告を承認したとは限らない。",
                "不能只因為她參加了研修，就認定已核准報告。",
            ),
            (
                "私が研修に参加したからといって、報告を承認しなかったとは限らない。",
                "不能只因為我參加了研修，就認定沒有核准報告。",
            ),
            (
                "評価の判断項目が明記されていないからといって、その項目が審査されなかったとは限らない。",
                "不能只因為評價的判斷項目沒有明確記載，就認定該項目未經審查。",
            ),
            (
                "評価の判断項目が明記されていないからといって、その項目が審査されたとは限らない。",
                "不能只因為評價的判斷項目沒有明確記載，就認定該項目已經過審查。",
            ),
        ] {
            let result = translate(source, &glossary);
            assert_eq!(result.target_text, expected, "{source}");
            assert_eq!(result.clause_alignments.len(), 2);
            let source_comma = source.chars().position(|c| c == '、').unwrap();
            let target_comma = expected.chars().position(|c| c == '，').unwrap() + 1;
            assert_eq!(
                result.clause_alignments[0].source_span,
                super::Span {
                    start_char: 0,
                    end_char: source_comma
                }
            );
            assert_eq!(
                result.clause_alignments[1].source_span,
                super::Span {
                    start_char: source_comma + 1,
                    end_char: source.chars().count()
                }
            );
            assert_eq!(
                result.clause_alignments[0].target_span,
                super::Span {
                    start_char: 0,
                    end_char: target_comma
                }
            );
            assert_eq!(
                result.clause_alignments[1].target_span,
                super::Span {
                    start_char: target_comma,
                    end_char: expected.chars().count()
                }
            );
        }
    }

    #[test]
    fn separate_limits_questions_quotes_and_caller_terms_keep_their_path() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "担当者が報告を承認したとは限らない。",
                "未必擔當者批准了報告。",
            ),
            ("参加者を二十人に限る。", "給十人二限於參加者。"),
            (
                "彼女が研修に参加したからといって、報告を承認しなかったとは言えない。",
                "不能只因她給研修參加了，就說沒有批准報告。",
            ),
            (
                "彼女が研修に参加したからといって、報告を承認しなかったとは限らない？",
                "即便因為她給研修參加了，未必沒有批准報告？",
            ),
            (
                "彼は「彼女が研修に参加したからといって、報告を承認しなかったとは限らない。」と言った。",
                "他「即便因為她給研修參加了，未必沒有批准報告。」說了。",
            ),
            (
                "彼は“彼女が研修に参加したからといって、報告を承認しなかったとは限らない。”と言った。",
                "即便因為他她給研修參加了，未必沒有批准報告。說了。",
            ),
            (
                "彼は\"彼女が研修に参加したからといって、報告を承認しなかったとは限らない。\"と言った。",
                "即便因為他她給研修參加了，未必沒有批准報告。說了。",
            ),
            (
                "彼は話した。「\n\n彼女が研修に参加したからといって、報告を承認しなかったとは限らない。\n\n以上。」",
                "他說了。「\n\n即便因為她給研修參加了，未必沒有批准報告。\n\n以上。」",
            ),
        ] {
            assert_eq!(
                translate(source, &glossary).target_text,
                expected,
                "{source}"
            );
        }
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "報告".into(),
            surfaces: vec!["報告".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定報告".into())]),
            ..GlossaryEntry::default()
        });
        let result = translate(
            "彼女が研修に参加したからといって、報告を承認しなかったとは限らない。",
            &locked,
        );
        assert!(result.target_text.contains("指定報告"));
        assert!(!result.target_text.contains("不能只因為"));
    }
}
