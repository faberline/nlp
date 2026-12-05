//! Keep focus on the verified proposition or on its actor.
use super::{
    Atom, ClauseAlignment, Document, Span, Upos, is_kana, render_clause_parts,
    translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}
fn term(a: &Atom) -> Option<String> {
    let text = if a.surface == "記録" {
        "紀錄".to_owned()
    } else {
        translate_single_ja_term(&a.surface, a.lemma.as_deref(), a.upos)
    };
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}
fn nominal(atoms: &[Atom]) -> Option<String> {
    let groups: Vec<_> = atoms.split(|a| a.surface == "の").collect();
    if groups.is_empty() || groups.iter().any(|group| group.is_empty()) {
        return None;
    }
    let mut text = String::new();
    let mut offset = 0;
    for (index, group) in groups.iter().enumerate() {
        let (head, modifiers) = group.split_last()?;
        if head.upos != Some(Upos::Noun)
            || head.doc_tok_idx.is_none()
            || modifiers
                .iter()
                .any(|a| a.upos != Some(Upos::Noun) || !linked(a, "compound", head))
        {
            return None;
        }
        if index > 0 {
            text.push('的');
        }
        for atom in *group {
            text.push_str(&term(atom)?);
        }
        offset += group.len();
        if let Some(next) = groups.get(index + 1) {
            let marker = atoms.get(offset)?;
            if !linked(marker, "case", head) || !linked(head, "nmod", next.last()?) {
                return None;
            }
            offset += 1;
        }
    }
    Some(text)
}
fn person(atoms: &[Atom]) -> Option<String> {
    match atoms {
        [a, b] if a.surface == "担当" && b.surface == "者" && linked(a, "compound", b) => {
            Some("負責人".to_owned())
        }
        [a] if matches!(a.surface.as_str(), "職員" | "担当者") => Some(
            if a.surface == "職員" {
                "職員"
            } else {
                "負責人"
            }
            .to_owned(),
        ),
        _ => None,
    }
}

fn matched_evidence(atoms: &[Atom], comma: &Atom) -> Option<(String, usize)> {
    let [
        source @ ..,
        no,
        matching,
        de,
        confirmation,
        ability,
        past,
        no2,
        topic,
    ] = atoms
    else {
        return None;
    };
    let source_head = source.last()?;
    if no.surface != "の"
        || !linked(no, "case", source_head)
        || !linked(source_head, "nmod", matching)
        || matching.surface != "照合"
        || !linked(matching, "obl", ability)
        || de.surface != "で"
        || !linked(de, "case", matching)
        || confirmation.surface != "確認"
        || !linked(confirmation, "compound", ability)
        || ability.lemma.as_deref() != Some("できる")
        || ability.deprel != "nmod"
        || ability.head.is_none()
        || past.surface != "た"
        || !linked(past, "aux", ability)
        || no2.surface != "の"
        || !linked(no2, "case", ability)
        || topic.surface != "は"
        || !linked(topic, "case", ability)
        || !linked(comma, "punct", ability)
    {
        return None;
    }
    Some((format!("透過核對{}，", nominal(source)?), ability.head?))
}

fn moved_fact(atoms: &[Atom], governor: usize) -> Option<String> {
    let (body, verb, past, koto, actor_focus, fact_focus, copula, end) = match atoms {
        [body @ .., verb, past, koto, only, copula, end]
            if only.surface == "だけ" && linked(only, "discourse", koto) =>
        {
            (body, verb, past, koto, false, true, copula, end)
        }
        [body @ .., verb, past, koto, copula, end] => {
            (body, verb, past, koto, true, false, copula, end)
        }
        _ => return None,
    };
    if verb.lemma.as_deref() != Some("移す")
        || verb.deprel != "root"
        || verb.head.is_some()
        || verb.doc_tok_idx.is_none()
        || past.surface != "た"
        || !linked(past, "aux", verb)
        || koto.surface != "こと"
        || !linked(koto, "obl", verb)
        || copula.surface != "だった"
        || copula.lemma.as_deref() != Some("だ")
        || !linked(copula, "aux", koto)
        || end.surface != "。"
        || !linked(end, "punct", verb)
    {
        return None;
    }
    let ga_index = body.iter().position(|a| a.surface == "が")?;
    let (actor_part, rest) = body.split_at(ga_index);
    let (ga, rest) = rest.split_first()?;
    let (actor, only) = if actor_focus {
        let (only, actor) = actor_part.split_last()?;
        (actor, Some(only))
    } else {
        (actor_part, None)
    };
    let actor_head = actor.last()?;
    if actor_head.doc_tok_idx != Some(governor)
        || !linked(ga, "case", actor_head)
        || only.is_some_and(|a| a.surface != "だけ" || !linked(a, "discourse", actor_head))
    {
        return None;
    }
    let [object @ .., wo, another, room, ni] = rest else {
        return None;
    };
    let object_head = object.last()?;
    if wo.surface != "を"
        || !linked(wo, "case", object_head)
        || !linked(object_head, "obj", verb)
        || another.surface != "別"
        || !linked(another, "amod", room)
        || !matches!(room.surface.as_str(), "室" | "部屋")
        || !linked(room, "obl", verb)
        || ni.surface != "に"
        || !linked(ni, "case", room)
        || !(linked(actor_head, "nsubj", verb) || linked(actor_head, "nsubj", another))
    {
        return None;
    }
    let actor = person(actor)?;
    let object = nominal(object)?;
    let focus = if fact_focus {
        "唯一能確認的是"
    } else {
        "能確認只有"
    };
    Some(format!("{focus}{actor}把{object}移到了另一個房間。"))
}

fn interview_evidence(atoms: &[Atom], comma: &Atom) -> Option<(String, usize)> {
    let [
        current,
        no,
        interview,
        de,
        confirmation,
        ability,
        past,
        no2,
        topic,
    ] = atoms
    else {
        return None;
    };
    if current.surface != "今回"
        || current.deprel != "nmod"
        || current.head.is_none()
        || no.surface != "の"
        || !linked(no, "case", current)
        || interview.lemma.as_deref() != Some("聞き取る")
        || !linked(interview, "advcl", ability)
        || de.surface != "で"
        || !linked(de, "mark", interview)
        || confirmation.surface != "確認"
        || !linked(confirmation, "compound", ability)
        || ability.lemma.as_deref() != Some("できる")
        || ability.deprel != "nmod"
        || ability.head != current.head
        || past.surface != "た"
        || !linked(past, "aux", ability)
        || no2.surface != "の"
        || !linked(no2, "case", ability)
        || topic.surface != "は"
        || !linked(topic, "case", ability)
        || !linked(comma, "punct", ability)
    {
        return None;
    }
    Some(("這次訪談所能確認的，".to_owned(), ability.head?))
}

fn limited_change(atoms: &[Atom], governor: usize) -> Option<String> {
    let [
        day,
        no,
        actor @ ..,
        ga,
        change,
        do_verb,
        past,
        toiu,
        point,
        ni,
        limit,
        passive,
        end,
    ] = atoms
    else {
        return None;
    };
    let head = actor.last()?;
    if day.surface != "当日"
        || day.doc_tok_idx != Some(governor)
        || !linked(day, "nmod", head)
        || no.surface != "の"
        || !linked(no, "case", day)
        || ga.surface != "が"
        || !linked(ga, "case", head)
        || !linked(head, "nsubj", change)
        || change.surface != "交代"
        || !linked(change, "advcl", do_verb)
        || do_verb.lemma.as_deref() != Some("する")
        || !linked(do_verb, "obl", limit)
        || past.surface != "た"
        || !linked(past, "aux", do_verb)
        || toiu.surface != "という"
        || !linked(toiu, "case", do_verb)
        || point.surface != "点"
        || !linked(point, "obl", limit)
        || ni.surface != "に"
        || !linked(ni, "case", point)
        || limit.lemma.as_deref() != Some("限る")
        || limit.deprel != "root"
        || limit.head.is_some()
        || passive.surface != "れる"
        || !linked(passive, "aux", limit)
        || end.surface != "。"
        || !linked(end, "punct", limit)
    {
        return None;
    }
    Some(format!("僅限於當天的{}曾經更換。", person(actor)?))
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax
        || !doc.options.enrich_morphology
        || atoms.last()?.surface != "。"
        || !atoms.iter().any(|a| a.surface == "確認")
        || !atoms.iter().any(|a| a.lemma.as_deref() == Some("できる"))
    {
        return None;
    }
    let comma_index = atoms.iter().position(|a| a.surface == "、")?;
    let (before, rest) = atoms.split_at(comma_index);
    let (comma, after) = rest.split_first()?;
    let (first, second) = if let Some((evidence, governor)) = matched_evidence(before, comma) {
        (evidence, moved_fact(after, governor)?)
    } else {
        let (evidence, governor) = interview_evidence(before, comma)?;
        (evidence, limited_change(after, governor)?)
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
                first,
            ),
            (
                Span {
                    start_char: comma.span.end_char,
                    end_char: span.end_char,
                },
                second,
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
    fn fact_and_actor_focus_and_interview_are_distinct() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "資料の照合で確認できたのは、職員が机の資料を別室に移したことだけだった。",
                "透過核對資料，唯一能確認的是職員把書桌的資料移到了另一個房間。",
            ),
            (
                "資料の照合で確認できたのは、職員だけが机の資料を別室に移したことだった。",
                "透過核對資料，能確認只有職員把書桌的資料移到了另一個房間。",
            ),
            (
                "今回の聞き取りで確認できたのは、当日の職員が交代したという点に限られる。",
                "這次訪談所能確認的，僅限於當天的職員曾經更換。",
            ),
        ] {
            let result = translate(source, &glossary);
            assert_eq!(result.target_text, expected, "{source}");
            let comma = source.chars().position(|c| c == '、').unwrap();
            let split = expected.chars().position(|c| c == '，').unwrap() + 1;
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
            assert_eq!(
                result.clause_alignments[0].target_span,
                super::Span {
                    start_char: 0,
                    end_char: split
                }
            );
            assert_eq!(
                result.clause_alignments[1].target_span,
                super::Span {
                    start_char: split,
                    end_char: expected.chars().count()
                }
            );
        }
    }

    #[test]
    fn ordinary_focus_negation_questions_quotes_and_locks_keep_their_path() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "資料の照合で確認できたのは、職員が机の資料を別室に移したことだった。",
                "在資料的照合確認能夠是了，職員給另外的室搬遷事情了書桌的資料。",
            ),
            (
                "資料の照合で確認できたのは、職員が机の資料を別室に移さなかったことだけだった。",
                "在資料的照合確認能夠是了，職員給另外的室沒有搬遷事情書桌的資料。",
            ),
            ("資料だけを移した。", "搬遷了資料只。"),
            ("数量を十個に限る。", "給十個限於數量。"),
            (
                "資料の照合で確認できたのは、職員が机の資料を別室に移したことだけだった？",
                "在資料的照合確認能夠是了，職員給另外的室搬遷事情了書桌的資料？",
            ),
            (
                "彼は「資料の照合で確認できたのは、職員が机の資料を別室に移したことだけだった。」と言った。",
                "他「在資料的照合確認能夠是了，職員給另外的室搬遷事情了書桌的資料。」說了。",
            ),
            (
                "彼は“資料の照合で確認できたのは、職員が机の資料を別室に移したことだけだった。”と言った。",
                "他在資料的照合確認能夠是了，職員給另外的室搬遷事情了書桌的資料。說了。",
            ),
            (
                "彼は\"資料の照合で確認できたのは、職員が机の資料を別室に移したことだけだった。\"と言った。",
                "他在資料的照合確認能夠是了，職員給另外的室搬遷事情了書桌的資料。說了。",
            ),
            (
                "彼は話した。「\n\n資料の照合で確認できたのは、職員が机の資料を別室に移したことだけだった。\n\n以上。」",
                "他說了。「\n\n在資料的照合確認能夠是了，職員給另外的室搬遷事情了書桌的資料。\n\n以上。」",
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
            canonical: "資料".into(),
            surfaces: vec!["資料".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定文件".into())]),
            ..GlossaryEntry::default()
        });
        let result = translate(
            "資料の照合で確認できたのは、職員が机の資料を別室に移したことだけだった。",
            &locked,
        );
        assert!(result.target_text.contains("指定文件"));
        assert!(!result.target_text.contains("唯一能確認"));
    }
}
