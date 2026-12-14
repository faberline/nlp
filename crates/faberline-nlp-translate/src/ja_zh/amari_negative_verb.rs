use super::Atom;

pub(super) fn predicate_id_for_target(
    target: super::TargetVariant,
    atoms: &[Atom],
) -> Option<usize> {
    (target == super::TargetVariant::ZhHant)
        .then(|| predicate_id(atoms))
        .flatten()
}

pub(super) fn predicate_id(atoms: &[Atom]) -> Option<usize> {
    let mut degree_adverbs = atoms.iter().filter(|atom| {
        !atom.is_locked
            && atom.surface == "あまり"
            && atom.upos == Some(faberline_nlp::doc::Upos::Adv)
            && atom.deprel == "advmod"
    });
    let degree = degree_adverbs.next()?;
    if degree_adverbs.next().is_some() {
        return None;
    }
    let degree_head = degree.head?;
    let degree_target = atoms
        .iter()
        .find(|atom| atom.doc_tok_idx == Some(degree_head) && !atom.is_locked)?;
    let predicate_id = match (degree_target.upos, degree_target.lemma.as_deref()) {
        (Some(faberline_nlp::doc::Upos::Verb), Some(_)) => degree_head,
        (Some(faberline_nlp::doc::Upos::Adj), _) if degree_target.deprel == "advcl" => {
            degree_target.head?
        }
        (Some(faberline_nlp::doc::Upos::Verb), None) if degree_target.deprel == "advcl" => {
            let action = atoms.iter().find(|atom| {
                atom.doc_tok_idx == degree_target.head
                    && !atom.is_locked
                    && atom.upos == Some(faberline_nlp::doc::Upos::Verb)
                    && atom.lemma.as_deref() == Some("する")
                    && degree_target.span.end_char == atom.span.start_char
            })?;
            action.doc_tok_idx?
        }
        _ => return None,
    };
    atoms.iter().find(|atom| {
        atom.doc_tok_idx == Some(predicate_id)
            && !atom.is_locked
            && atom.upos == Some(faberline_nlp::doc::Upos::Verb)
            && atom.lemma.is_some()
    })?;

    if atoms.iter().any(|atom| {
        atom.deprel == super::direct_prohibition::PROHIBITIVE
            || atom.surface.contains("なければなら")
            || atom.surface.contains("なくてはなら")
            || atom.surface.contains("ねばなら")
            || atom.surface.contains("ざるを得")
            || matches!(atom.surface.as_str(), "なけれ" | "なきゃ" | "ねば" | "ざる")
            || atom.surface == "わけではない"
            || atom.surface == "わけでもない"
    }) {
        return None;
    }

    // 驚きのあまり is a noun phrase, even if the parser calls あまり an adverb.
    let degree_pos = atoms.iter().position(|atom| std::ptr::eq(atom, degree))?;
    if degree_pos >= 2
        && atoms[degree_pos - 2].upos == Some(faberline_nlp::doc::Upos::Noun)
        && atoms[degree_pos - 1].surface == "の"
        && atoms[degree_pos - 2].span.end_char == atoms[degree_pos - 1].span.start_char
        && atoms[degree_pos - 1].span.end_char == degree.span.start_char
    {
        return None;
    }

    let negatives: Vec<_> = atoms
        .iter()
        .filter(|atom| {
            !atom.is_locked
                && atom.upos == Some(faberline_nlp::doc::Upos::Aux)
                && (matches!(
                    atom.surface.as_str(),
                    "ない" | "なかっ" | "ませ" | "ません" | "ん" | "ず" | "ぬ" | "ありません"
                ) || atom.lemma.as_deref() == Some("ない"))
        })
        .collect();
    let direct_negatives: Vec<_> = negatives
        .iter()
        .filter(|atom| atom.head == Some(predicate_id) && atom.deprel == "aux")
        .collect();
    let one_negative = direct_negatives.len() == 1
        && negatives.len() == 1
        && matches!(
            direct_negatives[0].surface.as_str(),
            "ない" | "なかっ" | "ません" | "ん" | "ず" | "ぬ" | "ありません"
        );
    let polite_negative = direct_negatives.len() == 2
        && negatives.len() == 2
        && direct_negatives[0].surface == "ませ"
        && direct_negatives[1].surface == "ん";
    if !(one_negative || polite_negative) {
        return None;
    }

    Some(predicate_id)
}

pub(super) fn is_early_wake(atoms: &[Atom], predicate_id: usize) -> bool {
    let Some(degree) = atoms.iter().find(|atom| {
        !atom.is_locked
            && atom.surface == "あまり"
            && atom.upos == Some(faberline_nlp::doc::Upos::Adv)
    }) else {
        return false;
    };
    atoms.iter().any(|modifier| {
        !modifier.is_locked
            && modifier.doc_tok_idx == degree.head
            && modifier.upos == Some(faberline_nlp::doc::Upos::Adj)
            && modifier.lemma.as_deref() == Some("早い")
            && modifier.surface.ends_with('く')
            && modifier.deprel == "advcl"
            && modifier.head == Some(predicate_id)
            && atoms.iter().any(|action| {
                !action.is_locked
                    && action.doc_tok_idx == Some(predicate_id)
                    && action.lemma.as_deref() == Some("起きる")
            })
    })
}

pub(super) fn merge_degree_negation(adverbs: &mut Vec<String>, modifiers: &mut [String]) {
    let Some(degree) = adverbs.iter().position(|modifier| modifier == "不太") else {
        return;
    };
    let replacement =
        if let Some(negative) = modifiers.iter_mut().find(|modifier| *modifier == "不") {
            *negative = "不太".to_owned();
            true
        } else if let Some(negative) = modifiers.iter_mut().find(|modifier| *modifier == "沒有") {
            *negative = "沒怎麼".to_owned();
            true
        } else {
            false
        };
    if replacement {
        adverbs.remove(degree);
    }
}

#[cfg(test)]
fn is_candidate(atoms: &[Atom]) -> bool {
    predicate_id(atoms).is_some()
}

#[cfg(test)]
mod tests {
    use super::super::Atom;
    use super::{is_candidate, merge_degree_negation, predicate_id_for_target};
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::Span;
    use faberline_nlp::doc::{Upos, model::Backend};

    fn translate(source: &str, target: TargetVariant) -> String {
        let mut options = TranslateOptions::new(target);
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

    fn atom(surface: &str, upos: Upos, id: usize, head: Option<usize>, deprel: &str) -> Atom {
        Atom {
            span: Span {
                start_char: id,
                end_char: id + 1,
            },
            surface: surface.into(),
            lemma: None,
            upos: Some(upos),
            doc_tok_idx: Some(id),
            head,
            deprel: deprel.into(),
            is_locked: false,
        }
    }

    fn basic_negative() -> Vec<Atom> {
        let mut verb = atom("飲ま", Upos::Verb, 1, None, "root");
        verb.lemma = Some("飲む".into());
        vec![
            atom("あまり", Upos::Adv, 0, Some(1), "advmod"),
            verb,
            atom("ない", Upos::Aux, 2, Some(1), "aux"),
        ]
    }

    fn noun_phrase_amari() -> Vec<Atom> {
        let mut verb = atom("出さ", Upos::Verb, 3, None, "root");
        verb.lemma = Some("出す".into());
        vec![
            atom("驚き", Upos::Noun, 0, Some(2), "nmod"),
            atom("の", Upos::Adp, 1, Some(0), "case"),
            atom("あまり", Upos::Adv, 2, Some(3), "advmod"),
            verb,
            atom("ない", Upos::Aux, 4, Some(3), "aux"),
        ]
    }

    fn nominal_ability_negative() -> Vec<Atom> {
        let mut ability = atom("でき", Upos::Verb, 2, None, "root");
        ability.lemma = Some("できる".into());
        vec![
            atom("あまり", Upos::Adv, 0, Some(1), "advmod"),
            atom("参加", Upos::Noun, 1, Some(2), "compound"),
            ability,
            atom("ない", Upos::Aux, 3, Some(2), "aux"),
        ]
    }

    #[test]
    fn directly_attached_amari_negative_verb_is_a_candidate() {
        assert!(is_candidate(&basic_negative()));
    }

    #[test]
    fn polite_auxiliary_pair_is_one_negative_marker() {
        let mut atoms = basic_negative();
        atoms[2].surface = "ませ".into();
        atoms.push(atom("ん", Upos::Aux, 3, Some(1), "aux"));
        assert!(is_candidate(&atoms));
    }

    #[test]
    fn noun_phrase_amari_is_not_a_degree_adverb() {
        assert!(!is_candidate(&noun_phrase_amari()));
    }

    #[test]
    fn candidate_requires_the_unlocked_degree_adverb_and_its_own_negative_verb() {
        let cases = [
            {
                let mut atoms = basic_negative();
                atoms[0].is_locked = true;
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[1].is_locked = true;
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[2].is_locked = true;
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[0].surface = "めったに".into();
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[0].surface = "あまりにも".into();
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[0].upos = Some(Upos::Noun);
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[1].upos = None;
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[1].lemma = None;
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[0].surface = "余り".into();
                atoms[0].upos = Some(Upos::Noun);
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms[0].head = Some(99);
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms.pop();
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms.remove(0);
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms.push(atom("ない", Upos::Aux, 3, Some(1), "aux"));
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms.push(atom("なけれ", Upos::Aux, 3, Some(1), "aux"));
                atoms.push(atom("ば", Upos::Sconj, 4, Some(1), "mark"));
                atoms.push(atom("なら", Upos::Verb, 5, Some(1), "aux"));
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms.push(atom("わけ", Upos::Noun, 3, Some(1), "obl"));
                atoms.push(atom("では", Upos::Adp, 4, Some(3), "case"));
                atoms.push(atom("ない", Upos::Aux, 5, Some(1), "aux"));
                atoms
            },
            {
                let mut atoms = basic_negative();
                atoms.push(atom("な", Upos::Aux, 3, Some(1), "ja:prohibitive"));
                atoms
            },
            nominal_ability_negative(),
        ];
        for atoms in &cases {
            assert!(!is_candidate(atoms));
        }
    }

    #[test]
    fn amari_negative_verb_keeps_past_and_polite_forms() {
        for (source, expected) in [
            ("昨日、彼はあまり怒らなかった。", "昨天，他沒怎麼生氣。"),
            ("彼はあまり怒りません。", "他不太生氣。"),
            ("彼はあまり怒りませんでした。", "他沒怎麼生氣。"),
        ] {
            let target = translate(source, TargetVariant::ZhHant);
            assert_eq!(target, expected, "{source}");
        }
    }

    #[test]
    fn negative_manner_and_suru_actions_keep_the_degree_negation() {
        for (source, expected) in [
            ("私はあまり早く起きません。", "我不太早起。"),
            ("彼はあまり早く起きません。", "他不太早起。"),
            ("姉はあまり勉強しない。", "姊姊不太學習。"),
            ("あまり食べないし、あまり飲まない。", "不太吃，而且不太喝。"),
        ] {
            assert_eq!(
                translate(source, TargetVariant::ZhHant),
                expected,
                "{source}"
            );
        }
    }

    #[test]
    fn early_wake_rewrite_requires_the_early_wake_pair() {
        let early_run = translate("彼はあまり早く走らない。", TargetVariant::ZhHant);
        assert!(
            early_run.contains("不太") && early_run.contains("跑"),
            "{early_run}"
        );
        assert!(!early_run.contains("早起"), "{early_run}");
        assert!(!early_run.contains("不太不"), "{early_run}");
    }

    #[test]
    fn each_conjoined_negative_keeps_its_own_degree_scope() {
        let target = translate(
            "彼はあまり怒らないし、彼女もあまり笑わない。",
            TargetVariant::ZhHant,
        );
        assert!(target.contains("他不太生氣"), "{target}");
        assert!(target.contains("她也不太笑"), "{target}");
        assert!(!target.contains("不太不"), "{target}");
    }

    #[test]
    fn reported_negative_verbs_keep_the_reporting_phrase() {
        for (source, control, action, expected_action) in [
            (
                "彼はあまり来なかったそうです。",
                "彼は来なかったそうです。",
                "來",
                "沒怎麼來",
            ),
            (
                "この機械はあまり故障しないそうです。",
                "この機械は故障しないそうです。",
                "故障",
                "不太故障",
            ),
        ] {
            let target = translate(source, TargetVariant::ZhHant);
            let plain = translate(control, TargetVariant::ZhHant);
            assert!(
                !target.contains("不太不") && !target.contains("不太沒有"),
                "{target}"
            );
            assert!(target.contains(expected_action), "{target}");
            let target_report = target.rsplit_once(action).unwrap().1;
            let plain_report = plain.rsplit_once(action).unwrap().1;
            assert_eq!(target_report, plain_report, "{source}");
        }
    }

    #[test]
    fn potential_action_keeps_its_current_order_when_unmatched() {
        let target = translate("私はあまり参加できない。", TargetVariant::ZhHant);
        assert!(target.contains("不太"), "{target}");
        assert!(target.contains("參加") && target.contains("能"), "{target}");
        assert!(
            !target.contains("不太不") && !target.contains("不太沒有"),
            "{target}"
        );
    }

    #[test]
    fn lexical_inefficacy_remains_a_single_degree_negative() {
        assert_eq!(
            translate("彼はあまり効かない。", TargetVariant::ZhHant),
            "他不太起作用。"
        );
    }

    #[test]
    fn degree_negation_stays_with_its_own_verb() {
        let linked = translate(
            "彼はあまり怒らないが、弟は怒らない。",
            TargetVariant::ZhHant,
        );
        assert!(linked.contains("他不太生氣"), "{linked}");
        assert!(linked.contains("弟弟不生氣"), "{linked}");
    }

    #[test]
    fn quoted_negative_verb_keeps_the_degree_scope() {
        let quoted = translate(
            "彼は「私はあまり怒らない」と言った。",
            TargetVariant::ZhHant,
        );
        assert!(quoted.contains("不太生氣"), "{quoted}");
        assert!(
            !quoted.contains("不太不") && !quoted.contains("不太沒有"),
            "{quoted}"
        );
    }

    #[test]
    fn zh_hans_never_matches_the_zh_hant_rule() {
        let atoms = basic_negative();
        assert_eq!(
            predicate_id_for_target(TargetVariant::ZhHant, &atoms),
            Some(1)
        );
        assert_eq!(predicate_id_for_target(TargetVariant::ZhHans, &atoms), None);
    }

    #[test]
    fn directly_modified_negative_verbs_keep_one_degree_negation() {
        for (source, expected) in [
            ("彼はあまり怒らない。", "他不太生氣。"),
            ("一郎はあまり酒を飲まない。", "一郎不太喝酒。"),
        ] {
            assert_eq!(
                translate(source, TargetVariant::ZhHant),
                expected,
                "{source}"
            );
        }
    }

    #[test]
    fn missing_negative_prefix_keeps_the_original_degree_adverb() {
        let mut adverbs = vec!["不太".to_owned()];
        let mut modifiers = vec!["想".to_owned()];
        merge_degree_negation(&mut adverbs, &mut modifiers);
        assert_eq!(adverbs, ["不太"]);
        assert_eq!(modifiers, ["想"]);
    }
}
