use super::Atom;

// The positive matcher cases below must fail until the implementation commit.
#[cfg(test)]
fn is_candidate(_atoms: &[Atom]) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::is_candidate;
    use super::super::Atom;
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

    fn atom(
        surface: &str,
        upos: Upos,
        id: usize,
        head: Option<usize>,
        deprel: &str,
    ) -> Atom {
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
        vec![
            atom("あまり", Upos::Adv, 0, Some(1), "advmod"),
            atom("飲ま", Upos::Verb, 1, None, "root"),
            atom("ない", Upos::Aux, 2, Some(1), "aux"),
        ]
    }

    #[test]
    fn directly_attached_amari_negative_verb_is_a_candidate() {
        assert!(is_candidate(&basic_negative()));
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
                atoms[0].surface = "めったに".into();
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
        ];
        for atoms in &cases {
            assert!(!is_candidate(atoms));
        }
    }

    #[test]
    fn amari_negative_verb_keeps_past_and_polite_forms() {
        for source in [
            "昨日、彼はあまり怒らなかった。",
            "彼はあまり怒りません。",
            "彼はあまり怒りませんでした。",
        ] {
            let target = translate(source, TargetVariant::ZhHant);
            assert!(target.contains("不太") || target.contains("沒怎麼"), "{source} => {target}");
            assert!(!target.contains("不太不") && !target.contains("不太沒有"), "{target}");
        }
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
        let quoted = translate("彼は「私はあまり怒らない」と言った。", TargetVariant::ZhHant);
        assert!(quoted.contains("不太生氣"), "{quoted}");
        assert!(!quoted.contains("不太不") && !quoted.contains("不太沒有"), "{quoted}");
    }

    #[test]
    fn zh_hans_keeps_its_existing_rendering() {
        assert_eq!(
            translate("彼はあまり怒らない。", TargetVariant::ZhHans),
            "他不太不生气。"
        );
    }
}
