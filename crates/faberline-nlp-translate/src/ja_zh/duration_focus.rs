//! Keep Japanese だけ outside elapsed-duration number parsing.

use super::Atom;

pub(super) fn amount_atoms(atoms: &[Atom]) -> (&[Atom], bool) {
    let Some((focus, amount)) = atoms.split_last() else {
        return (atoms, false);
    };
    let Some(unit) = amount.last() else {
        return (atoms, false);
    };
    if !focus.is_locked
        && focus.surface == "だけ"
        && focus.deprel == "discourse"
        && unit.doc_tok_idx.is_some()
        && focus.head == unit.doc_tok_idx
        && unit.span.end_char == focus.span.start_char
    {
        (amount, true)
    } else {
        (atoms, false)
    }
}

pub(super) fn rebind_partner(
    group: &mut super::Bunsetsu,
    amount: &[Atom],
    owner: usize,
    doc: &super::Document,
) -> bool {
    let Some(case) = group
        .atoms
        .iter()
        .find(|atom| !atom.is_locked && atom.surface == "と" && atom.deprel == "case")
        .cloned()
    else {
        return false;
    };
    let Some(noun) = group
        .atoms
        .iter_mut()
        .find(|atom| atom.doc_tok_idx == case.head)
    else {
        return false;
    };
    if noun.is_locked
        || noun.span.end_char != case.span.start_char
        || !amount.iter().any(|atom| atom.doc_tok_idx == noun.head)
        || !super::elapsed_partner(noun, &case, amount)
    {
        return false;
    }
    noun.head = Some(owner);
    let Some(sentence) = noun
        .doc_tok_idx
        .and_then(|index| doc.tokens.get(index))
        .map(|token| token.sentence)
    else {
        return false;
    };
    *group = super::classify_bunsetsu(std::mem::take(&mut group.atoms), doc, sentence);
    true
}

#[cfg(test)]
mod tests {
    use crate::{
        Backend, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };

    fn translate(source: &str) -> String {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn only_after_elapsed_duration_limits_the_duration() {
        assert_eq!(
            translate("先生と三十分間だけ話しました。"),
            "跟老師只說了三十分鐘。"
        );
    }

    #[test]
    fn other_count_and_action_are_still_limited_by_duration_focus() {
        let reading = translate("本を一時間だけ読みました。");
        assert!(reading.contains("一個小時"), "{reading}");
        assert!(reading.contains("只"), "{reading}");
        assert!(reading.contains("讀"), "{reading}");

        let ordinary_reading = translate("本を一時間読みました。");
        assert!(ordinary_reading.contains("一個小時"), "{ordinary_reading}");
        assert!(!ordinary_reading.contains("只"), "{ordinary_reading}");
    }

    #[test]
    fn duration_focus_keeps_partner_and_phone_method_with_the_action() {
        let focused = translate("鈴木さんと一時間だけ電話で話しました。");
        assert_eq!(focused, "用電話跟鈴木只說了一個小時。");

        let ordinary = translate("鈴木さんと一時間電話で話しました。");
        assert!(ordinary.contains("鈴木"), "{ordinary}");
        assert!(ordinary.contains("電話"), "{ordinary}");
        assert!(ordinary.contains("一個小時"), "{ordinary}");
        assert!(!ordinary.contains("只"), "{ordinary}");

        let focused_at_library = translate("一時間だけ図書館で勉強しました。");
        assert!(
            focused_at_library.contains("圖書館"),
            "{focused_at_library}"
        );
        assert!(
            focused_at_library.contains("一個小時"),
            "{focused_at_library}"
        );
        assert!(focused_at_library.contains("只"), "{focused_at_library}");

        let ordinary_at_library = translate("一時間図書館で勉強しました。");
        assert!(
            ordinary_at_library.contains("圖書館"),
            "{ordinary_at_library}"
        );
        assert!(
            ordinary_at_library.contains("一個小時"),
            "{ordinary_at_library}"
        );
        assert!(!ordinary_at_library.contains("只"), "{ordinary_at_library}");

        let deadline = translate("一時間で仕事が終わりました。");
        assert!(
            ["一時間", "一小時", "一個小時"]
                .iter()
                .any(|hour| deadline.contains(hour)),
            "{deadline}"
        );
        assert!(deadline.contains("結束"), "{deadline}");
        assert!(!deadline.contains("只"), "{deadline}");
    }

    #[test]
    fn ordinary_duration_stays_unfocused() {
        let plain = translate("先生と三十分間話しました。");
        assert_eq!(plain, "跟老師說了三十分鐘。");
    }

    #[test]
    fn partner_only_focus_does_not_become_duration_focus() {
        for source in ["先生だけと話しました。", "先生とだけ話しました。"] {
            let partner_focus = translate(source);
            assert!(partner_focus.contains("老師"), "{source}: {partner_focus}");
            assert!(partner_focus.contains("只"), "{source}: {partner_focus}");
            assert!(!partner_focus.contains("分鐘"), "{source}: {partner_focus}");
        }
    }

    #[test]
    fn degree_and_emphatic_particles_keep_their_scope() {
        let degree = translate("十分に話しました。");
        assert!(!degree.contains("分鐘"), "{degree}");

        let duration_emphasis = translate("先生と十分間も話しました。");
        assert_eq!(duration_emphasis, "跟老師說了足足十分鐘。");
        assert!(!duration_emphasis.contains("只"), "{duration_emphasis}");
    }

    #[test]
    fn mo_on_a_person_still_means_also() {
        let person_also = translate("先生も話しました。");
        assert_eq!(person_also, "老師也說了。");
    }

    #[test]
    fn time_mo_in_negative_and_quoted_text_keeps_its_other_scope() {
        let negative = translate("一分も待てない。");
        assert!(!negative.contains("足足"), "{negative}");
        assert!(negative.contains("等"), "{negative}");

        let quoted = translate("ノートに「十分間も」をそのまま写しました。");
        assert!(quoted.contains("「十分間も」"), "{quoted}");
        assert!(!quoted.contains("足足"), "{quoted}");
    }

    #[test]
    fn focused_duration_preserves_a_user_supplied_actor_glossary_term() {
        let mut glossary = TranslationGlossary::new();
        glossary.actors.push(crate::schema::GlossaryEntry {
            canonical: "先生".to_owned(),
            surfaces: vec!["先生".to_owned()],
            targets: std::collections::BTreeMap::from([(
                TargetVariant::ZhHant,
                "陳老師".to_owned(),
            )]),
            ..Default::default()
        });
        let source = "先生と三十分間だけ話しました。";
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.target_text, "跟陳老師只說了三十分鐘。");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one glossary hit");
        };
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (0, 2)
        );
        assert_eq!(
            (hit.target_span.start_char, hit.target_span.end_char),
            (1, 4)
        );
    }

    #[test]
    fn emphasized_duration_preserves_a_user_supplied_actor_glossary_term() {
        let mut glossary = TranslationGlossary::new();
        glossary.actors.push(crate::schema::GlossaryEntry {
            canonical: "先生".to_owned(),
            surfaces: vec!["先生".to_owned()],
            targets: std::collections::BTreeMap::from([(
                TargetVariant::ZhHant,
                "陳老師".to_owned(),
            )]),
            ..Default::default()
        });
        let result = analyze_and_translate(
            "先生と十分間も話しました。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.target_text, "跟陳老師說了足足十分鐘。");
    }
}
