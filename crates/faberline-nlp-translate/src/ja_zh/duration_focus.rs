//! Keep Japanese だけ outside elapsed-duration number parsing.

use super::Atom;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Focus {
    None,
    Only,
    Emphasis,
}

pub(super) fn amount_atoms(atoms: &[Atom], allow_emphasis: bool) -> (&[Atom], Focus) {
    let Some((focus, amount)) = atoms.split_last() else {
        return (atoms, Focus::None);
    };
    let Some(unit) = amount.last() else {
        return (atoms, Focus::None);
    };
    let kind = match focus.surface.as_str() {
        "だけ" if focus.deprel == "discourse" => Focus::Only,
        "も" if allow_emphasis && focus.deprel == "case" => Focus::Emphasis,
        _ => return (atoms, Focus::None),
    };
    if !focus.is_locked
        && unit.doc_tok_idx.is_some()
        && focus.head == unit.doc_tok_idx
        && unit.span.end_char == focus.span.start_char
    {
        (amount, kind)
    } else {
        (atoms, Focus::None)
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

    fn assert_glossary_range(
        source: &str,
        target: &str,
        hits: &[crate::schema::GlossaryHit],
        canonical: &str,
        translated: &str,
    ) {
        let hit = hits
            .iter()
            .find(|hit| hit.canonical == canonical)
            .unwrap_or_else(|| panic!("missing {canonical} glossary hit"));
        let source_byte = source.find(canonical).unwrap();
        let source_start = source[..source_byte].chars().count();
        let target_byte = target.find(translated).unwrap();
        let target_start = target[..target_byte].chars().count();
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (source_start, source_start + canonical.chars().count()),
            "{canonical}"
        );
        assert_eq!(
            (hit.target_span.start_char, hit.target_span.end_char),
            (target_start, target_start + translated.chars().count()),
            "{canonical}"
        );
    }

    fn glossary_entry(canonical: &str, target: &str) -> crate::schema::GlossaryEntry {
        crate::schema::GlossaryEntry {
            canonical: canonical.to_owned(),
            surfaces: vec![canonical.to_owned()],
            targets: std::collections::BTreeMap::from([(
                TargetVariant::ZhHant,
                target.to_owned(),
            )]),
            ..Default::default()
        }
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

        let hour = translate("一時間も待ちました。");
        assert!(hour.contains("足足") && hour.contains("一個小時"), "{hour}");
        let ordinary_hour = translate("一時間待ちました。");
        assert!(!ordinary_hour.contains("足足"), "{ordinary_hour}");

        let count = translate("リンゴを三個も食べました。");
        assert!(!count.contains("足足"), "{count}");
        assert!(count.contains("蘋果"), "{count}");
    }

    #[test]
    fn multi_digit_durations_with_mo_keep_the_complete_amount_and_arguments() {
        assert_eq!(translate("三十分間も待ちました。"), "等待了足足三十分鐘。");

        for source in [
            "図書館で二十分間も勉強しました。",
            "二十分間も図書館で勉強しました。",
        ] {
            let text = translate(source);
            assert!(text.contains("圖書館"), "{source}: {text}");
            assert!(text.contains("學習"), "{source}: {text}");
            assert!(text.contains("足足二十分鐘"), "{source}: {text}");
        }

        for source in [
            "先生と三十分間も話しました。",
            "三十分間も先生と話しました。",
        ] {
            assert_eq!(translate(source), "跟老師說了足足三十分鐘。", "{source}");
        }

        for source in [
            "三十分間待ちました。",
            "先生と三十分間話しました。",
            "三十分間先生と話しました。",
        ] {
            assert!(!translate(source).contains("足足"), "{source}");
        }
    }

    #[test]
    fn mo_on_a_person_still_means_also() {
        let person_also = translate("先生も話しました。");
        assert_eq!(person_also, "老師也說了。");
    }

    #[test]
    fn time_mo_in_negative_and_quoted_text_keeps_its_other_scope() {
        for source in [
            "一分も待てない。",
            "一分も待ちませんでした。",
            "一分も待たなかった。",
        ] {
            let negative = translate(source);
            assert!(!negative.contains("足足"), "{source}: {negative}");
            assert!(negative.contains("等"), "{source}: {negative}");
        }

        let quoted = translate("ノートに「十分間も」をそのまま写しました。");
        assert!(quoted.contains("「十分間も」"), "{quoted}");
        assert!(!quoted.contains("足足"), "{quoted}");
    }

    #[test]
    fn negative_emphasis_on_an_adjacent_duration_keeps_its_scope() {
        assert_eq!(
            translate("三十分間も待てませんでした。"),
            "連三十分鐘都沒辦法等。"
        );

        let ordinary_negative = translate("三十分間待ちませんでした。");
        assert_eq!(ordinary_negative, "沒有等待三十分鐘。");

        let emphasized_ordinary_negative = translate("三十分間も待ちませんでした。");
        assert!(!emphasized_ordinary_negative.contains("連"));
        assert!(!emphasized_ordinary_negative.contains("足足"));
        assert!(emphasized_ordinary_negative.contains("沒有等待"));
        assert!(!emphasized_ordinary_negative.contains("辦法"));

        let short_negative = translate("一分も待てない。");
        assert_eq!(short_negative, "連一分鐘都等不了。");

        let positive = translate("三十分間も待ちました。");
        assert!(positive.contains("足足三十分鐘"), "{positive}");

        let person_also = translate("先生も三十分間待ちました。");
        assert!(person_also.contains("老師也"), "{person_also}");
        assert!(person_also.contains("三十分鐘"), "{person_also}");
        assert!(!person_also.contains("足足"), "{person_also}");
    }

    #[test]
    fn negative_ability_focus_follows_place_and_partner_order() {
        for (source, expected) in [
            (
                "四十分間も駅で待てませんでした。",
                "在車站連四十分鐘都沒辦法等。",
            ),
            (
                "駅で四十分間も待てませんでした。",
                "在車站連四十分鐘都沒辦法等。",
            ),
            (
                "五分間も友達と待てませんでした。",
                "跟朋友連五分鐘都沒辦法等。",
            ),
            ("二時間も友人と待てない。", "跟朋友連兩個小時都等不了。"),
        ] {
            assert_eq!(translate(source), expected, "{source}");
        }
    }

    #[test]
    fn negative_ability_keeps_a_partner_before_the_duration() {
        assert_eq!(
            translate("友達と五分間も待てませんでした。"),
            "跟朋友連五分鐘都沒辦法等。"
        );
        assert_eq!(
            translate("先生と五分間も待てませんでした。"),
            "跟老師連五分鐘都沒辦法等。"
        );
        assert_eq!(
            translate("友人と二時間も待てない。"),
            "跟朋友連兩個小時都等不了。"
        );
    }

    #[test]
    fn negative_five_stem_ability_keeps_person_and_polarity() {
        assert_eq!(
            translate("彼は三十分間も歩けませんでした。"),
            "他連三十分鐘都沒辦法走。"
        );
        assert_eq!(
            translate("彼は三十分間も歩けなかった。"),
            "他連三十分鐘都沒辦法走。"
        );
        assert_eq!(translate("三十分間も歩けない。"), "連三十分鐘都走不了。");

        let ordinary_negative = translate("三十分間も歩きませんでした。");
        assert!(!ordinary_negative.contains("沒辦法"), "{ordinary_negative}");
        assert!(!ordinary_negative.contains("等不了"), "{ordinary_negative}");

        for source in [
            "窓を三十分間も開けなかった。",
            "荷物を三十分間も届けなかった。",
        ] {
            let ordinary_ichidan = translate(source);
            assert!(
                !ordinary_ichidan.contains("沒辦法"),
                "{source}: {ordinary_ichidan}"
            );
            assert!(
                !ordinary_ichidan.contains("不了"),
                "{source}: {ordinary_ichidan}"
            );
        }

        let passive = translate("彼は三十分間も先生に褒められませんでした。");
        assert!(!passive.contains("沒辦法"), "{passive}");
        assert!(!passive.contains("走不了"), "{passive}");
    }

    #[test]
    fn ordinary_negative_verbs_with_duration_mo_do_not_become_inability() {
        for source in [
            "雪は三十分間も溶けなかった。",
            "氷は三十分間も溶けなかった。",
            "雪が三十分間も溶けませんでした。",
            "三十分間も開けなかった。",
            "三十分間も続けなかった。",
            "彼は三十分間も止めなかった。",
            "三十分間も止めませんでした。",
        ] {
            let text = translate(source);
            assert!(!text.contains("沒辦法"), "{source}: {text}");
            assert!(!text.contains("不了"), "{source}: {text}");
        }
    }

    #[test]
    fn negative_duration_keeps_glossary_terms_in_place() {
        let mut glossary = TranslationGlossary::new();
        let entry = |source: &str, target: &str| crate::schema::GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: std::collections::BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..Default::default()
        };
        glossary.places.push(entry("駅", "指定車站"));
        glossary.actors.push(entry("友達", "指定朋友"));

        let station = analyze_and_translate(
            "四十分間も駅で待てませんでした。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(station.target_text, "在指定車站連四十分鐘都沒辦法等。");
        let [station_hit] = station.glossary_hits.as_slice() else {
            panic!("expected one station glossary hit");
        };
        assert_eq!(
            (
                station_hit.source_span.start_char,
                station_hit.source_span.end_char
            ),
            (5, 6)
        );
        assert_eq!(
            (
                station_hit.target_span.start_char,
                station_hit.target_span.end_char
            ),
            (1, 5)
        );

        let friend = analyze_and_translate(
            "五分間も友達と待てませんでした。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(friend.target_text, "跟指定朋友連五分鐘都沒辦法等。");
        let [friend_hit] = friend.glossary_hits.as_slice() else {
            panic!("expected one friend glossary hit");
        };
        assert_eq!(
            (
                friend_hit.source_span.start_char,
                friend_hit.source_span.end_char
            ),
            (4, 6)
        );
        assert_eq!(
            (
                friend_hit.target_span.start_char,
                friend_hit.target_span.end_char
            ),
            (1, 5)
        );

        let friend_first = analyze_and_translate(
            "友達と五分間も待てませんでした。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(friend_first.target_text, "跟指定朋友連五分鐘都沒辦法等。");
        let [friend_first_hit] = friend_first.glossary_hits.as_slice() else {
            panic!("expected one friend glossary hit");
        };
        assert_eq!(
            (
                friend_first_hit.source_span.start_char,
                friend_first_hit.source_span.end_char
            ),
            (0, 2)
        );
        assert_eq!(
            (
                friend_first_hit.target_span.start_char,
                friend_first_hit.target_span.end_char
            ),
            (1, 5)
        );
    }

    #[test]
    fn negative_duration_before_a_following_action_stays_on_the_negative_clause() {
        assert_eq!(
            translate("四十分間も待たずに帰りました。"),
            "還沒等滿四十分鐘就回去了。"
        );
        assert_eq!(
            translate("二十分間も待たずに出発しました。"),
            "還沒等滿二十分鐘就出發了。"
        );
    }

    #[test]
    fn comma_after_negative_wait_keeps_the_duration_and_return_to_reception() {
        assert_eq!(
            translate("四十分間も待たずに、受付へ戻りました。"),
            "還沒等滿四十分鐘，就回到櫃檯了。"
        );
    }

    #[test]
    fn comma_after_negative_wait_keeps_the_duration_and_return_to_station() {
        assert_eq!(
            translate("三十分間も待たずに、駅へ帰りました。"),
            "還沒等滿三十分鐘，就回到車站了。"
        );
    }

    #[test]
    fn comma_wait_keeps_the_actor_and_the_matrix_negation() {
        let with_actor = translate("彼は三十分間も待たずに、駅へ帰りました。");
        assert!(with_actor.contains("他"), "{with_actor}");
        assert!(with_actor.contains("還沒等滿三十分鐘"), "{with_actor}");
        assert!(with_actor.contains("就"), "{with_actor}");
        assert!(with_actor.contains("車站"), "{with_actor}");

        let matrix_negative = translate("三十分間も待たずに、駅へ帰らなかった。");
        let (_, matrix_action) = matrix_negative
            .split_once("就")
            .unwrap_or_else(|| panic!("missing incomplete-wait connector: {matrix_negative}"));
        assert!(matrix_action.contains("沒"), "{matrix_negative}");
        assert!(matrix_action.contains("車站"), "{matrix_negative}");
        assert!(matrix_action.contains("回"), "{matrix_negative}");
    }

    #[test]
    fn comma_wait_keeps_locked_place_glossary_and_character_ranges() {
        let source = "三十分間も待たずに、駅へ帰りました。";
        let mut glossary = TranslationGlossary::new();
        glossary.places.push(crate::schema::GlossaryEntry {
            canonical: "駅".to_owned(),
            surfaces: vec!["駅".to_owned()],
            targets: std::collections::BTreeMap::from([(
                TargetVariant::ZhHant,
                "松山站".to_owned(),
            )]),
            ..Default::default()
        });
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one place glossary hit");
        };
        assert_eq!(result.target_text, "還沒等滿三十分鐘，就回到松山站了。");
        let source_start = source.chars().position(|c| c == '駅').unwrap();
        let target_start = result.target_text.find("松山站").unwrap();
        let target_start = result.target_text[..target_start].chars().count();
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (source_start, source_start + 1)
        );
        assert_eq!(
            (hit.target_span.start_char, hit.target_span.end_char),
            (target_start, target_start + "松山站".chars().count())
        );
    }

    #[test]
    fn comma_wait_does_not_cross_a_different_punctuation_mark_or_quote() {
        let no_duration = translate("先生を待たずに、駅へ帰りました。");
        assert!(!no_duration.contains("還沒等滿"), "{no_duration}");
        assert!(!no_duration.contains("就"), "{no_duration}");

        let mut duration_glossary = TranslationGlossary::new();
        duration_glossary
            .objects
            .push(crate::schema::GlossaryEntry {
                canonical: "三十分間".to_owned(),
                surfaces: vec!["三十分間".to_owned()],
                targets: std::collections::BTreeMap::from([(
                    TargetVariant::ZhHant,
                    "指定時長".to_owned(),
                )]),
                ..Default::default()
            });
        let locked_duration = analyze_and_translate(
            "三十分間も待たずに、駅へ帰りました。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &duration_glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text;
        assert!(locked_duration.contains("指定時長"), "{locked_duration}");
        assert!(!locked_duration.contains("就"), "{locked_duration}");

        let exclamation = translate("三十分間も待たずに！駅へ帰りました。");
        assert!(!exclamation.contains("還沒等滿"), "{exclamation}");

        let extra_comma = translate("三十分間も待たずに、、駅へ帰りました。");
        assert!(!extra_comma.contains("還沒等滿"), "{extra_comma}");

        let positive = translate("三十分間も待ってから、駅へ帰りました。");
        assert!(!positive.contains("還沒等滿"), "{positive}");
        assert!(positive.contains("三十分鐘"), "{positive}");
        assert!(positive.contains("車站"), "{positive}");
        assert!(positive.contains("回"), "{positive}");

        let quoted = translate("ノートに「三十分間も待たずに」をそのまま写しました。");
        assert!(quoted.contains("「三十分間も待たずに」"), "{quoted}");
    }

    #[test]
    fn comma_wait_can_lead_to_an_action_other_than_returning() {
        assert_eq!(
            translate("二十分間も待たずに、出発しました。"),
            "還沒等滿二十分鐘，就出發了。"
        );
    }

    #[test]
    fn comma_wait_keeps_the_waited_for_object_before_the_duration() {
        assert_eq!(
            translate("彼女は友達を三十分間も待たずに、駅へ帰りました。"),
            "她等朋友還不到三十分鐘，就回到車站了。"
        );
        assert_eq!(
            translate("彼女は友達を五分も待たずに、駅へ戻りました。"),
            "她等朋友還不到五分鐘，就回到車站了。"
        );
    }

    #[test]
    fn comma_wait_keeps_object_and_place_glossary_ranges() {
        let source = "佐藤さんは先生を三十分間も待たずに、駅へ帰りました。";
        let mut glossary = TranslationGlossary::new();
        let entry = |canonical: &str, target: &str| crate::schema::GlossaryEntry {
            canonical: canonical.to_owned(),
            surfaces: vec![canonical.to_owned()],
            targets: std::collections::BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..Default::default()
        };
        glossary.actors.push(entry("佐藤さん", "佐藤老師"));
        glossary.objects.push(entry("先生", "陳老師"));
        glossary.places.push(entry("駅", "台北車站"));

        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            result.target_text,
            "佐藤老師等陳老師還不到三十分鐘，就回到台北車站了。"
        );
        for (canonical, expected) in [
            ("佐藤さん", "佐藤老師"),
            ("先生", "陳老師"),
            ("駅", "台北車站"),
        ] {
            let hit = result
                .glossary_hits
                .iter()
                .find(|hit| hit.canonical == canonical)
                .unwrap_or_else(|| panic!("missing {canonical} glossary hit"));
            let source_start = source.find(canonical).unwrap();
            let source_start = source[..source_start].chars().count();
            let target_start = result.target_text.find(expected).unwrap();
            let target_start = result.target_text[..target_start].chars().count();
            assert_eq!(
                (hit.source_span.start_char, hit.source_span.end_char),
                (source_start, source_start + canonical.chars().count()),
                "{canonical}"
            );
            assert_eq!(
                (hit.target_span.start_char, hit.target_span.end_char),
                (target_start, target_start + expected.chars().count()),
                "{canonical}"
            );
        }
    }

    #[test]
    fn comma_wait_keeps_waiting_companion_separate_from_the_destination() {
        assert_eq!(
            translate("三十分間も待たずに、同行者と駅へ帰りました。"),
            "還沒等滿三十分鐘，就跟同行者回到車站了。"
        );
        assert_eq!(
            translate("友達と三十分間も待たずに、駅へ帰りました。"),
            "還沒等滿三十分鐘，就跟朋友回到車站了。"
        );
    }

    #[test]
    fn comma_wait_carries_one_waiting_companion_to_an_unambiguous_return() {
        let source = "美咲と五分も待たずに、図書館へ戻りました。";
        let mut glossary = TranslationGlossary::new();
        let entry = |canonical: &str, target: &str| crate::schema::GlossaryEntry {
            canonical: canonical.to_owned(),
            surfaces: vec![canonical.to_owned()],
            targets: std::collections::BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..Default::default()
        };
        glossary.actors.push(entry("美咲", "美咲老師"));
        glossary.places.push(entry("図書館", "城中圖書館"));

        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            result.target_text,
            "還沒等滿五分鐘，就跟美咲老師回到城中圖書館了。"
        );
        for (canonical, target) in [("美咲", "美咲老師"), ("図書館", "城中圖書館")] {
            let hit = result
                .glossary_hits
                .iter()
                .find(|hit| hit.canonical == canonical)
                .unwrap_or_else(|| panic!("missing {canonical} glossary hit"));
            let source_start = source.find(canonical).unwrap();
            let source_start = source[..source_start].chars().count();
            let target_start = result.target_text.find(target).unwrap();
            let target_start = result.target_text[..target_start].chars().count();
            assert_eq!(
                (hit.source_span.start_char, hit.source_span.end_char),
                (source_start, source_start + canonical.chars().count()),
                "{canonical}"
            );
            assert_eq!(
                (hit.target_span.start_char, hit.target_span.end_char),
                (target_start, target_start + target.chars().count()),
                "{canonical}"
            );
        }
    }

    #[test]
    fn comma_wait_keeps_an_actor_glossary_companion_separate_from_the_destination() {
        let source = "三十分間も待たずに、同行者と駅へ帰りました。";
        let mut glossary = TranslationGlossary::new();
        glossary
            .actors
            .push(glossary_entry("同行者", "同行夥伴甲"));
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            result.target_text,
            "還沒等滿三十分鐘，就跟同行夥伴甲回到車站了。"
        );
        assert_glossary_range(
            source,
            &result.target_text,
            &result.glossary_hits,
            "同行者",
            "同行夥伴甲",
        );
    }

    #[test]
    fn comma_wait_keeps_actor_and_place_glossaries_as_separate_arguments() {
        let source = "三十分間も待たずに、同行者と駅へ帰りました。";
        let mut glossary = TranslationGlossary::new();
        glossary
            .actors
            .push(glossary_entry("同行者", "同行夥伴甲"));
        glossary
            .places
            .push(glossary_entry("駅", "台北車站"));
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(result.target_text, "還沒等滿三十分鐘，就跟同行夥伴甲回到台北車站了。");
        assert_glossary_range(
            source,
            &result.target_text,
            &result.glossary_hits,
            "同行者",
            "同行夥伴甲",
        );
        assert_glossary_range(
            source,
            &result.target_text,
            &result.glossary_hits,
            "駅",
            "台北車站",
        );
    }

    #[test]
    fn comma_wait_keeps_a_friend_and_place_glossary_separate_from_the_return() {
        let friend_source = "三十分間も待たずに、友達と駅へ帰りました。";
        let mut friend_and_place = TranslationGlossary::new();
        friend_and_place
            .actors
            .push(glossary_entry("友達", "朋友甲"));
        friend_and_place
            .places
            .push(glossary_entry("駅", "北站"));
        let friend_result = analyze_and_translate(
            friend_source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &friend_and_place,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(
            friend_result.target_text,
            "還沒等滿三十分鐘，就跟朋友甲回到北站了。"
        );
        assert_glossary_range(
            friend_source,
            &friend_result.target_text,
            &friend_result.glossary_hits,
            "友達",
            "朋友甲",
        );
        assert_glossary_range(
            friend_source,
            &friend_result.target_text,
            &friend_result.glossary_hits,
            "駅",
            "北站",
        );
    }

    #[test]
    fn comma_wait_keeps_companions_in_their_own_clauses_when_context_conflicts() {
        let explicit_subject = translate("友達と三十分間も待たずに、彼は一人で駅へ帰りました。");
        assert!(
            explicit_subject.starts_with("跟朋友還沒等滿三十分鐘"),
            "{explicit_subject}"
        );
        assert!(explicit_subject.contains("他"), "{explicit_subject}");
        assert!(
            explicit_subject.contains("一人") || explicit_subject.contains("一個人"),
            "{explicit_subject}"
        );
        assert!(explicit_subject.contains("車站"), "{explicit_subject}");
        assert!(!explicit_subject.contains("就跟朋友"), "{explicit_subject}");

        let together = translate("友達と一緒に三十分間も待たずに、駅へ帰りました。");
        assert!(!together.contains("就跟朋友"), "{together}");
        assert!(together.contains("朋友"), "{together}");
        assert!(together.contains("一起"), "{together}");
        assert!(together.contains("車站"), "{together}");

        let later_companion = translate("友達と三十分間も待たずに、同行者と駅へ帰りました。");
        assert!(
            later_companion.starts_with("跟朋友還沒等滿三十分鐘"),
            "{later_companion}"
        );
        assert!(later_companion.contains("同行者"), "{later_companion}");
        assert!(later_companion.contains("車站"), "{later_companion}");

        let non_return = translate("友達と三十分間も待たずに、駅で本を読みました。");
        assert!(
            non_return.starts_with("跟朋友還沒等滿三十分鐘"),
            "{non_return}"
        );
        assert!(non_return.contains("讀"), "{non_return}");
        assert!(!non_return.contains("就跟朋友"), "{non_return}");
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
}
