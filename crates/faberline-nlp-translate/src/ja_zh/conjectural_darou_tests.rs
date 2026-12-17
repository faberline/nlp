use crate::{
    GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
};
use faberline_nlp::doc::model::Backend;
use std::collections::BTreeMap;

fn translate(source: &str, target: TargetVariant) -> String {
    translate_with_glossary(source, target, &TranslationGlossary::new())
}

fn translate_with_glossary(
    source: &str,
    target: TargetVariant,
    glossary: &TranslationGlossary,
) -> String {
    analyze_and_translate(
        source,
        &TranslateOptions::new(target),
        glossary,
        None,
        Backend::Onnx,
    )
    .expect("translate Japanese without a model")
    .target_text
}

#[test]
fn conjecture_statements_keep_polarity_and_do_not_become_questions() {
    assert_eq!(
        translate("彼に理由がある。", TargetVariant::ZhHant),
        "他有理由。"
    );
    for (source, expected) in [
        ("彼は明日来るのだろう。", "大概他明天來吧。"),
        ("彼は明日来るだろう", "大概他明天來吧"),
        ("彼は明日来るでしょう。", "大概他明天來吧。"),
        ("彼は明日来ないでしょう。", "大概他明天不來吧。"),
        ("彼にも何か理由があるのだろう。", "大概他也有什麼理由吧。"),
    ] {
        assert_eq!(
            translate(source, TargetVariant::ZhHant),
            expected,
            "{source}"
        );
    }
}

#[test]
fn conjectural_questions_and_plain_questions_keep_their_question_scope() {
    for (source, expected) in [
        ("彼は明日来るだろうか？", "他明天來嗎？"),
        ("彼は明日来るか？", "他明天來嗎？"),
    ] {
        assert_eq!(
            translate(source, TargetVariant::ZhHant),
            expected,
            "{source}"
        );
    }
    let joke = translate("あれは何かの冗談だろうか？", TargetVariant::ZhHant);
    assert!(
        joke.contains("某種玩笑") && joke.ends_with("嗎？"),
        "{joke}"
    );
    assert!(!joke.contains("嗎嗎") && !joke.contains("？？"), "{joke}");
    let wh_question = translate("彼はいつ来るだろうか？", TargetVariant::ZhHant);
    assert!(
        wh_question.ends_with('？') && !wh_question.ends_with("嗎？"),
        "{wh_question}"
    );
    for (source, retained) in [
        ("彼は何時に来るだろうか？", "何時"),
        ("彼はなぜ来るだろうか？", "為什麼"),
        ("彼はどこに行くだろうか？", "哪裡"),
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(text.contains(retained), "{source}: {text}");
        assert!(
            text.ends_with('？') && !text.ends_with("嗎？"),
            "{source}: {text}"
        );
    }
}

#[test]
fn causal_node_and_nonterminal_conjecture_do_not_take_a_final_modal() {
    let causal = translate("彼が来るので、私は帰る。", TargetVariant::ZhHant);
    assert!(
        !causal.contains("大概") && !causal.contains("吧？"),
        "{causal}"
    );

    let continuing = translate("彼は明日来るだろうと思う。", TargetVariant::ZhHant);
    assert_eq!(continuing, "我覺得大概他明天來吧。");
}

#[test]
fn simplified_chinese_does_not_receive_the_hant_modal_rule() {
    let translated = translate("彼は明日来るでしょう。", TargetVariant::ZhHans);
    assert!(!translated.contains("吧"), "{translated}");
}

#[test]
fn conjecture_adverb_does_not_split_multi_character_glossary_subjects() {
    for target in ["他們", "那台機器"] {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "彼".into(),
            surfaces: vec!["彼".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
            ..GlossaryEntry::default()
        });
        let text =
            translate_with_glossary("彼は明日来るだろう。", TargetVariant::ZhHant, &glossary);
        assert!(text.starts_with(&format!("大概{target}")), "{text}");
        assert!(text.ends_with("吧。"), "{text}");
    }
    let plain = translate("彼は明日来る。", TargetVariant::ZhHant);
    assert!(!plain.contains("大概") && !plain.contains("吧"), "{plain}");
}

#[test]
fn quoted_dative_talk_uses_the_listener_and_keeps_the_recipient() {
    assert_eq!(
        translate("「私に話があるのでしょう？」", TargetVariant::ZhHant),
        "「你有話要跟我說吧？」"
    );
    assert_eq!(
        translate("「彼に話があるのでしょう？」", TargetVariant::ZhHant),
        "「你有話要跟他說吧？」"
    );
    assert_eq!(
        translate("「彼に話がないのでしょう？」", TargetVariant::ZhHant),
        "「你沒有話要跟他說吧？」"
    );
    let topic = translate("「私は話があるのでしょう？」", TargetVariant::ZhHant);
    assert_eq!(topic, "「我有話吧？」");
    assert!(!topic.contains("你有話要跟"), "{topic}");
    let explicit = translate("「彼は私に話があるのでしょう？」", TargetVariant::ZhHant);
    assert!(
        explicit.contains("他") && explicit.contains("話"),
        "{explicit}"
    );
    assert!(!explicit.contains("你有話要跟"), "{explicit}");
    let modified = translate(
        "「今日、私に大切な話があるのでしょう？」",
        TargetVariant::ZhHant,
    );
    assert!(
        modified.contains("今天") && modified.contains("話"),
        "{modified}"
    );
    assert!(!modified.contains("你有話要跟"), "{modified}");
    let outside = translate("私に話があるのでしょう？", TargetVariant::ZhHant);
    assert!(
        outside.ends_with("吧？") && !outside.contains("你有話要跟"),
        "{outside}"
    );
}

#[test]
fn a_locked_talk_term_is_not_rewritten_by_the_dative_question_rule() {
    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "話".into(),
        surfaces: vec!["話".into()],
        targets: BTreeMap::from([(TargetVariant::ZhHant, "機密訊息".into())]),
        ..GlossaryEntry::default()
    });
    let text = translate_with_glossary(
        "「私に話があるのでしょう？」",
        TargetVariant::ZhHant,
        &glossary,
    );
    assert!(
        text.contains("機密訊息") && text.ends_with("吧？」"),
        "{text}"
    );
    assert!(!text.contains("你有話要跟"), "{text}");
}

#[test]
fn plain_何か_clause_does_not_receive_modal_adverbs() {
    let plain = translate("彼は何か理由がある。", TargetVariant::ZhHant);
    assert!(!plain.contains("大概") && !plain.contains("吧"), "{plain}");
    let modal = translate("彼にも何か理由があるのだろう。", TargetVariant::ZhHant);
    assert_eq!(modal, "大概他也有什麼理由吧。");
}

#[test]
fn an_adverbial_negative_keeps_its_plain_clause_content_under_conjecture() {
    let plain = translate("彼はあまり怒らない。", TargetVariant::ZhHant);
    let conjecture = translate("彼はあまり怒らないでしょう。", TargetVariant::ZhHant);
    let plain_clause = plain.strip_suffix('。').expect("plain statement period");
    assert_eq!(conjecture, format!("大概{plain_clause}吧。"));
}

#[test]
fn a_nominal_yes_no_question_preserves_the_demonstrative_and_noun() {
    assert_eq!(
        translate("あれは何かの冗談だろうか？", TargetVariant::ZhHant),
        "那個是某種玩笑嗎？"
    );
}

#[test]
fn indefinite_noun_predicates_keep_the_indefinite_and_conjectural_polarity() {
    let question = translate("何の理由だろうか？", TargetVariant::ZhHant);
    assert!(
        question.contains("什麼") && !question.contains("某種"),
        "{question}"
    );
    for (source, expected) in [
        ("何かの理由だろう。", "大概是某種理由吧。"),
        ("それは何かの理由だろう。", "大概那個是某種理由吧。"),
        ("何かの理由でしょうか？", "是某種理由嗎？"),
        (
            "この箱には何か入っているのだろう。",
            "大概這個箱子裡有什麼吧。",
        ),
        (
            "あの機械は何か問題があるでしょう。",
            "大概那台機器有什麼問題吧。",
        ),
    ] {
        assert_eq!(
            translate(source, TargetVariant::ZhHant),
            expected,
            "{source}"
        );
    }
}

#[test]
fn noun_predicates_keep_the_copula_and_negative_scope() {
    for (source, expected) in [
        ("彼は学生なのだろう。", "大概他是學生吧。"),
        ("彼は学生でしょう。", "大概他是學生吧。"),
        ("彼女は先生だろう。", "大概她是老師吧。"),
        ("彼は学生ではないだろう。", "大概他不是學生吧。"),
        ("彼は学生でしょうか。", "他是學生嗎？"),
    ] {
        assert_eq!(
            translate(source, TargetVariant::ZhHant),
            expected,
            "{source}"
        );
    }
}

#[test]
fn modal_question_marks_follow_the_source_question_form() {
    for (source, expected) in [
        ("彼は来るだろうか。", "他來嗎？"),
        ("彼は来るでしょうか。", "他來嗎？"),
        ("彼は来るだろう？", "他會來吧？"),
        ("彼は来るでしょう？", "他會來吧？"),
    ] {
        assert_eq!(
            translate(source, TargetVariant::ZhHant),
            expected,
            "{source}"
        );
    }
}

#[test]
fn quoted_wh_conjecture_is_a_self_question_and_indefinites_stay_statements() {
    let self_question = translate(
        "「何時に着くのだろう」と彼は考えた。",
        TargetVariant::ZhHant,
    );
    assert!(
        (self_question.contains("幾點") || self_question.contains("何時"))
            && self_question.contains("抵達")
            && self_question.contains("？」"),
        "{self_question}"
    );
    assert!(
        !self_question.contains("大概") && !self_question.contains("吧"),
        "{self_question}"
    );
    assert!(!self_question.contains("嗎"), "{self_question}");

    for source in [
        "彼らはいつか来るのだろう。",
        "彼はどこかに行くだろう。",
        "誰か来るでしょう。",
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains("大概") && text.ends_with("吧。"),
            "{source}: {text}"
        );
        assert!(!text.contains("嗎"), "{source}: {text}");
    }

    for source in [
        "あの箱には何か入っているのだろう。",
        "この箱には何か置いてあるのでしょう。",
        "この古い箱には何か入っていたのだろう。",
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains("大概") && text.ends_with("吧。"),
            "{source}: {text}"
        );
        assert!(
            text.contains("什麼") && !text.contains("嗎"),
            "{source}: {text}"
        );
        if source.contains("古い") {
            assert!(text.contains("舊"), "{source}: {text}");
        }
    }
}

#[test]
fn nominal_inference_keeps_both_locked_terms_around_the_copula() {
    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.extend([
        GlossaryEntry {
            canonical: "星見台".into(),
            surfaces: vec!["星見台".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "星台觀測站".into())]),
            ..GlossaryEntry::default()
        },
        GlossaryEntry {
            canonical: "静かな場所".into(),
            surfaces: vec!["静かな場所".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "寧靜區域".into())]),
            ..GlossaryEntry::default()
        },
    ]);
    assert_eq!(
        translate_with_glossary(
            "星見台は静かな場所なのだろう。",
            TargetVariant::ZhHant,
            &glossary,
        ),
        "大概星台觀測站是寧靜區域吧。"
    );
}

#[test]
fn demonstrative_equipment_subjects_use_a_classifier_only_in_modal_clauses() {
    for (source, expected) in [
        (
            "あの機械は何か問題があるでしょう。",
            "大概那台機器有什麼問題吧。",
        ),
        (
            "その機器は何か異常があるでしょう。",
            "大概那台機器有什麼異常吧。",
        ),
        (
            "その装置は何か問題があるでしょう。",
            "大概那台裝置有什麼問題吧。",
        ),
    ] {
        assert_eq!(
            translate(source, TargetVariant::ZhHant),
            expected,
            "{source}"
        );
    }

    let non_equipment = translate("あの箱は何か理由があるでしょう。", TargetVariant::ZhHant);
    assert!(!non_equipment.contains("台"), "{non_equipment}");
    assert!(
        non_equipment.contains("箱子") && non_equipment.ends_with("吧。"),
        "{non_equipment}"
    );

    let plain = translate("あの機械は何か問題がある。", TargetVariant::ZhHant);
    assert!(
        !plain.contains("大概") && !plain.contains("吧") && !plain.contains("台"),
        "{plain}"
    );

    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "機械".into(),
        surfaces: vec!["機械".into()],
        targets: BTreeMap::from([(TargetVariant::ZhHant, "專用機具".into())]),
        ..GlossaryEntry::default()
    });
    let locked = translate_with_glossary(
        "あの機械は何か問題があるでしょう。",
        TargetVariant::ZhHant,
        &glossary,
    );
    assert!(
        locked.contains("專用機具") && !locked.contains("那台機器"),
        "{locked}"
    );
}

#[test]
fn quoted_short_conjectural_question_keeps_one_terminal_question_mark() {
    assert_eq!(
        translate("「来るだろうか？」", TargetVariant::ZhHant),
        "「來嗎？」"
    );
}

#[test]
fn quoted_negative_conjectural_question_keeps_one_terminal_question_mark() {
    assert_eq!(
        translate(
            "彼女は「彼は怒らないでしょうか？」と尋ねた。",
            TargetVariant::ZhHant
        ),
        "她「他不生氣嗎？」詢問了。"
    );

    let degree = translate(
        "彼女は「彼はあまり怒らないでしょうか？」と尋ねた。",
        TargetVariant::ZhHant,
    );
    assert!(
        degree.contains("？」") && !degree.contains("？？"),
        "{degree}"
    );
}

#[test]
fn quoted_wh_conjectural_question_keeps_one_question_and_the_wh_word() {
    let wh = translate(
        "彼女は「彼は何時に来ないだろうか？」と尋ねた。",
        TargetVariant::ZhHant,
    );
    assert!(wh.contains("何時"), "{wh}");
    assert!(!wh.contains("嗎嗎") && !wh.contains("？？"), "{wh}");
    assert!(wh.contains("？」"), "{wh}");
}

#[test]
fn quoted_ascii_question_mark_keeps_one_terminal_question_mark() {
    assert_eq!(
        translate(
            "彼女は「彼は来るだろうか?」と尋ねた。",
            TargetVariant::ZhHant
        ),
        "她「他來嗎？」詢問了。"
    );
}

fn modal_question_glossary() -> TranslationGlossary {
    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.extend([
        GlossaryEntry {
            canonical: "何かの理由".into(),
            surfaces: vec!["何かの理由".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "某種理由嗎".into())]),
            ..GlossaryEntry::default()
        },
        GlossaryEntry {
            canonical: "何時に来る".into(),
            surfaces: vec!["何時に来る".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "什麼時候會來嗎".into())]),
            ..GlossaryEntry::default()
        },
    ]);
    glossary
}

#[test]
fn locked_modal_question_tail_does_not_get_a_second_particle() {
    let glossary = modal_question_glossary();
    assert_eq!(
        translate_with_glossary("何かの理由だろうか？", TargetVariant::ZhHant, &glossary),
        "某種理由嗎？"
    );
}

#[test]
fn locked_wh_question_tail_does_not_get_a_second_particle() {
    let glossary = modal_question_glossary();
    assert_eq!(
        translate_with_glossary("何時に来るだろうか？", TargetVariant::ZhHant, &glossary),
        "什麼時候會來嗎？"
    );
}

#[test]
fn a_locked_question_particle_is_not_removed_from_a_conjectural_statement() {
    let glossary = modal_question_glossary();
    let statement = translate_with_glossary("何かの理由だろう。", TargetVariant::ZhHant, &glossary);
    assert!(statement.contains("某種理由嗎"), "{statement}");
    assert!(statement.ends_with("吧。"), "{statement}");
}

#[test]
fn indefinite_genitives_keep_locked_nouns_and_their_spans() {
    for (term, replacement, source, expected) in [
        ("理由", "指定原因", "何かの理由だろう。", "某種指定原因"),
        ("学生", "指定學生", "何かの学生だろうか？", "某位指定學生"),
        ("人たち", "指定人員", "何かの人たちだろう。", "某些指定人員"),
        ("本", "指定書", "何かの本を読んだ。", "某本指定書"),
    ] {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: term.into(),
            surfaces: vec![term.into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, replacement.into())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            result.target_text.contains(expected),
            "{source}: {}",
            result.target_text
        );
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one hit")
        };
        let slice = |text: &str, span: faberline_nlp::Span| -> String {
            text.chars()
                .skip(span.start_char)
                .take(span.end_char - span.start_char)
                .collect()
        };
        assert_eq!(slice(source, hit.source_span), term);
        assert_eq!(slice(&result.target_text, hit.target_span), replacement);
    }
}

#[test]
fn indefinite_genitives_keep_roles_number_and_question_scope() {
    for (source, required, forbidden) in [
        ("何かの専門家だろう。", "某位", "某種"),
        ("何かの人たちだろう。", "某些", "某個人們"),
        ("何かの本を読んだ。", "某本書", "某種本"),
        ("何の理由だろうか？", "什麼", "某種"),
        ("何かの理由ではないだろう。", "某種", "什麼"),
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains(required) && !text.contains(forbidden) && !text.contains("某些人們"),
            "{source}: {text}"
        );
    }
}

#[test]
fn indefinite_nominal_negation_keeps_the_complete_predicate() {
    for (source, phrase, ending) in [
        ("何かの理由ではないだろう。", "不是某種理由", "吧。"),
        ("何かの学生ではないでしょうか？", "不是某位學生", "嗎？"),
        ("何かの学生たちではないだろう。", "不是某些學生", "吧。"),
        ("何かの本だろうか？", "某本書", "嗎？"),
        ("何かの本ではないだろう。", "不是某本書", "吧。"),
        ("何かの専門家ではないだろう。", "不是某位專門家", "吧。"),
        ("それは何かの理由ではないだろう。", "不是某種理由", "吧。"),
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains(phrase) && text.ends_with(ending),
            "{source}: {text}"
        );
        assert!(!text.contains("學生們"), "{source}: {text}");
    }
    let question = translate("何の理由ではないだろうか？", TargetVariant::ZhHant);
    assert!(
        question.contains("什麼") && question.contains("不是"),
        "{question}"
    );
}

#[test]
fn negative_indefinite_predicates_keep_locked_spans() {
    for (term, replacement, source, phrase) in [
        (
            "理由",
            "指定原因",
            "何かの理由ではないだろう。",
            "不是某種指定原因",
        ),
        (
            "学生",
            "指定學生",
            "何かの学生ではないでしょうか？",
            "不是某位指定學生",
        ),
        (
            "学生",
            "指定學生",
            "何かの学生たちではないだろう。",
            "不是某些指定學生",
        ),
        ("本", "指定書", "何かの本ではないだろう。", "不是某本指定書"),
    ] {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: term.into(),
            surfaces: vec![term.into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, replacement.into())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            result.target_text.contains(phrase),
            "{source}: {}",
            result.target_text
        );
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one hit")
        };
        let slice = |text: &str, span: faberline_nlp::Span| -> String {
            text.chars()
                .skip(span.start_char)
                .take(span.end_char - span.start_char)
                .collect()
        };
        assert_eq!(slice(source, hit.source_span), term);
        assert_eq!(slice(&result.target_text, hit.target_span), replacement);
    }
}

#[test]
fn nominal_negation_preserves_tense_politeness_and_scope() {
    for (source, phrase, ending) in [
        ("何かの理由ではなかっただろう。", "不是某種理由", "吧。"),
        (
            "彼女は何かの先生ではなかっただろう。",
            "她不是某位老師",
            "吧。",
        ),
        (
            "何かの理由ではありませんでしたでしょうか？",
            "不是某種理由",
            "嗎？",
        ),
        ("何かの本ではないでしょうか？", "不是某本書", "嗎？"),
        (
            "何かの理由ではないわけではないだろう。",
            "不是說不是某種理由",
            "吧。",
        ),
        ("何の理由ではなかっただろうか？", "什麼", "？"),
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains(phrase) && text.ends_with(ending),
            "{source}: {text}"
        );
    }
}

#[test]
fn past_negative_nominal_locks_keep_full_spans() {
    for (term, replacement, source, phrase) in [
        (
            "理由",
            "指定原因",
            "何かの理由ではなかっただろう。",
            "不是某種指定原因",
        ),
        (
            "学生",
            "指定學生",
            "何かの学生ではありませんでしたでしょうか？",
            "不是某位指定學生",
        ),
        (
            "学生",
            "指定學生",
            "何かの学生たちではなかっただろう。",
            "不是某些指定學生",
        ),
        (
            "本",
            "指定書",
            "何かの本ではなかっただろう。",
            "不是某本指定書",
        ),
    ] {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: term.into(),
            surfaces: vec![term.into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, replacement.into())]),
            ..GlossaryEntry::default()
        });
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            result.target_text.contains(phrase),
            "{source}: {}",
            result.target_text
        );
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one hit")
        };
        let slice = |text: &str, span: faberline_nlp::Span| -> String {
            text.chars()
                .skip(span.start_char)
                .take(span.end_char - span.start_char)
                .collect()
        };
        assert_eq!(slice(source, hit.source_span), term);
        assert_eq!(slice(&result.target_text, hit.target_span), replacement);
    }
}

#[test]
fn mixed_copular_negation_preserves_both_scopes_and_compound_nouns() {
    for (source, phrase, ending) in [
        (
            "それは何かの理由ではなかったわけではないだろう。",
            "不是說不是某種理由",
            "吧。",
        ),
        (
            "それは何かの理由ではないわけではなかったでしょう。",
            "不是說不是某種理由",
            "吧。",
        ),
        (
            "それは何かの理由ではなかったわけではなかっただろう。",
            "不是說不是某種理由",
            "吧。",
        ),
        (
            "それは何かの本ではないわけではなかったでしょう。",
            "不是說不是某本書",
            "吧。",
        ),
        (
            "彼は何かの会社の社員ではなかっただろう。",
            "不是某家公司的社員",
            "吧。",
        ),
        (
            "彼は何かの会社の社員ではなかったでしょうか？",
            "不是某家公司的社員",
            "嗎？",
        ),
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains(phrase) && text.ends_with(ending),
            "{source}: {text}"
        );
        if source.starts_with("それは") {
            assert!(text.contains("那個"), "{source}: {text}");
        } else {
            assert!(text.contains('他'), "{source}: {text}");
        }
        assert!(
            !text
                .chars()
                .any(|ch| matches!(ch, 'わ' | 'け' | 'な' | 'か')),
            "{source}: {text}"
        );
    }
}

#[test]
fn mixed_negation_preserves_multiple_glossary_spans() {
    let mut glossary = TranslationGlossary::new();
    for (source, target) in [("会社", "指定公司"), ("社員", "指定員工")] {
        glossary.domain_terms.push(GlossaryEntry {
            canonical: source.into(),
            surfaces: vec![source.into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
            ..GlossaryEntry::default()
        });
    }
    let source = "彼は何かの会社の社員ではなかったわけではないだろう。";
    let result = analyze_and_translate(
        source,
        &TranslateOptions::new(TargetVariant::ZhHant),
        &glossary,
        None,
        Backend::Onnx,
    )
    .unwrap();
    assert!(
        result
            .target_text
            .contains("不是說不是某家指定公司的指定員工"),
        "{}",
        result.target_text
    );
    assert!(result.target_text.contains('他'), "{}", result.target_text);
    assert_eq!(result.glossary_hits.len(), 2);
    for hit in &result.glossary_hits {
        let slice = |text: &str, span: faberline_nlp::Span| -> String {
            text.chars()
                .skip(span.start_char)
                .take(span.end_char - span.start_char)
                .collect()
        };
        let original = slice(source, hit.source_span);
        let expected = match original.as_str() {
            "会社" => "指定公司",
            "社員" => "指定員工",
            _ => panic!("unexpected source span: {original}"),
        };
        assert_eq!(slice(&result.target_text, hit.target_span), expected);
    }
}

#[test]
fn corporate_membership_and_employment_keep_distinct_negative_predicates() {
    for source in [
        "彼は何かの一般社団法人の社員ではなかっただろう。",
        "彼は何かのNPO法人の社員ではなかっただろう。",
        "彼は何かの宗教法人の社員ではなかっただろう。",
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains("他") && text.contains("不是") && text.ends_with("吧。"),
            "{source}: {text}"
        );
        assert!(
            !text.contains("員工") && !text.contains("雇員"),
            "{source}: {text}"
        );
        assert!(
            text.contains("社員") || text.contains("成員"),
            "{source}: {text}"
        );
    }
    for (source, modifier) in [
        ("彼は何かの会社の新しい社員ではなかっただろう。", "新"),
        ("彼は何かの会社の日本人社員ではなかっただろう。", "日本人"),
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains("他")
                && text.contains("不是")
                && text.contains("公司")
                && text.ends_with("吧。"),
            "{source}: {text}"
        );
        assert!(
            !text
                .chars()
                .any(|ch| matches!(ch, 'の' | 'い' | 'で' | 'は')),
            "{source}: {text}"
        );
        assert!(text.contains(modifier), "{source}: {text}");
    }
    let named = translate(
        "田中は何かの一般社団法人の社員ではなかっただろう。",
        TargetVariant::ZhHant,
    );
    assert!(
        named.contains("田中") && named.contains("不是") && named.contains("社員"),
        "{named}"
    );
    assert!(!named.contains("員工"), "{named}");
}

#[test]
fn legal_membership_glossary_preserves_both_spans() {
    let mut glossary = TranslationGlossary::new();
    for (source, target) in [("一般社団法人", "指定法人"), ("社員", "指定成員")] {
        glossary.domain_terms.push(GlossaryEntry {
            canonical: source.into(),
            surfaces: vec![source.into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
            ..GlossaryEntry::default()
        });
    }
    let source = "彼は何かの一般社団法人の社員ではなかっただろう。";
    let result = analyze_and_translate(
        source,
        &TranslateOptions::new(TargetVariant::ZhHant),
        &glossary,
        None,
        Backend::Onnx,
    )
    .unwrap();
    assert!(
        result.target_text.contains("他")
            && result.target_text.contains("不是")
            && result.target_text.contains("指定法人")
            && result.target_text.contains("指定成員"),
        "{}",
        result.target_text
    );
    assert_eq!(result.glossary_hits.len(), 2);
    for hit in &result.glossary_hits {
        let slice = |text: &str, span: faberline_nlp::Span| -> String {
            text.chars()
                .skip(span.start_char)
                .take(span.end_char - span.start_char)
                .collect()
        };
        let expected = match slice(source, hit.source_span).as_str() {
            "一般社団法人" => "指定法人",
            "社員" => "指定成員",
            _ => panic!("unexpected source span"),
        };
        assert_eq!(slice(&result.target_text, hit.target_span), expected);
    }
}

#[test]
fn employment_evidence_distinguishes_company_staff_from_corporate_members() {
    for source in [
        "雇用契約上、彼は何かの会社の社員ではなかっただろう。",
        "在職記録によれば、彼は何かの会社の社員ではなかっただろう。",
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(
            text.contains("他")
                && text.contains("不是")
                && text.contains("公司")
                && text.contains("社員")
                && !text.contains("員工")
                && text.ends_with("吧。"),
            "{source}: {text}"
        );
    }
    let legal = translate(
        "雇用契約上、彼は何かの一般社団法人の社員ではなかっただろう。",
        TargetVariant::ZhHant,
    );
    assert!(legal.contains("社員") && !legal.contains("員工"), "{legal}");
    let mut glossary = TranslationGlossary::new();
    glossary.domain_terms.push(GlossaryEntry {
        canonical: "社員".into(),
        surfaces: vec!["社員".into()],
        targets: BTreeMap::from([(TargetVariant::ZhHant, "指定身分".into())]),
        ..GlossaryEntry::default()
    });
    let source = "雇用契約上、彼は何かの会社の社員ではなかっただろう。";
    let result = analyze_and_translate(
        source,
        &TranslateOptions::new(TargetVariant::ZhHant),
        &glossary,
        None,
        Backend::Onnx,
    )
    .unwrap();
    assert!(
        result.target_text.contains("不是") && result.target_text.contains("指定身分"),
        "{}",
        result.target_text
    );
    let [hit] = result.glossary_hits.as_slice() else {
        panic!("expected one hit")
    };
    let slice = |text: &str, span: faberline_nlp::Span| -> String {
        text.chars()
            .skip(span.start_char)
            .take(span.end_char - span.start_char)
            .collect()
    };
    assert_eq!(slice(source, hit.source_span), "社員");
    assert_eq!(slice(&result.target_text, hit.target_span), "指定身分");
}

#[test]
fn employment_evidence_must_bind_the_same_person_and_company() {
    for source in [
        "雇用契約上、山田はA社の社員だったが、田中は何かの会社の社員ではなかっただろう。",
        "在職記録によれば、山田はA社の社員だったが、田中は何かの会社の社員ではなかっただろう。",
        "雇用契約上、山田の契約は無効で、田中は何かの会社の社員ではなかっただろう。",
        "在職記録によれば、山田は退職済みで、田中は何かの会社の社員ではなかっただろう。",
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        let (_, tanaka_clause) = text.rsplit_once("田中").expect("retain Tanaka");
        assert!(!tanaka_clause.contains("員工"), "{source}: {text}");
    }
    for source in [
        "もし雇用契約が有効なら、彼は何かの会社の社員ではなかっただろう。",
        "「雇用契約上、彼は何かの会社の社員ではなかっただろう」と田中は言った。",
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(!text.contains("員工"), "{source}: {text}");
    }
}

#[test]
fn direct_affirmative_employment_modifier_can_identify_a_staff_role() {
    let source = "彼は会社に雇用されている社員ではなかっただろう。";
    let text = translate(source, TargetVariant::ZhHant);
    assert!(
        text.contains("員工") && text.contains("不是") && text.contains("他"),
        "{text}"
    );
    for source in [
        "彼は会社に雇用されていない社員ではなかっただろう。",
        "彼は会社に雇用されていたという仮定の社員ではなかっただろう。",
        "彼は「会社に雇用されている」と話した社員ではなかっただろう。",
    ] {
        let text = translate(source, TargetVariant::ZhHant);
        assert!(!text.contains("員工"), "{source}: {text}");
    }
}

#[test]
fn employment_relative_keeps_tense_and_locked_action_positions() {
    for (relative, time) in [
        ("雇用されている", "受僱於"),
        ("雇用されていた", "曾受僱於"),
        ("雇用された", "曾受僱於"),
        ("雇われた", "曾受僱於"),
    ] {
        let source = format!("山田は会社に{relative}社員ではなかっただろう。");
        let text = translate(&source, TargetVariant::ZhHant);
        assert!(
            text.contains("山田")
                && text.contains("不是")
                && text.contains(time)
                && text.contains("公司")
                && text.contains("員工"),
            "{text}"
        );
    }
    let source = "山田は会社に雇用されている社員ではなかっただろう。";
    for action in ["雇用", "雇用されている"] {
        let mut glossary = TranslationGlossary::new();
        let entries = [
            ("山田", "指定人物"),
            ("会社", "指定公司"),
            (action, "指定雇用"),
        ];
        for (term, target) in entries {
            glossary.domain_terms.push(GlossaryEntry {
                canonical: term.into(),
                surfaces: vec![term.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
        }
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        let text = &result.target_text;
        assert_eq!(result.glossary_hits.len(), 3, "{text}");
        for (term, target) in entries {
            let hit = result
                .glossary_hits
                .iter()
                .find(|hit| {
                    source
                        .chars()
                        .skip(hit.source_span.start_char)
                        .take(hit.source_span.end_char - hit.source_span.start_char)
                        .collect::<String>()
                        == term
                })
                .expect("source hit");
            let target_slice: String = text
                .chars()
                .skip(hit.target_span.start_char)
                .take(hit.target_span.end_char - hit.target_span.start_char)
                .collect();
            assert_eq!(target_slice, target);
            assert_eq!(text.matches(target).count(), 1, "{text}");
        }
        let company = text.find("指定公司").unwrap();
        let action = text.find("指定雇用").unwrap();
        let role = text.find("員工").expect("role");
        assert!(company < action && action < role, "{text}");
    }
}

#[test]
fn whole_passive_glossary_keeps_its_own_voice_and_arguments() {
    let source = "山田は会社に雇用されている社員ではなかっただろう。";
    for (term, target, action_first) in [
        ("雇用", "聘僱", false),
        ("雇用されている", "受僱於", true),
        ("雇用されている", "受聘", false),
        ("雇用されている", "獲聘於", true),
        ("雇用されている", "任職於", true),
        ("雇用されている", "被聘用", false),
    ] {
        let mut glossary = TranslationGlossary::new();
        let entries = [("山田", "指定人物"), ("会社", "指定公司"), (term, target)];
        for (source, target) in entries {
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
        }
        let result = analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        let text = &result.target_text;
        assert_eq!(result.glossary_hits.len(), 3, "{text}");
        for (term, target) in entries {
            let hit = result
                .glossary_hits
                .iter()
                .find(|hit| {
                    source
                        .chars()
                        .skip(hit.source_span.start_char)
                        .take(hit.source_span.end_char - hit.source_span.start_char)
                        .collect::<String>()
                        == term
                })
                .expect("source hit");
            assert_eq!(
                text.chars()
                    .skip(hit.target_span.start_char)
                    .take(hit.target_span.end_char - hit.target_span.start_char)
                    .collect::<String>(),
                target
            );
            assert_eq!(text.matches(target).count(), 1, "{text}");
        }
        let company = text.find("指定公司").unwrap();
        let action = text.find(target).unwrap();
        let role = text.find("員工").expect("role");
        assert_eq!(action < company, action_first, "{text}");
        assert!(company < role && action < role, "{text}");
        assert!(!text.contains("受指定公司受"), "{text}");
    }
}
