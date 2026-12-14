//! Keep indefinite 何か separate from question-marked か.

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;
    use std::collections::BTreeMap;

    fn translate(source: &str, target: TargetVariant, glossary: &TranslationGlossary) -> String {
        analyze_and_translate(
            source,
            &TranslateOptions::new(target),
            glossary,
            None,
            Backend::Onnx,
        )
        .expect("translate Japanese on CPU")
        .target_text
    }

    #[test]
    fn indefinite_nani_in_statements_does_not_make_a_question() {
        let glossary = TranslationGlossary::new();
        for source in [
            "何かを見つけた。",
            "何か理由がある。",
            "何かの本を読んだ。",
            "彼女は何かを探した。",
            "私は何かを選んだ。",
            "先生は何かの資料を見つけた。",
            "鳥は何かをくわえた。",
            "何かを見つけなかった。",
        ] {
            let output = translate(source, TargetVariant::ZhHant, &glossary);
            assert!(
                !output.contains('嗎') && !output.ends_with('？'),
                "{source}: {output}"
            );
            assert!(
                output.contains('某') || output.contains("一些"),
                "{source}: {output}"
            );
        }
        assert_eq!(
            translate("何かを見つけた。", TargetVariant::ZhHant, &glossary),
            "找到了某樣東西。"
        );
    }

    #[test]
    fn actual_questions_keep_question_force() {
        let glossary = TranslationGlossary::new();
        for source in [
            "何かを見つけたか？",
            "何か理由があるか？",
            "何かの本を読んだか？",
        ] {
            let output = translate(source, TargetVariant::ZhHant, &glossary);
            assert!(
                output.contains('嗎') || output.ends_with('？'),
                "{source}: {output}"
            );
            assert!(
                output.contains('某') || output.contains("一些"),
                "{source}: {output}"
            );
        }
        let wh = translate("何を見つけた？", TargetVariant::ZhHant, &glossary);
        assert!(wh.contains("什麼") && wh.ends_with('？'), "{wh}");
    }

    #[test]
    fn genitive_indefinite_stays_with_its_noun() {
        let glossary = TranslationGlossary::new();
        assert_eq!(
            translate("何かの本を読んだ。", TargetVariant::ZhHant, &glossary),
            "讀了某本書。"
        );
        assert_eq!(
            translate("何かの本を読まなかった。", TargetVariant::ZhHant, &glossary),
            "沒有讀某本書。"
        );
        assert_eq!(
            translate("何かの本を読んだか？", TargetVariant::ZhHant, &glossary),
            "讀了某本書嗎？"
        );
        assert_eq!(
            translate("何の本を読んだ？", TargetVariant::ZhHant, &glossary),
            "讀了什麼的書？"
        );
    }

    #[test]
    fn indefinite_existence_is_an_affirmative_statement() {
        let glossary = TranslationGlossary::new();
        assert_eq!(
            translate("何かが机にある。", TargetVariant::ZhHant, &glossary),
            "書桌上有某樣東西。"
        );
        assert_eq!(
            translate("机に何がありますか？", TargetVariant::ZhHant, &glossary),
            "書桌有什麼嗎？"
        );
    }

    #[test]
    fn locked_nouns_stay_inside_the_indefinite_phrase() {
        let mut glossary = TranslationGlossary::new();
        for (source, target) in [("資料", "指定資料"), ("予定", "指定日程")] {
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.into(),
                surfaces: vec![source.into()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.into())]),
                ..GlossaryEntry::default()
            });
        }
        for (source, verb, noun) in [
            ("何かの資料を読んだ。", "讀", "指定資料"),
            ("何かの予定を記録した。", "記錄", "指定日程"),
        ] {
            let output = translate(source, TargetVariant::ZhHant, &glossary);
            let action = output
                .find(verb)
                .unwrap_or_else(|| panic!("{source}: {output}"));
            let indefinite = output
                .find('某')
                .unwrap_or_else(|| panic!("{source}: {output}"));
            let locked = output
                .find(noun)
                .unwrap_or_else(|| panic!("{source}: {output}"));
            assert!(
                action < indefinite && indefinite < locked,
                "{source}: {output}"
            );
            assert!(
                !output.contains('嗎') && !output.ends_with('？'),
                "{source}: {output}"
            );
        }
    }

    #[test]
    fn glossary_locks_and_unknown_words_keep_their_text() {
        let mut glossary = TranslationGlossary::new();
        glossary.places.push(GlossaryEntry {
            canonical: "図書館".into(),
            surfaces: vec!["図書館".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定圖書館".into())]),
            ..GlossaryEntry::default()
        });
        let locked = translate("図書館で何かを見つけた。", TargetVariant::ZhHant, &glossary);
        assert!(locked.contains("指定圖書館"), "{locked}");
        assert!(locked.contains('某'), "{locked}");
        assert!(
            !locked.contains('嗎') && !locked.ends_with('？'),
            "{locked}"
        );

        let unknown = translate(
            "QXZZを見つけた。",
            TargetVariant::ZhHant,
            &TranslationGlossary::new(),
        );
        assert!(unknown.contains("QXZZ"), "{unknown}");
    }

    #[test]
    fn simplified_chinese_keeps_the_same_indefinite_scope() {
        let glossary = TranslationGlossary::new();
        let statement = translate("何かを見つけた。", TargetVariant::ZhHans, &glossary);
        assert!(
            !statement.contains('吗') && !statement.ends_with('？'),
            "{statement}"
        );
        assert!(statement.contains('某'), "{statement}");
        let question = translate("何かを見つけたか？", TargetVariant::ZhHans, &glossary);
        assert!(
            question.contains('吗') || question.ends_with('？'),
            "{question}"
        );
    }
}
