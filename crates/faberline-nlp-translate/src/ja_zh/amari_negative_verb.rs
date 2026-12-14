#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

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

    #[test]
    fn amari_with_a_directly_modified_negative_verb_has_one_degree_negation() {
        for (source, expected) in [
            ("彼はあまり怒らない。", "他不太生氣。"),
            ("一郎はあまり酒を飲まない。", "一郎不太喝酒。"),
        ] {
            assert_eq!(translate(source, TargetVariant::ZhHant), expected, "{source}");
        }
    }

    #[test]
    fn amari_negative_verb_keeps_past_and_polite_forms() {
        for (source, predicate) in [
            ("昨日、彼はあまり怒らなかった。", "不太生氣"),
            ("彼はあまり怒りません。", "不太生氣"),
            ("彼はあまり怒りませんでした。", "不太生氣"),
        ] {
            let target = translate(source, TargetVariant::ZhHant);
            assert!(target.contains(predicate), "{source} => {target}");
            assert!(!target.contains("不太不") && !target.contains("不太沒有"), "{target}");
        }
    }

    #[test]
    fn degree_negation_stays_with_its_own_verb_and_does_not_change_other_readings() {
        let linked = translate(
            "彼はあまり怒らないが、弟は怒らない。",
            TargetVariant::ZhHant,
        );
        assert_eq!(linked, "他不太生氣的，弟弟不生氣。", "{linked}");

        for source in [
            "彼はあまりにも怒った。",
            "彼は驚きのあまり声を出した。",
            "彼は余りを払わない。",
            "彼はめったに怒らない。",
            "彼は怒らない。",
        ] {
            let before = match source {
                "彼はあまりにも怒った。" => "他太過也生氣了。",
                "彼は驚きのあまり声を出した。" => "他不太驚訝的拿出了聲音。",
                "彼は余りを払わない。" => "他不付錢余り。",
                "彼はめったに怒らない。" => "他很少不生氣。",
                _ => "他不生氣。",
            };
            assert_eq!(translate(source, TargetVariant::ZhHant), before, "{source}");
        }
    }

    #[test]
    fn zh_hans_keeps_its_existing_rendering() {
        assert_eq!(
            translate("彼はあまり怒らない。", TargetVariant::ZhHans),
            "他不太不生气。"
        );
    }
}
