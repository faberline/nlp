use faberline_nlp::doc::model::Backend;
use faberline_nlp_translate::{
    TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
};

fn translate(source: &str) -> String {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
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
fn named_places_stay_intact_in_transport_context() {
    for source in ["桜木町で降ります。", "櫻木町で降ります。"] {
        let output = translate(source);
        assert!(output.contains("櫻木町"), "{source:?} => {output:?}");
        assert!(!output.contains("櫻樹城鎮"), "{source:?} => {output:?}");
    }
}

#[test]
fn distinct_named_place_and_transport_context_are_preserved() {
    let output = translate("石垣島で降ります。");
    assert!(output.contains("石垣島"), "{output:?}");
}

#[test]
fn ordinary_location_nouns_keep_their_common_meaning() {
    let output = translate("駅で降ります。");
    assert!(output.contains("車站"), "{output:?}");

    let town = translate("町で待ちます。");
    assert!(town.contains("城鎮"), "{town:?}");

    assert_eq!(translate("夜市に行きます。"), "夜晚去到市。");
    assert_eq!(translate("朝市に行きます。"), "去到朝市。");
    assert_eq!(translate("商店街で買います。"), "在商店街道買。");
    assert_eq!(translate("故郷の町で待ちます。"), "在故鄉的城鎮等待。");
}

#[test]
fn existing_city_renderings_stay_stable() {
    assert_eq!(translate("私は横浜に住んでいます。"), "我住在橫濱。");
    assert_eq!(translate("私は横浜から来ました。"), "我從橫濱來了。");
    assert_eq!(
        translate("東京と大阪に行きましょう。"),
        "去到東京和大阪吧。"
    );
}
