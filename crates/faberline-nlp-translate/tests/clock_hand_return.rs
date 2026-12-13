//! Clock hand return times must stay separate from dial positions.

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

fn before(text: &str, first: &str, second: &str) {
    let first = text
        .find(first)
        .unwrap_or_else(|| panic!("{first:?} missing from {text:?}"));
    let second = text
        .find(second)
        .unwrap_or_else(|| panic!("{second:?} missing from {text:?}"));
    assert!(first < second, "{text:?}");
}

#[test]
fn the_afternoon_return_is_an_event_time() {
    let afternoon = translate("時計の針が午後に戻りました。");
    before(&afternoon, "下午", "回來");
    assert!(!afternoon.contains("回到下午"), "{afternoon}");
}

#[test]
fn another_daypart_is_an_event_time() {
    let night = translate("置き時計の針は夜に戻りました。");
    before(&night, "夜晚", "回來");
    assert!(!night.contains("回到夜晚"), "{night}");
}

#[test]
fn a_non_time_location_remains_a_return_endpoint() {
    let original_position = translate("時計の針は元の位置に戻りました。");
    assert!(original_position.contains("回到"), "{original_position}");
    assert!(original_position.contains("原位"), "{original_position}");
}

#[test]
fn published_clock_time_and_dial_controls_keep_their_roles() {
    let twelve_position = translate("時計の長針は十二時に戻りました。");
    assert!(
        twelve_position.contains("十二點鐘的位置"),
        "{twelve_position}"
    );
    assert!(!twelve_position.contains("在十二點"), "{twelve_position}");

    let morning_time = translate("時計の針は今朝六時に戻りました。");
    assert!(morning_time.contains("今朝"), "{morning_time}");
    assert!(morning_time.contains("六點"), "{morning_time}");
    assert!(!morning_time.contains("六點鐘的位置"), "{morning_time}");

    let separate_return_point =
        translate("時計の針は昨夜九時に戻りました。戻った先は十二の位置です。");
    assert!(
        separate_return_point.contains("昨夜"),
        "{separate_return_point}"
    );
    assert!(
        separate_return_point.contains("九點"),
        "{separate_return_point}"
    );
    assert!(
        separate_return_point.contains("回來"),
        "{separate_return_point}"
    );
    assert!(
        !separate_return_point.contains("九點鐘的位置"),
        "{separate_return_point}"
    );
    assert!(
        separate_return_point.contains("十二的位置"),
        "{separate_return_point}"
    );

    let noon_and_dial = translate("正午に時計の針が六時の位置に戻りました。");
    before(&noon_and_dial, "正午", "回到");
    assert!(noon_and_dial.contains("6點鐘的位置"), "{noon_and_dial}");

    let return_and_reading =
        translate("時計の長針は四時に戻り、ちょうどそのとき、六を指していました。");
    before(&return_and_reading, "四點", "回來");
    assert!(return_and_reading.contains("六"), "{return_and_reading}");
}
