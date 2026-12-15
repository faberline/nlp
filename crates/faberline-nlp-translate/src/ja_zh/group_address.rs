use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
use faberline_nlp::doc::model::Backend;

#[test]
fn group_address_preserves_location_members_and_recipient() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let glossary = TranslationGlossary::new();
    for (source, expected) in [
        ("ここにいるみなさんは全員、店長に電話しました。", "在這裡的各位全都打電話給店長了。"),
        ("ここにいる皆さんは全員、店長に電話しました。", "在這裡的各位全都打電話給店長了。"),
        ("あそこにいる皆さんは全員、先生に電話しました。", "在那裡的各位全都打電話給老師了。"),
    ] {
        let out = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(out.target_text, expected, "{source}");
    }
}
