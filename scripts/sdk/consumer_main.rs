//! The program that `consumer_check.sh` builds in a package outside this repository.
//! It uses only the entry points that `docs/sdk.md` names.

use faberline_nlp::doc::model::Backend;
use faberline_nlp::doc::{Options, analyze_document};
use faberline_nlp_narrative::analyze_chapter_narrative;
use faberline_nlp_translate::{
    TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
};

fn main() {
    let text = "私は学生です。";

    let doc = analyze_document(text, &Options::default());
    assert_eq!(doc.schema, "nlp.doc.v1");
    assert_eq!(doc.text_chars, text.chars().count());
    assert!(
        !doc.tokens.is_empty(),
        "the embedded dictionary gave no tokens"
    );

    let glossary = TranslationGlossary::new();
    let narrative = analyze_chapter_narrative(1, None, text, &doc, &glossary.to_work_vocabulary())
        .expect("narrative analysis failed");
    assert_eq!(narrative.text_chars, doc.text_chars);

    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    options.source_hint = Some(TargetVariant::Ja);
    let translated = analyze_and_translate(text, &options, &glossary, None, Backend::Onnx)
        .expect("translation failed");
    assert_eq!(translated.schema, "nlp.translate.v1");
    assert_eq!(translated.source_chars, doc.text_chars);
    assert!(
        !translated.target_text.is_empty(),
        "the target text is empty"
    );
    assert_ne!(
        translated.target_text, text,
        "the source text came back unchanged"
    );

    println!("sdk consumer check passed: {}", translated.target_text);
}
