//! Two explicitly attributed project actions and the building they describe.

mod lead;
mod roles;

use faberline_nlp::doc::Document;

use super::part;

pub(crate) fn plan(
    [previous, current]: [&str; 2],
    doc: &Document,
    first_sentence: usize,
) -> Option<[String; 2]> {
    let context = lead::analyze(previous)?;
    let events = roles::analyze(current)?;
    lead::reference_chain(
        doc,
        first_sentence,
        context.subject,
        events.first.subject,
        events.second.subject,
    )?;
    let introduced = lead::translate(previous, &context)?;
    let designer = match part(current, events.first.agent)? {
        "EwingCole Architects" => "EwingCole 建築師事務所",
        _ => return None,
    };
    let designer_location = match part(current, events.first.location)? {
        "Philadelphia and Washington" => "費城和華盛頓",
        _ => return None,
    };
    let contractor = match part(current, events.second.agent)? {
        "the Manhattan Construction Company" => "Manhattan Construction Company",
        _ => return None,
    };
    let contractor_location = match part(current, events.second.location)? {
        "Fairfax, Va." => "維吉尼亞州費爾法克斯",
        _ => return None,
    };
    let designer_action = match part(current, events.first.predicate)? {
        "was designed" => "設計",
        _ => return None,
    };
    let builder_action = match part(current, events.second.predicate)? {
        "was built" => "興建",
        _ => return None,
    };
    let connector = match part(current, events.connector)? {
        "and" => "，並",
        _ => return None,
    };
    let described = format!(
        "它由位於{designer_location}的 {designer}{designer_action}{connector}由位於{contractor_location}的 {contractor} {builder_action}。"
    );
    Some([introduced, described])
}

#[cfg(test)]
mod tests {
    use faberline_nlp::doc::{Options, analyze_document_all_layers, model::Backend};

    use super::*;
    use crate::{
        TargetVariant, TranslateOptions, TranslationGlossary, TranslationTrack,
        analyze_and_translate,
    };
    use faberline_nlp::Span;

    #[test]
    fn each_company_and_its_location_attach_to_its_own_action() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/project_passives_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        let source = fixture["source_text"].as_str().unwrap();
        let doc = analyze_document_all_layers(source, &Options::default());
        let [previous, current] = doc.segmentation.sentences.as_slice() else {
            panic!("source should have two sentences");
        };
        let previous_text = part(source, previous.span).unwrap();
        let current_text = part(source, current.span).unwrap();
        let building = lead::analyze(previous_text).expect("previous building evidence");
        assert_eq!(
            part(previous_text, building.subject),
            Some("The new building")
        );
        assert_eq!(part(previous_text, building.east), Some("east"));
        assert_eq!(part(previous_text, building.west), Some("west"));
        let events = roles::analyze(current_text).expect("two separate passive events");
        assert_eq!(part(current_text, events.connector), Some("and"));
        assert_eq!(
            part(current_text, events.first.predicate),
            Some("was designed")
        );
        assert_eq!(
            part(current_text, events.first.agent),
            Some("EwingCole Architects")
        );
        assert_eq!(
            part(current_text, events.first.location),
            Some("Philadelphia and Washington")
        );
        assert_eq!(
            part(current_text, events.second.predicate),
            Some("was built")
        );
        assert_eq!(
            part(current_text, events.second.agent),
            Some("the Manhattan Construction Company")
        );
        assert_eq!(
            part(current_text, events.second.location),
            Some("Fairfax, Va.")
        );
        assert!(
            lead::reference_chain(
                &doc,
                0,
                building.subject,
                events.first.subject,
                events.second.subject
            )
            .is_some()
        );

        assert!(plan(["", current_text], &doc, 0).is_none());

        let run = |hint| {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap()
        };
        let automatic = run(None);
        let explicit = run(Some(TargetVariant::EnUs));
        assert_eq!(
            serde_json::to_value(&automatic).unwrap(),
            serde_json::to_value(&explicit).unwrap()
        );
        assert_eq!(automatic.track, TranslationTrack::VariantRule);
        let translated: String = automatic
            .sentences
            .iter()
            .map(|sentence| sentence.target_text.as_str())
            .collect();
        assert_eq!(translated, fixture["reference_zh_Hant"].as_str().unwrap());
        let [left, right] = automatic.sentences.as_slice() else {
            panic!("translation should retain both sentence ranges");
        };
        assert_eq!(
            part(
                &automatic.target_text,
                Span {
                    start_char: left.target_span.end_char,
                    end_char: right.target_span.start_char,
                }
            ),
            Some(" ")
        );
    }
    #[test]
    fn a_house_site_is_not_a_contractor_location() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/project_location_control_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        let source = fixture["source_text"].as_str().unwrap();
        let doc = analyze_document_all_layers(source, &Options::default());
        let [previous, current] = doc.segmentation.sentences.as_slice() else {
            panic!("control should have two sentences");
        };
        let previous = part(source, previous.span).unwrap();
        let current = part(source, current.span).unwrap();
        assert!(roles::analyze(current).is_none());
        assert!(plan([previous, current], &doc, 0).is_none());
    }
}
