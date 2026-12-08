//! Reviewed Taiwan wording for application procedures with local written methods.

use super::{Event, RoleAdjunctKind, RoleMode, Series};
use crate::en_roles::part;

pub(in crate::en_roles) fn render(source: &str, proof: &Series) -> Option<String> {
    let [(_, submission)] = proof.coordinated.as_slice() else {
        return None;
    };
    if proof.mode != RoleMode::Must
        || proof.first.lemma != "complete"
        || submission.lemma != "submit"
    {
        return None;
    }
    let form = match part(source, proof.patient)?.to_ascii_lowercase().as_str() {
        "student applications" => "學生申請表",
        _ => return None,
    };
    let completion_method = method(source, &proof.first)?;
    let submission_method = method(source, submission)?;
    Some(format!(
        "{form}必須{completion_method}填寫，並{submission_method}提交。"
    ))
}

fn method(source: &str, event: &Event) -> Option<&'static str> {
    if event.actor.is_some() || event.attachment.is_some() {
        return None;
    }
    let [method] = event.adjuncts.as_slice() else {
        return None;
    };
    if method.kind != RoleAdjunctKind::Means {
        return None;
    }
    match part(source, method.span)?.to_ascii_lowercase().as_str() {
        "online" => Some("在線上"),
        "by email" | "via email" => Some("透過電子郵件"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        TargetVariant, TranslateOptions, TranslationGlossary, TranslationTrack,
        analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn application_methods_attach_to_the_actions_that_state_them() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/passive_procedure_methods_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        for case in fixture["cases"].as_array().unwrap() {
            let source = case["source_text"].as_str().unwrap();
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
            if case["role"] == "control" {
                assert_eq!(automatic.target_text, source);
                continue;
            }

            let proof = crate::en_roles::coordinated_passive::analyze(source).unwrap();
            let [(_, submitted)] = proof.coordinated.as_slice() else {
                panic!("one submission action follows completion");
            };
            assert_eq!(proof.first.actor, None);
            assert_eq!(submitted.actor, None);
            assert_eq!(part(source, proof.patient), Some("Student Applications"));
            assert_eq!(part(source, proof.first.adjuncts[0].span), Some("online"));
            assert_eq!(part(source, submitted.adjuncts[0].span), Some("via email"));
            assert_eq!(automatic.track, TranslationTrack::VariantRule);
            assert_eq!(
                automatic.target_text,
                case["reference_zh_Hant"].as_str().unwrap()
            );
        }
    }
}
