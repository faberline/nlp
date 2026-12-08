//! Reviewed Taiwan wording for application procedures with local written methods.

use super::{Attachment, Event, RoleAdjunctKind, RoleMode, Series};
use crate::en_roles::part;

pub(in crate::en_roles) fn render(source: &str, proof: &Series) -> Option<String> {
    let [(_, second)] = proof.coordinated.as_slice() else {
        return None;
    };
    if proof.mode != RoleMode::Must || proof.first.actor.is_some() || second.actor.is_some() {
        return None;
    }
    let patient = part(source, proof.patient)?;
    match (proof.first.lemma.as_str(), second.lemma.as_str()) {
        ("complete", "submit") => application(source, patient, &proof.first, second),
        ("sign", "return") => signed_return(source, patient, &proof.first, second),
        _ => None,
    }
}

fn application(source: &str, patient: &str, first: &Event, second: &Event) -> Option<String> {
    if !patient.eq_ignore_ascii_case("student applications")
        || first.attachment.is_some()
        || second.attachment.is_some()
    {
        return None;
    }
    let completion_method = method(source, first)?.wording();
    let submission_method = method(source, second)?.wording();
    Some(format!(
        "學生申請表必須{completion_method}填寫，並{submission_method}提交。"
    ))
}

fn signed_return(source: &str, patient: &str, first: &Event, second: &Event) -> Option<String> {
    if patient != "The NoA" || !first.adjuncts.is_empty() || first.attachment.is_some() {
        return None;
    }
    let Attachment::ReceiptWindow {
        business_days,
        received,
        ..
    } = second.attachment.as_ref()?
    else {
        return None;
    };
    if !part(source, *received)?.eq_ignore_ascii_case("the award packet") {
        return None;
    }
    if method(source, second)? != Method::Email {
        return None;
    }
    Some(format!(
        "收到補助文件後 {business_days} 個工作天內，NoA 必須簽署並以電子郵件寄回。"
    ))
}

#[derive(PartialEq, Eq)]
enum Method {
    Online,
    Email,
}

impl Method {
    fn wording(self) -> &'static str {
        match self {
            Self::Online => "在線上",
            Self::Email => "透過電子郵件",
        }
    }
}

fn method(source: &str, event: &Event) -> Option<Method> {
    let [method] = event.adjuncts.as_slice() else {
        return None;
    };
    if method.kind != RoleAdjunctKind::Means {
        return None;
    }
    match part(source, method.span)?.to_ascii_lowercase().as_str() {
        "online" => Some(Method::Online),
        "by email" | "via email" => Some(Method::Email),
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
    #[test]
    fn return_method_and_receipt_window_keep_their_source_ranges() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/passive_receipt_window_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        let case = &fixture["examples"][0];
        let source = case["source_text"].as_str().unwrap();
        let proof = crate::en_roles::coordinated_passive::analyze(source).unwrap();
        let [(_, returned)] = proof.coordinated.as_slice() else {
            panic!("one return action should follow signing");
        };
        assert_eq!(proof.mode, RoleMode::Must);
        assert_eq!(proof.first.actor, None);
        assert_eq!(returned.actor, None);
        assert!(proof.first.adjuncts.is_empty());
        assert!(proof.first.attachment.is_none());
        assert_eq!(part(source, returned.adjuncts[0].span), Some("via email"));
        let Some(Attachment::ReceiptWindow {
            span,
            business_days,
            received,
        }) = returned.attachment
        else {
            panic!("the deadline should retain the receipt event");
        };
        assert_eq!(
            part(source, span),
            Some("within 30 business days of receiving the award packet")
        );
        assert_eq!(part(source, received), Some("the award packet"));
        assert_eq!(business_days, 30);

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
        assert_eq!(
            automatic.target_text,
            case["reference_zh_Hant"].as_str().unwrap()
        );
    }
}
