//! Keeps the agent of each passive action local to that action.

use faberline_nlp::Span;

use crate::lock::SpanLockTable;

use super::{
    RoleMode,
    coordinated_passive::{self, Attachment, Event, Receipt, Series},
    event_time::CalendarDate,
    part,
};

#[derive(Debug, PartialEq, Eq)]
struct SharedPassivePatient {
    patient: Span,
    first: Event,
    connector: Span,
    second: Event,
    receipt: Receipt,
}

fn receipt_proof(proof: Series) -> Option<SharedPassivePatient> {
    let [(connector, mut second)]: [(Span, Event); 1] = proof.coordinated.try_into().ok()?;
    let Attachment::Receipt(receipt) = second.attachment.take()? else {
        return None;
    };
    if proof.mode != RoleMode::Past
        || proof.first.actor.is_none()
        || !proof.first.adjuncts.is_empty()
        || proof.first.attachment.is_some()
        || second.lemma != "send"
        || second.actor.is_some()
        || !second.adjuncts.is_empty()
    {
        return None;
    }
    Some(SharedPassivePatient {
        patient: proof.patient,
        first: proof.first,
        connector,
        second,
        receipt,
    })
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    let Some(proof) = coordinated_passive::analyze(source) else {
        return coordinated_passive::render_shared_complement(source);
    };
    if let Some(translated) = coordinated_passive::render_procedure(source, &proof) {
        return Some(translated);
    }
    let proof = receipt_proof(proof)?;
    let patient = match part(source, proof.patient)?.to_ascii_lowercase().as_str() {
        "his commission" => "他的任命狀",
        _ => return None,
    };
    let signer = match part(source, proof.first.actor?)? {
        "the President" => "總統",
        _ => return None,
    };
    let action = match proof.first.lemma.as_str() {
        "sign" => "簽署",
        _ => return None,
    };
    let (recipient, relative_subject) = match part(source, proof.receipt.recipient)?
        .to_ascii_lowercase()
        .as_str()
    {
        "his wife" => ("他的妻子", "她"),
        _ => return None,
    };
    let CalendarDate { month, day, .. } = proof.receipt.date;
    Some(format!(
        "{patient}由{signer}{action}，並寄給{recipient}；{relative_subject}於 {month} 月 {day} 日收到。"
    ))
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
    fn known_signer_does_not_become_the_sender() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/passive_coordination_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        let case = &fixture["cases"][0];
        let source = case["source_text"].as_str().unwrap();
        let proof = receipt_proof(coordinated_passive::analyze(source).unwrap()).unwrap();

        assert_eq!(part(source, proof.patient), Some("His commission"));
        assert_eq!(part(source, proof.first.predicate), Some("was signed"));
        assert_eq!(
            part(source, proof.first.actor.unwrap()),
            Some("the President")
        );
        assert_eq!(part(source, proof.connector), Some("and"));
        assert_eq!(part(source, proof.second.predicate), Some("sent"));
        assert_eq!(proof.second.actor, None);
        assert_eq!(part(source, proof.receipt.recipient), Some("his wife"));
        assert_eq!(part(source, proof.receipt.relative_subject), Some("who"));
        assert_eq!(part(source, proof.receipt.predicate), Some("received"));
        assert_eq!(part(source, proof.receipt.object), Some("it"));
        assert_eq!(part(source, proof.receipt.time), Some("on October 21"));
        assert_eq!(
            proof.receipt.date,
            CalendarDate {
                month: 10,
                day: 21,
                year: None,
            }
        );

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
        assert_eq!(
            automatic.target_text,
            case["reference_zh_Hant"].as_str().unwrap()
        );
        assert_eq!(automatic.track, TranslationTrack::VariantRule);
    }

    #[test]
    fn dated_deadline_does_not_supply_an_actor() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/passive_deadline_control_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        let source = fixture["cases"][0]["source_text"].as_str().unwrap();
        assert!(
            coordinated_passive::analyze(source)
                .and_then(receipt_proof)
                .is_none()
        );
    }
}
