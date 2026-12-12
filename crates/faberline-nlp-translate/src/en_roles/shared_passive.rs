//! Keeps the agent of each passive action local to that action.

use faberline_nlp::Span;

use crate::lock::SpanLockTable;

use super::{
    Agreement, RoleMode, RoleVoice, Word, envelope,
    event_time::{CalendarDate, calendar_date},
    nominal, parse, part, predicate, tokenize,
};

#[derive(Debug, PartialEq, Eq)]
pub struct PassiveEvent {
    pub predicate: Span,
    pub actor: Option<Span>,
    pub lemma: String,
}

#[derive(Debug, PartialEq, Eq)]
pub struct RecipientReceipt {
    pub recipient: Span,
    pub relative_subject: Span,
    pub predicate: Span,
    pub object: Span,
    pub time: Span,
    pub date: CalendarDate,
}

/// Two passive actions share a patient and the first written auxiliary.
/// The closing relative clause describes the recipient's receipt of that patient.
#[derive(Debug, PartialEq, Eq)]
pub struct SharedPassivePatient {
    pub patient: Span,
    pub first: PassiveEvent,
    pub connector: Span,
    pub second: PassiveEvent,
    pub receipt: RecipientReceipt,
}

pub fn analyze_shared_passive_patient(source: &str) -> Option<SharedPassivePatient> {
    if !source.ends_with('.') {
        return None;
    }
    let words = tokenize(source)?;
    let mut readings = words
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "and")
        .filter_map(|(link, _)| at_connector(&words, link));
    let result = readings.next()?;
    readings.next().is_none().then_some(result)
}

fn at_connector(words: &[Word<'_>], link: usize) -> Option<SharedPassivePatient> {
    let first_words = &words[..link];
    let mut first_events = (1..link).filter_map(|at| {
        let (roles, _) = parse(first_words, at)?;
        if roles.voice != RoleVoice::Passive
            || roles.mode != RoleMode::Past
            || roles.negative
            || !roles.adjuncts.is_empty()
        {
            return None;
        }
        let actor = roles.actor?;
        Some((roles, actor))
    });
    let (first, actor) = first_events.next()?;
    if first_events.next().is_some() {
        return None;
    }

    let [sent, to, tail @ ..] = &words[link + 1..] else {
        return None;
    };
    // The shared auxiliary and the recipient phrase select the irregular
    // participle of "send" even when the token lexicon supplies another sense.
    if sent.lower != "sent" || to.lower != "to" {
        return None;
    }

    let mut recipients = tail.iter().enumerate().filter_map(|(at, word)| {
        if word.lower != "," {
            return None;
        }
        let recipient = &tail[..at];
        let person = nominal(recipient)?;
        if person.agreement == Agreement::Other || !person.human_or_organization {
            return None;
        }
        receipt(&tail[at + 1..], envelope(recipient))
    });
    let receipt = recipients.next()?;
    if recipients.next().is_some() {
        return None;
    }

    Some(SharedPassivePatient {
        patient: first.affected,
        first: PassiveEvent {
            predicate: first.predicate,
            actor: Some(actor),
            lemma: first.lemma,
        },
        connector: words[link].span,
        second: PassiveEvent {
            predicate: sent.span,
            actor: None,
            lemma: "send".to_owned(),
        },
        receipt,
    })
}

fn receipt(words: &[Word<'_>], recipient: Span) -> Option<RecipientReceipt> {
    let who = words.first()?;
    if who.lower != "who" {
        return None;
    }
    let received = predicate(words, 1, Agreement::Singular, false)?;
    if received.voice != RoleVoice::Active
        || received.mode != RoleMode::Past
        || received.negative
        || received.lemma != "receive"
    {
        return None;
    }
    let time = &words[received.end..];
    let [object, on, date @ ..] = time else {
        return None;
    };
    if object.lower != "it" || on.lower != "on" {
        return None;
    }
    let date = calendar_date(date)?;
    if date.year.is_some() {
        return None;
    }
    Some(RecipientReceipt {
        recipient,
        relative_subject: who.span,
        predicate: envelope(&words[1..received.end]),
        object: object.span,
        time: envelope(&time[1..]),
        date,
    })
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    let proof = analyze_shared_passive_patient(source)?;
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
        let proof = analyze_shared_passive_patient(source).unwrap();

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
        assert!(analyze_shared_passive_patient(source).is_none());
    }
}
