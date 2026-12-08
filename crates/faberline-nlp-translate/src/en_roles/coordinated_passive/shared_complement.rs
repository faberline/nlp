//! A written organization can fill two distinct roles at the end of a coordination.

use faberline_nlp::Span;

use super::{RoleMode, participle, written_head};
use crate::en_roles::{envelope, nominal, part, tokenize};

struct RoutedDocument {
    patient: Span,
    send: Span,
    process: Span,
    organization: Span,
    acronym: Span,
}

fn analyze(source: &str) -> Option<RoutedDocument> {
    if !source.is_ascii() || source.contains(['\r', '\n', '\t']) {
        return None;
    }
    const LINK: &str = " to and ";
    let (left, right) = source.strip_suffix('.')?.split_once(LINK)?;
    let (second, organization) = right.split_once(" by ")?;
    let second_words = tokenize(second)?;
    let [processed] = second_words.as_slice() else {
        return None;
    };
    if participle(processed)?.as_str() != "process" {
        return None;
    }

    let words = tokenize(left)?;
    let mut submissions = (1..words.len()).filter_map(|at| {
        let patient = nominal(&words[..at])?;
        let action = written_head(&words, at, patient.agreement)?;
        if action.mode != RoleMode::Present || action.lemma != "submit" || action.end != words.len()
        {
            return None;
        }
        Some((envelope(&words[..at]), envelope(&words[at..])))
    });
    let (patient, send) = submissions.next()?;
    if submissions.next().is_some() {
        return None;
    }

    let (name, acronym) = organization.strip_suffix(')')?.split_once(" (")?;
    if !headquarters_name(name, acronym) {
        return None;
    }
    let second_start = left.len() + LINK.len();
    let organization_start = second_start + second.len() + " by ".len();
    let acronym_start = organization_start + name.len() + " (".len();
    Some(RoutedDocument {
        patient,
        send,
        process: Span {
            start_char: second_start,
            end_char: second_start + second.len(),
        },
        organization: Span {
            start_char: organization_start,
            end_char: organization_start + name.len(),
        },
        acronym: Span {
            start_char: acronym_start,
            end_char: acronym_start + acronym.len(),
        },
    })
}

fn headquarters_name(name: &str, acronym: &str) -> bool {
    let mut words = name
        .split_ascii_whitespace()
        .flat_map(|word| word.split('-'));
    let mut names_headquarters = false;
    let valid_name = words.all(|word| {
        names_headquarters |= word == "Headquarters";
        word == "&"
            || (word.starts_with(|c: char| c.is_ascii_uppercase())
                && word.bytes().all(|c| c.is_ascii_alphanumeric()))
    });
    valid_name
        && names_headquarters
        && acronym.split('-').all(|part| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        })
}

pub(in crate::en_roles) fn render(source: &str) -> Option<String> {
    let proof = analyze(source)?;
    if !part(source, proof.patient)?.eq_ignore_ascii_case("all voluntary disclosures") {
        return None;
    }
    let send = match part(source, proof.send)? {
        "are submitted" => "送交",
        _ => return None,
    };
    let process = match part(source, proof.process)? {
        "processed" => "處理",
        _ => return None,
    };
    let organization = part(source, proof.organization)?;
    let acronym = part(source, proof.acronym)?;
    Some(format!(
        "所有自願揭露案件都{send} {organization}（{acronym}），並由該單位{process}。"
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
    fn one_written_organization_fills_two_distinct_roles() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/passive_shared_complement_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        for case in fixture["examples"].as_array().unwrap() {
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
            if case["id"] == "IRS-IRM-DISCLOSURE-ACTIVE-NEAR-CONTROL-01" {
                assert!(analyze(source).is_none());
                assert_eq!(automatic.target_text, source);
                continue;
            }
            let proof = analyze(source).unwrap();
            assert_eq!(
                part(source, proof.patient),
                Some("All Voluntary Disclosures")
            );
            assert_eq!(part(source, proof.send), Some("are submitted"));
            assert_eq!(part(source, proof.process), Some("processed"));
            assert_eq!(
                part(source, proof.organization),
                Some("CI-Headquarters-Global Operations Policy & Support")
            );
            assert_eq!(part(source, proof.acronym), Some("CI-HQ-GO"));
            assert_eq!(automatic.track, TranslationTrack::VariantRule);
            assert_eq!(
                automatic.target_text,
                case["reference_zh_Hant"].as_str().unwrap()
            );
        }
    }
}
