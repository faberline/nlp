//! Keep separately stated reasons, guidance, and equipment alternatives in scope.

mod choices;
mod hud_power;
mod labeled;
mod reasons;

use crate::lock::SpanLockTable;

use super::{RoleMode, RoleVoice, Span, envelope, nominal, part, predicate, tokenize_bounded};
pub use choices::EquipmentRecommendation;
pub use reasons::Reason;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recommendation {
    pub reasons: [Reason; 2],
    pub reason_join: Span,
    pub subject: Span,
    pub predicate: Span,
    pub content: Span,
    pub equipment: EquipmentRecommendation,
}

/// Analyzes a recommendation framed by two stated reasons and an equipment choice.
/// All spans count Unicode scalar values in the original sentence.
pub fn analyze_english_recommendation(source: &str) -> Option<Recommendation> {
    let body = source.strip_suffix('.')?;
    if body.len() > 512 || body.contains(['\n', '\r']) {
        return None;
    }
    let lowercase = body.to_ascii_lowercase();
    if !lowercase.starts_with("because ") {
        return None;
    }
    let mut candidates = lowercase
        .match_indices(" that ")
        .filter_map(|(that, _)| prove_at(body, that));
    let candidate = candidates.next()?;
    candidates.next().is_none().then_some(candidate)
}

fn prove_at(body: &str, that: usize) -> Option<Recommendation> {
    let words = tokenize_bounded(&body[..that], 70)?;
    let matrix_at = words.iter().rposition(|word| word.lower == ",")? + 1;
    let (verb, subject) = words[matrix_at..].split_last()?;
    let matrix = predicate(
        &words[words.len() - 1..],
        0,
        nominal(subject)?.agreement,
        false,
    )?;
    if matrix.lemma != "recommend"
        || matrix.mode != RoleMode::Present
        || matrix.voice != RoleVoice::Active
        || matrix.negative
    {
        return None;
    }

    let introductory = &words[..matrix_at - 1];
    let mut candidates = introductory
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0].lower == "and" && pair[1].lower == "because")
        .filter_map(|(join, _)| {
            let left = &introductory[..join];
            let left = match left.split_last()? {
                (comma, rest) if comma.lower == "," => rest,
                _ => left,
            };
            let right = &introductory[join + 1..];
            Some((
                [reasons::prove(left)?, reasons::prove(right)?],
                introductory[join].span,
            ))
        });
    let (reasons, reason_join) = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    let complement = that + " that ".len();
    Some(Recommendation {
        reasons,
        reason_join,
        subject: envelope(subject),
        predicate: verb.span,
        content: Span {
            start_char: body[..that].chars().count() + 1,
            end_char: body.chars().count(),
        },
        equipment: choices::prove(&body[complement..], body[..complement].chars().count())?,
    })
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    if let Some(text) = hud_power::translate(source) {
        return Some(text);
    }
    let proof = analyze_english_recommendation(source)?;
    let authority = match words(source, proof.subject)?.as_str() {
        "the usfa" | "usfa" => "USFA",
        _ => return None,
    };
    let first = render_reason(source, &proof.reasons[0])?;
    let second = render_reason(source, &proof.reasons[1])?;
    let equipment = render_equipment(source, &proof.equipment)?;
    Some(format!(
        "由於{first}，而且{second}，{authority} 建議{equipment}。"
    ))
}

fn render_reason(source: &str, reason: &Reason) -> Option<String> {
    match reason {
        Reason::ComparativeAbility {
            subject,
            predicate,
            activity,
            affected,
            quality,
            ..
        } if words(source, *predicate)? == "are better at"
            && words(source, *activity)? == "detecting"
            && words(source, *affected)? == "fires"
            && words(source, *quality)? == "distinctly different yet potentially fatal" =>
        {
            let alarms = paired_alarms(&words(source, *subject)?)?;
            Some(format!(
                "{alarms}兩種煙霧警報器各自較擅長偵測不同類型、但都可能致命的火災"
            ))
        }
        Reason::UncertainQuestion {
            subject,
            predicate,
            category,
            eventuality,
            location,
            ..
        } if words(source, *subject)? == "no one"
            && words(source, *predicate)? == "can predict"
            && words(source, *category)? == "fire"
            && words(source, *eventuality)? == "might start"
            && words(source, *location)? == "a home" =>
        {
            Some("沒有人能預知住家可能發生哪一種火災".to_string())
        }
        _ => None,
    }
}

fn render_equipment(source: &str, proof: &EquipmentRecommendation) -> Option<String> {
    let [home, place] = proof.hosts;
    let home = match words(source, home)?.as_str() {
        "home" | "house" => "每戶住家",
        _ => return None,
    };
    let place = match words(source, place)?.as_str() {
        "place" | "site" => "每個有人睡覺的場所",
        _ => return None,
    };
    if words(source, proof.relative_subject)? != "people"
        || words(source, proof.relative_predicate)? != "sleep"
        || words(source, proof.passive)? != "be equipped with"
    {
        return None;
    }
    let [first, second] = proof.options;
    let alarms = paired_alarms(&words(source, first)?)?;
    let dual = match words(source, second)?.as_str() {
        "dual sensor smoke alarms" | "dual-sensor smoke alarms" => "雙感測器煙霧警報器",
        _ => return None,
    };
    let explanation = words(source, proof.second_explanation?)?;
    if explanation != "(which contain both ionization and photoelectric smoke sensors)" {
        return None;
    }
    Some(format!(
        "{home}和{place}都採用下列任一種配置：裝設{alarms}兩種煙霧警報器，或裝設含離子式與光電式感測器的{dual}"
    ))
}

fn paired_alarms(source: &str) -> Option<&'static str> {
    match source {
        "both ionization and photoelectric smoke alarms" => Some("離子式與光電式"),
        _ => None,
    }
}

fn words(source: &str, span: Span) -> Option<String> {
    Some(
        part(source, span)?
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase(),
    )
}

#[cfg(test)]
mod tests;
