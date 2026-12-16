//! Translate supported forecast statements while keeping each cause attached
//! to its own claim.

use faberline_nlp::{
    Span,
    doc::{Relation, RelationKind, RelationLevel},
};

fn difficulty_and_oversight(body: &str, sentence: Span, relations: &[Relation]) -> Option<String> {
    let opening = "therefore, ";
    let (difficulty, oversight) = body.strip_prefix(opening)?.split_once(", but ")?;
    let topic = difficulty
        .strip_prefix("forecasting for ")?
        .strip_suffix(" can often be more difficult")?;
    let topic = match topic {
        "weather that is not severe" | "non-severe weather" => "非劇烈天氣",
        _ => return None,
    };
    let (conditions, impact) = oversight
        .strip_prefix("is overlooked because the weather remains ")?
        .split_once(" and ")?;
    if conditions != "benign" || impact != "low impact" {
        return None;
    }

    let difficulty_start = sentence.start_char + opening.len();
    let difficulty_end = difficulty_start + difficulty.len();
    let but_start = difficulty_end + ", ".len();
    let but_span = Span {
        start_char: but_start,
        end_char: but_start + "but".len(),
    };
    let first_claim = Span {
        start_char: difficulty_start,
        end_char: difficulty_end,
    };
    let second_claim = Span {
        start_char: but_start,
        end_char: sentence.end_char,
    };
    let contrast = relations.iter().any(|relation| {
        relation.kind == RelationKind::Contrast
            && relation.level == RelationLevel::Clause
            && relation.correlate.is_none()
            && relation.connector == but_span
            && relation.arg1 == first_claim
            && relation.arg2 == second_claim
    });
    contrast.then(|| {
        format!(
            "因此，{topic}較難預報的情況並不少見，但這類預報卻因天氣依然平穩、影響不大而被忽視。"
        )
    })
}

fn confidence_level(phrase: &str) -> Option<&'static str> {
    match phrase {
        "low" => Some("偏低"),
        "moderate" => Some("中等"),
        "low-moderate" => Some("介於偏低與中等之間"),
        _ => None,
    }
}

fn convective_forecast_confidence(body: &str) -> Option<String> {
    let (degree, uncertainty) = body.split_once(" forecast confidence due to uncertainty in ")?;
    let (window, reason) = uncertainty
        .strip_prefix("convective development through ")?
        .split_once(", as ")?;
    let window = match window {
        "tonight" => "從現在到今晚結束",
        _ => return None,
    };
    let (phenomenon, effect) = reason
        .strip_prefix("each round of ")?
        .split_once(" will have an impact on ")?;
    if phenomenon != "convection" || effect != "the next" {
        return None;
    }
    Some(format!(
        "每一波對流都會影響下一波，因此{window}，對流會如何發展仍有變數，預報信心{}。",
        confidence_level(degree)?
    ))
}

fn temperature_forecast_confidence(body: &str) -> Option<String> {
    let (forecast, uncertainty) = body
        .strip_prefix("there is ")?
        .split_once(" because of timing uncertainty with ")?;
    let (degree, scope) = forecast.split_once(" confidence with ")?;
    let time = match scope.strip_prefix("the high temperature forecast ")? {
        "today" => "今天",
        "tomorrow" => "明天",
        _ => return None,
    };
    let pattern = match uncertainty.strip_prefix("the dissipating ")? {
        "wedge pattern" => "楔形天氣系統",
        _ => return None,
    };
    Some(format!(
        "由於{pattern}何時消散仍有變數，對{time}最高氣溫預報的信心{}。",
        confidence_level(degree)?
    ))
}

pub(crate) fn translate(source: &str, sentence: Span, relations: &[Relation]) -> Option<String> {
    // The offsets in the contrast check count ASCII characters.
    if !source.is_ascii() {
        return None;
    }
    let body = source.strip_suffix('.')?.to_ascii_lowercase();
    difficulty_and_oversight(&body, sentence, relations)
        .or_else(|| convective_forecast_confidence(&body))
        .or_else(|| temperature_forecast_confidence(&body))
}
