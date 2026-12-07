//! Compose travel advice from separately recognized premises and prohibitions.

use faberline_nlp::{Span, doc::Relation};

use super::initial_condition::has_initial_if;

pub(crate) fn translate_advisory_clauses(
    source: &str,
    sentence: Span,
    relations: &[Relation],
) -> Option<String> {
    // ASCII English keeps byte offsets in step with source character offsets.
    if !source.is_ascii() {
        return None;
    }
    let body = source.strip_suffix('.')?.to_ascii_lowercase();
    if let Some(initial_condition) = body.strip_prefix("if ") {
        let (premise, advice) = initial_condition.split_once(", ")?;
        let comma = sentence.start_char + "if ".len() + premise.len();
        if !has_initial_if(sentence, comma, relations) {
            return None;
        }
        return Some(format!(
            "如果{}，就{}。",
            translate_premise(premise)?,
            translate_prohibition(advice)?
        ));
    }

    // The source analyzer does not mark trailing causes. This path still
    // requires two complete clauses. An extra connector, quote or qualifier
    // makes one of those clauses fail to parse.
    let (advice, premise) = body.split_once(" because ")?;
    Some(format!(
        "{}，因為{}。",
        translate_prohibition(advice)?,
        translate_premise(premise)?
    ))
}

fn translate_premise(source: &str) -> Option<String> {
    if let Some((subject, state)) = source.split_once(" is ") {
        let translation = match (subject, state) {
            ("visibility", "poor") => "能見度不佳",
            ("driving", "necessary") => "非開車不可",
            _ => return None,
        };
        return Some(translation.into());
    }
    if let Some((area, service)) = source.split_once(" has no ") {
        let place = park(area.strip_prefix("most of ")?)?;
        let service = signal(service)?;
        return Some(format!("{place}大部分地區都沒有{service}"));
    }
    let (services, area) = source
        .strip_prefix("there may not be ")?
        .split_once(" in ")?;
    let (coverage, reception) = services.split_once(" and ")?;
    let place = park(area)?;
    let coverage = match coverage {
        "cellular coverage" => "行動網路涵蓋範圍",
        _ => return None,
    };
    let reception = signal(reception)?;
    Some(format!(
        "{place}可能不在{coverage}內，也可能收不到{reception}"
    ))
}

fn park(source: &str) -> Option<&'static str> {
    Some(match source {
        "mount rainier national park" => "雷尼爾山國家公園",
        "your park" => "你去的公園",
        _ => return None,
    })
}

fn signal(source: &str) -> Option<&'static str> {
    match source {
        "cell coverage" | "reception" => Some("手機訊號"),
        _ => None,
    }
}

fn translate_prohibition(source: &str) -> Option<String> {
    let (verb, modifier) = source.strip_prefix("do not ")?.split_once(' ')?;
    match verb {
        "travel" if modifier == "at all" => Some("一律不要行進".into()),
        "rely" if modifier == "on your cell phone" => Some("不要依賴手機".into()),
        "drive" => {
            let (first, second) = modifier.split_once(" or ")?;
            Some(format!(
                "不要{}，也不要{}",
                driving_route(first)?,
                driving_route(second)?
            ))
        }
        _ => None,
    }
}

fn driving_route(source: &str) -> Option<&'static str> {
    let (preposition, place) = source.split_once(' ')?;
    Some(match (preposition, place) {
        ("over", "a flooded road") => "開上積水的道路",
        ("through", "flowing water") => "開車穿越流動的水",
        _ => return None,
    })
}
