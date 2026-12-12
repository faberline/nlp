//! Attach the description to the weather and the reason to the neglected forecast.

use super::{Word, attached, words_are};

fn weather_topic(words: &[Word<'_>]) -> Option<&'static str> {
    let [action, complement @ ..] = words else {
        return None;
    };
    if action.lower != "forecasting" {
        return None;
    }
    let complement = match complement {
        [prefix, tail @ ..] if prefix.lower == "for" => tail,
        _ => complement,
    };
    let relative = attached(complement, "that")?;
    if words_are(relative.host, "weather") && words_are(relative.clause, "is not severe") {
        Some("預報非劇烈天氣")
    } else {
        None
    }
}

fn difficulty(words: &[Word<'_>]) -> Option<String> {
    let [modal, rest @ ..] = words else {
        return None;
    };
    if !matches!(modal.lower.as_str(), "can" | "may") {
        return None;
    }
    let (frequency, rest) = match rest {
        [adverb, tail @ ..] if adverb.lower == "often" => ("在不少情況下", tail),
        _ => ("", rest),
    };
    let description = if words_are(rest, "be more difficult") {
        "更困難"
    } else if words_are(rest, "be difficult") {
        "有困難"
    } else {
        return None;
    };
    Some(format!("{frequency}可能{description}"))
}

fn reason(words: &[Word<'_>]) -> Option<String> {
    let [article, subject, state, quality, join, impact @ ..] = words else {
        return None;
    };
    if article.lower != "the" || subject.lower != "weather" || join.lower != "and" {
        return None;
    }
    if !matches!(quality.lower.as_str(), "benign" | "mild")
        || !(words_are(impact, "low impact") || words_are(impact, "low-impact"))
    {
        return None;
    }
    let state = match state.lower.as_str() {
        "remains" => "仍然",
        "is" => "",
        _ => return None,
    };
    Some(format!("天氣{state}溫和、影響小"))
}

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let [conclusion, comma, rest @ ..] = words else {
        return None;
    };
    if !matches!(conclusion.lower.as_str(), "therefore" | "thus") || comma.lower != "," {
        return None;
    }
    let contrast = rest.iter().position(|word| word.lower == "but")?;
    let (comma, first) = rest[..contrast].split_last()?;
    if comma.lower != "," {
        return None;
    }
    let modal = first
        .iter()
        .position(|word| matches!(word.lower.as_str(), "can" | "may"))?;
    let topic = weather_topic(&first[..modal])?;
    let difficulty = difficulty(&first[modal..])?;
    let [copula, passive, cause, reason_words @ ..] = &rest[contrast + 1..] else {
        return None;
    };
    if copula.lower != "is" || passive.lower != "overlooked" || cause.lower != "because" {
        return None;
    }
    let reason = reason(reason_words)?;
    Some(format!(
        "因此，{topic}{difficulty}，但這類預報會因{reason}而被忽視。"
    ))
}
