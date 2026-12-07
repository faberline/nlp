//! A written condition on a location-relative action.

use super::super::{Span, Word, envelope, nominal, part};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaceCondition {
    pub span: Span,
    pub event: Span,
    pub occurrence: Span,
    pub required_departure: Span,
}

pub(super) fn prove(words: &[Word<'_>]) -> Option<PlaceCondition> {
    let [marker, there, is, body @ ..] = words else {
        return None;
    };
    if marker.lower != "if" || there.lower != "there" || is.lower != "is" {
        return None;
    }
    let mut parts = body.split(|word| word.lower == "and");
    let occurrence = parts.next()?;
    let departure = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    nominal(occurrence)?;
    let [subject, need, to, leave, place @ ..] = departure else {
        return None;
    };
    if subject.lower != "you" || need.lower != "need" || to.lower != "to" || leave.lower != "leave"
    {
        return None;
    }
    nominal(place)?;
    Some(PlaceCondition {
        span: envelope(words),
        event: envelope(&words[1..3 + occurrence.len()]),
        occurrence: envelope(occurrence),
        required_departure: envelope(departure),
    })
}

pub(super) fn render(source: &str, condition: &PlaceCondition) -> Option<String> {
    let occurrence = match part(source, condition.occurrence)?
        .to_ascii_lowercase()
        .as_str()
    {
        "a fire or other emergency" => "發生火災或其他緊急狀況",
        "a fire" => "發生火災",
        "an emergency" => "發生緊急狀況",
        _ => return None,
    };
    if !part(source, condition.required_departure)?
        .eq_ignore_ascii_case("you need to leave your home")
    {
        return None;
    }
    Some(format!("如果{occurrence}，而且你必須離家"))
}
