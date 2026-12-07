//! Render reviewed location and action senses from a source-side clause proof.

use super::super::{RoleMode, RoleVoice, Span, Word, part};
use super::condition;
use super::copular::{self, RelativeAction};
use super::{span_words, terms};

pub(super) fn translate(source: &str, words: &[Word<'_>]) -> Option<String> {
    let proof = copular::prove(words)?;
    let named_place = match part(source, proof.matrix_subject)?
        .to_ascii_lowercase()
        .as_str()
    {
        "a group quarters" | "group quarters" => "團體住所",
        "a visitor center" | "visitor center" => "遊客中心",
        "this" | "it" => "這",
        _ => return None,
    };
    let copula = match part(source, proof.copula)?.to_ascii_lowercase().as_str() {
        "is" | "are" => "是",
        "was" | "were" => "曾是",
        _ => return None,
    };
    let place = terms::location(span_words(words, proof.location)?)?;
    let place = if place == "地方" { "場所" } else { place };
    let people = match part(source, proof.subject)?.to_ascii_lowercase().as_str() {
        "people" => "人們",
        "visitors" => "遊客",
        "your household members" => "同住者",
        _ => return None,
    };
    let actions = proof
        .actions
        .iter()
        .map(action)
        .collect::<Option<Vec<_>>>()?;
    let activities = join(source, &actions, proof.join)?;
    if let Some(condition) = proof.condition {
        let area = part(source, proof.area?)?;
        if !area.eq_ignore_ascii_case("in your neighborhood")
            || !matches!(proof.actions.as_slice(), [verb] if verb.lemma == "meet")
            || proof.exclusion.is_some()
        {
            return None;
        }
        let condition = condition::render(source, &condition)?;
        return Some(format!(
            "{named_place}{copula}你住家附近的一處集合地點；{condition}，{people}{activities}。"
        ));
    }
    if proof.area.is_some() || proof.actions.iter().any(|verb| verb.lemma == "meet") {
        return None;
    }
    let ending = match proof.exclusion {
        None => "。".to_owned(),
        Some(excluded) => {
            let places = excluded
                .members
                .iter()
                .map(|&member| excluded_location(source, member))
                .collect::<Option<Vec<_>>>()?;
            format!("，不包括{}。", join(source, &places, excluded.join)?)
        }
    };
    Some(format!(
        "{named_place}{copula}{people}{activities}的{place}{ending}"
    ))
}

fn action(action: &RelativeAction) -> Option<String> {
    if action.voice != RoleVoice::Active
        || action.negative
        || action.object.is_some()
        || action.agent.is_some()
        || !action.adjuncts.is_empty()
    {
        return None;
    }
    let mode = match action.mode {
        RoleMode::Present => "",
        RoleMode::Past => "曾",
        RoleMode::Can => "可以",
        RoleMode::Will => "會",
        _ => return None,
    };
    let action = match action.lemma.as_str() {
        "live" => "居住",
        "stay" => "暫住",
        "sleep" => "睡覺",
        "meet" => "在這裡會合",
        _ => return None,
    };
    Some(format!("{mode}{action}"))
}

fn excluded_location(source: &str, span: Span) -> Option<&'static str> {
    Some(match part(source, span)?.to_ascii_lowercase().as_str() {
        "the usual house" | "a usual house" | "usual house" => "一般住宅",
        "house" | "a house" | "the house" => "住宅",
        "apartment" | "an apartment" | "the apartment" => "公寓",
        "mobile home" | "a mobile home" | "the mobile home" => "行動住宅",
        _ => return None,
    })
}

fn join(source: &str, items: &[impl AsRef<str>], join: Option<Span>) -> Option<String> {
    let (last, listed) = items.split_last()?;
    if listed.is_empty() {
        return join.is_none().then(|| last.as_ref().to_owned());
    }
    let join = match part(source, join?)?.to_ascii_lowercase().as_str() {
        "or" => "或",
        "and" => "和",
        _ => return None,
    };
    let listed = listed.iter().map(AsRef::as_ref).collect::<Vec<_>>();
    Some(format!("{}{join}{}", listed.join("、"), last.as_ref()))
}
