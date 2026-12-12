use super::super::{RoleMode, RoleVoice, part, tokenize_bounded};
use super::copular::prove_location_phrase;

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (left, right) = body.split_once('—')?;
    if right.contains('—') {
        return None;
    }
    let (condition, instruction) = left.trim().split_once(',')?;
    if !condition.trim().eq_ignore_ascii_case("if you have pets") {
        return None;
    }
    let instruction = instruction.trim();
    let (verb, argument) = instruction.split_once(char::is_whitespace)?;
    if !verb.eq_ignore_ascii_case("find") {
        return None;
    }
    let argument = argument.trim();
    let words = tokenize_bounded(argument, 48)?;
    let proof = prove_location_phrase(&words)?;
    if !part(argument, proof.location)?.eq_ignore_ascii_case("a place")
        || !part(argument, proof.subject)?.eq_ignore_ascii_case("they")
        || proof.area.is_some()
        || proof.join.is_some()
        || proof.exclusion.is_some()
        || proof.condition.is_some()
        || proof.actions.len() != 1
    {
        return None;
    }
    let action = &proof.actions[0];
    if action.lemma != "stay"
        || action.mode != RoleMode::Can
        || action.voice != RoleVoice::Active
        || action.negative
        || action.object.is_some()
        || action.agent.is_some()
        || !action.adjuncts.is_empty()
    {
        return None;
    }
    let rhs = tokenize_bounded(right.trim(), 48)?;
    let tokens: Vec<&str> = rhs.iter().map(|word| word.lower.as_str()).collect();
    let only = tokens.iter().position(|w| *w == "only")?;
    if tokens.get(..only)? != ["most", "public", "shelters"]
        || tokens.get(only + 1..)? != ["allow", "service", "animals"]
    {
        return None;
    }
    let pets = "如果你有寵物";
    let place = "請找一處牠們可以待的地方";
    let limitation = "大多數公共避難所只允許服務性動物進入";
    Some(format!("{pets}，{place}；{limitation}。"))
}
