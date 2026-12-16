//! Preserve the people modified by each of two nested relative clauses.

use super::super::{Agreement, RoleMode, RoleVoice, predicate};
use super::{Word, attached, words_are};

fn profession(word: &str) -> Option<&'static str> {
    match word {
        "designers" => Some("設計師"),
        "strategists" => Some("策略師"),
        _ => None,
    }
}

fn staff(words: &[Word<'_>]) -> Option<String> {
    let [quality, first, join, second] = words else {
        return None;
    };
    if join.lower != "and" || first.lower == second.lower {
        return None;
    }
    let quality = match quality.lower.as_str() {
        "amazing" | "excellent" => "出色的",
        "experienced" => "經驗豐富的",
        _ => return None,
    };
    Some(format!(
        "{quality}{}和{}",
        profession(&first.lower)?,
        profession(&second.lower)?
    ))
}

fn offering(word: &str) -> Option<&'static str> {
    match word {
        "product" => Some("產品"),
        "service" => Some("服務"),
        _ => None,
    }
}

fn user_purpose(words: &[Word<'_>]) -> Option<String> {
    let relative = attached(words, "who")?;
    if !(words_are(relative.host, "the people") || words_are(relative.host, "people")) {
        return None;
    }
    let action = predicate(relative.clause, 0, Agreement::Other, false)?;
    if action.lemma != "use"
        || action.mode != RoleMode::Will
        || action.voice != RoleVoice::Active
        || action.negative
    {
        return None;
    }
    let [owner, first, join, second] = relative.clause.get(action.end..)? else {
        return None;
    };
    if join.lower != "or" || first.lower == second.lower {
        return None;
    }
    let owner = match owner.lower.as_str() {
        "your" => "你的",
        "our" => "我們的",
        _ => return None,
    };
    Some(format!(
        "日後會使用{owner}{}或{}的人",
        offering(&first.lower)?,
        offering(&second.lower)?
    ))
}

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let [subject, verb, rest @ ..] = words else {
        return None;
    };
    if subject.lower != "we" || verb.lower != "have" {
        return None;
    }
    let relative = attached(rest, "who")?;
    let staff = staff(relative.host)?;
    let (predicate, users) = relative.clause.split_at_checked(7)?;
    if !words_are(predicate, "are skilled in fulfilling the needs of") {
        return None;
    }
    let users = user_purpose(users)?;
    Some(format!("我們有{staff}，他們擅長滿足{users}的需求。"))
}
