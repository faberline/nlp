//! A trailing condition that scopes over coordinated purposes of a directive.

use super::super::{RoleMode, Word, nominal, verb_lemma};
use super::{Conditional, ConditionalPlacement, finite_at, words_at};

fn need_to_leave(words: &[Word<'_>]) -> Option<String> {
    let [actor, _, to, action, owner, place] = words else {
        return None;
    };
    let need = finite_at(words, 1)?;
    if actor.lower != "you"
        || need.lemma != "need"
        || need.mode != RoleMode::Present
        || need.negative
        || need.end != 2
        || to.lower != "to"
        || !matches!(verb_lemma(&action.lower), Some("leave" | "evacuate"))
    {
        return None;
    }
    let destination = match (owner.lower.as_str(), place.lower.as_str()) {
        ("your", "home") => "住家",
        ("the", "building") => "這棟建築物",
        _ => return None,
    };
    let leave = if action.lower == "evacuate" {
        "撤離"
    } else {
        "離開"
    };
    Some(format!("你需要{leave}{destination}"))
}

fn contact_group(words: &[Word<'_>]) -> Option<String> {
    let target = |word: &Word<'_>| match word.lower.as_str() {
        "friends" => Some("朋友"),
        "family" => Some("家人"),
        "neighbors" => Some("鄰居"),
        _ => None,
    };
    match words {
        [person] => Some(target(person)?.to_owned()),
        [first, and, second] if and.lower == "and" && first.lower != second.lower => {
            let left = target(first)?;
            let right = target(second)?;
            if matches!((left, right), ("朋友", "家人") | ("家人", "朋友")) {
                Some("親友".to_owned())
            } else {
                Some(format!("{left}和{right}"))
            }
        }
        _ => None,
    }
}

fn time_allocation(words: &[Word<'_>]) -> Option<String> {
    let [
        command,
        enough,
        time,
        to,
        first,
        and,
        second,
        recipient @ ..,
    ] = words
    else {
        return None;
    };
    if !matches!(verb_lemma(&command.lower), Some("allow" | "reserve"))
        || !matches!(enough.lower.as_str(), "enough" | "sufficient")
        || nominal(&words[2..3])?.head != "time"
        || time.lower != "time"
        || to.lower != "to"
        || verb_lemma(&first.lower) != Some("pack")
        || and.lower != "and"
        || !matches!(verb_lemma(&second.lower), Some("inform" | "notify"))
    {
        return None;
    }
    // The first bare verb packs. The second verb has the recipient group.
    // A single infinitive marker makes both coordinated actions purposes of time.
    Some(format!(
        "請預留足夠時間打包並通知{}",
        contact_group(recipient)?
    ))
}

pub(super) fn render(source: &str, condition: &Conditional) -> Option<String> {
    if condition.placement != ConditionalPlacement::Trailing
        || condition.consequence.start_char != 0
        || condition.antecedent.end_char != condition.punctuation.start_char
    {
        return None;
    }
    let need = need_to_leave(&words_at(source, condition.antecedent)?)?;
    let allocate = time_allocation(&words_at(source, condition.consequence)?)?;
    Some(format!("如果{need}，{allocate}。"))
}
