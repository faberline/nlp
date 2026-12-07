//! Translate bounded location relatives after proving their action and place scopes.

mod parse;

use crate::lock::SpanLockTable;

use super::{Span, Word, envelope, nominal, part, tokenize_bounded};

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || !source.ends_with('.') {
        return None;
    }
    let words = tokenize_bounded(source, 48)?;
    let relative = parse::parse(&words)?;
    let identified_place = match part(source, relative.matrix_subject)?
        .to_ascii_lowercase()
        .as_str()
    {
        "a visitor center" => "遊客中心",
        "this" => "這",
        _ => return None,
    };
    let place = match part(source, relative.place)?.to_ascii_lowercase().as_str() {
        "place" | "a place" => "地方",
        "point" | "the point" | "the only point" => "地點",
        _ => return None,
    };
    let area = match relative.area {
        None => "",
        Some(span) if part(source, span)?.eq_ignore_ascii_case("in the park") => "在園區內",
        _ => return None,
    };
    let exception = match relative.exception {
        None => "",
        Some(span)
            if part(source, span)?.eq_ignore_ascii_case("other than on the guided tours") =>
        {
            "除參加導覽行程外，"
        }
        _ => return None,
    };
    let visitors = part(source, relative.subject)?.eq_ignore_ascii_case("visitors");
    if !visitors {
        return None;
    }
    let actions = relative
        .actions
        .iter()
        .map(|action| render_action(source, action))
        .collect::<Option<Vec<_>>>()?;
    let (last, listed) = actions.split_last()?;
    let actions = if listed.is_empty() {
        last.to_string()
    } else {
        format!("{}和{last}", listed.join("、"))
    };
    let ability = if relative.exclusive {
        "唯一能"
    } else {
        "可以"
    };
    Some(format!(
        "{exception}{identified_place}是遊客{area}{ability}{actions}的{place}。"
    ))
}

fn render_action(source: &str, action: &parse::Action) -> Option<&'static str> {
    let argument = part(source, action.argument)?.to_ascii_lowercase();
    let preposition = match action.preposition {
        Some(span) => Some(part(source, span)?.to_ascii_lowercase()),
        None => None,
    };
    match (
        action.lemma.as_str(),
        preposition.as_deref(),
        argument.as_str(),
    ) {
        ("talk", Some("to"), "rangers") => Some("與保育員交談"),
        ("get", None, "maps") => Some("取得地圖"),
        ("go", Some("to"), "the bathroom") => Some("使用廁所"),
        ("view", None, "the cliff dwelling") => Some("看到崖壁民居"),
        _ => None,
    }
}
