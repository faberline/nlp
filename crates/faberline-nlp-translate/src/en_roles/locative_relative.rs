//! Translate bounded location relatives after proving their action and place scopes.

mod condition;
pub(in crate::en_roles) mod copular;
mod identity;
mod medical_location;
mod parse;
mod reporting;
mod shelter;
mod surface;
mod terms;
mod usual_care;

use crate::lock::SpanLockTable;

use super::{Span, Word, envelope, nominal, part, tokenize_bounded};

pub use condition::PlaceCondition;
pub use copular::{CopularRelative, ExcludedLocations, RelativeAction};

/// Finds a place and its finite relative without consulting a target-language dictionary.
pub fn analyze_english_copular_location_relative(source: &str) -> Option<CopularRelative> {
    copular::prove(&tokenize_bounded(source, 48)?)
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || !source.ends_with('.') {
        return None;
    }
    if let Some(text) = shelter::translate(source).or_else(|| usual_care::translate(source)) {
        return Some(text);
    }
    let words = tokenize_bounded(source, 48)?;
    render_ability(source, &words)
        .or_else(|| surface::translate(&words))
        .or_else(|| reporting::translate(&words))
        .or_else(|| identity::translate(source, &words))
        .or_else(|| medical_location::translate(&words))
}

fn render_ability(source: &str, words: &[Word<'_>]) -> Option<String> {
    let relative = parse::parse(words)?;
    let identified_place = match part(source, relative.matrix_subject)?
        .to_ascii_lowercase()
        .as_str()
    {
        "a visitor center" => "遊客中心",
        "this" => "這",
        _ => return None,
    };
    let place = terms::location(span_words(words, relative.place)?)?;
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
        .map(|action| render_action(words, action))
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

fn render_action(words: &[Word<'_>], action: &parse::Action) -> Option<String> {
    use terms::ObjectKind;

    let object = terms::object(span_words(words, action.argument)?)?;
    let preposition = match action.preposition {
        None => None,
        Some(span) => Some(span_words(words, span)?.first()?.lower.as_str()),
    };
    let text = object.text;
    match (action.lemma.as_str(), preposition, object.kind) {
        ("talk", Some("to"), ObjectKind::Person) => Some(format!("與{text}交談")),
        ("get", None, ObjectKind::Information) => Some(format!("取得{text}")),
        ("go", Some("to"), ObjectKind::Restroom) => Some(format!("使用{text}")),
        ("view", None, ObjectKind::VisibleSite) => Some(format!("看到{text}")),
        ("view", None, ObjectKind::Information) => Some(format!("查看{text}")),
        _ => None,
    }
}

fn span_words<'a, 's>(words: &'a [Word<'s>], span: Span) -> Option<&'a [Word<'s>]> {
    let first = words
        .iter()
        .position(|word| word.span.start_char == span.start_char)?;
    let last = words
        .iter()
        .position(|word| word.span.end_char == span.end_char)?;
    words.get(first..=last)
}
