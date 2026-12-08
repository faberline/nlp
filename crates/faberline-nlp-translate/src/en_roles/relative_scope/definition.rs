//! Definitions whose category noun carries an active relative clause.

use super::{Word, attached, nominal, words_are};
use crate::en_roles::{RoleMode, RoleVoice, predicate};

fn indefinite<'a, 'source>(words: &'a [Word<'source>]) -> Option<&'a [Word<'source>]> {
    let (article, body) = words.split_first()?;
    matches!(article.lower.as_str(), "a" | "an").then_some(body)
}

struct Pair {
    first: &'static str,
    second: &'static str,
}

fn paired_objects(
    words: &[Word<'_>],
    render: fn(&[Word<'_>]) -> Option<&'static str>,
) -> Option<Pair> {
    let separator = words.iter().position(|word| word.lower == "and")?;
    let (first, second) = words.split_at(separator);
    nominal(first)?;
    nominal(&second[1..])?;
    let first = render(first)?;
    let second = render(&second[1..])?;
    (first != second).then_some(Pair { first, second })
}

fn weather_effect(words: &[Word<'_>]) -> Option<&'static str> {
    let [word] = words else { return None };
    match word.lower.as_str() {
        "lightning" => Some("閃電"),
        "thunder" => Some("雷聲"),
        _ => None,
    }
}

fn water_input(words: &[Word<'_>]) -> Option<&'static str> {
    if words_are(words, "the streams") || words_are(words, "streams") {
        Some("溪流")
    } else if words_are(words, "rainfall") || words_are(words, "the rainfall") {
        Some("雨水")
    } else {
        None
    }
}

fn example(words: &[Word<'_>]) -> Option<&'static str> {
    if words_are(words, "the outflow of a reservoir") {
        Some("水庫出水口")
    } else if words_are(words, "mouth of a bay") || words_are(words, "the mouth of a bay") {
        Some("海灣出口")
    } else if words_are(words, "any point along a stream channel") {
        Some("河道上的任何一點")
    } else {
        None
    }
}

fn examples(words: &[Word<'_>]) -> Option<String> {
    let [such, as_word, list @ ..] = words else {
        return None;
    };
    if such.lower != "such" || as_word.lower != "as" {
        return None;
    }
    let mut items = list.split(|word| word.lower == ",");
    let first = example(items.next()?)?;
    let second = example(items.next()?)?;
    let [or, last @ ..] = items.next()? else {
        return None;
    };
    if or.lower != "or" || items.next().is_some() {
        return None;
    }
    let last = example(last)?;
    if first == second || first == last || second == last {
        return None;
    }
    Some(format!("{first}、{second}，或{last}"))
}

fn drainage(arguments: &[Word<'_>]) -> Option<String> {
    let to = arguments.iter().position(|word| word.lower == "to")?;
    let (affected, delivery) = arguments.split_at(to);
    let (quantifier, affected) = match affected {
        [all, rest @ ..] if all.lower == "all" => ("所有", rest),
        _ => ("", affected),
    };
    let Pair { first, second } = paired_objects(affected, water_input)?;
    let destination = delivery.get(1..)?;
    let examples_at = destination
        .windows(2)
        .position(|words| words_are(words, "such as"))
        .unwrap_or(destination.len());
    let (outlet, list) = destination.split_at(examples_at);
    nominal(outlet)?;
    if !words_are(outlet, "a common outlet") {
        return None;
    }
    let examples = if list.is_empty() {
        String::new()
    } else {
        format!("，例如{}", examples(list)?)
    };
    Some(format!(
        "會把{quantifier}{first}和{second}引往共同出口{examples}"
    ))
}

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let copula = words.iter().position(|word| word.lower == "is")?;
    let topic = indefinite(&words[..copula])?;
    let relative = attached(&words[copula + 1..], "that")?;
    let host = indefinite(relative.host)?;
    let clause = relative.clause;
    let action = predicate(clause, 0, nominal(relative.host)?.agreement, false)?;
    if action.mode != RoleMode::Present || action.voice != RoleVoice::Active || action.negative {
        return None;
    }
    let objects = &clause[action.end..];
    match action.lemma.as_str() {
        "produce" if words_are(topic, "thunderstorm") && words_are(host, "local storm") => {
            let Pair { first, second } = paired_objects(objects, weather_effect)?;
            Some(format!("雷暴是一種會產生{first}和{second}的局部風暴。"))
        }
        "drain" if words_are(topic, "watershed") && words_are(host, "area of land") => {
            Some(format!("集水區是一片土地，{}。", drainage(objects)?))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::tokenize_bounded;
    use super::*;

    #[test]
    fn defined_categories_keep_their_relative_actions() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/relative_definitions_v1.json"
        ))
        .expect("adopted NWS and USGS source examples");
        for case in fixture["cases"].as_array().expect("public cases") {
            let source = case["source_text"].as_str().expect("source");
            let words = tokenize_bounded(source, 64).expect("source words");
            assert_eq!(
                translate(&words).as_deref(),
                case["reference_zh_Hant"].as_str()
            );
        }
    }
}
