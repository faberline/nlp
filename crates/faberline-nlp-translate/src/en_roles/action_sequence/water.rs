//! Keep the condition, alternative, and follow-up in the same procedure.

use super::{Word, following_actions, tokenize_bounded};

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn material(words: &[Word<'_>]) -> Option<&'static str> {
    if words_are(words, "a clean cloth") || words_are(words, "clean cloth") {
        Some("乾淨的布")
    } else if words_are(words, "paper towel") || words_are(words, "a paper towel") {
        Some("廚房紙巾")
    } else if words_are(words, "coffee filter") || words_are(words, "a coffee filter") {
        Some("咖啡濾紙")
    } else {
        None
    }
}

fn materials(words: &[Word<'_>]) -> Option<String> {
    let Some(or) = words.iter().position(|word| word.lower == "or") else {
        return Some(material(words)?.to_owned());
    };
    let left = &words[..or];
    let left = match left {
        [rest @ .., comma] if comma.lower == "," => rest,
        _ => left,
    };
    let preceding = left
        .split(|word| word.lower == ",")
        .map(material)
        .collect::<Option<Vec<_>>>()?;
    let last = material(&words[or + 1..])?;
    Some(format!("{}或{last}", preceding.join("、")))
}

fn cloudy_filter(source: &str) -> Option<String> {
    let words = tokenize_bounded(source.strip_suffix('.')?, 32)?;
    let comma = words.iter().position(|word| word.lower == ",")?;
    if !words_are(&words[..comma], "if the water is cloudy") {
        return None;
    }
    let [first, filter, theme, through, supplies @ ..] = &words[comma + 1..] else {
        return None;
    };
    if first.lower != "first"
        || filter.lower != "filter"
        || theme.lower != "it"
        || through.lower != "through"
    {
        return None;
    }
    Some(format!("如果水混濁，先用{}過濾。", materials(supplies)?))
}

fn settling_alternative(source: &str) -> Option<String> {
    let words = tokenize_bounded(source.strip_suffix('.')?, 16)?;
    if words_are(&words, "another option is to let it settle")
        || words_are(&words, "another option is to let the water settle")
    {
        Some("另一個做法是讓水沉澱。".to_owned())
    } else {
        None
    }
}

fn clear_water_followup(source: &str) -> Option<String> {
    let words = tokenize_bounded(source.strip_suffix('.')?, 24)?;
    let [then, comma, actions @ ..] = words.as_slice() else {
        return None;
    };
    if then.lower != "then" || comma.lower != "," {
        return None;
    }
    let and = actions.iter().position(|word| word.lower == "and")?;
    if !(words_are(&actions[..and], "draw off the clear water")
        || words_are(&actions[..and], "pour off the clear water"))
        || !words_are(&actions[and + 1..], "follow the steps below")
    {
        return None;
    }
    Some(format!("接著{}。", following_actions(source, actions)?))
}

pub(super) fn render(group: &[&str]) -> Option<Vec<String>> {
    let [condition, alternative, followup] = group else {
        return None;
    };
    Some(vec![
        cloudy_filter(condition)?,
        settling_alternative(alternative)?,
        clear_water_followup(followup)?,
    ])
}
