//! A finite installation event with two locations and an explicit precondition.

use faberline_nlp::{Span, doc::Relation};

use super::super::{RoleMode, Word};
use super::{Conditional, finite_at, words_at};

fn home_space(word: &Word<'_>) -> Option<&'static str> {
    match word.lower.as_str() {
        "basement" => Some("地下室"),
        "crawlspace" => Some("地板下的低矮空間"),
        _ => None,
    }
}

fn prerequisite(words: &[Word<'_>]) -> Option<String> {
    let [owner, _, article, unconditioned, first, or, second] = words else {
        return None;
    };
    let hold = finite_at(words, 1)?;
    if owner.lower != "you"
        || hold.lemma != "have"
        || hold.negative
        || hold.end != 2
        || !matches!(article.lower.as_str(), "an" | "a")
        || unconditioned.lower != "unconditioned"
        || or.lower != "or"
    {
        return None;
    }
    let first = home_space(first)?;
    let second = home_space(second)?;
    (first != second).then(|| format!("你的{first}或{second}未供暖或降溫"))
}

fn installer(words: &[Word<'_>]) -> Option<String> {
    let [possessor, role] = words else {
        return None;
    };
    let label = match role.lower.as_str() {
        "contractor" => "承包商",
        "installer" => "安裝人員",
        _ => return None,
    };
    let owner = match possessor.lower.as_str() {
        "your" => "你的",
        "the" => "",
        _ => return None,
    };
    Some(format!("{owner}{label}"))
}

fn insulation(words: &[Word<'_>]) -> Option<&'static str> {
    match words {
        [material] if material.lower == "insulation" => Some("隔熱材料"),
        [modifier, material] if modifier.lower == "foam" && material.lower == "insulation" => {
            Some("泡棉隔熱材料")
        }
        _ => None,
    }
}

fn between(words: &[Word<'_>]) -> Option<&'static str> {
    let [article, member, beam] = words else {
        return None;
    };
    if article.lower != "the" || beam.lower != "joists" {
        return None;
    }
    match member.lower.as_str() {
        "floor" => Some("地板托梁之間"),
        "ceiling" => Some("天花板托梁之間"),
        _ => None,
    }
}

fn against(words: &[Word<'_>]) -> Option<&'static str> {
    let [prep, article, surface, position] = words else {
        return None;
    };
    if prep.lower != "against" || article.lower != "the" || position.lower != "above" {
        return None;
    }
    match surface.lower.as_str() {
        "floor" => Some("上方地板的底面"),
        "ceiling" => Some("上方的天花板"),
        _ => None,
    }
}

fn consequence(words: &[Word<'_>]) -> Option<String> {
    let event = (1..words.len()).find_map(|start| {
        let event = finite_at(words, start)?;
        (event.lemma == "install").then_some(event)
    })?;
    let actor = installer(&words[..event.start])?;
    let recommendation = match event.mode {
        RoleMode::Should => "應",
        RoleMode::Must => "必須",
        _ => return None,
    };
    if event.negative {
        return None;
    }

    let tail = &words[event.end..];
    let prep = tail.iter().position(|word| word.lower == "between")?;
    let material = insulation(&tail[..prep])?;
    let locations = &tail[prep + 1..];
    let join = locations.iter().position(|word| word.lower == "and")?;
    let cavity = between(&locations[..join])?;
    let surface = against(&locations[join + 1..])?;
    let action = match event.manner.map(|index| words[index].lower.as_str()) {
        Some("fully") => "完整裝設",
        None => "裝設",
        _ => return None,
    };
    Some(format!(
        "{actor}{recommendation}在{cavity}{action}{material}，並使材料貼緊{surface}"
    ))
}

pub(super) fn render(
    source: &str,
    condition: &Conditional,
    relations: &[Relation],
    sentence: Span,
) -> Option<String> {
    if !condition.full_document_edge(relations, sentence) {
        return None;
    }
    let prerequisite = prerequisite(&words_at(source, condition.antecedent)?)?;
    let consequence = consequence(&words_at(source, condition.consequence)?)?;
    Some(format!("如果{prerequisite}，{consequence}。"))
}
