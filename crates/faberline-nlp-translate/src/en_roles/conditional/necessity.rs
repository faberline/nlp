//! Keep necessity in the condition and the instruction in the consequence.

use super::super::{
    RoleMode, Word, basic_nominal, envelope, nominal, tokenize_bounded, verb_lemma,
};
use super::{Conditional, ConditionalPlacement, copular_complement, finite_at};
use faberline_nlp::{Span, doc::Relation};

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn winter_condition(words: &[Word<'_>]) -> bool {
    let [snow, and, ice, are, ..] = words else {
        return false;
    };
    snow.lower == "snow"
        && and.lower == "and"
        && ice.lower == "ice"
        && are.lower == "are"
        && copular_complement(words).is_some_and(|place| words_are(place, "on the ground"))
}

fn necessity(words: &[Word<'_>]) -> Option<&'static str> {
    let mut parts = words.split(|word| word.lower == "when");
    let main = parts.next()?;
    let time = parts.next();
    if main.first()?.lower != "you" || parts.next().is_some() {
        return None;
    }
    let action = finite_at(main, 1)?;
    if action.mode != RoleMode::Must || action.negative || action.manner.is_some() {
        return None;
    }
    let tail = &main[action.end..];
    match (action.lemma.as_str(), time) {
        ("leave", None) if words_are(tail, "the group") && basic_nominal(tail).is_some() => {
            Some("你必須離開團隊")
        }
        ("go", Some(time)) if words_are(tail, "out") && winter_condition(time) => {
            Some("地上有冰雪，而你必須外出")
        }
        _ => None,
    }
}

fn arrival(words: &[Word<'_>]) -> bool {
    let [when, actor, _, to, arrive] = words else {
        return false;
    };
    let Some(plan) = finite_at(&words[1..], 1) else {
        return false;
    };
    when.lower == "when"
        && actor.lower == "you"
        && plan.lemma == "plan"
        && plan.mode == RoleMode::Present
        && !plan.negative
        && plan.end == 2
        && to.lower == "to"
        && verb_lemma(&arrive.lower) == Some("arrive")
}

fn notify(words: &[Word<'_>]) -> bool {
    let [person, know, objects @ ..] = words else {
        return false;
    };
    if person.lower != "someone" || verb_lemma(&know.lower) != Some("know") {
        return false;
    }
    let mut parts = objects.split(|word| word.lower == "and");
    let Some(destination) = parts.next() else {
        return false;
    };
    words_are(destination, "your destination")
        && basic_nominal(destination).is_some_and(|noun| noun.head == "destination")
        && parts.next().is_some_and(arrival)
        && parts.next().is_none()
}

fn instruction(words: &[Word<'_>]) -> Option<&'static str> {
    let (action, object) = words.split_first()?;
    match verb_lemma(&action.lower)? {
        "use" if words_are(object, "the buddy system") && nominal(object).is_some() => {
            Some("請採用結伴制度")
        }
        "let" if notify(object) => Some("請告訴他人你的目的地和預計抵達時間"),
        _ => None,
    }
}

pub(super) fn render(source: &str, relations: &[Relation], sentence: Span) -> Option<String> {
    let mut opening = source.split_ascii_whitespace();
    if !["if", "you", "must"].iter().all(|expected| {
        opening
            .next()
            .is_some_and(|word| word.eq_ignore_ascii_case(expected))
    }) {
        return None;
    }
    let end = source.strip_suffix('.')?.chars().count();
    if source.contains(['\t', '\n', '\r']) {
        return None;
    }
    let words = tokenize_bounded(source, 60)?;
    let marker = words.first()?.span;
    if marker.start_char != 0 {
        return None;
    }
    let mut commas = words
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == ",");
    let (divide, comma) = commas.next()?;
    if commas.next().is_some() {
        return None;
    }
    let antecedent = words.get(1..divide)?;
    let consequence = words.get(divide + 1..)?;
    let condition = necessity(antecedent)?;
    let command = instruction(consequence)?;
    let form = Conditional {
        placement: ConditionalPlacement::Leading,
        marker,
        antecedent: envelope(antecedent),
        consequence: envelope(consequence),
        boundary: Some(comma.span),
        outcome_marker: None,
        punctuation: Span {
            start_char: end,
            end_char: end + 1,
        },
    };
    (form.consequence.end_char == end && form.full_document_edge(relations, sentence))
        .then(|| format!("如果{condition}，{command}。"))
}
