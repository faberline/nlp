//! Conditional consequences with two written events and an explicit join.

use faberline_nlp::{
    Span,
    doc::{Relation, RelationKind, RelationLevel},
};

use super::super::{RoleMode, Word, nominal, verb_lemma};
use super::{Conditional, finite_at, words_at};

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn split_at_word<'a, 'source>(
    words: &'a [Word<'source>],
    marker: &str,
) -> Option<(&'a [Word<'source>], &'a [Word<'source>])> {
    let split = words.iter().position(|word| word.lower == marker)?;
    Some((&words[..split], &words[split + 1..]))
}

fn available_note_takers(words: &[Word<'_>]) -> Option<&'static str> {
    let [there, are, count, roles @ ..] = words else {
        return None;
    };
    if there.lower != "there" || are.lower != "are" || !matches!(count.lower.as_str(), "two" | "2")
    {
        return None;
    }
    let (role, session) = split_at_word(roles, "available")?;
    if !(words_are(role, "notetakers")
        || words_are(role, "note-takers")
        || words_are(role, "note takers"))
        || !words_are(session, "for a session")
    {
        return None;
    }
    Some("某場活動有兩位人員可以做筆記")
}

fn note_action(words: &[Word<'_>]) -> Option<&'static str> {
    let [action, kind, notes] = words else {
        return None;
    };
    if verb_lemma(&action.lower) != Some("take") || notes.lower != "notes" {
        return None;
    }
    match kind.lower.as_str() {
        "verbatim" => Some("逐字記錄"),
        "interaction" => Some("記錄互動情形"),
        _ => None,
    }
}

fn assign_recording_tasks(
    antecedent: &[Word<'_>],
    consequent: &[Word<'_>],
    form: &Conditional,
    relations: &[Relation],
    sentence: Span,
) -> Option<String> {
    let prerequisite = available_note_takers(antecedent)?;
    let [consider, having, first @ ..] = consequent else {
        return None;
    };
    if verb_lemma(&consider.lower) != Some("consider") || having.lower != "having" {
        return None;
    }
    let (first, second) = split_at_word(first, ",")?;
    let [one, person, action @ ..] = first else {
        return None;
    };
    let [and, the, other, next @ ..] = second else {
        return None;
    };
    if one.lower != "one"
        || person.lower != "person"
        || and.lower != "and"
        || the.lower != "the"
        || other.lower != "other"
    {
        return None;
    }
    let action_text = note_action(action)?;
    let other_text = note_action(next)?;
    let first_end = action.last()?.span.end_char;
    if !form.document_edge(
        relations,
        sentence,
        &[
            first_end,
            form.consequence.end_char,
            form.punctuation.end_char,
        ],
    ) {
        return None;
    }
    Some(format!(
        "如果{prerequisite}，不妨由一人{action_text}，另一人{other_text}。"
    ))
}

fn storm_eye_motion(words: &[Word<'_>]) -> Option<&'static str> {
    let motion = (1..words.len()).find_map(|start| finite_at(words, start))?;
    if !words_are(&words[..motion.start], "the eye of the storm")
        || motion.mode != RoleMode::Present
        || motion.negative
        || motion.manner.is_some()
        || !matches!(motion.lemma.as_str(), "pass" | "move")
        || !(words_are(&words[motion.end..], "over your area")
            || words_are(&words[motion.end..], "across your area"))
    {
        return None;
    }
    Some("颶風眼通過你所在的地區")
}

fn calm_period(words: &[Word<'_>]) -> Option<&'static str> {
    let [there, will, be, group @ ..] = words else {
        return None;
    };
    if there.lower != "there"
        || will.lower != "will"
        || be.lower != "be"
        || nominal(group)?.head != "period"
    {
        return None;
    }
    let (period, quality) = split_at_word(group, "of")?;
    if !words_are(quality, "calm") {
        return None;
    }
    if words_are(period, "a short period") || words_are(period, "a brief period") {
        Some("會有一段短暫的平靜")
    } else {
        None
    }
}

fn stronger_wind(words: &[Word<'_>]) -> Option<String> {
    let end = (1..words.len()).find_map(|start| {
        let event = finite_at(words, start)?;
        (event.lemma == "increase").then_some(event)
    })?;
    if !words_are(&words[..end.start], "the wind speed")
        || end.mode != RoleMode::Present
        || end.negative
    {
        return None;
    }
    let manner = match end.manner.map(|index| words[index].lower.as_str()) {
        Some("rapidly" | "quickly") => "迅速",
        None => "",
        _ => return None,
    };
    let (strength, direction) = split_at_word(&words[end.end..], "coming")?;
    if !(words_are(strength, "to hurricane force winds")
        || words_are(strength, "to hurricane-force winds"))
        || !words_are(direction, "from the opposite direction")
    {
        return None;
    }
    Some(format!("風速會{manner}增強至颶風強度，風向來自相反方向"))
}

fn weather_contrast(
    antecedent: &[Word<'_>],
    consequent: &[Word<'_>],
    form: &Conditional,
    relations: &[Relation],
    sentence: Span,
) -> Option<String> {
    let condition = storm_eye_motion(antecedent)?;
    let (calm, contrast) = split_at_word(consequent, ",")?;
    let calm_text = calm_period(calm)?;
    let [but, tail @ ..] = contrast else {
        return None;
    };
    let (location, wind) = split_at_word(tail, ",")?;
    if but.lower != "but" || !words_are(location, "at the other side of the eye") {
        return None;
    }
    let wind_text = stronger_wind(wind)?;
    let calm_end = calm.last()?.span.end_char;
    if !form.document_edge(
        relations,
        sentence,
        &[
            calm_end,
            form.consequence.end_char,
            form.punctuation.end_char,
        ],
    ) {
        return None;
    }
    let offset = sentence.start_char;
    let location_end = location.last()?.span.end_char;
    let mut contrast_edges = relations.iter().filter(|edge| {
        edge.kind == RelationKind::Contrast
            && edge.level == RelationLevel::Clause
            && edge.correlate.is_none()
            && edge.connector.start_char == offset + but.span.start_char
            && edge.connector.end_char == offset + but.span.end_char
            && edge.arg1.start_char == offset + form.consequence.start_char
            && edge.arg1.end_char == offset + calm_end
            && edge.arg2.start_char == offset + but.span.start_char
            && edge.arg2.end_char >= offset + location_end
            && edge.arg2.end_char <= offset + form.punctuation.end_char
    });
    if contrast_edges.next().is_none() || contrast_edges.next().is_some() {
        return None;
    }
    Some(format!(
        "如果{condition}，{calm_text}；但在風眼的另一側，{wind_text}。"
    ))
}

pub(super) fn render(
    source: &str,
    form: &Conditional,
    relations: &[Relation],
    sentence: Span,
) -> Option<String> {
    let condition = words_at(source, form.antecedent)?;
    let consequent = words_at(source, form.consequence)?;
    assign_recording_tasks(&condition, &consequent, form, relations, sentence)
        .or_else(|| weather_contrast(&condition, &consequent, form, relations, sentence))
}
