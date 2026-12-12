//! Repeated finite relatives that all refer to the same medical location.

use super::super::{Agreement, RoleMode, RoleVoice, Word, predicate};

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let (matrix, clauses) = parallel_where(words)?;
    let location = medical_location(matrix)?;
    let provider = provider_visit(clauses[0])?;
    let appointment = advance_appointment(clauses[1])?;
    let records = records_on_file(clauses[2])?;

    Some(format!(
        "{location}，是一個{provider}、{appointment}，而且{records}的地方。"
    ))
}

/// Require each comma-delimited relative to have its own marker. The final
/// conjunction joins relatives on this host, rather than choices inside one.
fn parallel_where<'a, 's>(words: &'a [Word<'s>]) -> Option<(&'a [Word<'s>], [&'a [Word<'s>]; 3])> {
    let first = words.iter().position(|word| word.lower == "where")?;
    let (matrix, relatives) = words.split_at(first);
    let mut relatives = relatives.split(|word| word.lower == ",");
    let (first, second, last) = (relatives.next()?, relatives.next()?, relatives.next()?);
    if relatives.next().is_some() {
        return None;
    }
    let [and, last @ ..] = last else {
        return None;
    };
    if and.lower != "and" {
        return None;
    }
    let strip_marker = |segment: &'a [Word<'s>]| {
        let (marker, clause) = segment.split_first()?;
        (marker.lower == "where" && !clause.iter().any(|word| word.lower == "where"))
            .then_some(clause)
    };
    Some((
        matrix,
        [
            strip_marker(first)?,
            strip_marker(second)?,
            strip_marker(last)?,
        ],
    ))
}

fn medical_location(words: &[Word<'_>]) -> Option<String> {
    let tokens = lower(words);
    let ["a", left @ .., "is", "a", "place"] = tokens.as_slice() else {
        return None;
    };
    let join = left.iter().position(|token| *token == "or")?;
    let office = match &left[..join] {
        ["doctor's", "office"] => "醫師診所",
        _ => return None,
    };
    let center = match &left[join + 1..] {
        ["health", "center" | "centre"] => "健康中心",
        _ => return None,
    };
    Some(format!("{office}或{center}"))
}

fn provider_visit(words: &[Word<'_>]) -> Option<&'static str> {
    if words.first()?.lower != "you" {
        return None;
    }
    let tail = lower(positive_present(words, 1, "see")?);
    let [providers @ .., "every", "visit"] = tail.as_slice() else {
        return None;
    };
    let join = providers.iter().position(|token| *token == "or")?;
    if providers[..join] != ["the", "same", "doctor"]
        || !matches!(
            &providers[join + 1..],
            ["same", "group", "of", "doctors"] | ["the", "same", "group", "of", "doctors"]
        )
    {
        return None;
    }
    Some("你每次看診都會見到同一位醫師或同一組醫師")
}

fn advance_appointment(words: &[Word<'_>]) -> Option<&'static str> {
    let [you, frequency, ..] = words else {
        return None;
    };
    if you.lower != "you" || frequency.lower != "usually" {
        return None;
    }
    let tail = lower(positive_present(words, 2, "need")?);
    (tail == ["to", "make", "an", "appointment", "ahead", "of", "time"]).then_some("通常要事先預約")
}

fn records_on_file(words: &[Word<'_>]) -> Option<&'static str> {
    // On file is a state of the records. No actor is stated.
    (lower(words) == ["your", "medical", "records", "are", "on", "file"])
        .then_some("會留存你的病歷")
}

fn positive_present<'a, 's>(
    words: &'a [Word<'s>],
    start: usize,
    lemma: &str,
) -> Option<&'a [Word<'s>]> {
    let verb = predicate(words, start, Agreement::Other, false)?;
    (verb.lemma == lemma
        && verb.mode == RoleMode::Present
        && verb.voice == RoleVoice::Active
        && !verb.negative)
        .then_some(&words[verb.end..])
}

fn lower<'a>(words: &'a [Word<'_>]) -> Vec<&'a str> {
    words.iter().map(|word| word.lower.as_str()).collect()
}
