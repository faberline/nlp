//! Conditions about records scheduling with a relative on the second option.

use super::super::{
    Agreement, Word, basic_nominal, envelope, requirement::passive_relative, tokenize_bounded,
    verb_lemma,
};
use super::{Conditional, ConditionalPlacement, written_outcomes};
use faberline_nlp::{Span, doc::Relation};

fn scheduling_goal(words: &[Word<'_>]) -> Option<String> {
    let [article, _, be, to, identify, objects @ ..] = words else {
        return None;
    };
    if article.lower != "the"
        || !matches!(be.lower.as_str(), "is" | "was")
        || to.lower != "to"
        || identify.lower != "identify"
        || verb_lemma(&identify.lower).is_none()
    {
        return None;
    }
    let goal = match basic_nominal(&words[..2])?.head {
        "goal" => "目標",
        "task" => "工作",
        _ => return None,
    };
    let mut alternatives = objects.split(|word| word.lower == "or");
    let [unscheduled, records] = alternatives.next()? else {
        return None;
    };
    let [schedules, relative @ ..] = alternatives.next()? else {
        return None;
    };
    // An unscheduled records series and an existing schedule are distinct
    // objects of the work. Updating the latter leaves the first unrestricted.
    if alternatives.next().is_some()
        || unscheduled.lower != "unscheduled"
        || basic_nominal(std::slice::from_ref(records))?.head != "record"
        || records.lower != "records"
        || schedules.lower != "schedules"
        || !passive_relative(relative, Agreement::Other, "update")
    {
        return None;
    }
    Some(format!(
        "{goal}是找出尚未排定保存時程的紀錄，或需要更新的時程表"
    ))
}

fn scheduling_directive(words: &[Word<'_>]) -> Option<&'static str> {
    let [prepare, new, schedules] = words else {
        return None;
    };
    (prepare.lower == "prepare"
        && verb_lemma(&prepare.lower).is_some()
        && new.lower == "new"
        && schedules.lower == "schedules")
        .then_some("準備新的時程表")
}

pub(super) fn render(source: &str, relations: &[Relation], sentence: Span) -> Option<String> {
    if !source
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("if")
    {
        return None;
    }
    let end = source.strip_suffix('.')?.chars().count();
    if source.contains(['\t', '\n', '\r']) {
        return None;
    }
    let words = tokenize_bounded(source, 72)?;
    let first = words.first()?;
    if first.lower != "if" || first.span.start_char != 0 {
        return None;
    }
    let mut outcomes = written_outcomes(&words);
    let (divide, marker) = outcomes.next()?;
    if outcomes.next().is_some() {
        return None;
    }
    let antecedent = words.get(1..divide)?;
    let consequence = words.get(divide + 2..)?;
    let condition = scheduling_goal(antecedent)?;
    let directive = scheduling_directive(consequence)?;
    let antecedent = envelope(antecedent);
    let consequence = envelope(consequence);
    let form = Conditional {
        placement: ConditionalPlacement::Leading,
        marker: first.span,
        antecedent,
        consequence,
        boundary: Some(words[divide].span),
        outcome_marker: Some(marker),
        punctuation: Span {
            start_char: end,
            end_char: end + 1,
        },
    };
    form.document_edge_with_correlate(
        relations,
        sentence,
        &[form.consequence.end_char, form.punctuation.end_char],
        Some(marker),
    )
    .then(|| format!("如果{condition}，就要{directive}。"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faberline_nlp::doc::{RelationKind, RelationLevel};

    #[test]
    fn requires_a_unique_condition_with_the_written_correlate() {
        // NARA, Knowing Your Records, Follow-Up on Your Findings (public domain).
        let source = "If the goal was to identify unscheduled records or schedules that need to be updated, then prepare new schedules.";
        let span = |start_char: usize, end_char: usize| Span {
            start_char: start_char + 5,
            end_char: end_char + 5,
        };
        let sentence = span(0, 113);
        let mut edge = Relation {
            kind: RelationKind::Condition,
            level: RelationLevel::Clause,
            connector: span(0, 2),
            correlate: Some(span(86, 90)),
            arg1: span(0, 84),
            arg2: span(86, 113),
        };

        assert!(render(source, std::slice::from_ref(&edge), sentence).is_some());
        assert!(render(source, &[edge.clone(), edge.clone()], sentence).is_none());

        edge.correlate = Some(span(91, 98));
        assert!(render(source, std::slice::from_ref(&edge), sentence).is_none());
        edge.correlate = None;
        assert!(render(source, &[edge], sentence).is_none());
    }
}
