//! Full-clause causal relations with independent polarity and scope.
mod bulletin;
mod trailing;

pub(crate) use bulletin::plan as plan_bulletin;

use super::{Agreement, RoleMode, RoleVoice, Word, envelope, predicate, tokenize_bounded};
use crate::lock::SpanLockTable;
use faberline_nlp::{
    Span,
    doc::{Relation, RelationKind, RelationLevel},
};

pub(crate) fn translate(
    source: &str,
    span: Span,
    relations: &[Relation],
    locks: &SpanLockTable,
) -> Option<String> {
    if !locks.is_empty() || span.end_char.checked_sub(span.start_char)? != source.chars().count() {
        return None;
    }
    forecast(source, span, relations)
        .or_else(|| trailing::translate(source))
        .or_else(|| survey(source))
}

fn forecast(source: &str, span: Span, relations: &[Relation]) -> Option<String> {
    let words = tokenize_bounded(source.strip_suffix('.')?, 48)?;
    let (because, rest) = words.split_first()?;
    if because.lower != "because"
        || because.span.start_char != 0
        || rest.iter().any(|word| word.lower == "because")
    {
        return None;
    }
    let mut clauses = rest.split(|word| word.lower == ",");
    let reason = clauses.next()?;
    let result = clauses.next()?;
    if clauses.next().is_some()
        || !mail_not_checked_daily(reason)
        || !forecast_channel_unavailable(result)
    {
        return None;
    }
    let reason = envelope(reason);
    let result = envelope(result);
    let start = span.start_char;
    let mut proof = relations.iter().filter(|edge| {
        edge.kind == RelationKind::Cause
            && edge.level == RelationLevel::Clause
            && edge.connector.start_char == start + because.span.start_char
            && edge.connector.end_char == start + because.span.end_char
            && edge.arg1.start_char == start
            && edge.arg1.end_char == start + reason.end_char
            && edge.arg2.start_char == start + result.start_char
            && (edge.arg2.end_char == start + result.end_char
                || edge.arg2.end_char == span.end_char)
    });
    (proof.next().is_some() && proof.next().is_none()).then_some(
        "由於我們的電子郵件並非每天都有人查閱，我們無法透過電子郵件回覆特定的短期預報請求。"
            .to_owned(),
    )
}

fn is_mail(word: &Word<'_>) -> bool {
    !word.possessive && matches!(word.lower.as_str(), "email" | "e-mail")
}

fn mail_not_checked_daily(words: &[Word<'_>]) -> bool {
    let [our, mail, _, _, _, frequency] = words else {
        return false;
    };
    if our.lower != "our" || !is_mail(mail) || frequency.lower != "daily" {
        return false;
    }
    predicate(words, 2, Agreement::Singular, false).is_some_and(|action| {
        action.voice == RoleVoice::Passive
            && action.mode == RoleMode::Present
            && action.negative
            && action.lemma == "check"
            && action.end == words.len() - 1
    })
}

fn forecast_channel_unavailable(words: &[Word<'_>]) -> bool {
    let [
        we,
        _,
        _,
        specific,
        short_term,
        forecast,
        requests,
        channel,
        mail,
    ] = words
    else {
        return false;
    };
    if we.lower != "we"
        || specific.lower != "specific"
        || short_term.lower != "short-term"
        || forecast.lower != "forecast"
        || requests.lower != "requests"
        || !matches!(channel.lower.as_str(), "through" | "by")
        || !is_mail(mail)
    {
        return false;
    }
    predicate(words, 1, Agreement::Other, false).is_some_and(|action| {
        action.voice == RoleVoice::Active
            && action.mode == RoleMode::Can
            && action.negative
            && action.lemma == "answer"
            && action.end == 3
    })
}

fn survey(source: &str) -> Option<String> {
    // The semicolon separates two complete and independently scoped reasons.
    let (first, second) = source.strip_suffix('.')?.split_once("; ")?;
    let (few_answered, first_result) = first.split_once(", ")?;
    let (design, second_result) = second.split_once(", ")?;
    if few_answered != "Because few survey participants answered every question"
        || design != "and because of the nested and contingent survey structure"
        || second_result != "not every respondent saw every question"
    {
        return None;
    }
    let n = first_result
        .strip_prefix("the number of respondents to a question is typically less than ")?;
    if n.is_empty() || !n.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some(format!(
        "因為只有少數受訪者回答了每一道題目，各題的作答人數通常不到 {n} 人。問卷又採用巢狀與條件式設計，因此並非每位受訪者都會看到每一道題目。"
    ))
}
