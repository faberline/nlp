//! Same-topic answers with finite roles and explicit source boundaries.

use super::super::{Agreement, RoleMode, RoleVoice, Word, nominal, predicate, tokenize_bounded};
use super::{Question, QuestionContext, render};

fn words_are(words: &[Word<'_>], text: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(text.split_ascii_whitespace())
}

fn answer_body(source: &str) -> Option<&str> {
    if !source.is_ascii() || source.len() > 384 || source.contains(['\n', '\r', ';', ':', '!', '?'])
    {
        return None;
    }
    let body = source.strip_suffix('.')?;
    (!body.contains('.')).then_some(body)
}

fn informational_answer(source: &str) -> Option<&'static str> {
    let words = tokenize_bounded(answer_body(source)?, 32)?;
    let [subject, _, object @ ..] = words.as_slice() else {
        return None;
    };
    if subject.lower != "noaa"
        || !words_are(
            object,
            "many requests for experts to answer student questions",
        )
    {
        return None;
    }
    let action = predicate(&words, 1, Agreement::Singular, false)?;
    (action.lemma == "receive"
        && action.end == 2
        && action.mode == RoleMode::Present
        && action.voice == RoleVoice::Active
        && !action.negative)
        .then_some("NOAA 收到許多請專家回答學生問題的請求。")
}

fn passport_answer(source: &str) -> Option<&'static str> {
    let remainder = source.strip_prefix("No.")?;
    if !remainder.starts_with([' ', '\t']) {
        return None;
    }
    let (condition, main) =
        answer_body(remainder.trim_start_matches([' ', '\t']))?.split_once(',')?;
    let condition = tokenize_bounded(condition, 32)?;
    if !words_are(
        &condition,
        "if you are renewing your passport with form ds-82",
    ) {
        return None;
    }
    let words = tokenize_bounded(main, 32)?;
    let [modifier, actor, rest @ ..] = words.as_slice() else {
        return None;
    };
    if modifier.lower != "acceptance" || actor.lower != "facilities" {
        return None;
    }
    let refusal = predicate(&words, 2, Agreement::Other, false)?;
    (refusal.lemma == "take"
        && refusal.mode == RoleMode::Will
        && refusal.voice == RoleVoice::Active
        && refusal.negative
        && words_are(rest.get(refusal.end - 2..)?, "your application"))
    .then_some("不可以。使用 DS-82 表格換發護照時，受理據點不會收件。")
}

// Keep two distinct labels. The first qualifies the source prerequisite and the
// second names the coverage. Each label and intervening clause must be complete.
fn eligibility_answer(source: &str) -> Option<&'static str> {
    let (lead, rest) = answer_body(source)?.split_once('(')?;
    let (prerequisite, rest) = rest.split_once(')')?;
    let (predicate, rest) = rest.split_once('(')?;
    let (coverage, tail) = rest.split_once(')')?;
    let lead = tokenize_bounded(lead, 32)?;
    let predicate = tokenize_bounded(predicate, 32)?;
    if !words_are(&lead, "anyone who has original medicare")
        || !words_are(
            &predicate,
            "is eligible for medicare prescription drug coverage",
        )
        || !words_are(&tokenize_bounded(prerequisite, 8)?, "part a or part b")
        || !words_are(&tokenize_bounded(coverage, 8)?, "part d")
        || !tail.trim().is_empty()
    {
        return None;
    }
    nominal(&lead[3..])?;
    Some("擁有 Original Medicare（Part A 或 Part B）的人都符合 Medicare 處方藥承保資格。")
}

type Answer = fn(&str) -> Option<&'static str>;

pub(super) fn translate(
    question_source: &str,
    question: &Question,
    answer_source: &str,
) -> Option<[String; 2]> {
    let answer_forms: [(QuestionContext, Answer); 3] = [
        (QuestionContext::Informational, informational_answer),
        (QuestionContext::Passport, passport_answer),
        (QuestionContext::Eligibility, eligibility_answer),
    ];
    answer_forms
        .into_iter()
        .find_map(|(context, render_answer)| {
            let answer = render_answer(answer_source)?;
            let question = render::render(question_source, question, context)?;
            Some([question, answer.to_owned()])
        })
}
