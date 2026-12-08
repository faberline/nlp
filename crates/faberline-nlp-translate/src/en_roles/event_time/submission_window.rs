//! Submission duties with an upper time limit measured from a named event.

use super::super::{RoleMode, RoleVoice, Word, basic_nominal, predicate, tokenize_bounded};
use super::{Unit, relative_bound::quantity, words_are};

#[derive(Clone, Copy)]
enum Submission {
    Records,
    Grant,
}

impl Submission {
    fn parts(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Records => ("承接職能的機關", "向 NARA 提交", "新的紀錄時程表"),
            Self::Grant => ("受補助者", "透過 ACM$ 提出", "最終付款請求"),
        }
    }

    fn matrix(self, words: &[Word<'_>]) -> bool {
        let Some(start) = words.iter().position(|word| word.lower == "must") else {
            return false;
        };
        let subject = &words[..start];
        let Some(noun) = basic_nominal(subject) else {
            return false;
        };
        let Some(action) = predicate(words, start, noun.agreement, false) else {
            return false;
        };
        if action.lemma != "submit"
            || action.mode != RoleMode::Must
            || action.voice != RoleVoice::Active
            || action.negative
        {
            return false;
        }
        let object = &words[action.end..];
        match self {
            Self::Records => {
                words_are(subject, "the gaining organization")
                    && words_are(object, "a new records schedule")
            }
            Self::Grant => {
                words_are(subject, "the recipient") && words_are(object, "final payment requests")
            }
        }
    }

    fn deadline(self, words: &[Word<'_>]) -> Option<String> {
        match (self, words) {
            (Self::Records, [within, amount, unit, of, event @ ..])
                if within.lower == "within"
                    && of.lower == "of"
                    && words_are(event, "the reorganization") =>
            {
                match quantity(amount, unit)? {
                    (1, Unit::Year) => Some("重組後一年內".to_owned()),
                    (amount, Unit::Year) => Some(format!("重組後 {amount} 年內")),
                    _ => None,
                }
            }
            (Self::Grant, [no, later, than, amount, calendar, unit, after, event @ ..])
                if no.lower == "no"
                    && later.lower == "later"
                    && than.lower == "than"
                    && calendar.lower == "calendar"
                    && after.lower == "after"
                    && words_are(event, "the end date of the award") =>
            {
                let (amount, Unit::Day) = quantity(amount, unit)? else {
                    return None;
                };
                Some(format!("補助案結束日期後 {amount} 個日曆日內"))
            }
            _ => None,
        }
    }
}

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (context, body) = match body.split_once(',') {
        Some((context, body)) if context.eq_ignore_ascii_case("in this case") => {
            ("在這種情況下，", body.trim_start())
        }
        Some(_) => return None,
        None => ("", body),
    };

    // Preserve the written identifiers as complete lexical spans. In
    // particular, ACM$ includes its final character as part of the channel.
    let (submission, action, bound) = if let Some((action, bound)) = body.split_once(" to NARA ") {
        (Submission::Records, action, bound)
    } else if let Some((action, bound)) = body.split_once(" through ACM$ ") {
        (Submission::Grant, action, bound)
    } else {
        return None;
    };
    if !submission.matrix(&tokenize_bounded(action, 36)?) {
        return None;
    }
    let deadline = submission.deadline(&tokenize_bounded(bound, 36)?)?;
    let (actor, channel, object) = submission.parts();
    Some(format!(
        "{context}{actor}必須在{deadline}{channel}{object}。"
    ))
}
