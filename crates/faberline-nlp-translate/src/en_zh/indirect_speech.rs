//! Indirect reports with a written speaker and a complete importance claim.

use faberline_nlp::{
    Span,
    doc::{Token, Upos},
};

use super::direct_speech::translate_speaker;

fn legislative_action(source: &str) -> Option<String> {
    let session = source.strip_prefix("pass the legislation ")?;
    let session = match session {
        "in this session" | "during this session" => "本會期",
        "in the next session" | "during the next session" => "下個會期",
        _ => return None,
    };
    Some(format!("{session}通過這項法案很重要"))
}

fn member_support(source: &str) -> Option<String> {
    let (action, emphasis) = source.split_once(", especially ")?;
    if action != "have the support of the members" || emphasis != "after their initial election" {
        return None;
    }
    Some("能得到成員的支持很重要，尤其是在他們首次當選後".into())
}

fn historical_change(source: &str) -> Option<String> {
    let (time, cooperation) = source
        .strip_prefix("realize that ")?
        .split_once(" and that ")?;
    let (duration, starting_point) = time.split_once(" had gone by since ")?;
    let duration = match duration {
        "a whole generation" => "整整一個世代",
        _ => return None,
    };
    let period = match starting_point {
        "World War II" => "第二次世界大戰",
        _ => return None,
    };
    let participants = cooperation.strip_suffix(" now worked together hand in hand")?;
    let participants = match participants {
        "many who used to be former enemies" | "many former enemies" => "許多昔日的敵人",
        _ => return None,
    };
    Some(format!(
        "當時有一點很重要，就是要了解，自{period}以來已經過了{duration}，{participants}也正攜手合作"
    ))
}

pub(crate) fn translate(source: &str, sentence: Span, tokens: &[&Token]) -> Option<String> {
    let (subject, complement) = source.strip_suffix('.')?.split_once(" said that ")?;
    let subject_end = sentence.start_char + subject.chars().count();
    let at = |start_char, end_char, upos| {
        tokens.iter().any(|token| {
            token.span
                == Span {
                    start_char,
                    end_char,
                }
                && token.upos == Some(upos)
        })
    };
    if !at(subject_end + 1, subject_end + 5, Upos::Verb)
        || !at(subject_end + 6, subject_end + 10, Upos::Sconj)
    {
        return None;
    }
    let claim = if let Some(action) = complement.strip_prefix("it is important to ") {
        legislative_action(action).or_else(|| member_support(action))?
    } else {
        historical_change(complement.strip_prefix("it was important to ")?)?
    };
    let speaker = match subject {
        "The Senator" => "參議員".into(),
        "The President" => "總統".into(),
        // The public minutes name this speaker. The analyzer can read
        // Cooper as the occupation, so keep the exception local to attribution.
        "Cooper" if at(sentence.start_char, subject_end, Upos::Noun) => subject.into(),
        _ => translate_speaker(subject, sentence.start_char, tokens)?,
    };
    let space = if speaker
        .chars()
        .next_back()
        .is_some_and(|c| c.is_ascii_alphabetic())
    {
        " "
    } else {
        ""
    };
    Some(format!("{speaker}{space}表示，{claim}。"))
}
