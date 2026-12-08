//! Negate the requirement while preserving the action to which it applies.

use super::super::{Word, basic_nominal, takes_participle, tokenize_bounded};
use super::words_are;

fn waived_requirement(subject: &[Word<'_>]) -> Option<&'static str> {
    match basic_nominal(subject)?.head {
        "plan" if words_are(subject, "a trip plan") => Some("不必準備行程計畫"),
        "pass" if words_are(subject, "a pass") => Some("不需要通行證"),
        _ => None,
    }
}

fn visit_purpose(words: &[Word<'_>]) -> Option<&'static str> {
    let [to, visit, destination @ ..] = words else {
        return None;
    };
    if to.lower != "to" || visit.lower != "visit" {
        return None;
    }
    match basic_nominal(destination)?.head {
        "park" if words_are(destination, "a national park") => Some("造訪國家公園"),
        "refuge" if words_are(destination, "swan river national wildlife refuge") => {
            Some("前往天鵝河國家野生動物保護區")
        }
        _ => None,
    }
}

pub(super) fn translate(source: &str) -> Option<String> {
    let sentence = source.strip_suffix('.')?;
    if !sentence
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("a")
    {
        return None;
    }
    let words = tokenize_bounded(sentence, 32)?;
    let mut boundaries = words.windows(3).enumerate().filter(|(_, part)| {
        part[0].lower == "is" && part[1].lower == "not" && takes_participle(&part[2], "require")
    });
    let (boundary, _) = boundaries.next()?;
    if boundaries.next().is_some() {
        return None;
    }
    let requirement = waived_requirement(&words[..boundary])?;
    let purpose = visit_purpose(&words[boundary + 3..])?;
    Some(format!("{purpose}{requirement}。"))
}
