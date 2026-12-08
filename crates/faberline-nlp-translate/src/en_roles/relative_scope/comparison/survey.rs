//! Retain the reported survey omission and the limit on its possible effect.

use super::super::super::{Word, takes_participle, tokenize_bounded};
use super::super::words_are;

fn missed_notices(words: &[Word<'_>]) -> Option<String> {
    let [
        place @ ..,
        comma,
        article,
        service,
        role,
        had,
        omission,
        to,
        send,
        out,
        kind,
        object,
    ] = words
    else {
        return None;
    };
    if !words_are(place, "in both surveys")
        || comma.lower != ","
        || article.lower != "the"
        || service.lower != "mailgram"
        || role.lower != "contractor"
        || had.lower != "had"
        || !takes_participle(omission, "neglect")
        || to.lower != "to"
        || send.lower != "send"
        || out.lower != "out"
        || kind.lower != "follow-up"
        || object.lower != "notices"
    {
        return None;
    }

    let location = "在這兩項調查中";
    let actor = "電報承包商";
    let notices = "後續通知";
    Some(format!("{location}，{actor}疏未寄出{notices}。"))
}

fn affected_views(matrix: &str) -> bool {
    let tokens: Vec<_> = matrix.split_ascii_whitespace().collect();
    let [
        trigger,
        could,
        have,
        resulted,
        in_word,
        effect,
        of,
        article,
        authors,
        object,
    ] = tokens.as_slice()
    else {
        return false;
    };
    trigger.eq_ignore_ascii_case("this")
        && could.eq_ignore_ascii_case("could")
        && have.eq_ignore_ascii_case("have")
        && resulted.eq_ignore_ascii_case("resulted")
        && in_word.eq_ignore_ascii_case("in")
        && effect.eq_ignore_ascii_case("misrepresentation")
        && of.eq_ignore_ascii_case("of")
        && article.eq_ignore_ascii_case("the")
        && authors
            .strip_suffix(['\x27', '’'])
            .is_some_and(|noun| noun.eq_ignore_ascii_case("respondents"))
        && object.eq_ignore_ascii_case("views")
}

fn possible_effect(source: &str) -> Option<String> {
    let (matrix, qualifier) = source.split_once(',')?;
    if !affected_views(matrix) {
        return None;
    }
    let words = tokenize_bounded(qualifier, 48)?;
    if !words_are(words.get(..2)?, "insofar as") {
        return None;
    }
    let comparison = super::cohort_comparison(&words[2..])?;
    Some(format!(
        "這可能使受訪者的意見失真，影響程度取決於{}。",
        comparison.degree_clause()?
    ))
}

pub(super) fn translate(source: &str) -> Option<String> {
    let lead = source.split_ascii_whitespace().next()?;
    if lead.eq_ignore_ascii_case("this") {
        return possible_effect(source);
    }
    if lead.eq_ignore_ascii_case("in") {
        let words = tokenize_bounded(source, 48)?;
        return missed_notices(&words);
    }
    None
}
