//! Source-side proof for comparative ability and an uncertain embedded question.

use super::super::{
    Agreement, RoleMode, RoleVoice, Span, Word, envelope, nominal, predicate, verb_lemma,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    ComparativeAbility {
        span: Span,
        subject: Span,
        predicate: Span,
        activity: Span,
        affected: Span,
        quality: Span,
    },
    UncertainQuestion {
        span: Span,
        subject: Span,
        predicate: Span,
        question: Span,
        category: Span,
        eventuality: Span,
        location: Span,
    },
}

pub(super) fn prove(words: &[Word<'_>]) -> Option<Reason> {
    let (marker, clause) = words.split_first()?;
    if marker.lower != "because" {
        return None;
    }
    comparison(marker, clause).or_else(|| uncertain_question(marker, clause))
}

fn comparison(marker: &Word<'_>, words: &[Word<'_>]) -> Option<Reason> {
    let mut options = words.windows(3).enumerate().filter(|(_, phrase)| {
        matches!(phrase[0].lower.as_str(), "are" | "were")
            && phrase[1].lower == "better"
            && phrase[2].lower == "at"
    });
    let (start, comparison) = options.next()?;
    if options.next().is_some() || !comparative_subject(&words[..start]) {
        return None;
    }
    let (activity, object) = words[start + 3..].split_first()?;
    if !activity.lower.ends_with("ing")
        || activity.lex.lemma.as_deref().and_then(verb_lemma).is_none()
    {
        return None;
    }
    let contrast_at = object.iter().position(|word| word.lower == "yet")?;
    let (before, after) = object.split_at(contrast_at);
    let [prior_adverb, first_quality] = before else {
        return None;
    };
    let [_, next_adverb, second_quality, noun @ ..] = after else {
        return None;
    };
    use super::super::Upos::{Adj, Adv};
    if !prior_adverb.is(Adv)
        || !first_quality.is(Adj)
        || !next_adverb.is(Adv)
        || !second_quality.is(Adj)
    {
        return None;
    }
    nominal(noun)?;
    let mut span = envelope(words);
    span.start_char = marker.span.start_char;
    Some(Reason::ComparativeAbility {
        span,
        subject: envelope(&words[..start]),
        predicate: envelope(comparison),
        activity: activity.span,
        affected: envelope(noun),
        quality: envelope(&object[..contrast_at + 3]),
    })
}

fn comparative_subject(words: &[Word<'_>]) -> bool {
    if let Some(subject) = nominal(words) {
        return subject.agreement != Agreement::Singular;
    }
    // Both modifiers can share the noun phrase that follows them.
    let [both, left, and, right, common @ ..] = words else {
        return false;
    };
    both.lower == "both"
        && and.lower == "and"
        && left.modifier()
        && (right.modifier() || right.lower == "photoelectric")
        && nominal(common).is_some_and(|noun| noun.agreement == Agreement::Other)
}

fn uncertain_question(marker: &Word<'_>, words: &[Word<'_>]) -> Option<Reason> {
    let question_at = words
        .windows(2)
        .position(|phrase| phrase[0].lower == "what" && phrase[1].lower == "type")?;
    let (matrix, question) = words.split_at(question_at);
    let [no, one, ..] = matrix else {
        return None;
    };
    if no.lower != "no" || one.lower != "one" {
        return None;
    }
    let verb = predicate(matrix, 2, Agreement::Singular, false)?;
    if verb.end != matrix.len()
        || verb.voice != RoleVoice::Active
        || verb.mode != RoleMode::Can
        || verb.negative
    {
        return None;
    }
    let [_, _, of, tail @ ..] = question else {
        return None;
    };
    if of.lower != "of" {
        return None;
    }
    let modal_at = tail.iter().position(|word| word.lower == "might")?;
    let (category, possibility) = tail.split_at(modal_at);
    nominal(category)?;
    let [_, action, in_word, location @ ..] = possibility else {
        return None;
    };
    if verb_lemma(&action.lower).is_none() || in_word.lower != "in" {
        return None;
    }
    let place = nominal(location)?;
    if !matches!(
        place.head,
        "home" | "house" | "room" | "building" | "place" | "site" | "location"
    ) {
        return None;
    }
    let mut span = envelope(words);
    span.start_char = marker.span.start_char;
    Some(Reason::UncertainQuestion {
        span,
        subject: envelope(&matrix[..2]),
        predicate: envelope(&matrix[2..]),
        question: envelope(question),
        category: envelope(category),
        eventuality: envelope(&possibility[..2]),
        location: envelope(location),
    })
}
