use super::{Span, Word, envelope, nominal};

pub(super) struct Action {
    pub lemma: String,
    pub argument: Span,
    pub preposition: Option<Span>,
}

pub(super) struct RelativePlace {
    pub matrix_subject: Span,
    pub place: Span,
    pub area: Option<Span>,
    pub exclusive: bool,
    pub subject: Span,
    pub actions: Vec<Action>,
    pub exception: Option<Span>,
}

fn action(words: &[Word<'_>]) -> Option<Action> {
    let (verb, tail) = words.split_first()?;
    let (argument, preposition) = match verb.lower.as_str() {
        "view" | "get" => (tail, None),
        "talk" | "go" => {
            let (prep, argument) = tail.split_first()?;
            if prep.lower != "to" {
                return None;
            }
            (argument, Some(prep.span))
        }
        _ => return None,
    };
    nominal(argument)?;
    Some(Action {
        lemma: verb.lower.clone(),
        argument: envelope(argument),
        preposition,
    })
}

fn coordinated_actions(words: &[Word<'_>]) -> Option<Vec<Action>> {
    let Some(and) = words.iter().position(|word| word.lower == "and") else {
        return Some(vec![action(words)?]);
    };
    let (listed, last) = words.split_at(and);
    let (prefix_end, prefix) = listed.split_last()?;
    let serial_comma = prefix_end.lower == ",";
    let listed = if serial_comma { prefix } else { listed };
    let mut actions = listed
        .split(|word| word.lower == ",")
        .map(action)
        .collect::<Option<Vec<_>>>()?;
    if actions.len() > 2 || (serial_comma && actions.len() != 2) {
        return None;
    }
    actions.push(action(&last[1..])?);
    Some(actions)
}

pub(super) fn parse(words: &[Word<'_>]) -> Option<RelativePlace> {
    let copula = words.iter().position(|w| w.lower == "is")?;
    let marker = words.iter().position(|w| w.lower == "where")?;
    if copula == 0 || marker <= copula + 1 {
        return None;
    }
    let matrix = &words[..copula];
    if !(matrix.len() == 1 && matrix[0].lower == "this") {
        nominal(matrix)?;
    }
    let location = &words[copula + 1..marker];
    let (exclusive, location) = match location {
        [article, only, rest @ ..] if article.lower == "the" && only.lower == "only" => {
            (true, rest)
        }
        _ => (false, location),
    };
    let area_at = location.iter().position(|w| w.lower == "in");
    let (place_words, area) = if let Some(i) = area_at {
        let area = &location[i + 1..];
        nominal(area)?;
        (&location[..i], Some(envelope(&location[i..])))
    } else {
        (location, None)
    };
    nominal(place_words)?;
    let tail = &words[marker + 1..];
    let can = tail.iter().position(|w| w.lower == "can")?;
    let subject = &tail[..can];
    nominal(subject)?;
    let body = &tail[can + 1..];
    let except = body.iter().position(|w| w.lower == "other");
    let (body, exception) = if let Some(i) = except {
        let e = &body[i..];
        if !exclusive || e.len() < 4 || e[1].lower != "than" || e[2].lower != "on" {
            return None;
        }
        nominal(&e[3..])?;
        (&body[..i], Some(envelope(e)))
    } else {
        (body, None)
    };
    let actions = coordinated_actions(body)?;
    Some(RelativePlace {
        matrix_subject: envelope(matrix),
        place: envelope(place_words),
        area,
        exclusive,
        subject: envelope(subject),
        actions,
        exception,
    })
}
