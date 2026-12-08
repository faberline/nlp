//! Written English questions with source spans for inversion and open roles.

mod exchange;
mod indirect;
mod render;

use faberline_nlp::{Span, doc::Upos};

use super::{
    Agreement, RoleMode, Word, determiner, envelope, nominal, tokenize_bounded, verb_lemma,
};
use crate::lock::SpanLockTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuestionKind {
    Definition,
    Object,
    Subject,
    Polar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuestionAdjunctKind {
    Context,
    Purpose,
    Accompaniment,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuestionAdjunct {
    pub kind: QuestionAdjunctKind,
    pub span: Span,
}

/// The two written alternatives share a following noun head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuestionChoice {
    pub left: Span,
    pub right: Span,
    pub head: Span,
    pub connector: Span,
}

/// Spans identify written components and use Unicode scalar offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    pub kind: QuestionKind,
    pub interrogative: Option<Span>,
    pub auxiliary: Span,
    pub subject: Option<Span>,
    pub action: Option<Span>,
    pub lemma: Option<String>,
    pub mode: RoleMode,
    pub negative: bool,
    pub theme: Option<Span>,
    pub adjuncts: Vec<QuestionAdjunct>,
    pub choice: Option<QuestionChoice>,
    pub punctuation: Span,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuestionContext {
    Independent,
    Passport,
    Eligibility,
    Informational,
}

/// Resolves one complete question, keeping its auxiliary separate from its verb.
pub fn analyze_english_question(source: &str) -> Option<Question> {
    let text = source.trim_end();
    let body = text.strip_suffix('?')?;
    if body.ends_with('.') {
        return None;
    }
    let mut words = tokenize_bounded(body, 64)?;
    for word in &mut words {
        // Local support for the compound preserves the shared document lexicon.
        if word.lower == "thunderstorm" && word.lex.upos_mask == 0 {
            word.lex.decided_upos = Some(Upos::Noun);
        }
    }
    let start = body.chars().count();
    let punctuation = Span {
        start_char: start,
        end_char: start + 1,
    };

    match words.as_slice() {
        [what, be, theme @ ..]
            if what.lower == "what"
                && matches!(be.lower.as_str(), "is" | "are" | "was" | "were") =>
        {
            definition(what, be, theme, punctuation)
        }
        [who, aux, tail @ ..] if who.lower == "who" => finite_question(
            QuestionKind::Subject,
            Some(who.span),
            aux,
            None,
            tail,
            punctuation,
        ),
        [what, aux, tail @ ..] if what.lower == "what" => inverted(
            QuestionKind::Object,
            Some(what.span),
            aux,
            tail,
            punctuation,
        ),
        [aux, tail @ ..] => inverted(QuestionKind::Polar, None, aux, tail, punctuation),
        [] => None,
    }
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    analyze_english_question(source)
        .and_then(|question| render::render(source, &question, QuestionContext::Independent))
        .or_else(|| indirect::translate(source))
}

pub(crate) fn translate_exchange(question: &str, answer: &str) -> Option<[String; 2]> {
    exchange::translate(question, &analyze_english_question(question)?, answer)
}

fn definition(
    marker: &Word<'_>,
    be: &Word<'_>,
    words: &[Word<'_>],
    punctuation: Span,
) -> Option<Question> {
    let choice = if words.iter().any(|word| word.lower == "or") {
        if !matches!(be.lower.as_str(), "is" | "was") {
            return None;
        }
        Some(shared_choice(words)?)
    } else {
        let subject = nominal(words)?;
        if (matches!(be.lower.as_str(), "is" | "was") && subject.agreement == Agreement::Other)
            || (matches!(be.lower.as_str(), "are" | "were")
                && subject.agreement == Agreement::Singular)
        {
            return None;
        }
        None
    };
    let theme = envelope(words);
    Some(Question {
        kind: QuestionKind::Definition,
        interrogative: Some(marker.span),
        auxiliary: be.span,
        subject: Some(theme),
        action: None,
        lemma: None,
        mode: if matches!(be.lower.as_str(), "was" | "were") {
            RoleMode::Past
        } else {
            RoleMode::Present
        },
        negative: false,
        theme: Some(theme),
        adjuncts: Vec::new(),
        choice,
        punctuation,
    })
}

fn shared_choice(words: &[Word<'_>]) -> Option<QuestionChoice> {
    let (head, descriptors) = words.split_last()?;
    // These category heads can be shared by distinct descriptive noun groups.
    if !head.noun()
        || !matches!(
            head.lower.as_str(),
            "watch" | "warning" | "advisory" | "notice" | "permit"
        )
    {
        return None;
    }
    let mut joins = descriptors
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "or");
    let (index, connector) = joins.next()?;
    if joins.next().is_some() {
        return None;
    }
    let left = &descriptors[..index];
    let start = usize::from(left.first().is_some_and(|word| determiner(&word.lower)));
    let left = &left[start..];
    let right = &descriptors[index + 1..];
    if right.first().is_some_and(|word| determiner(&word.lower)) {
        return None;
    }
    nominal(left)?;
    nominal(right)?;
    Some(QuestionChoice {
        left: envelope(left),
        right: envelope(right),
        head: head.span,
        connector: connector.span,
    })
}

fn inverted(
    kind: QuestionKind,
    marker: Option<Span>,
    aux: &Word<'_>,
    tail: &[Word<'_>],
    punctuation: Span,
) -> Option<Question> {
    auxiliary_mode(&aux.lower)?;
    let mut candidates = (1..tail.len()).filter_map(|at| {
        let (subject, predicate) = tail.split_at(at);
    if matches!(subject, [word] if matches!(word.lower.as_str(), "me" | "him" | "her" | "us" | "them")) {
            return None;
        }
        let proved = nominal(subject)?;
        if (aux.lower == "does" && proved.agreement == Agreement::Other)
            || (aux.lower == "do" && proved.agreement == Agreement::Singular)
        {
            return None;
        }
        finite_question(kind, marker, aux, Some(envelope(subject)), predicate, punctuation)
    });
    let question = candidates.next()?;
    candidates.next().is_none().then_some(question)
}

fn auxiliary_mode(word: &str) -> Option<RoleMode> {
    match word {
        "can" | "could" => Some(RoleMode::Can),
        "may" | "might" => Some(RoleMode::May),
        "will" => Some(RoleMode::Will),
        "should" => Some(RoleMode::Should),
        "must" => Some(RoleMode::Must),
        "do" | "does" => Some(RoleMode::Present),
        "did" => Some(RoleMode::Past),
        _ => None,
    }
}

fn finite_question(
    kind: QuestionKind,
    marker: Option<Span>,
    aux: &Word<'_>,
    subject: Option<Span>,
    predicate: &[Word<'_>],
    punctuation: Span,
) -> Option<Question> {
    let mode = auxiliary_mode(&aux.lower)?;
    let negative = predicate.first().is_some_and(|word| word.lower == "not");
    let (action, tail) = predicate[usize::from(negative)..].split_first()?;
    let lemma = verb_lemma(&action.lower)?;
    let (theme, adjuncts) = arguments(tail, kind, lemma)?;
    Some(Question {
        kind,
        interrogative: marker,
        auxiliary: aux.span,
        subject,
        action: Some(action.span),
        lemma: Some(lemma.to_owned()),
        mode,
        negative,
        theme,
        adjuncts,
        choice: None,
        punctuation,
    })
}

fn arguments(
    words: &[Word<'_>],
    kind: QuestionKind,
    lemma: &str,
) -> Option<(Option<Span>, Vec<QuestionAdjunct>)> {
    let split = words
        .iter()
        .position(|word| {
            matches!(word.lower.as_str(), "at" | "in" | "with" | "for" | "from")
                || (lemma == "drive" && matches!(word.lower.as_str(), "on" | "onto"))
        })
        .unwrap_or(words.len());
    let (object, rest) = words.split_at(split);
    let theme = match (kind, object) {
        (QuestionKind::Object, []) => None,
        (QuestionKind::Object, _) | (QuestionKind::Subject, []) => return None,
        (QuestionKind::Polar, [])
            if matches!(
                lemma,
                "renew" | "apply" | "enter" | "leave" | "register" | "participate"
            ) =>
        {
            None
        }
        (_, object) if nominal(object).is_some() || part_label(object) => Some(envelope(object)),
        _ => return None,
    };
    let adjuncts = match rest {
        [] => Vec::new(),
        [preposition, noun @ ..] if nominal(noun).is_some() => {
            let kind = match preposition.lower.as_str() {
                "with" => QuestionAdjunctKind::Accompaniment,
                "for" => QuestionAdjunctKind::Purpose,
                _ => QuestionAdjunctKind::Context,
            };
            vec![QuestionAdjunct {
                kind,
                span: envelope(rest),
            }]
        }
        _ => return None,
    };
    Some((theme, adjuncts))
}

fn part_label(words: &[Word<'_>]) -> bool {
    matches!(words, [name @ .., part, label]
        if part.lower == "part"
        && matches!(label.original, "A" | "B" | "C" | "D")
        && nominal(name).is_some())
}
