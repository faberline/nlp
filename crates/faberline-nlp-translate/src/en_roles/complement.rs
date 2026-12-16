//! Finite questions and noun-attached relatives within a verified matrix clause.

use super::{
    Agreement, Nominal, RoleAdjunct, RoleVoice, SemanticClass, Span, Upos, Word, active_tail,
    additions, envelope, inflected, nominal, passive_tail, predicate, verb_lemma,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddedMode {
    May,
    Can,
    Could,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddedVoice {
    Active,
    Passive,
    Property,
}

/// Roles of one marked finite clause, using original Unicode scalar offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedClause {
    pub span: Span,
    pub subject: Span,
    pub predicate: Span,
    pub action: Span,
    pub actor: Option<Span>,
    pub argument: Option<Span>,
    pub mode: EmbeddedMode,
    pub voice: EmbeddedVoice,
    pub negative: bool,
    pub lemma: String,
    pub adjuncts: Vec<RoleAdjunct>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FiniteComplement {
    /// The noun phrase modified by a relative clause. Questions have no noun host.
    pub head: Option<Span>,
    pub clauses: Vec<EmbeddedClause>,
}

pub(super) fn analyze(words: &[Word<'_>]) -> Option<FiniteComplement> {
    if words.first()?.lower == "how" {
        let separators = words
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0].lower == "and" && pair[1].lower == "how")
            .map(|(index, _)| index);
        let mut start = 0;
        let mut clauses = Vec::new();
        for end in separators.chain(std::iter::once(words.len())) {
            clauses.push(finite(&words[start..end], "how")?);
            start = end + 1;
        }
        return Some(FiniteComplement {
            head: None,
            clauses,
        });
    }

    let marker = words.iter().position(|word| word.lower == "where")?;
    let head = &words[..marker];
    nominal(head)?;
    if !head.last().is_some_and(place) {
        return None;
    }
    Some(FiniteComplement {
        head: Some(envelope(head)),
        clauses: vec![finite(&words[marker..], "where")?],
    })
}

fn place(word: &Word<'_>) -> bool {
    word.lex.sem_class == Some(SemanticClass::Location)
        || matches!(
            word.lex.lemma.as_deref().unwrap_or(&word.lower),
            "building"
                | "city"
                | "home"
                | "house"
                | "location"
                | "place"
                | "room"
                | "site"
                | "space"
        )
}

fn subject<'a>(words: &'a [Word<'_>]) -> Option<Nominal<'a>> {
    if let Some(roles) = nominal(words) {
        return Some(roles);
    }
    // Productive size prefixes can form technical nouns absent from the dictionary.
    if let [word] = words
        && ["nano", "micro", "macro"].iter().any(|prefix| {
            word.lower
                .strip_prefix(prefix)
                .is_some_and(|base| super::analyze_en_token(base).decided_upos == Some(Upos::Noun))
        })
    {
        return Some(Nominal {
            head: &word.lower,
            agreement: Agreement::Unknown,
            human_or_organization: false,
        });
    }
    let start = words
        .iter()
        .position(|word| matches!(word.lower.as_str(), "in" | "at"))?;
    let place_words = &words[start + 1..];
    nominal(place_words)?;
    if !place_words.last().is_some_and(place) {
        return None;
    }
    nominal(&words[..start])
}

fn finite(words: &[Word<'_>], marker: &str) -> Option<EmbeddedClause> {
    let (introducer, clause) = words.split_first()?;
    if introducer.lower != marker {
        return None;
    }
    let mut candidates = (1..clause.len()).filter_map(|start| finite_at(words, clause, start));
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn finite_at(marked: &[Word<'_>], words: &[Word<'_>], start: usize) -> Option<EmbeddedClause> {
    let mode = match words[start].lower.as_str() {
        "may" => EmbeddedMode::May,
        "can" | "cannot" => EmbeddedMode::Can,
        "could" => EmbeddedMode::Could,
        _ => return None,
    };
    let subject = subject(&words[..start])?;
    let subject_span = envelope(&words[..start]);
    if let Some(verb) = predicate(words, start, subject.agreement, true) {
        let tail = &words[verb.end..];
        let action = &words[verb.end - 1];
        let predicate_span = envelope(&words[start..verb.end]);
        let (voice, actor, argument, adjuncts) = match verb.voice {
            RoleVoice::Passive => {
                let pass = passive_tail(tail)?;
                if pass.actor.is_none() && pass.adjuncts.is_empty() && action.is(Upos::Adj) {
                    return None;
                }
                (
                    EmbeddedVoice::Passive,
                    pass.actor,
                    Some(subject_span),
                    pass.adjuncts,
                )
            }
            RoleVoice::Active => {
                let (argument, adjuncts) = if let Some((range, adjuncts)) = active_tail(tail) {
                    (Some(envelope(&tail[range])), adjuncts)
                } else if matches!(verb.lemma.as_str(), "live" | "reside" | "stay") {
                    (None, additions(tail)?)
                } else {
                    return None;
                };
                (
                    EmbeddedVoice::Active,
                    subject.human_or_organization.then_some(subject_span),
                    argument,
                    adjuncts,
                )
            }
        };
        return Some(EmbeddedClause {
            span: envelope(marked),
            subject: subject_span,
            predicate: predicate_span,
            action: action.span,
            actor,
            argument,
            mode,
            voice,
            negative: verb.negative,
            lemma: verb.lemma,
            adjuncts,
        });
    }

    let (negative, copula) = match &words[start + 1..] {
        [word, rest @ ..] if word.lower == "not" && words[start].lower != "cannot" => (true, rest),
        rest => (words[start].lower == "cannot", rest),
    };
    let [be, property] = copula else { return None };
    if be.lower != "be"
        || !property.is(Upos::Adj)
        || property.possessive
        || inflected(property, true).is_some()
        || verb_lemma(&property.lower).is_some()
    {
        return None;
    }
    Some(EmbeddedClause {
        span: envelope(marked),
        subject: subject_span,
        predicate: envelope(&words[start..]),
        action: property.span,
        actor: None,
        argument: Some(property.span),
        mode,
        voice: EmbeddedVoice::Property,
        negative,
        lemma: property.lower.clone(),
        adjuncts: Vec::new(),
    })
}
