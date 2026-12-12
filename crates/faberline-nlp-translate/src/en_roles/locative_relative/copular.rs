//! Source proof for a place identified by a copula and a finite where-relative.

use super::super::{
    Agreement, RoleAdjunct, RoleMode, RoleVoice, SemanticClass, Span, Word, active_tail, additions,
    envelope, nominal, passive_tail, predicate,
};
use super::condition::{self, PlaceCondition};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelativeAction {
    pub subject: Span,
    pub predicate: Span,
    pub action: Span,
    pub lemma: String,
    pub mode: RoleMode,
    pub voice: RoleVoice,
    pub negative: bool,
    pub object: Option<Span>,
    pub agent: Option<Span>,
    pub adjuncts: Vec<RoleAdjunct>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExcludedLocations {
    pub span: Span,
    pub members: Vec<Span>,
    pub join: Option<Span>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopularRelative {
    pub matrix_subject: Span,
    pub copula: Span,
    pub location: Span,
    pub area: Option<Span>,
    pub marker: Span,
    pub subject: Span,
    pub actions: Vec<RelativeAction>,
    pub join: Option<Span>,
    pub exclusion: Option<ExcludedLocations>,
    pub condition: Option<PlaceCondition>,
}

pub(in crate::en_roles) struct LocationRelative {
    pub location: Span,
    pub area: Option<Span>,
    pub marker: Span,
    pub subject: Span,
    pub actions: Vec<RelativeAction>,
    pub join: Option<Span>,
    pub exclusion: Option<ExcludedLocations>,
    pub condition: Option<PlaceCondition>,
}

pub(super) fn prove(words: &[Word<'_>]) -> Option<CopularRelative> {
    let where_at = unique(words, |word| word.lower == "where")?;
    let matrix = &words[..where_at];
    let copula_at = unique(matrix, |word| {
        matches!(word.lower.as_str(), "is" | "are" | "was" | "were")
    })?;
    let matrix_subject = &matrix[..copula_at];
    let agreement = if matches!(matrix_subject, [word] if matches!(word.lower.as_str(), "this" | "it"))
    {
        Agreement::Singular
    } else {
        nominal(matrix_subject)?.agreement
    };
    let copula = &matrix[copula_at];
    let singular = matches!(copula.lower.as_str(), "is" | "was");
    if singular && agreement == Agreement::Other || !singular && agreement == Agreement::Singular {
        return None;
    }
    let relative = prove_location_phrase(&words[copula_at + 1..])?;
    Some(CopularRelative {
        matrix_subject: envelope(matrix_subject),
        copula: copula.span,
        location: relative.location,
        area: relative.area,
        marker: relative.marker,
        subject: relative.subject,
        actions: relative.actions,
        join: relative.join,
        exclusion: relative.exclusion,
        condition: relative.condition,
    })
}

pub(in crate::en_roles) fn prove_location_phrase(words: &[Word<'_>]) -> Option<LocationRelative> {
    let where_at = unique(words, |word| word.lower == "where")?;
    let (host, relative) = words.split_at(where_at);
    let (location, area) = match host.iter().position(|word| word.lower == "in") {
        None => (location(host)?, None),
        Some(index) => {
            nominal(&host[index + 1..])?;
            (location(&host[..index])?, Some(envelope(&host[index..])))
        }
    };
    let (marker, relative) = relative.split_first()?;
    let (relative, condition) = match relative.iter().position(|word| word.lower == "if") {
        None => (relative, None),
        Some(index) => (
            &relative[..index],
            Some(condition::prove(&relative[index..])?),
        ),
    };
    let exclusion_at = relative
        .windows(2)
        .position(|pair| pair[0].lower == "other" && pair[1].lower == "than");
    let (relative, exclusion) = match exclusion_at {
        Some(index) => (
            &relative[..index],
            Some(excluded_locations(&relative[index..])?),
        ),
        None => (relative, None),
    };
    let mut clauses = (1..relative.len()).filter_map(|boundary| {
        let subject = &relative[..boundary];
        let agreement = nominal(subject)?.agreement;
        let span = envelope(subject);
        let (actions, join) = actions(&relative[boundary..], span, agreement)?;
        Some((span, actions, join))
    });
    let (subject, actions, join) = clauses.next()?;
    if clauses.next().is_some() {
        return None;
    }
    Some(LocationRelative {
        location,
        area,
        marker: marker.span,
        subject,
        actions,
        join,
        exclusion,
        condition,
    })
}

fn unique(words: &[Word<'_>], matcher: impl Fn(&Word<'_>) -> bool) -> Option<usize> {
    let mut found = words
        .iter()
        .enumerate()
        .filter(|(_, word)| matcher(word))
        .map(|(index, _)| index);
    let index = found.next()?;
    found.next().is_none().then_some(index)
}

fn location(words: &[Word<'_>]) -> Option<Span> {
    let noun = nominal(words)?;
    let last = words.last()?;
    (last.lex.sem_class == Some(SemanticClass::Location)
        || matches!(
            noun.head,
            "place"
                | "location"
                | "site"
                | "room"
                | "building"
                | "area"
                | "point"
                | "house"
                | "apartment"
                | "home"
        ))
    .then(|| envelope(words))
}

fn conjunction(word: &Word<'_>) -> bool {
    matches!(word.lower.as_str(), "and" | "or")
}

fn excluded_locations(words: &[Word<'_>]) -> Option<ExcludedLocations> {
    let list = words.get(2..)?;
    if let Some(member) = location(list)
        && !list.iter().any(conjunction)
    {
        return Some(ExcludedLocations {
            span: envelope(words),
            members: vec![member],
            join: None,
        });
    }
    let join = unique(list, conjunction)?;
    let (before, after) = list.split_at(join);
    let last = location(&after[1..])?;
    let before = match before.split_last()? {
        (comma, before) if comma.lower == "," => before,
        _ => before,
    };
    let mut members = before
        .split(|word| word.lower == ",")
        .map(location)
        .collect::<Option<Vec<_>>>()?;
    members.push(last);
    Some(ExcludedLocations {
        span: envelope(words),
        members,
        join: Some(list[join].span),
    })
}

fn actions(
    words: &[Word<'_>],
    subject: Span,
    agreement: Agreement,
) -> Option<(Vec<RelativeAction>, Option<Span>)> {
    let single = action(words, subject, agreement);
    let mut alternatives = words
        .iter()
        .enumerate()
        .filter(|(_, word)| conjunction(word))
        .filter_map(|(index, join)| {
            let first = action(&words[..index], subject, agreement)?;
            let next = &words[index + 1..];
            let inherited_mode = matches!(
                first.mode,
                RoleMode::Can
                    | RoleMode::May
                    | RoleMode::Will
                    | RoleMode::Must
                    | RoleMode::Should
                    | RoleMode::Shall
            );
            let mut second = action(
                next,
                subject,
                if inherited_mode {
                    Agreement::Other
                } else {
                    agreement
                },
            )?;
            if inherited_mode
                && second.predicate == second.action
                && next.first()?.lower == second.lemma
            {
                second.mode = first.mode;
            }
            Some((vec![first, second], Some(join.span)))
        });
    match (single, alternatives.next()) {
        (Some(action), None) => Some((vec![action], None)),
        (None, Some(pair)) if alternatives.next().is_none() => Some(pair),
        _ => None,
    }
}

fn action(words: &[Word<'_>], subject: Span, agreement: Agreement) -> Option<RelativeAction> {
    let verb = predicate(words, 0, agreement, false)?;
    let rest = &words[verb.end..];
    let (object, agent, adjuncts) = match verb.voice {
        RoleVoice::Passive => {
            let tail = passive_tail(rest)?;
            (None, tail.actor, tail.adjuncts)
        }
        RoleVoice::Active => {
            let object = active_tail(rest);
            let adjuncts = additions(rest);
            match (object, adjuncts) {
                (Some((range, adjuncts)), None) => (Some(envelope(&rest[range])), None, adjuncts),
                (None, Some(adjuncts)) => (None, None, adjuncts),
                _ => return None,
            }
        }
    };
    Some(RelativeAction {
        subject,
        predicate: envelope(&words[..verb.end]),
        action: words[verb.end - 1].span,
        lemma: verb.lemma,
        mode: verb.mode,
        voice: verb.voice,
        negative: verb.negative,
        object,
        agent,
        adjuncts,
    })
}
