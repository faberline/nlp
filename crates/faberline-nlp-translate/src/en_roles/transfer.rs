//! Source roles in complete English clauses with a transfer recipient and a theme.

mod render;

use faberline_nlp::{
    Span,
    doc::{Relation, RelationKind, RelationLevel},
};

use super::{
    Agreement, Nominal, RoleMode, RoleVoice, Word, determiner, envelope, nominal, predicate,
    tokenize, verb_lemma,
};
use crate::lock::SpanLockTable;

/// A condition scoped to the transfer as a whole. All spans are sentence-relative.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferCondition {
    pub span: Span,
    pub subject: Span,
    pub action: Span,
    pub affected: Span,
    pub manner: Option<Span>,
    pub inability: bool,
}

/// A relative clause attached to a noun inside the transferred theme.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferRelative {
    pub related: Span,
    pub subject: Span,
    pub predicate: Span,
    pub action: Span,
    pub time: Option<Span>,
    pub negative: bool,
}

/// Contiguous roles, in original Unicode scalar offsets relative to the sentence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferRoles {
    pub subject: Span,
    pub predicate: Span,
    pub action: Span,
    pub recipient: Span,
    pub affected: Span,
    /// The base noun phrase before any attached relative clause.
    pub object: Span,
    pub time: Option<Span>,
    pub mode: RoleMode,
    pub negative: bool,
    pub lemma: String,
    pub condition: Option<TransferCondition>,
    pub relative: Option<TransferRelative>,
}

pub(crate) fn translate(
    source: &str,
    sentence: Span,
    relations: &[Relation],
    locks: &SpanLockTable,
) -> Option<String> {
    let roles = analyze_english_transfer(source, sentence, relations)?;
    render::render(source, sentence, locks, &roles)
}

/// Finds a unique active double-object frame, preserving the complete affected phrase.
///
/// Conditional clauses require a matching document relation. Each returned span is
/// relative to `source`; the supplied sentence and relation spans are document-relative.
pub fn analyze_english_transfer(
    source: &str,
    sentence: Span,
    relations: &[Relation],
) -> Option<TransferRoles> {
    if source.chars().count() != sentence.end_char.checked_sub(sentence.start_char)? {
        return None;
    }
    let words = tokenize(source)?;
    let (clause, condition) = if words.first()?.lower == "if" {
        let comma = words.iter().position(|word| word.lower == ",")?;
        let condition_words = &words[..comma];
        let clause = words.get(comma + 1..)?;
        let condition = transfer_condition(condition_words)?;
        let absolute = |span: Span| Span {
            start_char: sentence.start_char + span.start_char,
            end_char: sentence.start_char + span.end_char,
        };
        let matrix = Span {
            start_char: sentence.start_char + clause.first()?.span.start_char,
            end_char: sentence.end_char,
        };
        let mut boundaries = relations.iter().filter(|relation| {
            relation.kind == RelationKind::Condition
                && relation.level == RelationLevel::Clause
                && relation.correlate.is_none()
                && relation.connector == absolute(words[0].span)
                && relation.arg1 == absolute(condition.span)
                && relation.arg2 == matrix
        });
        boundaries.next()?;
        if boundaries.next().is_some() {
            return None;
        }
        (clause, Some(condition))
    } else {
        (&words[..], None)
    };

    let mut frames = (1..clause.len()).filter_map(|start| transfer_frame(clause, start));
    let mut result = frames.next()?;
    if frames.next().is_some() {
        return None;
    }
    result.condition = condition;
    Some(result)
}

fn subject<'a>(words: &'a [Word<'a>]) -> Option<Nominal<'a>> {
    if matches!(words, [word] if matches!(word.lower.as_str(), "me" | "him" | "her" | "us" | "them"))
    {
        return None;
    }
    nominal(words)
}

fn transfer_frame(clause: &[Word<'_>], start: usize) -> Option<TransferRoles> {
    let subject_words = &clause[..start];
    let actor = subject(subject_words)?;
    if !actor.human_or_organization {
        return None;
    }
    let verb = predicate(clause, start, actor.agreement, false)?;
    // In these senses, an independently complete human nominal before the theme
    // can be a recipient. Ordinary transitive verbs use the single-object parser.
    if verb.voice != RoleVoice::Active
        || !matches!(
            verb.lemma.as_str(),
            "give"
                | "send"
                | "hand"
                | "show"
                | "offer"
                | "lend"
                | "grant"
                | "award"
                | "furnish"
                | "provide"
                | "tell"
        )
    {
        return None;
    }
    let tail = &clause[verb.end..];
    let mut objects = (1..tail.len()).filter_map(|end| {
        let (first, rest) = tail.split_at(end);
        let recipient = recipient(first, rest.first()?)?;
        let object = object(rest)?;
        let ends_with_theme =
            tail.partition_point(|word| word.span.end_char <= object.affected.end_char);
        if nominal(&tail[..ends_with_theme]).is_some() {
            return None;
        }
        Some((recipient, object))
    });
    let (recipient, object) = objects.next()?;
    if objects.next().is_some() {
        return None;
    }
    Some(TransferRoles {
        subject: envelope(subject_words),
        predicate: envelope(&clause[start..verb.end]),
        action: clause[verb.end - 1].span,
        recipient,
        affected: object.affected,
        object: object.base,
        time: object.time,
        mode: verb.mode,
        negative: verb.negative,
        lemma: verb.lemma,
        condition: None,
        relative: object.relative,
    })
}

fn recipient(words: &[Word<'_>], theme_start: &Word<'_>) -> Option<Span> {
    // A bare “her” can also be the determiner of the following noun. When
    // that reading is possible, the recipient cannot be inferred from order.
    let proved = match words {
        [word] if word.lower == "her" => {
            determiner(&theme_start.lower) && theme_start.lower != "other"
        }
        [word] if matches!(word.lower.as_str(), "me" | "you" | "him" | "us" | "them") => true,
        [word]
            if matches!(
                word.lower.as_str(),
                "i" | "he" | "she" | "we" | "they" | "it"
            ) =>
        {
            false
        }
        _ => nominal(words)?.human_or_organization,
    };
    proved.then(|| envelope(words))
}

struct ObjectTail {
    base: Span,
    affected: Span,
    relative: Option<TransferRelative>,
    time: Option<Span>,
}

fn object(words: &[Word<'_>]) -> Option<ObjectTail> {
    let mut candidates = (1..=words.len()).filter_map(|end| {
        let (theme, rest) = words.split_at(end);
        let (base, relative) = theme_phrase(theme)?;
        let time = if rest.is_empty() {
            None
        } else {
            Some(delay(rest)?)
        };
        Some(ObjectTail {
            affected: envelope(theme),
            base,
            relative,
            time,
        })
    });
    let result = candidates.next()?;
    candidates.next().is_none().then_some(result)
}

fn theme_phrase(words: &[Word<'_>]) -> Option<(Span, Option<TransferRelative>)> {
    if nominal(words).is_some() {
        return Some((envelope(words), None));
    }
    let prep = words.iter().position(|word| word.lower == "for")?;
    let base = &words[..prep];
    nominal(base)?;
    let related = &words[prep + 1..];
    let mut relatives = related
        .iter()
        .enumerate()
        .filter(|(_, word)| matches!(word.lower.as_str(), "that" | "which"))
        .filter_map(|(at, _)| {
            let modified = &related[..at];
            let host = nominal(modified)?;
            // An animate/organizational "for" phrase can be a beneficiary of the
            // transfer rather than a restrictive description of its object.
            if host.human_or_organization {
                return None;
            }
            relative(&related[at + 1..], envelope(modified))
        });
    let relative = relatives.next()?;
    relatives
        .next()
        .is_none()
        .then(|| (envelope(base), Some(relative)))
}

fn relative(words: &[Word<'_>], related: Span) -> Option<TransferRelative> {
    let mut candidates = (1..words.len()).filter_map(|start| {
        let subject_words = &words[..start];
        let subject = subject(subject_words)?;
        let (end, lemma, negative) = match &words[start..] {
            [will, be, ongoing, ..]
                if will.lower == "will" && be.lower == "be" && ongoing.lower.ends_with("ing") =>
            {
                (
                    start + 3,
                    ongoing
                        .lex
                        .lemma
                        .as_deref()
                        .and_then(verb_lemma)?
                        .to_owned(),
                    false,
                )
            }
            _ => {
                let verb = predicate(words, start, subject.agreement, false)?;
                if verb.voice != RoleVoice::Active {
                    return None;
                }
                (verb.end, verb.lemma, verb.negative)
            }
        };
        // The previous noun fills an object gap only for these transitive
        // readings, with the entire remainder accounted for.
        if !matches!(
            lemma.as_str(),
            "get" | "receive" | "take" | "use" | "need" | "order" | "choose"
        ) {
            return None;
        }
        let time = match &words[end..] {
            [] => None,
            [demonstrative, unit]
                if matches!(demonstrative.lower.as_str(), "that" | "this")
                    && matches!(unit.lower.as_str(), "day" | "week" | "month" | "year") =>
            {
                Some(envelope(&words[end..]))
            }
            _ => return None,
        };
        Some(TransferRelative {
            related,
            subject: envelope(subject_words),
            predicate: envelope(&words[start..end]),
            action: words[end - 1].span,
            time,
            negative,
        })
    });
    let result = candidates.next()?;
    candidates.next().is_none().then_some(result)
}

fn delay(words: &[Word<'_>]) -> Option<Span> {
    match words {
        [prep, quantity, unit]
            if prep.lower == "in"
                && (quantity.number()
                    || matches!(quantity.lower.as_str(), "one" | "two" | "three" | "several"))
                && matches!(
                    unit.lower.as_str(),
                    "day" | "days" | "week" | "weeks" | "month" | "months"
                ) =>
        {
            Some(envelope(words))
        }
        [prep, article, few, unit]
            if prep.lower == "in"
                && article.lower == "a"
                && few.lower == "few"
                && matches!(unit.lower.as_str(), "days" | "weeks" | "months") =>
        {
            Some(envelope(words))
        }
        _ => None,
    }
}

fn transfer_condition(words: &[Word<'_>]) -> Option<TransferCondition> {
    let [marker, body @ ..] = words else {
        return None;
    };
    if marker.lower != "if" {
        return None;
    }
    let mut candidates = (1..body.len()).filter_map(|start| {
        let subject_words = &body[..start];
        let subject = subject(subject_words)?;
        let (verb_index, inability) = ability(body, start, subject.agreement)?;
        let action = body.get(verb_index)?;
        if !matches!(
            verb_lemma(&action.lower)?,
            "complete" | "finish" | "access" | "find" | "open" | "use" | "submit" | "read"
        ) {
            return None;
        }
        let tail = &body[verb_index + 1..];
        let (object, manner) = match tail.split_last()? {
            (last, rest) if matches!(last.lower.as_str(), "online" | "offline") => {
                (rest, Some(last.span))
            }
            _ => (tail, None),
        };
        nominal(object)?;
        Some(TransferCondition {
            span: envelope(words),
            subject: envelope(subject_words),
            action: action.span,
            affected: envelope(object),
            manner,
            inability,
        })
    });
    let result = candidates.next()?;
    candidates.next().is_none().then_some(result)
}

fn ability(words: &[Word<'_>], start: usize, agreement: Agreement) -> Option<(usize, bool)> {
    match &words[start..] {
        [verb, state, to, ..]
            if (verb.lower == "is" && agreement != Agreement::Other
                || verb.lower == "are" && agreement != Agreement::Singular)
                && matches!(state.lower.as_str(), "able" | "unable")
                && to.lower == "to" =>
        {
            Some((start + 3, state.lower == "unable"))
        }
        [verb, ..] if matches!(verb.lower.as_str(), "can" | "cannot") => {
            let predicate = predicate(words, start, agreement, false)?;
            (predicate.voice == RoleVoice::Active)
                .then_some((predicate.end - 1, predicate.negative))
        }
        _ => None,
    }
}
