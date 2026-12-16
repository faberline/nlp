//! Coordinated noun groups in English events, with written modifiers and counts.

pub(super) mod realize;
mod render;

use faberline_nlp::{Span, doc::Upos};

use super::{
    Agreement, RoleMode, RoleVoice, Word, analyze_en_token, determiner, envelope, nominal, part,
    predicate, tokenize_bounded, verb_lemma,
};
use crate::lock::SpanLockTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NominalModifierKind {
    Determiner,
    Descriptor,
    Of,
    To,
    Quantifier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NominalModifier {
    pub kind: NominalModifierKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NominalPhrase {
    pub span: Span,
    pub head: Span,
    pub modifiers: Vec<NominalModifier>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantity {
    pub span: Span,
    pub value: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NominalGroup {
    pub span: Span,
    pub members: Vec<NominalPhrase>,
    /// The count has one written scope over the whole group.
    pub quantity: Option<Quantity>,
    /// A following “of which” count qualifies this group only.
    pub verified_subset: Option<Quantity>,
    pub joins: Vec<Span>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NominalTimeScope {
    MatrixEvent,
    ReportedEvent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PurposeAction {
    pub action: Span,
    pub affected: Span,
    pub support: Option<Span>,
    pub context: Option<Span>,
    pub time: Option<Span>,
}

/// All spans use the original sentence's Unicode scalar offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordinatedEvent {
    pub subject: NominalGroup,
    pub distributive: Option<Span>,
    pub additional: Option<Span>,
    pub predicate: Span,
    pub action: Span,
    pub lemma: String,
    pub mode: RoleMode,
    pub negative: bool,
    pub affected: Span,
    pub objects: Vec<NominalGroup>,
    pub time: Option<Span>,
    pub time_scope: Option<NominalTimeScope>,
    pub context: Option<Span>,
    pub table: Option<Quantity>,
    pub purpose: Vec<PurposeAction>,
}

/// Finds noun groups within an already identified source span.
/// The returned proof uses the original sentence's Unicode scalar offsets.
pub fn analyze_english_nominal(source: &str, span: Span) -> Option<NominalGroup> {
    let text = part(source, span)?;
    let word_char = |c: char| c.is_ascii_alphanumeric() || matches!(c, '\'' | '’' | '-');
    if span
        .start_char
        .checked_sub(1)
        .and_then(|index| source.chars().nth(index))
        .is_some_and(word_char)
        || source.chars().nth(span.end_char).is_some_and(word_char)
    {
        return None;
    }
    let words = tokenize_nominals(text, 48)?;
    if envelope(&words)
        != (Span {
            start_char: 0,
            end_char: text.chars().count(),
        })
    {
        return None;
    }
    let mut result = group(&words)?;
    let offset = span.start_char;
    let shift = |part: &mut Span| {
        part.start_char += offset;
        part.end_char += offset;
    };
    for phrase in &mut result.members {
        shift(&mut phrase.span);
        shift(&mut phrase.head);
        for modifier in &mut phrase.modifiers {
            shift(&mut modifier.span);
        }
    }
    for join in &mut result.joins {
        shift(join);
    }
    if let Some(count) = &mut result.quantity {
        shift(&mut count.span);
    }
    result.span = span;
    Some(result)
}

pub(super) fn tokenize_nominals(source: &str, limit: usize) -> Option<Vec<Word<'_>>> {
    let mut words = tokenize_bounded(source, limit)?;
    for word in &mut words {
        // Use only locally proved or reviewed compound modifiers.
        if !word.modifier()
            && (hyphenated_attributive(word.original) || word.lower == "water-quality")
        {
            word.lex.decided_upos = Some(Upos::Adj);
        }
    }
    Some(words)
}

pub(super) fn hyphenated_attributive(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let Some((prefix, ending)) = lower.split_once('-') else {
        return false;
    };
    let inflection = analyze_en_token(ending);
    ending.ends_with("ed")
        && inflection.lemma.is_some()
        && (prefix == "e" || analyze_en_token(prefix).decided_upos.is_some())
}

/// Finds the complete subject and object groups of a supported active event.
pub fn analyze_coordinated_event(source: &str) -> Option<CoordinatedEvent> {
    let (body, table) = table_reference(source)?;
    let mut words = tokenize_bounded(body, 72)?;
    if !words.iter().any(|word| word.lower == "and") {
        return None;
    }
    for word in &mut words {
        // Local domain vocabulary preserves the source analysis and other role paths.
        if word.lex.upos_mask == 0 {
            word.lex.decided_upos = match word.lower.as_str() {
                "thunderstorm" | "lift-off" => Some(Upos::Noun),
                "follow-up" => Some(Upos::Adj),
                _ if is_acronym(word.original) => Some(Upos::Propn),
                _ => None,
            };
        }
    }
    let mut candidates = (1..words.len()).filter_map(|start| event_at(source, &words, start));
    let mut event = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    event.table = table;
    Some(event)
}

pub(crate) fn translate(source: &str, sentence: Span, locks: &SpanLockTable) -> Option<String> {
    render::render(source, sentence, locks, &analyze_coordinated_event(source)?)
}

fn is_acronym(text: &str) -> bool {
    let caps = text.strip_suffix('s').unwrap_or(text);
    caps.len() >= 2 && caps.bytes().all(|byte| byte.is_ascii_uppercase())
}

fn table_reference(source: &str) -> Option<(&str, Option<Quantity>)> {
    let trimmed = source.trim_end();
    let text = trimmed.strip_suffix('.').unwrap_or(trimmed);
    let Some((body, suffix)) = text.rsplit_once('(') else {
        return Some((trimmed, None));
    };
    if !body.ends_with(char::is_whitespace) || body.contains(['(', ')']) {
        return None;
    }
    let mut fields = suffix.strip_suffix(')')?.split_ascii_whitespace();
    if !fields.next()?.eq_ignore_ascii_case("table") {
        return None;
    }
    let value = fields.next()?.parse::<u32>().ok()?;
    if fields.next().is_some() {
        return None;
    }
    let span = Span {
        start_char: body.chars().count(),
        end_char: text.chars().count(),
    };
    Some((body.trim_end(), Some(Quantity { span, value })))
}

fn event_at(source: &str, words: &[Word<'_>], start: usize) -> Option<CoordinatedEvent> {
    let subject_words = &words[..start];
    let (members, distributive, additional) = match subject_words {
        [rest @ .., word] if word.lower == "both" => (rest, Some(word.span), None),
        [rest @ .., word] if word.lower == "also" => (rest, None, Some(word.span)),
        [word, rest @ ..] if word.lower == "both" => (rest, Some(word.span), None),
        rest => (rest, None, None),
    };
    let subject = group(members)?;
    if subject.members.len() < 2
        || subject.quantity.is_some()
        || distributive.is_some() && subject.members.len() != 2
    {
        return None;
    }
    let verb = predicate(words, start, Agreement::Other, false)?;
    if verb.voice != RoleVoice::Active {
        return None;
    }
    let tail = &words[verb.end..];
    let mut candidates = (1..=tail.len()).filter_map(|end| {
        let objects = objects(&tail[..end])?;
        let adjuncts = adjuncts(source, &tail[end..], &verb.lemma, &objects)?;
        Some((end, objects, adjuncts))
    });
    let (object_end, objects, adjuncts) = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }

    Some(CoordinatedEvent {
        subject,
        distributive,
        additional,
        predicate: envelope(&words[start..verb.end]),
        action: words[verb.end - 1].span,
        lemma: verb.lemma,
        mode: verb.mode,
        negative: verb.negative,
        affected: envelope(&tail[..object_end]),
        objects,
        time: adjuncts.time.map(|(span, _)| span),
        time_scope: adjuncts.time.map(|(_, scope)| scope),
        context: adjuncts.context,
        table: None,
        purpose: adjuncts.purpose,
    })
}

fn group(words: &[Word<'_>]) -> Option<NominalGroup> {
    let first = words.first()?;
    let quantity = if first.number() {
        Some(Quantity {
            span: first.span,
            value: first.lower.parse().ok()?,
        })
    } else {
        None
    };
    let stem = &words[usize::from(quantity.is_some())..];
    let mut members = Vec::new();
    let mut joins = Vec::new();
    let mut start = 0;
    for (end, word) in stem
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "and")
    {
        let part = &stem[start..end];
        // Attachments such as "the center of A and B" need more information.
        if part
            .iter()
            .any(|word| matches!(word.lower.as_str(), "of" | "to"))
        {
            return None;
        }
        members.push(phrase(part)?);
        joins.push(word.span);
        start = end + 1;
    }
    members.push(phrase(&stem[start..])?);
    Some(NominalGroup {
        span: envelope(words),
        members,
        quantity,
        verified_subset: None,
        joins,
    })
}

fn phrase(words: &[Word<'_>]) -> Option<NominalPhrase> {
    if words.iter().any(|word| word.number() || word.lower == "or") {
        return None;
    }
    if let [descriptor, numbers, of, noun @ ..] = words
        && matches!(descriptor.lower.as_str(), "large" | "small")
        && matches!(numbers.lower.as_str(), "numbers" | "quantities")
        && of.lower == "of"
    {
        let mut base = phrase(noun)?;
        base.span = envelope(words);
        base.modifiers.insert(
            0,
            NominalModifier {
                span: envelope(&words[..3]),
                kind: NominalModifierKind::Quantifier,
            },
        );
        return Some(base);
    }

    nominal(words)?;
    let boundary = words
        .iter()
        .position(|word| matches!(word.lower.as_str(), "of" | "to"))
        .unwrap_or(words.len());
    let (stem, complement) = words.split_at(boundary);
    let last = stem.len().checked_sub(1)?;
    let start = usize::from(stem.first().is_some_and(|word| determiner(&word.lower)));
    let mut modifiers = Vec::new();
    if start != 0 {
        modifiers.push(NominalModifier {
            span: stem[0].span,
            kind: NominalModifierKind::Determiner,
        });
    }
    let head_start = if stem.len() - start >= 2
        && matches!(&stem[stem.len() - 2..], [first, last] if first.lower == "sea" && last.lower == "oats")
    {
        stem.len() - 2
    } else {
        last
    };
    if start < head_start {
        modifiers.push(NominalModifier {
            span: envelope(&stem[start..head_start]),
            kind: NominalModifierKind::Descriptor,
        });
    }
    if let Some(marker) = complement.first() {
        let kind = if marker.lower == "of" {
            NominalModifierKind::Of
        } else {
            NominalModifierKind::To
        };
        modifiers.push(NominalModifier {
            span: envelope(complement),
            kind,
        });
    }
    Some(NominalPhrase {
        span: envelope(words),
        head: envelope(&stem[head_start..]),
        modifiers,
    })
}

fn objects(words: &[Word<'_>]) -> Option<Vec<NominalGroup>> {
    let Some(comma) = words.iter().position(|word| word.lower == ",") else {
        return Some(vec![group(words)?]);
    };
    let mut first = group(&words[..comma])?;
    let [count, of, which, verify, second_comma, join, second @ ..] = &words[comma + 1..] else {
        return None;
    };
    let value = count.lower.parse::<u32>().ok()?;
    if first.members.len() != 1
        || value > first.quantity.as_ref()?.value
        || of.lower != "of"
        || which.lower != "which"
        || verify.lower != "verified"
        || second_comma.lower != ","
        || join.lower != "and"
    {
        return None;
    }
    let subset_span = envelope(&words[comma + 1..comma + 5]);
    first.verified_subset = Some(Quantity {
        span: subset_span,
        value,
    });
    first.span.end_char = subset_span.end_char;
    Some(vec![first, group(second)?])
}

#[derive(Default)]
struct EventAdjuncts {
    time: Option<(Span, NominalTimeScope)>,
    context: Option<Span>,
    purpose: Vec<PurposeAction>,
}

fn adjuncts(
    source: &str,
    words: &[Word<'_>],
    lemma: &str,
    objects: &[NominalGroup],
) -> Option<EventAdjuncts> {
    if words.is_empty() {
        return Some(EventAdjuncts::default());
    }
    let mut result = EventAdjuncts::default();
    match words {
        [during, rest @ ..] if during.lower == "during" && nominal(rest).is_some() => {
            result.time = Some((envelope(words), NominalTimeScope::MatrixEvent));
        }
        [just, prior, to, rest @ ..]
            if just.lower == "just"
                && prior.lower == "prior"
                && to.lower == "to"
                && nominal_with_context(rest, "from") =>
        {
            // An eventive nominal complement can carry the time of the reported event.
            // Without one, this sequence leaves report time and event time unresolved.
            let [object] = objects else {
                return None;
            };
            let [event] = object.members.as_slice() else {
                return None;
            };
            let head = part(source, event.head)?.to_ascii_lowercase();
            if lemma != "report"
                || !matches!(
                    head.as_str(),
                    "loss" | "drop" | "decline" | "failure" | "increase" | "surge" | "reduction"
                )
            {
                return None;
            }
            result.time = Some((envelope(words), NominalTimeScope::ReportedEvent));
        }
        [in_word, an, effort, to, acts @ ..]
            if in_word.lower == "in"
                && an.lower == "an"
                && effort.lower == "effort"
                && to.lower == "to" =>
        {
            for part in acts.split(|word| word.lower == "and") {
                result.purpose.push(purpose_action(part)?);
            }
        }
        [for_word, rest @ ..] if for_word.lower == "for" && nominal_with_context(rest, "in") => {
            result.context = Some(envelope(words));
        }
        _ => return None,
    }
    Some(result)
}

fn nominal_with_context(words: &[Word<'_>], preposition: &str) -> bool {
    if let Some(index) = words.iter().position(|word| word.lower == preposition) {
        nominal(&words[..index]).is_some() && nominal(&words[index + 1..]).is_some()
    } else {
        nominal(words).is_some()
    }
}

fn purpose_action(words: &[Word<'_>]) -> Option<PurposeAction> {
    let (actions, support) = match words {
        [help, words @ ..] if help.lower == "help" => (words, Some(help.span)),
        words => (words, None),
    };
    let (action, tail) = actions.split_first()?;
    verb_lemma(&action.lower)?;
    let during = tail
        .iter()
        .position(|word| word.lower == "during")
        .unwrap_or(tail.len());
    let (arguments, time) = tail.split_at(during);
    let time = if time.is_empty() {
        None
    } else {
        nominal(&time[1..])?;
        Some(envelope(time))
    };
    let at = arguments
        .iter()
        .position(|word| matches!(word.lower.as_str(), "in" | "on" | "at" | "from"))
        .unwrap_or(arguments.len());
    let (affected, context) = arguments.split_at(at);
    nominal(affected)?;
    let context = if context.is_empty() {
        None
    } else {
        nominal(&context[1..])?;
        Some(envelope(context))
    };
    Some(PurposeAction {
        action: action.span,
        affected: envelope(affected),
        support,
        context,
        time,
    })
}
