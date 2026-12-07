//! Written shared subjects in copular classifications followed by a passive.

mod render;

use faberline_nlp::Span;
use faberline_nlp::doc::Upos;

use super::{
    Agreement, RoleAdjunct, RoleMode, RoleVoice, Word, by_role, envelope, nominal, part, predicate,
    tokenize,
};
use crate::lock::SpanLockTable;

/// Written roles of a shared-subject sentence, in source Unicode scalar offsets.
#[derive(Debug, PartialEq, Eq)]
pub struct SharedRoles {
    pub subject: Span,
    pub first_predicate: Span,
    pub nominal_class: Span,
    pub emphasis: Option<Span>,
    pub contrast: Option<Span>,
    pub copula_mode: RoleMode,
    pub copula_negative: bool,
    pub passive: Span,
    pub action: Span,
    pub actor: Option<Span>,
    pub frequency: Option<Span>,
    pub beneficiary: Option<Span>,
    pub methods: Vec<Span>,
    pub by_modifier: Option<RoleAdjunct>,
    pub mode: RoleMode,
    pub passive_negative: bool,
    pub lemma: String,
}

pub(crate) fn translate(source: &str, sentence: Span, locks: &SpanLockTable) -> Option<String> {
    render::render(source, sentence, locks, &analyze_shared_subject(source)?)
}

/// Proves the written subject, both predicates and their separate participants.
pub fn analyze_shared_subject(source: &str) -> Option<SharedRoles> {
    let (masked, aliases) = mask_aliases(source)?;
    let words = tokenize(&masked)?;
    let mut joins = words
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| (pair[0].lower == "," && pair[1].lower == "and").then_some(i));
    let join = joins.next()?;
    if joins.next().is_some() {
        return None;
    }
    let (left, right) = (&words[..join], &words[join + 2..]);
    let be_index = left.iter().position(is_be)?;
    let subject_words = &left[..be_index];
    let agreement = match subject_words {
        [subject] if matches!(subject.lower.as_str(), "this" | "that") => Agreement::Singular,
        [.., acronym]
            if acronym.original.len() >= 2
                && acronym
                    .original
                    .bytes()
                    .all(|byte| byte.is_ascii_uppercase()) =>
        {
            nominal(subject_words)?;
            Agreement::Unknown
        }
        _ => nominal(subject_words)?.agreement,
    };
    let be = &left[be_index];
    let copula_mode = copula_mode(be, agreement)?;
    let class_tail = &left[be_index + 1..];
    let copula_negative = class_tail.first().is_some_and(|word| word.lower == "not");
    let class_tail = &class_tail[usize::from(copula_negative)..];
    let emphasis = class_tail
        .first()
        .filter(|word| matches!(word.lower.as_str(), "primarily" | "mainly"))
        .map(|word| word.span);
    let class_tail = &class_tail[usize::from(emphasis.is_some())..];
    let comma = class_tail.iter().position(|word| word.lower == ",");
    let nominal_class = phrase(
        source,
        &class_tail[..comma.unwrap_or(class_tail.len())],
        &aliases,
        PhraseKind::Class,
    )?;
    let contrast = if let Some(comma) = comma {
        let [not, class @ ..] = &class_tail[comma + 1..] else {
            return None;
        };
        if not.lower != "not" {
            return None;
        }
        Some(phrase(source, class, &aliases, PhraseKind::Nominal)?)
    } else {
        None
    };
    let first_predicate = Span {
        start_char: be.span.start_char,
        end_char: contrast.unwrap_or(nominal_class).end_char,
    };
    let pred = predicate(right, 0, agreement, false)?;
    if pred.voice != RoleVoice::Passive {
        return None;
    }
    let tail = parse_passive_tail(source, &right[pred.end..], &aliases)?;
    // A passive agent, deadline or means must be proved before accepting a participle.
    if tail.actor.is_none() && tail.by_modifier.is_none() {
        return None;
    }
    if !aliases.iter().all(|alias| {
        std::iter::once(nominal_class)
            .chain(contrast)
            .chain(tail.methods.iter().copied())
            .any(|span| alias.end_char == span.end_char && alias.start_char > span.start_char)
    }) {
        return None;
    }
    Some(SharedRoles {
        subject: envelope(subject_words),
        first_predicate,
        nominal_class,
        emphasis,
        contrast,
        copula_mode,
        copula_negative,
        passive: envelope(&right[..pred.end]),
        action: right[pred.end - 1].span,
        actor: tail.actor,
        frequency: tail.frequency,
        beneficiary: tail.beneficiary,
        methods: tail.methods,
        by_modifier: tail.by_modifier,
        mode: pred.mode,
        passive_negative: pred.negative,
        lemma: pred.lemma,
    })
}

fn is_be(word: &Word<'_>) -> bool {
    matches!(word.lower.as_str(), "is" | "are" | "was" | "were")
}

fn copula_mode(word: &Word<'_>, agreement: Agreement) -> Option<RoleMode> {
    match word.lower.as_str() {
        "is" if agreement != Agreement::Other => Some(RoleMode::Present),
        "are" if agreement != Agreement::Singular => Some(RoleMode::Present),
        "was" if agreement != Agreement::Other => Some(RoleMode::Past),
        "were" if agreement != Agreement::Singular => Some(RoleMode::Past),
        _ => None,
    }
}

fn mask_aliases(source: &str) -> Option<(String, Vec<Span>)> {
    if source.len() > 512 || source.contains(['\n', '\r', '"', '“', '”', '!', '?']) {
        return None;
    }
    let mut masked = String::with_capacity(source.len());
    let mut aliases = Vec::new();
    let mut chars = source.chars().enumerate();
    while let Some((start, ch)) = chars.next() {
        match ch {
            '(' => {
                let end = loop {
                    let (index, ch) = chars.next()?;
                    if ch == ')' && (3..=9).contains(&(index - start)) {
                        break index + 1;
                    }
                    if !ch.is_ascii_uppercase() {
                        return None;
                    }
                };
                aliases.push(Span {
                    start_char: start,
                    end_char: end,
                });
                masked.extend(std::iter::repeat_n(' ', end - start));
            }
            ')' => return None,
            _ => masked.push(ch),
        }
    }
    Some((masked, aliases))
}

#[derive(Clone, Copy)]
enum PhraseKind {
    Nominal,
    Class,
    Method,
}

fn phrase(source: &str, words: &[Word<'_>], aliases: &[Span], kind: PhraseKind) -> Option<Span> {
    if !complete_phrase(words, kind) {
        return None;
    }
    let mut span = envelope(words);
    if let Some(alias) = aliases.iter().find(|alias| {
        alias.start_char > span.end_char
            && part(
                source,
                Span {
                    start_char: span.end_char,
                    end_char: alias.start_char,
                },
            )
            .is_some_and(|gap| gap.bytes().all(|byte| byte.is_ascii_whitespace()))
    }) {
        span.end_char = alias.end_char;
    }
    Some(span)
}

fn complete_phrase(words: &[Word<'_>], kind: PhraseKind) -> bool {
    if nominal(words).is_some() {
        return true;
    }
    match kind {
        PhraseKind::Class => words
            .iter()
            .position(|word| word.lower == "called")
            .is_some_and(|i| nominal(&words[..i]).is_some() && nominal(&words[i + 1..]).is_some()),
        PhraseKind::Method => words.split_last().is_some_and(|(head, modifiers)| {
            !modifiers.is_empty()
                && modifiers.iter().all(Word::modifier)
                && head.lower.ends_with("ing")
                && head.is(Upos::Verb)
                && head
                    .lex
                    .lemma
                    .as_deref()
                    .and_then(super::verb_lemma)
                    .is_some()
        }),
        PhraseKind::Nominal => false,
    }
}

#[derive(Default)]
struct PassiveTail {
    actor: Option<Span>,
    frequency: Option<Span>,
    beneficiary: Option<Span>,
    methods: Vec<Span>,
    by_modifier: Option<RoleAdjunct>,
}

fn parse_passive_tail(
    source: &str,
    mut words: &[Word<'_>],
    aliases: &[Span],
) -> Option<PassiveTail> {
    let mut tail = PassiveTail::default();
    while let Some((marker, rest)) = words.split_first() {
        let boundary = rest
            .iter()
            .position(|word| matches!(word.lower.as_str(), "every" | "by" | "for" | "using"))
            .unwrap_or(rest.len());
        let phrase_words = &rest[..boundary];
        match marker.lower.as_str() {
            "every"
                if tail.frequency.is_none()
                    && matches!(phrase_words, [unit] if matches!(unit.lower.as_str(), "day" | "week" | "month" | "year")) =>
            {
                tail.frequency = Some(envelope(&words[..=boundary]));
            }
            "by" if tail.actor.is_none() && tail.by_modifier.is_none() => {
                (tail.actor, tail.by_modifier) = by_role(&words[..=boundary])
                    .or_else(|| named_parks_unit(phrase_words).map(|span| (Some(span), None)))?;
            }
            "for" if tail.beneficiary.is_none() && nominal(phrase_words)?.human_or_organization => {
                tail.beneficiary = Some(envelope(phrase_words));
            }
            "using" if tail.methods.is_empty() => {
                for method in phrase_words.split(|word| word.lower == "and") {
                    tail.methods
                        .push(phrase(source, method, aliases, PhraseKind::Method)?);
                }
            }
            _ => return None,
        }
        words = &rest[boundary..];
    }
    Some(tail)
}

fn named_parks_unit(words: &[Word<'_>]) -> Option<Span> {
    let (head, modifiers) = words.split_last()?;
    let suffix = head.original.strip_prefix("Parks-")?;
    (!modifiers.is_empty()
        && modifiers
            .iter()
            .all(|word| word.modifier() && word.original.as_bytes()[0].is_ascii_uppercase())
        && matches!(suffix, "East" | "West" | "North" | "South"))
    .then(|| envelope(words))
}
