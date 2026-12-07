//! Uses document evidence to anchor complete English roles in the written sentence.

mod legal;
pub(super) mod render;

use faberline_nlp::{
    Span,
    doc::{Document, SyntaxToken},
};

use crate::lock::SpanLockTable;

use super::{
    EnglishRoles, Nominal, Predicate, RoleAdjunctKind, RoleMode, RoleVoice, Word, additions,
    analyze_en_token, envelope, nominal, part, passive_tail, predicate, tokenize,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundedKind {
    Time,
    Order,
    Basis,
    Authority,
    Cause,
    Details,
    Deadline,
    Means,
    Context,
    Purpose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroundedAdjunct {
    pub kind: GroundedKind,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroundedCondition {
    pub subject: Span,
    pub action: Span,
    pub location: Span,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroundedRoles {
    pub matrix: EnglishRoles,
    pub adjuncts: Vec<GroundedAdjunct>,
    pub condition: Option<GroundedCondition>,
}

fn span(start_char: usize, end_char: usize) -> Span {
    Span {
        start_char,
        end_char,
    }
}

fn shifted(value: Span, offset: usize) -> Span {
    span(value.start_char + offset, value.end_char + offset)
}

fn inside(inner: Span, outer: Span) -> bool {
    inner.start_char >= outer.start_char && inner.end_char <= outer.end_char
}

struct Sentence<'a> {
    source: &'a str,
    scope: Span,
    index: usize,
    doc: &'a Document,
}

/// Analyzes the original text of one sentence using its document. Spans are sentence-relative.
pub fn analyze_grounded_english(
    source: &str,
    sentence: usize,
    doc: &Document,
) -> Option<GroundedRoles> {
    let scope = doc.segmentation.sentences.get(sentence)?.span;
    if !source.is_ascii()
        || source.len() != scope.end_char.checked_sub(scope.start_char)?
        || source.len() > 512
        || source.contains(['"', '\n', '\r', ';', ':', '!', '?'])
        || doc.segmentation.opaque.iter().any(|item| {
            item.span.start_char < scope.end_char && scope.start_char < item.span.end_char
        })
    {
        return None;
    }
    Sentence {
        source,
        scope,
        index: sentence,
        doc,
    }
    .analyze()
}

pub(crate) fn translate(
    source: &str,
    sentence: Span,
    index: usize,
    doc: &Document,
    locks: &SpanLockTable,
) -> Option<String> {
    let roles = analyze_grounded_english(source, index, doc)?;
    render::render(source, sentence, locks, &roles)
}

impl Sentence<'_> {
    fn syntax(&self) -> impl Iterator<Item = &SyntaxToken> {
        self.doc
            .syntax
            .iter()
            .filter(|token| token.sentence == self.index && inside(token.span, self.scope))
    }

    fn analyze(&self) -> Option<GroundedRoles> {
        let body = self.source.trim_end();
        let end = body.strip_suffix('.').unwrap_or(body).len();
        let lower = body[..end].to_ascii_lowercase();
        let (matrix_start, condition) = if lower.starts_with("when ") {
            let comma = lower.find(',')?;
            let condition = leading_condition(&self.source[..comma])?;
            let after = &self.source[comma + 1..end];
            (end - after.trim_start().len(), Some(condition))
        } else {
            (0, None)
        };
        let matrix = span(matrix_start, end);
        let matrix_doc = shifted(matrix, self.scope.start_char);
        let mut roots = self.syntax().filter(|token| token.deprel == "root");
        let root = roots.next()?;
        if roots.next().is_some() {
            return None;
        }
        if inside(root.span, matrix_doc)
            && let Some(roles) = self.roles_at(matrix, root.span, Some(root.token), condition)
        {
            return Some(roles);
        }

        // The document can pick an event in a When clause or a nominal in an adjunct as root.
        // Require a unique finite passive with a written agent or a supported contextual cue.
        let mut candidates = self
            .doc
            .tokens
            .iter()
            .filter(|token| token.sentence == self.index && inside(token.span, matrix_doc))
            .filter_map(|token| self.roles_at(matrix, token.span, None, condition))
            .filter(|roles| {
                roles.matrix.actor.is_some()
                    || roles
                        .adjuncts
                        .iter()
                        .any(|item| item.kind == GroundedKind::Authority)
                    || (condition.is_some()
                        && roles
                            .adjuncts
                            .iter()
                            .any(|item| item.kind == GroundedKind::Details))
            });
        let first = candidates.next()?;
        candidates.next().is_none().then_some(first)
    }

    fn roles_at(
        &self,
        matrix: Span,
        action: Span,
        root: Option<usize>,
        condition: Option<GroundedCondition>,
    ) -> Option<GroundedRoles> {
        let local_action = span(
            action.start_char.checked_sub(self.scope.start_char)?,
            action.end_char.checked_sub(self.scope.start_char)?,
        );
        let head = self.source.get(matrix.start_char..local_action.end_char)?;
        let (subject, finite, verb, time) = finite_head(head, matrix.start_char, local_action)?;
        if let Some(root) = root {
            let subject_doc = shifted(subject, self.scope.start_char);
            if !self.syntax().any(|token| {
                token.head == Some(root)
                    && matches!(token.deprel.as_str(), "nsubj" | "nsubj:pass")
                    && inside(token.span, subject_doc)
            }) {
                return None;
            }
        } else if verb.voice != RoleVoice::Passive {
            return None;
        }

        let tail = self
            .source
            .get(local_action.end_char..matrix.end_char)?
            .trim_start();
        let tail_start = matrix.end_char - tail.len();
        let (actor, affected, mut adjuncts) = if verb.voice == RoleVoice::Active {
            let root = root?;
            let (affected, adjuncts) = active_ending(tail, tail_start)?;
            if !self.object_supported(root, affected) {
                return None;
            }
            let surface = part(self.source, subject)?;
            let person_or_agency = nominal(&tokenize(surface)?)?.human_or_organization
                || matches!(
                    surface.to_ascii_lowercase().as_str(),
                    "the ofr" | "ofr" | "the nws" | "nws"
                );
            (person_or_agency.then_some(subject), affected, adjuncts)
        } else {
            let (actor, adjuncts) = if let Some(legal) = legal::passive_suffix(tail, tail_start) {
                legal
            } else if tail.to_ascii_lowercase().starts_with("by ") {
                let words = tokenize(tail)?;
                let result = passive_tail(&words)?;
                (
                    result.actor.map(|value| shifted(value, tail_start)),
                    result
                        .adjuncts
                        .into_iter()
                        .map(|item| GroundedAdjunct {
                            kind: kind(item.kind),
                            span: shifted(item.span, tail_start),
                        })
                        .collect(),
                )
            } else {
                (None, suffixes(tail, tail_start)?)
            };
            (actor, subject, adjuncts)
        };
        if let Some(time) = time {
            adjuncts.insert(
                0,
                GroundedAdjunct {
                    kind: GroundedKind::Time,
                    span: time,
                },
            );
        }
        Some(GroundedRoles {
            matrix: EnglishRoles {
                subject,
                predicate: finite,
                action: local_action,
                actor,
                affected,
                mode: verb.mode,
                voice: verb.voice,
                negative: verb.negative,
                lemma: verb.lemma,
                adjuncts: Vec::new(),
            },
            adjuncts,
            condition,
        })
    }

    fn object_supported(&self, root: usize, phrase: Span) -> bool {
        let phrase_doc = shifted(phrase, self.scope.start_char);
        self.syntax().any(|token| {
            if token.deprel != "obj" || !inside(token.span, phrase_doc) {
                return false;
            }
            if token.head == Some(root) {
                return true;
            }
            // A written attributive participle cannot license its own object here.
            // Recover the noun only if both mistaken nodes are within the proven NP.
            let Some(head) = token.head.and_then(|index| self.doc.tokens.get(index)) else {
                return false;
            };
            inside(head.span, phrase_doc)
                && head.span.end_char <= token.span.start_char
                && part(
                    self.source,
                    span(
                        head.span.start_char - self.scope.start_char,
                        head.span.end_char - self.scope.start_char,
                    ),
                )
                .is_some_and(attributive)
        })
    }
}

fn kind(value: RoleAdjunctKind) -> GroundedKind {
    match value {
        RoleAdjunctKind::Time => GroundedKind::Time,
        RoleAdjunctKind::Deadline => GroundedKind::Deadline,
        RoleAdjunctKind::Means => GroundedKind::Means,
        RoleAdjunctKind::Context => GroundedKind::Context,
        RoleAdjunctKind::Purpose => GroundedKind::Purpose,
    }
}

fn subject_phrase<'a>(words: &'a [Word<'_>]) -> Option<Nominal<'a>> {
    nominal(words).or_else(|| {
        // A location can complete the written name of a physical site.
        let marker = words.iter().position(|word| word.lower == "on")?;
        let core = nominal(&words[..marker])?;
        if !matches!(core.head, "grove" | "memorial" | "park" | "site") {
            return None;
        }
        let place = &words[marker + 1..];
        nominal(place)?;
        place.last()?.original.as_bytes()[0]
            .is_ascii_uppercase()
            .then_some(core)
    })
}

fn finite_head(
    head: &str,
    offset: usize,
    action: Span,
) -> Option<(Span, Span, Predicate, Option<Span>)> {
    let mut words = tokenize(head)?;
    if shifted(words.last()?.span, offset) != action {
        return None;
    }
    let mut time = None;
    let length = words.len();
    if let [.., aux, not, adverb, _] = words.as_slice()
        && matches!(aux.lower.as_str(), "do" | "does" | "did")
        && not.lower == "not"
        && matches!(adverb.lower.as_str(), "currently" | "now" | "still")
    {
        time = Some(shifted(adverb.span, offset));
        words.remove(length - 2);
    }
    let mut candidates = (1..words.len()).filter_map(|start| {
        let subject = subject_phrase(&words[..start])?;
        let verb = predicate(&words, start, subject.agreement, false)?;
        (verb.end == words.len()).then(|| {
            (
                shifted(envelope(&words[..start]), offset),
                shifted(envelope(&words[start..]), offset),
                verb,
                time,
            )
        })
    });
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn attributive(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let Some((prefix, ending)) = lower.split_once('-') else {
        return false;
    };
    let inflection = analyze_en_token(ending);
    ending.ends_with("ed")
        && inflection.lemma.is_some()
        && (prefix == "e" || analyze_en_token(prefix).decided_upos.is_some())
}

fn noun_phrase(text: &str) -> bool {
    let Some(words) = tokenize(text) else {
        return false;
    };
    nominal(&words).is_some()
        || matches!(words.as_slice(),
        [modifier, rest @ ..] if attributive(modifier.original) && nominal(rest).is_some())
}

fn active_ending(tail: &str, offset: usize) -> Option<(Span, Vec<GroundedAdjunct>)> {
    let mut candidates = tail
        .char_indices()
        .filter_map(|(end, character)| character.is_whitespace().then_some(end))
        .filter(|end| *end > 0 && !tail.as_bytes()[end - 1].is_ascii_whitespace())
        .chain(std::iter::once(tail.len()))
        .filter_map(|end| {
            let head = tail[..end].trim_end();
            let object = head.strip_suffix(',').unwrap_or(head);
            let suffix = tail[end..].trim_start();
            if !noun_phrase(object) || (object.len() != head.len() && suffix.is_empty()) {
                return None;
            }
            Some((
                span(offset, offset + object.len()),
                suffixes(suffix, offset + tail.len() - suffix.len())?,
            ))
        });
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn suffixes(text: &str, offset: usize) -> Option<Vec<GroundedAdjunct>> {
    use GroundedKind::*;
    let lower = text.to_ascii_lowercase();
    let one = |kind| {
        vec![GroundedAdjunct {
            kind,
            span: span(offset, offset + text.len()),
        }]
    };

    if us_code(text).is_some() {
        return Some(one(Authority));
    }
    if let Some(details) = lower.strip_prefix("with specific information on ") {
        return noun_list(details).then(|| one(Details));
    }
    for prefix in [
        "mostly due to ",
        "mainly due to ",
        "partly due to ",
        "due to ",
    ] {
        if let Some(cause) = lower.strip_prefix(prefix) {
            let valid = cause.split_once(" with ").map_or_else(
                || noun_phrase(cause),
                |(left, right)| noun_phrase(left) && noun_phrase(right),
            );
            return valid.then(|| one(Cause));
        }
    }
    if let Some(basis) = lower.strip_prefix("based on ") {
        return noun_phrase(basis).then(|| one(Basis));
    }
    let (first, rest) = lower.split_once(", ").unwrap_or((&lower, ""));
    if let Some(order) = first.strip_prefix("in ")
        && order.ends_with(" order")
        && noun_phrase(order)
    {
        let mut found = vec![GroundedAdjunct {
            kind: Order,
            span: span(offset, offset + first.len()),
        }];
        if !rest.is_empty() {
            let basis = rest.strip_prefix("based on ")?;
            if !noun_phrase(basis) {
                return None;
            }
            found.push(GroundedAdjunct {
                kind: Basis,
                span: span(offset + first.len() + 2, offset + text.len()),
            });
        }
        return Some(found);
    }
    if text.is_empty() {
        return Some(Vec::new());
    }
    Some(
        additions(&tokenize(text)?)?
            .into_iter()
            .map(|item| GroundedAdjunct {
                kind: kind(item.kind),
                span: shifted(item.span, offset),
            })
            .collect(),
    )
}

fn noun_list(text: &str) -> bool {
    let Some((prefix, last)) = text.rsplit_once(" and ") else {
        return noun_phrase(text);
    };
    noun_phrase(last)
        && prefix
            .trim_end_matches(',')
            .split(',')
            .all(|item| noun_phrase(item.trim()))
}

pub(super) fn us_code(text: &str) -> Option<(&str, &str)> {
    let mut parts = text.split(", ");
    let prefix = "under the authority of Title ";
    let first = parts.next()?;
    let title = first.get(prefix.len()..)?;
    if !first.get(..prefix.len())?.eq_ignore_ascii_case(prefix)
        || !parts
            .next()?
            .eq_ignore_ascii_case("United States Code (U.S.C.)")
    {
        return None;
    }
    let last = parts.next()?;
    let section = last.get("Section ".len()..)?;
    if !last
        .get(.."Section ".len())?
        .eq_ignore_ascii_case("Section ")
        || parts.next().is_some()
    {
        return None;
    }
    [title, section]
        .iter()
        .all(|number| !number.is_empty() && number.bytes().all(|digit| digit.is_ascii_digit()))
        .then_some((title, section))
}

fn leading_condition(text: &str) -> Option<GroundedCondition> {
    let lower = text.to_ascii_lowercase();
    let marker = lower.find(" within ")?;
    let location_start = marker + " within ".len();
    if !noun_phrase(text.get(location_start..)?) {
        return None;
    }
    let event = text.get("when ".len()..marker)?;
    let boundary = event.rfind(' ')?;
    let subject = &event[..boundary];
    let action_start = "when ".len() + boundary + 1;
    let bare = if let Some((base, alias)) = subject.split_once(" (") {
        if !noun_phrase(alias.strip_suffix(')')?) {
            return None;
        }
        base
    } else {
        subject
    };
    let mut words: Vec<Word<'_>> = tokenize(bare)?;
    let subject_end = words.len();
    words.extend(tokenize(text.get(action_start..marker)?)?);
    let agreement = nominal(&words[..subject_end])?.agreement;
    let action = predicate(&words, subject_end, agreement, false)?;
    if action.voice != RoleVoice::Active
        || action.mode != RoleMode::Present
        || action.negative
        || action.end != words.len()
        || !matches!(action.lemma.as_str(), "occur" | "happen" | "arise")
    {
        return None;
    }
    Some(GroundedCondition {
        subject: span("when ".len(), action_start - 1),
        action: span(action_start, marker),
        location: span(location_start, text.len()),
        span: span(0, text.len()),
    })
}
