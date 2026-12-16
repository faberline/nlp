//! A source tree for English reports, thoughts, and reasons with separate scopes.

mod render;

use faberline_nlp::{Span, doc::Upos};

use super::{
    Agreement, Predicate, RoleAdjunct, RoleAdjunctKind, RoleMode, RoleVoice, Word, active_tail,
    additions, envelope, nominal, passive_tail, predicate, tokenize_bounded, verb_lemma,
};
use crate::lock::SpanLockTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopedVoice {
    Active,
    Passive,
    Property,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopedLinkKind {
    Report,
    Thought,
    Reason,
    Question,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeAttachment {
    Proven,
    /// The marker is in this scope, but it can attach inside the embedded question.
    Ambiguous,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopedAdjunctKind {
    Time,
    Purpose,
    Context,
    Complement,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedAdjunct {
    pub kind: ScopedAdjunctKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedAlternative {
    pub nominal: Span,
    pub context: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedLink {
    pub kind: ScopedLinkKind,
    pub connector: Option<Span>,
    pub clause: Box<ScopedClause>,
    pub attachment: ScopeAttachment,
}

/// One locally scoped predicate. Spans count source Unicode scalars.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedClause {
    pub span: Span,
    pub subject: Span,
    pub predicate: Span,
    pub action: Span,
    pub lemma: String,
    pub mode: RoleMode,
    /// Negation attached to this predicate, such as "did not check".
    pub negative: bool,
    /// An explicit negative determiner on the subject, such as "no airport".
    pub subject_negation: Option<Span>,
    pub voice: ScopedVoice,
    pub actor: Option<Span>,
    /// The affected nominal or the complement of a property predicate.
    pub affected: Option<Span>,
    pub adjuncts: Vec<ScopedAdjunct>,
    pub links: Vec<ScopedLink>,
    pub alternative: Option<ScopedAlternative>,
}

/// Extracts a complete nested scope without asserting embedded propositions as facts.
pub fn analyze_english_scope(source: &str) -> Option<ScopedClause> {
    let mut words = tokenize_bounded(source, 72)?;
    if !words
        .iter()
        .any(|word| matches!(word.lower.as_str(), "that" | "because" | "if"))
    {
        return None;
    }
    for word in &mut words {
        // Local lexical evidence for this grammar leaves document analysis unchanged.
        match word.lower.as_str() {
            "autopilot" if word.lex.upos_mask == 0 => word.lex.decided_upos = Some(Upos::Noun),
            "lying" if word.is(Upos::Verb) && word.lex.lemma.is_none() => {
                word.lex.lemma = Some("lie".to_owned())
            }
            _ => {}
        }
    }
    let clause = analyze(&words, 5)?;
    (!clause.links.is_empty()).then_some(clause)
}

pub(crate) fn translate(source: &str, sentence: Span, locks: &SpanLockTable) -> Option<String> {
    render::render(source, sentence, locks, &analyze_english_scope(source)?)
}

fn analyze(words: &[Word<'_>], budget: u8) -> Option<ScopedClause> {
    let budget = budget.checked_sub(1)?;
    let (clause, front) = front_times(words)?;
    let mut candidates = (1..clause.len()).filter_map(|start| analyze_at(clause, start, budget));
    let mut node = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    node.span = envelope(words);
    node.adjuncts.splice(0..0, front);
    Some(node)
}

fn analyze_at(words: &[Word<'_>], start: usize, budget: u8) -> Option<ScopedClause> {
    let subject = nominal(&words[..start])?;
    let subject_span = envelope(&words[..start]);
    let mut node = if let Some(proof) = finite(words, start, subject.agreement) {
        let action = words[proof.end - 1].span;
        let end = proof.end;
        let mut node = ScopedClause {
            span: envelope(words),
            subject: subject_span,
            predicate: envelope(&words[start..end]),
            action,
            lemma: proof.lemma,
            mode: proof.mode,
            negative: proof.negative,
            subject_negation: negative_determiner(&words[..start]),
            voice: match proof.voice {
                RoleVoice::Active => ScopedVoice::Active,
                RoleVoice::Passive => ScopedVoice::Passive,
            },
            actor: (proof.voice == RoleVoice::Active
                && (subject.human_or_organization || subject.head == "pilot"))
                .then_some(subject_span),
            affected: None,
            adjuncts: Vec::new(),
            links: Vec::new(),
            alternative: None,
        };
        let tail = &words[end..];
        if let Some(link) = content(&node, tail, budget) {
            node.links.push(link);
            return Some(node);
        }
        let (arguments, reason) = separate_reason(tail);
        if is_question_verb(&node.lemma) && arguments.first().is_some_and(|w| w.lower == "if") {
            node.links.push(ScopedLink {
                kind: ScopedLinkKind::Question,
                connector: Some(arguments[0].span),
                clause: Box::new(analyze(&arguments[1..], budget)?),
                attachment: ScopeAttachment::Proven,
            });
        } else {
            fill_arguments(&mut node, arguments)?;
        }
        if let Some((marker, rest)) = reason {
            let attachment = if node
                .links
                .iter()
                .any(|link| link.kind == ScopedLinkKind::Question)
            {
                ScopeAttachment::Ambiguous
            } else {
                ScopeAttachment::Proven
            };
            node.links.push(ScopedLink {
                kind: ScopedLinkKind::Reason,
                connector: Some(marker),
                clause: Box::new(analyze(rest, budget)?),
                attachment,
            });
        }
        node
    } else {
        let (tail, reason) = separate_reason(&words[start..]);
        let mut node = finite_property(subject_span, subject.agreement, tail)?;
        node.subject_negation = negative_determiner(&words[..start]);
        if let Some((marker, rest)) = reason {
            node.links.push(ScopedLink {
                kind: ScopedLinkKind::Reason,
                connector: Some(marker),
                clause: Box::new(analyze(rest, budget)?),
                attachment: ScopeAttachment::Proven,
            });
        }
        node
    };
    node.span = envelope(words);
    Some(node)
}

fn negative_determiner(words: &[Word<'_>]) -> Option<Span> {
    words
        .first()
        .filter(|word| word.lower == "no")
        .map(|word| word.span)
}

fn finite(words: &[Word<'_>], start: usize, agreement: Agreement) -> Option<Predicate> {
    if let Some(proof) = predicate(words, start, agreement, false) {
        return Some(proof);
    }
    let word = words.get(start)?;
    if word.possessive {
        return None;
    }
    // Common irregular past forms that the simple-clause parser deliberately leaves out.
    let canonical = match word.lower.as_str() {
        "aborted" => "abort", // Regular form of a verb absent from the base lexicon.
        "thought" => verb_lemma("think")?,
        "said" => verb_lemma("say")?,
        "knew" => verb_lemma("know")?,
        "wrote" => verb_lemma("write")?,
        _ => return None,
    };
    Some(Predicate {
        end: start + 1,
        mode: RoleMode::Past,
        voice: RoleVoice::Active,
        negative: false,
        lemma: canonical.to_owned(),
    })
}

fn content(node: &ScopedClause, tail: &[Word<'_>], budget: u8) -> Option<ScopedLink> {
    if node.voice != ScopedVoice::Active {
        return None;
    }
    let kind = match node.lemma.as_str() {
        "say" | "state" | "report" | "respond" | "write" | "explain" | "claim" | "note" => {
            ScopedLinkKind::Report
        }
        "think" | "believe" | "suppose" | "consider" | "assume" => ScopedLinkKind::Thought,
        _ => return None,
    };
    let (first, after) = tail.split_first()?;
    let (connector, clause) = if first.lower == "that" {
        let clause = match after {
            [comma, body @ ..] if comma.lower == "," && body.first().is_some_and(time_marker) => {
                body
            }
            body => body,
        };
        (Some(first.span), analyze(clause, budget)?)
    } else if kind == ScopedLinkKind::Thought && budget > 0 {
        (None, analyze(tail, budget).or_else(|| comparison(tail))?)
    } else {
        return None;
    };
    Some(ScopedLink {
        kind,
        connector,
        clause: Box::new(clause),
        attachment: ScopeAttachment::Proven,
    })
}

fn is_question_verb(lemma: &str) -> bool {
    matches!(
        lemma,
        "know" | "wonder" | "ask" | "check" | "determine" | "decide"
    )
}

type Reason<'a> = Option<(Span, &'a [Word<'a>])>;

fn separate_reason<'a>(words: &'a [Word<'a>]) -> (&'a [Word<'a>], Reason<'a>) {
    let Some(index) = words.iter().position(|word| word.lower == "because") else {
        return (words, None);
    };
    let (before, after) = words.split_at(index);
    let before = match before {
        [rest @ .., comma] if comma.lower == "," => rest,
        words => words,
    };
    (before, Some((after[0].span, &after[1..])))
}

fn fill_arguments(node: &mut ScopedClause, words: &[Word<'_>]) -> Option<()> {
    if node.voice == ScopedVoice::Passive {
        let pass = passive_tail(words)?;
        node.actor = pass.actor;
        node.affected = Some(node.subject);
        node.adjuncts = pass
            .adjuncts
            .into_iter()
            .map(|entry| {
                let mut adjunct = scoped_adjunct(entry);
                if adjunct.kind == ScopedAdjunctKind::Purpose
                    && matches!(
                        node.lemma.as_str(),
                        "authorize" | "allow" | "permit" | "require" | "order" | "instruct"
                    )
                {
                    adjunct.kind = ScopedAdjunctKind::Complement;
                }
                adjunct
            })
            .collect();
    } else if let Some((object, adjuncts)) = active_tail(words) {
        let after = &words[object.end..];
        node.affected = Some(envelope(&words[object]));
        node.adjuncts = adjuncts.into_iter().map(scoped_adjunct).collect();
        if let ([one], [prep, phrase @ ..]) = (node.adjuncts.as_mut_slice(), after)
            && prep.lower == "for"
            && phrase.last().is_some_and(|word| {
                matches!(
                    word.lower.as_str(),
                    "landing" | "training" | "testing" | "inspection" | "repair"
                )
            })
            && nominal(phrase).is_some()
        {
            one.kind = ScopedAdjunctKind::Purpose;
        }
    } else if matches!(
        node.lemma.as_str(),
        "lie" | "arrive" | "leave" | "wait" | "land" | "sleep" | "depart"
    ) {
        node.adjuncts = additions(words)?.into_iter().map(scoped_adjunct).collect();
    } else {
        return None;
    }
    Some(())
}

fn scoped_adjunct(adjunct: RoleAdjunct) -> ScopedAdjunct {
    let kind = match adjunct.kind {
        RoleAdjunctKind::Time => ScopedAdjunctKind::Time,
        RoleAdjunctKind::Purpose => ScopedAdjunctKind::Purpose,
        _ => ScopedAdjunctKind::Context,
    };
    ScopedAdjunct {
        kind,
        span: adjunct.span,
    }
}

fn finite_property(
    subject: Span,
    agreement: Agreement,
    words: &[Word<'_>],
) -> Option<ScopedClause> {
    let (be, tail) = words.split_first()?;
    let mode = match be.lower.as_str() {
        "is" if agreement != Agreement::Other => RoleMode::Present,
        "are" if agreement != Agreement::Singular => RoleMode::Present,
        "was" if agreement != Agreement::Other => RoleMode::Past,
        "were" if agreement != Agreement::Singular => RoleMode::Past,
        _ => return None,
    };
    let negative = tail.first().is_some_and(|word| word.lower == "not");
    let complement = &tail[usize::from(negative)..];
    let (action, lemma, affected) = match complement {
        [property] if property.is(Upos::Adj) => (property.span, property.lower.clone(), None),
        [prep, phrase @ ..]
            if matches!(
                prep.lower.as_str(),
                "within" | "outside" | "near" | "at" | "in"
            ) && (nominal(phrase).is_some() || measure_nominal(phrase)) =>
        {
            (be.span, "be".into(), Some(envelope(complement)))
        }
        _ => return None,
    };
    Some(ScopedClause {
        span: envelope(words),
        subject,
        predicate: envelope(words),
        action,
        lemma,
        mode,
        negative,
        subject_negation: None,
        voice: ScopedVoice::Property,
        actor: None,
        affected,
        adjuncts: Vec::new(),
        links: Vec::new(),
        alternative: None,
    })
}

fn measure_nominal(words: &[Word<'_>]) -> bool {
    // A gerund before a measure noun can specify the activity being measured.
    matches!(words, [activity, unit]
        if gerund(activity)
        && unit.noun()
        && matches!(unit.lower.as_str(), "distance" | "range" | "time" | "duration"))
}

fn time_marker(word: &Word<'_>) -> bool {
    matches!(word.lower.as_str(), "during" | "before" | "after")
}

fn time_nominal(words: &[Word<'_>]) -> bool {
    if nominal(words).is_some() {
        return true;
    }
    matches!(words, [event @ .., the, index, unit]
        if the.lower == "the"
        && matches!(index.lower.as_str(), "following" | "previous" | "next" | "same")
        && matches!(unit.lower.as_str(), "hour" | "day" | "week" | "month" | "year")
        && nominal(event).is_some())
}

fn front_times<'a>(mut words: &'a [Word<'a>]) -> Option<(&'a [Word<'a>], Vec<ScopedAdjunct>)> {
    let mut times = Vec::new();
    while let Some((marker, after)) = words.split_first() {
        if !time_marker(marker) {
            break;
        }
        let comma = after.iter().position(|word| word.lower == ",")?;
        if !time_nominal(&after[..comma]) {
            return None;
        }
        times.push(ScopedAdjunct {
            kind: ScopedAdjunctKind::Time,
            span: envelope(&words[..=comma]),
        });
        words = &after[comma + 1..];
    }
    Some((words, times))
}

fn comparison(words: &[Word<'_>]) -> Option<ScopedClause> {
    let to = words.iter().position(|word| word.lower == "to")?;
    let head = &words[..to];
    nominal(head)?;
    let [to_word, be, the, same, after, tail @ ..] = &words[to..] else {
        return None;
    };
    if to_word.lower != "to"
        || be.lower != "be"
        || the.lower != "the"
        || same.lower != "same"
        || after.lower != "after"
    {
        return None;
    }
    let comma = tail.iter().position(|word| word.lower == ",")?;
    let [instead, of, alternate @ ..] = &tail[comma + 1..] else {
        return None;
    };
    if instead.lower != "instead" || of.lower != "of" || !time_nominal(&tail[..comma]) {
        return None;
    }
    let split = alternate.iter().position(|word| word.lower == "after")?;
    let (other, context) = alternate.split_at(split);
    nominal(other)?;
    after_event(context)?;
    Some(ScopedClause {
        span: envelope(words),
        subject: envelope(head),
        predicate: envelope(&words[to..to + 4]),
        action: same.span,
        lemma: "same".into(),
        mode: RoleMode::Present,
        negative: false,
        subject_negation: negative_determiner(head),
        voice: ScopedVoice::Property,
        actor: None,
        affected: None,
        adjuncts: vec![ScopedAdjunct {
            kind: ScopedAdjunctKind::Time,
            span: envelope(&words[to + 4..to + 5 + comma]),
        }],
        links: Vec::new(),
        alternative: Some(ScopedAlternative {
            nominal: envelope(other),
            context: envelope(context),
        }),
    })
}

fn gerund(word: &Word<'_>) -> bool {
    !word.possessive
        && word.lower.ends_with("ing")
        && word.lex.lemma.as_deref().and_then(verb_lemma).is_some()
}

fn after_event(words: &[Word<'_>]) -> Option<()> {
    let [after, action, rest @ ..] = words else {
        return None;
    };
    if after.lower != "after" || !gerund(action) {
        return None;
    }
    let next_time = rest
        .iter()
        .position(|word| word.lower == "after")
        .unwrap_or(rest.len());
    let action_tail = &rest[..next_time];
    if active_tail(action_tail).is_none() {
        let at = action_tail
            .iter()
            .position(|word| matches!(word.lower.as_str(), "in" | "on" | "at"))?;
        nominal(&action_tail[..at])?;
        nominal(&action_tail[at + 1..])?;
    }
    if let [_, time @ ..] = &rest[next_time..]
        && !time_nominal(time)
    {
        return None;
    }
    Some(())
}
