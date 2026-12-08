//! Complete source roles for supported English clauses and finite complements.

pub(crate) mod action_sequence;
pub(crate) mod agency_output;
pub(crate) mod attributed;
pub(crate) mod cause;
pub(crate) mod compensation;
mod complement;
pub(crate) mod conditional;
mod coordinated_passive;
pub(crate) mod coordination;
pub(crate) mod event_time;
pub(crate) mod grounded;
pub(crate) mod locative_relative;
pub use locative_relative::{
    CopularRelative, ExcludedLocations, PlaceCondition, RelativeAction,
    analyze_english_copular_location_relative,
};
pub(crate) mod modal_limits;
pub(crate) mod movement;
pub use movement::{
    EntryRoles, PassiveDestinationRoles, TransportByRoles, analyze_entry_examples,
    analyze_passive_destination, analyze_transport_by,
};
pub(crate) mod nominal_roles;
pub(crate) mod project_passives;
pub(crate) mod question;
pub(crate) mod receipt_deadline;
pub(crate) mod recommendation;
pub(crate) mod relative_scope;
mod requirement;
pub(crate) mod scoped;
pub(crate) mod shared;
pub(crate) mod shared_passive;
pub(crate) mod statistical_source;
pub(crate) mod transfer;
pub(crate) mod translate;
pub(crate) mod written_style;

pub use attributed::{AttributedRoles, AttributionKind, analyze_english_attribution};
pub use complement::{EmbeddedClause, EmbeddedMode, EmbeddedVoice, FiniteComplement};
pub use conditional::{Conditional, ConditionalPlacement, split_english_conditional};
pub use event_time::{
    CalendarDate, EnglishEventTime, EventDate, LeadTimeRoles, OnsetRoles, ReferenceKind,
    RelativeBound, Unit, analyze_english_event_time,
};
pub use grounded::{
    GroundedAdjunct, GroundedCondition, GroundedKind, GroundedRoles, analyze_grounded_english,
};
pub use nominal_roles::{
    CoordinatedEvent, NominalGroup, NominalModifier, NominalModifierKind, NominalPhrase,
    NominalTimeScope, PurposeAction, Quantity, analyze_coordinated_event, analyze_english_nominal,
};
pub use question::{
    Question, QuestionAdjunct, QuestionAdjunctKind, QuestionChoice, QuestionKind,
    analyze_english_question,
};
pub use recommendation::{
    EquipmentRecommendation, Reason, Recommendation, analyze_english_recommendation,
};
pub use scoped::{
    ScopeAttachment, ScopedAdjunct, ScopedAdjunctKind, ScopedAlternative, ScopedClause, ScopedLink,
    ScopedLinkKind, ScopedVoice, analyze_english_scope,
};
pub use shared::{SharedRoles, analyze_shared_subject};
pub use transfer::{TransferCondition, TransferRelative, TransferRoles, analyze_english_transfer};

use std::ops::Range;

use faberline_nlp::Span;
use faberline_nlp::doc::Upos;
use faberline_nlp::lexicon::{LexTokenAnalysis, SemanticClass, en::analyze_en_token, lookup_en};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleVoice {
    Active,
    Passive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleMode {
    Present,
    Past,
    May,
    Can,
    Will,
    Must,
    Should,
    Shall,
    PresentPerfect,
    PastPerfect,
    PresentProgressive,
    PastProgressive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleAdjunctKind {
    Time,
    Deadline,
    Means,
    Context,
    Purpose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleAdjunct {
    pub kind: RoleAdjunctKind,
    pub span: Span,
}

/// Contiguous roles in one English sentence. Spans use original Unicode scalar offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnglishRoles {
    /// The grammatical subject, including its modifiers.
    pub subject: Span,
    /// The whole finite predicate, including written auxiliaries and negation.
    pub predicate: Span,
    /// The lexical verb within the predicate.
    pub action: Span,
    /// The expressed agent for a known person or organization.
    /// Inanimate grammatical subjects stay available in `subject`.
    pub actor: Option<Span>,
    /// The direct object of an active sentence or the subject of a passive sentence.
    pub affected: Span,
    pub mode: RoleMode,
    pub voice: RoleVoice,
    pub negative: bool,
    pub lemma: String,
    /// All other phrases recognized as part of the clause.
    pub adjuncts: Vec<RoleAdjunct>,
}

/// Extracts complete roles from one supported English clause independent of the target lexicon.
pub fn analyze_english_roles(source: &str) -> Option<EnglishRoles> {
    analyze_english_clause(source).map(|(roles, _)| roles)
}

/// Returns the main roles and the complete embedded question or relative clause.
pub fn analyze_english_complement(source: &str) -> Option<(EnglishRoles, FiniteComplement)> {
    let (roles, complement) = analyze_english_clause(source)?;
    Some((roles, complement?))
}

pub(super) fn analyze_english_clause(
    source: &str,
) -> Option<(EnglishRoles, Option<FiniteComplement>)> {
    let words = tokenize(source)?;
    let (front, clause) = match words.as_slice() {
        [time, comma, clause @ ..]
            if matches!(time.lower.as_str(), "today" | "yesterday" | "currently")
                && comma.lower == "," =>
        {
            (Some(adjunct(RoleAdjunctKind::Time, &words[..2])), clause)
        }
        [first, ..] if first.lower == "to" => {
            let comma = words.iter().position(|word| word.lower == ",")?;
            let prefix = &words[..comma];
            if !purpose(prefix) {
                return None;
            }
            (
                Some(adjunct(RoleAdjunctKind::Purpose, prefix)),
                &words[comma + 1..],
            )
        }
        clause => (None, clause),
    };
    let mut candidates = (1..clause.len()).filter_map(|start| parse(clause, start));
    let (mut roles, complement) = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    if let Some(front) = front {
        if front.kind == RoleAdjunctKind::Purpose && complement.is_none() {
            return None;
        }
        roles.adjuncts.insert(0, front);
    }
    Some((roles, complement))
}

pub(super) fn part(source: &str, span: Span) -> Option<&str> {
    let length = span.end_char.checked_sub(span.start_char)?;
    let mut offsets = source
        .char_indices()
        .map(|(offset, _)| offset)
        .chain(std::iter::once(source.len()));
    let start = offsets.nth(span.start_char)?;
    let end = if length == 0 {
        start
    } else {
        offsets.nth(length - 1)?
    };
    source.get(start..end)
}

struct Word<'a> {
    original: &'a str,
    lower: String,
    lex: LexTokenAnalysis,
    possessive: bool,
    span: Span,
}

impl Word<'_> {
    fn is(&self, tag: Upos) -> bool {
        self.lex.decided_upos == Some(tag) || self.lex.upos_candidates.contains(&tag)
    }

    fn number(&self) -> bool {
        self.lower.bytes().all(|byte| byte.is_ascii_digit())
    }

    fn noun(&self) -> bool {
        !self.possessive && self.nominal_shape()
    }

    fn nominal_shape(&self) -> bool {
        !reserved(&self.lower)
            && (self.is(Upos::Noun)
                || self.is(Upos::Propn)
                || (self.lex.upos_mask == 0
                    && self.lower.len() > 1
                    && self.original.as_bytes()[0].is_ascii_uppercase()
                    && self
                        .lower
                        .strip_suffix("'s")
                        .unwrap_or(&self.lower)
                        .bytes()
                        .all(|b| b.is_ascii_alphabetic())))
    }

    fn modifier(&self) -> bool {
        if self.lower == "other" {
            return true;
        }
        if reserved(&self.lower) {
            return false;
        }
        self.nominal_shape()
            || (!self.possessive && self.is(Upos::Adj))
            || self.number()
            || self.lower.split_once('-').is_some_and(|(left, right)| {
                let right = analyze_en_token(right);
                lookup_en(left).is_some()
                    && (right.decided_upos == Some(Upos::Adj)
                        || right.upos_candidates.contains(&Upos::Adj)
                        || right.lemma.as_deref().and_then(verb_lemma).is_some())
            })
    }
}

fn tokenize(source: &str) -> Option<Vec<Word<'_>>> {
    tokenize_bounded(source, 48)
}

fn tokenize_bounded(source: &str, limit: usize) -> Option<Vec<Word<'_>>> {
    tokenize_forms(source, limit, false)
}

fn tokenize_with_negation(source: &str, limit: usize) -> Option<Vec<Word<'_>>> {
    tokenize_forms(source, limit, true)
}

fn tokenize_forms(
    source: &str,
    limit: usize,
    allow_contracted_negation: bool,
) -> Option<Vec<Word<'_>>> {
    if source.len() > 512 || source.contains(['\n', '\r']) {
        return None;
    }
    let source = source.trim_end_matches(|c: char| c.is_ascii_whitespace());
    let body = source.strip_suffix('.').unwrap_or(source);
    // Apostrophes may occupy several UTF-8 bytes, but role spans count characters.
    let end_of_body = body.chars().count();
    let mut chars = body.char_indices().enumerate().peekable();
    let mut words = Vec::new();
    while let Some((start_char, (start_byte, first))) = chars.next() {
        if first.is_ascii_whitespace() {
            continue;
        }
        let mut possessive = false;
        let mut contracted_negation = false;
        if first != ',' {
            if !first.is_ascii_alphanumeric() {
                return None;
            }
            while chars
                .next_if(|(_, (_, c))| c.is_ascii_alphanumeric() || *c == '-')
                .is_some()
            {}
        }
        let stem_end = chars.peek().map_or(body.len(), |(_, (byte, _))| *byte);
        let stem = &body[start_byte..stem_end];
        if first != ','
            && chars
                .next_if(|(_, (_, c))| matches!(c, '\'' | '’'))
                .is_some()
        {
            if !stem.ends_with(|c: char| c.is_ascii_alphabetic()) {
                return None;
            }
            match chars.next()?.1.1 {
                's' | 'S' => possessive = true,
                't' | 'T'
                    if allow_contracted_negation
                        && ["don", "doesn", "didn"]
                            .iter()
                            .any(|base| stem.eq_ignore_ascii_case(base)) =>
                {
                    contracted_negation = true;
                }
                _ => return None,
            }
        }
        let (end_char, end_byte) = match chars.peek() {
            Some(&(index, (byte, c))) if first == ',' || c.is_ascii_whitespace() || c == ',' => {
                (index, byte)
            }
            None => (end_of_body, body.len()),
            _ => return None,
        };
        if stem.ends_with('-') {
            return None;
        }
        words.push(Word {
            original: &body[start_byte..end_byte],
            lower: if possessive {
                format!("{}'s", stem.to_ascii_lowercase())
            } else if contracted_negation {
                format!("{}'t", stem.to_ascii_lowercase())
            } else {
                stem.to_ascii_lowercase()
            },
            lex: analyze_en_token(stem),
            possessive,
            span: Span {
                start_char,
                end_char,
            },
        });
    }
    (!words.is_empty() && words.len() <= limit).then_some(words)
}

fn envelope(words: &[Word<'_>]) -> Span {
    Span {
        start_char: words[0].span.start_char,
        end_char: words[words.len() - 1].span.end_char,
    }
}

fn reserved(word: &str) -> bool {
    matches!(
        word,
        "," | "and"
            | "or"
            | "by"
            | "to"
            | "of"
            | "in"
            | "on"
            | "for"
            | "not"
            | "as"
            | "if"
            | "when"
            | "while"
            | "where"
            | "under"
            | "than"
            | "how"
            | "before"
            | "after"
            | "which"
            | "who"
            | "whom"
            | "whether"
            | "through"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "must"
            | "can"
            | "cannot"
            | "could"
            | "will"
            | "may"
            | "should"
            | "shall"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
    ) || determiner(word)
}

fn determiner(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "the"
            | "this"
            | "that"
            | "these"
            | "those"
            | "each"
            | "every"
            | "some"
            | "all"
            | "both"
            | "no"
            | "my"
            | "your"
            | "his"
            | "her"
            | "its"
            | "our"
            | "their"
            | "other"
            | "such"
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Agreement {
    Singular,
    Other,
    Unknown,
}

#[derive(Clone, Copy)]
struct Nominal<'a> {
    head: &'a str,
    agreement: Agreement,
    human_or_organization: bool,
}

fn human_label(word: &str) -> bool {
    matches!(
        word,
        "agency"
            | "ambassador"
            | "applicant"
            | "authority"
            | "astronaut"
            | "board"
            | "bureau"
            | "chair"
            | "committee"
            | "company"
            | "congress"
            | "council"
            | "court"
            | "director"
            | "employee"
            | "expert"
            | "government"
            | "office"
            | "officer"
            | "operator"
            | "person"
            | "people"
            | "personnel"
            | "president"
            | "researcher"
            | "scientist"
            | "secretary"
            | "staff"
            | "team"
            | "worker"
    )
}

fn basic_nominal<'a>(words: &'a [Word<'_>]) -> Option<Nominal<'a>> {
    let first = &words.first()?.lower;
    if words.len() == 1 {
        let agreement = match first.as_str() {
            "he" | "she" | "it" | "him" | "her" => Some(Agreement::Singular),
            "i" | "me" | "you" | "we" | "us" | "they" | "them" => Some(Agreement::Other),
            _ => None,
        };
        if let Some(agreement) = agreement {
            return Some(Nominal {
                head: first,
                agreement,
                human_or_organization: *first != "it",
            });
        }
    }
    let determined = determiner(first);
    let body = &words[usize::from(determined)..];
    let (head, modifiers) = body.split_last()?;
    let head = if head.number() {
        let (noun, rest) = modifiers.split_last()?;
        if !rest.iter().all(Word::modifier) {
            return None;
        }
        noun
    } else {
        if !modifiers.iter().all(Word::modifier) {
            return None;
        }
        head
    };
    if !head.noun() {
        return None;
    }
    let plural = head.lower.ends_with('s')
        && !["ss", "is", "us"]
            .iter()
            .any(|ending| head.lower.ends_with(ending));
    let agreement = match first.as_str() {
        "a" | "an" | "this" | "that" | "each" | "every" => Agreement::Singular,
        "these" | "those" | "both" => Agreement::Other,
        _ if plural => Agreement::Other,
        _ => Agreement::Unknown,
    };
    let known_actor = |word: &Word<'_>| {
        matches!(
            word.lex.sem_class,
            Some(SemanticClass::Person | SemanticClass::Organization)
        ) || human_label(word.lex.lemma.as_deref().unwrap_or(&word.lower))
            || word.original == "NASA"
    };
    let named = body
        .iter()
        .all(|word| word.original.as_bytes()[0].is_ascii_uppercase());
    let agency_suffix = matches!(
        head.lower.as_str(),
        "service" | "administration" | "commission" | "institute"
    );
    let human_or_organization = known_actor(head)
        || (named && (body.iter().any(known_actor) || (agency_suffix && body.len() > 1)));
    Some(Nominal {
        head: head.lex.lemma.as_deref().unwrap_or(&head.lower),
        agreement,
        human_or_organization,
    })
}

fn takes_to(head: &str) -> bool {
    matches!(
        head,
        "answer" | "letter" | "reply" | "request" | "response" | "answers" | "damage"
    )
}

fn nominal_unit<'a>(words: &'a [Word<'_>]) -> Option<Nominal<'a>> {
    let Some(prep) = words
        .iter()
        .position(|word| matches!(word.lower.as_str(), "to" | "of"))
    else {
        return basic_nominal(words);
    };
    let nominal = basic_nominal(&words[..prep])?;
    let attaches = words[prep].lower == "of" || takes_to(nominal.head);
    if !attaches {
        return None;
    }
    basic_nominal(&words[prep + 1..])?;
    Some(nominal)
}

fn nominal<'a>(words: &'a [Word<'_>]) -> Option<Nominal<'a>> {
    if let Some(to) = words.iter().position(|word| word.lower == "to")
        && let Some(head) = basic_nominal(&words[..to])
        && takes_to(head.head)
    {
        // The two nouns after "to" can both modify the same head ("damage to A and B").
        coordinated(&words[to + 1..], basic_nominal)?;
        return Some(head);
    }
    coordinated(words, nominal_unit)
}

fn coordinated<'a>(
    words: &'a [Word<'_>],
    unit: impl Fn(&'a [Word<'_>]) -> Option<Nominal<'a>>,
) -> Option<Nominal<'a>> {
    let Some(join) = words
        .iter()
        .position(|word| matches!(word.lower.as_str(), "and" | "or"))
    else {
        return unit(words);
    };
    let first = unit(&words[..join])?;
    let second = unit(&words[join + 1..])?;
    let agreement = if words[join].lower == "and" {
        Agreement::Other
    } else if first.agreement == second.agreement {
        first.agreement
    } else {
        Agreement::Unknown
    };
    Some(Nominal {
        head: second.head,
        agreement,
        human_or_organization: first.human_or_organization && second.human_or_organization,
    })
}

fn verb_lemma(surface: &str) -> Option<&str> {
    lookup_en(surface)
        .is_some_and(|entry| {
            (entry.decided_upos == Some(Upos::Verb) || entry.upos_candidates.contains(&Upos::Verb))
                && entry.lemma.as_deref().is_none_or(|lemma| lemma == surface)
        })
        .then_some(surface)
}

fn third_person(word: &str) -> Option<String> {
    if let Some(prefix) = word.strip_suffix("ies") {
        let candidate = format!("{prefix}y");
        if verb_lemma(&candidate).is_some() {
            return Some(candidate);
        }
    }
    if let Some(prefix) = word.strip_suffix("es")
        && ["o", "s", "z", "x", "ch", "sh"]
            .iter()
            .any(|ending| prefix.ends_with(ending))
        && verb_lemma(prefix).is_some()
    {
        return Some(prefix.to_owned());
    }
    verb_lemma(word.strip_suffix('s')?).map(str::to_owned)
}

fn inflected(word: &Word<'_>, allow_irregular: bool) -> Option<String> {
    let lemma = word.lex.lemma.as_deref()?;
    if (word.lower.ends_with("ed")
        || (allow_irregular
            && matches!(
                word.lower.as_str(),
                "built"
                    | "chosen"
                    | "done"
                    | "given"
                    | "made"
                    | "read"
                    | "sent"
                    | "shown"
                    | "taken"
                    | "told"
                    | "written"
            )))
        && lemma != word.lower
    {
        return verb_lemma(lemma).map(str::to_owned);
    }
    None
}

/// Check a supported participle in a source slot that already proves voice.
///
/// Some regular participles are absent from the lexicon or are listed only
/// as adjectives. Use regular spelling only for the caller's known verb.
fn takes_participle(word: &Word<'_>, lemma: &str) -> bool {
    if word.possessive {
        return false;
    }
    if inflected(word, true).as_deref() == Some(lemma) {
        return true;
    }
    let stem = if lemma.ends_with('e') {
        word.lower.strip_suffix('d')
    } else {
        word.lower.strip_suffix("ed")
    };
    stem == Some(lemma) && verb_lemma(lemma).is_some()
}

struct Predicate {
    end: usize,
    mode: RoleMode,
    voice: RoleVoice,
    negative: bool,
    lemma: String,
}

fn predicate(
    words: &[Word<'_>],
    start: usize,
    agreement: Agreement,
    allow_could: bool,
) -> Option<Predicate> {
    use RoleMode::*;
    use RoleVoice::*;

    let first = words.get(start)?.lower.as_str();
    let modal = match first {
        "may" => Some(May),
        "can" | "cannot" => Some(Can),
        // The embedded structure records "could" as its own mode.
        "could" if allow_could => Some(Can),
        "will" => Some(Will),
        "must" => Some(Must),
        "should" => Some(Should),
        "shall" => Some(Shall),
        _ => None,
    };
    let following = start + 1;
    let has_not = words.get(following).is_some_and(|word| word.lower == "not");
    if first == "cannot" && has_not {
        return None;
    }

    let after_not = following + usize::from(has_not);
    let (mode, mut action, mut voice, negative) = if let Some(mode) = modal {
        (
            mode,
            following + usize::from(has_not),
            Active,
            has_not || first == "cannot",
        )
    } else {
        match first {
            "is" | "are" | "was" | "were" => {
                let singular = matches!(first, "is" | "was");
                if (singular && agreement == Agreement::Other)
                    || (!singular && agreement == Agreement::Singular)
                {
                    return None;
                }
                let past = matches!(first, "was" | "were");
                let lexical = words.get(after_not)?;
                if !lexical.possessive
                    && lexical.lower.ends_with("ing")
                    && let Some(lemma) = lexical.lex.lemma.as_deref().and_then(verb_lemma)
                    && lemma != lexical.lower
                {
                    return Some(Predicate {
                        end: after_not + 1,
                        mode: if past {
                            PastProgressive
                        } else {
                            PresentProgressive
                        },
                        voice: Active,
                        negative: has_not,
                        lemma: lemma.to_owned(),
                    });
                }
                (
                    if past { Past } else { Present },
                    after_not,
                    Passive,
                    has_not,
                )
            }
            "has" | "have" | "had" => {
                if (first == "has" && agreement == Agreement::Other)
                    || (first == "have" && agreement == Agreement::Singular)
                    || words.get(after_not).is_none_or(|word| word.lower != "been")
                {
                    return None;
                }
                let mode = if first == "had" {
                    PastPerfect
                } else {
                    PresentPerfect
                };
                (mode, after_not + 1, Passive, has_not)
            }
            "do" | "does" | "did" if has_not => {
                let mode = if first == "did" { Past } else { Present };
                (mode, following + 1, Active, true)
            }
            _ => {
                let (mode, lemma) = if let Some(lemma) = inflected(&words[start], false) {
                    (Past, lemma)
                } else if agreement != Agreement::Other
                    && let Some(lemma) = third_person(first)
                {
                    (Present, lemma)
                } else if agreement != Agreement::Singular {
                    (Present, verb_lemma(first)?.to_owned())
                } else {
                    return None;
                };
                return Some(Predicate {
                    end: following,
                    mode,
                    voice: Active,
                    negative: false,
                    lemma,
                });
            }
        }
    };

    if modal.is_some() && words.get(action).is_some_and(|word| word.lower == "be") {
        voice = Passive;
        action += 1;
    }
    let lexical = words.get(action)?;
    let lemma = if voice == Passive {
        inflected(lexical, true)?
    } else {
        verb_lemma(&lexical.lower)?.to_owned()
    };
    Some(Predicate {
        end: action + 1,
        mode,
        voice,
        negative,
        lemma,
    })
}

fn month_number(word: &str) -> Option<usize> {
    [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
    .iter()
    .position(|month| month.eq_ignore_ascii_case(word))
    .map(|index| index + 1)
}

fn calendar_prefix(words: &[Word<'_>]) -> Option<usize> {
    let month = month_number(&words.first()?.lower)?;
    let day: u8 = words.get(1)?.lower.parse().ok()?;
    let year = if words.get(2).is_some_and(|word| word.lower == ",") {
        words.get(3).and_then(|word| {
            (word.original.len() == 4)
                .then(|| word.lower.parse::<u16>().ok())
                .flatten()
        })
    } else {
        None
    };
    let max_day = match month {
        2 if year.is_none_or(|y| y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    (day > 0 && day <= max_day).then_some(if year.is_some() { 4 } else { 2 })
}

fn adjunct(kind: RoleAdjunctKind, words: &[Word<'_>]) -> RoleAdjunct {
    RoleAdjunct {
        kind,
        span: envelope(words),
    }
}

fn purpose(words: &[Word<'_>]) -> bool {
    // Keep the infinitive and its whole object or prepositional complement.
    let [marker, action, rest @ ..] = words else {
        return false;
    };
    marker.lower == "to"
        && verb_lemma(&action.lower).is_some()
        && (nominal(rest).is_some()
            || matches!(rest, [prep, obj @ ..]
                if matches!(prep.lower.as_str(), "in" | "for") && nominal(obj).is_some()))
}

fn additions(words: &[Word<'_>]) -> Option<Vec<RoleAdjunct>> {
    use RoleAdjunctKind::*;
    let mut result = Vec::new();
    let mut rest = words;
    if let Some((on, date)) = rest.split_first()
        && on.lower == "on"
    {
        let length = calendar_prefix(date)? + 1;
        result.push(adjunct(Time, &rest[..length]));
        rest = &rest[length..];
        if let [separator, after @ ..] = rest
            && separator.lower == ","
            && !after.is_empty()
        {
            rest = after;
        }
    }
    match rest {
        [] => {}
        [prep, year] if prep.lower == "in" && year.number() && year.original.len() == 4 => {
            result.push(adjunct(Time, rest));
        }
        _ if purpose(rest) => result.push(adjunct(Purpose, rest)),
        [prep, members @ ..]
            if matches!(
                prep.lower.as_str(),
                "in" | "at" | "to" | "from" | "for" | "with"
            ) && nominal(members).is_some() =>
        {
            result.push(adjunct(Context, rest));
        }
        [prep, date @ ..]
            if matches!(prep.lower.as_str(), "before" | "after")
                && calendar_prefix(date) == Some(date.len()) =>
        {
            result.push(adjunct(Time, rest));
        }
        [marker, ..] if marker.lower == "by" => {
            let (actor, modifier) = by_role(rest)?;
            if actor.is_some() {
                return None;
            }
            result.push(modifier?);
        }
        _ => return None,
    }
    Some(result)
}

fn by_role(words: &[Word<'_>]) -> Option<(Option<Span>, Option<RoleAdjunct>)> {
    use RoleAdjunctKind::*;
    let [marker, tail @ ..] = words else {
        return None;
    };
    if marker.lower != "by" {
        return None;
    }
    if matches!(tail, [item] if matches!(item.lower.as_str(), "phone" | "mail" | "email" | "fax" | "hand" | "post") || item.original == "truck")
    {
        return Some((None, Some(adjunct(Means, words))));
    }
    let deadline = matches!(tail, [day] if matches!(day.lower.as_str(), "monday" | "tuesday" | "wednesday"
            | "thursday" | "friday" | "saturday" | "sunday" | "noon" | "midnight"))
        || matches!(tail, [the, end] if the.lower == "the" && end.lower == "deadline")
        || matches!(tail, [the, application, end] if the.lower == "the" && application.lower == "application" && end.lower == "deadline")
        || calendar_prefix(tail) == Some(tail.len());
    if deadline {
        return Some((None, Some(adjunct(Deadline, words))));
    }
    nominal(tail)?
        .human_or_organization
        .then(|| (Some(envelope(tail)), None))
}

struct PassiveTail {
    actor: Option<Span>,
    adjuncts: Vec<RoleAdjunct>,
}

fn passive_tail(words: &[Word<'_>]) -> Option<PassiveTail> {
    if words.first().is_none_or(|word| word.lower != "by") {
        return Some(PassiveTail {
            actor: None,
            adjuncts: additions(words)?,
        });
    }
    let mut candidates = (2..=words.len()).filter_map(|end| {
        let (actor, modifier) = by_role(&words[..end])?;
        let mut adjuncts = additions(&words[end..])?;
        if let Some(modifier) = modifier {
            adjuncts.insert(0, modifier);
        }
        Some(PassiveTail { actor, adjuncts })
    });
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn active_tail(words: &[Word<'_>]) -> Option<(Range<usize>, Vec<RoleAdjunct>)> {
    let mut candidates = (1..=words.len()).filter_map(|end| {
        let object = nominal(&words[..end])?;
        let tail = &words[end..];
        let attachments = additions(tail)?;
        if takes_to(object.head)
            && tail.first().is_some_and(|word| word.lower == "to")
            && attachments
                .first()
                .is_some_and(|item| item.kind == RoleAdjunctKind::Context)
        {
            return None;
        }
        Some((0..end, attachments))
    });
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn parse(words: &[Word<'_>], start: usize) -> Option<(EnglishRoles, Option<FiniteComplement>)> {
    let subject = nominal(&words[..start])?;
    let verb = predicate(words, start, subject.agreement, false)?;
    let subject_span = envelope(&words[..start]);
    let lexical_word = &words[verb.end - 1];
    let tail = &words[verb.end..];
    let complement = (verb.voice == RoleVoice::Active
        && matches!(
            verb.lemma.as_str(),
            "examine" | "investigate" | "learn" | "research" | "study"
        ))
    .then(|| complement::analyze(tail))
    .flatten();
    let (actor, affected, adjuncts) = if verb.voice == RoleVoice::Active {
        let (affected, items) = if complement.is_some() {
            (0..tail.len(), Vec::new())
        } else {
            active_tail(tail)?
        };
        (
            subject.human_or_organization.then_some(subject_span),
            envelope(&tail[affected]),
            items,
        )
    } else {
        let tail = passive_tail(tail)?;
        // With neither an actor nor an event adjunct, an adjectival participle
        // may describe a state without asserting a passive action.
        if tail.actor.is_none() && tail.adjuncts.is_empty() && lexical_word.is(Upos::Adj) {
            return None;
        }
        (tail.actor, subject_span, tail.adjuncts)
    };
    let roles = EnglishRoles {
        subject: subject_span,
        predicate: envelope(&words[start..verb.end]),
        action: lexical_word.span,
        actor,
        affected,
        mode: verb.mode,
        voice: verb.voice,
        negative: verb.negative,
        lemma: verb.lemma,
        adjuncts,
    };
    Some((roles, complement))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progressive_predicate_distinguishes_aspect_from_voice_and_state() {
        let source = "The officials were not collecting the data.";
        let roles = analyze_english_roles(source).unwrap();
        assert_eq!(roles.mode, RoleMode::PastProgressive);
        assert_eq!(roles.voice, RoleVoice::Active);
        assert!(roles.negative);
        assert_eq!(part(source, roles.predicate), Some("were not collecting"));
        assert_eq!(part(source, roles.affected), Some("the data"));
        for source in [
            "The officials were collecting.",
            "The officials were busy.",
            "They are being appointed by the office.",
        ] {
            assert!(analyze_english_roles(source).is_none(), "{source}");
        }
    }

    #[test]
    fn passive_by_phrase_keeps_distinct_roles_with_unfamiliar_nouns() {
        for (source, expect_actor, kind) in [
            ("The permit was signed by a court officer.", true, None),
            (
                "The document was signed by Friday.",
                false,
                Some(RoleAdjunctKind::Deadline),
            ),
            (
                "The document was signed by hand.",
                false,
                Some(RoleAdjunctKind::Means),
            ),
        ] {
            let roles = analyze_english_roles(source).unwrap();
            assert_eq!(roles.voice, RoleVoice::Passive);
            assert_eq!(roles.actor.is_some(), expect_actor);
            assert_eq!(roles.adjuncts.first().map(|item| item.kind), kind);
            assert_eq!(roles.subject, roles.affected);
        }
    }

    #[test]
    fn expanded_passive_scope_retains_recipient_without_an_actor() {
        let sentence = "The records have been submitted to the committee.";
        let roles = analyze_english_roles(sentence).unwrap();
        let context = roles.adjuncts[0];
        assert_eq!(roles.mode, RoleMode::PresentPerfect);
        assert_eq!(roles.voice, RoleVoice::Passive);
        assert_eq!(roles.actor, None);
        assert_eq!(context.kind, RoleAdjunctKind::Context);
        assert_eq!(
            &sentence[context.span.start_char..context.span.end_char],
            "to the committee"
        );
    }

    #[test]
    fn leaves_unknown_by_phrases_and_uncovered_clauses_unresolved() {
        for source in [
            "The parcel was delivered by a van.",
            "The parcel was delivered by a staff car.",
            "We cannot not replace these records.",
            "The catalogue is under review.",
            "The report was prepared when the hearing ended.",
            "The document was signed by phone and verified by the office.",
        ] {
            assert!(analyze_english_roles(source).is_none(), "{source}");
        }
    }
}
