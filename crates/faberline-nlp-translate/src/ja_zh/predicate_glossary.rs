//! Apply verb glossary terms after the original syntax has supplied the grammar.

use crate::lock::{LockOrigin, LockedSpan, RestoreReport, SpanLockTable};
use crate::schema::{GlossaryKind, TranslateUnknownKind};

use super::{
    Atom, Document, Segment, Span, Token, Upos, build_sentence_atoms, classify_bunsetsu,
    dasu_case_link, household_entry, naide_adverbial, naide_ending, omitted_departure,
    outward_look, physical_goal_head, polarity_contrast, split_ja_atoms, te_help_glossary,
    trip_after_meal,
};

pub(crate) fn kind(lock: &LockedSpan) -> Option<GlossaryKind> {
    match lock.origin {
        LockOrigin::Glossary { kind, .. } if lock.mandatory => Some(kind),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Coverage {
    Stem,
    Complete,
    BeforeRequest,
}

pub(super) struct PredicateTerm {
    verb: Span,
    pub(super) placeholder: String,
    pub(super) coverage: Coverage,
    pub(super) has_affirmation: bool,
    pub(super) has_request: bool,
    pub(super) has_negation: bool,
    pub(super) has_past: bool,
    pub(super) has_result_link: bool,
    /// The term already says "after", so it follows what it acted on.
    pub(super) has_after: bool,
    pub(super) includes_native_object: bool,
    pub(super) has_uncovered_origin_modifier: bool,
}

struct SharedObject {
    verb: usize,
    object: Option<usize>,
    suffix_chars: Option<usize>,
    native_suffix: Option<String>,
}

#[derive(Default)]
pub(crate) struct PredicateTerms {
    terms: Vec<PredicateTerm>,
    polite_joint_stem: Option<Span>,
    question_verb: Option<Span>,
    site: Option<usize>,
    shared_object: Option<SharedObject>,
}

impl PredicateTerms {
    pub(super) fn add_polite_joint_stem(&mut self, verb: Span, lock: &LockedSpan) {
        self.add(verb, lock, Coverage::Stem);
        self.polite_joint_stem = Some(verb);
    }

    pub(super) fn expose_polite_joint_stem(&self, atoms: &mut [Atom]) {
        if let Some(span) = self.polite_joint_stem
            && let Some(stem) = atoms
                .iter_mut()
                .find(|atom| !atom.is_locked && atom.span == span)
        {
            stem.upos = Some(Upos::Verb);
        }
    }

    pub(super) fn add(&mut self, verb: Span, lock: &LockedSpan, coverage: Coverage) {
        let target = lock.replacement.trim();
        let (has_request, action) = request_action(target);
        self.terms.push(PredicateTerm {
            verb,
            placeholder: lock.placeholder.clone(),
            coverage,
            has_affirmation: target.starts_with('有'),
            has_request,
            has_negation: action_has_negation(action),
            has_past: target.ends_with(['了', '過'])
                || target.starts_with(['已', '曾'])
                || target.starts_with("未曾"),
            has_result_link: coverage == Coverage::Complete && target.ends_with('就'),
            has_after: coverage == Coverage::Complete && target.ends_with(['後', '后']),
            includes_native_object: false,
            has_uncovered_origin_modifier: false,
        });
    }

    pub(super) fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub(super) fn verb(&self, atoms: &[Atom]) -> Option<&PredicateTerm> {
        self.terms.iter().find(|term| {
            atoms.iter().any(|atom| {
                !atom.is_locked && atom.upos == Some(Upos::Verb) && atom.span == term.verb
            })
        })
    }

    pub(super) fn is_question(&self, atoms: &[Atom]) -> bool {
        self.question_verb.is_some_and(|verb| {
            atoms
                .iter()
                .any(|atom| atom.upos == Some(Upos::Verb) && !atom.is_locked && atom.span == verb)
        })
    }

    pub(crate) fn restore_terms(
        &self,
        locks: &SpanLockTable,
        masked: &str,
        spans: &mut [Span],
    ) -> RestoreReport {
        let site = self.site.filter(|&index| {
            let term = &locks.locks[index];
            masked.matches(&term.placeholder).count() == 1
                && masked.matches(&format!("在{}", term.placeholder)).count() == 1
        });
        let shared = self.shared_object.as_ref().filter(|plan| {
            let verb = &locks.locks[plan.verb];
            if masked.matches(&verb.placeholder).count() != 1 {
                return false;
            }
            let Some((_, tail)) = masked.split_once(&verb.placeholder) else {
                return false;
            };
            match plan.object {
                Some(index) => {
                    let object = &locks.locks[index];
                    masked.matches(&object.placeholder).count() == 1
                        && tail.trim_start().starts_with(&object.placeholder)
                }
                None => plan
                    .native_suffix
                    .as_ref()
                    .is_some_and(|suffix| tail.starts_with(suffix)),
            }
        });
        if site.is_none() && shared.is_none() {
            return locks.restore_with_spans(masked, spans);
        }
        let mut render = locks.clone();
        if let Some(index) = site {
            render.locks[index].replacement.remove(0);
        }
        if let Some(plan) = shared
            && let Some(index) = plan.object
        {
            render.locks[index].replacement.clear();
        }
        let mut report = render.restore_with_spans(masked, spans);
        if let Some(index) = site
            && let Some(hit) = report.restored.iter_mut().find(|hit| hit.index == index)
        {
            hit.target_span.start_char -= 1;
        }
        if let Some(plan) = shared {
            let verb_end = report
                .restored
                .iter()
                .find(|hit| hit.index == plan.verb)
                .map(|hit| hit.target_span.end_char);
            if let Some(index) = plan.object {
                if let Some(length) = plan.suffix_chars
                    && let Some(end) = verb_end
                    && let Some(object) = report.restored.iter_mut().find(|hit| hit.index == index)
                {
                    // Both source terms match the same already-emitted target object.
                    object.target_span = Span {
                        start_char: end - length,
                        end_char: end,
                    };
                } else {
                    report.restored.retain(|hit| hit.index != index);
                    report.issues.push((
                        TranslateUnknownKind::PlaceholderDropped,
                        locks.locks[index].source_span,
                        "The predicate glossary term includes the object with a different target wording."
                            .to_owned(),
                    ));
                }
            } else if let (Some(end), Some(suffix)) = (verb_end, plan.native_suffix.as_ref()) {
                let start_byte = report
                    .text
                    .char_indices()
                    .nth(end)
                    .map_or(report.text.len(), |(byte, _)| byte);
                if report.text[start_byte..].starts_with(suffix) {
                    let end_byte = start_byte + suffix.len();
                    report.text.replace_range(start_byte..end_byte, "");
                    let suffix_chars = suffix.chars().count();
                    for hit in &mut report.restored {
                        if hit.target_span.start_char >= end + suffix_chars {
                            hit.target_span.start_char -= suffix_chars;
                            hit.target_span.end_char -= suffix_chars;
                        } else if hit.target_span.end_char > end {
                            hit.target_span.end_char -= suffix_chars;
                        }
                    }
                }
            }
        }
        report
    }
}

pub(crate) fn may_restore(text: &str, locks: &SpanLockTable) -> bool {
    !text.contains(['「', '」', '『', '』', '"', '“', '”'])
        && (text.contains(['て', 'で']) || text.contains("ください") || text.contains("ずに"))
        && locks
            .locks
            .iter()
            .any(|lock| kind(lock) == Some(GlossaryKind::DomainTerm))
}

fn through(first: &Atom, last: &Atom) -> Span {
    Span {
        start_char: first.span.start_char,
        end_char: last.span.end_char,
    }
}

/// Each accepted pair uses a single contiguous verb and its own inflection.
fn separate_verbs(
    locks: &SpanLockTable,
    verbs: &[(Span, Span)],
) -> (SpanLockTable, PredicateTerms) {
    let mut render = SpanLockTable::new();
    let mut terms = PredicateTerms::default();
    for lock in &locks.locks {
        let matched = (kind(lock) == Some(GlossaryKind::DomainTerm))
            .then(|| {
                verbs
                    .iter()
                    .find(|(verb, whole)| lock.source_span == *verb || lock.source_span == *whole)
            })
            .flatten();
        if let Some((verb, whole)) = matched {
            let coverage = if lock.source_span == *whole {
                Coverage::Complete
            } else {
                Coverage::Stem
            };
            terms.add(*verb, lock, coverage);
        } else {
            render.locks.push(lock.clone());
        }
    }
    (render, terms)
}

fn connected_verb<'a>(before: &'a [Atom], following: &Atom) -> Option<(&'a Atom, &'a Atom)> {
    let [.., verb, connector] = before else {
        return None;
    };
    let id = verb.doc_tok_idx?;
    (verb.upos == Some(Upos::Verb)
        && matches!(verb.deprel.as_str(), "advcl" | "conj")
        && verb.head == following.doc_tok_idx
        && connector.upos == Some(Upos::Sconj)
        && matches!(connector.surface.as_str(), "て" | "で")
        && connector.deprel == "mark"
        && connector.head == Some(id)
        && verb.span.end_char == connector.span.start_char)
        .then_some((verb, connector))
}

fn simple_past(verb: &Atom, tail: &[Atom]) -> bool {
    let known = match tail {
        [past] => matches!(past.surface.as_str(), "た" | "だ" | "ました"),
        [polite, past] => polite.surface == "まし" && past.surface == "た",
        _ => false,
    };
    known
        && tail[0].span.start_char == verb.span.end_char
        && tail
            .windows(2)
            .all(|w| w[0].span.end_char == w[1].span.start_char)
        && tail.iter().all(|atom| {
            atom.upos == Some(Upos::Aux) && atom.deprel == "aux" && atom.head == verb.doc_tok_idx
        })
}

fn remove_question<'a>(atoms: &'a [Atom], verb: &Atom, punct: Option<&str>) -> (&'a [Atom], bool) {
    if let Some((last, rest)) = atoms.split_last()
        && last.surface == "か"
        && last.upos == Some(Upos::Part)
        && last.deprel == "discourse"
        && last.head == verb.doc_tok_idx
    {
        (rest, true)
    } else {
        (atoms, matches!(punct, Some("？" | "?")))
    }
}

fn object<'a>(atoms: &'a [Atom], verb: &Atom) -> Option<(&'a Atom, &'a Atom)> {
    let id = verb.doc_tok_idx?;
    let mut pairs = atoms.windows(2).filter_map(|pair| {
        let [noun, case] = pair else { return None };
        (noun.head == Some(id)
            && noun.deprel == "obj"
            && case.surface == "を"
            && dasu_case_link(noun, case))
        .then_some((noun, case))
    });
    let matched = pairs.next()?;
    pairs.next().is_none().then_some(matched)
}

enum Argument {
    Object,
    Outside,
    Destination,
    Origin,
    Site,
}

fn keep_arguments(locks: &mut SpanLockTable, arguments: &[(&Atom, &Atom, Argument)]) -> Option<()> {
    for lock in &mut locks.locks {
        let (noun, _, argument) = arguments.iter().find(|(noun, case, _)| {
            lock.source_span == noun.span || lock.source_span == through(noun, case)
        })?;
        let original = kind(lock)?;
        let renderer_kind = match (argument, original) {
            (
                Argument::Destination | Argument::Origin | Argument::Site,
                GlossaryKind::Place | GlossaryKind::DomainTerm,
            ) => GlossaryKind::Place,
            (Argument::Outside, GlossaryKind::Place) => GlossaryKind::Object,
            (
                Argument::Object | Argument::Outside,
                GlossaryKind::Object | GlossaryKind::DomainTerm,
            ) => GlossaryKind::Object,
            _ => return None,
        };
        lock.source_span = noun.span;
        if let LockOrigin::Glossary { kind, .. } = &mut lock.origin {
            *kind = renderer_kind;
        }
    }
    Some(())
}

fn gaze(
    before: &[Atom],
    after: &[Atom],
    punct: Option<&str>,
    doc: &Document,
    locks: &SpanLockTable,
) -> Option<(SpanLockTable, PredicateTerms)> {
    let index = after
        .iter()
        .position(|atom| atom.deprel == "root" && atom.upos == Some(Upos::Verb))?;
    let look = &after[index];
    let (open, connector) = connected_verb(before, look)?;
    let (after, question) = remove_question(after, look, punct);
    if open.lemma.as_deref() != Some("開ける")
        || !simple_past(look, &after[index + 1..])
        || after[..index].iter().any(|atom| atom.deprel == "nsubj")
    {
        return None;
    }
    let (outside, outside_case) = outward_look::outside_case(after, look, doc)?;
    let (window, window_case) = object(before, open)?;
    let (mut render, mut terms) = separate_verbs(
        locks,
        &[
            (open.span, through(open, connector)),
            (look.span, through(look, after.last()?)),
        ],
    );
    keep_arguments(
        &mut render,
        &[
            (window, window_case, Argument::Object),
            (outside, outside_case, Argument::Outside),
        ],
    )?;
    if question {
        terms.question_verb = Some(look.span);
    }
    (!terms.is_empty()).then_some((render, terms))
}

fn meal_contrast(
    sentence: usize,
    before: &[Atom],
    after: &[Atom],
    punct: Option<&str>,
    doc: &Document,
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<(SpanLockTable, PredicateTerms)> {
    let index = after
        .iter()
        .position(|atom| atom.deprel == "root" && atom.upos == Some(Upos::Verb))?;
    let go = &after[index];
    let (meal, connector) = connected_verb(before, go)?;
    let (after, question) = remove_question(after, go, punct);
    let (render, mut terms) = separate_verbs(
        locks,
        &[
            (meal.span, through(meal, connector)),
            (go.span, through(go, after.last()?)),
        ],
    );
    if terms.is_empty() {
        return None;
    }
    let (render, _) =
        polarity_contrast::render_topics(sentence, before, after, doc, chars, &render)?;
    if question {
        terms.question_verb = Some(go.span);
    }
    Some((render, terms))
}

fn linked_destination(
    sentence: usize,
    before: &[Atom],
    after: &[Atom],
    punct: Option<&str>,
    doc: &Document,
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<(SpanLockTable, PredicateTerms)> {
    let [place, case, go, tail @ ..] = after else {
        return None;
    };
    if go.deprel != "root"
        || !matches!(case.surface.as_str(), "に" | "へ")
        || !dasu_case_link(place, case)
        || !simple_past(go, tail)
    {
        return None;
    }
    let goal = go.doc_tok_idx?;
    let household = match go.lemma.as_deref() {
        Some("行く")
            if physical_goal_head(&classify_bunsetsu(
                vec![place.clone(), case.clone()],
                doc,
                sentence,
            )) == Some(goal) =>
        {
            false
        }
        Some("入る")
            if place.surface == "家"
                && case.surface == "に"
                && place.deprel == "obl"
                && place.head == Some(goal)
                && household_entry::allows_physical_entry(
                    doc,
                    chars,
                    goal,
                    household_entry::EntryUse::CallerDestination,
                ) =>
        {
            true
        }
        _ => return None,
    };
    let (eat, connector) = if let Some((eat, _, connector)) = naide_ending(before) {
        let omission = naide_adverbial(before, after, punct, chars)?;
        if !omission.past || !omission.join_unstated_subject || eat.head != go.doc_tok_idx {
            return None;
        }
        (eat, connector)
    } else {
        if household {
            return None;
        }
        trip_after_meal::prior_meal(before, after, doc, chars)?;
        connected_verb(before, go)?
    };
    let (meal, marker) = object(before, eat)?;
    if (household && eat.lemma.as_deref() != Some("脱ぐ"))
        || (!household
            && (eat.lemma.as_deref() != Some("食べる")
                || !trip_after_meal::is_meal_noun(
                    chars.get(meal.span.start_char..meal.span.end_char)?,
                )))
    {
        return None;
    }
    let (mut render, terms) = separate_verbs(
        locks,
        &[
            (eat.span, through(eat, connector)),
            (go.span, through(go, after.last()?)),
        ],
    );
    keep_arguments(
        &mut render,
        &[
            (meal, marker, Argument::Object),
            (place, case, Argument::Destination),
        ],
    )?;
    (!terms.is_empty()).then_some((render, terms))
}

/// Separate the caller's request phrase before checking the action's polarity.
fn request_action(label: &str) -> (bool, &str) {
    let label = label.trim();
    let request = ["請", "麻煩", "拜託"]
        .into_iter()
        .find_map(|prefix| label.strip_prefix(prefix));
    (request.is_some(), request.unwrap_or(label).trim_start())
}

fn action_has_negation(action: &str) -> bool {
    action.starts_with(['沒', '未', '不', '無', '別', '勿', '毋'])
        || [
            "尚未", "還沒", "從未", "禁止", "嚴禁", "避免", "謝絕", "切勿", "切莫",
        ]
        .into_iter()
        .any(|prefix| action.starts_with(prefix))
}

fn can_render_short_request(label: &str) -> bool {
    let (has_request, action) = request_action(label);
    if has_request && action_has_negation(action) {
        return true;
    }
    // A bare avoidance word uses the existing request path. A caller's
    // full request above can supply both the request and the negation.
    ![
        "避", "嚴禁", "禁", "謝絕", "停", "戒", "免", "忌", "拒", "切", "莫",
    ]
    .into_iter()
    .any(|word| action.starts_with(word))
}

fn includes_request_object(alias: &str, verb: &Atom, noun: &Atom) -> bool {
    let embedded = match (verb.lemma.as_deref(), noun.surface.as_str()) {
        (Some("撮る"), "写真") => &["拍照", "照片", "相片"][..],
        (Some("吸う"), "たばこ") => &["菸", "煙"][..],
        _ => return false,
    };
    embedded.iter().any(|suffix| alias.ends_with(suffix))
}

fn polite_request(
    atoms: &[Atom],
    locks: &SpanLockTable,
) -> Option<(SpanLockTable, PredicateTerms)> {
    let (request, before) = atoms.split_last()?;
    let (verb, _, connector) = naide_ending(before)?;
    if request.surface != "ください"
        || request.deprel != "root"
        || verb.head != request.doc_tok_idx
        || !matches!(verb.lemma.as_deref(), Some("撮る" | "吸う"))
        || connector.span.end_char != request.span.start_char
    {
        return None;
    }
    let (noun, marker) = object(before, verb)?;
    let (mut render, mut terms) = separate_verbs(locks, &[(verb.span, through(verb, request))]);
    // ください lies outside the shorter match and still supplies the request.
    // The term may stop at ない or at its で; ください supplies the request.
    let before_request = through(verb, connector);
    let without_connector = Span {
        start_char: before_request.start_char,
        end_char: connector.span.start_char,
    };
    if let Some(index) = render.locks.iter().position(|lock| {
        kind(lock) == Some(GlossaryKind::DomainTerm)
            && (lock.source_span == before_request
                || lock.source_span == without_connector
                    && (can_render_short_request(&lock.replacement)
                        || action_has_negation(request_action(&lock.replacement).1)
                            && includes_request_object(&lock.replacement, verb, noun)))
    }) {
        let lock = render.locks.remove(index);
        terms.add(verb.span, &lock, Coverage::BeforeRequest);
    }
    let mut arguments = vec![(noun, marker, Argument::Object)];
    if let Some((site, marker)) = before.windows(2).find_map(|pair| {
        let [site, marker] = pair else { return None };
        (site.head == verb.doc_tok_idx
            && site.deprel == "obl"
            && marker.surface == "で"
            && dasu_case_link(site, marker))
        .then_some((site, marker))
    }) {
        arguments.push((site, marker, Argument::Site));
        terms.site = locks
            .locks
            .iter()
            .find(|lock| {
                (lock.source_span == site.span || lock.source_span == through(site, marker))
                    && lock.replacement.starts_with('在')
            })
            .map(|lock| lock.index);
    }
    keep_arguments(&mut render, &arguments)?;
    merge_request_object(&mut terms, locks, before, verb, noun, marker);
    (!terms.is_empty()).then_some((render, terms))
}

fn merge_request_object(
    terms: &mut PredicateTerms,
    locks: &SpanLockTable,
    clause: &[Atom],
    verb: &Atom,
    noun: &Atom,
    marker: &Atom,
) {
    let Some(term) = terms
        .terms
        .iter_mut()
        .find(|term| term.verb == verb.span && term.coverage != Coverage::Stem)
    else {
        return;
    };
    let Some(predicate_lock) = locks
        .locks
        .iter()
        .find(|lock| lock.placeholder == term.placeholder)
    else {
        return;
    };
    if clause
        .iter()
        .any(|atom| atom.head == noun.doc_tok_idx && atom.doc_tok_idx != marker.doc_tok_idx)
    {
        return;
    }
    let alias = &predicate_lock.replacement;
    if !includes_request_object(alias, verb, noun) {
        return;
    }
    let object = locks
        .locks
        .iter()
        .find(|lock| lock.source_span == noun.span || lock.source_span == through(noun, marker));
    if let Some(object) = object {
        let suffix_chars = alias
            .ends_with(&object.replacement)
            .then(|| object.replacement.chars().count());
        terms.shared_object = Some(SharedObject {
            verb: predicate_lock.index,
            object: Some(object.index),
            suffix_chars,
            native_suffix: None,
        });
    } else {
        term.includes_native_object = true;
        let native_suffix = match noun.surface.as_str() {
            "写真" => "照片",
            "たばこ" => "菸",
            _ => return,
        };
        terms.shared_object = Some(SharedObject {
            verb: predicate_lock.index,
            object: None,
            suffix_chars: None,
            native_suffix: Some(native_suffix.to_owned()),
        });
    }
}

fn departure_term(
    clauses: &[Segment],
    frame: omitted_departure::OmittedDeparture,
    locks: &SpanLockTable,
) -> Option<(SpanLockTable, PredicateTerms)> {
    let [
        Segment::Clause { atoms: before, .. },
        Segment::Clause { atoms: after, .. },
    ] = clauses
    else {
        return None;
    };
    let (arguments, verb) = omitted_departure::completed_verb(after, frame.governor)?;
    let (origin, marker) = omitted_departure::physical_origin(arguments, frame.governor)?;
    let finite = through(verb, after.last()?);
    let with_origin = (marker.span.end_char == verb.span.start_char).then_some(Span {
        start_char: origin.span.start_char,
        end_char: finite.end_char,
    });
    let locked = locks.locks.iter().find(|lock| {
        kind(lock) == Some(GlossaryKind::DomainTerm)
            && (lock.source_span == finite || with_origin == Some(lock.source_span))
    })?;
    let includes_origin = with_origin == Some(locked.source_span);
    let mut has_uncovered_origin_modifier = false;
    if includes_origin {
        for modifier in arguments
            .iter()
            .filter(|atom| atom.head == origin.doc_tok_idx && atom.span != marker.span)
        {
            // Only keep modifiers linked to the origin before the locked
            // noun. A second location or an uncertain link is not an apposition.
            if modifier.span.end_char > locked.source_span.start_char
                || !matches!(
                    modifier.deprel.as_str(),
                    "nmod" | "amod" | "det" | "compound"
                )
            {
                return None;
            }
            has_uncovered_origin_modifier = true;
        }
    }
    let mut render = locks.clone();
    render.locks.retain(|lock| lock.index != locked.index);
    let mut retained_arguments = vec![(origin, marker, Argument::Origin)];
    if let Some(action) = before.iter().find(|a| a.doc_tok_idx == Some(frame.action))
        && let Some((noun, case)) = object(before, action)
    {
        retained_arguments.push((noun, case, Argument::Object));
    }
    keep_arguments(&mut render, &retained_arguments)?;
    let mut terms = PredicateTerms::default();
    terms.add(verb.span, locked, Coverage::Complete);
    terms.terms[0].includes_native_object = includes_origin;
    terms.terms[0].has_uncovered_origin_modifier = has_uncovered_origin_modifier;
    Some((render, terms))
}

pub(crate) fn restore(
    sentence: usize,
    doc: &Document,
    tokens: &[&Token],
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<(SpanLockTable, PredicateTerms)> {
    let span = doc.segmentation.sentences.get(sentence)?.span;
    let empty = SpanLockTable::new();
    let mut atoms = build_sentence_atoms(sentence, chars, doc, tokens, &empty);
    if let Some(stem) = te_help_glossary::carry_request_stem(&atoms, doc, locks)
        && !doc.segmentation.opaque.iter().any(|part| {
            part.span.start_char < span.end_char && span.start_char < part.span.end_char
        })
    {
        let mut render = locks.clone();
        let lock = render.locks.remove(stem);
        let mut terms = PredicateTerms::default();
        terms.add(lock.source_span, &lock, Coverage::Stem);
        return Some((render, terms));
    }
    if atoms.iter().any(|atom| atom.surface == "ず")
        && let Some((clauses, frame)) = omitted_departure::segments(&atoms, doc, chars, &empty)
        && let Some((render, terms)) = departure_term(&clauses, frame, locks)
    {
        let masked = build_sentence_atoms(sentence, chars, doc, tokens, &render);
        if omitted_departure::segments(&masked, doc, chars, &render).is_some() {
            return Some((render, terms));
        }
    }
    normalize_linked_comma(&mut atoms);
    let segments = split_ja_atoms(&atoms, doc, span, Some(chars));
    if let [
        Segment::Clause {
            atoms,
            trailing_punct,
            ..
        },
    ] = segments.as_slice()
        && matches!(trailing_punct.as_deref(), None | Some("。" | "."))
    {
        return polite_request(atoms, locks);
    }
    let [
        Segment::Clause {
            atoms: before,
            trailing_punct: Some(comma),
            ..
        },
        Segment::Clause {
            atoms: after,
            trailing_punct,
            ..
        },
    ] = segments.as_slice()
    else {
        return None;
    };
    if !matches!(comma.as_str(), "、" | "，" | ",") {
        return None;
    }
    let punct = trailing_punct.as_deref();
    if !matches!(punct, None | Some("。" | "." | "？" | "?")) {
        return None;
    }
    gaze(before, after, punct, doc, locks)
        .or_else(|| meal_contrast(sentence, before, after, punct, doc, chars, locks))
        .or_else(|| {
            if matches!(punct, Some("？" | "?")) {
                return None;
            }
            linked_destination(sentence, before, after, punct, doc, chars, locks)
        })
}

pub(super) fn normalize_linked_comma(atoms: &mut [Atom]) {
    for index in 1..atoms.len() {
        let [connector, comma] = &mut atoms[index - 1..=index] else {
            continue;
        };
        if !comma.is_locked
            && comma.upos == Some(Upos::Punct)
            && comma.surface == ","
            && connector.upos == Some(Upos::Sconj)
            && connector.deprel == "mark"
            && matches!(connector.surface.as_str(), "て" | "で")
        {
            comma.surface = "、".to_owned();
        }
    }
}

#[cfg(test)]
mod tests {
    use faberline_nlp::doc::{analyze_document, model::Backend};

    use crate::{
        GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslationGlossary,
        analyze_and_translate, doc_options_for_translate, translate_document,
    };

    use GlossaryKind::{DomainTerm, Object, Place};

    type Terms<'a> = &'a [(GlossaryKind, &'a str, &'a str)];

    fn replay(source: &str, terms: Terms<'_>, expected: &str) {
        let mut glossary = TranslationGlossary::new();
        for (kind, surface, replacement) in terms.iter().copied() {
            let entry = GlossaryEntry {
                canonical: surface.to_owned(),
                surfaces: vec![surface.to_owned()],
                targets: [(TargetVariant::ZhHant, replacement.to_owned())].into(),
                ..GlossaryEntry::default()
            };
            match kind {
                Object => glossary.objects.push(entry),
                Place => glossary.places.push(entry),
                _ => glossary.domain_terms.push(entry),
            }
        }
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let live = analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        let doc = analyze_document(
            source,
            &doc_options_for_translate(&options, &TranslationGlossary::new()),
        );
        let supplied = translate_document(
            source,
            &doc,
            #[cfg(feature = "narrative")]
            None,
            &options,
            &glossary,
            None,
        )
        .unwrap();
        assert_eq!(live.target_text, expected, "{source}");
        assert_eq!(supplied.target_text, live.target_text, "{source}");
        assert_eq!(supplied.glossary_hits, live.glossary_hits, "{source}");
        assert_eq!(terms.len(), live.glossary_hits.len());
        assert!(live.unknown.is_empty());
        let cut = |text: &str, span: faberline_nlp::Span| {
            text.chars()
                .skip(span.start_char)
                .take(span.end_char - span.start_char)
                .collect::<String>()
        };
        for hit in live.glossary_hits {
            let hit_source = cut(source, hit.source_span);
            let (kind, _, alias) = terms
                .iter()
                .find(|(_, surface, _)| *surface == hit_source)
                .unwrap();
            assert_eq!(&hit.kind, kind);
            assert_eq!(&cut(expected, hit.target_span), alias);
        }
    }

    #[test]
    fn carry_request_keeps_the_stem_and_its_object_in_both_polite_forms() {
        for (source, opening) in [
            ("この荷物を持っていただけますか。", "可以請您幫我"),
            ("この荷物を持っていただけませんか。", "可以麻煩您幫我"),
        ] {
            let stem = (DomainTerm, "持っ", "拿著");
            replay(source, &[stem], &format!("{opening}拿著這件行李嗎？"));
            for object in ["荷物", "荷物を"] {
                replay(
                    source,
                    &[(Object, object, "器材"), stem],
                    &format!("{opening}拿著這件器材嗎？"),
                );
            }
        }
    }

    #[test]
    fn complete_departure_terms_keep_the_omission_and_origin() {
        let source = "朝ご飯を食べずに家を出た。";
        for (term, alias, expected) in [
            ("出た", "離開了", "沒有吃早餐就從家離開了。"),
            ("出た", "離開", "沒有吃早餐就從家離開了。"),
            ("家を出た", "離開住處了", "沒有吃早餐就離開住處了。"),
        ] {
            replay(source, &[(DomainTerm, term, alias)], expected);
            replay(
                source,
                &[(Object, "朝ご飯を", "早餐"), (DomainTerm, term, alias)],
                expected,
            );
        }
        replay(
            "水を飲まずに部屋を出た。",
            &[(Place, "部屋を", "書房"), (DomainTerm, "出た", "啟程了")],
            "沒有喝水就從書房啟程了。",
        );
        replay(
            "水を飲まずに兄の家を出た。",
            &[(DomainTerm, "出た", "離開了")],
            "沒有喝水就從哥哥的家離開了。",
        );
    }

    #[test]
    fn departure_term_preserves_modifiers_in_the_adopted_origin_cases() {
        let bank: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/ja_zh/departure_origin_lock_dev_v1.json"
        ))
        .unwrap();
        let rows = bank["items"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        for row in rows {
            assert_eq!(row["heldout"], false);
            assert_eq!(row["visibility"], "development-visible");
            let glossary = &row["fixture"]["glossary"];
            let terms: Vec<_> = [(Object, "objects"), (DomainTerm, "domain_terms")]
                .into_iter()
                .flat_map(|(kind, field)| {
                    glossary[field]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(move |entry| {
                            (
                                kind,
                                entry["canonical"].as_str().unwrap(),
                                entry["targets"]["zh-Hant"].as_str().unwrap(),
                            )
                        })
                })
                .collect();
            replay(
                row["jp"].as_str().unwrap(),
                &terms,
                row["zh_hant"].as_str().unwrap(),
            );
        }
    }

    #[test]
    fn departure_term_requires_an_affirmative_completed_departure() {
        use super::{LockOrigin, Span, SpanLockTable, restore};

        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let doc_options = doc_options_for_translate(&options, &TranslationGlossary::new());
        for (source, surface) in [
            ("朝ご飯を食べずに家を出た？", "家を出た"),
            ("水を飲まずに部屋を出たわけではない。", "出た"),
        ] {
            let doc = analyze_document(source, &doc_options);
            let chars: Vec<_> = source.chars().collect();
            let tokens: Vec<_> = doc.tokens.iter().collect();
            let start_char = source.split_once(surface).unwrap().0.chars().count();
            let lock = SpanLockTable::build(vec![(
                1,
                Span {
                    start_char,
                    end_char: start_char + surface.chars().count(),
                },
                "離開住處了".to_owned(),
                LockOrigin::Glossary {
                    canonical: surface.to_owned(),
                    kind: DomainTerm,
                },
                true,
            )]);
            assert!(restore(0, &doc, &tokens, &chars, &lock).is_none());
        }
    }

    #[test]
    fn inflection_and_argument_order_survive_predicate_terms() {
        let bank: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/ja_zh/naide_clause_dev_v1.json"
        ))
        .unwrap();
        let cases: &[(&str, Terms<'_>, &str)] = &[
            (
                "D01",
                &[(DomainTerm, "食べ", "享用")],
                "沒有享用早餐就去了學校。",
            ),
            (
                "D02",
                &[
                    (DomainTerm, "持たないで", "沒有攜帶"),
                    (DomainTerm, "出かけました", "出門"),
                ],
                "沒有攜帶傘就出門了。",
            ),
            (
                "D03",
                &[
                    (Object, "靴を", "鞋履"),
                    (DomainTerm, "脱がないで", "沒有脫下"),
                    (DomainTerm, "家に", "舊屋"),
                    (DomainTerm, "入りました", "進了"),
                ],
                "沒有脫下鞋履就進了舊屋。",
            ),
            (
                "D04",
                &[
                    (Place, "ここで", "此處"),
                    (Object, "写真を", "相片"),
                    (DomainTerm, "撮らないで", "不要拍"),
                ],
                "請在此處不要拍相片。",
            ),
            (
                "D05",
                &[
                    (DomainTerm, "たばこを", "香菸"),
                    (DomainTerm, "吸わないでください", "抽"),
                ],
                "請不要在這裡抽香菸。",
            ),
            (
                "D06",
                &[
                    (Object, "朝ご飯を", "早點"),
                    (DomainTerm, "食べて", "吃了"),
                    (DomainTerm, "学校へ", "新校舍"),
                    (DomainTerm, "行きました", "前往"),
                ],
                "吃了早點後，前往了新校舍。",
            ),
            (
                "D07",
                &[
                    (Object, "窓を", "百葉窗"),
                    (DomainTerm, "開けて", "揭開"),
                    (DomainTerm, "見ました", "察看"),
                ],
                "揭開百葉窗，往外察看了。",
            ),
            (
                "D07",
                &[(Place, "外を", "戶外"), (DomainTerm, "見", "察看")],
                "打開窗戶，察看了戶外。",
            ),
            (
                "D08",
                &[
                    (DomainTerm, "朝ご飯は", "早餐"),
                    (DomainTerm, "食べて", "享用"),
                    (DomainTerm, "学校には", "新校舍"),
                    (DomainTerm, "行きませんでした", "前往"),
                ],
                "早餐有享用，但沒有前往新校舍。",
            ),
        ];
        for (id, terms, expected) in cases {
            let row = bank["items"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["id"] == *id)
                .unwrap();
            assert_eq!(row["visibility"], "development-visible");
            assert_eq!(row["heldout"], false);
            replay(row["jp"].as_str().unwrap(), terms, expected);
        }
    }

    #[test]
    fn covered_negative_verb_keeps_direction_contrast_and_questions_distinct() {
        let terms = &[(DomainTerm, "行きませんでした", "未曾前往")];
        for comma in ["、", ",", ""] {
            let source = format!("朝ご飯は食べて{comma}学校には行きませんでした");
            replay(&format!("{source}。"), terms, "早餐有吃，但未曾前往學校。");
            replay(&format!("{source}か"), terms, "早餐吃，未曾前往學校嗎？");
            replay(&format!("{source}か。"), terms, "早餐吃，未曾前往學校嗎？");
        }
    }

    #[test]
    fn complete_site_and_object_terms_share_the_existing_target_text() {
        replay(
            "ここでたばこを吸わないでください。",
            &[
                (Place, "ここで", "在這裡"),
                (Object, "たばこを", "菸"),
                (DomainTerm, "吸わないでください", "請不要抽菸"),
            ],
            "在這裡請不要抽菸。",
        );
        replay(
            "ここで写真を撮らないでください。",
            &[
                (Place, "ここで", "在這裡"),
                (Object, "写真を", "照片"),
                (DomainTerm, "撮らないでください", "請不要拍照片"),
            ],
            "在這裡請不要拍照片。",
        );
        replay(
            "ここで写真を撮らないでください。",
            &[(DomainTerm, "撮らないでください", "請不要拍照")],
            "在這裡請不要拍照。",
        );
    }

    #[test]
    fn incompatible_object_alias_is_reported_without_a_false_hit() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let mut glossary = TranslationGlossary::new();
        for (group, source, target) in [
            (&mut glossary.objects, "写真を", "照片"),
            (
                &mut glossary.domain_terms,
                "撮らないでください",
                "請不要拍照",
            ),
        ] {
            group.push(GlossaryEntry {
                canonical: source.to_owned(),
                surfaces: vec![source.to_owned()],
                targets: [(TargetVariant::ZhHant, target.to_owned())].into(),
                ..GlossaryEntry::default()
            });
        }
        let source = "ここで写真を撮らないでください。";
        let output =
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(output.target_text, "在這裡請不要拍照。");
        let [hit] = output.glossary_hits.as_slice() else {
            panic!("only the emitted phrase matches");
        };
        assert_eq!(hit.canonical, "撮らないでください");
        let [issue] = output.unknown.as_slice() else {
            panic!("report the incompatible object term");
        };
        assert_eq!(issue.kind, crate::TranslateUnknownKind::PlaceholderDropped);
        assert_eq!(
            issue.source_span,
            faberline_nlp::Span {
                start_char: 3,
                end_char: 6
            }
        );
    }
}
