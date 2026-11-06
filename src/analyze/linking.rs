use super::{
    DREAM, HYPOTHETICAL, NarrativeAnalyzer, PLANNED, REPORTED, Source, Span, Unit, contains_any,
    earliest, ends_with_question_particle, nominal_measure, quote_end, split_units, starts_any,
    temporal_shift, track_quote, trim_clause_end,
};

/// A proposed predicate and optional role ranges in the original chapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClauseCandidate {
    pub predicate: Span,
    pub actor: Option<Span>,
    pub theme: Option<Span>,
    pub patient: Option<Span>,
    pub result: Option<Span>,
}

impl ClauseCandidate {
    /// Make a candidate with only a predicate range.
    pub fn new(predicate: Span) -> Self {
        Self {
            predicate,
            actor: None,
            theme: None,
            patient: None,
            result: None,
        }
    }
}

/// The local scope of a candidate. Narrated does not mean the event is proven.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClauseScope {
    Narrated,
    Quoted,
    Conditional,
    Planned,
    Negated,
    Reported,
    Dream,
}

/// A candidate anchored to a retained clause. Its input roles remain proposals.
#[derive(Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScopedClause {
    pub input_index: usize,
    pub clause: Span,
    pub candidate: ClauseCandidate,
    /// A locally anchored actor name from the analyzer's lexicon.
    pub actor_evidence: Option<Span>,
    pub scope: ClauseScope,
    pub scope_evidence: Option<Span>,
}

/// Source evidence for an explicit result construction between two candidates.
#[derive(Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClauseResultLink {
    /// Index into the accepted clauses for the action.
    pub action: usize,
    /// Index into the accepted clauses for the result.
    pub result_clause: usize,
    pub cue: Span,
    pub patient_before: Span,
    pub patient_after: Span,
    pub result: Option<Span>,
}

/// A batch of anchored candidates. All ranges count Unicode scalar values.
#[derive(Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LinkedClauses {
    /// Accepted candidates in input order.
    pub clauses: Vec<ScopedClause>,
    /// Input indices with ranges outside a retained clause or overlapping roles.
    pub rejected: Vec<usize>,
    pub results: Vec<ClauseResultLink>,
}

fn overlaps(left: Span, right: Span) -> bool {
    left.start_char < right.end_char && right.start_char < left.end_char
}

fn contained(span: Span, clause: Span) -> bool {
    span.start_char < span.end_char
        && clause.start_char <= span.start_char
        && span.end_char <= clause.end_char
}

fn valid_candidate(source: &Source<'_>, candidate: ClauseCandidate, unit: &Unit) -> bool {
    let ranges = [
        Some(candidate.predicate),
        candidate.actor,
        candidate.theme,
        candidate.patient,
        candidate.result,
    ];
    ranges.iter().enumerate().all(|(index, range)| {
        range.is_none_or(|span| {
            contained(span, unit.evidence)
                && ranges[..index]
                    .iter()
                    .flatten()
                    .all(|&earlier| !overlaps(span, earlier))
        })
    }) && {
        let predicate = source.slice(&candidate.predicate);
        predicate.chars().any(char::is_alphanumeric)
            && !predicate.chars().any(|ch| quote_end(ch).is_some())
    }
}

#[derive(Clone, Copy)]
enum UnitCandidates {
    None,
    One(usize),
    Multiple,
}

pub(super) fn link(
    analyzer: &NarrativeAnalyzer<'_>,
    chapter_text: &str,
    title: &str,
    candidates: &[ClauseCandidate],
) -> LinkedClauses {
    if candidates.is_empty() {
        return LinkedClauses::default();
    }
    let mut source = Source::new(chapter_text);
    let units = split_units(&mut source, title, &analyzer.lexicon, Some(analyzer));
    let scopes = scopes_for_units(&source, &units);
    let mut result = LinkedClauses::default();
    let mut by_unit = vec![UnitCandidates::None; units.len()];
    for (input_index, &candidate) in candidates.iter().enumerate() {
        let index =
            units.partition_point(|unit| unit.evidence.end_char <= candidate.predicate.start_char);
        let Some(unit) = units
            .get(index)
            .filter(|unit| valid_candidate(&source, candidate, unit))
        else {
            result.rejected.push(input_index);
            continue;
        };
        let (scope, scope_evidence) = candidate_scope(&source, &scopes[index], &candidate);
        by_unit[index] = match by_unit[index] {
            UnitCandidates::None => UnitCandidates::One(result.clauses.len()),
            _ => UnitCandidates::Multiple,
        };
        result.clauses.push(ScopedClause {
            input_index,
            clause: unit.evidence,
            candidate,
            actor_evidence: explicit_actor(
                &source,
                &analyzer.lexicon,
                unit,
                candidate,
                scope,
                scope_evidence,
            ),
            scope,
            scope_evidence,
        });
    }
    for (index, pair) in by_unit.windows(2).enumerate() {
        if let [UnitCandidates::One(action), UnitCandidates::One(next)] = *pair
            && !units[index + 1].first_in_line
            && !units[index..index + 2].iter().any(|unit| {
                let sentence = source.slice(&unit.sentence);
                contains_any(sentence, &["？", "?"])
                    || ends_with_question_particle(sentence)
                    || trim_clause_end(sentence).ends_with('吧')
            })
            && let Some(link) = result_link(&source, &result.clauses, &scopes[index], action, next)
        {
            result.results.push(link);
        }
    }
    result
}

fn explicit_actor(
    source: &Source<'_>,
    lexicon: &super::Lexicon<'_>,
    unit: &Unit,
    candidate: ClauseCandidate,
    scope: ClauseScope,
    cue: Option<Span>,
) -> Option<Span> {
    if scope == ClauseScope::Quoted {
        return None;
    }
    let predicate_start = source.bytes[candidate.predicate.start_char];
    let mut start = source.bytes[unit.evidence.start_char];
    let cue = cue
        .filter(|cue| contained(*cue, unit.evidence))
        .map(|cue| source.bytes[cue.start_char]..source.bytes[cue.end_char]);
    if let Some(cue) = &cue
        && cue.start == start
        && cue.end <= predicate_start
    {
        start = predicate_start - source.text[cue.end..predicate_start].trim_start().len();
    }
    let (offset, alias, _) = source.first_name(start, predicate_start, lexicon)?;
    if offset != 0 {
        return None;
    }
    let end = start + alias.len();
    let mut bridge_end = predicate_start;
    if let Some(cue) = &cue
        && cue.start >= end
        && cue.end <= predicate_start
        && source.text[cue.end..predicate_start].trim().is_empty()
    {
        bridge_end = cue.start;
    }
    if !source.text[end..bridge_end].trim().is_empty() {
        return None;
    }
    let evidence = source.span(start, end);
    (candidate.actor.is_none_or(|actor| actor == evidence)
        && [candidate.theme, candidate.patient, candidate.result]
            .into_iter()
            .flatten()
            .all(|role| !overlaps(role, evidence)))
    .then_some(evidence)
}

fn next_patient(source: &Source<'_>, clause: &ScopedClause) -> Option<(Span, Span)> {
    let start = source.bytes[clause.clause.start_char];
    let end = source.bytes[clause.candidate.predicate.start_char];
    let prefix = &source.text[start..end];
    let (offset, cue) = earliest(prefix, &["因此", "因而", "從而", "从而"])?;
    let cue_start = start + offset;
    let cue_end = cue_start + cue.len();
    let patient = match (source.trim(start, cue_start), source.trim(cue_end, end)) {
        (Some(span), None) | (None, Some(span)) => span,
        _ => return None,
    };
    let surface = source.slice(&patient);
    if !surface.chars().all(|ch| ch.is_alphanumeric() || ch == ' ')
        || surface.chars().count() > 24
        || !compatible_patient(&clause.candidate, patient)
    {
        return None;
    }
    Some((source.span(cue_start, cue_end), patient))
}

fn compatible_patient(candidate: &ClauseCandidate, patient: Span) -> bool {
    candidate
        .patient
        .or(candidate.theme)
        .is_none_or(|span| span == patient)
        && candidate.actor.is_none_or(|span| !overlaps(span, patient))
        && candidate.result.is_none_or(|span| !overlaps(span, patient))
}

fn previous_patient(source: &Source<'_>, clause: &ScopedClause, surface: &str) -> Option<Span> {
    let predicate = clause.candidate.predicate;
    let start = source.bytes[clause.clause.start_char];
    let end = source.bytes[clause.clause.end_char];
    let tail = trim_clause_end(source.text[source.bytes[predicate.end_char]..end].trim_start());
    let aspect_tail = tail
        .strip_prefix(['了', '過', '过', '著', '着'])
        .unwrap_or(tail)
        .trim_start();
    if let Some(patient) = [
        tail,
        aspect_tail,
        nominal_measure(aspect_tail).unwrap_or(aspect_tail),
    ]
    .into_iter()
    .find(|text| *text == surface)
    {
        let trimmed_end = source.bytes[predicate.end_char]
            + trim_clause_end(&source.text[source.bytes[predicate.end_char]..end]).len();
        return Some(source.span(trimmed_end - patient.len(), trimmed_end));
    }
    let lead = source.text[start..source.bytes[predicate.start_char]].trim_end();
    let prefix = lead.strip_suffix(surface)?;
    if prefix.trim_end().ends_with(['把', '將', '将']) {
        let end = start + lead.len();
        return Some(source.span(end - surface.len(), end));
    }
    let end = start + lead.len();
    let theme = source.span(end - surface.len(), end);
    (prefix.trim().is_empty() && clause.candidate.theme == Some(theme)).then_some(theme)
}

fn explicit_result(source: &Source<'_>, clause: &ScopedClause) -> Option<Span> {
    let predicate = clause.candidate.predicate;
    let end = source.bytes[clause.clause.end_char];
    let tail = source.text[source.bytes[predicate.end_char]..end].trim_start();
    let tail = if source.slice(&predicate).ends_with(['成', '為', '为']) {
        tail
    } else {
        tail.strip_prefix(['成', '為', '为'])?
    };
    let value = tail.strip_prefix('了').unwrap_or(tail).trim_start();
    let start = end - value.len();
    let value = trim_clause_end(value);
    if !value.chars().any(char::is_alphanumeric) {
        return None;
    }
    let result = source.span(start, start + value.len());
    clause
        .candidate
        .result
        .is_none_or(|span| span == result)
        .then_some(result)
}

fn result_link(
    source: &Source<'_>,
    clauses: &[ScopedClause],
    before_scope: &UnitScope,
    action: usize,
    result_clause: usize,
) -> Option<ClauseResultLink> {
    let before = &clauses[action];
    let after = &clauses[result_clause];
    if [before, after].into_iter().any(|clause| {
        clause.scope != ClauseScope::Narrated
            || source
                .slice(&clause.clause)
                .chars()
                .any(|ch| quote_end(ch).is_some())
    }) {
        return None;
    }
    let (cue, patient_after) = next_patient(source, after)?;
    let patient_before = previous_patient(source, before, source.slice(&patient_after))?;
    if !compatible_patient(&before.candidate, patient_before) {
        return None;
    }
    if before.candidate.patient.is_none()
        && patient_before.end_char <= before.candidate.predicate.start_char
        && candidate_scope(
            source,
            before_scope,
            &ClauseCandidate {
                patient: Some(patient_before),
                ..before.candidate
            },
        )
        .0 != ClauseScope::Narrated
    {
        return None;
    }
    Some(ClauseResultLink {
        action,
        result_clause,
        cue,
        patient_before,
        patient_after,
        result: explicit_result(source, after),
    })
}

#[derive(Clone, Copy)]
struct ScopeCue {
    scope: ClauseScope,
    span: Span,
}

struct UnitScope {
    quotes: Vec<Span>,
    cues: Vec<ScopeCue>,
    wakes: Vec<Span>,
    dream: Option<Span>,
    report: Option<Span>,
    condition: Option<Span>,
}

const LINK_DREAM: &[&str] = &["在睡夢中", "在睡梦中", "睡夢中", "睡梦中"];
const LINK_WAKE: &[&str] = &[
    "從夢中醒來",
    "从梦中醒来",
    "夢醒",
    "梦醒",
    "醒來",
    "醒来",
    "醒了",
    "回到眼前",
    "回過神",
    "回过神",
];
const LINK_CONDITION: &[&str] = &["假使", "如若", "假若", "若"];
const LINK_PLANS: &[&str] = &["打算", "原想", "本想", "正想", "將", "将", "欲", "想", "要"];
const LINK_NEGATIONS: &[&str] = &[
    "從未", "从未", "不曾", "未曾", "尚未", "並未", "并未", "沒有", "没有", "未能", "沒能", "没能",
    "無法", "无法", "不能", "不要", "別", "别", "沒", "没", "未", "不",
];

fn scope_quotes(source: &Source<'_>, units: &[Unit]) -> Vec<Span> {
    let (Some(first), Some(last)) = (units.first(), units.last()) else {
        return Vec::new();
    };
    let base = source.bytes[first.evidence.start_char];
    let text = &source.text[base..source.bytes[last.evidence.end_char]];
    let mut quotes = Vec::new();
    let mut stack = Vec::new();
    let mut opening = None;
    for (offset, ch) in text.char_indices() {
        let depth = stack.len();
        let book_close = match ch {
            '《' => Some('》'),
            '〈' => Some('〉'),
            _ => None,
        };
        if let Some(end) = book_close
            && text[offset + ch.len_utf8()..].contains(end)
        {
            stack.push(end);
        } else if !track_quote(text, offset, ch, &mut stack) {
            continue;
        }
        if depth == 0 && !stack.is_empty() {
            opening = Some(offset);
        } else if stack.is_empty()
            && let Some(start) = opening.take()
        {
            quotes.push(source.span(base + start, base + offset + ch.len_utf8()));
        }
    }
    quotes
}

fn scope_cues(
    source: &Source<'_>,
    text: &str,
    base: usize,
    quotes: &[Span],
    words: &[&str],
) -> Vec<Span> {
    words
        .iter()
        .flat_map(|word| text.match_indices(word))
        .filter(|&(offset, word)| {
            (word != "若" || text[..offset].trim().is_empty())
                && (word != "不"
                    || !starts_any(
                        &text[offset..],
                        &[
                            "不但", "不僅", "不仅", "不只", "不光", "不時", "不时", "不由", "不免",
                        ],
                    ))
        })
        .map(|(offset, word)| source.span(base + offset, base + offset + word.len()))
        .filter(|&span| !quotes.iter().any(|&quote| overlaps(span, quote)))
        .collect()
}

fn scopes_for_units(source: &Source<'_>, units: &[Unit]) -> Vec<UnitScope> {
    let mut dream = None;
    let mut report = None;
    let mut condition = None;
    let mut sentence = None;
    let mut states = Vec::with_capacity(units.len());
    let quotes = scope_quotes(source, units);
    for unit in units {
        if sentence != Some(unit.sentence) {
            report = None;
            condition = None;
            sentence = Some(unit.sentence);
        }
        let text = source.slice(&unit.evidence);
        let base = source.bytes[unit.evidence.start_char];
        let first = quotes.partition_point(|quote| quote.end_char <= unit.evidence.start_char);
        let last = quotes.partition_point(|quote| quote.start_char < unit.evidence.end_char);
        let mut local_quotes = quotes[first..last].to_vec();
        if unit.quote && local_quotes.is_empty() {
            local_quotes.push(unit.evidence);
        }
        let mut cues = Vec::new();
        if !unit.quote {
            for (scope, words) in [
                (ClauseScope::Dream, DREAM),
                (ClauseScope::Dream, LINK_DREAM),
                (ClauseScope::Reported, REPORTED),
                (ClauseScope::Conditional, HYPOTHETICAL),
                (ClauseScope::Conditional, LINK_CONDITION),
                (ClauseScope::Planned, PLANNED),
                (ClauseScope::Planned, LINK_PLANS),
                (ClauseScope::Negated, LINK_NEGATIONS),
            ] {
                cues.extend(
                    scope_cues(source, text, base, &local_quotes, words)
                        .into_iter()
                        .map(|span| ScopeCue { scope, span }),
                );
            }
        }
        let wakes = if unit.quote {
            Vec::new()
        } else {
            scope_cues(source, text, base, &local_quotes, LINK_WAKE)
        };
        states.push(UnitScope {
            quotes: local_quotes,
            cues,
            wakes,
            dream,
            report,
            condition,
        });
        let state = states.last().unwrap();
        if unit.quote {
            continue;
        }
        let latest_dream = state
            .cues
            .iter()
            .filter(|cue| matches!(cue.scope, ClauseScope::Dream))
            .map(|cue| cue.span)
            .max_by_key(|span| (span.end_char, std::cmp::Reverse(span.start_char)));
        let latest_wake = state.wakes.iter().map(|span| span.end_char).max();
        if latest_wake.is_some_and(|wake| latest_dream.is_none_or(|cue| wake > cue.end_char))
            || (unit.first_in_line
                && latest_dream.is_none()
                && temporal_shift(text) == Some("main"))
        {
            dream = None;
        } else {
            dream = latest_dream.or(dream);
        }
        for cue in &state.cues {
            // A leading cue can govern the following clauses of this sentence.
            if cue.span.start_char != unit.evidence.start_char {
                continue;
            }
            let slot = match cue.scope {
                ClauseScope::Reported => &mut report,
                ClauseScope::Conditional => &mut condition,
                _ => continue,
            };
            if slot.is_none_or(|old| {
                old.start_char == cue.span.start_char && old.end_char < cue.span.end_char
            }) {
                *slot = Some(cue.span);
            }
        }
    }
    states
}

fn scope_operator_reaches(source: &Source<'_>, cue: Span, candidate: &ClauseCandidate) -> bool {
    let mut gap = source
        .slice(&Span {
            start_char: cue.end_char,
            end_char: candidate.predicate.start_char,
        })
        .trim();
    if let Some(patient) = candidate.patient
        && cue.end_char <= patient.start_char
        && patient.end_char <= candidate.predicate.start_char
        && matches!(
            source
                .slice(&Span {
                    start_char: cue.end_char,
                    end_char: patient.start_char,
                })
                .trim(),
            "把" | "將" | "将"
        )
    {
        gap = source
            .slice(&Span {
                start_char: patient.end_char,
                end_char: candidate.predicate.start_char,
            })
            .trim();
    }
    matches!(
        gap,
        "" | "再"
            | "先"
            | "去"
            | "立刻"
            | "輕輕"
            | "轻轻"
            | "慢慢"
            | "小心地"
            | "明日"
            | "明天"
            | "稍後"
            | "稍后"
    )
}

fn candidate_scope(
    source: &Source<'_>,
    state: &UnitScope,
    candidate: &ClauseCandidate,
) -> (ClauseScope, Option<Span>) {
    if let Some(quote) = state
        .quotes
        .iter()
        .find(|&&quote| overlaps(quote, candidate.predicate))
    {
        return (
            ClauseScope::Quoted,
            Some(Span {
                start_char: quote.start_char,
                end_char: quote.start_char + 1,
            }),
        );
    }
    let local = |scope| {
        let eligible = state
            .cues
            .iter()
            .filter(|cue| {
                if cue.scope != scope || cue.span.start_char > candidate.predicate.start_char {
                    return false;
                }
                if !matches!(scope, ClauseScope::Negated | ClauseScope::Planned) {
                    return cue.span.end_char <= candidate.predicate.start_char;
                }
                cue.span.end_char > candidate.predicate.start_char
                    || scope_operator_reaches(source, cue.span, candidate)
            })
            .map(|cue| cue.span);
        if matches!(scope, ClauseScope::Dream) {
            eligible.max_by_key(|span| (span.end_char, std::cmp::Reverse(span.start_char)))
        } else {
            eligible.min_by_key(|span| (span.start_char, std::cmp::Reverse(span.end_char)))
        }
    };
    let dream = local(ClauseScope::Dream).or(state.dream).filter(|dream| {
        !state.wakes.iter().any(|&wake| {
            wake.start_char >= dream.end_char && wake.start_char <= candidate.predicate.start_char
        })
    });
    for (scope, cue) in [
        (ClauseScope::Dream, dream),
        (
            ClauseScope::Reported,
            local(ClauseScope::Reported).or(state.report),
        ),
        (
            ClauseScope::Conditional,
            local(ClauseScope::Conditional).or(state.condition),
        ),
        (ClauseScope::Negated, local(ClauseScope::Negated)),
        (ClauseScope::Planned, local(ClauseScope::Planned)),
    ] {
        if cue.is_some() {
            return (scope, cue);
        }
    }
    (ClauseScope::Narrated, None)
}
