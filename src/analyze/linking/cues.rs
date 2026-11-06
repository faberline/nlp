use super::{
    ClauseCandidate, ClauseScope, DisposalFrame, SEQUENCE, ScopedClause, Source, Span, Unit,
    UnitScope, candidate_scope, elapsed_order_cue, grounded_action_tail, inside_lexical_term,
    known_action_head, local_line_gap, predicate, temporal_bridge, temporal_endpoint,
    trim_clause_end, written_prior_head,
};
use crate::Lexicon;

/// The kind of written order cue. A reference has no local action anchor by itself.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClauseOrderCueKind {
    Sequence,
    Elapsed,
    Before,
    After,
    Reference,
    FirstThen,
}

/// A cue in the original chapter, with the endpoints the analysis could establish.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClauseOrderCue {
    pub kind: ClauseOrderCueKind,
    pub cue: Span,
    pub paired_cue: Option<Span>,
    pub scope: ClauseScope,
    /// Index of the earlier action in the accepted clauses, when resolved.
    pub before: Option<usize>,
    /// Index of the later action in the accepted clauses, when resolved.
    pub after: Option<usize>,
}

use ClauseOrderCueKind::{After, Before, Elapsed, FirstThen, Reference, Sequence};

const MORE_SEQUENCE: &[&str] = &[
    "緊接其後",
    "紧接其后",
    "緊隨其後",
    "紧随其后",
    "繼而",
    "继而",
    "而後",
    "而后",
    "隨之",
    "随之",
    "接下去",
];
const BEFORE: &[&str] = &["之前", "以前", "以先"];
const AFTER: &[&str] = &["之後", "之后", "以後", "以后", "過後", "过后"];
const CALENDAR: &[&str] = &[
    "次日",
    "翌日",
    "隔日",
    "隔天",
    "第二天",
    "翌晨",
    "翌晚",
    "前一天",
    "先前",
    "此前",
    "此後",
    "此后",
    "事後",
    "事后",
];
const SHORT_ELAPSED: &[&str] = &[
    "不一會兒",
    "不一会儿",
    "不一會",
    "不一会",
    "不多時",
    "不多时",
    "轉瞬間",
    "转瞬间",
    "一轉眼",
    "一转眼",
    "轉眼間",
    "转眼间",
];

#[derive(Clone, Copy)]
enum Placement {
    Leading,
    Interior,
    Detached,
    Attached,
    Paired(Span),
}

#[derive(Clone, Copy)]
struct WrittenCue {
    kind: ClauseOrderCueKind,
    span: Span,
    placement: Placement,
}

fn source_lead(source: &Source<'_>, unit: &Unit, end: usize) -> usize {
    let start = source.bytes[unit.evidence.start_char];
    let prefix = &source.text[start..end];
    let lead =
        prefix.trim_start_matches(|ch: char| ch.is_whitespace() || super::quote_end(ch).is_some());
    end - lead.len()
}

fn sequence_placement(
    source: &Source<'_>,
    lexicon: &Lexicon<'_>,
    unit: &Unit,
    span: Span,
) -> Placement {
    let start = source.bytes[span.start_char];
    let end = source.bytes[span.end_char];
    let from = source_lead(source, unit, start);
    let unit_end = source.bytes[unit.evidence.end_char];
    let tail = source.text[end..unit_end].trim_start();
    if from == start && trim_clause_end(tail).is_empty() {
        Placement::Detached
    } else if temporal_bridge(source, lexicon, from, start, None).is_some() {
        Placement::Leading
    } else {
        Placement::Interior
    }
}

fn following_lexical_head(
    source: &Source<'_>,
    lexicon: &Lexicon<'_>,
    unit: &Unit,
    cue: Span,
) -> bool {
    let start = source.bytes[cue.end_char];
    let text = &source.text[start..source.bytes[unit.evidence.end_char]];
    predicate(text, lexicon).is_some_and(|(_, offset, word)| {
        temporal_bridge(source, lexicon, start, start + offset, None).is_some()
            && !inside_lexical_term(
                source,
                lexicon,
                unit.evidence,
                source.span(start + offset, start + offset + word.len()),
            )
    })
}

fn written_cues(
    source: &Source<'_>,
    lexicon: &Lexicon<'_>,
    unit: &Unit,
    scope: &UnitScope,
) -> Vec<WrittenCue> {
    let text = source.slice(&unit.evidence);
    let base = source.bytes[unit.evidence.start_char];
    let mut found = Vec::new();
    let mut add = |start: usize, end: usize, kind, placement| {
        let span = source.span(base + start, base + end);
        let quoted_label = scope.quotes.iter().any(|quote| {
            quote.start_char + 1 == span.start_char && quote.end_char == span.end_char + 1
        });
        if !quoted_label && !inside_lexical_term(source, lexicon, unit.evidence, span) {
            found.push(WrittenCue {
                kind,
                span,
                placement,
            });
        }
    };

    for word in SEQUENCE
        .iter()
        .chain(MORE_SEQUENCE)
        .chain(SHORT_ELAPSED)
        .chain(CALENDAR)
    {
        for (start, _) in text.match_indices(word) {
            let end = start + word.len();
            let span = source.span(base + start, base + end);
            let placement = sequence_placement(source, lexicon, unit, span);
            if matches!(*word, "接著" | "接着")
                && !matches!(placement, Placement::Detached)
                && !following_lexical_head(source, lexicon, unit, span)
            {
                continue;
            }
            let kind = if CALENDAR.contains(word) {
                Reference
            } else if SHORT_ELAPSED.contains(word) {
                Elapsed
            } else {
                Sequence
            };
            add(start, end, kind, placement);
        }
    }

    let body = trim_clause_end(text);
    for (words, kind) in [(BEFORE, Before), (AFTER, After)] {
        for word in words {
            for (start, _) in text.match_indices(word) {
                let end = start + word.len();
                let span = source.span(base + start, base + end);
                let placement = sequence_placement(source, lexicon, unit, span);
                if !matches!(placement, Placement::Leading | Placement::Detached)
                    && end == body.len()
                {
                    add(start, end, kind, Placement::Attached);
                } else {
                    let kind = if kind == After && !matches!(*word, "以後" | "以后") {
                        After
                    } else {
                        Reference
                    };
                    add(start, end, kind, placement);
                }
            }
        }
    }

    for (start, ch) in text.char_indices() {
        if !"過过不片半少一許许".contains(ch) {
            continue;
        }
        let tail = &text[start..];
        if let Some(len) = tail
            .char_indices()
            .map(|(byte, ch)| byte + ch.len_utf8())
            .take(12)
            .filter(|&end| {
                let phrase = &tail[..end];
                elapsed_order_cue(phrase)
                    || ["之後", "之后"]
                        .iter()
                        .any(|suffix| phrase.strip_suffix(suffix).is_some_and(elapsed_order_cue))
            })
            .last()
        {
            let span = source.span(base + start, base + start + len);
            add(
                start,
                start + len,
                Elapsed,
                sequence_placement(source, lexicon, unit, span),
            );
        }
    }

    if text.contains(['前', '後', '后']) {
        let mut start = unit.evidence.start_char;
        let end = unit.evidence.end_char;
        while let Some((backward, span)) = crate::timeline::written_duration(
            source.slice(&Span {
                start_char: start,
                end_char: end,
            }),
            start,
        ) {
            let short = !backward
                && !source
                    .slice(&span)
                    .contains(['年', '月', '日', '天', '週', '周', '星']);
            add(
                source.bytes[span.start_char] - base,
                source.bytes[span.end_char] - base,
                if short { Elapsed } else { Reference },
                sequence_placement(source, lexicon, unit, span),
            );
            start = span.end_char;
        }
    }
    found.sort_by_key(|cue| (cue.span.start_char, std::cmp::Reverse(cue.span.end_char)));
    let mut end = unit.evidence.start_char;
    found.retain(|cue| {
        if cue.span.start_char < end {
            return false;
        }
        end = cue.span.end_char;
        true
    });
    found
}

fn paired_marker(
    source: &Source<'_>,
    lexicon: &Lexicon<'_>,
    unit: &Unit,
    word: char,
) -> Option<Span> {
    let text = source.slice(&unit.evidence);
    let base = source.bytes[unit.evidence.start_char];
    text.match_indices(word).find_map(|(offset, _)| {
        let start = base + offset;
        let end = start + word.len_utf8();
        let tail = &text[offset + word.len_utf8()..];
        if tail.starts_with(['前', '生', '後', '后', '也'])
            || trim_clause_end(tail.trim()).is_empty()
            || temporal_bridge(source, lexicon, base, start, None).is_none()
        {
            return None;
        }
        let span = source.span(start, end);
        (following_lexical_head(source, lexicon, unit, span)
            && !inside_lexical_term(source, lexicon, unit.evidence, span))
        .then_some(span)
    })
}

#[derive(Clone, Copy)]
enum Anchor {
    End(usize),
    Start(usize),
}

struct Resolver<'a, 'source> {
    source: &'a Source<'source>,
    lexicon: &'a Lexicon<'a>,
    units: &'a [Unit],
    scopes: &'a [UnitScope],
    frames: &'a [Option<DisposalFrame<'a>>],
    clauses: &'a [ScopedClause],
    indices: Vec<Vec<usize>>,
}

impl Resolver<'_, '_> {
    fn select(&self, unit: usize, anchor: Anchor) -> Option<usize> {
        let source = self.source;
        let lexicon = self.lexicon;
        let mut candidates = self.indices.get(unit)?.iter().copied().filter(|&index| {
            let clause = &self.clauses[index];
            let head = clause.candidate.predicate;
            temporal_endpoint(
                source,
                clause,
                &self.units[unit],
                &self.scopes[unit],
                self.frames[unit].as_ref(),
            ) && !inside_lexical_term(source, lexicon, clause.clause, head)
                && match anchor {
                    Anchor::End(end) => {
                        let bound = source.bytes[head.end_char] <= end
                            && grounded_action_tail(source, lexicon, clause, end, true);
                        bound && written_prior_head(source, lexicon, clause, false)
                    }
                    Anchor::Start(start) => {
                        let end = source.bytes[head.start_char];
                        let tail = source.slice(&Span {
                            start_char: head.end_char,
                            end_char: clause.clause.end_char,
                        });
                        start <= end
                            && known_action_head(source, lexicon, clause)
                            && temporal_bridge(source, lexicon, start, end, None).is_some()
                            && !super::contains_any(
                                tail,
                                &[
                                    "的時間",
                                    "的时间",
                                    "的時機",
                                    "的时机",
                                    "的時候",
                                    "的时候",
                                    "的日子",
                                    "的前提",
                                ],
                            )
                    }
                }
        });
        let only = candidates.next()?;
        candidates.next().is_none().then_some(only)
    }

    fn adjacent(&self, left: usize, right: usize) -> bool {
        let (Some(left), Some(right)) = (self.units.get(left), self.units.get(right)) else {
            return false;
        };
        let span = Span {
            start_char: left.evidence.end_char,
            end_char: right.evidence.start_char,
        };
        if right.first_in_line {
            local_line_gap(self.source, left.evidence, right.evidence)
        } else {
            self.source.slice(&span).chars().all(char::is_whitespace)
        }
    }

    fn prior(&self, owner: usize) -> Option<usize> {
        let left = owner.checked_sub(1)?;
        if !self.adjacent(left, owner) {
            return None;
        }
        let clause = self.units[left].evidence;
        let text = self.source.slice(&clause);
        if !text.ends_with(['。', '.', '，', ',', '；', ';']) {
            return None;
        }
        self.select(
            left,
            Anchor::End(self.source.bytes[clause.start_char] + trim_clause_end(text).len()),
        )
    }

    fn following(&self, owner: usize, detached: bool) -> Option<usize> {
        let right = owner + 1;
        if !self.adjacent(owner, right)
            || (detached && self.units[right].sentence != self.units[owner].sentence)
            || (!detached
                && !self
                    .source
                    .slice(&self.units[owner].evidence)
                    .ends_with(['，', ',', '；', ';']))
        {
            return None;
        }
        self.select(
            right,
            Anchor::Start(self.source.bytes[self.units[right].evidence.start_char]),
        )
    }

    fn bind(&self, owner: usize, cue: WrittenCue) -> ClauseOrderCue {
        let start = self.source.bytes[cue.span.start_char];
        let end = self.source.bytes[cue.span.end_char];
        // Scope the marker at its end so negation inside 不知過了多久 is not a clause operator.
        let scope_marker = ClauseCandidate::new(Span {
            start_char: cue.span.end_char - 1,
            end_char: cue.span.end_char,
        });
        let scope = candidate_scope(self.source, &self.scopes[owner], &scope_marker).0;
        let (before, after) = if scope != ClauseScope::Narrated || cue.kind == Reference {
            (None, None)
        } else {
            match cue.placement {
                Placement::Leading => (self.prior(owner), self.select(owner, Anchor::Start(end))),
                Placement::Interior => (
                    self.select(owner, Anchor::End(start)),
                    self.select(owner, Anchor::Start(end)),
                ),
                Placement::Detached => (self.prior(owner), self.following(owner, true)),
                Placement::Attached => {
                    let anchor = self.select(owner, Anchor::End(start));
                    let following = self.following(owner, false);
                    if cue.kind == Before {
                        (following, anchor)
                    } else {
                        (anchor, following)
                    }
                }
                Placement::Paired(first) => (
                    self.select(owner - 1, Anchor::Start(self.source.bytes[first.end_char])),
                    self.select(owner, Anchor::Start(end)),
                ),
            }
        };
        ClauseOrderCue {
            kind: cue.kind,
            cue: cue.span,
            paired_cue: match cue.placement {
                Placement::Paired(first) => Some(first),
                _ => None,
            },
            scope,
            before,
            after: after.filter(|&after| Some(after) != before),
        }
    }
}

pub(super) fn resolve<'a>(
    source: &Source<'_>,
    lexicon: &'a Lexicon<'a>,
    units: &[Unit],
    scopes: &[UnitScope],
    frames: &[Option<DisposalFrame<'a>>],
    clauses: &[ScopedClause],
) -> Vec<ClauseOrderCue> {
    let mut indices = vec![Vec::new(); units.len()];
    for (index, clause) in clauses.iter().enumerate() {
        let unit = units.partition_point(|unit| unit.evidence.end_char <= clause.clause.start_char);
        indices[unit].push(index);
    }
    let resolver = Resolver {
        source,
        lexicon,
        units,
        scopes,
        frames,
        clauses,
        indices,
    };
    let mut result = Vec::new();
    for (owner, unit) in units.iter().enumerate() {
        result.extend(
            written_cues(source, lexicon, unit, &scopes[owner])
                .into_iter()
                .map(|cue| resolver.bind(owner, cue)),
        );
        if owner > 0
            && units[owner - 1].sentence == unit.sentence
            && let Some(first) = paired_marker(source, lexicon, &units[owner - 1], '先')
            && let Some(span) = paired_marker(source, lexicon, unit, '再')
        {
            result.push(resolver.bind(
                owner,
                WrittenCue {
                    kind: FirstThen,
                    span,
                    placement: Placement::Paired(first),
                },
            ));
        }
    }
    result.sort_by_key(|cue| cue.cue.start_char);
    result
}
