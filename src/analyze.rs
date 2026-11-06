use std::collections::HashMap;

use crate::language::*;
use crate::text::{Analyzer, Locale, TokenKind};
use crate::{Analysis, Event, Lexicon, Review, Span, TextSection, TextUnit};

mod linking;
mod speech;

pub use linking::{
    ClauseCandidate, ClauseOrderAdvisory, ClauseOrderBinding, ClauseOrderCue, ClauseOrderCueKind,
    ClauseOrderDiagnostic, ClauseOrderEndpoint, ClauseOrderProbe, ClauseOrderSide,
    ClauseOrderWindow, ClausePrecedence, ClauseResultLink, ClauseScope, DurationObservation,
    LinkedClauses, RankedClauseOrderCue, ReadingAction, ScopedClause, VerifiedClauseEvidence,
    VerifiedClauseHead,
};
pub use speech::{SpeechAct, SpeechActKind};

struct Source<'a> {
    text: &'a str,
    bytes: Vec<usize>,
    actor_tokens: Option<Vec<(usize, usize)>>,
}

impl<'a> Source<'a> {
    fn new(text: &'a str) -> Self {
        let mut bytes: Vec<_> = text.char_indices().map(|(offset, _)| offset).collect();
        bytes.push(text.len());
        Self {
            text,
            bytes,
            actor_tokens: None,
        }
    }

    fn slice(&self, span: &Span) -> &'a str {
        &self.text[self.bytes[span.start_char]..self.bytes[span.end_char]]
    }

    fn span(&self, start: usize, end: usize) -> Span {
        Span {
            start_char: self
                .bytes
                .binary_search(&start)
                .expect("character boundary"),
            end_char: self.bytes.binary_search(&end).expect("character boundary"),
        }
    }

    fn trim(&self, start: usize, end: usize) -> Option<Span> {
        let text = &self.text[start..end];
        let is_margin = |ch: char| ch.is_whitespace() || ch == '\u{feff}';
        let leading = text.trim_start_matches(is_margin);
        let body = leading.trim_end_matches(is_margin);
        (!body.is_empty()).then(|| {
            let start = start + text.len() - leading.len();
            self.span(start, start + body.len())
        })
    }

    fn first_name<'lexicon>(
        &self,
        start: usize,
        end: usize,
        lexicon: &Lexicon<'lexicon>,
    ) -> Option<(usize, &'lexicon str, &'lexicon str)> {
        let Some(tokens) = &self.actor_tokens else {
            return first_name(&self.text[start..end], lexicon);
        };
        let &(offset, actor) = tokens.get(tokens.partition_point(|&(offset, _)| offset < start))?;
        let (word, name) = lexicon.actors[actor];
        (offset + word.len() <= end).then_some((offset - start, word, name))
    }

    fn has_speech(&self, text: &str) -> bool {
        contains_any(text, SPEECH)
            || (self.actor_tokens.is_some() && contains_any(text, SPEECH_CONTINUATION))
    }
}

const SPEECH_CONTINUATION: &[&str] = &["說下去", "说下去"];

fn contains_any(text: &str, terms: &[&str]) -> bool {
    terms.iter().any(|term| text.contains(term))
}

fn starts_any(text: &str, terms: &[&str]) -> bool {
    terms.iter().any(|term| text.starts_with(term))
}

fn ends_any(text: &str, terms: &[&str]) -> bool {
    terms.iter().any(|term| text.ends_with(term))
}

fn quote_end(ch: char) -> Option<char> {
    match ch {
        '“' => Some('”'),
        '‘' => Some('’'),
        '「' => Some('」'),
        '『' => Some('』'),
        '"' => Some('"'),
        _ => None,
    }
}

fn track_quote(text: &str, offset: usize, ch: char, stack: &mut Vec<char>) -> bool {
    if stack.last() == Some(&ch) {
        stack.pop();
    } else if let Some(end) = quote_end(ch)
        && text[offset + ch.len_utf8()..].contains(end)
    {
        stack.push(end);
    } else {
        return false;
    }
    true
}

fn split_outside_quotes(text: &str, boundary: impl Fn(char) -> bool) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut stack = Vec::new();
    let mut start = 0;
    for (offset, ch) in text.char_indices() {
        if !track_quote(text, offset, ch, &mut stack) && stack.is_empty() && boundary(ch) {
            let end = offset + ch.len_utf8();
            ranges.push((start, end));
            start = end;
        }
    }
    if start < text.len() {
        ranges.push((start, text.len()));
    }
    ranges
}

struct Unit {
    evidence: Span,
    sentence: Span,
    speech_context: Span,
    quote: bool,
    first_in_line: bool,
}

fn append_narration(
    source: &Source<'_>,
    units: &mut Vec<Unit>,
    sentence: &Span,
    start: usize,
    end: usize,
    first_in_line: &mut bool,
) {
    for (left, right) in split_outside_quotes(&source.text[start..end], |ch| {
        matches!(ch, '，' | ',' | '；' | ';')
    }) {
        if let Some(evidence) = source.trim(start + left, start + right) {
            units.push(Unit {
                evidence,
                sentence: *sentence,
                speech_context: *sentence,
                quote: false,
                first_in_line: std::mem::take(first_in_line),
            });
        }
    }
}

fn is_dialogue(source: &Source<'_>, body: &str, before: &str, after: &str) -> bool {
    contains_any(body, &["。", "！", "？", "!", "?"])
        || (body.chars().count() >= 5
            && (source.has_speech(before)
                || source.has_speech(after)
                || (before.trim().is_empty() && after.trim().is_empty())))
}

fn append_sentence(
    source: &Source<'_>,
    units: &mut Vec<Unit>,
    start: usize,
    end: usize,
    first_in_line: &mut bool,
) {
    let Some(sentence) = source.trim(start, end) else {
        return;
    };
    let text = &source.text[start..end];
    let mut stack = Vec::new();
    let mut open_at = 0;
    let mut next = 0;
    let mut previous_quote: Option<usize> = None;
    for (offset, ch) in text.char_indices() {
        if stack.last() == Some(&ch) {
            stack.pop();
            if stack.is_empty() {
                let open = open_at + text[open_at..].chars().next().unwrap().len_utf8();
                let end_quote = offset + ch.len_utf8();
                if is_dialogue(
                    source,
                    &text[open..offset],
                    &text[next..open_at],
                    &text[end_quote..],
                ) {
                    let evidence = source.span(start + open_at, start + end_quote);
                    let mut speech_context = sentence;
                    if source.actor_tokens.is_some() {
                        speech_context.start_char = source
                            .span(start + next, start + next)
                            .start_char
                            .max(sentence.start_char);
                        if let Some(index) = previous_quote {
                            units[index].speech_context.end_char = evidence.start_char;
                        }
                    }
                    append_narration(
                        source,
                        units,
                        &sentence,
                        start + next,
                        start + open_at,
                        first_in_line,
                    );
                    previous_quote = Some(units.len());
                    units.push(Unit {
                        evidence,
                        sentence,
                        speech_context,
                        quote: true,
                        first_in_line: std::mem::take(first_in_line),
                    });
                    next = end_quote;
                }
            }
        } else if let Some(close) = quote_end(ch)
            && text[offset + ch.len_utf8()..].contains(close)
        {
            if stack.is_empty() {
                open_at = offset;
            }
            stack.push(close);
        }
    }
    append_narration(source, units, &sentence, start + next, end, first_in_line);
}

fn split_units(
    source: &mut Source<'_>,
    title: &str,
    lexicon: &Lexicon<'_>,
    narrative: Option<&NarrativeAnalyzer<'_>>,
) -> Vec<Unit> {
    let end = earliest(&source.text.to_ascii_lowercase(), lexicon.footers)
        .map_or(source.text.len(), |(offset, _)| offset);
    let mut units = Vec::new();
    let mut start = 0;
    for (line_number, line) in source.text[..end].split_inclusive('\n').enumerate() {
        let line_start = start;
        start += line.len();
        let trimmed = line.trim_matches(|ch: char| ch.is_whitespace() || ch == '\u{feff}');
        if !title.is_empty()
            && line_number < 4
            && (trimmed == title
                || trimmed
                    .strip_suffix(title)
                    .is_some_and(|prefix| (1..=24).contains(&prefix.trim().chars().count())))
        {
            continue;
        }
        let end = ["<script", "<div", "<a href", "<iframe", "<!--"]
            .iter()
            .chain(lexicon.line_footers.iter())
            .filter_map(|marker| line.find(marker))
            .min()
            .unwrap_or(line.len());
        if let Some(narrative) = narrative {
            narrative.append_line(source, &mut units, line_start, &line[..end]);
            continue;
        }
        let mut first_in_line = true;
        for (left, right) in split_outside_quotes(&line[..end], |ch| {
            matches!(ch, '。' | '！' | '？' | '!' | '?')
        }) {
            append_sentence(
                source,
                &mut units,
                line_start + left,
                line_start + right,
                &mut first_in_line,
            );
        }
    }
    units
}

#[derive(Clone)]
struct Actor {
    name: String,
    evidence: Span,
}

fn first_name<'a>(text: &str, lexicon: &Lexicon<'a>) -> Option<(usize, &'a str, &'a str)> {
    lexicon
        .actors
        .iter()
        .filter_map(|&(word, name)| text.find(word).map(|offset| (offset, word, name)))
        .min_by_key(|(offset, word, _)| (*offset, std::cmp::Reverse(word.len())))
}

fn actor_at(source: &Source<'_>, base: usize, hit: (usize, &str, &str)) -> Actor {
    let (offset, word, name) = hit;
    Actor {
        name: name.to_owned(),
        evidence: source.span(base + offset, base + offset + word.len()),
    }
}

fn named_subject(source: &Source<'_>, span: &Span, lexicon: &Lexicon<'_>) -> Option<Actor> {
    let text = source.slice(span);
    let start = source.bytes[span.start_char];
    let Some(hit) = source.first_name(start, start + text.len(), lexicon) else {
        return title_subject(source, start, text, lexicon);
    };
    let prefix = &text[..hit.0];
    let suffix = &text[hit.0 + hit.1.len()..];
    if prefix.chars().count() <= 16
        && predicate(prefix, lexicon).is_none()
        && !contains_any(
            prefix,
            &[
                "把", "將", "讓", "望著", "看著", "陪著", "不負", "直奔", "幫助", "輔助", "原諒",
                "按照",
            ],
        )
        && !starts_any(
            suffix,
            &[
                "的功法",
                "的身影",
                "的事情",
                "的身體",
                "身側",
                "身后",
                "身後",
                "身邊",
                "所在",
                "所說",
            ],
        )
    {
        Some(actor_at(source, start, hit))
    } else {
        title_subject(source, start, text, lexicon)
    }
}

const SUBJECT_TITLES: &[&str] = &[
    "護法", "长老", "長老", "仙子", "真人", "老祖", "掌門", "宗主", "堂主", "道友", "居士", "尊者",
    "大師", "大夫", "老者", "道士", "童子", "魔君", "上人",
];

fn title_subject(
    source: &Source<'_>,
    base: usize,
    text: &str,
    lexicon: &Lexicon<'_>,
) -> Option<Actor> {
    let lead = text.trim_start_matches(|ch: char| {
        ch.is_whitespace() || matches!(ch, '，' | ',' | '。' | '：' | ':')
    });
    let lead = [
        "那位",
        "這位",
        "一位",
        "那名",
        "這名",
        "一名",
        "這時",
        "這時候",
    ]
    .iter()
    .find_map(|prefix| lead.strip_prefix(prefix))
    .unwrap_or(lead);
    let (offset, title) = earliest(lead, SUBJECT_TITLES)?;
    let qualifier = &lead[..offset];
    if !(1..=4).contains(&qualifier.chars().count())
        || !qualifier.chars().all(|ch| ('一'..='龯').contains(&ch))
        || qualifier
            .chars()
            .any(|ch| "的了著在有把與將還向那這是從問道告讓找由聽見".contains(ch))
    {
        return None;
    }
    let end = offset + title.len();
    let suffix = &lead[end..];
    let following = suffix
        .strip_prefix("突然")
        .or_else(|| suffix.strip_prefix("當即"))
        .or_else(|| suffix.strip_prefix("微微"))
        .or_else(|| suffix.strip_prefix("也"))
        .unwrap_or(suffix);
    let direct_predicate = predicate(following, lexicon).is_some_and(|(_, at, _)| at == 0)
        || (following.starts_with(['把', '將', '将']) && predicate(following, lexicon).is_some())
        || starts_any(following, SPEECH)
        || starts_any(following, &["聞言", "闻言", "笑了", "冷哼"]);
    if !direct_predicate
        && !suffix
            .trim_matches([',', '，', '。', ' ', '：', ':'])
            .is_empty()
    {
        return None;
    }
    let start = base + text.len() - lead.len();
    Some(Actor {
        name: lead[..end].to_owned(),
        evidence: source.span(start, start + end),
    })
}

fn named_speaker_after(
    source: &Source<'_>,
    start: usize,
    end: usize,
    lexicon: &Lexicon<'_>,
) -> Option<Actor> {
    let after = &source.text[start..end];
    if let Some(hit) = source.first_name(start, end, lexicon) {
        let phrase = &after[hit.0 + hit.1.len()..];
        if after[..hit.0].chars().count() < 6 && source.has_speech(phrase) {
            return Some(actor_at(source, start, hit));
        }
    }
    None
}

fn speech_actor(source: &Source<'_>, unit: &Unit, lexicon: &Lexicon<'_>) -> Option<Actor> {
    let left = source.bytes[unit.speech_context.start_char];
    let right = source.bytes[unit.speech_context.end_char];
    let start = source.bytes[unit.evidence.start_char];
    let end = source.bytes[unit.evidence.end_char];
    let before = &source.text[left..start];
    let after = &source.text[end..right];
    let named_before = || {
        let hit = source.first_name(left, start, lexicon)?;
        source
            .has_speech(&before[hit.0 + hit.1.len()..])
            .then(|| actor_at(source, left, hit))
    };
    let title_before = || {
        source
            .has_speech(before)
            .then(|| title_subject(source, left, before, lexicon))
            .flatten()
    };
    // A tag that introduces the next quote must not replace this quote's explicit speaker.
    if unit.speech_context.end_char < unit.sentence.end_char
        && let Some(actor) = named_before().or_else(title_before)
    {
        return Some(actor);
    }
    if let Some(actor) = named_speaker_after(source, end, right, lexicon) {
        return Some(actor);
    }
    if let Some(actor) = named_before() {
        return Some(actor);
    }
    if source.has_speech(after)
        && let Some(actor) = title_subject(source, end, after, lexicon)
    {
        return Some(actor);
    }
    if let Some(actor) = title_before() {
        return Some(actor);
    }
    let right = if unit.speech_context.end_char < unit.sentence.end_char {
        right
    } else {
        source.bytes[(unit.evidence.end_char + 165).min(source.bytes.len() - 1)]
    };
    let remainder = &source.text[end..right];
    if let Some((offset, _)) = remainder.match_indices("正是").next() {
        let lead = &remainder[..offset];
        let identity = remainder[offset..]
            .split(['。', '\n'])
            .next()
            .unwrap_or_default();
        if contains_any(lead, &["面容", "面孔", "容貌"])
            && let Some(hit) =
                source.first_name(end + offset, end + offset + identity.len(), lexicon)
        {
            return Some(actor_at(source, end + offset, hit));
        }
    }
    None
}

fn earliest<'a>(text: &str, words: &'a [&'a str]) -> Option<(usize, &'a str)> {
    words
        .iter()
        .filter_map(|word| text.find(word).map(|offset| (offset, *word)))
        .min_by_key(|(offset, word)| (*offset, std::cmp::Reverse(word.len())))
}

fn directly_attributed(
    source: &Source<'_>,
    unit: &Unit,
    actor: &Actor,
    lexicon: &Lexicon<'_>,
) -> bool {
    let tag_end = if actor.evidence.start_char >= unit.evidence.end_char {
        unit.speech_context.end_char
    } else {
        unit.evidence.start_char
    };
    if actor.evidence.start_char < unit.speech_context.start_char
        || actor.evidence.end_char > tag_end
    {
        return false;
    }
    let start = source.bytes[actor.evidence.end_char];
    let tag = &source.text[start..source.bytes[tag_end]];
    let cue = [earliest(tag, SPEECH), earliest(tag, SPEECH_CONTINUATION)]
        .into_iter()
        .flatten()
        .map(|(offset, _)| offset)
        .min();
    cue.is_some_and(|offset| {
        let lead = &tag[..offset];
        source.first_name(start, start + offset, lexicon).is_none()
            && !actual_dream(lead)
            && !contains_any(lead, PLANNED)
            && !contains_any(
                lead,
                &[
                    "聽", "听", "看著", "看着", "本想", "原想", "正想", "差點", "差点", "險些",
                    "险些",
                ],
            )
            && !ends_any(lead.trim_end(), &["想", "欲", "要"])
    })
}

fn trim_clause_end(text: &str) -> &str {
    text.trim_end_matches(|ch: char| ch.is_whitespace() || "。.!！,，;；…".contains(ch))
}

fn ends_with_question_particle(text: &str) -> bool {
    trim_clause_end(text).ends_with(['嗎', '吗'])
}

fn append_reported_actions(
    source: &Source<'_>,
    unit: &Unit,
    actor: &Actor,
    lexicon: &Lexicon<'_>,
    events: &mut Vec<Event>,
) {
    if !directly_attributed(source, unit, actor, lexicon) {
        return;
    }
    let start = source.bytes[unit.evidence.start_char + 1];
    let end = source.bytes[unit.evidence.end_char - 1];
    let body = &source.text[start..end];
    if body.contains(['？', '?'])
        || ends_with_question_particle(body)
        || contains_any(body, HYPOTHETICAL)
        || actual_dream(body)
    {
        return;
    }
    for (left, right) in split_outside_quotes(body, |ch| {
        matches!(ch, '，' | ',' | '；' | ';' | '。' | '！' | '？' | '!' | '?')
    }) {
        let Some(span) = source.trim(start + left, start + right) else {
            continue;
        };
        let clause = source.slice(&span);
        let Some((kind, offset, word)) = predicate(clause, lexicon) else {
            continue;
        };
        let lead = clause[..offset].trim();
        let Some(modifier) = ["我", "讓我", "让我"]
            .into_iter()
            .find_map(|subject| lead.strip_prefix(subject))
        else {
            continue;
        };
        let modifier = modifier.trim();
        let tail = &clause[offset + word.len()..];
        let experienced =
            matches!(modifier, "曾" | "曾經" | "曾经") && tail.starts_with(['過', '过']);
        if !matches!(
            modifier,
            "" | "曾"
                | "曾經"
                | "曾经"
                | "已經"
                | "已经"
                | "無意"
                | "无意"
                | "碰巧"
                | "剛才"
                | "刚才"
        ) || !(word.ends_with('了') || tail.starts_with('了') || experienced)
            || ends_with_question_particle(clause)
            || contains_any(clause, PLANNED)
            || realm(clause, body, lexicon).is_some()
        {
            continue;
        }
        events.push(Event {
            kind: kind.to_owned(),
            status: "reported".into(),
            actor: Some(actor.name.clone()),
            object: object_after(source, span, offset, word, kind, lexicon),
            action: excerpt(clause),
            evidence: vec![span, actor.evidence],
            recap: true,
        });
    }
}

fn predicate(text: &str, lexicon: &Lexicon<'_>) -> Option<(&'static str, usize, &'static str)> {
    [
        ("movement", MOVEMENT),
        ("encounter", ENCOUNTER),
        ("decision", DECISION),
        ("combat", COMBAT),
        ("acquisition", ACQUISITION),
        ("action", ACTION),
    ]
    .into_iter()
    .filter_map(|(kind, terms)| {
        earliest(text, terms)
            .filter(|(offset, word)| {
                if kind != "movement" {
                    return true;
                }
                let target = &text[offset + word.len()..];
                if *word == "出了" && place_name(target, lexicon).is_none() {
                    return false;
                }
                let prefix: String = target.chars().take(14).collect();
                !contains_any(
                    &prefix,
                    &[
                        "睡夢中",
                        "夢境中",
                        "沉思",
                        "修煉狀態",
                        "修仙之路",
                        "歧途",
                        "話題",
                        "軌道",
                    ],
                )
            })
            .map(|(offset, word)| (kind, offset, word))
    })
    .min_by_key(|(_, offset, word)| (*offset, std::cmp::Reverse(word.len())))
}

fn place_name<'a>(text: &str, lexicon: &Lexicon<'a>) -> Option<&'a str> {
    earliest(text, lexicon.places).map(|(_, place)| place)
}

struct Realm<'a> {
    offset: usize,
    target: &'a str,
    outcome: &'static str,
}

fn realm<'a>(text: &str, local_sentence: &str, lexicon: &Lexicon<'a>) -> Option<Realm<'a>> {
    let candidates = lexicon.ranks.iter().flat_map(|&(word, target)| {
        text.match_indices(word).filter_map(move |(offset, _)| {
            let before = &text[..offset];
            let after = &text[offset + word.len()..];
            let tail = after.strip_prefix('期').unwrap_or(after);
            if after.starts_with('丹')
                || ends_any(before, &["第二", "主"])
                || ends_any(before, lexicon.rank_blocked_prefixes)
                || contains_any(before, &["侵占", "奪舍", "夺舍", "同化", "反被", "抹去"])
                || starts_any(tail, &["成功率", "幾率", "率", "的希望", "的關鍵", "經驗"])
                || contains_any(
                    tail,
                    &["成功的關鍵", "成功的条件", "成功的條件", "成功的幾率"],
                )
            {
                return None;
            }
            let advancement = [
                "進入", "进入", "進階", "进阶", "晉階", "晋阶", "突破", "跨入", "踏入", "踏進",
                "邁入", "達", "躋身",
            ]
            .into_iter()
            .find(|verb| {
                before
                    .trim_end_matches(['了', '的', '到', '至'])
                    .ends_with(verb)
            });
            let assertion_scope = before
                .rsplit(['。', '！', '？', '!', '?', '，', ','])
                .next()
                .unwrap_or_default();
            let ability = contains_any(
                assertion_scope,
                &[
                    "如何", "就可", "便可", "方可", "方能", "就能", "才可", "才能", "可以", "能夠",
                    "能够", "有望", "需要", "足以", "想要", "辦法", "方法", "秘訣", "秘方", "以期",
                    "倘若", "假如",
                ],
            ) || starts_any(tail, &["的方法", "的辦法", "的途徑", "的秘訣", "之前"]);
            let realized = advancement.is_some_and(|verb| {
                let without_end = before.trim_end_matches(['了', '的', '到', '至']);
                let prefix = without_end.strip_suffix(verb).unwrap_or_default();
                before[without_end.len()..].contains('了')
                    || ends_any(
                        prefix,
                        &[
                            "終于", "終於", "终于", "總算", "已", "已經", "已然", "真的", "當真",
                            "果然", "竟然", "這才", "才", "遂",
                        ],
                    )
                    || starts_any(tail, &["了", "成功"])
            });
            let outcome = if starts_any(
                tail,
                &["未成", "未成功", "沒成", "失敗", "無望", "根本無望"],
            ) || ends_any(before, &["未能", "沒能", "無法", "未曾"])
            {
                "failed"
            } else if ability && (advancement.is_some() || starts_any(tail, &["成功", "大成"]))
            {
                "hypothetical"
            } else if (lexicon.formed_ranks.contains(&word)
                && ends_any(before, &["來結成", "来结成"]))
                || starts_any(tail, &["沖關", "衝關"])
                || contains_any(before, PLANNED)
                || ends_any(before, &["要", "想", "開始", "試著", "嘗試", "趕緊"])
            {
                "planned"
            } else if starts_any(tail, &["成功", "大成"])
                || realized
                || (lexicon.formed_ranks.contains(&word)
                    && ends_any(before, &["結成了", "結成", "结成了", "结成"]))
                || (starts_any(after, &["期", "境界"])
                    && contains_any(local_sentence, &["沖關成功", "衝關成功", "突破成功"])
                    && ends_any(before, &["是", "成為"]))
            {
                "occurred"
            } else if advancement.is_some() {
                "uncertain"
            } else {
                return None;
            };
            Some(Realm {
                offset,
                target,
                outcome,
            })
        })
    });
    candidates.min_by_key(|hit| (!matches!(hit.outcome, "occurred" | "failed"), hit.offset))
}

fn temporal_shift(text: &str) -> Option<&'static str> {
    let text = text
        .trim_start_matches(|ch: char| matches!(ch, '…' | '。' | '“' | '「') || ch.is_whitespace());
    if starts_any(
        text,
        &[
            "次日",
            "翌日",
            "第二天",
            "第三天",
            "隔天",
            "轉眼",
            "沒過多久",
            "不久后",
            "不久後",
            "片刻后",
            "片刻後",
            "這一日",
            "到了晚上",
            "夜深",
            "到了傍晚",
        ],
    ) {
        return Some("main");
    }
    let mut chars = text.chars().peekable();
    let mut counted = false;
    while chars.peek().is_some_and(|ch| {
        "一二三四五六七八九十百千萬兩幾數半多個个余餘零〇第".contains(*ch) || ch.is_ascii_digit()
    }) {
        counted = true;
        chars.next();
    }
    let unit = chars.next()?;
    if !counted || !"年月日時天刻晚".contains(unit) {
        return None;
    }
    match chars.next() {
        Some('前') => Some("flashback"),
        Some('後' | '后') => Some("main"),
        _ if text.starts_with('第') && "日天晚".contains(unit) => Some("main"),
        _ => None,
    }
}

fn actual_dream(text: &str) -> bool {
    contains_any(text, DREAM) || (text.starts_with('在') && text.contains("睡夢中"))
}

fn context_for(text: &str, previous: &'static str) -> &'static str {
    if actual_dream(text) {
        "dream"
    } else if (previous == "dream"
        && (contains_any(text, &["醒了", "醒來", "夢醒", "梦醒", "早上起來"])
            || temporal_shift(text) == Some("main")))
        || starts_any(
            text,
            &["回過神", "回过神", "回到眼前", "眼下", "如今", "現在"],
        )
    {
        "main"
    } else if contains_any(
        text,
        &["回想著", "回想起", "回憶起", "回忆起", "想起了", "想起當年"],
    ) || starts_any(text, &["當年", "早在", "多年前"])
        || temporal_shift(text) == Some("flashback")
    {
        "flashback"
    } else if starts_any(text, REPORTED) {
        "reported"
    } else if matches!(previous, "flashback" | "dream") {
        previous
    } else {
        "main"
    }
}

fn context_for_unit(unit: &Unit, text: &str, previous: &'static str) -> &'static str {
    if !unit.quote
        && (unit.first_in_line
            || actual_dream(text)
            || (previous == "dream" && contains_any(text, &["醒來", "醒了", "早上起來"]))
            || contains_any(text, &["回想著", "回想起", "想起了", "回憶起"]))
    {
        context_for(text, previous)
    } else {
        previous
    }
}

fn event_status(
    text: &str,
    earlier: &str,
    context: &str,
    quote: bool,
    known_actor: bool,
    realm: Option<&Realm<'_>>,
    kind: &str,
) -> &'static str {
    if context == "dream" {
        "dream"
    } else if realm.is_some_and(|hit| hit.outcome == "hypothetical")
        || contains_any(text, HYPOTHETICAL)
        || starts_any(text, &["若", "假使"])
        || ((contains_any(earlier, HYPOTHETICAL) || starts_any(earlier, &["若", "假使"]))
            && !starts_any(
                text,
                &["但", "然而", "不過", "結果", "最終", "終于", "終於"],
            ))
    {
        "hypothetical"
    } else if realm.is_some_and(|hit| hit.outcome == "failed")
        || (realm.is_none() && starts_any(text, FAILURE))
    {
        "failed"
    } else if (contains_any(text, PLANNED) && kind != "decision")
        || realm.is_some_and(|hit| hit.outcome == "planned")
    {
        "planned"
    } else if context == "reported"
        || contains_any(text, REPORTED)
        || (quote && (!known_actor || realm.is_none()))
    {
        "reported"
    } else if !known_actor || realm.is_some_and(|hit| hit.outcome == "uncertain") {
        "uncertain"
    } else {
        "occurred"
    }
}

fn object_after(
    source: &Source<'_>,
    evidence: Span,
    offset: usize,
    word: &str,
    kind: &str,
    lexicon: &Lexicon<'_>,
) -> Option<String> {
    let start = source.bytes[evidence.start_char] + offset + word.len();
    let end = source.bytes[evidence.end_char];
    let tail = &source.text[start..end];
    if kind == "movement" {
        return place_name(tail, lexicon).map(str::to_owned);
    }
    if matches!(kind, "encounter" | "combat")
        && let Some((_, _, name)) = source.first_name(start, end, lexicon)
    {
        return Some(name.into());
    }
    lexicon
        .objects
        .iter()
        .filter_map(|&(surface, canonical)| {
            tail.find(surface).map(|index| (index, surface, canonical))
        })
        .min_by_key(|(index, surface, _)| (*index, std::cmp::Reverse(surface.len())))
        .map(|(_, _, canonical)| canonical.to_owned())
}

/// Source ranges for a structured event in an analysis.
///
/// The linked event records whether the action occurred and who performed it.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ClauseFrame {
    /// Index into the analysis's event list.
    pub event_index: usize,
    /// The original verb or verb phrase.
    pub predicate: Span,
    /// The source range of a single written subject, even if its identity is unknown.
    /// Compound or unclear subjects have no range.
    pub actor_surface: Option<Span>,
    /// The person or object that the action affects.
    pub patient: Span,
    /// The stated result, when the text links it to the action.
    pub result: Option<Span>,
}

struct DisposalFrame<'lexicon> {
    kind: &'static str,
    verb: &'static str,
    predicate: Span,
    actor_surface: Option<Span>,
    actor: Option<Actor>,
    inherit_actor: bool,
    patient: Span,
    patient_name: Option<&'lexicon str>,
    result: Option<Span>,
    completed: bool,
    blocked: bool,
}

fn nominal_measure(text: &str) -> Option<&str> {
    let rest =
        text.trim_start_matches(|ch: char| "一二三四五六七八九十兩两幾几0123456789".contains(ch));
    (rest.len() < text.len()).then_some(())?;
    [
        '扇', '本', '卷', '條', '条', '張', '张', '塊', '块', '片', '枚', '個', '个', '只', '件',
        '根', '盞', '盏', '把', '面', '台', '臺',
    ]
    .into_iter()
    .find_map(|classifier| rest.strip_prefix(classifier))
    .map(str::trim_start)
}

fn result_value(source: &Source<'_>, start: usize, end: usize, markers: &[&str]) -> Option<Span> {
    let text = source.text[start..end].trim_start();
    if text.contains(['？', '?'])
        || ends_with_question_particle(text)
        || trim_clause_end(text).ends_with('吧')
    {
        return None;
    }
    let text = text.strip_prefix('了').unwrap_or(text).trim_start();
    let tail = markers
        .iter()
        .find_map(|marker| text.strip_prefix(marker))?;
    let value = trim_clause_end(tail.trim_start());
    if !value.chars().any(char::is_alphanumeric)
        || value.chars().count() > 24
        || ends_any(value, &["次", "遍", "趟", "回"])
        || value.chars().any(|ch| quote_end(ch).is_some())
        || contains_any(value, HYPOTHETICAL)
    {
        return None;
    }
    let start = end - tail.trim_start().len();
    Some(source.span(start, start + value.len()))
}

const SUBJECT_CLASSIFIERS: &[&str] = &[
    "一名", "一位", "這名", "这名", "這位", "这位", "那名", "那位", "這個", "这个", "那個", "那个",
];

fn participant_description(text: &str) -> bool {
    let role = SUBJECT_CLASSIFIERS
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
        .unwrap_or(text);
    matches!(
        role,
        "人" | "陌生人"
            | "匠人"
            | "守衛"
            | "守卫"
            | "侍者"
            | "工人"
            | "士兵"
            | "修士"
            | "學生"
            | "学生"
            | "老師"
            | "老师"
            | "旅人"
            | "行人"
            | "孩子"
    )
}

fn coordinated_actors(text: &str, lexicon: &Lexicon<'_>) -> bool {
    text.split_once(['和', '與', '与', '跟', '及'])
        .is_some_and(|(left, right)| {
            [left.trim(), right.trim()]
                .into_iter()
                .all(|part| lexicon.actors.iter().any(|&(word, _)| word == part))
        })
}

fn disposal_clause_frame<'lexicon>(
    source: &Source<'_>,
    unit: &Unit,
    next: Option<&Unit>,
    lexicon: &Lexicon<'lexicon>,
) -> Option<DisposalFrame<'lexicon>> {
    let text = source.slice(&unit.evidence);
    if unit.quote
        || !text.contains(['把', '將', '将'])
        || text.chars().any(|ch| quote_end(ch).is_some())
    {
        return None;
    }
    let base = source.bytes[unit.evidence.start_char];
    let end = source.bytes[unit.evidence.end_char];
    let negations = &[
        "沒有", "没有", "沒能", "没能", "未能", "不能", "不要", "別", "别", "沒", "没", "未", "不",
    ];
    let modifiers = &[
        "當即", "当即", "隨即", "随即", "立即", "急忙", "連忙", "连忙", "趕忙", "赶忙", "並也",
        "并也", "同樣", "同样", "便", "就", "先", "又", "也", "亦",
    ];
    text.match_indices(['把', '將', '将'])
        .find_map(|(marker, word)| {
            let lead = text[..marker].trim_end();
            if word == "把" && lead.ends_with('一') {
                return None;
            }
            let exact_actor = source
                .first_name(base, base + lead.len(), lexicon)
                .filter(|&(offset, surface, _)| offset == 0 && surface.len() == lead.len())
                .map(|hit| actor_at(source, base, hit));
            let subject = negations
                .iter()
                .chain(modifiers)
                .find_map(|modifier| lead.strip_suffix(modifier))
                .unwrap_or(lead)
                .trim_end();
            let actor_surface = source.trim(base, base + subject.len()).filter(|span| {
                let text = source.slice(span);
                !CONTINUATIONS.contains(&text)
                    && !modifiers.contains(&text)
                    && !matches!(text, "但是" | "然而" | "可是" | "請" | "请")
            });
            let actor = exact_actor.or_else(|| {
                actor_surface.and_then(|span| {
                    let start = source.bytes[span.start_char];
                    let end = source.bytes[span.end_char];
                    let hit = source.first_name(start, end, lexicon)?;
                    let prefix = source.text[start..start + hit.0].trim();
                    let suffix = source.text[start + hit.0 + hit.1.len()..end].trim();
                    ((matches!(
                        prefix,
                        "" | "如果"
                            | "假如"
                            | "若是"
                            | "若"
                            | "請"
                            | "请"
                            | "忽然"
                            | "突然"
                            | "剛才"
                            | "刚才"
                            | "但是"
                            | "然而"
                            | "可是"
                    ) || CONTINUATIONS.contains(&prefix)
                        || SUBJECT_CLASSIFIERS.contains(&prefix))
                        && (matches!(
                            suffix,
                            "" | "已" | "已經" | "已经" | "早已" | "剛剛" | "刚刚"
                        ) || PLANNED.contains(&suffix)))
                    .then(|| actor_at(source, start, hit))
                })
            });
            if actor.is_none() && (predicate(lead, lexicon).is_some() || subject.contains('的')) {
                return None;
            }
            let mut inherit_actor = actor_surface.is_none();
            let mut unclear_subject = false;
            let actor_surface = if let Some(actor) = &actor {
                Some(actor.evidence)
            } else if let Some(span) = actor_surface {
                let text = source.slice(&span);
                let surface = continuation(text).unwrap_or(text).trim_start();
                let pronoun = matches!(surface, "我" | "你" | "他" | "她" | "它");
                inherit_actor = matches!(surface, "他" | "她");
                let end = source.bytes[span.end_char];
                let start = end - surface.len();
                if pronoun
                    || (participant_description(surface)
                        && source.first_name(start, end, lexicon).is_none())
                {
                    Some(source.span(start, end))
                } else {
                    unclear_subject = !coordinated_actors(surface, lexicon);
                    None
                }
            } else {
                None
            };
            let body = text[marker + word.len()..].trim_start();
            let (kind, verb, predicate, patient, patient_name) = std::iter::once(body)
                .chain(nominal_measure(body))
                .flat_map(|phrase| {
                    lexicon.objects.iter().chain(lexicon.actors).filter_map(
                        move |&(surface, canonical)| {
                            let tail = phrase.strip_prefix(surface)?.trim_start();
                            if surface.is_empty() {
                                return None;
                            }
                            let (kind, offset, verb) = predicate(tail, lexicon)?;
                            if !matches!(
                                tail[..offset].trim_end(),
                                "" | "輕輕" | "轻轻" | "緩緩" | "缓缓" | "慢慢" | "小心地" | "用力"
                            ) {
                                return None;
                            }
                            let patient_start = end - phrase.len();
                            let verb_start = end - tail.len() + offset;
                            Some((
                                kind,
                                verb,
                                source.span(verb_start, verb_start + verb.len()),
                                source.span(patient_start, patient_start + surface.len()),
                                canonical,
                            ))
                        },
                    )
                })
                .max_by_key(|(_, _, _, patient, _)| patient.end_char - patient.start_char)?;
            let verb_end = source.bytes[predicate.end_char];
            let result = result_value(source, verb_end, end, &["成", "為", "为"]).or_else(|| {
                let next = next.filter(|next| {
                    !next.quote && next.sentence == unit.sentence && text.ends_with(['，', ','])
                })?;
                let patient = source.slice(&patient);
                let result_clause = source.slice(&next.evidence);
                result_clause.strip_prefix(patient)?;
                result_value(
                    source,
                    source.bytes[next.evidence.start_char] + patient.len(),
                    source.bytes[next.evidence.end_char],
                    &["裂成", "斷成", "断成", "變成", "变成", "化為", "化为"],
                )
            });
            let tail = source.text[verb_end..end].trim_start();
            let completed = tail
                .strip_prefix('了')
                .is_some_and(|tail| trim_clause_end(tail).is_empty());
            let surface = source.slice(&patient);
            let conflicting_patient = lexicon
                .objects
                .iter()
                .chain(lexicon.actors)
                .any(|&(form, canonical)| form == surface && canonical != patient_name);
            Some(DisposalFrame {
                kind,
                verb,
                predicate,
                actor_surface,
                actor,
                inherit_actor,
                patient,
                patient_name: (!conflicting_patient).then_some(patient_name),
                result,
                completed: completed || result.is_some(),
                blocked: unclear_subject
                    || ends_any(lead, negations)
                    || lead.trim_start().starts_with(['請', '请'])
                    || tail.strip_prefix('了').unwrap_or(tail).starts_with('的')
                    || text.contains(['？', '?'])
                    || ends_with_question_particle(text)
                    || trim_clause_end(text).ends_with('吧'),
            })
        })
}

fn transformed_patient<'source>(
    source: &Source<'source>,
    previous: &Unit,
    unit: &Unit,
    predicate_start: usize,
) -> Option<&'source str> {
    if previous.quote || previous.sentence != unit.sentence {
        return None;
    }
    let prefix = source.slice(&unit.evidence)[..predicate_start]
        .trim_end()
        .strip_suffix('被')?
        .trim();
    if !matches!(
        prefix,
        "" | "頓時" | "顿时" | "隨即" | "随即" | "旋即" | "立即" | "立刻"
    ) {
        return None;
    }
    let clause = source.slice(&previous.evidence).strip_suffix(['，', ','])?;
    let (offset, word) = earliest(clause, &["化為", "化为", "變成", "变成", "凝成", "融成"])?;
    let lead = clause[..offset].trim();
    let patient = clause[offset + word.len()..].trim();
    if lead.is_empty()
        || ends_any(
            lead,
            &[
                "不",
                "未",
                "沒",
                "没",
                "無法",
                "无法",
                "不能",
                "不會",
                "不会",
                "不可能",
                "幾乎",
                "几乎",
                "差點",
                "差点",
            ],
        )
        || contains_any(lead, PLANNED)
        || patient.chars().any(|ch| quote_end(ch).is_some())
    {
        return None;
    }
    patient
        .chars()
        .any(char::is_alphanumeric)
        .then_some(patient)
}

fn excerpt(text: &str) -> String {
    let mut chars = text.chars();
    let mut result: String = chars.by_ref().take(88).collect();
    if chars.next().is_some() {
        result.push('…');
    }
    result
}

fn possible_aliases(
    source: &Source<'_>,
    span: &Span,
    output: &mut Vec<Review>,
    lexicon: &Lexicon<'_>,
) {
    let text = source.slice(span);
    let nearby = source.slice(&Span {
        start_char: span.start_char.saturating_sub(150),
        end_char: (span.end_char + 150).min(source.bytes.len() - 1),
    });
    let cues = &[
        "所在", "說道", "问道", "問道", "聞言", "身邊", "身後", "身后", "低聲",
    ];
    for (offset, first) in text.char_indices() {
        let rest = &text[offset + first.len_utf8()..];
        let Some(last) = rest.chars().next() else {
            continue;
        };
        if !('一'..='龯').contains(&last) || !starts_any(&rest[last.len_utf8()..], cues) {
            continue;
        }
        let end = offset + first.len_utf8() + last.len_utf8();
        let name = &text[offset..end];
        if lexicon.actors.iter().any(|(surface, _)| *surface == name) {
            continue;
        }
        let candidates: std::collections::BTreeSet<_> = lexicon
            .actors
            .iter()
            .filter(|(surface, _)| {
                surface.starts_with(first)
                    && surface.chars().count() == 2
                    && nearby.contains(surface)
            })
            .map(|(_, canonical)| *canonical)
            .collect();
        if candidates.len() == 1 {
            let start = source.bytes[span.start_char];
            output.push(Review {
                kind: "possible_alias".into(),
                detail: format!("{name} 可能指 {}", candidates.first().unwrap()),
                evidence: source.span(start + offset, start + end),
            });
        }
    }
}

fn push_event(events: &mut Vec<Event>, event: Event) {
    if event.kind == "realm_change"
        && event.status == "occurred"
        && event.actor.is_some()
        && let Some(previous) = events.iter_mut().rev().find(|previous| {
            previous.kind == event.kind
                && previous.actor == event.actor
                && previous.object == event.object
                && previous.status == event.status
                && (previous.recap || event.recap)
        })
    {
        previous.evidence.extend(event.evidence);
        previous.recap &= event.recap;
        return;
    }
    events.push(event);
}

const CONTINUATIONS: &[&str] = &[
    "同時", "只見", "頓時", "此刻", "此時", "接著", "隨後", "然后", "然後", "旋即", "於是", "于是",
    "原來", "卻", "但", "而",
];

fn continuation(text: &str) -> Option<&str> {
    CONTINUATIONS
        .iter()
        .find_map(|marker| text.strip_prefix(marker))
}

fn introduces_subject(text: &str) -> bool {
    starts_any(
        continuation(text).unwrap_or(text),
        &[
            "有人",
            "一人",
            "此人",
            "一個人",
            "一個",
            "這人",
            "那人",
            "一名",
            "這名",
            "那名",
            "一位",
            "這位",
            "那位",
            "兩名",
            "另一",
            "眾人",
            "他們",
            "她們",
            "他人",
            "他们",
            "她们",
        ],
    )
}

fn carries_subject(text: &str) -> bool {
    let body = continuation(text).unwrap_or(text);
    matches!(body.chars().next(), Some('他' | '她'))
        && !introduces_subject(body)
        && !starts_any(body, &["他的", "她的"])
}

fn detached_predecessor<'units>(
    source: &Source<'_>,
    preceding: &'units [Unit],
    unit: &Unit,
) -> Option<&'units Unit> {
    let [.., named, cue] = preceding else {
        return None;
    };
    if named.quote
        || cue.quote
        || cue.first_in_line
        || cue.sentence != unit.sentence
        || cue.evidence.start_char != unit.sentence.start_char
        || named.sentence == unit.sentence
    {
        return None;
    }
    let marker = source
        .slice(&cue.evidence)
        .strip_suffix(['，', ','])?
        .trim_end();
    matches!(
        marker,
        "隨後" | "随后" | "接著" | "接着" | "然後" | "然后" | "旋即"
    )
    .then_some(named)
}

fn omitted_disposal_subject(text: &str, predicate_start: usize) -> bool {
    text[..predicate_start]
        .strip_prefix('把')
        .is_some_and(|patient| patient.chars().any(char::is_alphanumeric))
        && !contains_any(text, &["的是", "才可以", "就可以"])
        && !text.contains(['？', '?'])
        && !ends_with_question_particle(text)
}

struct Focus {
    actor: Actor,
    last_reference: Span,
    sentence: usize,
}

impl Focus {
    fn carry(&self, unit: &Unit, text: &str, lexicon: &Lexicon<'_>) -> Option<Actor> {
        if introduces_subject(text)
            || unit
                .evidence
                .start_char
                .saturating_sub(self.actor.evidence.end_char)
                > 350
        {
            return None;
        }
        let nearby = unit
            .evidence
            .start_char
            .saturating_sub(self.last_reference.end_char)
            <= 125;
        let explicit_continuation = continuation(text)
            .is_some_and(|body| predicate(body, lexicon).is_some_and(|(_, offset, _)| offset == 0));
        (unit.sentence.start_char == self.sentence
            || (nearby && (carries_subject(text) || explicit_continuation)))
            .then(|| self.actor.clone())
    }

    fn carry_from(&self, named: &Unit, last_event: &Event) -> Option<Actor> {
        (self.last_reference == named.evidence
            && self.actor.evidence.start_char >= named.evidence.start_char
            && self.actor.evidence.end_char <= named.evidence.end_char
            && last_event.evidence.first() == Some(&named.evidence)
            && last_event.status == "occurred")
            .then(|| self.actor.clone())
    }
}

/// Reuse the same locale and work vocabulary across chapters.
pub struct NarrativeAnalyzer<'lexicon> {
    segmenter: Analyzer,
    lexicon: Lexicon<'lexicon>,
    actors: HashMap<&'lexicon str, usize>,
}

impl<'lexicon> NarrativeAnalyzer<'lexicon> {
    /// Build a sentence and word analyzer with the work's surface spellings.
    ///
    /// Spellings must be nonempty and have no surrounding whitespace or line breaks.
    pub fn new(locale: Locale, lexicon: &Lexicon<'lexicon>) -> anyhow::Result<Self> {
        let mut actors = HashMap::new();
        for (index, &(word, _)) in lexicon.actors.iter().enumerate() {
            actors.entry(word).or_insert(index);
        }
        let terms: Vec<_> = lexicon
            .actors
            .iter()
            .chain(lexicon.objects)
            .chain(lexicon.ranks)
            .map(|&(word, _)| word)
            .chain(lexicon.places.iter().copied())
            .collect();
        Ok(Self {
            segmenter: Analyzer::with_terms(locale, &terms)?,
            lexicon: *lexicon,
            actors,
        })
    }

    /// Analyze one chapter. Evidence counts Unicode scalar values in the original text.
    pub fn analyze(&self, chapter_text: &str, title: &str) -> Analysis {
        analyze_chapter(chapter_text, title, &self.lexicon, Some(self), None)
    }

    /// Analyze a chapter and return source ranges for recognized disposal clauses.
    ///
    /// The ranges count Unicode scalar values in the original chapter text.
    pub fn analyze_with_clause_frames(
        &self,
        chapter_text: &str,
        title: &str,
    ) -> (Analysis, Vec<ClauseFrame>) {
        let mut frames = Vec::new();
        let analysis = analyze_chapter(
            chapter_text,
            title,
            &self.lexicon,
            Some(self),
            Some(&mut frames),
        );
        (analysis, frames)
    }

    /// Find performed speech and decision acts with ranges into the chapter text.
    ///
    /// A payload records what the act concerns. It does not assert that the
    /// actions in that text occurred.
    pub fn discover_speech_acts(&self, chapter_text: &str, title: &str) -> Vec<SpeechAct> {
        speech::discover(self, chapter_text, title)
    }

    /// Find completed reading and checking actions with an explicit known subject and direct object.
    /// The actor and the whole object must be grounded in the supplied vocabulary.
    /// These source ranges are returned separately from chapter events and temporal links.
    pub fn discover_reading_actions(&self, chapter_text: &str, title: &str) -> Vec<ReadingAction> {
        linking::discover_reading_actions(self, chapter_text, title)
    }

    /// Find observations with a written completion marker and an explicit short duration.
    /// The evidence is separate from chapter events and temporal links.
    pub fn discover_duration_observations(
        &self,
        chapter_text: &str,
        title: &str,
    ) -> Vec<DurationObservation> {
        linking::discover_duration_observations(self, chapter_text, title)
    }

    /// Anchor a batch of candidate ranges to clauses in the original chapter.
    ///
    /// The result preserves candidate scope and explicit local result links.
    /// It does not add events to the narrative or timeline.
    pub fn link_clause_candidates(
        &self,
        chapter_text: &str,
        title: &str,
        candidates: &[ClauseCandidate],
    ) -> LinkedClauses {
        linking::link(self, chapter_text, title, candidates, None)
    }

    /// Link a batch of candidates and return the local order written in the source.
    ///
    /// The precedence links refer to the accepted clauses. This does not build an event timeline.
    pub fn link_clause_candidates_with_precedence(
        &self,
        chapter_text: &str,
        title: &str,
        candidates: &[ClauseCandidate],
    ) -> (LinkedClauses, Vec<ClausePrecedence>) {
        let mut precedence = Vec::new();
        let clauses = linking::link(
            self,
            chapter_text,
            title,
            candidates,
            Some(linking::TemporalOutput::Precedence(&mut precedence)),
        );
        (clauses, precedence)
    }

    /// Discover written order cues and bind each side when the source supports it.
    ///
    /// An empty candidate slice still returns cues with their original ranges.
    /// Endpoint indices refer to the accepted clauses in the first return value.
    pub fn link_clause_candidates_with_cues(
        &self,
        chapter_text: &str,
        title: &str,
        candidates: &[ClauseCandidate],
    ) -> (LinkedClauses, Vec<ClauseOrderCue>) {
        let mut cues = Vec::new();
        let clauses = linking::link(
            self,
            chapter_text,
            title,
            candidates,
            Some(linking::TemporalOutput::Cues(&mut cues)),
        );
        (clauses, cues)
    }

    /// Discover written cues and return up to five evidenced alternatives for each side.
    ///
    /// The ranking is advisory. A side binds only when one candidate meets its binding rule.
    /// A sequence cue can rank an earlier action across one static description on the same line.
    /// That earlier alternative is ineligible for binding.
    pub fn link_clause_candidates_with_ranked_cues(
        &self,
        chapter_text: &str,
        title: &str,
        candidates: &[ClauseCandidate],
    ) -> (LinkedClauses, Vec<RankedClauseOrderCue>) {
        self.link_clause_candidates_with_ranked_cues_and_evidence(
            chapter_text,
            title,
            candidates,
            &[],
        )
    }

    /// Rank endpoints with optional action heads independently verified by the caller.
    /// These heads can add alternatives for cues the analyzer has found. The cue inventory,
    /// cue kinds, strict endpoint decisions, and linked clauses are independent of the hints.
    /// Invalid or conflicting ranges for a candidate are ignored.
    pub fn link_clause_candidates_with_ranked_cues_and_heads(
        &self,
        chapter_text: &str,
        title: &str,
        candidates: &[ClauseCandidate],
        heads: &[VerifiedClauseHead],
    ) -> (LinkedClauses, Vec<RankedClauseOrderCue>) {
        let evidence: Vec<_> = heads
            .iter()
            .copied()
            .map(|head| VerifiedClauseEvidence {
                head,
                subject: None,
            })
            .collect();
        self.link_clause_candidates_with_ranked_cues_and_evidence(
            chapter_text,
            title,
            candidates,
            &evidence,
        )
    }

    /// Rank endpoints with action heads and optional subjects verified by the caller.
    ///
    /// Verify each role in the exact, unmodified chapter text. Ranges count Unicode
    /// scalar values from the start of that text. The evidence can add alternatives
    /// without changing the discovered cues, strict endpoints, or linked clauses.
    pub fn link_clause_candidates_with_ranked_cues_and_evidence(
        &self,
        chapter_text: &str,
        title: &str,
        candidates: &[ClauseCandidate],
        evidence: &[VerifiedClauseEvidence],
    ) -> (LinkedClauses, Vec<RankedClauseOrderCue>) {
        let mut cues = Vec::new();
        let clauses = linking::link(
            self,
            chapter_text,
            title,
            candidates,
            Some(linking::TemporalOutput::RankedCues(&mut cues, evidence)),
        );
        (clauses, cues)
    }

    /// Return ranked cues and explain the requested endpoint decisions.
    ///
    /// Probes use cue ranges in the original chapter and indices in `candidates`.
    /// Diagnostics follow the order of `probes`. Probes do not affect cue discovery,
    /// ranking, binding, or the linked clauses.
    pub fn link_clause_candidates_with_cue_diagnostics(
        &self,
        chapter_text: &str,
        title: &str,
        candidates: &[ClauseCandidate],
        evidence: &[VerifiedClauseEvidence],
        probes: &[ClauseOrderProbe],
    ) -> (
        LinkedClauses,
        Vec<RankedClauseOrderCue>,
        Vec<ClauseOrderDiagnostic>,
    ) {
        let mut cues = Vec::new();
        let mut diagnostics = Vec::new();
        let clauses = linking::link(
            self,
            chapter_text,
            title,
            candidates,
            Some(linking::TemporalOutput::DiagnosedCues {
                cues: &mut cues,
                diagnostics: &mut diagnostics,
                evidence,
                probes,
            }),
        );
        (clauses, cues, diagnostics)
    }

    fn append_line(&self, source: &mut Source<'_>, units: &mut Vec<Unit>, base: usize, line: &str) {
        let sentences = self.segmenter.analyze(line);
        let actor_tokens = source.actor_tokens.get_or_insert_with(Vec::new);
        actor_tokens.extend(sentences.iter().flat_map(|sentence| {
            sentence
                .tokens
                .iter()
                .filter(|token| token.kind == TokenKind::Term)
                .filter_map(|token| {
                    let &actor = self.actors.get(token.text)?;
                    Some((base + token.bytes.start, actor))
                })
        }));

        let mut stack = Vec::new();
        let mut start = 0;
        let mut scanned = 0;
        let mut first_in_line = true;
        for (index, sentence) in sentences.iter().enumerate() {
            let end = sentence.bytes.end;
            let mut closed_quote = false;
            for (offset, ch) in line[scanned..end].char_indices() {
                if stack.len() == 1 && stack.last() == Some(&ch) {
                    closed_quote = true;
                } else if !ch.is_whitespace() && !matches!(ch, ')' | '）' | ']' | '】') {
                    closed_quote = false;
                }
                track_quote(line, scanned + offset, ch, &mut stack);
            }
            scanned = end;
            if !stack.is_empty() {
                continue;
            }
            if closed_quote
                && let Some(next) = sentences.get(index + 1)
                && self.has_speaker_tag(source, base + next.bytes.start, next.text)
            {
                continue;
            }
            append_sentence(source, units, base + start, base + end, &mut first_in_line);
            start = end;
        }
        if start < scanned {
            append_sentence(
                source,
                units,
                base + start,
                base + scanned,
                &mut first_in_line,
            );
        }
    }

    fn has_speaker_tag(&self, source: &Source<'_>, start: usize, text: &str) -> bool {
        let clause = text
            .split(|ch| matches!(ch, '；' | ';') || quote_end(ch).is_some())
            .next()
            .unwrap_or(text);
        source.has_speech(clause)
            && (named_speaker_after(source, start, start + clause.len(), &self.lexicon).is_some()
                || title_subject(source, start, clause, &self.lexicon).is_some())
    }
}

/// Analyze one chapter while preserving offsets into its original text.
pub fn analyze(chapter_text: &str, title: &str, lexicon: &Lexicon<'_>) -> Analysis {
    analyze_chapter(chapter_text, title, lexicon, None, None)
}

fn analyze_chapter(
    chapter_text: &str,
    title: &str,
    lexicon: &Lexicon<'_>,
    narrative: Option<&NarrativeAnalyzer<'_>>,
    mut clause_frames: Option<&mut Vec<ClauseFrame>>,
) -> Analysis {
    let mut source = Source::new(chapter_text);
    let units = split_units(&mut source, title, lexicon, narrative);
    let mut result = Analysis::default();
    let mut context = "main";
    let mut focus: Option<Focus> = None;
    for (index, unit) in units.iter().enumerate() {
        let text = source.slice(&unit.evidence);
        let sentence = source.slice(&unit.sentence);
        if !text.chars().any(|ch| ch.is_alphanumeric()) {
            continue;
        }
        let prior_context = context;
        context = context_for_unit(unit, text, context);
        let realm = realm(text, sentence, lexicon);
        let start = source.bytes[unit.evidence.start_char];
        let frame = if narrative.is_some() && realm.is_none() {
            disposal_clause_frame(&source, unit, units.get(index + 1), lexicon)
        } else {
            None
        };
        let pred = frame
            .as_ref()
            .map(|frame| {
                (
                    frame.kind,
                    source.bytes[frame.predicate.start_char] - start,
                    frame.verb,
                )
            })
            .or_else(|| predicate(text, lexicon));
        let earlier = &source.text
            [source.bytes[unit.sentence.start_char]..source.bytes[unit.evidence.start_char]];
        let subject = if let Some(frame) = &frame {
            frame.actor.clone()
        } else if unit.quote {
            speech_actor(&source, unit, lexicon)
        } else {
            named_subject(&source, &unit.evidence, lexicon)
        };
        let explicit_subject = frame.as_ref().is_some_and(|frame| !frame.inherit_actor);
        let mut available_actor = subject.or_else(|| {
            if unit.quote || explicit_subject {
                None
            } else {
                focus.as_ref()?.carry(unit, text, lexicon)
            }
        });
        let mut status = event_status(
            text,
            earlier,
            if !unit.quote && realm.is_some() && contains_any(sentence, REPORTED) {
                "reported"
            } else {
                context
            },
            unit.quote,
            available_actor.is_some(),
            realm.as_ref(),
            if realm.is_some() {
                "realm_change"
            } else {
                pred.map_or("action", |value| value.0)
            },
        );
        if let Some(frame) = &frame {
            status = match status {
                "occurred" if frame.blocked => "uncertain",
                "uncertain" if frame.completed && !frame.blocked => "occurred",
                _ => status,
            };
        }
        if narrative.is_some()
            && !unit.quote
            && frame.as_ref().is_none_or(|frame| !frame.blocked)
            && realm.is_none()
            && status == "uncertain"
            && let Some((_, offset, _)) = pred
            && omitted_disposal_subject(text, offset)
            && !contains_any(text, THOUGHT)
            && let Some(named) = detached_predecessor(&source, &units[..index], unit)
            && source
                .first_name(start, start + text.len(), lexicon)
                .is_none()
            && let (Some(focus), Some(last_event)) = (&focus, result.events.last())
            && let Some(actor) = focus.carry_from(named, last_event)
        {
            available_actor = Some(actor);
            // An uncertain action outside a realm change lacks only its actor.
            status = "occurred";
        }
        if !unit.quote {
            if let Some(actor) = &available_actor {
                focus = Some(Focus {
                    actor: actor.clone(),
                    last_reference: unit.evidence,
                    sentence: unit.sentence.start_char,
                });
            } else if explicit_subject || introduces_subject(text) {
                focus = None;
            }
        }
        let destination = pred.and_then(|(kind, offset, word)| {
            (kind == "movement"
                && status == "occurred"
                && !starts_any(word, &["離", "出", "逃", "遁離"]))
            .then(|| place_name(&text[offset + word.len()..], lexicon))
            .flatten()
        });
        let establishes_place = starts_any(text, &["在", "到了", "進了", "洞府內", "密室內"])
            .then(|| place_name(text, lexicon))
            .flatten();
        let changed_place = destination.is_some_and(|place| {
            result
                .sections
                .last()
                .and_then(|scene| scene.place.as_deref())
                != Some(place)
        });
        let new_scene = result.sections.is_empty()
            || context != prior_context
            || changed_place
            || (!unit.quote && unit.first_in_line && temporal_shift(text).is_some());
        if new_scene {
            result.sections.push(TextSection {
                evidence: unit.evidence,
                place: destination.or(establishes_place).map(str::to_owned),
                context: context.into(),
                units: Vec::new(),
            });
        }
        let scene = result.sections.last_mut().unwrap();
        scene.evidence.end_char = unit.evidence.end_char;
        let thought = if unit.quote {
            contains_any(
                earlier,
                &["暗想", "暗道", "心想", "心中想", "心里想", "心裡想"],
            )
        } else {
            contains_any(text, THOUGHT)
        };
        let frame_kind = if thought {
            "thought"
        } else if unit.quote {
            "dialogue"
        } else if pred.is_some()
            && (matches!(status, "occurred" | "failed" | "dream")
                || (status == "uncertain" && realm.is_none()))
        {
            "action"
        } else {
            "narration"
        };
        scene.units.push(TextUnit {
            kind: frame_kind.into(),
            speaker: available_actor
                .as_ref()
                .filter(|_| unit.quote)
                .map(|actor| actor.name.to_owned()),
            evidence: unit.evidence,
        });
        if !unit.quote {
            possible_aliases(&source, &unit.evidence, &mut result.reviews, lexicon);
        }
        if narrative.is_some()
            && unit.quote
            && !thought
            && context != "dream"
            && let Some(actor) = available_actor.as_ref()
        {
            append_reported_actions(&source, unit, actor, lexicon, &mut result.events);
        }
        let (kind, mut object) = if thought {
            continue;
        } else if let Some(realm) = realm {
            ("realm_change", Some(realm.target.to_owned()))
        } else if let Some((kind, offset, word)) = pred.filter(|_| !unit.quote) {
            let object = if kind == "movement" || frame.is_none() {
                object_after(&source, unit.evidence, offset, word, kind, lexicon)
            } else {
                None
            };
            (
                kind,
                object.or_else(|| frame.as_ref()?.patient_name.map(str::to_owned)),
            )
        } else {
            continue;
        };
        let mut evidence = vec![unit.evidence];
        if let Some(actor) = available_actor.as_ref()
            && (actor.evidence.start_char < evidence[0].start_char
                || actor.evidence.end_char > evidence[0].end_char)
        {
            evidence.push(actor.evidence);
        }
        let mut action_span = unit.evidence;
        if let Some(frame) = &frame {
            let result_span = frame
                .result
                .filter(|span| status == "occurred" || span.end_char <= unit.evidence.end_char);
            if let Some(span) = result_span {
                action_span.end_char = action_span.end_char.max(span.end_char);
            }
            for span in [
                frame.actor_surface,
                Some(frame.predicate),
                Some(frame.patient),
                result_span,
            ]
            .into_iter()
            .flatten()
            {
                if !evidence.contains(&span) {
                    evidence.push(span);
                }
            }
            if let Some(frames) = &mut clause_frames {
                frames.push(ClauseFrame {
                    event_index: result.events.len(),
                    predicate: frame.predicate,
                    actor_surface: frame.actor_surface,
                    patient: frame.patient,
                    result: result_span,
                });
            }
        }
        if narrative.is_some()
            && kind == "action"
            && status == "occurred"
            && object.is_none()
            && let Some((_, offset, _)) = pred
            && let Some(previous) = index.checked_sub(1).map(|index| &units[index])
            && let Some(patient) = transformed_patient(&source, previous, unit, offset)
        {
            object = Some(patient.to_owned());
            // Keep the action as the first span for timeline ordering.
            evidence.push(previous.evidence);
        }
        if kind == "realm_change" && status == "uncertain" {
            let (kind, detail) = if available_actor.is_none() {
                ("unknown_actor", "境界變化的當事人待確認")
            } else {
                ("uncertain_outcome", "境界變化是否已發生待確認")
            };
            result.reviews.push(Review {
                kind: kind.into(),
                detail: detail.into(),
                evidence: evidence[0],
            });
        }
        push_event(
            &mut result.events,
            Event {
                kind: kind.into(),
                status: status.into(),
                actor: available_actor.map(|actor| actor.name.to_owned()),
                object,
                action: excerpt(source.slice(&action_span)),
                evidence,
                recap: context == "flashback" || contains_any(text, RECALL),
            },
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: Lexicon<'static> = Lexicon {
        actors: &[("林嶼", "林嶼"), ("沈牧", "沈牧"), ("阿嶼", "林嶼")],
        places: &["屋子", "石室", "山谷", "院子"],
        objects: &[("令牌", "令牌"), ("藥瓶", "藥瓶")],
        ranks: &[
            ("築基", "築基"),
            ("筑基", "築基"),
            ("結丹", "結丹"),
            ("金丹", "結丹"),
            ("煞丹", "結丹"),
            ("元嬰", "元嬰"),
            ("化神", "化神"),
        ],
        formed_ranks: &["煞丹"],
        rank_blocked_prefixes: &[],
        footers: &["<!fiction-footer"],
        line_footers: &[],
    };

    fn analyze_fixture(text: &str, title: &str) -> Analysis {
        analyze(text, title, &FIXTURE)
    }

    #[test]
    fn offsets_cover_quotes_and_supplementary_characters() {
        let text =
            "\u{feff}第一章 試章\n\n某小說 第一章 試章\n𠮷。林嶼抬手：“現在走吧！”  他回到院子。";
        let result = analyze_fixture(text, "第一章 試章");
        let frames: Vec<_> = result
            .sections
            .iter()
            .flat_map(|scene| &scene.units)
            .collect();
        let source = Source::new(text);
        assert_eq!(source.slice(&frames[0].evidence), "𠮷。");
        assert_eq!(
            source.slice(
                &frames
                    .iter()
                    .find(|frame| frame.kind == "dialogue")
                    .unwrap()
                    .evidence
            ),
            "“現在走吧！”"
        );
    }

    #[test]
    fn cultivation_outcomes_require_a_rank_and_context() {
        let text = "林嶼打算吞服筑基丹，準備築基沖關。林嶼凝丹后取出了藥丸。\n林嶼結丹未成。\n沈牧終究結成了煞丹。\n林嶼終于金丹大成了！\n若林嶼侵占別人元嬰成功，就可使用秘術。";
        let result = analyze_fixture(text, "");
        let outcomes: Vec<_> = result
            .events
            .iter()
            .filter(|event| event.kind == "realm_change")
            .map(|event| {
                (
                    event.actor.as_deref(),
                    event.object.as_deref(),
                    event.status.as_str(),
                )
            })
            .collect();
        assert_eq!(
            outcomes,
            [
                (Some("林嶼"), Some("築基"), "planned"),
                (Some("林嶼"), Some("結丹"), "failed"),
                (Some("沈牧"), Some("結丹"), "occurred"),
                (Some("林嶼"), Some("結丹"), "occurred"),
            ]
        );
    }

    #[test]
    fn aliases_require_a_nearby_name_and_a_naming_cue() {
        let text = "林嶼來到屋內。客人直奔林羽所在的屋子。阿嶼姓林名嶼。";
        let result = analyze_fixture(text, "");
        assert_eq!(result.reviews.len(), 1);
        assert_eq!(Source::new(text).slice(&result.reviews[0].evidence), "林羽");
        assert!(
            result
                .events
                .iter()
                .all(|event| event.actor.as_deref() != Some("林羽"))
        );
    }

    #[test]
    fn dream_and_report_do_not_become_asserted_story_events() {
        let result = analyze_fixture(
            "林嶼夢見自己擊敗了少年。\n第二天他醒來。\n據說林嶼已返回山谷。",
            "",
        );
        assert!(
            result
                .events
                .iter()
                .any(|event| event.kind == "combat" && event.status == "dream")
        );
        assert!(
            result
                .events
                .iter()
                .any(|event| event.kind == "movement" && event.status == "reported")
        );
    }

    #[test]
    fn attributes_an_unlisted_title_only_when_it_acts() {
        let result = analyze_fixture(
            "白袍長老取出令牌。林嶼望著白袍長老，抬手接過。\n“收好！”青衡真人說道。",
            "",
        );
        assert!(
            result
                .events
                .iter()
                .any(|event| event.actor.as_deref() == Some("白袍長老"))
        );
        assert!(
            result.events.iter().any(
                |event| event.actor.as_deref() == Some("林嶼") && event.action.contains("抬手")
            )
        );
        assert!(
            result
                .sections
                .iter()
                .flat_map(|scene| &scene.units)
                .any(|frame| frame.kind == "dialogue"
                    && frame.speaker.as_deref() == Some("青衡真人"))
        );
    }

    #[test]
    fn strips_inline_publisher_footer_and_following_lines_without_shifting_offsets() {
        let body = "𠮷。林嶼推開石室。".repeat(320);
        let text = format!("{body}<!FICTION-FOOTER(假想網頁提示)\n快打開網站。\n");
        let source = Source::new(&text);
        let result = analyze_fixture(&text, "");
        let frame = result.sections.last().unwrap().units.last().unwrap();
        assert_eq!(frame.evidence.end_char, body.chars().count());
        assert_eq!(source.slice(&frame.evidence), "林嶼推開石室。");
        assert!(
            result
                .events
                .iter()
                .all(|event| !event.action.contains("網站"))
        );
    }

    #[test]
    fn keeps_advancement_methods_distinct_from_realized_outcomes() {
        let result = analyze_fixture(
            "林嶼研讀如何進入化神期。林嶼習得此法，便可踏入元嬰期。林嶼已進入了結丹期。",
            "",
        );
        let outcomes: Vec<_> = result
            .events
            .iter()
            .filter(|event| event.kind == "realm_change")
            .map(|event| (event.object.as_deref(), event.status.as_str()))
            .collect();
        assert_eq!(
            outcomes,
            [
                (Some("化神"), "hypothetical"),
                (Some("元嬰"), "hypothetical"),
                (Some("結丹"), "occurred"),
            ]
        );
    }

    #[test]
    fn carries_explicit_pronouns_until_another_subject_appears() {
        let result = analyze_fixture(
            "林嶼揮手。只見他抬手。此刻他取出令牌。一名修士取出藥瓶。此時他收起藥瓶。",
            "",
        );
        let actor_for = |clause: &str| {
            result
                .events
                .iter()
                .find(|event| event.action.contains(clause))
                .unwrap()
        };
        assert_eq!(actor_for("只見他抬手").actor.as_deref(), Some("林嶼"));
        assert_eq!(actor_for("此刻他取出").actor.as_deref(), Some("林嶼"));
        let other = actor_for("此時他收起");
        assert_eq!(other.actor, None);
        assert_eq!(other.status, "uncertain");
        assert!(
            result
                .sections
                .iter()
                .flat_map(|scene| &scene.units)
                .any(|frame| frame.kind == "action")
        );
    }
}
