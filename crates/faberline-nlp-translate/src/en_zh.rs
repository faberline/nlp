//! Grammar for supported English writing instructions, prerequisites, and event notices.
//!
//! Unrecognised constructions return `None`, so the caller can preserve the
//! existing fallback. Objects are complete noun phrases, not substring matches.

pub(super) mod calendar_dates;
pub(super) mod direct_speech;
pub(super) mod duration_range;
pub(super) mod initial_condition;
pub(super) mod locative_prohibition;
pub(super) mod participant_roles;
pub(super) mod permission;

use faberline_nlp::Span;
use faberline_nlp::doc::{Entity, EntityKind};

use crate::lock::{LockOrigin, LockedSpan, SpanLockTable};
use crate::opaque::to_zh_numeral;
use crate::schema::GlossaryKind;

#[derive(Clone, Copy)]
enum Verb {
    Use,
    Write,
    Omit,
    Avoid,
}

#[derive(Clone, Copy)]
enum Object {
    ShortSentences,
    ShortParagraphs,
    EverydayWords,
    PlainLanguage,
    ActiveVoice,
    NeedlessWords,
    Jargon,
}

// These noun phrases are only enabled in a complete coordinated instruction.
fn writing_noun_phrase(phrase: &str) -> Option<&'static str> {
    match phrase {
        "plain language" => Some("淺白的文字"),
        "simple sentences" => Some("簡單的句子"),
        "short sentences" => Some("簡短的句子"),
        "short paragraphs" => Some("簡短的段落"),
        "headings" => Some("標題"),
        "subheadings" => Some("子標題"),
        "lists" => Some("清單"),
        "tables" => Some("表格"),
        "simple words" => Some("簡單的用字"),
        _ => None,
    }
}

fn negative_prerequisite_instruction(body: &str) -> Option<String> {
    let blocked = body.strip_prefix("you cannot ")?;
    let (action, prerequisite) = blocked.split_once(" without ")?;
    let action = match action {
        "continue" | "proceed" => "繼續",
        "submit your request" => "送出申請",
        _ => return None,
    };
    let (prerequisite, pause) = match prerequisite {
        "signing in" => ("登入", ""),
        "authorization" => ("取得授權", ""),
        "addressing these issues" => ("處理這些問題", "，"),
        _ => return None,
    };
    Some(format!("未{prerequisite}{pause}就無法{action}"))
}

fn coordinated_instruction(body: &str) -> Option<String> {
    let objects = body.strip_prefix("use ")?;
    let (first, second) = objects.split_once(" and ")?;
    match (writing_noun_phrase(first), writing_noun_phrase(second)) {
        (Some(first), Some(second)) => Some(format!("使用{first}和{second}")),
        _ => shared_modifier_instruction(first, second),
    }
}

// Only pairs with established shared-modifier meanings are accepted.
fn shared_modifier_instruction(first: &str, second: &str) -> Option<String> {
    let (modifier, first) = first.split_once(' ')?;
    let predicate = match (modifier, first, second) {
        ("short", "sentences", "paragraphs")
        | ("short", "paragraphs", "sentences")
        | ("short", "words", "sentences")
        | ("short", "sentences", "words") => "簡短",
        ("simple", "words", "phrases") | ("simple", "phrases", "words") => "簡單易懂",
        ("descriptive", "headings", "subheadings") | ("descriptive", "subheadings", "headings") => {
            "能說明內容"
        }
        _ => return None,
    };
    let noun = |word| match word {
        "sentences" => Some("句子"),
        "paragraphs" => Some("段落"),
        "words" => Some("字詞"),
        "phrases" => Some("片語"),
        "headings" => Some("標題"),
        "subheadings" => Some("子標題"),
        _ => None,
    };
    Some(format!(
        "{}和{}都要{predicate}",
        noun(first)?,
        noun(second)?
    ))
}

fn instruction_body(sentence: &str) -> Option<(&str, &str)> {
    // The sentence rules support ASCII and one optional full stop.
    if sentence.trim() != sentence || !sentence.is_ascii() {
        return None;
    }
    Some(
        sentence
            .strip_suffix('.')
            .map_or((sentence, ""), |body| (body, "。")),
    )
}

fn direct_instruction(body: &str) -> Option<(Verb, Object)> {
    let mut words = body.split(' ');
    let verb = match words.next()? {
        "use" => Verb::Use,
        "write" => Verb::Write,
        "omit" => Verb::Omit,
        "avoid" => Verb::Avoid,
        _ => return None,
    };
    let object = match (words.next(), words.next(), words.next()) {
        (Some("short"), Some("sentences"), None) => Object::ShortSentences,
        (Some("short"), Some("paragraphs"), None) => Object::ShortParagraphs,
        (Some("everyday"), Some("words"), None) => Object::EverydayWords,
        (Some("plain"), Some("language"), None) => Object::PlainLanguage,
        (Some("active"), Some("voice"), None) => Object::ActiveVoice,
        (Some("needless" | "unneeded" | "unnecessary"), Some("words"), None) => {
            Object::NeedlessWords
        }
        (Some("jargon"), None, None) => Object::Jargon,
        _ => return None,
    };
    Some((verb, object))
}

pub(super) fn translate_plain_instruction(sentence: &str) -> Option<String> {
    let (body, stop) = instruction_body(sentence)?;
    let lower = body.to_ascii_lowercase();
    if let Some(mut translated) =
        coordinated_instruction(&lower).or_else(|| negative_prerequisite_instruction(&lower))
    {
        translated.push_str(stop);
        return Some(translated);
    }
    let (verb, object) = direct_instruction(&lower)?;
    let translated = match (verb, object) {
        (Verb::Write, Object::ShortSentences) => "句子要寫得簡短",
        (Verb::Write, Object::ShortParagraphs) => "段落要寫得簡短",
        (Verb::Use, Object::ShortSentences) => "句子要簡短",
        (Verb::Use, Object::ShortParagraphs) => "段落要簡短",
        (Verb::Use, Object::EverydayWords) => "使用日常用語",
        (Verb::Use, Object::PlainLanguage) => "使用淺白的文字",
        (Verb::Use, Object::ActiveVoice) => "使用主動語態",
        (Verb::Omit, Object::NeedlessWords) => "刪掉多餘的字詞",
        (Verb::Avoid, Object::NeedlessWords) => "避免使用多餘的字詞",
        (Verb::Avoid, Object::Jargon) => "避免使用行話",
        _ => return None,
    };
    Some(format!("{translated}{stop}"))
}

pub(super) fn translate_locked_instruction(
    sentence: &str,
    span: Span,
    locks: &SpanLockTable,
) -> Option<String> {
    // The shared lock table has already resolved overlapping caller entries.
    let [lock] = locks.locks.as_slice() else {
        return None;
    };
    if !matches!(
        lock.origin,
        LockOrigin::Glossary {
            kind: GlossaryKind::DomainTerm,
            ..
        }
    ) {
        return None;
    }
    let (body, stop) = instruction_body(sentence)?;
    let (verb, object) = direct_instruction(&body.to_ascii_lowercase())?;
    let prefix = match (verb, object) {
        (Verb::Use, Object::ActiveVoice | Object::EverydayWords) => "使用",
        (Verb::Avoid, Object::Jargon) => "避免使用",
        _ => return None,
    };
    // The parsed ASCII object occupies the entire source after the verb and
    // before the optional full stop. Emit each accepted lock exactly once.
    let (verb, _) = body.split_once(' ')?;
    let object_span = Span {
        start_char: span.start_char + verb.len() + 1,
        end_char: span.start_char + body.len(),
    };
    if lock.source_span != object_span {
        return None;
    }
    Some(format!("{prefix}{}{stop}", lock.placeholder))
}

pub(super) fn translate_event_start(
    sentence: &str,
    span: Span,
    entities: &[Entity],
    locks: &SpanLockTable,
) -> Option<String> {
    let room_lock = match locks.locks.as_slice() {
        [] => None,
        [lock]
            if matches!(
                lock.origin,
                LockOrigin::Glossary {
                    kind: GlossaryKind::Place,
                    ..
                }
            ) =>
        {
            Some(lock)
        }
        _ => return None,
    };
    let lower = sentence.to_ascii_lowercase();
    let (event, connector, future) = [
        (" begins at ", false),
        (" starts at ", false),
        (" will begin at ", true),
        (" will start at ", true),
    ]
    .into_iter()
    .find_map(|(connector, future)| {
        lower
            .split_once(connector)
            .map(|(event, _)| (event, connector, future))
    })?;
    if future && room_lock.is_none() {
        return None;
    }
    let subject = match event.strip_prefix("the ").unwrap_or(event) {
        "public meeting" => "公開會議",
        "meeting" => "會議",
        "program" => "節目",
        "event" => "活動",
        _ => return None,
    };

    // The recognized prefix and clock use ASCII, so the time's byte and
    // character offsets agree. A room name can contain non-ASCII characters.
    let clock_start = event.len() + connector.len();
    let clock = entities.iter().find(|entity| {
        entity.kind == EntityKind::Time
            && entity.span.start_char == span.start_char + clock_start
            && entity.span.end_char <= span.end_char
    })?;
    let clock_end = clock.span.end_char.checked_sub(span.start_char)?;
    let clock_source = lower.get(clock_start..clock_end)?;
    if !clock_source.is_ascii()
        || !["a.m.", "p.m.", "am", "pm"]
            .iter()
            .any(|marker| clock_source.ends_with(marker))
        || clock_source.bytes().filter(|&byte| byte == b':').count() > 1
    {
        return None;
    }
    let time = render_clock(clock.value.as_deref()?)?;

    let tail = sentence.get(clock_end..)?;
    let tail = tail.strip_suffix('.').unwrap_or(tail);
    let (zone, location) = tail
        .strip_prefix(" EST")
        .map_or(("", tail), |location| ("於美東標準時間", location));
    let (location, has_address) = if location.is_empty() && room_lock.is_none() {
        (String::new(), false)
    } else {
        let location_start = span.start_char + clock_end + (tail.len() - location.len());
        render_event_room(location, location_start, room_lock)?
    };
    let tense = if future { "將" } else { "" };
    let time_link = if zone.is_empty() && (future || has_address) {
        "於"
    } else {
        ""
    };
    Some(format!(
        "{subject}{tense}{time_link}{zone}{time}{location}開始。"
    ))
}

fn render_event_room(
    location: &str,
    location_start: usize,
    room_lock: Option<&LockedSpan>,
) -> Option<(String, bool)> {
    let prefix = " in the ";
    let (original_prefix, rest) = location.split_at_checked(prefix.len())?;
    if !original_prefix.eq_ignore_ascii_case(prefix) {
        return None;
    }
    let (name, detail) = rest.split_once(", ")?;
    if !name.starts_with(|ch: char| ch.is_ascii_uppercase())
        || !name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, ' ' | '-' | '\u{27}' | '’'))
    {
        return None;
    }
    let (room, spacing) = match room_lock {
        Some(lock) => {
            let start_char = location_start + prefix.len();
            if lock.source_span
                != (Span {
                    start_char,
                    end_char: start_char + name.chars().count(),
                })
            {
                return None;
            }
            (lock.placeholder.as_str(), "")
        }
        None => (name, " "),
    };

    if let Some((label, number)) = detail.split_once(' ')
        && label.eq_ignore_ascii_case("room")
        && !number.is_empty()
        && number.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Some((format!("在{spacing}{room}（{number} 室）"), false));
    }
    // Keep the postal address as a separate literal when an exact caller
    // Place lock names the room. The address cannot supply a room number.
    if room_lock.is_some()
        && name.to_ascii_lowercase().ends_with(" room")
        && room_postal_address(detail).is_some()
    {
        return Some((format!("在{room}（{detail}）"), true));
    }
    None
}

fn room_postal_address(detail: &str) -> Option<()> {
    let (street, locality) = detail.split_once(", ")?;
    let (city, region) = locality.split_once(", ")?;
    let (number, road) = street.split_once(' ')?;
    let (road_name, road_type) = road.rsplit_once(' ')?;
    if number.is_empty()
        || !number.bytes().all(|byte| byte.is_ascii_digit())
        || road_name.is_empty()
        || !road_name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b' ' | b'-'))
        || !matches!(
            road_type,
            "Street" | "Road" | "Avenue" | "Drive" | "Boulevard" | "Lane" | "Court"
        )
        || !city.starts_with(|ch: char| ch.is_ascii_uppercase())
        || !city
            .bytes()
            .all(|byte| byte.is_ascii_alphabetic() || matches!(byte, b' ' | b'-'))
    {
        return None;
    }
    if region.len() == 2 && region.bytes().all(|byte| byte.is_ascii_uppercase()) {
        return Some(());
    }
    let (state, zip) = region.rsplit_once(' ')?;
    (state.starts_with(|ch: char| ch.is_ascii_uppercase())
        && state
            .bytes()
            .all(|byte| byte.is_ascii_alphabetic() || byte == b' ')
        && zip.len() == 5
        && zip.bytes().all(|byte| byte.is_ascii_digit()))
    .then_some(())
}

fn render_clock(normalized: &str) -> Option<String> {
    let (hour, minute) = normalized.split_once(':')?;
    let hour = hour.parse::<u32>().ok()?;
    let minute = minute.parse::<u32>().ok()?;
    let (period, hour) = match hour {
        0 => ("凌晨", 0),
        1..=11 => ("上午", hour),
        12 => ("中午", hour),
        13..=23 => ("下午", hour - 12),
        _ => return None,
    };
    let hour = if hour == 2 {
        "兩".to_owned()
    } else {
        to_zh_numeral(hour)
    };
    let minute = match minute {
        0 => String::new(),
        30 => "半".to_owned(),
        1..=59 => format!("{}分", to_zh_numeral(minute)),
        _ => return None,
    };
    Some(format!("{period}{hour}點{minute}"))
}
