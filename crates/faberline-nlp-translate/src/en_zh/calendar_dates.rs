//! Compact English statements with dates already validated by the analyzer.

use faberline_nlp::Span;
use faberline_nlp::doc::{Entity, EntityKind};

use crate::TargetVariant;
use crate::glossary::format_entity_for_target;

pub(crate) fn translate_calendar_date(
    source: &str,
    span: Span,
    entities: &[Entity],
) -> Option<String> {
    if !source.is_ascii() {
        return None;
    }
    let (body, punctuation) = match source.strip_suffix('.') {
        Some(body) => (body, "。"),
        None => (source, ""),
    };

    // Check the absolute span and written form. A partial date match could
    // leave some of the date outside the text consumed by a clause.
    let end = span.start_char.checked_add(body.len())?;
    let fronted = body
        .get(..3)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("on "));
    let date = entities.iter().find(|entity| {
        let fits_position = if fronted {
            entity.span.start_char.checked_sub(span.start_char) == Some(3)
                && entity.span.end_char <= end
        } else {
            entity.span.end_char == end
        };
        entity.kind == EntityKind::Date
            && entity.span.start_char >= span.start_char
            && fits_position
    })?;
    let start = date.span.start_char.checked_sub(span.start_char)?;
    let stop = date.span.end_char.checked_sub(span.start_char)?;
    let written_date = body.get(start..stop)?;
    let normalized = date.value.as_deref()?;
    if !(normalized.starts_with("--") || normalized.len() == 10) {
        return None;
    }
    let canonical = format_entity_for_target(date, TargetVariant::EnUs)?;
    if !written_date.eq_ignore_ascii_case(&canonical) {
        return None;
    }
    let date = format_entity_for_target(date, TargetVariant::ZhHant)?;
    if fronted {
        let clause = body.get(stop..)?.strip_prefix(", ")?.to_ascii_lowercase();
        let activity = canvass_activity(&clause)?;
        return Some(format!("{date}，普查員{activity}{punctuation}"));
    }
    let frame = body.get(..start)?.to_ascii_lowercase();
    let result = if frame == "census day was " {
        format!("{date}是人口普查基準日")
    } else if let Some((event, boundary)) = dated_event(&frame) {
        // For a start or end statement, require one date in the sentence.
        let dates = entities.iter().filter(|entity| {
            entity.kind == EntityKind::Date
                && entity.span.start_char >= span.start_char
                && entity.span.end_char <= span.end_char
        });
        if dates.take(2).count() != 1 {
            return None;
        }
        format!("{event}於{date}{boundary}")
    } else if let Some(activity) = frame.strip_suffix(" on ").and_then(canvass_activity) {
        format!("普查員於{date}{activity}")
    } else {
        let name = frame.strip_prefix("we celebrate ")?.strip_suffix(" on ")?;
        let event = match name {
            "the national park service birthday" => "國家公園管理局的成立紀念日",
            "independence day" => "獨立紀念日",
            _ => return None,
        };
        format!("我們在{date}慶祝{event}")
    };
    Some(result + punctuation)
}

fn dated_event(frame: &str) -> Option<(String, &'static str)> {
    let (event, boundary) = frame.strip_suffix(" on ")?.rsplit_once(' ')?;
    let boundary = match boundary {
        "began" => "開始",
        "ended" => "結束",
        _ => return None,
    };
    let event = if event == "data collection" {
        "資料蒐集".into()
    } else if let Some(phase) = event.strip_prefix("phase ") {
        let valid = match phase.split_once('.') {
            Some((major, minor)) => ascii_digits(major) && ascii_digits(minor),
            None => ascii_digits(phase),
        };
        if !valid {
            return None;
        }
        format!("第{phase}階段")
    } else {
        let (title, ending, activity) = match event.strip_prefix("enumeration for ") {
            Some(title) => (title, " census of population", "的清查工作"),
            None => (event, " census", ""),
        };
        let year = title.strip_prefix("the ")?.strip_suffix(ending)?;
        if year.len() != 4 || !ascii_digits(year) {
            return None;
        }
        // The title year identifies the event. The analyzer's date supplies
        // the date fields independently and can omit its own year.
        format!("{year}年人口普查{activity}")
    };
    Some((event, boundary))
}

fn canvass_activity(clause: &str) -> Option<String> {
    let (actor, activity) = clause.split_once(" began ")?;
    let named_census = match actor {
        "census enumerators" | "the census enumerators" => true,
        "enumerators" | "the enumerators" => false,
        _ => return None,
    };
    let (activity, manner) = match activity.strip_prefix("systematically ") {
        Some(activity) => (activity, "有系統地"),
        None => (activity, ""),
    };
    let area = activity.strip_prefix("canvassing ")?;
    let (area, purpose) = match area.strip_suffix(" to pick up questionnaires") {
        Some(area) => (area, "，以收回問卷"),
        None => (area, ""),
    };
    let location = match area {
        "the nation" if named_census => "在全國各地",
        "their assigned areas" => "到各自負責的區域",
        "their assigned enumeration districts" => "在各自負責的普查區",
        _ => return None,
    };
    Some(format!("開始{manner}{location}訪查{purpose}"))
}

fn ascii_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}
