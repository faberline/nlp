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

    // These frames end with exactly one complete date. Check the absolute
    // span and written form so a partial match cannot drop any source text.
    let end = span.start_char.checked_add(body.len())?;
    let date = entities.iter().find(|entity| {
        entity.kind == EntityKind::Date
            && entity.span.start_char >= span.start_char
            && entity.span.end_char == end
    })?;
    let start = date.span.start_char.checked_sub(span.start_char)?;
    let (frame, written_date) = body.split_at_checked(start)?;
    let normalized = date.value.as_deref()?;
    if !(normalized.starts_with("--") || normalized.len() == 10) {
        return None;
    }
    let canonical = format_entity_for_target(date, TargetVariant::EnUs)?;
    if !written_date.eq_ignore_ascii_case(&canonical) {
        return None;
    }
    let date = format_entity_for_target(date, TargetVariant::ZhHant)?;
    let frame = frame.to_ascii_lowercase();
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

fn ascii_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}
