//! English duration statements with two analyzer-verified bounds.

use faberline_nlp::Span;
use faberline_nlp::doc::{Entity, EntityKind};

pub(crate) fn translate_duration_range(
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
    let body = body.to_ascii_lowercase();
    let (start, end, translated_start, translated_end) = [
        ("routine processing takes ", "", "一般件處理需時", ""),
        ("expedited processing takes ", "", "急件處理需時", ""),
        (
            "currently, the process takes ",
            "",
            "目前，這項流程需時",
            "",
        ),
        (
            "this work is expected to take about ",
            " to complete",
            "這項作業預計約需",
            "才能完成",
        ),
    ]
    .into_iter()
    .find(|(start, end, _, _)| body.starts_with(start) && body.ends_with(end))?;

    const UNIT: &str = " weeks";
    let written = body
        .strip_prefix(start)?
        .strip_suffix(end)?
        .strip_suffix(UNIT)?;
    let (lower, upper) = written
        .split_once('-')
        .or_else(|| written.split_once(" to "))?;
    let lower_value = parse_bound(lower)?;
    let upper_value = parse_bound(upper)?;
    if lower_value > upper_value {
        return None;
    }

    // ASCII makes these byte offsets safe to add to character positions.
    let lower_start = span.start_char + start.len();
    let lower_end = lower_start + lower.len();
    let upper_start = lower_start + written.len() - upper.len();
    let upper_end = upper_start + upper.len() + UNIT.len();
    let lower_verified = entities.iter().any(|entity| {
        entity.kind == EntityKind::Number
            && entity.span.start_char == lower_start
            && entity.span.end_char == lower_end
            && entity.unit.is_none()
            && entity.value.as_deref().and_then(parse_bound) == Some(lower_value)
    });
    let upper_verified = entities.iter().any(|entity| {
        entity.kind == EntityKind::Quantity
            && entity.span.start_char == upper_start
            && entity.span.end_char == upper_end
            && entity.unit.as_deref() == Some("weeks")
            && entity.value.as_deref().and_then(parse_bound) == Some(upper_value)
    });
    if !(lower_verified && upper_verified) {
        return None;
    }
    Some(format!(
        "{translated_start}{lower}至{upper}週{translated_end}{punctuation}"
    ))
}

fn parse_bound(text: &str) -> Option<u64> {
    if !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}
