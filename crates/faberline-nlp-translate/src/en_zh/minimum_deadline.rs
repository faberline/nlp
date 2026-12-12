//! Minimum lead times in complete English instructions and obligations.

use faberline_nlp::Span;
use faberline_nlp::doc::{Entity, EntityKind};

use crate::opaque::to_zh_numeral;

pub(crate) fn translate_minimum_deadline(
    source: &str,
    span: Span,
    entities: &[Entity],
) -> Option<String> {
    const MINIMUM: &str = "at least ";
    if !source.is_ascii() {
        return None;
    }
    let (body, stop) = match source.strip_suffix('.') {
        Some(body) => (body, "。"),
        None => (source, ""),
    };
    let body = body.to_ascii_lowercase();
    let (clause, exception) = match body.strip_prefix("unless the judge orders otherwise, ") {
        Some(clause) => (clause, "除非法官另有指示，"),
        None => (body.as_str(), ""),
    };
    let (leading, rest) = clause.split_once(MINIMUM)?;
    let duration_start = span.start_char.checked_add(body.len() - rest.len())?;
    let (duty, deadline) = if leading.is_empty() {
        let (deadline, duty) = rest.split_once(", ")?;
        (duty, deadline)
    } else {
        (leading.strip_suffix(' ')?, rest)
    };
    let (duration, anchor) = deadline
        .split_once(" before ")
        .or_else(|| deadline.split_once(" prior to "))?;
    let duty = Obligation::parse(duty)?;
    if !exception.is_empty()
        && (anchor != "the hearing" || !matches!(duty, Obligation::HearingFiling))
    {
        return None;
    }
    let anchor = match anchor {
        "closing" | "closing time" => "閉館",
        "the visitor center closes" => "遊客中心關門",
        "the event" => "活動",
        "the hearing" => "聽證會",
        "field activities are proposed to begin" => "預定開始實地活動的日期",
        _ => return None,
    };
    let duration = translate_duration(duration, duration_start, entities)?;
    let (subject, modal, action) = duty.parts();
    Some(format!(
        "{exception}{subject}最遲{modal}在{anchor}前{duration}{action}{stop}"
    ))
}

enum Obligation {
    Directive(&'static str),
    Required {
        subject: &'static str,
        action: &'static str,
    },
    HearingFiling,
}

impl Obligation {
    fn parse(source: &str) -> Option<Self> {
        if let Some(action) = return_action(source) {
            return Some(Self::Directive(action));
        }
        if let Some(object) = source
            .strip_suffix(" need to be submitted")
            .or_else(|| source.strip_suffix(" must be submitted"))
        {
            let subject = match object {
                "applications" => "申請",
                "applications for a permit" | "permit applications" => "許可申請",
                _ => return None,
            };
            return Some(Self::Required {
                subject,
                action: "提出",
            });
        }
        let (actor, action) = source.split_once(" must ")?;
        if actor == "each participating party" && action == "file a prehearing statement" {
            return Some(Self::HearingFiling);
        }
        let subject = match actor {
            "researchers" => "研究者",
            "visitors" => "訪客",
            "you" => "你",
            _ => return None,
        };
        Some(Self::Required {
            subject,
            action: return_action(action)?,
        })
    }

    fn parts(&self) -> (&'static str, &'static str, &'static str) {
        match *self {
            Self::Directive(action) => ("請", "", action),
            Self::Required { subject, action } => (subject, "須", action),
            Self::HearingFiling => ("各參與方", "須", "提出聽證前陳述書"),
        }
    }
}

fn return_action(source: &str) -> Option<&'static str> {
    match source.strip_prefix("return ")? {
        "the chairs" => Some("歸還椅子"),
        "all records" => Some("交還所有檔案"),
        "the documents" => Some("交還文件"),
        _ => None,
    }
}

fn translate_duration(source: &str, start: usize, entities: &[Entity]) -> Option<String> {
    // The analyzer does not emit a quantity for an English slash fraction.
    // Accept a complete half-hour spelling, never its denominator alone.
    if matches!(source, "1/2 hour" | "half an hour") {
        return Some("半小時".to_owned());
    }
    let (number, unit) = match source
        .strip_suffix(" business days")
        .or_else(|| source.strip_suffix(" business day"))
    {
        Some(number) => (number, "business days"),
        None => source.rsplit_once(' ')?,
    };
    let target_unit = match unit {
        "minute" | "minutes" => "分鐘",
        "hour" | "hours" => "小時",
        "day" | "days" => "天",
        "business days" => "個工作日",
        _ => return None,
    };
    let (kind, verified_unit, length) = if unit == "business days" {
        (EntityKind::Number, None, number.len())
    } else {
        (EntityKind::Quantity, Some(unit), source.len())
    };
    let end = start.checked_add(length)?;
    let count = if number == "one" {
        // The analyzer omits bare written "one" as a standalone number.
        1
    } else {
        entities
            .iter()
            .find(|entity| {
                entity.kind == kind
                    && entity.unit.as_deref() == verified_unit
                    && entity.span.start_char == start
                    && entity.span.end_char == end
            })?
            .value
            .as_deref()?
            .parse::<u32>()
            .ok()?
    };
    if count == 0 {
        return None;
    }
    let written = if number.bytes().all(|byte| byte.is_ascii_digit()) {
        count.to_string()
    } else {
        to_zh_numeral(count)
    };
    Some(format!("{written}{target_unit}"))
}
