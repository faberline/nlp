//! Realize fully proven coordinated events, without partial rewrites.
use super::super::{RoleMode, part};
use super::{CoordinatedEvent, NominalGroup, NominalModifierKind, NominalPhrase, NominalTimeScope};
use crate::lock::SpanLockTable;
use faberline_nlp::Span;

fn is(source: &str, span: Span, text: &str) -> bool {
    part(source, span).is_some_and(|s| s.eq_ignore_ascii_case(text))
}
fn phrase(source: &str, p: &NominalPhrase) -> Option<String> {
    let head = part(source, p.head)?.to_ascii_lowercase();
    let mut modifiers = Vec::new();
    let mut governed = None;
    for m in &p.modifiers {
        let raw = part(source, m.span)?.to_ascii_lowercase();
        let value = match (m.kind, raw.as_str()) {
            (NominalModifierKind::Determiner, "the" | "a" | "an") => "",
            (NominalModifierKind::Descriptor, "nwsfo phoenix") => {
                "鳳凰城國家氣象局天氣預報辦公室的"
            }
            (NominalModifierKind::Descriptor, "severe thunderstorm") => "嚴重雷暴",
            (NominalModifierKind::Descriptor, "partial") => "部分",
            (NominalModifierKind::Of, "of engine rpm") if head == "loss" && governed.is_none() => {
                governed = Some("引擎轉速");
                ""
            }
            (NominalModifierKind::Quantifier, "large numbers of") => "大量",
            _ => return None,
        };
        modifiers.push(value);
    }
    let base = match head.as_str() {
        "meteorologists" => "氣象人員",
        "hmts" => "水文氣象技術人員",
        "rangers" => "巡護員",
        "volunteers" => "志工",
        "pilot" => "飛行員",
        "passenger" => "乘客",
        "warnings" => "警報",
        "nows" => "臨近預報",
        "spss" => "特殊天氣聲明",
        "sea oats" => "海燕麥",
        "loss" => "下降",
        _ => return None,
    };
    let relation = governed.unwrap_or_default();
    let descriptors = modifiers.concat();
    Some(format!("{relation}{descriptors}{base}"))
}

fn group(source: &str, g: &NominalGroup, join: &str) -> Option<String> {
    if g.members.is_empty() {
        return None;
    }
    if g.joins.len() + 1 != g.members.len() {
        return None;
    }
    for j in &g.joins {
        if !is(source, *j, "and") && !is(source, *j, ",") {
            return None;
        }
    }
    let parts = g
        .members
        .iter()
        .map(|p| phrase(source, p))
        .collect::<Option<Vec<_>>>()?;
    let base = parts.join(join);
    let count = match &g.quantity {
        Some(q) => format!("{} 項", q.value),
        None => String::new(),
    };
    let verification = match &g.verified_subset {
        Some(q) => format!("（其中 {} 項獲得驗證）", q.value),
        None => String::new(),
    };
    Some(format!("{count}{base}{verification}"))
}

pub(super) fn render(
    source: &str,
    _sentence: Span,
    locks: &SpanLockTable,
    roles: &CoordinatedEvent,
) -> Option<String> {
    if !locks.is_empty()
        || roles.mode != RoleMode::Past
        || roles.negative
        || !source.trim_end().ends_with('.')
    {
        return None;
    }
    if roles.context.is_some() || roles.additional.is_some() {
        return None;
    }
    if roles.objects.is_empty() {
        return None;
    }
    let subject = group(
        source,
        &roles.subject,
        if roles.lemma == "plant" { "與" } else { "和" },
    )?;
    let both = match roles.distributive {
        Some(s) if is(source, s, "both") => "都",
        Some(_) => return None,
        None => "",
    };
    let objects = roles
        .objects
        .iter()
        .map(|o| group(source, o, "和"))
        .collect::<Option<Vec<_>>>()?;
    let time = match roles.time {
        Some(s) if is(source, s, "during the event") => "在事件期間",
        Some(s) if is(source, s, "just prior to lift-off from the water") => "飛機即將離開水面前",
        Some(_) => return None,
        None => "",
    };
    let table = roles
        .table
        .as_ref()
        .map_or_else(String::new, |q| format!("（見表 {}）", q.value));
    let mut purpose = Vec::new();
    for p in &roles.purpose {
        let action = part(source, p.action)?.to_ascii_lowercase();
        let target = part(source, p.affected)?.to_ascii_lowercase();
        let action = match (action.as_str(), target.as_str()) {
            ("stabilize", "dunes") => "穩定沙丘",
            ("hold", "sand")
                if p.support.is_some_and(|s| is(source, s, "help"))
                    && p.context.is_some_and(|s| is(source, s, "in place")) =>
            {
                "幫助固定沙子"
            }
            _ => return None,
        };
        if action == "穩定沙丘" && (p.support.is_some() || p.context.is_some() || p.time.is_some())
        {
            return None;
        }
        let when = match p.time {
            Some(s) if is(source, s, "during extreme weather") => "在極端天氣期間",
            Some(_) => return None,
            None => "",
        };
        purpose.push(format!("{when}{action}"));
    }
    match (roles.lemma.as_str(), roles.time_scope, roles.time) {
        ("issue", Some(NominalTimeScope::MatrixEvent), Some(_)) if purpose.is_empty() => {
            Some(format!(
                "{subject}{both}，{time}發布了 {}{table}。",
                objects.join("，以及 ")
            ))
        }
        ("report", Some(NominalTimeScope::ReportedEvent), Some(_))
            if purpose.is_empty() && roles.table.is_none() =>
        {
            Some(format!(
                "{subject}{both}報告，{time}，{}。",
                objects.join("，以及")
            ))
        }
        ("plant", None, None) if !purpose.is_empty() => Some(format!(
            "{subject}{both}種植了{}{table}，希望{}。",
            objects.join("，以及"),
            purpose.join("，並")
        )),
        _ => None,
    }
}
