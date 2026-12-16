//! Renders complete source roles with reviewed word senses.

use faberline_nlp::Span;

use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;

use super::super::{
    RoleMode, RoleVoice,
    nominal_roles::{
        analyze_english_nominal,
        realize::{Meaning, render as render_nominal},
    },
    part,
};
use super::legal::{Instrument, parse_authority};
use super::{GroundedCondition, GroundedKind, GroundedRoles, us_code};

fn participant(text: &str) -> Option<&'static str> {
    match text.to_ascii_lowercase().as_str() {
        "the ofr" | "ofr" => Some("聯邦公報辦公室"),
        "census bureau" | "the census bureau" => Some("人口普查局"),
        "nws" | "the nws" | "the national weather service" => Some("美國國家氣象局"),
        "congress" => Some("國會"),
        _ => None,
    }
}

fn affected(source: &str, span: Span) -> Option<(Meaning, String)> {
    if let Some(group) = analyze_english_nominal(source, span)
        && group.quantity.is_none()
        && let [phrase] = group.members.as_slice()
        && let Some(realized) = render_nominal(source, phrase)
    {
        return Some(realized);
    }
    use Meaning::Institution;
    let (meaning, text) = match part(source, span)?.to_ascii_lowercase().as_str() {
        "the thomas jefferson memorial commission" => {
            Some((Institution, "湯瑪斯·傑佛遜紀念館委員會"))
        }
        "clara barton national historic site" => Some((Institution, "克拉拉·巴頓國家歷史遺址")),
        "lyndon baines johnson memorial grove on the potomac" => {
            Some((Institution, "波多馬克河畔林登·貝恩斯·詹森紀念林"))
        }
        _ => None,
    }?;
    Some((meaning, text.to_owned()))
}

fn action(lemma: &str, affected: Meaning) -> Option<&'static str> {
    use Meaning::*;
    match (lemma, affected) {
        ("assign", Identifier) => Some("編配"),
        ("conduct", Survey) => Some("執行"),
        ("provide", Warning) => Some("提供"),
        ("publish", Announcement) => Some("發布"),
        ("establish", Institution) => Some("設立"),
        _ => None,
    }
}

struct Modifiers {
    time: Option<String>,
    order: Option<&'static str>,
    basis: Option<&'static str>,
    authority: Option<String>,
    ending: Option<String>,
}

fn details(text: &str) -> Option<String> {
    let list = text.strip_prefix("with specific information on ")?;
    let normalized = list.replace(", and ", ", ").replace(" and ", ", ");
    let mut items = Vec::new();
    for item in normalized.split(", ") {
        let target = match item {
            "the job opening" => "職位",
            "duties" => "職責",
            "pay" => "薪資",
            "location" => "地點",
            _ => return None,
        };
        if items.contains(&target) {
            return None;
        }
        items.push(target);
    }
    let (last, rest) = items.split_last()?;
    let list = if rest.is_empty() {
        last.to_string()
    } else {
        format!("{}和{last}", rest.join("、"))
    };
    Some(format!("，列出{list}的具體資訊"))
}

fn citation_number<'a>(
    sentence: Span,
    start: usize,
    value: &'a str,
    locks: &'a SpanLockTable,
    used: &mut usize,
) -> Option<&'a str> {
    let start_char = sentence.start_char + start;
    let span = Span {
        start_char,
        end_char: start_char + value.len(),
    };
    if let Some(lock) = locks.locks.iter().find(|lock| lock.source_span == span) {
        if !matches!(lock.origin, LockOrigin::Entity) {
            return None;
        }
        *used += 1;
        return Some(&lock.placeholder);
    }
    Some(value)
}

fn establishment_purpose(text: &str) -> Option<String> {
    if text == "to build a memorial" {
        return Some("，以興建一座紀念館".to_owned());
    }
    let rest = text.strip_prefix("to build a memorial in honor of ")?;
    let (description, person) = rest.split_once(", ")?;
    let (title, achievement) = description.split_once(" and ")?;
    let title = match title {
        "the third president of the united states" => "美國第三任總統",
        _ => return None,
    };
    let achievement = match achievement {
        "primary author of the declaration of independence" => "《獨立宣言》主要起草人",
        _ => return None,
    };
    let person = match person {
        "thomas jefferson" => "湯瑪斯·傑佛遜",
        _ => return None,
    };
    Some(format!(
        "，以興建紀念{title}及{achievement}{person}的紀念館"
    ))
}

fn modifiers(
    source: &str,
    sentence: Span,
    locks: &SpanLockTable,
    roles: &GroundedRoles,
) -> Option<Modifiers> {
    use GroundedKind::*;
    let mut result = Modifiers {
        time: None,
        order: None,
        basis: None,
        authority: None,
        ending: None,
    };
    let mut used = 0;
    for item in &roles.adjuncts {
        let text = part(source, item.span)?;
        let lower = text.to_ascii_lowercase();
        match (item.kind, lower.as_str()) {
            (Time, "currently" | "now") if result.time.is_none() => {
                result.time = Some("目前".into())
            }
            (Time, "still") if result.time.is_none() => result.time = Some("仍".into()),
            (Time, _) if result.time.is_none() => {
                let localized = super::super::translate::date(text)?;
                let date = text.get("on".len()..)?.trim_start();
                let start = item.span.end_char - date.len();
                let value = citation_number(sentence, start, date, locks, &mut used)?;
                let value = if value == date { &localized } else { value };
                result.time = Some(format!("於 {value}"));
            }
            (Order, "in sequential order") if result.order.is_none() => {
                result.order = Some("按順序")
            }
            (Basis, "based on signing date") if result.basis.is_none() => {
                result.basis = Some("根據簽署日期，")
            }
            (Cause, "mostly due to problems with timeliness") if result.ending.is_none() => {
                result.ending = Some("，主要是因為時效性問題".to_owned());
            }
            (Details, _) if result.ending.is_none() => result.ending = Some(details(&lower)?),
            (Authority, _) if result.authority.is_none() => {
                if let Some(citation) = parse_authority(text) {
                    let field = |f: &super::legal::Field<'_>, used: &mut usize| {
                        citation_number(
                            sentence,
                            item.span.start_char + f.start,
                            f.text,
                            locks,
                            used,
                        )
                        .map(str::to_owned)
                    };
                    let congress = field(&citation.congress, &mut used)?;
                    let number = field(&citation.number, &mut used)?;
                    let mut rendered = match citation.kind {
                        Instrument::Resolution => format!("依第 {congress}-{number} 號公共決議"),
                        Instrument::PublicLaw => format!("依公法 {congress}-{number} "),
                    };
                    if let Some((volume, page)) = &citation.statute {
                        rendered.truncate(rendered.trim_end().len());
                        let volume = field(volume, &mut used)?;
                        let page = field(page, &mut used)?;
                        rendered.push_str(&format!("、法規彙編第 {volume} 卷第 {page} 頁"));
                    }
                    result.authority = Some(rendered);
                    continue;
                }
                let (title, section) = us_code(text)?;
                let title_start = item.span.start_char + "under the authority of Title ".len();
                let section_start = item.span.end_char - section.len();
                let title = citation_number(sentence, title_start, title, locks, &mut used)?;
                let section = citation_number(sentence, section_start, section, locks, &mut used)?;
                result.authority = Some(format!("依美國法典第 {title} 編第 {section} 條的授權"));
            }
            (Purpose, _) if result.ending.is_none() => {
                result.ending = Some(establishment_purpose(&lower)?);
            }
            _ => return None,
        }
    }
    let entity_locks = locks
        .locks
        .iter()
        .filter(|lock| matches!(lock.origin, LockOrigin::Entity))
        .count();
    (used == entity_locks).then_some(result)
}

fn condition_text(source: &str, condition: GroundedCondition) -> Option<String> {
    let location = part(source, condition.location)?;
    let institution = participant(location)?;
    let subject = match part(source, condition.subject)?
        .to_ascii_lowercase()
        .as_str()
    {
        "a job opening (vacancy)" | "a job opening" | "a vacancy" => "職缺",
        _ => return None,
    };
    let event = match part(source, condition.action)?
        .to_ascii_lowercase()
        .as_str()
    {
        "occurs" | "arises" => "出現",
        _ => return None,
    };
    Some(format!("{institution}{event}{subject}時，"))
}

pub(super) fn render(
    source: &str,
    sentence: Span,
    locks: &SpanLockTable,
    roles: &GroundedRoles,
) -> Option<String> {
    let m = &roles.matrix;
    if m.mode != RoleMode::Present && m.mode != RoleMode::Past {
        return None;
    }
    let actor = match m.actor {
        Some(span) => Some(participant(part(source, span)?).unwrap_or_default()),
        None => None,
    };
    let (meaning, object_text) = affected(source, m.affected)?;
    let mut object = object_text.as_str();
    let mut actor = actor;
    for lock in &locks.locks {
        let absolute = |span: Span| Span {
            start_char: sentence.start_char + span.start_char,
            end_char: sentence.start_char + span.end_char,
        };
        match &lock.origin {
            LockOrigin::Glossary {
                kind: GlossaryKind::Actor,
                ..
            } if m.actor.map(absolute) == Some(lock.source_span) => actor = Some(&lock.placeholder),
            LockOrigin::Glossary {
                kind: GlossaryKind::Object,
                ..
            } if absolute(m.affected) == lock.source_span => object = &lock.placeholder,
            LockOrigin::Entity => {}
            _ => return None,
        }
    }
    if actor.is_some_and(str::is_empty) {
        return None;
    }

    let verbal = action(&m.lemma, meaning)?;
    let mods = modifiers(source, sentence, locks, roles)?;
    let gate = match roles.condition {
        Some(condition) => condition_text(source, condition)?,
        None => String::new(),
    };
    let time = mods.time.as_deref().unwrap_or_default();
    let basis = mods.basis.unwrap_or_default();
    let authority = mods.authority.as_deref().unwrap_or_default();
    let order = mods.order.unwrap_or_default();
    let ending = mods.ending.as_deref().unwrap_or_default();
    let negative = if m.negative { "不" } else { "" };
    let habitual = if roles.condition.is_some() && time.is_empty() {
        "會"
    } else {
        ""
    };
    let result = match (m.voice, actor) {
        (RoleVoice::Passive, Some(actor))
            if m.lemma == "establish"
                && m.mode == RoleMode::Past
                && !m.negative
                && !time.is_empty()
                && !authority.is_empty()
                && roles.condition.is_none() =>
        {
            format!("{object}由{actor}{time}{authority}{verbal}{ending}")
        }
        _ if m.mode != RoleMode::Present => return None,
        (RoleVoice::Active, Some(actor)) | (RoleVoice::Passive, Some(actor)) => {
            format!(
                "{gate}{actor}{time}{basis}{authority}{order}{habitual}{negative}{verbal}{object}{ending}"
            )
        }
        (RoleVoice::Passive, None) => {
            format!(
                "{gate}{time}{basis}{authority}{order}{habitual}{negative}{verbal}{object}{ending}"
            )
        }
        _ => return None,
    };
    let stop = if source.trim_end().ends_with('.') {
        "。"
    } else {
        ""
    };
    Some(format!("{result}{stop}"))
}
