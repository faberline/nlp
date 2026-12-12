//! Renders verified English roles only when each phrase has reviewed target wording.

use faberline_nlp::Span;

use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;

use super::{
    EmbeddedClause, EmbeddedMode, EmbeddedVoice, EnglishRoles, FiniteComplement, RoleAdjunct,
    RoleAdjunctKind, RoleMode, RoleVoice, analyze_english_clause, part,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectKind {
    Proclamation,
    Remarks,
    Warnings,
    Household,
    Answers,
    Mars,
    Data,
}

fn participant_term(text: &str) -> Option<&'static str> {
    match text.to_ascii_lowercase().as_str() {
        "president george bush" => Some("喬治·布希總統"),
        "german ambassador wolfgang ischinger" => Some("德國大使沃夫岡·伊辛格"),
        "the national weather service" => Some("美國國家氣象局"),
        "your response to the 2020 census" => Some("你對 2020 年人口普查的回覆"),
        "a rover and a small helicopter" => Some("一輛探測車和一架小型直升機"),
        "the census bureau" => Some("人口普查局"),
        "nasa" => Some("NASA"),
        "scientists" => Some("科學家"),
        "niosh researchers" => Some("美國國家職業安全衛生研究所的研究人員"),
        _ => None,
    }
}

fn embedded_participant(text: &str) -> Option<&'static str> {
    match text.to_ascii_lowercase().as_str() {
        "astronauts" => Some("太空人"),
        "people" => Some("人"),
        "people in space" => Some("太空中的人"),
        "nanoparticles" => Some("奈米粒子"),
        "exposures" => Some("暴露"),
        _ => participant_term(text),
    }
}

fn embedded_text(source: &str, clause: &EmbeddedClause, relative: bool) -> Option<String> {
    if clause.negative {
        return None;
    }
    let subject = embedded_participant(part(source, clause.subject)?)?;
    let argument = match clause.argument {
        Some(span) => Some(part(source, span)?),
        None => None,
    };
    let context = match clause.adjuncts.as_slice() {
        [] => "",
        [item] if item.kind == RoleAdjunctKind::Context => part(source, item.span)?,
        _ => return None,
    };
    let modal = match clause.mode {
        EmbeddedMode::May => "可能",
        EmbeddedMode::Could => "能",
        EmbeddedMode::Can => "可以",
    };
    match (clause.lemma.as_str(), clause.voice) {
        ("live", EmbeddedVoice::Active)
            if relative && argument.is_none() && context.eq_ignore_ascii_case("in space") =>
        {
            Some(format!("{subject}{modal}在太空中居住"))
        }
        ("grow", EmbeddedVoice::Active)
            if !relative
                && argument.is_some_and(|text| text.eq_ignore_ascii_case("plants"))
                && context.eq_ignore_ascii_case("for food") =>
        {
            Some(format!("{subject}{modal}如何種植植物作為食物"))
        }
        ("toxic", EmbeddedVoice::Property)
            if !relative
                && context.is_empty()
                && argument.is_some_and(|text| text.eq_ignore_ascii_case("toxic")) =>
        {
            Some(format!("{subject}{modal}如何具有毒性"))
        }
        ("control", EmbeddedVoice::Passive)
            if !relative
                && clause.actor.is_none()
                && clause.argument == Some(clause.subject)
                && context.eq_ignore_ascii_case("to safe levels") =>
        {
            // An impersonal question preserves the possible result without naming an agent.
            let ability = if clause.mode == EmbeddedMode::Can {
                ""
            } else {
                modal
            };
            Some(format!("{ability}如何將{subject}控制在安全水準"))
        }
        _ => None,
    }
}

fn complement_text(source: &str, comp: &FiniteComplement) -> Option<String> {
    if let Some(head) = comp.head {
        let [clause] = comp.clauses.as_slice() else {
            return None;
        };
        let noun = match part(source, head)?.to_ascii_lowercase().as_str() {
            "new kinds of homes" => "新型住所",
            "homes" => "住所",
            _ => return None,
        };
        return Some(format!("{}的{noun}", embedded_text(source, clause, true)?));
    }
    let questions = comp
        .clauses
        .iter()
        .map(|clause| embedded_text(source, clause, false))
        .collect::<Option<Vec<_>>>()?;
    Some(questions.join("，以及"))
}

fn render_complement(
    source: &str,
    sentence: Span,
    locks: &SpanLockTable,
    roles: &EnglishRoles,
    comp: &FiniteComplement,
) -> Option<String> {
    if roles.voice != RoleVoice::Active
        || roles.mode != RoleMode::PresentProgressive
        || roles.negative
        || roles.lemma != "study"
    {
        return None;
    }
    let object = complement_text(source, comp);
    let outer = participant_term(part(source, roles.subject)?);
    let actor = roles.actor.map(|_| outer.unwrap_or_default());
    let (actor, object) = lock_terms(
        roles,
        sentence,
        locks,
        actor,
        object.as_deref().unwrap_or_default(),
    )?;
    let subject = actor.or(outer).filter(|term| !term.is_empty())?;
    if object.is_empty() {
        return None;
    }
    let (prefix, study) = match roles.adjuncts.as_slice() {
        [] => ("", "正在研究"),
        [item]
            if item.kind == RoleAdjunctKind::Purpose
                && part(source, item.span)?.eq_ignore_ascii_case("to protect worker health") =>
        {
            ("為保護勞工健康，", "正研究")
        }
        _ => return None,
    };
    let separator = if subject
        .as_bytes()
        .last()
        .is_some_and(u8::is_ascii_alphanumeric)
    {
        " "
    } else {
        ""
    };
    let stop = if source.trim_end().ends_with('.') {
        "。"
    } else {
        ""
    };
    Some(format!("{prefix}{subject}{separator}{study}{object}{stop}"))
}

fn object_term(text: &str) -> Option<(ObjectKind, String)> {
    use ObjectKind::*;
    let lower = text.to_ascii_lowercase();
    let term = match lower.as_str() {
        "remarks" => (Remarks, "談話"),
        "science-based forecasts and warnings" => (Warnings, "以科學為基礎的預報和警報"),
        "your household or business" => (Household, "你的家庭或企業"),
        "your answers to these other surveys" => (Answers, "你對這些其他調查的回答"),
        "mars" => (Mars, "火星"),
        "the data" => (Data, "資料"),
        _ => {
            let id = lower.strip_prefix("proclamation ")?;
            if id.is_empty() || !id.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            return Some((Proclamation, format!("第 {id} 號公告")));
        }
    };
    Some((term.0, term.1.to_owned()))
}

pub(super) fn date(text: &str) -> Option<String> {
    let mut fields = text.split_ascii_whitespace();
    if !fields.next()?.eq_ignore_ascii_case("on") {
        return None;
    }
    let month = super::month_number(fields.next()?)?;
    let day = fields.next()?.strip_suffix(',')?.parse::<u8>().ok()?;
    let year = fields.next()?.parse::<u16>().ok()?;
    (fields.next().is_none() && (1..=31).contains(&day))
        .then(|| format!("{year} 年 {month} 月 {day} 日"))
}

fn tail(source: &str, adjunct: &RoleAdjunct) -> Option<String> {
    let text = part(source, adjunct.span)?;
    match adjunct.kind {
        RoleAdjunctKind::Time => Some(format!("於 {}", date(text)?)),
        RoleAdjunctKind::Context if text.eq_ignore_ascii_case("in a Rose Garden ceremony") => {
            Some("在玫瑰園典禮中".to_owned())
        }
        RoleAdjunctKind::Purpose if text.eq_ignore_ascii_case("to protect life and property") => {
            Some("，以保護生命與財產".to_owned())
        }
        RoleAdjunctKind::Purpose if text.eq_ignore_ascii_case("to participate in a survey") => {
            Some("參加調查".to_owned())
        }
        RoleAdjunctKind::Context if text.eq_ignore_ascii_case("for NCES") => {
            Some("為 NCES ".to_owned())
        }
        _ => None,
    }
}

fn lock_terms<'a>(
    roles: &EnglishRoles,
    sentence: Span,
    locks: &'a SpanLockTable,
    mut actor: Option<&'a str>,
    mut affected: &'a str,
) -> Option<(Option<&'a str>, &'a str)> {
    let absolute = |span: Span| Span {
        start_char: sentence.start_char + span.start_char,
        end_char: sentence.start_char + span.end_char,
    };
    for lock in &locks.locks {
        match &lock.origin {
            LockOrigin::Glossary {
                kind: GlossaryKind::Actor,
                ..
            } if actor.is_some() && roles.actor.map(absolute) == Some(lock.source_span) => {
                actor = Some(&lock.placeholder);
            }
            LockOrigin::Glossary {
                kind: GlossaryKind::Object,
                ..
            } if absolute(roles.affected) == lock.source_span => {
                affected = &lock.placeholder;
            }
            _ => return None,
        }
    }
    Some((actor, affected))
}

pub(crate) fn translate(source: &str, sentence: Span, locks: &SpanLockTable) -> Option<String> {
    use ObjectKind::*;
    use RoleMode::*;
    use RoleVoice::*;

    let (roles, complement) = analyze_english_clause(source)?;
    if let Some(comp) = complement.as_ref() {
        return render_complement(source, sentence, locks, &roles, comp);
    }
    let ends_with_period = source.trim_end().ends_with('.');
    let (kind, affected) = object_term(part(source, roles.affected)?)?;
    let subject = if roles.voice == Active {
        Some(participant_term(part(source, roles.subject)?)?)
    } else {
        None
    };
    let explicit_actor = match roles.actor {
        Some(span) => Some(participant_term(part(source, span)?)?),
        None => None,
    };
    let (locked_actor, affected) = lock_terms(&roles, sentence, locks, explicit_actor, &affected)?;
    let actor = locked_actor.or(subject);
    let attachments = roles
        .adjuncts
        .iter()
        .map(|item| tail(source, item))
        .collect::<Option<Vec<_>>>()?
        .concat();
    let result = match (
        roles.voice,
        roles.mode,
        roles.negative,
        kind,
        roles.lemma.as_str(),
    ) {
        (Passive, Past, false, Proclamation, "sign") => {
            format!("{affected}由{}{attachments}簽署", actor?)
        }
        (Active, Present, false, Remarks, "give") if attachments.is_empty() => {
            format!("{}發表{affected}", actor?)
        }
        (Active, Present, false, Warnings, "provide")
            if roles
                .adjuncts
                .iter()
                .all(|item| item.kind == RoleAdjunctKind::Purpose) =>
        {
            format!("{}提供{affected}{attachments}", actor?)
        }
        (Passive, May, false, Household, "select")
            if actor.is_none()
                && roles
                    .adjuncts
                    .iter()
                    .all(|item| item.kind == RoleAdjunctKind::Purpose) =>
        {
            format!("{affected}可能獲選{attachments}")
        }
        (Active, Can, true, Answers, "replace") if attachments.is_empty() => {
            format!("{}無法取代{affected}", actor?)
        }
        (Active, PresentProgressive, false, Mars, "study")
            if roles.adjuncts.is_empty()
                && part(source, roles.subject)?
                    .eq_ignore_ascii_case("a rover and a small helicopter")
                && roles.actor.is_none() =>
        {
            format!("{}正在研究{affected}", subject?)
        }
        (Active, PresentProgressive, false, Data, "collect")
            if roles.adjuncts.len() == 1
                && roles.adjuncts[0].kind == RoleAdjunctKind::Context
                && part(source, roles.adjuncts[0].span)?.eq_ignore_ascii_case("for NCES")
                && part(source, roles.subject)?.eq_ignore_ascii_case("the census bureau") =>
        {
            format!("{}正在{attachments}蒐集{affected}", actor?)
        }
        _ => return None,
    };
    let full_stop = if ends_with_period { "。" } else { "" };
    Some(format!("{result}{full_stop}"))
}
