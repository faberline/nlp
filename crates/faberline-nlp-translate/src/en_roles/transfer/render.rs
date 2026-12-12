//! Renders proved English transfer roles when every unprotected phrase is supported.

use faberline_nlp::Span;

use super::super::{RoleMode, part};
use super::TransferRoles;
use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;

fn term<'a>(source: &str, span: Span, choices: &'a [(&str, &'a str)]) -> Option<&'a str> {
    let surface = part(source, span)?;
    choices
        .iter()
        .find_map(|(english, chinese)| surface.eq_ignore_ascii_case(english).then_some(*chinese))
}

fn pronoun(source: &str, span: Span) -> Option<&'static str> {
    term(
        source,
        span,
        &[
            ("we", "我們"),
            ("us", "我們"),
            ("you", "你"),
            ("I", "我"),
            ("me", "我"),
        ],
    )
}

pub(super) fn render(
    source: &str,
    sentence: Span,
    locks: &SpanLockTable,
    roles: &TransferRoles,
) -> Option<String> {
    if roles.mode != RoleMode::Will || roles.negative {
        return None;
    }
    let absolute = |span: Span| Span {
        start_char: sentence.start_char + span.start_char,
        end_char: sentence.start_char + span.end_char,
    };
    let mut actor_lock = None;
    let mut object_lock = None;
    for lock in &locks.locks {
        match &lock.origin {
            LockOrigin::Glossary {
                kind: GlossaryKind::Actor,
                ..
            } if actor_lock.is_none() && absolute(roles.subject) == lock.source_span => {
                actor_lock = Some(lock.placeholder.as_str());
            }
            LockOrigin::Glossary {
                kind: GlossaryKind::Object,
                ..
            } if object_lock.is_none() && absolute(roles.affected) == lock.source_span => {
                object_lock = Some(lock.placeholder.as_str());
            }
            _ => return None,
        }
    }
    let actor = actor_lock.or_else(|| {
        pronoun(source, roles.subject).or_else(|| {
            term(
                source,
                roles.subject,
                &[
                    ("your child’s doctor", "孩子的醫師"),
                    ("your child's doctor", "孩子的醫師"),
                ],
            )
        })
    })?;
    let recipient = pronoun(source, roles.recipient)?;
    let condition = match &roles.condition {
        Some(condition) => {
            let subject = pronoun(source, condition.subject)?;
            let action = term(source, condition.action, &[("complete", "完成")])?;
            let object = term(source, condition.affected, &[("the survey", "調查")])?;
            let manner = match condition.manner {
                Some(manner) => term(source, manner, &[("online", "在線上")])?,
                None => "",
            };
            let ability = if condition.inability { "無法" } else { "能" };
            format!("如果{subject}{ability}{manner}{action}{object}，")
        }
        None => String::new(),
    };
    let time = match roles.time {
        Some(span) => term(source, span, &[("in a few weeks", "在幾週後")])?,
        None => "",
    };
    let object = match object_lock {
        Some(lock) => lock.to_owned(),
        None => object_phrase(source, roles)?,
    };
    let (modal, action) = match roles.lemma.as_str() {
        "send" => ("將", "寄給"),
        "give" => ("會", "給"),
        _ => return None,
    };
    let punctuation = if source.trim_end().ends_with('.') {
        "。"
    } else {
        ""
    };
    Some(format!(
        "{condition}{actor}{modal}{time}{action}{recipient}{object}{punctuation}"
    ))
}

fn object_phrase(source: &str, roles: &TransferRoles) -> Option<String> {
    let base = term(
        source,
        roles.object,
        &[
            ("a paper questionnaire", "一份紙本問卷"),
            ("Vaccine Information Statements", "疫苗資訊說明書"),
        ],
    )?;
    let Some(relative) = roles.relative.as_ref() else {
        return Some(base.to_owned());
    };
    if relative.negative {
        return None;
    }
    let related = term(source, relative.related, &[("the vaccines", "疫苗")])?;
    let subject = term(source, relative.subject, &[("your child", "孩子")])?;
    let time = term(source, relative.time?, &[("that day", "當天")])?;
    // "Get" is translated as receiving a vaccination only in this noun context.
    let action = term(source, relative.predicate, &[("will be getting", "將接種")])?;
    Some(format!(
        "{base}，內容說明{subject}{time}{action}的{related}"
    ))
}
