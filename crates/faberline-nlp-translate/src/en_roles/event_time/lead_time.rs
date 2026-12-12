//! Active events whose written constraint is a minimum lead time.

use faberline_nlp::Span;

use super::super::{Nominal, RoleMode, RoleVoice, Word, envelope, nominal, part, predicate};
use super::{LeadTimeRoles, ReferenceKind, Unit, relative_bound, words_are};

pub(super) fn analyze(words: &[Word<'_>]) -> Option<LeadTimeRoles> {
    let mut markers = words
        .windows(2)
        .enumerate()
        .filter_map(|(index, pair)| words_are(pair, "at least").then_some(index));
    let bound_start = markers.next()?;
    if markers.next().is_some() {
        return None;
    }
    let bound = relative_bound::parse(&words[bound_start..])?;
    let event = &words[..bound_start];

    let mut events = (1..event.len()).filter_map(|start| {
        let (actor, subject, qualifier) = subject(&event[..start])?;
        let finite = predicate(event, start, actor.agreement, false)?;
        if finite.voice != RoleVoice::Active
            || !matches!(finite.mode, RoleMode::Must | RoleMode::Should)
        {
            return None;
        }
        let object = &event[finite.end..];
        nominal(object)?;
        Some(LeadTimeRoles {
            subject,
            subject_qualifier: qualifier,
            predicate: envelope(&event[start..finite.end]),
            action: event[finite.end - 1].span,
            affected: envelope(object),
            mode: finite.mode,
            negative: finite.negative,
            bound,
        })
    });
    let result = events.next()?;
    events.next().is_none().then_some(result)
}

fn subject<'a>(words: &'a [Word<'_>]) -> Option<(Nominal<'a>, Span, Option<Span>)> {
    if let [word] = words
        && matches!(word.lower.as_str(), "me" | "him" | "her" | "them" | "us")
    {
        return None;
    }
    let Some(with) = words.iter().position(|word| word.lower == "with") else {
        return Some((nominal(words)?, envelope(words), None));
    };
    let core = &words[..with];
    let description = &words[with + 1..];
    if nominal(description).is_none() {
        // An adverb modifying a property remains inside the actor qualifier.
        // It cannot attach to the later matrix action across the noun phrase.
        match description {
            [article, adverb, property @ ..]
                if matches!(article.lower.as_str(), "a" | "an" | "the")
                    && adverb.lower == "currently"
                    && property
                        .first()
                        .is_some_and(|word| word.is(faberline_nlp::doc::Upos::Adj)) =>
            {
                nominal(property)?;
            }
            _ => return None,
        }
    }
    Some((
        nominal(core)?,
        envelope(core),
        Some(envelope(&words[with..])),
    ))
}

fn actor(source: &str, roles: &LeadTimeRoles) -> Option<String> {
    let subject = part(source, roles.subject)?;
    if let Some(qualifier) = roles.subject_qualifier {
        let qualifier = part(source, qualifier)?.to_ascii_lowercase();
        let label = if subject.eq_ignore_ascii_case("all twtds") {
            "TWTDS"
        } else if subject.eq_ignore_ascii_case("all facilities") {
            "設施"
        } else {
            return None;
        };
        return match qualifier.as_str() {
            "with a currently effective sewage sludge permit" => {
                let separator = if label == "TWTDS" { " " } else { "" };
                Some(format!(
                    "所有持有目前有效污水污泥許可證的{separator}{label}，"
                ))
            }
            _ => None,
        };
    }
    Some(
        match subject.to_ascii_lowercase().as_str() {
            "researchers" => "研究者",
            "the researcher" => "該研究者",
            "applicants" => "申請人",
            "the applicant" => "該申請人",
            "operators" => "操作人員",
            _ => return None,
        }
        .to_owned(),
    )
}

fn action_and_object(source: &str, roles: &LeadTimeRoles) -> Option<(&'static str, &'static str)> {
    let action = part(source, roles.action)?.to_ascii_lowercase();
    let object = part(source, roles.affected)?.to_ascii_lowercase();
    match (action.as_str(), object.as_str()) {
        ("return", "all records") => Some(("交還", "所有檔案")),
        ("return", "the records") => Some(("交還", "檔案")),
        ("return", "all documents") => Some(("交還", "所有文件")),
        ("submit", "a new application") => Some(("提交", "新申請")),
        ("submit", "the application") => Some(("提交", "申請")),
        _ => None,
    }
}

fn reference(source: &str, roles: &LeadTimeRoles) -> Option<&'static str> {
    let span = part(source, roles.bound.reference)?.to_ascii_lowercase();
    match (roles.bound.reference_kind, span.as_str()) {
        (ReferenceKind::Closing, "closing" | "the closing") => Some("閉館"),
        (ReferenceKind::PermitExpiration, "the expiration date of their existing permit") => {
            Some("現有許可證到期")
        }
        (ReferenceKind::PermitExpiration, "the expiration date of the permit") => {
            Some("該許可證到期")
        }
        _ => None,
    }
}

fn duration(source: &str, roles: &LeadTimeRoles) -> Option<String> {
    let unit = match roles.bound.unit {
        Unit::Minute => "分鐘",
        Unit::Hour => "小時",
        Unit::Day => "天",
        Unit::Week => "週",
        Unit::Month => "個月",
        Unit::Year => "年",
    };
    let value = roles.bound.value;
    let amount = part(source, roles.bound.quantity)?;
    if amount
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphabetic)
    {
        const HAN_NUMBERS: [&str; 21] = [
            "零", "一", "兩", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二",
            "十三", "十四", "十五", "十六", "十七", "十八", "十九", "二十",
        ];
        let number = HAN_NUMBERS.get(usize::try_from(value).ok()?)?;
        return Some(format!("{number}{unit}"));
    }
    Some(format!(" {value} {unit}"))
}

pub(super) fn render(source: &str, roles: &LeadTimeRoles) -> Option<String> {
    if roles.negative {
        return None;
    }
    let actor = actor(source, roles)?;
    let modal = match roles.mode {
        RoleMode::Must => "必須",
        RoleMode::Should => "應",
        _ => return None,
    };
    let (action, object) = action_and_object(source, roles)?;
    let reference = reference(source, roles)?;
    let duration = duration(source, roles)?;
    Some(format!(
        "{actor}{modal}在{reference}前至少{duration}{action}{object}。"
    ))
}
