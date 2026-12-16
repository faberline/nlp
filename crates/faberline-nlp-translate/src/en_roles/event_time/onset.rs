//! Bounded evidence for a past onset of a written -ing activity.
use super::super::{Word, envelope, nominal, verb_lemma};
use super::{EventDate, OnsetRoles, calendar_date, words_are};
use faberline_nlp::Span;

fn list_object(words: &[Word<'_>]) -> bool {
    if nominal(words).is_some() {
        return true;
    }
    // A named data category with a separate, coordinated service list.
    let Some(on) = words.iter().position(|w| w.lower == "on") else {
        return false;
    };
    if !words_are(&words[..on], "data") {
        return false;
    }
    let Some(along) = words.iter().position(|w| w.lower == "along") else {
        return false;
    };
    if along <= on + 1 || words.get(along + 1).is_none_or(|w| w.lower != "with") {
        return false;
    }
    let first_end = if words[along - 1].lower == "," {
        along - 1
    } else {
        return false;
    };
    let additional = &words[along + 2..];
    let Some(join) = additional.iter().position(|word| word.lower == "and") else {
        return false;
    };
    is_service_group(&words[on + 1..first_end])
        && is_service_group(&additional[..join])
        && is_service_group(&additional[join + 1..])
}

fn is_service_group(words: &[Word<'_>]) -> bool {
    let Some((head, modifiers)) = words.split_last() else {
        return false;
    };
    matches!(head.lower.as_str(), "service" | "services")
        && head.noun()
        && modifiers.iter().all(|word| {
            // The ordinary lexicon lacks these two telecom modifiers. Their
            // local reading requires the explicit service head.
            word.modifier() || matches!(word.lower.as_str(), "broadband" | "telephony")
        })
}

fn context(words: &[Word<'_>]) -> bool {
    let Some(of) = words.iter().position(|w| w.lower == "of") else {
        return false;
    };
    if !words_are(&words[..of], "with the establishment") {
        return false;
    }
    let tail = &words[of + 1..];
    if tail.len() < 5 || tail[0].lower != "the" || tail[1].lower != "fcc" || tail[2].lower != "form"
    {
        return false;
    }
    tail[3].lower.bytes().all(|b| b.is_ascii_digit()) && words_are(&tail[4..], "data collection")
}

pub(super) fn analyze(words: &[Word<'_>]) -> Option<OnsetRoles> {
    let onset = words.iter().position(|w| w.lower == "began")?;
    let subject = &words[..onset];
    nominal(subject)?;
    let activity = words.get(onset + 1)?;
    if !activity.lower.ends_with("ing") {
        return None;
    }
    let activity_lemma = activity.lex.lemma.as_deref()?;
    verb_lemma(activity_lemma)?;
    let marker = (onset + 2..words.len()).find(|&i| match words[i].lower.as_str() {
        "on" => (i + 2..=words.len()).any(|end| calendar_date(&words[i + 1..end]).is_some()),
        "in" => words
            .get(i + 1)
            .is_some_and(|w| w.lower.len() == 4 && w.lower.bytes().all(|b| b.is_ascii_digit())),
        _ => false,
    })?;
    let mut object_end = marker;
    if words.get(marker.checked_sub(1)?)?.lower == "," {
        object_end -= 1;
    }
    let object = &words[onset + 2..object_end];
    if !list_object(object) {
        return None;
    }
    let after = &words[marker + 1..];
    let (date, date_end) = match words[marker].lower.as_str() {
        "on" => {
            let end = (1..=after.len())
                .rev()
                .find(|&n| calendar_date(&after[..n]).is_some())?;
            (
                EventDate::Day(calendar_date(&after[..end])?),
                marker + 1 + end,
            )
        }
        "in" => {
            let year = after.first()?;
            if year.lower.len() != 4
                || year.lower == "0000"
                || !year.lower.bytes().all(|b| b.is_ascii_digit())
            {
                return None;
            }
            (EventDate::Year(year.lower.parse().ok()?), marker + 2)
        }
        _ => return None,
    };
    let suffix = &words[date_end..];
    let ctx = if suffix.is_empty() {
        None
    } else {
        if !context(suffix) {
            return None;
        }
        Some(envelope(suffix))
    };
    Some(OnsetRoles {
        subject: envelope(subject),
        onset: words[onset].span,
        action: activity.span,
        affected: envelope(object),
        time: envelope(&words[marker..date_end]),
        date,
        context: ctx,
    })
}

pub(super) fn render(source: &str, roles: &OnsetRoles) -> Option<String> {
    let text = |span: Span| super::super::part(source, span);
    let subject = match text(roles.subject)?.to_ascii_lowercase().as_str() {
        "census enumerators" => "人口普查員",
        "the commission" => "委員會",
        _ => return None,
    };
    let activity = text(roles.action)?.to_ascii_lowercase();
    let affected = text(roles.affected)?.to_ascii_lowercase();
    let (action, object) = match activity.as_str() {
        "canvassing" if affected == "the nation" => ("在全國各地進行", "訪查".to_owned()),
        "collecting" => {
            let list = affected.strip_prefix("data on ")?;
            let (first, rest) = list.split_once(", along with ")?;
            let (second, third) = rest.split_once(" and ")?;
            let service = |s| match s {
                "broadband services" => Some("寬頻服務"),
                "local telephone service" => Some("市內電話服務"),
                "mobile telephony service" => Some("行動電話服務"),
                _ => None,
            };
            (
                "蒐集",
                format!(
                    "{}以及{}和{}的資料",
                    service(first)?,
                    service(second)?,
                    service(third)?
                ),
            )
        }
        _ => return None,
    };
    let when = match &roles.date {
        EventDate::Year(year) => format!("{year} 年"),
        EventDate::Day(date) => match date.year {
            Some(year) => format!("{year} 年 {} 月 {} 日", date.month, date.day),
            None => format!("{} 月 {} 日", date.month, date.day),
        },
    };
    let context = match roles.context {
        Some(s) => {
            let phrase = text(s)?.to_ascii_lowercase();
            let number = phrase
                .strip_prefix("with the establishment of the fcc form ")?
                .strip_suffix(" data collection")?;
            Some(format!("隨著 FCC {number} 表格資料蒐集制度的設立，"))
        }
        None => None,
    };
    let context = context.as_deref().unwrap_or_default();
    Some(format!("{subject}於 {when}{context}開始{action}{object}。"))
}
