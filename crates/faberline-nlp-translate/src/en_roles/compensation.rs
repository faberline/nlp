//! Keep the payer, recipient, and condition of an English compensation clause distinct.

mod eligibility;
mod entitlement;

use crate::lock::SpanLockTable;

fn participant(word: &str) -> Option<&'static str> {
    match word {
        "i" | "me" => Some("我"),
        "we" | "us" => Some("我們"),
        "you" => Some("你"),
        "they" | "them" => Some("他們"),
        _ => None,
    }
}

fn session(words: &[&str]) -> Option<&'static str> {
    match words {
        ["the" | "this", "session"] => Some("這次活動"),
        ["the" | "this", "training", "session"] => Some("這次訓練"),
        ["the" | "this", "interview"] => Some("這次訪談"),
        _ => None,
    }
}

fn render_payment(words: &[&str]) -> Option<String> {
    let (payer, predicate) = match words {
        [subject, "will", predicate @ ..] if matches!(*subject, "i" | "we" | "they") => {
            (participant(subject)?, predicate)
        }
        [subject, predicate @ ..] => {
            let (subject, suffix) = subject.split_once(['\'', '’'])?;
            if suffix != "ll" || !matches!(subject, "i" | "we" | "they") {
                return None;
            }
            (participant(subject)?, predicate)
        }
        [] => return None,
    };
    let [
        "compensate",
        recipient,
        "for",
        "joining",
        host,
        "for",
        event @ ..,
    ] = predicate
    else {
        return None;
    };
    if !matches!(*recipient, "you" | "them") || !matches!(*host, "me" | "us" | "them") {
        return None;
    }
    let recipient = participant(recipient)?;
    let host = participant(host)?;
    let event = session(event)?;
    Some(format!(
        "{recipient}和{host}一起參加{event}，{payer}會給{recipient}報酬。"
    ))
}

fn render_receipt(words: &[&str]) -> Option<String> {
    let (subject, outcome) = match words {
        [subject, "would", outcome @ ..] => (*subject, outcome),
        [subject, outcome @ ..] => {
            let (subject, suffix) = subject.split_once(['\'', '’'])?;
            if suffix != "d" {
                return None;
            }
            (subject, outcome)
        }
        [] => return None,
    };
    if !matches!(subject, "i" | "you" | "we" | "they") {
        return None;
    }
    let [
        "still",
        "receive",
        "compensation",
        "if",
        actor,
        "end",
        condition @ ..,
    ] = outcome
    else {
        return None;
    };
    let (timing, event) = condition.split_last()?;
    if *timing != "early" || *actor != subject {
        return None;
    }
    let actor = participant(actor)?;
    let event = session(event)?;
    Some(format!("即使{actor}提早結束{event}，仍會收到報酬。"))
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || source.len() > 560 || source.contains(['\r', '\n', '\t']) {
        return None;
    }
    let body = source.strip_suffix('.')?;
    let lower = body.to_ascii_lowercase();
    let words = lower.split_ascii_whitespace().collect::<Vec<_>>();
    render_payment(&words)
        .or_else(|| render_receipt(&words))
        .or_else(|| entitlement::translate(source))
        .or_else(|| eligibility::translate(source))
}
