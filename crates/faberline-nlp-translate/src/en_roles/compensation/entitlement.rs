//! Entitlement to completed-service payments and retention of a past payment.

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (condition, rule) = body.split_once(", ")?;
    let (trigger, citation) = condition.split_once(" under ")?;
    let citation = cfr_reference(citation)?;
    let reason = termination_reason(trigger)?;
    let (earned, retained) = rule.split_once(" and is entitled to retain ")?;
    let (employee, payment) = earned.split_once(" is entitled to any ")?;
    let employee = match employee {
        "the employee" => "員工",
        "the participant" => "參與者",
        _ => return None,
    };
    let completed = payment.strip_suffix(" attributable to completed service")?;
    let completed = payment_name(completed, true)?;
    let (payment, qualification) = retained
        .strip_prefix("any portion of ")?
        .split_once(" received ")?;
    let payment = payment
        .strip_suffix(" he or she")
        .or_else(|| payment.strip_suffix(" they"))?;
    let payment = payment
        .strip_prefix("an ")
        .or_else(|| payment.strip_prefix("a "))?;
    let retained = payment_name(payment, false)?;
    if qualification != "that is attributable to uncompleted service" {
        return None;
    }
    Some(format!(
        "依 {citation}，機關因{reason}終止服務協議時，{employee}有權取得對應已完成服務的{completed}；{employee}也有權保留已領取、但對應未完成服務的{retained}部分。"
    ))
}

fn termination_reason(trigger: &str) -> Option<&'static str> {
    let lower = trigger.to_ascii_lowercase();
    let words = lower.split_whitespace().collect::<Vec<_>>();
    let [
        "if",
        "an" | "the",
        "agency",
        "terminates" | "ends",
        "a" | "the",
        "service",
        "agreement",
        "based",
        "on",
        reason @ ..,
    ] = words.as_slice()
    else {
        return None;
    };
    match reason {
        ["management", "needs"] => Some("管理需要"),
        ["operational", "needs"] => Some("營運需要"),
        _ => None,
    }
}

fn payment_name(source: &str, plural: bool) -> Option<&'static str> {
    let (kind, payment) = source.split_once(' ')?;
    if payment != if plural { "payments" } else { "payment" } {
        return None;
    }
    match kind {
        "incentive" => Some("獎勵金"),
        "retention" => Some("留任獎勵金"),
        "relocation" => Some("調遷獎勵金"),
        _ => None,
    }
}

fn cfr_reference(value: &str) -> Option<String> {
    let parts = value.split_whitespace().collect::<Vec<_>>();
    let [title, "CFR", first, join, second] = parts.as_slice() else {
        return None;
    };
    let join = match *join {
        "or" => "或",
        "and" => "及",
        _ => return None,
    };
    if !digits(title) || !cfr_section(first) || !cfr_section(second) {
        return None;
    }
    Some(format!("{title} CFR {first} {join} {second}"))
}

fn digits(source: &str) -> bool {
    !source.is_empty() && source.bytes().all(|byte| byte.is_ascii_digit())
}

fn cfr_section(source: &str) -> bool {
    let Some((part, section)) = source.split_once('.') else {
        return false;
    };
    let Some((section, subsection)) = section.split_once('(') else {
        return false;
    };
    digits(part)
        && digits(section)
        && subsection.strip_suffix(')').is_some_and(|letters| {
            !letters.is_empty() && letters.bytes().all(|byte| byte.is_ascii_lowercase())
        })
}
