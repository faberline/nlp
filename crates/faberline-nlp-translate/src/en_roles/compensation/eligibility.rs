//! Eligibility for an award after release and partial completion of service.

pub(super) fn translate(source: &str) -> Option<String> {
    let lower = source.strip_suffix('.')?.to_ascii_lowercase();
    let words = lower.split_whitespace().collect::<Vec<_>>();
    let [
        "a" | "the",
        "participant",
        "who",
        "is",
        "released",
        "for",
        rest @ ..,
    ] = words.as_slice()
    else {
        return None;
    };
    let (reason, completion) = match rest {
        ["compelling", "personal", "circumstances", "and", rest @ ..] => ("重大個人因素", rest),
        ["medical", "reasons", "and", rest @ ..] => ("健康因素", rest),
        _ => return None,
    };
    let requirement = match completion {
        ["who", "completes", rest @ ..] | ["completes", rest @ ..] => rest,
        _ => return None,
    };
    let after_minimum = match requirement {
        ["at", "least", rest @ ..] | ["no", "less", "than", rest @ ..] => rest,
        _ => return None,
    };
    let [
        percent,
        "percent",
        "of",
        "the",
        "required",
        "term",
        "of",
        "service",
        "is",
        "eligible",
        "for",
        award @ ..,
    ] = after_minimum
    else {
        return None;
    };
    if percent.is_empty() || !percent.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let value = percent.parse::<u8>().ok()?;
    if value > 100 {
        return None;
    }
    let award = match award {
        ["a", "pro-rated" | "prorated", "education", "award"] => "教育獎助金",
        ["a", "pro-rated" | "prorated", "service", "award"] => "服務獎助金",
        _ => return None,
    };
    let participant = if words[0] == "the" {
        "該參與者"
    } else {
        "參與者"
    };
    Some(format!(
        "因{reason}而提前解除服務的{participant}，若已完成規定服務期限至少 {value}%，即符合按比例領取{award}的資格。"
    ))
}
