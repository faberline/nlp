//! Overnight restrictions with an explicit location or permit scope.

use super::park_access::statement_body;

pub(crate) fn translate_stay_limit(source: &str) -> Option<String> {
    let (body, stop) = statement_body(source)?;
    let rule = restricted_stay(&body)
        .or_else(|| permitted_move(&body))
        .or_else(|| backcountry_bounds(&body))
        .or_else(|| site_exception(&body))?;
    Some(format!("{rule}{stop}"))
}

fn restricted_stay(body: &str) -> Option<String> {
    let clause = body
        .strip_prefix("you may not stay ")
        .or_else(|| body.strip_prefix("persons may not stay "))?;
    let (written_limit, written_sites) = clause.split_once(" at ")?;
    let sites = match written_sites.split_once(" or ") {
        Some(("any backcountry shelter", "campsite")) => "野外的任何避難小屋或營地".into(),
        Some((first, second)) => {
            format!("{}或{}", site(first)?, site(second.strip_prefix("at ")?)?)
        }
        None => site(written_sites)?,
    };
    if written_limit == "consecutive nights" {
        return Some(format!("不得在{sites}連續過夜"));
    }
    let maximum = written_limit.strip_prefix("more than ")?;
    let maximum = count_before(maximum, " night in a row")
        .or_else(|| count_before(maximum, " nights in a row"))
        .or_else(|| count_before(maximum, " consecutive nights"))?;
    let count = if maximum == 1 {
        "一".to_owned()
    } else {
        maximum.to_string()
    };
    Some(format!("不得在{sites}連住超過{count}晚"))
}

fn site(body: &str) -> Option<String> {
    match body {
        "any shelter" => return Some("任何避難小屋".into()),
        "any backcountry shelter" => return Some("任何野外避難小屋".into()),
        "any backcountry campsite" => return Some("任何野外營地".into()),
        _ => {}
    }
    let id = body.strip_prefix("campsite ")?;
    // A campsite number is an identifier, not the duration of the stay.
    (!id.is_empty() && id.bytes().all(|byte| byte.is_ascii_digit())).then(|| format!("{id}號營地"))
}

fn permitted_move(body: &str) -> Option<String> {
    let body = body.strip_prefix("campers can move to another backcountry site for the ")?;
    let (written_night, written_limit) = body.split_once(" night, but no more than ")?;
    let night = match written_night {
        "second" => "第二晚",
        "third" => "第三晚",
        "fourth" => "第四晚",
        _ => return None,
    };
    let count = count_before(written_limit, " consecutive nights per permit")?;
    Some(format!(
        "露營者{night}可以換到另一處野外營地，但每張許可證最多可連住{count}晚"
    ))
}

fn backcountry_bounds(body: &str) -> Option<String> {
    let body = body.strip_prefix("backcountry camping may not exceed ")?;
    let (site_limit, backcountry_limit) = body.split_once(" or ")?;
    let site_limit = count_before(site_limit, " nights in one campsite location")?;
    let backcountry_limit =
        count_before(backcountry_limit, " consecutive nights in the backcountry")?;
    Some(format!(
        "野外露營時，在同一處營地不得住超過{site_limit}晚，在野外也不得連住超過{backcountry_limit}晚"
    ))
}

fn site_exception(body: &str) -> Option<String> {
    let body = body.strip_prefix("there is a maximum of ")?;
    let (default_limit, exception) = body.split_once(", ")?;
    let default_limit = count_before(default_limit, " consecutive nights at any one site")?;
    let lake_limit = count_before(exception, " nights on jackson lake")?;
    Some(format!(
        "每處營地最多可連住{default_limit}晚，傑克遜湖則最多可住{lake_limit}晚"
    ))
}

fn count_before(source: &str, suffix: &str) -> Option<u32> {
    let count = source.strip_suffix(suffix)?;
    if let Some((word, digits)) = count.split_once(" (") {
        let digits = digits.strip_suffix(')')?;
        let stated = parse_count(word)?;
        return (parse_count(digits)? == stated).then_some(stated);
    }
    parse_count(count)
}

fn parse_count(count: &str) -> Option<u32> {
    let value = match count {
        "one" => 1,
        "two" => 2,
        "three" => 3,
        _ if count.bytes().all(|byte| byte.is_ascii_digit()) => count.parse().ok()?,
        _ => return None,
    };
    (value > 0).then_some(value)
}
