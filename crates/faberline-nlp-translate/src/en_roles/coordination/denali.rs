//! Keep the road maintenance and the visitors' access as separate clauses.

use super::super::month_number;

pub(super) fn render(left: &str, right: &str) -> Option<(String, String)> {
    let road = left.split_whitespace().collect::<Vec<_>>();
    let access = right.split_whitespace().collect::<Vec<_>>();
    let ["the", "road", "is", "plowed" | "ploughed"] = road.as_slice() else {
        return None;
    };
    let [
        "visitors",
        "can",
        "drive",
        "up",
        "to",
        distance,
        "mile" | "miles",
        "into",
        "the",
        destination,
        "by",
        deadline @ ..,
    ] = access.as_slice()
    else {
        return None;
    };
    if distance.is_empty() || !distance.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let distance = distance.parse::<u16>().ok()?;
    if distance == 0 {
        return None;
    }
    let destination = match *destination {
        "park" => "園區",
        "reserve" => "保護區",
        _ => return None,
    };
    let deadline = match deadline {
        [period, month] => {
            let period = match *period {
                "early" => "上旬",
                "mid" => "中旬",
                "late" => "下旬",
                _ => return None,
            };
            format!("{} 月{period}", month_number(month)?)
        }
        ["the", "end", "of", month] => format!("{} 月底", month_number(month)?),
        _ => return None,
    };
    Some((
        "道路會清雪".to_owned(),
        format!("遊客最晚到 {deadline}就可以開車深入{destination}最多 {distance} 英里"),
    ))
}
