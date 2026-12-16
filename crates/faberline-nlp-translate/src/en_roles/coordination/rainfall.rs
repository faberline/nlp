use super::super::month_number;

pub(super) fn render(left: &str, right: &str) -> Option<(String, String)> {
    let rain = left.split_whitespace().collect::<Vec<_>>();
    let lake = right.split_whitespace().collect::<Vec<_>>();
    let [
        "about",
        percent,
        "of",
        "the",
        "rain",
        "falls",
        "from",
        start,
        "to",
        end,
    ] = rain.as_slice()
    else {
        return None;
    };
    let ["the", "lake", "doesn’t" | "doesn't", "rise", "until", onset] = lake.as_slice() else {
        return None;
    };
    let digits = percent.strip_suffix('%')?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let percent = digits.parse::<u8>().ok()?;
    let (start, end, onset) = (
        month_number(start)?,
        month_number(end)?,
        month_number(onset)?,
    );
    if percent > 100 || start > end {
        return None;
    }
    Some((
        format!("約 {percent}% 的雨水會在 {start} 月至 {end} 月降下"),
        format!("湖水要到 {onset} 月才會上升"),
    ))
}
