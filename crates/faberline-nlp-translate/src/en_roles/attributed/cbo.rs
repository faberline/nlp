//! Render a bounded attributed budget estimate, not a realized outcome.
use super::billion_usd;

pub(super) fn render(content: &str) -> Option<String> {
    let source = content.trim();
    let (option, rest) = source
        .strip_prefix("under Option ")?
        .split_once(", which would set ")?;
    if option.is_empty() || !option.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (comparison, rest) = rest.split_once(", the deficit would be reduced by ")?;
    let (measure, groups) = comparison.split_once(" equal to ")?;
    if measure != "the FMAP for the expansion population" || groups != "that for other enrollees" {
        return None;
    }
    let (amount, rest) = rest.split_once(" over the ")?;
    let amount = billion_usd(amount)?;
    let (period, table) = rest.split_once(" period (see Table ")?;
    let table = table.strip_suffix(')')?;
    if table.is_empty() || !table.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (start, end) = period.split_once('–').or_else(|| period.split_once('-'))?;
    let valid_year = |s: &str| s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit());
    if !valid_year(start)
        || !valid_year(end)
        || start.parse::<u16>().ok()? > end.parse::<u16>().ok()?
    {
        return None;
    }
    Some(format!(
        "在選項 {option} 下，赤字於 {start} 至 {end} 年期間將減少 {amount}（見表 {table}）；該選項將把擴大納保族群的聯邦醫療補助比例設為與其他參保者相同"
    ))
}
