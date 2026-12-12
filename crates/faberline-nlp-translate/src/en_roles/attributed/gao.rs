//! Render a source-proved GAO exclusion complement with two dynamic amounts.
//!
//! The caller has already extracted the complement after `that` and removed
//! the sentence-final period. This parser accepts only the supported passive
//! pattern; it does not match or key on a complete sentence.

pub(super) fn render(content: &str) -> Option<String> {
    if !content.is_ascii() || content.len() > 240 {
        return None;
    }
    let words: Vec<&str> = content.split_ascii_whitespace().collect();

    let (excluded, mut at) = billion_amount(&words, 0)?;
    if !is(&words, at, "in") || !is(&words, at + 1, "outlays") {
        return None;
    }
    at += 2;

    if !is(&words, at, "was")
        || !is(&words, at + 1, "not")
        || !is(&words, at + 2, "included")
        || !is(&words, at + 3, "in")
        || !is(&words, at + 4, "fiscal")
        || !is(&words, at + 5, "year")
    {
        return None;
    }
    at += 6;

    let year = *words.get(at)?;
    if year.len() != 4 || !year.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let year_value = year.parse::<u16>().ok()?;
    if year_value < 1000 {
        return None;
    }
    at += 1;

    if !is(&words, at, "government-wide")
        || !is(&words, at + 1, "net")
        || !is(&words, at + 2, "outlays")
        || !is(&words, at + 3, "of")
    {
        return None;
    }
    at += 4;

    let (reference_total, end) = billion_amount(&words, at)?;
    if end != words.len() {
        return None;
    }

    Some(format!(
        "{year} 財政年度政府整體淨支出 {reference_total}中，未包含 {excluded}的支出"
    ))
}

fn billion_amount(words: &[&str], at: usize) -> Option<(String, usize)> {
    let amount = *words.get(at)?;
    if !amount.starts_with('$') || amount.len() < 2 {
        return None;
    }
    if !is(words, at + 1, "billion") {
        return None;
    }
    let written = format!("{amount} billion");
    let rendered = super::billion_usd(&written)?;
    Some((rendered, at + 2))
}

fn is(words: &[&str], at: usize, expected: &str) -> bool {
    words
        .get(at)
        .is_some_and(|word| word.eq_ignore_ascii_case(expected))
}
