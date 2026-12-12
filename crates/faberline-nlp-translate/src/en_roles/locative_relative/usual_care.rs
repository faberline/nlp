//! Read a reported rate separately from the definition of usual care.

use super::super::tokenize_bounded;

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (statement, citation) = body.rsplit_once(" (")?;
    let (figure, table) = reference(citation)?;
    let (year, report) = statement.split_once(", ")?;
    let (prefix, year) = year.split_once(' ')?;
    if !prefix.eq_ignore_ascii_case("in") || year.len() != 4 {
        return None;
    }
    positive_integer(year)?;

    let (rate, definition) = report.split_once(", ")?;
    let (percent, statement) = rate.split_once(' ')?;
    let percent = percentage(percent)?;
    let statement = tokenize_bounded(statement, 16)?;
    let words = token_text(&statement);
    let ["of", "adults", "had", complement @ ..] = words.as_slice() else {
        return None;
    };
    let resource = match complement {
        ["a", "source", "of", "usual", "health", "care"] => "慣常醫療照護來源",
        _ => return None,
    };
    let definition = usual_place(definition)?;
    Some(format!(
        "{year} 年，{percent}% 的成人有{resource}，也就是{definition}（圖 {figure}、表 {table}）。"
    ))
}

fn usual_place(definition: &str) -> Option<&'static str> {
    let definition = tokenize_bounded(definition, 20)?;
    let words = token_text(&definition);
    let [
        "meaning",
        "a",
        "usual",
        "place",
        "where",
        "they",
        "go",
        "if",
        condition @ ..,
    ] = words.as_slice()
    else {
        return None;
    };
    match condition {
        ["they", "are", "sick", "and", "need", "care"] => Some("生病且需要照護時通常會去的場所"),
        _ => None,
    }
}

fn token_text<'a>(words: &'a [super::super::Word<'_>]) -> Vec<&'a str> {
    words.iter().map(|word| word.lower.as_str()).collect()
}

fn reference(source: &str) -> Option<(&str, &str)> {
    let (figure, table) = source.strip_suffix(')')?.split_once(", ")?;
    let figure = positive_integer(figure.strip_prefix("Figure ")?)?;
    let table = positive_integer(table.strip_prefix("Table ")?)?;
    Some((figure, table))
}

fn positive_integer(text: &str) -> Option<&str> {
    if !text.bytes().all(|byte| byte.is_ascii_digit()) || text.parse::<u32>().ok()? == 0 {
        return None;
    }
    Some(text)
}

fn percentage(text: &str) -> Option<&str> {
    let value = text.strip_suffix('%')?;
    let (whole, fraction) = match value.split_once('.') {
        Some((_, "")) => return None,
        Some(parts) => parts,
        None => (value, ""),
    };
    if !whole
        .bytes()
        .chain(fraction.bytes())
        .all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let whole: u32 = whole.parse().ok()?;
    if whole > 100 || (whole == 100 && fraction.bytes().any(|byte| byte != b'0')) {
        return None;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::{percentage, reference};

    #[test]
    fn verifies_reported_quantities_and_separate_citations() {
        assert_eq!(percentage("90.30%"), Some("90.30"));
        assert_eq!(percentage("100.000%"), Some("100.000"));
        assert_eq!(percentage("100.0000000000000001%"), None);
        assert_eq!(percentage("+90.3%"), None);
        assert_eq!(percentage("90.%"), None);
        assert_eq!(reference("Figure 25, Table 63)"), Some(("25", "63")));
        assert_eq!(reference("Figure 25, Table 0)"), None);
    }
}
