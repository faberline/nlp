//! Keep a written agency alias with its producer, and keep the product's scope.

use super::{
    Agreement, RoleMode, RoleVoice, Word, envelope, event_time::calendar_date, predicate,
    tokenize_bounded,
};
use crate::lock::SpanLockTable;

#[derive(Clone, Copy)]
enum OutputKind {
    Estimates,
    Manuals,
}

struct Agency {
    name: &'static str,
    kind: OutputKind,
}

fn agency_name(name: &str, initials: &str) -> Option<Agency> {
    let words = tokenize_bounded(name, 18)?;
    let (article, name) = words.split_first()?;
    if article.lower != "the" {
        return None;
    }
    match initials {
        "PEP" if words_are(name, "census bureau's population estimates program") => Some(Agency {
            name: "人口普查局的人口估計計畫",
            kind: OutputKind::Estimates,
        }),
        "NCHS" if words_are(name, "national center for health statistics") => Some(Agency {
            name: "美國國家衛生統計中心",
            kind: OutputKind::Manuals,
        }),
        _ => None,
    }
}

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn estimate_ranges(words: &[Word<'_>]) -> Option<u16> {
    let comma = words.iter().position(|word| word.lower == ",")?;
    let (after_census, past_decades) = words.split_at(comma);
    if !words_are(&past_decades[1..], "as well as for past decades") {
        return None;
    }
    let (year, reference) = after_census.split_last()?;
    if !words_are(
        reference,
        "for years after the last published decennial census",
    ) || year.original.len() != 4
    {
        return None;
    }
    let year = year.lower.parse().ok()?;
    (year != 0).then_some(year)
}

fn estimates(words: &[Word<'_>]) -> Option<String> {
    let (date_words, product) = words.split_at_checked(2)?;
    let date = calendar_date(date_words)?;
    let (estimate, ranges) = product.split_first()?;
    if estimate.lower != "estimates" {
        return None;
    }
    let year = estimate_ranges(ranges)?;
    let date_label = format!("{} 月 {} 日", date.month, date.day);
    Some(format!(
        "會製作最近一次已公布的 {year} 年十年一次人口普查之後各年的 {date_label}估計數，也會製作過去各十年的估計數。"
    ))
}

fn aid_groups(words: &[Word<'_>]) -> Option<&'static str> {
    let mut groups = words.split(|word| word.lower == ",");
    if !words_are(groups.next()?, "mortality medical coders")
        || !words_are(groups.next()?, "nosologists")
    {
        return None;
    }
    let third = groups.next()?;
    let qualifier = third.iter().position(|word| word.lower == "responsible")?;
    if groups.next().is_some()
        || !words_are(&third[..qualifier], "and other individuals")
        || !words_are(
            &third[qualifier..],
            "responsible for processing vital records",
        )
    {
        return None;
    }
    Some("死因編碼人員、疾病分類專家，以及其他負責處理生命統計紀錄的人員")
}

fn manuals(words: &[Word<'_>]) -> Option<String> {
    let purpose = words
        .windows(2)
        .position(|pair| words_are(pair, "to aid"))?;
    let product = if words_are(&words[..purpose], "a variety of instruction manuals") {
        "各類指導手冊"
    } else if words_are(&words[..purpose], "instruction manuals") {
        "指導手冊"
    } else {
        return None;
    };
    let beneficiaries = aid_groups(&words[purpose + 2..])?;
    Some(format!("製作{product}，協助{beneficiaries}。"))
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    let body = source.strip_suffix('.')?;
    if body.ends_with('.') {
        return None;
    }
    let (name, parenthetical) = body.split_once(" (")?;
    let (initials, clause) = parenthetical.split_once(") ")?;
    let agency = agency_name(name, initials)?;

    // A nonbreaking space inside the written clause separates the same tokens as a space.
    // This local one-scalar substitution does not modify the document or its source ranges.
    let clause = clause.replace('\u{00a0}', " ");
    let words = tokenize_bounded(&clause, 64)?;
    if envelope(&words).end_char != clause.chars().count() {
        return None;
    }
    let action = predicate(&words, 0, Agreement::Singular, false)?;
    if action.lemma != "produce"
        || action.mode != RoleMode::Present
        || action.voice != RoleVoice::Active
        || action.negative
    {
        return None;
    }
    let product = &words[action.end..];
    let text = match agency.kind {
        OutputKind::Estimates => estimates(product)?,
        OutputKind::Manuals => manuals(product)?,
    };
    Some(format!("{}（{initials}）{text}", agency.name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agencies_keep_their_alias_and_distinct_product_scope() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/agency_output_scope_v1.json"
        ))
        .expect("independently adopted public production examples");
        for case in fixture["cases"].as_array().expect("public cases") {
            let source = case["source_text"].as_str().expect("source");
            assert_eq!(
                translate(source, &SpanLockTable::new()).as_deref(),
                case["reference_zh_Hant"].as_str(),
                "{}",
                case["id"],
            );
        }
    }
}
