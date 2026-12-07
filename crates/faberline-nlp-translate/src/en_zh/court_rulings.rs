//! A supported court ruling follows the same court's legal conclusion.

pub(crate) fn translate_court_ruling(source: &str) -> Option<String> {
    let (ruling, prior) = source.split_once(" after ")?;
    let (court, decision) = translate_ruling(ruling)?;
    let conclusion = prior
        .strip_prefix("concluding that ")
        .or_else(|| prior.strip_prefix("holding that "))?;
    let conclusion = translate_conclusion(conclusion)?;
    Some(format!("{court}認定{conclusion}後，{decision}。"))
}

fn translate_ruling(source: &str) -> Option<(&'static str, String)> {
    let (court, decision) = if let Some(action) = source.strip_prefix("The Arizona Supreme Court ")
    {
        ("亞利桑那州最高法院", action)
    } else {
        ("地方法院", source.strip_prefix("The District Court ")?)
    };

    if decision == "denied relief" {
        return Some((court, "駁回了救濟請求".to_owned()));
    }
    let year = decision
        .strip_prefix("granted the ")?
        .strip_suffix(" injunction")?;
    if year.len() == 4 && year.bytes().all(|digit| digit.is_ascii_digit()) {
        return Some((court, format!("核發了 {year} 年的禁制令")));
    }
    None
}

fn translate_conclusion(source: &str) -> Option<&'static str> {
    if source == "a cross on federal land violated the Establishment Clause." {
        return Some("聯邦土地上的一座十字架違反禁止設立國教條款");
    }

    let predicate = source.strip_prefix("Lynch was ")?;
    let (quoted, outside_negation) = match predicate.strip_prefix("not a ") {
        Some(quoted) => (quoted, true),
        None => (predicate, false),
    };
    let words = quoted.strip_prefix('“')?.strip_suffix(".”")?;
    // The existing quote setting handles the source marks after translation.
    match (outside_negation, words) {
        (true, "significant change in the law") => Some(" Lynch 案不構成“法律上的重大變更”"),
        (false, "not a significant change in the law") => Some(" Lynch 案“不構成法律上的重大變更”"),
        _ => None,
    }
}
