//! Form text can establish the editorial meaning of voice and tone.

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (guidance, remainder) = body.split_once(" – ")?;
    let (form_parts, outcome) = remainder.split_once(" – ")?;
    let qualities = guidance
        .strip_suffix(" voice and tone throughout the form")?
        .to_ascii_lowercase();
    let (first, second) = qualities.split_once(", ")?;
    let first = editorial_quality(first)?;
    let second = editorial_quality(second)?;
    if first == second {
        return None;
    }

    let (critical_factors, design) = outcome.split_once(", as well as delivering ")?;
    if critical_factors != "will be critical success factors" {
        return None;
    }
    let questions = design.strip_prefix("questions that progress from ")?;
    let (start, end) = questions.split_once(" to ")?;
    if start != "simple" || end != "more difficult to answer" {
        return None;
    }

    let covered_parts = form_content_list(form_parts)?;
    Some(format!(
        "表單整體應採用{first}且{second}的文風與語氣，涵蓋{covered_parts}；問題也應由簡單逐步增加難度。這些都是成功的關鍵因素。"
    ))
}

fn editorial_quality(word: &str) -> Option<&'static str> {
    match word {
        "respectful" => Some("尊重"),
        "inclusive" => Some("包容"),
        _ => None,
    }
}

fn form_content_list(source: &str) -> Option<String> {
    let source = source.strip_prefix("the ")?;
    let (listed, last) = source.rsplit_once(", and ")?;
    let parts = listed
        .split(", ")
        .chain(std::iter::once(last))
        .map(|part| match part {
            "questions" => Some("問題"),
            "field labels" => Some("欄位標籤"),
            "hint text" => Some("提示文字"),
            "form messaging" => Some("表單訊息"),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    if parts.len() != 4
        || parts
            .iter()
            .enumerate()
            .any(|(i, part)| parts[..i].contains(part))
    {
        return None;
    }
    let (last, listed) = parts.split_last()?;
    Some(format!("{}和{last}", listed.join("、")))
}
