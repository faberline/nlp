//! Bounded prohibitions on consecutive overnight stays.

fn number(word: &str) -> Option<&str> {
    (!word.is_empty() && word.bytes().all(|b| b.is_ascii_digit())).then_some(word)
}

fn place(words: &[&str]) -> Option<String> {
    match words {
        ["at", "any", "backcountry", "campsite"] => Some("任何偏遠地區的營地".into()),
        ["at", "any", "shelter"] => Some("任何一座避難小屋".into()),
        ["at", "campsite", n] => Some(format!("第 {} 號營地", number(n)?)),
        _ => None,
    }
}

fn places(words: &[&str]) -> Option<String> {
    if let Some(i) = words.iter().position(|w| *w == "or") {
        let left = place(&words[..i])?;
        let right = place(&words[i + 1..])?;
        Some(format!("{left}或{right}"))
    } else {
        place(words)
    }
}

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let lower = body.to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    let [participant, "may" | "must", "not", "stay", rest @ ..] = words.as_slice() else {
        return None;
    };
    let participant = match *participant {
        "you" => "",
        "visitors" => "遊客",
        "campers" => "露營者",
        _ => return None,
    };
    if let Some(locations) = rest.strip_prefix(&["consecutive", "nights"]) {
        return Some(format!("{participant}不得在{}連住。", places(locations)?));
    }
    let at_for = rest.iter().position(|w| *w == "for")?;
    let location = places(&rest[..at_for])?;
    let duration = &rest[at_for + 1..];
    let ["more", "than", count, "consecutive", unit] = duration else {
        return None;
    };
    let count = number(count)?;
    let value: u32 = count.parse().ok()?;
    if value == 0 || !((*unit == "night" && value == 1) || (*unit == "nights" && value != 1)) {
        return None;
    }
    Some(format!(
        "{participant}不得在{location}連住超過 {count} 晚。"
    ))
}
