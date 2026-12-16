use super::super::Word;

fn duration(words: &[Word<'_>]) -> Option<String> {
    let (approximate, rest) = match words {
        [word, rest @ ..] if word.lower == "about" => (true, rest),
        _ => (false, words),
    };
    let [count, unit] = rest else { return None };
    if count.original.is_empty() || !count.original.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let value: u32 = count.original.parse().ok()?;
    if value == 0
        || !((value == 1 && unit.lower == "minute") || (value != 1 && unit.lower == "minutes"))
    {
        return None;
    }
    Some(format!(
        "{}{} 分鐘",
        if approximate { "約 " } else { "" },
        count.original
    ))
}

pub(super) fn render(verb: &Word<'_>, arguments: &[Word<'_>]) -> Option<String> {
    match verb.lower.as_str() {
        "choose" => {
            let [a, direction, to, walk, for_word, rest @ ..] = arguments else {
                return None;
            };
            if a.lower != "a"
                || direction.lower != "direction"
                || to.lower != "to"
                || walk.lower != "walk"
                || for_word.lower != "for"
            {
                return None;
            }
            Some(format!("選一個方向步行{}", duration(rest)?))
        }
        "walk" => {
            let [in_word, one, direction, for_word, rest @ ..] = arguments else {
                return None;
            };
            if in_word.lower != "in"
                || one.lower != "one"
                || direction.lower != "direction"
                || for_word.lower != "for"
            {
                return None;
            }
            Some(format!("朝一個方向步行{}", duration(rest)?))
        }
        "turn" if matches!(arguments, [word] if word.lower == "around") => Some("轉身掉頭".into()),
        _ => None,
    }
}
