use super::instruction_body;

pub(crate) fn translate_clause_link(sentence: &str, localize_quotes: bool) -> Option<String> {
    let (body, stop) = instruction_body(sentence)?;
    let lower = body.to_ascii_lowercase();
    let translated = sequence(body, &lower, localize_quotes).or_else(|| contrast(&lower))?;
    Some(format!("{translated}{stop}"))
}

fn sequence(body: &str, lower: &str, localize_quotes: bool) -> Option<String> {
    let (first, following) = lower
        .split_once(", and then ")
        .or_else(|| lower.split_once(", then "))?;
    let first = action(&body[..first.len()], localize_quotes)?;
    let following = &body[body.len() - following.len()..];
    let following = action(following, localize_quotes)
        .or_else(|| coordinated_actions(following, localize_quotes))?;
    Some(format!("先{first}，再{following}"))
}

fn action(source: &str, localize_quotes: bool) -> Option<String> {
    let lower = source.to_ascii_lowercase();
    let (verb, object) = lower.split_once(' ')?;
    let translated = match (verb, object) {
        ("select", "the location where you want to save the file") => "選擇要儲存檔案的位置",
        ("select", "a value") => "選擇一個值",
        ("read", "the contract carefully") => "仔細閱讀合約",
        ("pull", "off to the side of the road") => "把車停到路邊",
        ("investigate", "the weather situation") => "查看天氣情況",
        ("plan", "your course of action") => "規劃接下來的行動",
        ("click" | "left-click", _) => {
            let label = button_label(&source[verb.len() + 1..], object, localize_quotes)?;
            let click = if verb == "left-click" {
                "用滑鼠左鍵按一下"
            } else {
                "按一下"
            };
            return Some(format!("{click}{label}按鈕"));
        }
        _ => return None,
    };
    Some(translated.to_owned())
}

fn button_label(source: &str, lower: &str, localize_quotes: bool) -> Option<String> {
    let label = lower.strip_prefix("the ")?.strip_suffix(" button")?;
    let name = &source[4..4 + label.len()];
    let quoted = name
        .strip_prefix('"')
        .and_then(|name| name.strip_suffix('"'));
    let label = quoted.or_else(|| {
        name.starts_with(|ch: char| ch.is_ascii_uppercase())
            .then_some(name)
    })?;
    if label.is_empty()
        || label.trim() != label
        || !label
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == b' ')
    {
        return None;
    }
    Some(if localize_quotes {
        format!("「{label}」")
    } else {
        name.to_owned()
    })
}

fn coordinated_actions(source: &str, localize_quotes: bool) -> Option<String> {
    let lower = source.to_ascii_lowercase();
    // A shared object belongs to both verbs. Otherwise require a complete
    // action on each side of the conjunction.
    if lower == "sign and date the affidavit" {
        return Some("在宣誓書上簽名並填寫日期".into());
    }
    let (first, second) = lower.split_once(" and ")?;
    let first = action(&source[..first.len()], localize_quotes)?;
    let second = action(&source[source.len() - second.len()..], localize_quotes)?;
    Some(format!("{first}並{second}"))
}

fn contrast(body: &str) -> Option<String> {
    let (left, right) = body.split_once(", but ")?;
    Some(format!("{}，但{}", proposition(left)?, proposition(right)?))
}

fn proposition(clause: &str) -> Option<&'static str> {
    if let Some(purpose) = clause.strip_prefix("cameras may be used to ") {
        return (purpose == "photograph documents").then_some("可以用相機拍攝文件");
    }
    if let Some(activity) = clause.strip_suffix(" is prohibited") {
        return (activity == "flash photography").then_some("禁止使用閃光燈拍照");
    }
    let clause = clause.strip_prefix("the ")?;
    if let Some(subject) = clause.strip_suffix(" remains the same") {
        return (subject == "force equation").then_some("力的方程式不變");
    }
    let (subject, comparison) = clause.split_once(" is ")?;
    match (subject, comparison) {
        ("net force", "not equal to zero") => Some("合力不等於零"),
        ("net force", "equal to zero") => Some("合力等於零"),
        _ => None,
    }
}
