//! A passive prohibition on using a card for a stated type of expense.

pub(super) fn translate(source: &str) -> Option<String> {
    let lower = source.strip_suffix('.')?.to_ascii_lowercase();
    let words = lower.split_whitespace().collect::<Vec<_>>();
    let predicate = words
        .windows(4)
        .position(|part| matches!(part, ["must" | "shall", "not", "be", "used"]))?;
    let (subject, tail) = words.split_at(predicate);
    let card = match subject {
        ["the", "government", "charge", "card"] => "政府公務卡",
        ["the", "government", "travel", "card"] => "政府公務差旅卡",
        ["the", "government", "purchase", "card"] => "政府採購卡",
        _ => return None,
    };
    let purpose = match &tail[4..] {
        ["for", "any", "personal", "travel", "expenses"] => "任何個人旅行費用",
        ["for", "any", "personal", "expenses"] => "任何個人支出",
        _ => return None,
    };
    Some(format!("不得使用{card}支付{purpose}。"))
}
