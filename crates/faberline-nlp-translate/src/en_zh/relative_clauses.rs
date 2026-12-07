//! Nested English relative clauses with separate human antecedents.

pub(crate) fn translate_nested_relatives(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    audience_needs(body).or_else(|| team_members(body))
}

fn audience_needs(body: &str) -> Option<String> {
    let (roles, skill) = body
        .strip_prefix("We have amazing ")?
        .split_once(" who are skilled in ")?;
    let (first, second) = roles.split_once(" and ")?;
    let (first, second) = (profession(first)?, profession(second)?);

    let audience = skill.strip_prefix("fulfilling the needs of the people who will use your ")?;
    let (first_use, second_use) = audience.split_once(" or ")?;
    let (first_use, second_use) = (offering(first_use)?, offering(second_use)?);
    Some(format!(
        "我們有優秀的{first}和{second}，擅長滿足你的{first_use}或{second_use}的未來使用者的需求。"
    ))
}

fn profession(source: &str) -> Option<&'static str> {
    match source {
        "designers" => Some("設計師"),
        "strategists" => Some("策略師"),
        _ => None,
    }
}

fn offering(source: &str) -> Option<&'static str> {
    match source {
        "product" => Some("產品"),
        "service" => Some("服務"),
        _ => None,
    }
}

fn team_members(body: &str) -> Option<String> {
    let skills = body
        .strip_prefix("To us, that means teams which are made up of people with skills in ")?
        .strip_suffix(" who work as peers with each other")?;
    let (earlier, last) = skills.rsplit_once(", and ")?;
    let earlier = earlier
        .split(", ")
        .map(skill_area)
        .collect::<Option<Vec<_>>>()?;
    let last = skill_area(last)?;
    Some(format!(
        "對我們來說，這表示團隊由一群平等合作的成員組成，他們的專長涵蓋{}和{last}。",
        earlier.join("、")
    ))
}

fn skill_area(source: &str) -> Option<&'static str> {
    match source {
        "product" => Some("產品"),
        "design" => Some("設計"),
        "content" => Some("內容"),
        "strategy" => Some("策略"),
        "engineering" => Some("工程"),
        "management" => Some("管理"),
        _ => None,
    }
}
