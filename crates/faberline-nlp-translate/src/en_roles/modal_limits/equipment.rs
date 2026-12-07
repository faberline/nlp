//! Preserve required times and conditions on bringing equipment into a room.

fn equipment_item(source: &str) -> Option<&'static str> {
    match source.trim() {
        "personal computers" => Some("個人電腦"),
        "laptop computers" => Some("筆記型電腦"),
        "tape recorders" => Some("錄音機"),
        "hand-held cameras" | "handheld cameras" => Some("手持相機"),
        "other audio-visual equipment" | "other audiovisual equipment" => Some("其他影音設備"),
        "typewriters" => Some("打字機"),
        _ => None,
    }
}

fn equipment_list(source: &str) -> Option<String> {
    let Some((prefix, last)) = source.rsplit_once(" and ") else {
        return Some(equipment_item(source)?.to_owned());
    };
    let preceding = prefix
        .strip_suffix(',')
        .unwrap_or(prefix)
        .split(',')
        .map(equipment_item)
        .collect::<Option<Vec<_>>>()?;
    Some(format!(
        "{}和{}",
        preceding.join("、"),
        equipment_item(last)?
    ))
}

fn condition(source: &str) -> Option<&'static str> {
    match source {
        "after inspection" => Some("經檢查後"),
        "if their use will not disturb other researchers" => Some("使用時不會打擾其他研究人員"),
        _ => None,
    }
}

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?.to_ascii_lowercase();
    let (subject, permission) = body.split_once(" may be brought into ")?;
    let equipment = equipment_list(subject)?;
    let (destination, conditions) = permission.split_once(" only ")?;
    let room = match destination {
        "the research room" => "研究閱覽室",
        "the reading room" => "閱覽室",
        _ => return None,
    };
    let conditions = conditions
        .split(" and only ")
        .map(condition)
        .collect::<Option<Vec<_>>>()?;
    let conditions = match conditions.as_slice() {
        [single] => (*single).to_owned(),
        [first, second] if first != second => format!("{first}，且{second}"),
        _ => return None,
    };
    Some(format!("{equipment}，只有{conditions}，才可帶進{room}。"))
}
