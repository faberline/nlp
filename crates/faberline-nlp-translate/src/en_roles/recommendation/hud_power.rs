//! Complete, bounded power-source obligation with two labeled alternatives.

fn years(text: &str) -> Option<u16> {
    let written = text.strip_suffix("-year")?;
    if written.is_empty() || !written.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let value: u16 = written.parse().ok()?;
    (value > 0).then_some(value)
}

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (rule, choices) = body.split_once(": ")?;
    let (subject, predicate) = rule.split_once(" must ")?;
    if !subject.eq_ignore_ascii_case("each smoke alarm")
        || !predicate.eq_ignore_ascii_case("be powered from")
    {
        return None;
    }
    let alternatives = super::labeled::split(choices, ["i", "ii"], ';')?;
    let first = alternatives.first.to_ascii_lowercase();
    let (primary, secondary) = first.split_once(" and ")?;
    if primary != "the electrical system of the home as the primary power source"
        || secondary != "a battery as a secondary power source"
    {
        return None;
    }
    let second = alternatives.second.to_ascii_lowercase();
    let (battery, condition) = second.split_once(", provided ")?;
    let life = years(
        battery
            .strip_prefix("a battery rated for a ")?
            .strip_suffix(" life")?,
    )?;
    let listed = condition
        .strip_prefix("the smoke alarm is listed for use with a ")?
        .strip_suffix(" battery")?;
    let allowed_life = years(listed)?;
    Some(format!(
        "每具煙霧警報器必須以下列其中一種方式供電：（一）以住宅電力系統作為主要電源，並以電池作為次要電源；或（二）使用額定壽命為 {life} 年的電池，但該警報器必須列名為可搭配 {allowed_life} 年電池使用的產品。"
    ))
}
