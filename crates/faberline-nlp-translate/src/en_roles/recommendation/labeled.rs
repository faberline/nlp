//! Delimit written alternatives without treating any inner conjunction as a choice.

pub(super) struct Alternatives<'a> {
    pub first: &'a str,
    pub second: &'a str,
    pub first_start: usize,
    pub second_start: usize,
}

pub(super) fn split<'a>(
    source: &'a str,
    labels: [&str; 2],
    separator: char,
) -> Option<Alternatives<'a>> {
    let [first_label, second_label] = labels;
    let first_start = format!("({first_label}) ");
    let join = format!("{separator} or ({second_label}) ");
    let rest = source.strip_prefix(&first_start)?;
    let (first, second) = rest.split_once(&join)?;
    if first.trim().is_empty() || second.trim().is_empty() || second.contains(&join) {
        return None;
    }
    Some(Alternatives {
        first,
        second,
        first_start: first_start.len(),
        second_start: first_start.len() + first.len() + join.len(),
    })
}
