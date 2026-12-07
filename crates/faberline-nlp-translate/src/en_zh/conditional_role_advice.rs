//! Preserve the condition, advice, and distinct participants in supported
//! English role assignments.

use faberline_nlp::{Span, doc::Relation};

use super::initial_condition::has_initial_if_boundary;

#[derive(PartialEq, Eq)]
enum NoteKind {
    Verbatim,
    Interaction,
}

impl NoteKind {
    fn parse(action: &str) -> Option<Self> {
        match action {
            "take verbatim notes" => Some(Self::Verbatim),
            "take interaction notes" => Some(Self::Interaction),
            _ => None,
        }
    }

    fn render(self) -> &'static str {
        match self {
            Self::Verbatim => "做逐字紀錄",
            Self::Interaction => "記錄互動過程",
        }
    }
}

fn notes(condition: &str, advice: &str, sentence: Span, relations: &[Relation]) -> Option<String> {
    let role = condition
        .strip_prefix("if there are two ")?
        .strip_suffix(" available for a session")?;
    if !matches!(role, "notetakers" | "note takers") {
        return None;
    }
    let (first_clause, other) = advice
        .split_once(", and the other ")
        .or_else(|| advice.split_once(" and the other "))?;
    let first = NoteKind::parse(first_clause.strip_prefix("consider having one person ")?)?;
    let other = NoteKind::parse(other)?;
    if first == other {
        return None;
    }

    let condition_end = sentence.start_char + condition.len();
    let advice_start = condition_end + 2;
    // The relation can stop at the first assignment. The complete source
    // pattern above must also account for the second assignment.
    if ![advice_start + first_clause.len(), sentence.end_char]
        .into_iter()
        .any(|end_char| {
            has_initial_if_boundary(
                sentence.start_char,
                condition_end,
                Span {
                    start_char: advice_start,
                    end_char,
                },
                relations,
            )
        })
    {
        return None;
    }
    Some(format!(
        "如果這場活動有兩位筆記人員，可以考慮由一位{}，另一位{}。",
        first.render(),
        other.render()
    ))
}

fn boat_access(condition: &str, advice: &str) -> Option<String> {
    let boat = condition.strip_prefix("when someone is entering or exiting the ")?;
    let boat = match boat {
        "canoe" => "獨木舟",
        "kayak" => "皮艇",
        "canoe/kayak" => "獨木舟或皮艇",
        _ => return None,
    };
    let helper_action = advice.strip_prefix("at least one other person should ")?;
    (helper_action == "be helping to stabilize it")
        .then(|| format!("有人上下{boat}時，至少應有另一人協助穩住船身。"))
}

fn lifting(condition: &str, advice: &str) -> Option<String> {
    if condition != "when gently raising the stone" {
        return None;
    }
    let (attendant, operator) = advice
        .strip_prefix("one person should ")?
        .split_once(" while another one ")?;
    (attendant == "stay with the stone at all times" && operator == "works the chain hoist")
        .then(|| "緩緩吊起石件時，應有一人全程留在石件旁，另一人同時操作鏈條吊具。".into())
}

pub(crate) fn translate(source: &str, sentence: Span, relations: &[Relation]) -> Option<String> {
    // The clause offsets below are character offsets because the frames are ASCII.
    if !source.is_ascii() {
        return None;
    }
    let (condition, advice) = source.strip_suffix('.')?.split_once(", ")?;
    let condition = condition.to_ascii_lowercase();
    let advice = advice.to_ascii_lowercase();
    if condition.starts_with("if ") {
        notes(&condition, &advice, sentence, relations)
    } else {
        boat_access(&condition, &advice).or_else(|| lifting(&condition, &advice))
    }
}
