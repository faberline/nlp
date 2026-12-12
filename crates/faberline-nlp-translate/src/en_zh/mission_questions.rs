//! Standalone questions about a mission or a set of missions.

pub(crate) fn translate_mission_question(source: &str) -> Option<&'static str> {
    let question = source.strip_suffix('?')?.to_ascii_lowercase();
    if let Some(subject) = question.strip_prefix("what is ") {
        return match subject {
            "nasa's mission" | "nasa’s mission" => Some("NASA 的任務是什麼？"),
            "the minimum mission set" => Some("最低限度需要哪些任務？"),
            "the main purpose of the mission" => Some("這項任務的主要目的是什麼？"),
            _ => None,
        };
    }
    (question == "what are the mission objectives").then_some("這項任務有哪些目標？")
}
