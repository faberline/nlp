use faberline_nlp::{
    Span,
    doc::{Relation, RelationKind, RelationLevel},
};

#[derive(Clone, Copy)]
enum Condition {
    Questions,
    QuestionsDuringSession,
    LookingForWaysToContribute,
}

impl Condition {
    fn parse(clause: &str) -> Option<Self> {
        match clause.strip_prefix("if you ")? {
            "have any questions" => Some(Self::Questions),
            "have any questions as we go along" => Some(Self::QuestionsDuringSession),
            "are looking for ways to contribute" => Some(Self::LookingForWaysToContribute),
            _ => None,
        }
    }

    fn render(self) -> &'static str {
        match self {
            Self::Questions => "你有任何問題",
            Self::QuestionsDuringSession => "過程中有任何問題",
            Self::LookingForWaysToContribute => "你想找貢獻方式",
        }
    }

    fn supplies_questions(self) -> bool {
        matches!(self, Self::Questions | Self::QuestionsDuringSession)
    }
}

fn consequence(clause: &str, condition: Condition) -> Option<&'static str> {
    match clause {
        "please contact us" => Some("請聯絡我們"),
        // Keep the invitation without assigning an antecedent to “them”.
        "just ask them" if condition.supplies_questions() => Some("直接問就好"),
        "you should start by looking at the open issues on github" => {
            Some("應該先查看 GitHub 上尚未關閉的議題")
        }
        _ => None,
    }
}

pub(crate) fn translate_initial_condition(
    source: &str,
    sentence: Span,
    relations: &[Relation],
) -> Option<String> {
    // These phrases are ASCII. Their byte offsets also index source characters.
    if !source.is_ascii() {
        return None;
    }
    let (condition, main_clause) = source.strip_suffix('.')?.split_once(", ")?;
    let comma = sentence.start_char + condition.len();
    // Require the relation to cover both full clauses of this sentence. A
    // relation alone does not establish that either clause can be translated.
    if !has_initial_if_boundary(
        sentence.start_char,
        comma,
        Span {
            start_char: comma + 2,
            end_char: sentence.end_char,
        },
        relations,
    ) {
        return None;
    }
    let condition = Condition::parse(&condition.to_ascii_lowercase())?;
    let main_clause = consequence(&main_clause.to_ascii_lowercase(), condition)?;
    Some(format!("如果{}，{main_clause}。", condition.render()))
}

pub(super) fn has_initial_if_boundary(
    sentence_start: usize,
    condition_end: usize,
    consequence: Span,
    relations: &[Relation],
) -> bool {
    relations.iter().any(|relation| {
        relation.kind == RelationKind::Condition
            && relation.level == RelationLevel::Clause
            && relation.correlate.is_none()
            && relation.connector.start_char == sentence_start
            && relation.connector.end_char == sentence_start + 2
            && relation.arg1.start_char == sentence_start
            && relation.arg1.end_char == condition_end
            && relation.arg2 == consequence
    })
}
