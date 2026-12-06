use faberline_nlp::Span;

use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;

enum Question {
    Snorkeling,
    Wedding,
    MarryAtNaturalBridges,
    ScatterAshesAtCanyonlands,
    DigTree(Person),
    FeedWildlife(Person),
}

enum Person {
    I,
    We,
}

impl Person {
    fn parse(word: &str) -> Option<Self> {
        match word {
            "i" => Some(Self::I),
            "we" => Some(Self::We),
            _ => None,
        }
    }

    fn render(&self) -> &'static str {
        match self {
            Self::I => "我",
            Self::We => "我們",
        }
    }
}

impl Question {
    fn parse(source: &str) -> Option<Self> {
        let body = source.strip_suffix('?')?;
        let words = normalize(body);
        let words: Vec<_> = words.split(' ').collect();
        match words.as_slice() {
            ["do", "you", "allow", "snorkeling", "at", "the", "beach"] => Some(Self::Snorkeling),
            [
                "are",
                "wedding",
                "ceremonies",
                "allowed",
                "in",
                "the",
                "park",
            ] => Some(Self::Wedding),
            ["can", "i", "get", "married", "in", "natural", "bridges"] => {
                Some(Self::MarryAtNaturalBridges)
            }
            ["can", "i", "scatter", "ashes", "at", "canyonlands"] => {
                Some(Self::ScatterAshesAtCanyonlands)
            }
            [
                "may",
                person,
                "dig",
                "up",
                "a",
                "tree",
                "with",
                "this",
                "permit",
            ] => Some(Self::DigTree(Person::parse(person)?)),
            ["can", person, "feed", "the", "wildlife"] => {
                Some(Self::FeedWildlife(Person::parse(person)?))
            }
            _ => None,
        }
    }

    fn render(&self) -> String {
        match self {
            Self::Snorkeling => "海灘可以浮潛嗎？".into(),
            Self::Wedding => "園區可以舉辦婚禮嗎？".into(),
            Self::MarryAtNaturalBridges => "我可以在天然橋國家紀念區結婚嗎？".into(),
            Self::ScatterAshesAtCanyonlands => "我可以在峽谷地國家公園撒放骨灰嗎？".into(),
            Self::DigTree(person) => format!("{}可以持這張許可證挖起一棵樹嗎？", person.render()),
            Self::FeedWildlife(person) => format!("{}可以餵野生動物嗎？", person.render()),
        }
    }
}

const FILL_HOLE: &str = "you may dig up a tree if you fill in the hole by caving in the sides and scraping in material from the surrounding area.";
const WILDLIFE_BAN: &str =
    "feeding of wildlife, including birds and animals, is strictly prohibited.";
const WILDLIFE_BAN_ZH: &str = "嚴禁餵食野生動物，包括鳥類和其他動物。";

pub(crate) enum Part {
    Text(String),
    RequiredPermit {
        relative_span: Option<Span>,
        prefix: &'static str,
        default_name: &'static str,
    },
}

impl Part {
    fn required_permit(
        source: &str,
        name: &str,
        prefix: &'static str,
        default_name: &'static str,
    ) -> Self {
        // The surrounding answer has already matched. The relative span must
        // still come from the original sentence, before spacing normalization.
        let relative_span = source.to_ascii_lowercase().find(name).map(|start| {
            let start_char = source[..start].chars().count();
            Span {
                start_char,
                end_char: start_char + name.chars().count(),
            }
        });
        Self::RequiredPermit {
            relative_span,
            prefix,
            default_name,
        }
    }

    pub(crate) fn render(self, span: Span, locks: &SpanLockTable) -> Option<String> {
        match self {
            Self::Text(text) => locks.is_empty().then_some(text),
            Self::RequiredPermit {
                relative_span,
                prefix,
                default_name,
            } => {
                let name = match locks.locks.as_slice() {
                    [] => default_name,
                    [lock]
                        if matches!(
                            lock.origin,
                            LockOrigin::Glossary {
                                kind: GlossaryKind::DomainTerm,
                                ..
                            }
                        ) =>
                    {
                        let expected = relative_span?;
                        let expected = Span {
                            start_char: span.start_char + expected.start_char,
                            end_char: span.start_char + expected.end_char,
                        };
                        if lock.source_span != expected {
                            return None;
                        }
                        lock.placeholder.as_str()
                    }
                    _ => return None,
                };
                Some(format!("{prefix}{name}。"))
            }
        }
    }
}

/// Match the question and every answer before rendering any segment.
/// Each part belongs to the corresponding source sentence.
pub(crate) fn translate_exchange(source: &[&str]) -> Option<Vec<Part>> {
    let [question, first_answer, rest @ ..] = source else {
        return None;
    };
    let question = Question::parse(question.trim())?;
    let first_normalized = normalize(first_answer);
    let mut parts = vec![Part::Text(question.render())];
    let text = |value: &str| Part::Text(value.into());
    match (question, first_normalized.as_str(), rest) {
        (Question::MarryAtNaturalBridges, "yes, though a special use permit is required.", []) => {
            parts.push(Part::required_permit(
                first_answer,
                "special use permit",
                "可以，但須取得",
                "特別使用許可證",
            ));
        }
        (Question::ScatterAshesAtCanyonlands, "yes.", [permit])
            if normalize(permit) == "you will need a memorialization permit." =>
        {
            parts.extend([
                text("可以。"),
                Part::required_permit(permit, "memorialization permit", "須取得", "紀念活動許可證"),
            ]);
        }
        (
            Question::ScatterAshesAtCanyonlands,
            "yes. you will need a memorialization permit.",
            [],
        ) => {
            parts.push(Part::required_permit(
                first_answer,
                "memorialization permit",
                "可以。須取得",
                "紀念活動許可證",
            ));
        }
        (Question::MarryAtNaturalBridges | Question::ScatterAshesAtCanyonlands, _, _) => {
            return None;
        }
        (_, "yes.", []) => parts.push(text("可以。")),
        (_, "no.", []) => parts.push(text("不可以。")),
        (Question::Wedding, "yes, on a limited basis.", []) => {
            parts.push(text("可以，但有限制。"));
        }
        (Question::Wedding, "yes, on a limited basis.", [permit])
            if normalize(permit) == "a special use permit is required." =>
        {
            parts.extend([
                text("可以，但有限制，"),
                Part::required_permit(permit, "special use permit", "並須取得", "特別使用許可證"),
            ]);
        }
        (Question::DigTree(_), "yes.", [duty]) if normalize(duty) == FILL_HOLE => {
            parts.extend([
                text("可以，"),
                text("但必須把坑壁推塌，並把周圍的土刮回坑裡填好。"),
            ]);
        }
        (Question::FeedWildlife(_), "no.", [ban]) if normalize(ban) == WILDLIFE_BAN => {
            parts.extend([text("不可以。"), text(WILDLIFE_BAN_ZH)]);
        }
        (Question::FeedWildlife(_), combined, [])
            if combined.strip_prefix("no. ") == Some(WILDLIFE_BAN) =>
        {
            // The sentence segmenter can treat "No." as an abbreviation.
            parts.push(Part::Text(format!("不可以。{WILDLIFE_BAN_ZH}")));
        }
        _ => return None,
    }
    Some(parts)
}

fn normalize(source: &str) -> String {
    source
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}
