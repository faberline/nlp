enum Question {
    Snorkeling,
    Wedding,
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
            Self::DigTree(person) => format!("{}可以持這張許可證挖起一棵樹嗎？", person.render()),
            Self::FeedWildlife(person) => format!("{}可以餵野生動物嗎？", person.render()),
        }
    }
}

const SPECIAL_USE_PERMIT: &str = "a special use permit is required.";
const FILL_HOLE: &str = "you may dig up a tree if you fill in the hole by caving in the sides and scraping in material from the surrounding area.";
const WILDLIFE_BAN: &str =
    "feeding of wildlife, including birds and animals, is strictly prohibited.";
const WILDLIFE_BAN_ZH: &str = "嚴禁餵食野生動物，包括鳥類和其他動物。";

/// Match the question and all of its answers before translating any segment.
/// Each returned part belongs to the corresponding source span.
pub(crate) fn translate_exchange(source: &[&str]) -> Option<Vec<String>> {
    let [question, first_answer, rest @ ..] = source else {
        return None;
    };
    // A complete driving question and a complete restriction also have
    // standalone routes. Join them only when both name the same location.
    if rest.is_empty()
        && let Some(exchange) =
            super::park_access::translate_driving_exchange(question, first_answer)
    {
        return Some(exchange);
    }
    let question = Question::parse(question.trim())?;
    let first_answer = normalize(first_answer);
    let mut parts = vec![question.render()];
    match (first_answer.as_str(), rest) {
        ("yes.", []) => parts.push("可以。".into()),
        ("no.", []) => parts.push("不可以。".into()),
        ("yes, on a limited basis.", []) if matches!(question, Question::Wedding) => {
            parts.push("可以，但有限制。".into());
        }
        ("yes, on a limited basis.", [permit])
            if matches!(question, Question::Wedding) && normalize(permit) == SPECIAL_USE_PERMIT =>
        {
            parts.extend(["可以，但有限制，".into(), "並須取得特別使用許可證。".into()]);
        }
        ("yes.", [duty])
            if matches!(question, Question::DigTree(_)) && normalize(duty) == FILL_HOLE =>
        {
            parts.extend([
                "可以，".into(),
                "但必須把坑壁推塌，並把周圍的土刮回坑裡填好。".into(),
            ]);
        }
        ("no.", [ban])
            if matches!(question, Question::FeedWildlife(_)) && normalize(ban) == WILDLIFE_BAN =>
        {
            parts.extend(["不可以。".into(), WILDLIFE_BAN_ZH.into()]);
        }
        (combined, [])
            if matches!(question, Question::FeedWildlife(_))
                && combined.strip_prefix("no. ") == Some(WILDLIFE_BAN) =>
        {
            // The sentence segmenter can treat "No." as an abbreviation.
            parts.push(format!("不可以。{WILDLIFE_BAN_ZH}"));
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
