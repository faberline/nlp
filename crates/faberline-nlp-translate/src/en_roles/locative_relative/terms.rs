//! Reviewed nominal senses for English location relatives.

use super::super::Word;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjectKind {
    Person,
    Information,
    Restroom,
    VisibleSite,
}

pub(super) struct Object {
    pub kind: ObjectKind,
    pub text: &'static str,
}

pub(super) fn object(words: &[Word<'_>]) -> Option<Object> {
    let stem = without_article(words);
    let (kind, text) = match stem {
        [head] => match (head.lower.as_str(), head.lex.lemma.as_deref()) {
            ("ranger" | "rangers", _) | (_, Some("ranger")) => (ObjectKind::Person, "保育員"),
            ("map" | "maps", _) | (_, Some("map")) => (ObjectKind::Information, "地圖"),
            ("bathroom", _) => (ObjectKind::Restroom, "廁所"),
            _ => return None,
        },
        [modifier, head] if modifier.lower == "cliff" && head.lower == "dwelling" => {
            (ObjectKind::VisibleSite, "崖壁民居")
        }
        _ => return None,
    };
    Some(Object { kind, text })
}

pub(super) fn location(words: &[Word<'_>]) -> Option<&'static str> {
    let stem = match words {
        [article, stem @ ..] if matches!(article.lower.as_str(), "a" | "the") => stem,
        _ => words,
    };
    let [head] = stem else {
        return None;
    };
    Some(match head.lower.as_str() {
        "area" | "areas" => "區域",
        "place" | "places" => "地方",
        "location" | "locations" | "point" | "points" => "地點",
        _ => return None,
    })
}

fn without_article<'a, 'source>(words: &'a [Word<'source>]) -> &'a [Word<'source>] {
    match words {
        [article, stem @ ..] if article.lower == "the" => stem,
        _ => words,
    }
}
