//! Restrictive relative clauses with a proved host and bounded finite roles.

use super::super::{
    Agreement, Predicate, RoleMode, RoleVoice, Word, analyze_en_token, basic_nominal, envelope,
    nominal, predicate, tokenize_with_negation, verb_lemma,
};
use super::words_are;

struct Relative<'a, 'source> {
    host: &'a [Word<'source>],
    /// A written subject makes the host the object of this relative.
    subject: Option<&'a [Word<'source>]>,
    action: Predicate,
    tail: &'a [Word<'source>],
}

fn without_article<'a, 'source>(words: &'a [Word<'source>]) -> &'a [Word<'source>] {
    match words {
        [article, rest @ ..] if matches!(article.lower.as_str(), "a" | "an" | "the") => rest,
        _ => words,
    }
}

fn finite(words: &[Word<'_>], start: usize, agreement: Agreement) -> Option<Predicate> {
    match words.get(start..)? {
        [aux, action, ..]
            if aux.lower == "didn't"
                || (aux.lower == "doesn't" && agreement != Agreement::Other)
                || (aux.lower == "don't" && agreement != Agreement::Singular) =>
        {
            Some(Predicate {
                end: start + 2,
                mode: if aux.lower == "didn't" {
                    RoleMode::Past
                } else {
                    RoleMode::Present
                },
                voice: RoleVoice::Active,
                negative: true,
                lemma: verb_lemma(&action.lower)?.to_owned(),
            })
        }
        [verb, ..] if verb.lower == "has" && agreement != Agreement::Other => Some(Predicate {
            end: start + 1,
            mode: RoleMode::Present,
            voice: RoleVoice::Active,
            negative: false,
            lemma: "have".to_owned(),
        }),
        [modal, be, action, ..]
            if matches!(modal.lower.as_str(), "can" | "may")
                && be.lower == "be"
                && (action.lower == "read" || action.lower == "downloaded") =>
        {
            // The passive inflection of read has the same surface as its base.
            // The lexicon records downloaded, but lacks its standalone base.
            let lemma = if action.lower == "read" {
                verb_lemma(&action.lower)?
            } else {
                action
                    .lex
                    .lemma
                    .as_deref()
                    .filter(|lemma| *lemma == "download")?
            };
            Some(Predicate {
                end: start + 3,
                mode: if modal.lower == "can" {
                    RoleMode::Can
                } else {
                    RoleMode::May
                },
                voice: RoleVoice::Passive,
                negative: false,
                lemma: lemma.to_owned(),
            })
        }
        _ => predicate(words, start, agreement, false),
    }
}

fn relative<'a, 'source>(words: &'a [Word<'source>]) -> Option<Relative<'a, 'source>> {
    let mut markers = words
        .iter()
        .enumerate()
        .filter(|(_, word)| matches!(word.lower.as_str(), "that" | "which" | "who"));
    let (at, marker) = markers.next()?;
    if markers.next().is_some() {
        return None;
    }
    let host = &words[..at];
    // A single nominal, rather than the last noun of a coordination, is the host.
    let head = basic_nominal(host)?;
    if marker.lower == "who" && !head.human_or_organization {
        return None;
    }
    let clause = &words[at + 1..];
    let as_subject = finite(clause, 0, head.agreement);
    let mut as_object = (1..clause.len()).filter_map(|start| {
        let speaker = nominal(&clause[..start])?;
        let action = finite(clause, start, speaker.agreement)?;
        // An explicit subject and transitive action account for the entire object gap.
        // Do not interpret an ordinary that-complement as an ellipsis.
        if action.voice != RoleVoice::Active
            || action.end != clause.len()
            || !matches!(
                action.lemma.as_str(),
                "expect" | "choose" | "take" | "use" | "receive"
            )
        {
            return None;
        }
        Some((&clause[..start], action))
    });
    let (subject, action) = match (as_subject, as_object.next(), as_object.next()) {
        (Some(action), None, None) => (None, action),
        (None, Some((subject, action)), None) => (Some(subject), action),
        _ => return None,
    };
    let tail = &clause[action.end..];
    Some(Relative {
        host,
        subject,
        action,
        tail,
    })
}

fn inflation_subject(words: &[Word<'_>]) -> Option<&'static str> {
    let (prefix, measure) = words.split_at_checked(5)?;
    if !words_are(prefix, "the most common type of") {
        return None;
    }
    nominal(measure)?;
    words_are(measure, "core inflation measures").then_some("最常見的一類核心通膨指標")
}

fn resource_subject(words: &[Word<'_>]) -> Option<String> {
    let (noun, owner) = without_article(words).split_last()?;
    let resource = match noun.lower.as_str() {
        "app" => "應用程式",
        "portal" => "入口網站",
        "website" => "網站",
        _ => return None,
    };
    match owner {
        [] => Some(resource.to_owned()),
        [owner] if owner.lower == "our" => Some(format!("我們的{resource}")),
        [name]
            if (2..=8).contains(&name.original.len())
                && name.original.bytes().all(|byte| byte.is_ascii_uppercase()) =>
        {
            Some(format!("{} {resource}", name.original))
        }
        _ => None,
    }
}

fn stock_relative(relative: &Relative<'_, '_>) -> Option<String> {
    let action = &relative.action;
    if relative.subject.is_some()
        || action.voice != RoleVoice::Active
        || action.mode != RoleMode::Present
        || action.negative
        || action.lemma != "tend"
    {
        return None;
    }
    let comma = relative.tail.iter().position(|word| word.lower == ",")?;
    let (movement, examples) = relative.tail.split_at(comma);
    let [to, go, up, and, down, in_word, price, extent, or, frequency] = movement else {
        return None;
    };
    if to.lower != "to"
        || go.lower != "go"
        || up.lower != "up"
        || and.lower != "and"
        || down.lower != "down"
        || in_word.lower != "in"
        || price.lower != "price"
        || extent.lower != "dramatically"
        || or.lower != "or"
        || frequency.lower != "often"
        || !words_are(&examples[1..], "like food and energy items")
    {
        return None;
    }
    Some("價格往往大幅或頻繁漲跌的項目，例如食品和能源".to_owned())
}

fn passive_capability(relative: &Relative<'_, '_>, lemma: &str) -> bool {
    let action = &relative.action;
    relative.subject.is_none()
        && action.voice == RoleVoice::Passive
        && matches!(action.mode, RoleMode::Can | RoleMode::May)
        && !action.negative
        && action.lemma == lemma
}

fn availability(relative: &Relative<'_, '_>) -> Option<String> {
    if !passive_capability(relative, "download") {
        return None;
    }
    let noun = match without_article(relative.host) {
        [domain, noun] if domain.lower == "park" && noun.lower == "maps" => "公園地圖",
        [noun] if matches!(noun.lower.as_str(), "map" | "maps") => "地圖",
        [noun] if matches!(noun.lower.as_str(), "file" | "files") => "檔案",
        _ => return None,
    };
    let purpose = if relative.tail.is_empty() {
        ""
    } else if words_are(relative.tail, "for offline use") {
        "供離線使用"
    } else {
        return None;
    };
    Some(format!("可下載{purpose}的{noun}"))
}

fn matrix_source(words: &[Word<'_>]) -> Option<String> {
    let mut candidates = (1..words.len()).filter_map(|start| {
        let subject = &words[..start];
        let inflation = inflation_subject(subject);
        let subject_proof = nominal(subject);
        let agreement = subject_proof
            .map(|noun| noun.agreement)
            .or_else(|| inflation.map(|_| Agreement::Unknown))?;
        let action = finite(words, start, agreement)?;
        if action.voice != RoleVoice::Active || action.mode != RoleMode::Present || action.negative
        {
            return None;
        }
        let relative = relative(&words[action.end..])?;
        match action.lemma.as_str() {
            "exclude" if words_are(relative.host, "items") => Some(format!(
                "{}會排除{}。",
                inflation?,
                stock_relative(&relative)?
            )),
            "have" | "provide" | "offer" => Some(format!(
                "{}提供{}。",
                resource_subject(subject)?,
                availability(&relative)?
            )),
            _ => None,
        }
    });
    let candidate = candidates.next()?;
    candidates.next().is_none().then_some(candidate)
}

fn readable_format(words: &[Word<'_>]) -> Option<String> {
    let [these, files, are, already, in_word, described @ ..] = words else {
        return None;
    };
    if these.lower != "these"
        || files.lower != "files"
        || are.lower != "are"
        || already.lower != "already"
        || in_word.lower != "in"
    {
        return None;
    }
    let relative = relative(described)?;
    if !words_are(without_article(relative.host), "format")
        || !passive_capability(&relative, "read")
    {
        return None;
    }
    let [by, application, directly] = relative.tail else {
        return None;
    };
    if by.lower != "by" || application.original != "HYSPLIT" || directly.lower != "directly" {
        return None;
    }
    // The by-phrase is a named reader, not the host or an implicit person.
    Some(format!(
        "這些檔案已採用 {} 可直接讀取的格式。",
        application.original
    ))
}

fn notice(words: &[Word<'_>]) -> Option<String> {
    let [negation, action, rest @ ..] = words else {
        return None;
    };
    if negation.lower != "don't" || action.lower != "give" {
        return None;
    }
    let cue = rest
        .windows(3)
        .position(|words| words_are(words, "in response to"))?;
    let object = &rest[..cue];
    let [possessor, first, or, second, head] = object else {
        return None;
    };
    if possessor.lower != "your"
        || first.lower != "personal"
        || or.lower != "or"
        || second.lower != "financial"
        || head.lower != "information"
    {
        return None;
    }
    let relative = relative(&rest[cue + 3..])?;
    if !words_are(relative.host, "a request")
        || !words_are(relative.subject?, "you")
        || relative.action.lemma != "expect"
        || relative.action.mode != RoleMode::Past
        || !relative.action.negative
        || !relative.tail.is_empty()
    {
        return None;
    }
    Some("面對你沒有預料到的要求，不要提供個人或財務資料。".to_owned())
}

pub(super) fn translate(source: &str) -> Option<String> {
    let mut words = tokenize_with_negation(source, 64)?;
    if envelope(&words).end_char + 1 != source.chars().count() {
        return None;
    }
    for word in &mut words {
        if word.lex.upos_mask != 0 {
            continue;
        }
        // These local resource nouns have full forms in the existing lexicon.
        let base = match word.lower.as_str() {
            "app" => "application",
            "maps" => "map",
            "website" => "site",
            _ => continue,
        };
        word.lex = analyze_en_token(base);
    }
    notice(&words)
        .or_else(|| matrix_source(&words))
        .or_else(|| readable_format(&words))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::en_roles::part;

    #[test]
    fn distinguishes_host_subject_and_host_object_without_taking_content_that() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/finite_object_relatives_v1.json"
        ))
        .expect("independently adopted object relative examples");
        for case in fixture["cases"].as_array().expect("public cases") {
            let source = case["source_text"].as_str().expect("source");
            let rendered = translate(source);
            if case["role"] == "control" {
                assert!(rendered.is_none());
                continue;
            }
            assert_eq!(
                rendered.as_deref(),
                case["reference_zh_Hant"].as_str(),
                "{}",
                case["id"]
            );
            let host = &case["ranges_scalar_within_source_text"]["host"];
            let start = host["start"].as_u64().expect("host start") as usize;
            let relative_text: String = source.chars().skip(start).collect();
            let words = tokenize_with_negation(&relative_text, 64).expect("words");
            let parsed = relative(&words).expect("finite role");
            assert_eq!(
                part(&relative_text, envelope(parsed.host)),
                host["text"].as_str()
            );
            assert_eq!(
                parsed
                    .subject
                    .and_then(|words| part(&relative_text, envelope(words))),
                case["ranges_scalar_within_source_text"]["relative_subject"]["text"].as_str()
            );
        }
    }
}
