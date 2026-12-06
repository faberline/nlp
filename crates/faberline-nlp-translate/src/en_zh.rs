//! Grammar for supported English writing instructions and prerequisites.
//!
//! Unrecognised constructions return `None`, so the caller can preserve the
//! existing fallback. Objects are complete noun phrases, not substring matches.

#[derive(Clone, Copy)]
enum Verb {
    Use,
    Write,
    Omit,
    Avoid,
}

#[derive(Clone, Copy)]
enum Object {
    ShortSentences,
    ShortParagraphs,
    EverydayWords,
    PlainLanguage,
    ActiveVoice,
    NeedlessWords,
    Jargon,
}

// These noun phrases are only enabled in a complete coordinated instruction.
fn writing_noun_phrase(phrase: &str) -> Option<&'static str> {
    match phrase {
        "plain language" => Some("淺白的文字"),
        "simple sentences" => Some("簡單的句子"),
        "short sentences" => Some("簡短的句子"),
        "short paragraphs" => Some("簡短的段落"),
        "headings" => Some("標題"),
        "subheadings" => Some("子標題"),
        "lists" => Some("清單"),
        "tables" => Some("表格"),
        "simple words" => Some("簡單的用字"),
        _ => None,
    }
}

fn negative_prerequisite_instruction(body: &str) -> Option<String> {
    let blocked = body.strip_prefix("you cannot ")?;
    let (action, prerequisite) = blocked.split_once(" without ")?;
    let action = match action {
        "continue" | "proceed" => "繼續",
        "submit your request" => "送出申請",
        _ => return None,
    };
    let (prerequisite, pause) = match prerequisite {
        "signing in" => ("登入", ""),
        "authorization" => ("取得授權", ""),
        "addressing these issues" => ("處理這些問題", "，"),
        _ => return None,
    };
    Some(format!("未{prerequisite}{pause}就無法{action}"))
}

fn coordinated_instruction(body: &str) -> Option<String> {
    let objects = body.strip_prefix("use ")?;
    let (first, second) = objects.split_once(" and ")?;
    match (writing_noun_phrase(first), writing_noun_phrase(second)) {
        (Some(first), Some(second)) => Some(format!("使用{first}和{second}")),
        _ => shared_modifier_instruction(first, second),
    }
}

// Only pairs with established shared-modifier meanings are accepted.
fn shared_modifier_instruction(first: &str, second: &str) -> Option<String> {
    let (modifier, first) = first.split_once(' ')?;
    let predicate = match (modifier, first, second) {
        ("short", "sentences", "paragraphs")
        | ("short", "paragraphs", "sentences")
        | ("short", "words", "sentences")
        | ("short", "sentences", "words") => "簡短",
        ("simple", "words", "phrases") | ("simple", "phrases", "words") => "簡單易懂",
        ("descriptive", "headings", "subheadings") | ("descriptive", "subheadings", "headings") => {
            "能說明內容"
        }
        _ => return None,
    };
    let noun = |word| match word {
        "sentences" => Some("句子"),
        "paragraphs" => Some("段落"),
        "words" => Some("字詞"),
        "phrases" => Some("片語"),
        "headings" => Some("標題"),
        "subheadings" => Some("子標題"),
        _ => None,
    };
    Some(format!(
        "{}和{}都要{predicate}",
        noun(first)?,
        noun(second)?
    ))
}

pub(super) fn translate_plain_instruction(sentence: &str) -> Option<String> {
    // Only one optional ASCII full stop is supported. Do not silently discard
    // whitespace, punctuation, clauses, or other source material.
    if sentence.trim() != sentence || !sentence.is_ascii() {
        return None;
    }
    let (body, period) = match sentence.strip_suffix('.') {
        Some(body) => (body, true),
        None => (sentence, false),
    };
    let lower = body.to_ascii_lowercase();
    if let Some(mut translated) =
        coordinated_instruction(&lower).or_else(|| negative_prerequisite_instruction(&lower))
    {
        if period {
            translated.push('。');
        }
        return Some(translated);
    }
    let mut words = lower.split(' ');
    let verb = match words.next()? {
        "use" => Verb::Use,
        "write" => Verb::Write,
        "omit" => Verb::Omit,
        "avoid" => Verb::Avoid,
        _ => return None,
    };
    let object = match (words.next(), words.next(), words.next()) {
        (Some("short"), Some("sentences"), None) => Object::ShortSentences,
        (Some("short"), Some("paragraphs"), None) => Object::ShortParagraphs,
        (Some("everyday"), Some("words"), None) => Object::EverydayWords,
        (Some("plain"), Some("language"), None) => Object::PlainLanguage,
        (Some("active"), Some("voice"), None) => Object::ActiveVoice,
        (Some("needless" | "unneeded" | "unnecessary"), Some("words"), None) => {
            Object::NeedlessWords
        }
        (Some("jargon"), None, None) => Object::Jargon,
        _ => return None,
    };
    let translated = match (verb, object) {
        (Verb::Write, Object::ShortSentences) => "句子要寫得簡短",
        (Verb::Write, Object::ShortParagraphs) => "段落要寫得簡短",
        (Verb::Use, Object::ShortSentences) => "句子要簡短",
        (Verb::Use, Object::ShortParagraphs) => "段落要簡短",
        (Verb::Use, Object::EverydayWords) => "使用日常用語",
        (Verb::Use, Object::PlainLanguage) => "使用淺白的文字",
        (Verb::Use, Object::ActiveVoice) => "使用主動語態",
        (Verb::Omit, Object::NeedlessWords) => "刪掉多餘的字詞",
        (Verb::Avoid, Object::NeedlessWords) => "避免使用多餘的字詞",
        (Verb::Avoid, Object::Jargon) => "避免使用行話",
        _ => return None,
    };
    let mut result = translated.to_owned();
    if period {
        result.push('。');
    }
    Some(result)
}
