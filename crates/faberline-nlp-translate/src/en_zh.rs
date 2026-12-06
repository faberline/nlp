//! A deliberately small grammar for English plain-writing instructions.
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
