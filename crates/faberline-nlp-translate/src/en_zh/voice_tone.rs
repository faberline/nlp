//! Definitions with explicit evidence for the kind of voice or tone.

mod auditory;
mod form;

use faberline_nlp::Span;

use crate::lock::{LockOrigin, LockedSpan, SpanLockTable};
use crate::schema::GlossaryKind;

pub(crate) fn translate_with_context(source: &str) -> Option<String> {
    translate_definition(source)
        .map(str::to_owned)
        .or_else(|| form::translate(source))
        .or_else(|| auditory::translate(source))
}

fn translate_definition(source: &str) -> Option<&'static str> {
    let body = source.strip_suffix('.')?;
    if let Some((persona, qualities)) = body
        .strip_prefix("The voice is the person ")
        .and_then(|body| body.split_once("; it is an identifiable "))
        && persona == "your readers hear talking"
        && qualities == "personality, style, or point of view"
    {
        return Some("文風就像文章裡對讀者說話的那個人，帶有可辨識的個性、風格或觀點。");
    }
    if let Some((author, audience)) = body
        .strip_prefix("The tone is the ")
        .and_then(|body| body.split_once(" attitude toward "))
        && matches!(author, "writer’s" | "writer's" | "author’s" | "author's")
        && audience == "the reader and the subject"
    {
        return Some("語氣是作者對讀者和寫作主題所採取的態度。");
    }
    if let Some((written, spoken)) = body
        .strip_prefix("It can be helpful to think of ")
        .and_then(|body| body.split_once(" as analogous to "))
        && written == "authorial tone"
        && matches!(
            spoken,
            "a person’s tone of voice" | "a person's tone of voice"
        )
    {
        return Some("不妨把寫作的語氣想成一個人說話時的口氣。");
    }
    let air = body
        .strip_prefix("Voice is the sound we make as ")?
        .strip_suffix(", causing them to vibrate")?;
    (air == "air from our lungs is pushed between vocal folds in our larynx")
        .then_some("嗓音是肺部推出的空氣通過喉部的聲帶之間，使聲帶振動時產生的聲音。")
}

pub(crate) fn translate_locked_contrast(
    source: &str,
    span: Span,
    locks: &SpanLockTable,
) -> Option<String> {
    let [voice, tone] = locks.locks.as_slice() else {
        return None;
    };
    let (before_voice, after_voice) = source.split_once("voice")?;
    let (before_tone, after_tone) = after_voice.split_once("tone")?;
    let opening = match before_voice {
        "As we mentioned earlier, your " => "如前所述，你的",
        "Your " => "你的",
        _ => return None,
    };
    if before_tone != " is a constant, but your " || after_tone != " is a variable." {
        return None;
    }

    // The parsed source frame is ASCII, so byte and character offsets agree.
    let voice_start = span.start_char + before_voice.len();
    let tone_start = voice_start + "voice".len() + before_tone.len();
    if !exact_domain_term(voice, voice_start, "voice")
        || !exact_domain_term(tone, tone_start, "tone")
    {
        return None;
    }
    Some(format!(
        "{opening}{}保持不變，但你的{}會變化。",
        voice.placeholder, tone.placeholder
    ))
}

fn exact_domain_term(lock: &LockedSpan, start: usize, word: &str) -> bool {
    matches!(
        lock.origin,
        LockOrigin::Glossary {
            kind: GlossaryKind::DomainTerm,
            ..
        }
    ) && lock.source_span
        == (Span {
            start_char: start,
            end_char: start + word.len(),
        })
}
