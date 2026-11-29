use super::{
    after_character_step, after_character_unit, after_clause_comma, skip_space, strip_prefix,
    trim_space_end,
};
use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;
use faberline_nlp::Span;

#[derive(Clone, Copy)]
enum Request {
    ReadAloud { as_written: bool },
    WriteAsWritten,
    Copy { as_written: bool },
    ReadingQuestion,
}

#[derive(Clone, Copy)]
enum WritingScript {
    Japanese,
    English,
    Romaji,
}

fn after_prefix<'a>(text: &'a [char], prefix: &str) -> Option<&'a [char]> {
    strip_prefix(skip_space(text), prefix).map(skip_space)
}

fn read_aloud(after_object: &[char]) -> Option<(bool, &[char])> {
    let (as_written, manner) =
        after_prefix(after_object, "そのまま").map_or((false, after_object), |text| (true, text));
    let after_voice = after_prefix(manner, "声に出して")?;
    if let Some(tail) = after_prefix(after_voice, "そのまま") {
        return (!as_written).then_some((true, tail));
    }
    Some((as_written, after_voice))
}

/// Render the completed action after a separately analyzed verbatim quote.
pub(crate) fn counted_reading_tail(after: &[char]) -> Option<&'static str> {
    let (as_written, verb) = read_aloud(counted_quote_action(after)?)?;
    let tail = ["読みました", "読んだ", "読み上げました", "読み上げた"]
        .iter()
        .find_map(|form| after_prefix(verb, form))?;
    match (trim_space_end(tail), as_written) {
        (['。'], false) => Some("是逐字念出來的。"),
        (['。'], true) => Some("是照原樣逐字念出來的。"),
        ([], false) => Some("是逐字念出來的"),
        ([], true) => Some("是照原樣逐字念出來的"),
        _ => None,
    }
}

fn counted_quote_action(after: &[char]) -> Option<&[char]> {
    let amount = after_clause_comma(after_prefix(after, "と")?);
    single_character_step(amount)
}

fn single_character_step(amount: &[char]) -> Option<&[char]> {
    let (&('一' | '1' | '１'), unit) = amount.split_first()? else {
        return None;
    };
    after_character_unit(unit)?;
    after_character_step(amount).map(after_clause_comma)
}

pub(crate) fn counted_copy_tail(after: &[char]) -> Option<&'static str> {
    let verb = counted_quote_action(after)?;
    let tail = after_prefix(verb, "書き写しました").or_else(|| after_prefix(verb, "書き写した"))?;
    match trim_space_end(tail) {
        ['。'] => Some("是逐字抄上去的。"),
        [] => Some("是逐字抄上去的"),
        _ => None,
    }
}

/// Recognize an explicit surface used as the destination of a copying act.
pub(crate) fn copy_destination(chars: &[char], span: Span) -> Option<(Span, &'static str)> {
    let source = &chars[span.start_char..span.end_char];
    let noun = source
        .strip_suffix(&['に', 'は'])
        .or_else(|| source.strip_suffix(&['に']))?;
    let label = match noun {
        ['値', '札'] => "標價牌",
        ['案', '内', '板'] => "告示牌",
        ['紙'] => "紙",
        ['用', '紙'] => "用紙",
        ['黒', '板'] => "黑板",
        _ => return None,
    };
    Some((
        Span {
            start_char: span.start_char,
            end_char: span.start_char + noun.len(),
        },
        label,
    ))
}

fn reading_question(after: &[char]) -> Option<&[char]> {
    let question = after_prefix(after, "は").or_else(|| after_prefix(after, "って"))?;
    let reading = ["何と", "なんと", "何て", "なんて"]
        .iter()
        .find_map(|marker| after_prefix(question, marker))?;
    after_prefix(reading, "読みますか")
}

fn parse(after: &[char]) -> Option<(Request, &[char])> {
    if let Some(tail) = reading_question(after) {
        return Some((Request::ReadingQuestion, tail));
    }
    let object = after_clause_comma(after_prefix(after, "を")?);
    if let Some((as_written, verb)) = read_aloud(object) {
        return after_prefix(verb, "読んでください")
            .map(|tail| (Request::ReadAloud { as_written }, tail));
    }
    let (as_written, verb) =
        after_prefix(object, "そのまま").map_or((false, object), |tail| (true, tail));
    if let Some(tail) = after_prefix(verb, "書き写してください") {
        return Some((Request::Copy { as_written }, tail));
    }
    if as_written {
        return after_prefix(verb, "書いてください").map(|tail| (Request::WriteAsWritten, tail));
    }
    None
}

fn at_boundary(tail: &[char]) -> bool {
    matches!(
        tail.first(),
        None | Some('。' | '！' | '!' | '？' | '?' | '」' | '』' | '\n')
    )
}

pub(super) fn protects(after: &[char]) -> bool {
    if parse(after).is_some_and(|(_, tail)| at_boundary(tail)) {
        return true;
    }
    // Statements explicitly reading the object aloud still preserve the written
    // operand. Their outer clause continues through the ordinary renderer.
    after_prefix(after, "を")
        .and_then(|object| read_aloud(after_clause_comma(object)))
        .is_some_and(|(_, verb)| {
            [
                "読む",
                "読みます",
                "読みました",
                "読んだ",
                "読まない",
                "読みません",
            ]
            .iter()
            .any(|form| after_prefix(verb, form).is_some_and(at_boundary))
        })
}

fn paper_source(before: &[char]) -> Option<&'static str> {
    match before {
        ['こ', 'の', '紙', 'の'] => Some("這張紙"),
        ['そ', 'の', '紙', 'の'] => Some("那張紙"),
        ['あ', 'の', '紙', 'の'] => Some("那張紙"),
        ['紙', 'の'] => Some("紙上"),
        _ => None,
    }
}

fn counted_writing_script(after_quote: &[char]) -> Option<(WritingScript, &str)> {
    let (&('と' | 'を'), rest) = skip_space(after_quote).split_first()? else {
        return None;
    };
    let rest = after_clause_comma(rest);
    let (script, amount) = [
        ("日本語の文字で", WritingScript::Japanese),
        ("英語で", WritingScript::English),
        ("ローマ字で", WritingScript::Romaji),
    ]
    .into_iter()
    .find_map(|(tag, script)| after_prefix(rest, tag).map(|tail| (script, tail)))?;
    let action = single_character_step(amount)?;
    let tail = after_prefix(action, "書いてください")?;
    Some((script, request_punctuation(tail)?))
}

fn request_punctuation(tail: &[char]) -> Option<&'static str> {
    match trim_space_end(tail) {
        [] => Some(""),
        ['。'] => Some("。"),
        ['！' | '!'] => Some("！"),
        ['？' | '?'] => Some("？"),
        _ => None,
    }
}

fn has_only_latin_letters(text: &str) -> bool {
    let mut letters = text.chars().filter(|ch| ch.is_alphabetic()).peekable();
    letters.peek().is_some()
        && letters.all(|ch| {
            matches!(ch, 'A'..='Z' | 'a'..='z' | '\u{00C0}'..='\u{024F}' | '\u{1E00}'..='\u{1EFF}' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
        })
}

/// Render a request for one quoted form in a specified script. The quote
/// classifier still decides which operands use written-form protection.
fn render_counted_writing(chars: &[char], span: Span, locks: &SpanLockTable) -> Option<String> {
    let source = chars.get(span.start_char..span.end_char)?;
    let open = source.iter().position(|ch| matches!(ch, '「' | '『'))?;
    let opener = source[open];
    let closer = if opener == '「' { '」' } else { '』' };
    let quote_content = source.get(open + 1..)?;
    let close = open + 1 + quote_content.iter().position(|ch| *ch == closer)?;
    let operand = &source[open + 1..close];
    if operand.is_empty()
        || operand
            .iter()
            .any(|ch| matches!(ch, '「' | '」' | '『' | '』'))
    {
        return None;
    }
    let (script, punct) = counted_writing_script(&source[close + 1..])?;
    let quote_span = Span {
        start_char: span.start_char + open + 1,
        end_char: span.start_char + close,
    };

    let before = &source[..open];
    let trimmed = skip_space(before);
    let start = span.start_char + before.len() - trimmed.len();
    let destination = trim_space_end(trimmed);
    let (place_span, mut place) = if destination.is_empty() {
        (None, "")
    } else if destination == ['案', '内', 'に'] {
        (
            Some(Span {
                start_char: start,
                end_char: start + 2,
            }),
            "告示",
        )
    } else {
        let (place_span, label) = copy_destination(
            chars,
            Span {
                start_char: start,
                end_char: start + destination.len(),
            },
        )?;
        (Some(place_span), label)
    };
    let mut quote_lock = None;
    for lock in &locks.locks {
        if lock.source_span == quote_span {
            quote_lock = Some(lock);
        } else if Some(lock.source_span) == place_span
            && matches!(
                lock.origin,
                LockOrigin::Glossary {
                    kind: GlossaryKind::Place | GlossaryKind::Object | GlossaryKind::DomainTerm,
                    ..
                }
            )
        {
            place = &lock.placeholder;
        } else {
            return None;
        }
    }
    let location = place_span.map_or_else(String::new, |_| format!("在{place}上"));
    let (script_name, instruction) = match script {
        WritingScript::Japanese => {
            let lock = quote_lock.filter(|lock| lock.origin == LockOrigin::QuotedSource)?;
            return Some(format!(
                "請{location}照日文原字一字一字寫下{opener}{}{closer}{punct}",
                lock.placeholder
            ));
        }
        WritingScript::English => ("英文字母", "譯成英文"),
        WritingScript::Romaji => ("羅馬字", "轉成羅馬字"),
    };
    let source_word: String = operand.iter().collect();
    let quoted = if let Some(lock) = quote_lock {
        if !matches!(lock.origin, LockOrigin::Glossary { .. }) {
            return None;
        }
        if has_only_latin_letters(&lock.replacement) {
            return Some(format!(
                "請{location}用{script_name}逐字寫下{opener}{}{closer}{punct}",
                lock.placeholder
            ));
        }
        if lock.replacement == source_word {
            format!("{opener}{}{closer}", lock.placeholder)
        } else {
            // Keep the input word available for conversion. An ordinary
            // glossary meaning does not replace its spelling or pronunciation.
            format!("{opener}{source_word}{closer}（{}）", lock.placeholder)
        }
    } else {
        format!("{opener}{source_word}{closer}")
    };
    Some(format!(
        "請{location}把{quoted}{instruction}，再逐字寫下{punct}"
    ))
}

pub(crate) fn render(chars: &[char], span: Span, locks: &SpanLockTable) -> Option<String> {
    if let Some(text) = render_counted_writing(chars, span, locks) {
        return Some(text);
    }
    // Leave a more elaborate clause to the general renderer. In particular,
    // never swallow an opaque fragment or an unrelated caller glossary match.
    let [lock] = locks.locks.as_slice() else {
        return None;
    };
    if lock.origin != LockOrigin::QuotedSource {
        return None;
    }
    let open = lock.source_span.start_char.checked_sub(1)?;
    let close = lock.source_span.end_char;
    if open < span.start_char || close >= span.end_char {
        return None;
    }
    let (opener, closer) = (*chars.get(open)?, *chars.get(close)?);
    if !matches!((opener, closer), ('「', '」') | ('『', '』')) {
        return None;
    }

    let before = trim_space_end(skip_space(chars.get(span.start_char..open)?));
    let after = chars.get(close + 1..span.end_char)?;
    let (request, tail) = parse(after)?;
    let punctuation = request_punctuation(tail)?;
    let quote = format!("{opener}{}{closer}", lock.placeholder);
    let text = match request {
        Request::ReadingQuestion if before.is_empty() => return Some(format!("{quote}怎麼讀？")),
        Request::ReadAloud { as_written } if before.is_empty() => {
            let manner = if as_written { "照原樣" } else { "" };
            format!("請{manner}把{quote}念出來")
        }
        Request::WriteAsWritten if before.is_empty() => format!("請照原樣寫下{quote}"),
        Request::Copy { as_written } => {
            let manner = if as_written { "原樣" } else { "" };
            if before.is_empty() {
                format!("請把{quote}{manner}抄寫下來")
            } else {
                let source = paper_source(before)?;
                if source == "紙上" {
                    format!("請把紙上的{quote}{manner}抄寫下來")
                } else {
                    format!("請照{source}，把{quote}{manner}抄寫下來")
                }
            }
        }
        _ => return None,
    };
    Some(text + punctuation)
}
