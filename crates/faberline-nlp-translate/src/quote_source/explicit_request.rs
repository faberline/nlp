use super::{
    after_character_step, after_character_unit, after_clause_comma, skip_space, strip_prefix,
    trim_space_end,
};
use crate::lock::{LockOrigin, LockedSpan, SpanLockTable};
use crate::schema::{ClauseAlignment, GlossaryKind};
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

/// Recognize an explicit surface marked by に or には.
pub(crate) fn copy_destination(chars: &[char], span: Span) -> Option<(Span, &'static str)> {
    let raw = &chars[span.start_char..span.end_char];
    let source = skip_space(raw);
    let start_char = span.start_char + raw.len() - source.len();
    let source = trim_space_end(source);
    let noun = source
        .strip_suffix(&['に', 'は'])
        .or_else(|| source.strip_suffix(&['に']))?;
    let label = match noun {
        ['値', '札'] => "標價牌",
        ['案', '内', '板'] => "告示牌",
        ['紙'] => "紙",
        ['用', '紙'] => "用紙",
        ['黒', '板'] => "黑板",
        ['ド', 'ア'] | ['扉'] => "門",
        ['窓'] => "窗戶",
        ['窓', 'ガ', 'ラ', 'ス'] => "窗玻璃",
        ['ガ', 'ラ', 'ス'] => "玻璃",
        _ => return None,
    };
    Some((
        Span {
            start_char,
            end_char: start_char + noun.len(),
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

fn counted_writing_script(after_quote: &[char]) -> Option<(WritingScript, &str, bool)> {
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
    if let Some(tail) = after_prefix(action, "書いてください") {
        return Some((script, request_punctuation(tail)?, true));
    }
    // A completed Japanese inscription is literal too. Requests for another
    // script still use the caller's terms in the request renderer.
    matches!(script, WritingScript::Japanese).then_some(())?;
    Some((script, completed_writing(action)?, false))
}

fn completed_writing(action: &[char]) -> Option<&'static str> {
    let tail = after_prefix(action, "書きました").or_else(|| after_prefix(action, "書いた"))?;
    request_punctuation(tail)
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

struct WritingQuote<'a> {
    before: &'a [char],
    operand: &'a [char],
    after: &'a [char],
    opener: char,
    closer: char,
}

impl WritingQuote<'_> {
    fn span(&self, source_start: usize) -> Span {
        let start_char = source_start + self.before.len() + 1;
        Span {
            start_char,
            end_char: start_char + self.operand.len(),
        }
    }
}

fn writing_quote(source: &[char]) -> Option<WritingQuote<'_>> {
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
    Some(WritingQuote {
        before: &source[..open],
        operand,
        after: &source[close + 1..],
        opener,
        closer,
    })
}

fn writing_locks(
    locks: &SpanLockTable,
    quote: Span,
    place: Option<Span>,
) -> Option<(Option<&LockedSpan>, Option<&str>)> {
    let mut quote_lock = None;
    let mut location_label = None;
    for lock in &locks.locks {
        if lock.source_span == quote {
            quote_lock = Some(lock);
        } else if Some(lock.source_span) == place
            && matches!(
                lock.origin,
                LockOrigin::Glossary {
                    kind: GlossaryKind::Place | GlossaryKind::Object | GlossaryKind::DomainTerm,
                    ..
                }
            )
        {
            location_label = Some(lock.placeholder.as_str());
        } else {
            return None;
        }
    }
    Some((quote_lock, location_label))
}

fn writing_destination(
    chars: &[char],
    sentence_start: usize,
    before: &[char],
) -> Option<(Option<Span>, &'static str)> {
    let trimmed = skip_space(before);
    let start = sentence_start + before.len() - trimmed.len();
    let destination = trim_space_end(trimmed);
    if destination.is_empty() {
        return Some((None, ""));
    }
    if destination == ['案', '内', 'に'] {
        return Some((
            Some(Span {
                start_char: start,
                end_char: start + 2,
            }),
            "告示",
        ));
    }
    let (place, label) = copy_destination(
        chars,
        Span {
            start_char: start,
            end_char: start + destination.len(),
        },
    )?;
    Some((Some(place), label))
}

fn surface_before(chars: &[char], start: usize, before: &[char]) -> Option<(Span, &'static str)> {
    copy_destination(
        chars,
        Span {
            start_char: start,
            end_char: start + before.len(),
        },
    )
}

fn take_surface<'a>(
    chars: &[char],
    end: usize,
    tail: &'a [char],
) -> Option<((Span, &'static str), &'a [char])> {
    let boundary = tail.iter().position(|ch| *ch == 'に')? + 1;
    let place = surface_before(chars, end - tail.len(), &tail[..boundary])?;
    Some((place, after_clause_comma(&tail[boundary..])))
}

/// A complete counted act involving a written surface and a protected quotation.
enum SurfaceAction {
    Read { description: &'static str },
    Write,
}

fn counted_surface_action(
    chars: &[char],
    span: Span,
    quote: &WritingQuote<'_>,
) -> Option<(Span, &'static str, SurfaceAction, &'static str)> {
    let before = trim_space_end(quote.before);
    if let Some(surface) = before.strip_suffix(&['書', 'か', 'れ', 'た']) {
        let (word, description) = [
            ("という言葉を", "這個詞"),
            ("という語を", "這個詞"),
            ("という文字を", "這些字"),
            ("という文を", "這句話"),
        ]
        .into_iter()
        .find_map(|(prefix, description)| {
            after_prefix(quote.after, prefix).map(|rest| (rest, description))
        })?;
        let action = single_character_step(after_clause_comma(word))?;
        let tail = after_prefix(action, "読みました").or_else(|| after_prefix(action, "読んだ"))?;
        let (place, label) = surface_before(chars, span.start_char, surface)?;
        return Some((
            place,
            label,
            SurfaceAction::Read { description },
            request_punctuation(tail)?,
        ));
    }

    let (&('と' | 'を'), after) = skip_space(quote.after).split_first()? else {
        return None;
    };
    let after = after_clause_comma(after);
    let ((place, label), action) = if before.iter().all(|ch| ch.is_whitespace()) {
        if let Some((place, step)) = take_surface(chars, span.end_char, after) {
            (place, single_character_step(step)?)
        } else {
            take_surface(chars, span.end_char, single_character_step(after)?)?
        }
    } else {
        (
            surface_before(chars, span.start_char, before)?,
            single_character_step(after)?,
        )
    };
    let punctuation = completed_writing(action)?;
    Some((place, label, SurfaceAction::Write, punctuation))
}

fn render_counted_surface(chars: &[char], span: Span, locks: &SpanLockTable) -> Option<String> {
    let quote = writing_quote(chars.get(span.start_char..span.end_char)?)?;
    let (place, label, action, punctuation) = counted_surface_action(chars, span, &quote)?;
    let (literal, place_override) = writing_locks(locks, quote.span(span.start_char), Some(place))?;
    let literal = literal.filter(|lock| lock.origin == LockOrigin::QuotedSource)?;
    let place = place_override.unwrap_or(label);
    let WritingQuote { opener, closer, .. } = quote;
    let quoted = format!("{opener}{}{closer}", literal.placeholder);
    Some(match action {
        SurfaceAction::Read { description } => {
            format!("逐字讀了寫在{place}上的{quoted}{description}{punctuation}")
        }
        SurfaceAction::Write => format!("在{place}上逐字寫下{quoted}{punctuation}"),
    })
}

/// Render one counted writing action in a specified script. The quote
/// classifier still decides which operands use written-form protection.
fn render_counted_writing(chars: &[char], span: Span, locks: &SpanLockTable) -> Option<String> {
    let quote = writing_quote(chars.get(span.start_char..span.end_char)?)?;
    let (script, punct, request) = counted_writing_script(quote.after)?;
    let WritingQuote {
        before,
        operand,
        opener,
        closer,
        ..
    } = quote;

    let (place_span, place) = writing_destination(chars, span.start_char, before)?;
    let (quote_lock, place_override) =
        writing_locks(locks, quote.span(span.start_char), place_span)?;
    let place = place_override.unwrap_or(place);
    let location = place_span.map_or_else(String::new, |_| format!("在{place}上"));
    let (script_name, instruction) = match script {
        WritingScript::Japanese => {
            let lock = quote_lock.filter(|lock| lock.origin == LockOrigin::QuotedSource)?;
            let (prefix, manner) = if request {
                ("請", "照日文原字一字一字")
            } else {
                ("", "用日文字逐字")
            };
            return Some(format!(
                "{prefix}{location}{manner}寫下{opener}{}{closer}{punct}",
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

struct AdjacentEnglish<'a> {
    quote: WritingQuote<'a>,
    location: Span,
    location_name: Span,
    writing_start: usize,
    punctuation: &'static str,
}

fn adjacent_english(quote: WritingQuote<'_>, sentence: Span) -> Option<AdjacentEnglish<'_>> {
    let prefix = skip_space(quote.before);
    let start = sentence.start_char + quote.before.len() - prefix.len();
    let neighbor =
        strip_prefix(prefix, "その隣には").or_else(|| strip_prefix(prefix, "その隣に"))?;
    let location_end = start + prefix.len() - neighbor.len();
    let activity = skip_space(skip_space(neighbor).strip_prefix(&['、'])?);
    let after_meaning = after_prefix(activity, "同じ意味を")?;
    if !after_prefix(after_meaning, "英語で")?.is_empty() {
        return None;
    }
    let punctuation = completed_writing(counted_quote_action(quote.after)?)?;
    let operand: String = quote.operand.iter().collect();
    if !has_only_latin_letters(&operand) {
        return None;
    }
    let writing_start = sentence.start_char + quote.before.len() - activity.len();
    Some(AdjacentEnglish {
        quote,
        location: Span {
            start_char: start,
            end_char: location_end,
        },
        location_name: Span {
            start_char: start,
            end_char: start + "その隣".chars().count(),
        },
        writing_start,
        punctuation,
    })
}

/// Explicit completed inscriptions identify a literal operand even if a
/// caller glossary entry changes how the analyzer sees the writing verb.
pub(super) fn completed_inscription_form(chars: &[char], sentence: Span) -> Option<Span> {
    let quote = writing_quote(chars.get(sentence.start_char..sentence.end_char)?)?;
    if let Some((WritingScript::Japanese, _, false)) = counted_writing_script(quote.after) {
        writing_destination(chars, sentence.start_char, quote.before)?;
        return Some(quote.span(sentence.start_char));
    }
    Some(
        adjacent_english(quote, sentence)?
            .quote
            .span(sentence.start_char),
    )
}

pub(crate) fn render_adjacent_english(
    chars: &[char],
    span: Span,
    locks: &SpanLockTable,
    sentence: usize,
    clauses: &[(usize, Span)],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [(place_clause, place_span), (action_clause, action_span)] = clauses else {
        return None;
    };
    let quote = writing_quote(chars.get(span.start_char..span.end_char)?)?;
    let inscription = adjacent_english(quote, span)?;
    if *place_span != inscription.location
        || action_span.start_char != inscription.writing_start
        || action_span.end_char != span.end_char
    {
        return None;
    }
    let (quote_lock, location) = writing_locks(
        locks,
        inscription.quote.span(span.start_char),
        Some(inscription.location_name),
    )?;
    let lock = quote_lock.filter(|lock| lock.origin == LockOrigin::QuotedSource)?;
    let WritingQuote { opener, closer, .. } = inscription.quote;
    let location = location.unwrap_or("旁邊");
    let text = format!(
        "{location}用英文逐字寫下同義的{opener}{}{closer}{}",
        lock.placeholder, inscription.punctuation
    );
    let middle = location.chars().count();
    let end = text.chars().count();
    let alignments = [
        (place_clause, place_span, 0, middle),
        (action_clause, action_span, middle, end),
    ]
    .into_iter()
    .map(
        |(clause, source_span, start_char, end_char)| ClauseAlignment {
            clause: *clause,
            sentence,
            source_span: *source_span,
            target_span: Span {
                start_char,
                end_char,
            },
        },
    )
    .collect();
    Some((text, alignments))
}

pub(crate) fn render(chars: &[char], span: Span, locks: &SpanLockTable) -> Option<String> {
    if let Some(text) = render_counted_writing(chars, span, locks)
        .or_else(|| render_counted_surface(chars, span, locks))
    {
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
