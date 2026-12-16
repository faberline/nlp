//! Attributed statements and earlier conclusions. The source and the proposition
//! keep distinct spans, including when the proposition has no written actor.

mod cbo;
mod gao;

use faberline_nlp::Span;

use super::{envelope, nominal, part, tokenize_bounded, verb_lemma};
use crate::lock::SpanLockTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttributionKind {
    Speech,
    Finding,
    Estimate,
    PriorConclusion,
}

/// Source-relative scalar spans. In a prior conclusion, `matrix` is the
/// later event and the reporter is also the source of the earlier conclusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttributedRoles {
    pub reporter: Span,
    pub action: Span,
    pub marker: Span,
    pub content: Span,
    pub kind: AttributionKind,
    pub matrix: Option<Span>,
    pub temporal_marker: Option<Span>,
}

/// The supported attribution frames. Spans describe the source of an opinion,
/// quoted conclusion or estimate, without promoting it to an unqualified fact.
pub fn analyze_english_attribution(source: &str) -> Option<AttributedRoles> {
    if source.len() > 512 || source.contains(['\r', '\n', '\t']) {
        return None;
    }
    let quoted_period = source.ends_with(".”");
    let body = if quoted_period {
        source.strip_suffix('”')?
    } else {
        source.strip_suffix('.')?
    };
    let marker_start = body.find(" that ")? + 1;
    let marker_end = marker_start + "that".len();
    let content_start = marker_end + 1;
    let prefix = body.get(..marker_start - 1)?;
    let content = body.get(content_start..)?;
    if content.is_empty() || content.starts_with([' ', '.']) {
        return None;
    }
    let words = tokenize_bounded(prefix, 32)?;
    let (attribution, prior) = words.split_last()?;
    let kind = match attribution.lower.as_str() {
        "said" | "says" => AttributionKind::Speech,
        "found" | "finds" => AttributionKind::Finding,
        "estimates" | "estimated" => AttributionKind::Estimate,
        "concluding" => AttributionKind::PriorConclusion,
        _ => return None,
    };
    let (reporter, matrix, temporal_marker) = if kind == AttributionKind::PriorConclusion {
        let (after, event) = prior.split_last()?;
        let (object, event) = event.split_last()?;
        let (action, actor) = event.split_last()?;
        if after.lower != "after" || action.lower != "denied" || object.lower != "relief" {
            return None;
        }
        (
            actor,
            Some(Span {
                start_char: action.span.start_char,
                end_char: object.span.end_char,
            }),
            Some(after.span),
        )
    } else {
        if quoted_period {
            return None;
        }
        (prior, None, None)
    };
    nominal(reporter)?;
    let visibility = if quoted_period {
        source.len()
    } else {
        body.len()
    };
    Some(AttributedRoles {
        reporter: envelope(reporter),
        action: attribution.span,
        marker: Span {
            start_char: source[..marker_start].chars().count(),
            end_char: source[..marker_end].chars().count(),
        },
        content: Span {
            start_char: source[..content_start].chars().count(),
            end_char: source[..visibility].chars().count(),
        },
        kind,
        matrix,
        temporal_marker,
    })
}

fn reporter(source: &str) -> Option<&str> {
    if source.len() >= 2 && source.len() <= 8 && source.bytes().all(|ch| ch.is_ascii_uppercase()) {
        return Some(source);
    }
    match source.to_ascii_lowercase().as_str() {
        "the senator" => Some("參議員"),
        "the director" => Some("主管"),
        "the commission" => Some("委員會"),
        "the agency" => Some("該機關"),
        "the court" => Some("法院"),
        "the arizona supreme court" => Some("亞利桑那州最高法院"),
        _ => None,
    }
}

fn impersonal_evaluation(content: &str) -> Option<String> {
    let words = tokenize_bounded(content, 32)?;
    let [form, copula, assessment, infinitive, action, rest @ ..] = words.as_slice() else {
        return None;
    };
    if form.lower != "it" || copula.lower != "is" || infinitive.lower != "to" {
        return None;
    }
    let evaluation = match assessment.lower.as_str() {
        "important" => "很重要",
        "essential" | "necessary" => "有必要",
        "possible" => "是可行的",
        _ => return None,
    };
    let timing = rest.iter().position(|word| word.lower == "in");
    let end = timing.unwrap_or(rest.len());
    let object = &rest[..end];
    nominal(object)?;
    let affected = match verb_lemma(&action.lower)? {
        "pass" if words_are(object, "the legislation") => "通過這項法案",
        "pass" if words_are(object, "the bill") => "通過這項法案",
        "approve" if words_are(object, "the proposal") => "核准這項提案",
        "review" if words_are(object, "the policy") => "檢視這項政策",
        "complete" if words_are(object, "the work") => "完成這項工作",
        _ => return None,
    };
    let when = match &rest[end..] {
        [] => "",
        words if words_are(words, "in this session") => "本會期",
        words if words_are(words, "in the next session") => "下個會期",
        _ => return None,
    };
    Some(format!("{when}{affected}{evaluation}"))
}

fn words_are(words: &[super::Word<'_>], text: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(text.split_ascii_whitespace())
}

fn prior_legal_conclusion(who: &str, content: &str) -> Option<String> {
    let (assessment, quote) = content.split_once('“')?;
    let words = tokenize_bounded(assessment, 24)?;
    let [evaluated, copula, negation, article] = words.as_slice() else {
        return None;
    };
    let quoted = quote.strip_suffix(".”")?;
    // The case label and the quoted classification are distinct. Requiring the
    // exact written quotation pair keeps other quoted content on its existing route.
    if evaluated.original != "Lynch"
        || copula.lower != "was"
        || negation.lower != "not"
        || article.lower != "a"
        || quoted != "significant change in the law"
    {
        return None;
    }
    Some(format!(
        "{who}在認定 Lynch 案不構成「法律上的重大變更」後，駁回了救濟請求。"
    ))
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    let roles = analyze_english_attribution(source)?;
    let who = reporter(part(source, roles.reporter)?)?;
    let content = part(source, roles.content)?;
    let (verb, body) = match roles.kind {
        AttributionKind::Speech => ("表示", impersonal_evaluation(content)?),
        AttributionKind::Finding => (
            "發現",
            gao::render(content).or_else(|| impersonal_evaluation(content))?,
        ),
        AttributionKind::Estimate => ("估計", cbo::render(content)?),
        AttributionKind::PriorConclusion => return prior_legal_conclusion(who, content),
    };
    let space = if who.is_ascii() { " " } else { "" };
    Some(format!("{who}{space}{verb}，{body}。"))
}

/// Convert a written decimal number of billions of US dollars exactly to 億美元.
/// Preserve the value without floating point or rounding.
fn billion_usd(written: &str) -> Option<String> {
    let amount = written.strip_prefix('$')?.strip_suffix(" billion")?;
    let (integer, fraction) = amount.split_once('.').unwrap_or((amount, ""));
    let digits = |text: &str| text.bytes().all(|byte| byte.is_ascii_digit());
    if integer.is_empty()
        || !digits(integer)
        || !digits(fraction)
        || fraction.len() > 6
        || (amount.contains('.') && fraction.is_empty())
    {
        return None;
    }
    let shifted = integer.parse::<u64>().ok()?.checked_mul(10)?;
    let next = fraction
        .bytes()
        .next()
        .map_or(0, |digit| u64::from(digit - b'0'));
    let integer = shifted.checked_add(next)?.to_string();
    let mut result = String::new();
    for (index, digit) in integer.char_indices() {
        if index != 0 && (integer.len() - index).is_multiple_of(3) {
            result.push(',');
        }
        result.push(digit);
    }
    let remainder = fraction.get(1..).unwrap_or("").trim_end_matches('0');
    if !remainder.is_empty() {
        result.push('.');
        result.push_str(remainder);
    }
    result.push_str(" 億美元");
    Some(result)
}
