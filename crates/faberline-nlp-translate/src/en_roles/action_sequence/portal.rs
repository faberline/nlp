//! Preserve the destination and shared object in portal instructions.

use faberline_nlp::{Span, doc::OpaqueKind};

use super::super::{envelope, nominal, part, tokenize_bounded};
use crate::lock::{LockOrigin, SpanLockTable};

fn named_portal(body: &str) -> Option<(String, &str)> {
    let (destination, purpose) = body.split_once(" to ")?;
    let words = tokenize_bounded(destination, 12)?;
    let [visit, article, research, portal] = words.as_slice() else {
        return None;
    };
    if visit.lower != "visit" || research.lower != "research" || portal.lower != "portal" {
        return None;
    }
    let owner = match article.lower.as_str() {
        "our" => "我們的",
        "the" => "",
        _ => return None,
    };
    Some((format!("請造訪{owner}研究入口網站"), purpose))
}

fn locked_portal<'a>(
    body: &'a str,
    sentence: Span,
    locks: &SpanLockTable,
) -> Option<(String, &'a str)> {
    let [lock] = locks.locks.as_slice() else {
        return None;
    };
    if lock.origin != LockOrigin::InlineOpaque(OpaqueKind::Url)
        || !lock.mandatory
        || lock.source_span.end_char > sentence.end_char
    {
        return None;
    }

    // Sentence text is local. URL locks use document character offsets.
    let start = lock
        .source_span
        .start_char
        .checked_sub(sentence.start_char)?;
    let end = lock.source_span.end_char.checked_sub(sentence.start_char)?;
    let body_end = body.chars().count();
    let prefix = part(
        body,
        Span {
            start_char: 0,
            end_char: start,
        },
    )?;
    let url = part(
        body,
        Span {
            start_char: start,
            end_char: end,
        },
    )?;
    let tail = part(
        body,
        Span {
            start_char: end,
            end_char: body_end,
        },
    )?;
    if !(prefix.eq_ignore_ascii_case("go to: ") || prefix.eq_ignore_ascii_case("go to "))
        || url != lock.replacement
    {
        return None;
    }

    let purpose = tail.strip_prefix(" to ")?;
    Some((format!("請前往 {}", lock.placeholder), purpose))
}

fn purpose(body: &str) -> Option<String> {
    let words = tokenize_bounded(body, 24)?;
    let [browse, and, action, object @ ..] = words.as_slice() else {
        return None;
    };
    if browse.lower != "browse"
        || and.lower != "and"
        || envelope(&words).end_char != body.chars().count()
    {
        return None;
    }
    // The complete imperative frame supplies the verb reading of these bare forms.
    let action = match action.lower.as_str() {
        "search" => "搜尋",
        "download" => "下載",
        _ => return None,
    };
    nominal(object)?;
    let object = match object {
        [word] if word.lower == "data" => "資料",
        [modifier, head] if modifier.lower == "legislative" && head.lower == "records" => {
            "立法紀錄"
        }
        _ => return None,
    };
    Some(format!("瀏覽並{action}{object}"))
}

pub(crate) fn translate(source: &str, sentence: Span, locks: &SpanLockTable) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (destination, actions) = if locks.is_empty() {
        named_portal(body)?
    } else {
        locked_portal(body, sentence, locks)?
    };
    Some(format!("{destination}，{}。", purpose(actions)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_portal_purpose_keeps_the_locked_url_and_its_offsets() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/portal_shared_purpose_v1.json"
        ))
        .expect("adopted public portal instructions");
        for case in fixture["cases"].as_array().expect("public cases") {
            let source = case["source_text"].as_str().expect("source");
            let target = case["reference_zh_Hant"].as_str().expect("reference");
            let offset = 23;
            let sentence = Span {
                start_char: offset,
                end_char: offset + source.chars().count(),
            };
            let url = case
                .get("source_spans_unicode_scalar_half_open")
                .map(|spans| &spans["destination"]);
            let locks = if let Some(url) = url {
                let start = url["start"].as_u64().expect("URL start") as usize;
                let end = url["end"].as_u64().expect("URL end") as usize;
                SpanLockTable::build(vec![(
                    0,
                    Span {
                        start_char: offset + start,
                        end_char: offset + end,
                    },
                    url["text"].as_str().expect("URL text").to_owned(),
                    LockOrigin::InlineOpaque(OpaqueKind::Url),
                    true,
                )])
            } else {
                SpanLockTable::new()
            };
            let text = translate(source, sentence, &locks)
                .unwrap_or_else(|| panic!("complete shared purpose: {}", case["id"]));
            let restored = locks.restore(&text);
            assert!(restored.issues.is_empty());
            assert_eq!(restored.text, target);
            if let Some(url) = url {
                assert!(translate(source, sentence, &SpanLockTable::new()).is_none());
                let [hit] = restored.restored.as_slice() else {
                    panic!("exactly one URL lock");
                };
                assert_eq!(hit.source_span, locks.locks[0].source_span);
                assert_eq!(part(&restored.text, hit.target_span), url["text"].as_str());
            }
        }
    }
}
