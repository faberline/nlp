//! English receipt requirements with a written clock, time zone, and date.

use faberline_nlp::{
    Span,
    doc::{Entity, EntityKind},
};

use crate::lock::SpanLockTable;

use super::{
    RoleMode, RoleVoice,
    event_time::{CalendarDate, calendar_date},
    nominal, predicate, tokenize,
};

struct ReceiptDeadline {
    patient: Span,
    clock_hour: u8,
    clock_minute: u8,
    date: CalendarDate,
}

fn analyze(source: &str, sentence: Span, entities: &[Entity]) -> Option<ReceiptDeadline> {
    if !source.is_ascii() || sentence.end_char.checked_sub(sentence.start_char)? != source.len() {
        return None;
    }
    let body = source.strip_suffix('.')?;
    let (clause, tail) = body.split_once(" by ")?;
    let words = tokenize(clause)?;
    let mut predicates = (1..words.len()).filter_map(|index| {
        let patient = nominal(&words[..index])?;
        let verb = predicate(&words, index, patient.agreement, false)?;
        (verb.end == words.len()
            && verb.voice == RoleVoice::Passive
            && verb.mode == RoleMode::Must
            && !verb.negative
            && verb.lemma == "receive")
            .then(|| super::envelope(&words[..index]))
    });
    let patient = predicates.next()?;
    if predicates.next().is_some() {
        return None;
    }

    let clock_start = clause.len() + " by ".len();
    let (clock, date) = tail.split_once(" Eastern Time on ")?;
    if !clock.ends_with(" a.m.") && !clock.ends_with(" p.m.") {
        return None;
    }
    let date_start = clock_start + clock.len() + " Eastern Time on ".len();
    let time_span = Span {
        start_char: sentence.start_char + clock_start,
        end_char: sentence.start_char + clock_start + clock.len(),
    };
    let date_span = Span {
        start_char: sentence.start_char + date_start,
        end_char: sentence.start_char + body.len(),
    };
    let time_value = entity_value(entities, EntityKind::Time, time_span)?;
    let (hour, minute) = time_value.split_once(':')?;
    let clock_hour = hour.parse::<u8>().ok()?;
    let clock_minute = minute.parse::<u8>().ok()?;
    if clock_hour >= 24 || clock_minute >= 60 {
        return None;
    }

    let date_words = tokenize(date)?;
    let calendar = calendar_date(&date_words)?;
    let year = calendar.year?;
    let normalized_date = format!("{year:04}-{:02}-{:02}", calendar.month, calendar.day);
    if entity_value(entities, EntityKind::Date, date_span)? != normalized_date {
        return None;
    }

    Some(ReceiptDeadline {
        patient,
        clock_hour,
        clock_minute,
        date: calendar,
    })
}

fn entity_value(entities: &[Entity], kind: EntityKind, span: Span) -> Option<&str> {
    let mut matches = entities
        .iter()
        .filter(|entity| entity.kind == kind && entity.span == span);
    let item = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    item.value.as_deref()
}

fn wall_clock(hour: u8, minute: u8) -> String {
    let period = match hour {
        0..=5 => "凌晨",
        6..=11 => "上午",
        12 => "中午",
        13..=17 => "下午",
        _ => "晚上",
    };
    let hour = match hour {
        13.. => hour - 12,
        _ => hour,
    };
    if minute == 0 {
        format!("{period} {hour} 點")
    } else {
        format!("{period} {hour} 點 {minute} 分")
    }
}

pub(crate) fn translate(
    source: &str,
    sentence: Span,
    entities: &[Entity],
    locks: &SpanLockTable,
) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    let deadline = analyze(source, sentence, entities)?;
    let patient = match super::part(source, deadline.patient)?
        .to_ascii_lowercase()
        .as_str()
    {
        "comments" => "意見",
        _ => return None,
    };
    let CalendarDate { year, month, day } = deadline.date;
    let year = year?;
    let clock = wall_clock(deadline.clock_hour, deadline.clock_minute);
    Some(format!(
        "{patient}最晚須於美東時間 {year} 年 {month} 月 {day} 日{clock}送達。"
    ))
}

#[cfg(test)]
mod tests {
    use faberline_nlp::doc::{Options, analyze_document_all_layers, model::Backend};

    use super::*;
    use crate::{
        TargetVariant, TranslateOptions, TranslationGlossary, TranslationTrack,
        analyze_and_translate,
    };

    fn adopted() -> serde_json::Value {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/receipt_deadline_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        fixture["cases"][0].clone()
    }

    #[test]
    fn written_zone_and_date_belong_to_the_receipt_requirement() {
        let case = adopted();
        let source = case["source_text"].as_str().unwrap();
        let document = analyze_document_all_layers(source, &Options::default());
        assert_eq!(document.segmentation.sentences.len(), 1);
        let sentence = document.segmentation.sentences[0].span;
        assert_eq!(sentence.start_char, 0);
        assert_eq!(sentence.end_char, source.len());
        let deadline = analyze(source, sentence, &document.entities).unwrap();
        assert_eq!(
            super::super::part(source, deadline.patient),
            Some("Comments")
        );
        assert_eq!((deadline.clock_hour, deadline.clock_minute), (23, 59));
        assert_eq!(
            deadline.date,
            CalendarDate {
                year: Some(2026),
                month: 11,
                day: 16
            }
        );

        let run = |hint| {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap()
        };
        let automatic = run(None);
        let explicit = run(Some(TargetVariant::EnUs));
        assert_eq!(
            serde_json::to_value(&automatic).unwrap(),
            serde_json::to_value(&explicit).unwrap()
        );
        assert_eq!(automatic.track, TranslationTrack::VariantRule);
        assert_eq!(
            automatic.target_text,
            case["reference_zh_Hant"].as_str().unwrap()
        );
    }

    #[test]
    fn clock_dot_respects_the_calendar_and_the_next_sentence() {
        let case = adopted();
        let source = case["source_text"].as_str().unwrap();
        let invalid = source.replace("November 16", "November 31");
        let line_break = source.replace("p.m. Eastern", "p.m.\nEastern");
        let following = format!("{source} The office will confirm receipt.");
        for modified in [&invalid, &line_break, &following] {
            let parsed = analyze_document_all_layers(modified, &Options::default());
            assert_eq!(parsed.segmentation.sentences.len(), 2, "{modified}");
            let first = parsed.segmentation.sentences[0].span;
            if modified == &following {
                assert_eq!(first.end_char, source.len());
            } else {
                assert_eq!(first.end_char, source.find(" Eastern").unwrap());
            }
        }
    }
}
