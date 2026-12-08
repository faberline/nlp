//! Translate dates and quantities after proving what they describe.

use crate::opaque::to_zh_numeral;

use super::super::tokenize_bounded;
use super::{CalendarDate, calendar_date, relative_bound::number_value, words_are};

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    if body.len() > 512 || body.contains(['\r', '\n', '\t']) {
        return None;
    }
    statute_year(body)
        .or_else(|| reported_count(body))
        .or_else(|| launch(body))
        .or_else(|| acreage(body))
        .or_else(|| survey_dates(body))
}

fn statute_year(body: &str) -> Option<String> {
    let (subject, manner) = body.split_once(": ")?;
    let relative = subject
        .strip_prefix("FACA, which Congress passed in ")?
        .strip_suffix(", mandates how advisory committees operate")?;
    let year = year(relative)?;
    let qualities =
        manner.strip_suffix(", two qualities central to the work of the National Archives")?;
    let (first, second) = qualities.split_once(" and ")?;
    let first = committee_manner(first)?;
    let second = committee_manner(second)?;
    (first != second).then(|| {
        format!(
            "國會於 {year} 年通過的 FACA 規定，諮詢委員會必須{first}、{second}地運作。這兩項特質是國家檔案館工作的核心。"
        )
    })
}

fn committee_manner(manner: &str) -> Option<&'static str> {
    match manner {
        "transparently" => Some("透明"),
        "openly" => Some("公開"),
        _ => None,
    }
}

fn year(text: &str) -> Option<u16> {
    if text.len() != 4 || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let year = text.parse::<u16>().ok()?;
    (year > 0).then_some(year)
}

fn reported_count(body: &str) -> Option<String> {
    let (speaker, report) = body.split_once(" noted there ")?;
    let speaker = match speaker {
        "She" => "她",
        "He" => "他",
        _ => return None,
    };
    let count_clause =
        report.strip_suffix(", and that advisory committees have a long history in the U.S")?;
    let words = tokenize_bounded(count_clause, 12)?;
    let [existence, amount, other, kind, noun, _, _] = words.as_slice() else {
        return None;
    };
    if other.lower != "other" || kind.lower != "advisory" || !words_are(&words[5..], "at nara") {
        return None;
    }
    let count = number_value(amount)?;
    match (existence.lower.as_str(), count, noun.lower.as_str()) {
        ("was", 1, "committee") | ("were", 2.., "committees") => {}
        _ => return None,
    }
    let count = match count {
        2 => "兩".to_owned(),
        1..=20 => to_zh_numeral(count as u32),
        _ => format!(" {count} "),
    };
    Some(format!(
        "{speaker}指出，NARA 另有{count}個諮詢委員會，而且這類委員會在美國已有悠久歷史。"
    ))
}

fn launch(body: &str) -> Option<String> {
    let (date_text, event) = body.strip_prefix("On ")?.split_once(", ")?;
    // The comma between the day and year is part of the calendar date.
    let (year_text, event) = event.split_once(", ")?;
    let date = day_with_year(&format!("{date_text}, {year_text}"))?;
    let (craft, transport) = event.split_once(" launched on ")?;
    let (rocket, site) = transport.split_once(" from ")?;
    let craft = match craft {
        "Intuitive Machines’ Nova-C lander" | "Intuitive Machines' Nova-C lander" => {
            "Intuitive Machines 的 Nova-C 著陸器"
        }
        _ => return None,
    };
    let rocket = match rocket {
        "a SpaceX Falcon 9 rocket" => "SpaceX 的 Falcon 9 火箭",
        _ => return None,
    };
    let site = match site {
        "NASA’s Kennedy Space Center in Florida" | "NASA's Kennedy Space Center in Florida" => {
            "佛羅里達州 NASA 甘迺迪太空中心"
        }
        _ => return None,
    };
    Some(format!("{date}，{craft}搭乘 {rocket}，從{site}發射。"))
}

fn day_with_year(text: &str) -> Option<String> {
    let words = tokenize_bounded(text, 4)?;
    let CalendarDate {
        month,
        day,
        year: Some(year),
    } = calendar_date(&words)?
    else {
        return None;
    };
    Some(format!("{year} 年 {month} 月 {day} 日"))
}

fn acreage(body: &str) -> Option<String> {
    let (left, land) = body.split_once(" of ")?;
    let (prefix, unit) = left.rsplit_once(' ')?;
    let (frame, amount) = prefix.rsplit_once(' ')?;
    let amount = acreage_amount(amount, unit)?;
    match (frame, land) {
        ("The national monument includes", "federal land managed by the National Park Service") => {
            Some(format!(
                "這座國家紀念區包含 {amount} 英畝由國家公園管理局管理的聯邦土地。"
            ))
        }
        (
            "A temporary construction easement on approximately",
            "BLM-managed land for equipment staging and construction storage is also approved",
        ) => Some(format!(
            "另已核准一項臨時施工地役權，涵蓋約 {amount} 英畝由美國土地管理局管理的土地，供設備集結和存放施工物資。"
        )),
        _ => None,
    }
}

fn acreage_amount<'a>(amount: &'a str, unit: &str) -> Option<&'a str> {
    fn digits(text: &str) -> bool {
        !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
    }

    let (whole, fraction) = match amount.split_once('.') {
        Some((whole, fraction)) if digits(fraction) => (whole, fraction),
        Some(_) => return None,
        None => (amount, ""),
    };
    if !digits(whole) {
        return None;
    }
    let is_one = whole.trim_start_matches('0') == "1" && fraction.bytes().all(|byte| byte == b'0');
    (unit == "acres" || (unit == "acre" && is_one)).then_some(amount)
}

fn survey_dates(body: &str) -> Option<String> {
    let lake = body.strip_prefix("Bethany New City Lake near Bethany, Mo. (lake ")?;
    let (lake_num, citation) = lake.split_once("; fig. ")?;
    let (fig_num, citation) = citation.split_once("; table ")?;
    let (table_num, survey) = citation.split_once("), originally was surveyed on ")?;
    let (original, repeat) = survey.split_once(
        "; however, substantial positional errors were observed during postprocessing, so that lake was resurveyed on ",
    )?;
    let citations = [lake_num, fig_num, table_num];
    if !citations
        .iter()
        .all(|n| !n.is_empty() && n.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return None;
    }
    let original = day_with_year(original)?;
    let repeat = day_with_year(repeat)?;
    Some(format!(
        "密蘇里州貝瑟尼附近的貝瑟尼新城湖（{lake_num} 號湖；圖 {fig_num}；表 {table_num}）的首次測量於 {original}進行。後續處理時發現重大定位誤差，因此於 {repeat}重新測量該湖。"
    ))
}
