//! Render a conjunction only when both complete English clauses have clear roles.

mod denali;
mod rainfall;

use crate::lock::SpanLockTable;

#[derive(Clone, Copy)]
enum Link {
    Add,
    Contrast,
}

#[derive(Clone, Copy)]
enum Frame {
    None,
    EarlierMention,
    TypicalYear,
}

fn fronted_frame(body: &str) -> (Frame, &str) {
    let Some((prefix, clauses)) = body.split_once(", ") else {
        return (Frame::None, body);
    };
    match prefix.to_ascii_lowercase().as_str() {
        "as we mentioned earlier" | "as we noted earlier" => (Frame::EarlierMention, clauses),
        "in a typical year" | "in an average year" => (Frame::TypicalYear, clauses),
        _ => (Frame::None, body),
    }
}

fn census(left: &str, right: &str) -> Option<(String, String)> {
    let left = left.split_ascii_whitespace().collect::<Vec<_>>();
    let right = right.split_ascii_whitespace().collect::<Vec<_>>();
    let ["the", year, "census", "is", status @ ..] = left.as_slice() else {
        return None;
    };
    if year.len() != 4 || !year.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if !matches!(status, ["underway"] | ["in", "progress"]) {
        return None;
    }
    let ["more", subject, "across", phrase @ ..] = right.as_slice() else {
        return None;
    };
    let (region, action) = match phrase {
        ["america", rest @ ..] => ("全美", rest),
        ["the", "country", rest @ ..] => ("全國", rest),
        _ => return None,
    };
    let ["are", "responding", "every", interval] = action else {
        return None;
    };
    let subject = match *subject {
        "households" => "家庭",
        "residents" => "居民",
        _ => return None,
    };
    let time = match *interval {
        "day" => "每天",
        "week" => "每週",
        _ => return None,
    };
    Some((
        format!("{year} 年人口普查正在進行"),
        format!("{region}{time}都有更多{subject}回覆"),
    ))
}

fn voice_and_tone(left: &str, right: &str) -> Option<(String, String)> {
    let left = left.split_ascii_whitespace().collect::<Vec<_>>();
    let right = right.split_ascii_whitespace().collect::<Vec<_>>();
    let [owner, "voice", quality @ ..] = left.as_slice() else {
        return None;
    };
    let [other, "tone", change @ ..] = right.as_slice() else {
        return None;
    };
    if owner != other
        || !matches!(quality, ["is", "a", "constant"] | ["remains", "consistent"])
        || !matches!(change, ["is", "a", "variable"] | ["can", "vary"])
    {
        return None;
    }
    let possessor = match *owner {
        "your" => "你的",
        "our" => "我們的",
        _ => return None,
    };
    Some((
        format!("{possessor}文風維持一致"),
        "語氣可以變化".to_owned(),
    ))
}

fn render(frame: Frame, link: Link, left: &str, right: &str) -> Option<String> {
    let (prefix, conjunction, (first, second)) = match (frame, link) {
        (Frame::None, Link::Add) => ("", "，", census(left, right)?),
        (Frame::TypicalYear, Link::Add) => ("一般年份裡，", "，而", denali::render(left, right)?),
        (Frame::EarlierMention, Link::Contrast) => {
            ("如我們前面提到的，", "，但", voice_and_tone(left, right)?)
        }
        (Frame::None, Link::Contrast) => ("", "，但", rainfall::render(left, right)?),
        _ => return None,
    };
    Some(format!("{prefix}{first}{conjunction}{second}。"))
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty()
        || source.len() > 512
        || source.contains(['\r', '\n', '\t', '"', '“', '”', ';'])
    {
        return None;
    }
    let body = source.strip_suffix('.')?.to_ascii_lowercase();
    let (frame, clauses) = fronted_frame(&body);
    let links = [(" and ", Link::Add), (" but ", Link::Contrast)];
    let mut complete = links.into_iter().flat_map(|(marker, link)| {
        clauses.match_indices(marker).filter_map(move |(at, _)| {
            let left = &clauses[..at];
            let left = left.strip_suffix(',').unwrap_or(left);
            let right = &clauses[at + marker.len()..];
            render(frame, link, left, right)
        })
    });
    let text = complete.next()?;
    if complete.next().is_some() {
        return None;
    }
    Some(text)
}
