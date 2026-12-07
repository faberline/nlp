//! Translate ongoing census activities with a complete, recognized subject.
//! The household response clause has its own actor and daily frequency.

enum CensusActivity<'a> {
    Population(&'a str),
    OnlineSelfResponse(&'a str),
    CurrentEconomic,
}

impl<'a> CensusActivity<'a> {
    fn parse(subject: &'a str) -> Option<Self> {
        if subject == "the current economic census" {
            return Some(Self::CurrentEconomic);
        }
        if let Some(title) = subject.strip_prefix("the internet self-response for ") {
            return census_year(title, " census test").map(Self::OnlineSelfResponse);
        }
        census_year(subject, " census").map(Self::Population)
    }

    fn render(&self) -> String {
        match self {
            Self::Population(year) => format!("{year} 年人口普查"),
            Self::OnlineSelfResponse(year) => {
                format!("{year} 年人口普查測試的線上自行填報作業")
            }
            Self::CurrentEconomic => "這次經濟普查".into(),
        }
    }
}

fn census_year<'a>(title: &'a str, ending: &str) -> Option<&'a str> {
    let year = title.strip_prefix("the ")?.strip_suffix(ending)?;
    (year.len() == 4 && year.bytes().all(|byte| byte.is_ascii_digit())).then_some(year)
}

fn daily_responses(continuation: &str) -> Option<&'static str> {
    let response = continuation
        .strip_prefix(" and ")
        .or_else(|| continuation.strip_prefix(", and "))?;
    let households = response.strip_suffix(" are responding every day")?;
    match households {
        "more households across america" => Some("，全美每天都有更多家庭回覆"),
        "households across america" => Some("，全美每天都有家庭回覆"),
        _ => None,
    }
}

pub(crate) fn translate(source: &str) -> Option<String> {
    let normalized = source
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let (body, punctuation) = normalized
        .strip_suffix('.')
        .map_or((normalized.as_str(), ""), |body| (body, "。"));
    let (subject, continuation) = body.split_once(" is underway")?;
    let activity = CensusActivity::parse(subject)?;
    let response = match (&activity, continuation) {
        (_, "") => "",
        (CensusActivity::Population(_), continuation) => daily_responses(continuation)?,
        _ => return None,
    };
    Some(format!(
        "{}正在進行{response}{punctuation}",
        activity.render()
    ))
}
