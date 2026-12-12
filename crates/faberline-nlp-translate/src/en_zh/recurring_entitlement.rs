//! Parse a complete credit-report statement with one report per provider and a
//! recurring period. Keep an entitlement separate from simple availability.

enum Claim {
    StatutoryRight,
    Right,
    Available,
}

impl Claim {
    fn parse(text: &str) -> Option<(Self, &str)> {
        [
            ("the law entitles you to ", Self::StatutoryRight),
            ("you are entitled to get ", Self::Right),
            ("you are entitled to ", Self::Right),
            ("you can get ", Self::Available),
        ]
        .into_iter()
        .find_map(|(prefix, claim)| text.strip_prefix(prefix).map(|rest| (claim, rest)))
    }

    fn prefix(self, period: &str) -> String {
        match self {
            Self::StatutoryRight => format!("法律保障你{period}可從"),
            Self::Right => format!("你有權{period}向"),
            Self::Available => format!("你{period}可向"),
        }
    }
}

enum Recurrence {
    Annual,
    Months(u16),
}

impl Recurrence {
    fn split(text: &str) -> Option<(&str, Option<Self>)> {
        if let Some(rest) = text.strip_suffix(" annually") {
            return Some((rest, Some(Self::Annual)));
        }
        let Some((rest, period)) = text.rsplit_once(" every ") else {
            return Some((text, None));
        };
        let (count, unit) = period.split_once(' ')?;
        let months: u16 = count.parse().ok()?;
        if !count.bytes().all(|byte| byte.is_ascii_digit())
            || !matches!((months, unit), (1, "month") | (2.., "months"))
        {
            return None;
        }
        Some((rest, Some(Self::Months(months))))
    }

    fn render(self) -> String {
        match self {
            Self::Annual => "每年".into(),
            Self::Months(months) => format!("每 {months} 個月"),
        }
    }
}

fn provider_group(source: &str) -> Option<&'static str> {
    match source {
        "the three nationwide credit reporting companies" => Some("三家全國性信用報告公司各"),
        "the big three credit reporting companies" => Some("三大信用報告公司各"),
        "the nationwide credit reporting companies" => Some("各家全國性信用報告公司"),
        "the three nationwide consumer reporting companies" => Some("三家全國性消費者報告公司各"),
        _ => None,
    }
}

fn provider_name(source: &str) -> Option<&'static str> {
    ["Equifax", "TransUnion", "Experian"]
        .into_iter()
        .find(|name| name.eq_ignore_ascii_case(source.trim()))
}

fn provider_names(source: &str) -> Option<[&'static str; 3]> {
    let (first, rest) = source.trim().split_once(',')?;
    let (second, third) = rest.split_once(',')?;
    let (conjunction, third) = third.trim_start().split_once(char::is_whitespace)?;
    if !conjunction.eq_ignore_ascii_case("and") {
        return None;
    }
    let names = [
        provider_name(first)?,
        provider_name(second)?,
        provider_name(third)?,
    ];
    let [first, second, third] = names;
    (first != second && first != third && second != third).then_some(names)
}

pub(crate) fn translate(source: &str) -> Option<String> {
    let body = source.trim().strip_suffix('.')?;
    let (claim_text, named_providers) = match body.split_once('—') {
        Some((claim_text, names)) => (claim_text, Some(provider_names(names)?)),
        None => (body, None),
    };
    let normalized = claim_text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let (claim, terms) = Claim::parse(&normalized)?;
    let (benefit, providers) = terms.split_once(" from each of ")?;
    let (benefit, before_provider_period) = Recurrence::split(benefit)?;
    let (providers, after_provider_period) = Recurrence::split(providers)?;
    let period = match (before_provider_period, after_provider_period) {
        (Some(period), None) | (None, Some(period)) => period,
        _ => return None,
    };
    if !matches!(
        benefit,
        "one free copy of your credit report" | "one free credit report" | "a free credit report"
    ) {
        return None;
    }
    let providers = provider_group(providers)?;
    let prefix = claim.prefix(&period.render());
    let names = named_providers.map_or_else(String::new, |[first, second, third]| {
        format!("，這三家公司是 {first}、{second} 和 {third}")
    });
    Some(format!("{prefix}{providers}免費取得一份信用報告{names}。"))
}
