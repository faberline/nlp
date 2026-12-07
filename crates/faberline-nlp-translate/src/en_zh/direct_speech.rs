//! Direct reported speech with a complete quote and a written speaker.

use faberline_nlp::Span;
use faberline_nlp::doc::{Token, Upos};

pub(crate) fn translate_direct_speech(
    source: &str,
    span: Span,
    tokens: &[&Token],
) -> Option<String> {
    let open = source.chars().next()?;
    let close = match open {
        '“' => '”',
        '"' => '"',
        _ => return None,
    };
    let (quote, attribution) = source.strip_prefix(open)?.split_once(close)?;
    let quote = quote.strip_suffix(',')?;
    let speaker = attribution.strip_prefix(" said ")?.strip_suffix('.')?;
    let speaker_start = span.end_char.checked_sub(speaker.chars().count() + 1)?;
    let speaker = translate_speaker(speaker, speaker_start, tokens)?;
    let quote = translate_statement(quote)?;
    // Leave the paired source marks for the existing quote-localization pass.
    Some(format!("{open}{quote}。{close}{speaker} 說。"))
}

pub(super) fn translate_speaker(
    source: &str,
    source_start: usize,
    tokens: &[&Token],
) -> Option<String> {
    // The sentence parser removes one final full stop.
    let (source, degree) = match source.strip_suffix(", Ph.D") {
        Some(name) => (name, " 博士"),
        None => (source, ""),
    };
    if let Some(name) = source.strip_suffix(", acting director of the USGS") {
        return (name.contains(' ') && person_name(name))
            .then(|| format!("美國地質調查局代理局長 {name}{degree}"));
    }
    for (title, translated_title) in [
        ("Deputy Archivist ", "副檔案管理官"),
        ("Superintendent ", "園區主管"),
        ("NASA Administrator ", "NASA 局長"),
        ("NOAA Administrator ", "NOAA 局長"),
    ] {
        if let Some(name) = source.strip_prefix(title) {
            return (name.contains(' ') && person_name(name))
                .then(|| format!("{translated_title} {name}{degree}"));
        }
    }
    // A bare surname needs the analyzer's proper-noun evidence on its
    // entire span. Capitalization alone also fits words such as "Someone".
    let name_span = Span {
        start_char: source_start,
        end_char: source_start + source.chars().count(),
    };
    let proper_noun = tokens
        .iter()
        .any(|token| token.span == name_span && token.upos == Some(Upos::Propn));
    (proper_noun && person_name(source) && !source.contains(' '))
        .then(|| format!("{source}{degree}"))
}

fn person_name(source: &str) -> bool {
    let mut count = 0;
    for word in source.split(' ') {
        let mut characters = word.chars();
        if !characters.next().is_some_and(char::is_uppercase)
            || !word.chars().any(char::is_lowercase)
            || !word.chars().next_back().is_some_and(char::is_alphabetic)
            || !characters
                .all(|character| character.is_alphabetic() || matches!(character, '-' | '\'' | '’'))
        {
            return false;
        }
        count += 1;
    }
    (1..=4).contains(&count)
}

fn translate_statement(source: &str) -> Option<String> {
    institutional_appreciation(source)
        .or_else(|| honor_to_serve(source))
        .or_else(|| assessment_focus(source))
        .or_else(|| launch_and_mission(source))
        .or_else(|| welcome_back(source))
        .or_else(|| praise(source))
}

fn institutional_appreciation(source: &str) -> Option<String> {
    let (institution, reason) = source.split_once(" is extremely fortunate that ")?;
    let institution = match institution {
        "The National Archives" => "國家檔案暨文件署",
        _ => return None,
    };
    let name = reason
        .strip_prefix("Dr. ")?
        .strip_suffix(" has joined us to lead the agency")?;
    if !person_name(name) {
        return None;
    }
    Some(format!(
        "{name} 博士加入我們並領導本署，{institution}實在很幸運"
    ))
}

fn honor_to_serve(source: &str) -> Option<String> {
    let action = source.strip_prefix("It is an honor to ")?;
    let sites = action
        .strip_prefix("return to the ")?
        .strip_suffix(" sites to serve the community")?;
    let (first, second) = sites.split_once(" and ")?;
    let first = park_site(first)?;
    let second = park_site(second)?;
    Some(format!(
        "我很榮幸能回到{first}與{second}的園區，為當地社群服務"
    ))
}

fn park_site(source: &str) -> Option<&'static str> {
    match source {
        "Selma" => Some("塞爾瑪"),
        "Tuskegee" => Some("塔斯基吉"),
        _ => None,
    }
}

fn assessment_focus(source: &str) -> Option<String> {
    let (resource, focus) = source
        .strip_prefix("USGS assessments of ")?
        .split_once(" are about ")?;
    let resource = match resource {
        "energy resources" => "能源資源",
        _ => return None,
    };
    let focus = match focus {
        "the future" => "未來",
        _ => return None,
    };
    Some(format!("美國地質調查局對{resource}的評估著眼於{focus}"))
}

fn launch_and_mission(source: &str) -> Option<String> {
    let (launch, declaration) = source
        .strip_prefix("With the launch of ")?
        .split_once(", ")?;
    let spacecraft = match launch {
        "Perseverance" => "毅力號",
        _ => return None,
    };
    let mission = declaration.strip_prefix("we begin ")?;
    let (count, mission) = match mission.strip_prefix("another ") {
        Some(mission) => ("另一項", mission),
        None => ("一項", mission.strip_prefix("a ")?),
    };
    let (significance, mission) = match mission.strip_prefix("historic ") {
        Some(mission) => ("具有歷史意義的", mission),
        None => ("", mission),
    };
    if mission != "mission of exploration" {
        return None;
    }
    Some(format!(
        "隨著{spacecraft}升空，我們展開了{count}{significance}探索任務"
    ))
}

fn welcome_back(source: &str) -> Option<String> {
    let action = source
        .strip_prefix("I’m excited to welcome ")
        .or_else(|| source.strip_prefix("I'm excited to welcome "))?;
    let (name, destination) = action.split_once(" back to ")?;
    if !person_name(name) {
        return None;
    }
    let (organization, role) = match destination.strip_suffix(" in this important capacity") {
        Some(organization) => (organization, "，擔任這個重要職務"),
        None => (destination, ""),
    };
    if organization != "NOAA" {
        return None;
    }
    Some(format!("我很高興歡迎 {name} 回到 {organization}{role}"))
}

fn praise(source: &str) -> Option<String> {
    let subject = source
        .strip_prefix("I can’t say enough good things about ")
        .or_else(|| source.strip_prefix("I can't say enough good things about "))?;
    if subject != "this program" {
        return None;
    }
    Some("我對這個計畫有說不完的好話".to_owned())
}

#[cfg(test)]
mod tests {
    use super::{Span, translate_direct_speech};

    #[test]
    fn direct_speech_requires_the_full_quote_and_attribution() {
        let translate = |source: &str| {
            translate_direct_speech(
                source,
                Span {
                    start_char: 0,
                    end_char: source.chars().count(),
                },
                &[],
            )
        };
        let source = r#""I'm excited to welcome Jordan back to NOAA," said NOAA Administrator Avery Morgan."#;
        assert_eq!(
            translate(source).as_deref(),
            Some(r#""我很高興歡迎 Jordan 回到 NOAA。"NOAA 局長 Avery Morgan 說。"#)
        );
        for source in [
            "“I can’t say enough good things about this program.”",
            "“I can’t say good things about this program,” said Avery Morgan.",
            "“I can’t say enough good things about this program,” said Avery Morgan and left.",
            "“I can’t say enough good things about this program,” said someone.",
            "“I can’t say enough good things about this program,\" said Avery Morgan.",
        ] {
            assert_eq!(translate(source), None, "{source}");
        }
    }
}
