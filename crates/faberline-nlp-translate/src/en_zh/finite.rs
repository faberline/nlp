//! Complete English finite clauses with lexical evidence for their roles.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use crate::opaque::to_zh_numeral;

#[derive(Clone, Copy)]
struct Noun {
    target: &'static str,
    role: &'static str,
    classifier: &'static str,
    plural: bool,
}

#[derive(Clone, Copy)]
struct Verb {
    forms: [&'static str; 5],
    target: &'static str,
    agent: &'static str,
    patient: &'static str,
}

fn rows(table: &'static str) -> impl Iterator<Item = Vec<&'static str>> {
    table
        .lines()
        .filter(|line| !(line.starts_with('#') || line.is_empty()))
        .map(|line| line.split('\t').collect())
}

static NOUNS: LazyLock<BTreeMap<&'static str, Noun>> = LazyLock::new(|| {
    let mut nouns = BTreeMap::new();
    for row in rows(include_str!("finite/derived-nouns.tsv")) {
        let [source, plural, target, role, classifier, _ili, _en, _zh] = row[..] else {
            panic!("invalid sense-linked English noun row");
        };
        let classifier = if classifier == "-" { "" } else { classifier };
        let noun = Noun {
            target,
            role,
            classifier,
            plural: false,
        };
        nouns.insert(source, noun);
        if plural != "-" {
            nouns.insert(
                plural,
                Noun {
                    plural: true,
                    ..noun
                },
            );
        }
    }
    for row in rows(include_str!("finite/project-nouns.tsv")) {
        let [source, plural, target, role, classifier, _evidence] = row[..] else {
            panic!("invalid project English noun row");
        };
        let noun = Noun {
            target,
            role,
            classifier,
            plural: false,
        };
        nouns.insert(source, noun);
        if plural != "-" {
            nouns.insert(
                plural,
                Noun {
                    plural: true,
                    ..noun
                },
            );
        }
    }
    nouns
});

static VERBS: LazyLock<Vec<Verb>> = LazyLock::new(|| {
    rows(include_str!("finite/project-verbs.tsv"))
        .map(|row| {
            let [
                base,
                third,
                past,
                participle,
                gerund,
                target,
                agent,
                patient,
                _evidence,
            ] = row[..]
            else {
                panic!("invalid project English verb row");
            };
            Verb {
                forms: [base, third, past, participle, gerund],
                target,
                agent,
                patient,
            }
        })
        .collect()
});

struct Phrase {
    text: String,
    role: &'static str,
    plural: bool,
}

impl Phrase {
    fn fits(&self, roles: &str) -> bool {
        roles.split(',').any(|role| role == self.role)
    }
}

fn number(word: &str) -> Option<u32> {
    let value = match word {
        "one" => 1,
        "two" => 2,
        "three" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "eight" => 8,
        "nine" => 9,
        "ten" => 10,
        _ => word.parse().ok()?,
    };
    (1..1000).contains(&value).then_some(value)
}

fn quantified(count: u32, classifier: &str) -> String {
    let count = if count == 2 && !classifier.is_empty() {
        "兩".to_owned()
    } else {
        to_zh_numeral(count)
    };
    format!("{count}{classifier}")
}

fn bare_noun(words: &[&str]) -> Option<Phrase> {
    let (determiner, rest) = match words {
        ["all", "the", rest @ ..] => ("all", rest),
        [
            head @ ("the" | "a" | "an" | "this" | "these" | "all" | "several"),
            rest @ ..,
        ] => (*head, rest),
        [head, rest @ ..] if number(head).is_some() => (*head, rest),
        _ => ("", words),
    };
    let direct = NOUNS.get(rest.join(" ").as_str());
    let (modifier, noun) = if let Some(noun) = direct {
        ("", noun)
    } else {
        let [modifier, rest @ ..] = rest else {
            return None;
        };
        let noun = NOUNS.get(rest.join(" ").as_str())?;
        let translated = match (*modifier, noun.role) {
            ("different", "marker") => "不同",
            ("standard", "convention") => "標準",
            ("largest", "org") => "規模最大的",
            ("centralized", "org") => "集中運作的",
            ("permanent", "org") => "常設",
            ("first", "event") => "第一次",
            ("mobile", "artifact") => "行動",
            ("current", "record") => "最新",
            _ => return None,
        };
        (translated, noun)
    };
    let prefix = match (determiner, noun.plural) {
        ("" | "the", _) => String::new(),
        ("a" | "an", false) if !noun.classifier.is_empty() => format!("一{}", noun.classifier),
        ("this", false) if !noun.classifier.is_empty() => format!("這{}", noun.classifier),
        ("these", true) => "這些".to_owned(),
        ("all", _) => "所有".to_owned(),
        ("several", true) if !noun.classifier.is_empty() => format!("幾{}", noun.classifier),
        (written, plural) => {
            let count = number(written)?;
            if plural != (count != 1) || noun.classifier.is_empty() {
                return None;
            }
            quantified(count, noun.classifier)
        }
    };
    Some(Phrase {
        text: format!("{prefix}{modifier}{}", noun.target),
        role: noun.role,
        plural: noun.plural,
    })
}

fn split_phrase<'a, 'b>(
    words: &'a [&'b str],
    separator: &[&str],
) -> Option<(&'a [&'b str], &'a [&'b str])> {
    let index = words
        .windows(separator.len())
        .position(|part| part == separator)?;
    Some((&words[..index], &words[index + separator.len()..]))
}

fn list(words: &[&str]) -> Option<Phrase> {
    let (prefix, words) = match words {
        ["a", "variety", "of", rest @ ..] => ("各種", rest),
        ["all", rest @ ..] => ("所有", rest),
        ["current", rest @ ..] => ("最新", rest),
        _ => ("", words),
    };
    let (before, last) = split_phrase(words, &["and"])?;
    let has_comma = before.last() == Some(&",");
    let before = before.strip_suffix(&[","]).unwrap_or(before);
    let mut parts = before
        .split(|word| *word == ",")
        .map(bare_noun)
        .collect::<Option<Vec<_>>>()?;
    let last = bare_noun(last)?;
    let weather_list =
        last.role == "notice" && words.contains(&"warnings") && words.contains(&"advisories");
    if parts
        .iter()
        .any(|part| part.role != last.role && !(weather_list && part.role == "weather_watch"))
    {
        return None;
    }
    if has_comma && parts.len() == 1 {
        return None;
    }
    let tail = last.text;
    let text = parts
        .drain(..)
        .map(|part| part.text)
        .collect::<Vec<_>>()
        .join("、");
    Some(Phrase {
        text: format!("{prefix}{text}和{tail}"),
        role: last.role,
        plural: true,
    })
}

fn nominal(words: &[&str]) -> Option<Phrase> {
    bare_noun(words)
        .or_else(|| list(words))
        .or_else(|| topical_record(words))
        .or_else(|| recorded_interval(words))
        .or_else(|| dependent_noun(words))
}

fn topical_record(words: &[&str]) -> Option<Phrase> {
    let (head, written_topic) = split_phrase(words, &["about"])?;
    let head = bare_noun(head).or_else(|| list(head))?;
    if head.role != "record" {
        return None;
    }
    let [owner, topic @ ..] = written_topic else {
        return None;
    };
    let owner = bare_noun(&[owner.strip_suffix("'s")?])?;
    let (first, second) = split_phrase(topic, &["and"])?;
    let first = bare_noun(first)?;
    let second = bare_noun(second)?;
    if owner.role != "place" || !first.fits("persons,topic") || !second.fits("persons,topic") {
        return None;
    }
    Some(Phrase {
        text: format!(
            "有關{}{}與{}的{}",
            owner.text, first.text, second.text, head.text
        ),
        ..head
    })
}

fn recorded_interval(words: &[&str]) -> Option<Phrase> {
    let (head, rest) = split_phrase(words, &["of", "images", "taken", "every"])?;
    let head = bare_noun(head.strip_prefix(&["a"]).unwrap_or(head))?;
    if head.role != "sequence" {
        return None;
    }
    let (rate, rest) = split_phrase(rest, &["for"])?;
    let seconds = match rate {
        ["second"] => String::new(),
        [n, "seconds"] => to_zh_numeral(number(n)?),
        _ => return None,
    };
    let [duration, "minutes", "of", period @ ..] = rest else {
        return None;
    };
    let period = bare_noun(period.strip_prefix(&["a"]).unwrap_or(period))?;
    if period.role != "period" {
        return None;
    }
    Some(Phrase {
        text: format!(
            "{}中連續{}分鐘、每{seconds}秒拍攝影像的{}",
            period.text,
            to_zh_numeral(number(duration)?),
            head.text
        ),
        role: "record",
        plural: head.plural,
    })
}

fn dependent_noun(words: &[&str]) -> Option<Phrase> {
    if let Some((head, owner)) = split_phrase(words, &["of"]) {
        let head = bare_noun(head)?;
        let owner = bare_noun(owner).or_else(|| collected_information(owner))?;
        let text = match (head.role, owner.role) {
            ("action", "org") => format!("設立{}", owner.text),
            ("record", "org") => format!("{}的{}", owner.text, head.text),
            ("property", "record") => format!("{}之{}", owner.text, head.text),
            _ => return None,
        };
        return Some(Phrase { text, ..head });
    }
    if let Some((owner, head)) = words.split_first()
        && owner.ends_with("'s")
    {
        let owner = bare_noun(&[owner.strip_suffix("'s")?])?;
        let head = bare_noun(head)?;
        return Some(Phrase {
            text: format!("{}的{}", owner.text, head.text),
            ..head
        });
    }
    None
}

fn collected_information(words: &[&str]) -> Option<Phrase> {
    let ["all", "the", "information", rest @ ..] = words else {
        return None;
    };
    let owner = bare_noun(rest.strip_suffix(&["collects"])?)?;
    (owner.role == "org" && !owner.plural).then(|| Phrase {
        text: format!("{}蒐集的所有資訊", owner.text),
        role: "record",
        plural: false,
    })
}

fn subject(words: &[&str]) -> Option<Phrase> {
    let (text, plural) = match words {
        ["i"] => ("我", true),
        ["we"] => ("我們", true),
        ["you"] => ("您", true),
        ["they"] => ("他們", true),
        _ => return nominal(words),
    };
    Some(Phrase {
        text: text.to_owned(),
        role: "person",
        plural,
    })
}

struct Slot {
    item: Phrase,
    place: Option<String>,
    extra: Option<Phrase>,
}

fn place(words: &[&str]) -> Option<String> {
    let (written, remainder) = words.split_first()?;
    let place = bare_noun(remainder)?;
    let location = match (*written, place.role) {
        ("in" | "at" | "near", "place") => format!(
            "在{}{}",
            place.text,
            if *written == "near" { "附近" } else { "" }
        ),
        ("throughout", "place") => format!("在{}各處", place.text),
        ("within", "org") => format!("在{}內", place.text),
        ("on", "display") => format!("在{}上", place.text),
        _ => return None,
    };
    Some(location)
}

fn year(words: &[&str]) -> Option<String> {
    let ["in", written] = words else {
        return None;
    };
    let value = written.parse::<u32>().ok()?;
    (written.len() == 4 && (1000..=2099).contains(&value)).then(|| format!("{value} 年"))
}

fn slot(words: &[&str], roles: &str, allow_extra: bool) -> Option<Slot> {
    let (words, extra) = if allow_extra {
        if let Some((main, extra)) = split_phrase(words, &[",", "as", "well", "as"])
            .or_else(|| split_phrase(words, &["as", "well", "as"]))
        {
            (
                main,
                Some(nominal(extra).filter(|extra| extra.fits(roles))?),
            )
        } else {
            (words, None)
        }
    } else {
        (words, None)
    };
    let resolve = |words| nominal(words).filter(|item| item.fits(roles));
    if let Some(item) = resolve(words) {
        return Some(Slot {
            item,
            place: None,
            extra,
        });
    }
    let mut found = None;
    for split in 1..words.len() {
        let Some(item) = resolve(&words[..split]) else {
            continue;
        };
        let Some(location) =
            place(&words[split..]).or_else(|| year(&words[split..]).map(|y| format!("於 {y}")))
        else {
            continue;
        };
        if found.is_some() {
            return None;
        }
        found = Some((item, location));
    }
    let (item, place) = found?;
    Some(Slot {
        item,
        place: Some(place),
        extra,
    })
}

fn match_verb<'a, 'b>(source: &'a [&'b str], form: &'static str) -> Option<&'a [&'b str]> {
    let parts: Vec<_> = form.split_ascii_whitespace().collect();
    source.strip_prefix(parts.as_slice())
}

fn render_active(
    verb: &Verb,
    actor: &Phrase,
    object: Slot,
    before: &str,
    after: &str,
) -> Option<String> {
    let Slot { item, place, extra } = object;
    let position = place.as_deref().unwrap_or_default();
    if verb.forms[0] == "preserve and provide access to" {
        return (before.is_empty() && after.is_empty() && place.is_none())
            .then(|| format!("{}保存{}，並提供查閱管道", actor.text, item.text));
    }
    if verb.forms[0] == "have" {
        let last = extra
            .map(|part| format!("，另有{}", part.text))
            .unwrap_or_default();
        return (before.is_empty() && after.is_empty()).then(|| {
            if actor.role == "park_site" && position == "在園區各處" {
                return format!("{}共有{}，分布在園區各處{last}", actor.text, item.text);
            }
            format!("{}{position}有{}{last}", actor.text, item.text)
        });
    }
    let adverbials = match before {
        "正在" => format!(
            "{before}{}",
            position.strip_prefix('在').unwrap_or(position)
        ),
        "將" | "必須" | "不得" | "可以" => format!("{before}{position}"),
        _ => format!("{position}{before}"),
    };
    let after = if verb.forms[0] == "authorize" && item.role == "action" {
        ""
    } else {
        after
    };
    Some(format!(
        "{}{adverbials}{}{after}{}",
        actor.text, verb.target, item.text
    ))
}

fn active(actor: &Phrase, words: &[&str]) -> Vec<String> {
    let mut found = Vec::new();
    let agreement = usize::from(!actor.plural);
    let frames = match words {
        ["must", "not", rest @ ..] => vec![(0, "不得", "", rest)],
        ["must", rest @ ..] => vec![(0, "必須", "", rest)],
        ["will", rest @ ..] => vec![(0, "將", "", rest)],
        ["can", rest @ ..] => vec![(0, "可以", "", rest)],
        ["do", "not", rest @ ..] if actor.plural => vec![(0, "不", "", rest)],
        ["does", "not", rest @ ..] if !actor.plural => vec![(0, "不", "", rest)],
        ["did", "not", rest @ ..] => vec![(0, "沒有", "", rest)],
        [be @ ("is" | "are"), "dedicated", "to", rest @ ..] if (*be == "are") == actor.plural => {
            vec![(4, "致力於", "", rest)]
        }
        [be @ ("is" | "are"), rest @ ..] if (*be == "are") == actor.plural => {
            vec![(4, "正在", "", rest)]
        }
        _ => vec![(agreement, "", "", words), (2, "", "了", words)],
    };
    for (form, before, after, source) in frames {
        for verb in VERBS.iter().filter(|verb| actor.fits(verb.agent)) {
            let Some(object) = match_verb(source, verb.forms[form])
                .and_then(|remainder| slot(remainder, verb.patient, verb.forms[0] == "have"))
            else {
                continue;
            };
            found.extend(render_active(verb, actor, object, before, after));
        }
    }
    found
}

fn passive(patient: &Phrase, words: &[&str]) -> Option<String> {
    let [be @ ("is" | "are" | "was" | "were"), words @ ..] = words else {
        return None;
    };
    if matches!(*be, "are" | "were") != patient.plural {
        return None;
    }
    let past = if matches!(*be, "was" | "were") {
        "已"
    } else {
        ""
    };
    let (event, by) = split_phrase(words, &["by"])?;
    let by = nominal(by)?;
    for verb in VERBS.iter().filter(|verb| patient.fits(verb.patient)) {
        let Some(tail) = match_verb(event, verb.forms[3]) else {
            continue;
        };
        let position = if tail.is_empty() {
            String::new()
        } else {
            place(tail)?
        };
        if by.fits(verb.agent) {
            if verb.forms[0] == "receive" {
                return Some(format!("{}{position}{past}收到{}", by.text, patient.text));
            }
            return Some(format!(
                "{}{position}{past}由{}{}",
                patient.text, by.text, verb.target
            ));
        }
        if verb.forms[0] == "indicate" && by.role == "marker" && !position.is_empty() {
            return Some(format!("{position}{past}以{}標示{}", by.text, patient.text));
        }
    }
    None
}

fn linking(actor: &Phrase, words: &[&str]) -> Option<String> {
    let [link @ ("is" | "are" | "became"), words @ ..] = words else {
        return None;
    };
    if *link != "became" && (*link == "are") != actor.plural {
        return None;
    }
    if let Some((owner, kind)) =
        words
            .iter()
            .position(|word| word.ends_with("'s"))
            .and_then(|end| {
                let last = words[end].strip_suffix("'s")?;
                let owner = words[..end]
                    .iter()
                    .copied()
                    .chain([last])
                    .collect::<Vec<_>>();
                Some((bare_noun(&owner)?, bare_noun(&words[end + 1..])?))
            })
        && actor.role == kind.role
        && owner.role == "org"
        && matches!(*link, "is" | "are")
    {
        return Some(format!("{}是{}{}", actor.text, owner.text, kind.text));
    }
    if let Some((kind, parent)) = split_phrase(words, &["within"])
        && let (Some(kind), Some(parent)) = (bare_noun(kind), bare_noun(parent))
        && actor.role == "org"
        && kind.role == "org"
        && parent.role == "org"
        && *link == "became"
    {
        return Some(format!(
            "{}成為{}內的{}",
            actor.text, parent.text, kind.text
        ));
    }
    if let Some((kind, activity)) = split_phrase(words, &["used", "in", "taking"])
        && let (Some(kind), Some(activity)) = (bare_noun(kind), bare_noun(activity))
        && actor.role == "convention"
        && kind.role == "convention"
        && activity.role == "observation"
        && *link == "is"
    {
        return Some(format!(
            "{}是進行{}時使用的{}",
            actor.text, activity.text, kind.text
        ));
    }
    let kind = nominal(words)?;
    let marker = if *link == "became" { "成為" } else { "是" };
    (actor.role == kind.role && matches!(actor.role, "org" | "person" | "convention"))
        .then(|| format!("{}{marker}{}", actor.text, kind.text))
}

fn other_finite(subject: &Phrase, words: &[&str]) -> Option<String> {
    if let [
        "can",
        "last",
        "upwards",
        "of",
        hours,
        "hours",
        "on",
        "the",
        "water",
    ] = words
        && subject.role == "period"
    {
        return Some(format!(
            "{}可能在水上持續{}小時或更久",
            subject.text,
            to_zh_numeral(number(hours)?)
        ));
    }
    if let Some((frequency, notices)) = split_phrase(words, &["with"])
        && let [
            form @ ("updates" | "update"),
            "approximately",
            "every",
            minutes,
            "minutes",
        ] = frequency
        && (*form == "update") == subject.plural
        && subject.role == "display"
    {
        let notices = list(notices.strip_suffix(&["in", "effect"])?)?;
        if notices.role == "notice" {
            return Some(format!(
                "{}約每{}分鐘更新一次，顯示{}",
                subject.text,
                to_zh_numeral(number(minutes)?),
                notices.text.replace("所有", "所有生效中的")
            ));
        }
    }
    None
}

fn finite(words: &[&str]) -> Option<String> {
    let (initial, words) = if let ["in", y, ",", rest @ ..] = words {
        (Some(year(&["in", y])?), rest)
    } else {
        (None, words)
    };
    let candidates = (1..words.len())
        .filter_map(|split| subject(&words[..split]).map(|actor| (actor, &words[split..])));
    let mut results = candidates.flat_map(|(actor, words)| {
        let mut results = active(&actor, words);
        results.extend(passive(&actor, words));
        results.extend(linking(&actor, words));
        results.extend(other_finite(&actor, words));
        results
    });
    let first = results.next()?;
    if !results.all(|result| result == first) {
        return None;
    }
    Some(initial.map_or(first.clone(), |early| format!("{early}，{first}")))
}

pub(crate) fn translate(source: &str) -> Option<String> {
    let source = source.trim();
    let (body, end) = source
        .strip_suffix('.')
        .map_or((source, ""), |body| (body, "。"));
    if !body
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, ' ' | ',' | '-' | '\'' | '’'))
    {
        return None;
    }
    let normalized = body
        .replace('’', "'")
        .to_ascii_lowercase()
        .replace(',', " , ");
    let words: Vec<_> = normalized.split_ascii_whitespace().collect();
    if words.len() > 36 {
        return None;
    }
    Some(format!("{}{end}", finite(&words)?))
}

#[cfg(test)]
mod tests {
    use super::translate;

    #[test]
    fn composes_roles_and_aspect_in_new_sentences() {
        assert_eq!(
            translate("Scientists are collecting water quality samples in the San Francisco Bay.")
                .as_deref(),
            Some("科學家正在舊金山灣採集水質樣本。")
        );
        assert_eq!(
            translate("Water quality samples were collected by the scientists.").as_deref(),
            Some("水質樣本已由科學家採集。")
        );
        assert_eq!(
            translate("Scientists did not collect the water quality samples.").as_deref(),
            Some("科學家沒有採集水質樣本。")
        );
    }

    #[test]
    fn sense_linked_nouns_retain_written_number() {
        assert_eq!(
            translate("Visitors received two towels.").as_deref(),
            Some("訪客收到了兩條毛巾。")
        );
        assert_eq!(
            translate("Two towels were received by visitors.").as_deref(),
            Some("訪客已收到兩條毛巾。")
        );
        assert_eq!(translate("Visitors received two towel."), None);
    }

    #[test]
    fn rejects_unsupported_roles_and_tails() {
        for source in [
            "The records were preserved.",
            "The records were preserved by the chlorine.",
            "The scientists collected water quality samples unless it rained.",
        ] {
            assert_eq!(translate(source), None, "{source}");
        }
    }
}
