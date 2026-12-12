//! English visitor information with complete inventory and location phrases.

use crate::opaque::to_zh_numeral;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Number {
    Singular,
    Plural,
    Mass,
}

struct Facility {
    singular: &'static str,
    plural: &'static str,
    target: &'static str,
    classifier: &'static str,
}

const FACILITIES: &[Facility] = &[
    Facility {
        singular: "accessible restroom",
        plural: "accessible restrooms",
        target: "無障礙廁所",
        classifier: "間",
    },
    Facility {
        singular: "bench",
        plural: "benches",
        target: "長椅",
        classifier: "張",
    },
    Facility {
        singular: "drinking fountain",
        plural: "drinking fountains",
        target: "飲水機",
        classifier: "座",
    },
    Facility {
        singular: "elevator",
        plural: "elevators",
        target: "電梯",
        classifier: "部",
    },
    Facility {
        singular: "information desk",
        plural: "information desks",
        target: "服務台",
        classifier: "處",
    },
    Facility {
        singular: "parking space",
        plural: "parking spaces",
        target: "停車位",
        classifier: "個",
    },
    Facility {
        singular: "picnic area",
        plural: "picnic areas",
        target: "野餐區",
        classifier: "處",
    },
    Facility {
        singular: "picnic table",
        plural: "picnic tables",
        target: "野餐桌",
        classifier: "張",
    },
    Facility {
        singular: "public water source",
        plural: "public water sources",
        target: "公共水源",
        classifier: "處",
    },
    Facility {
        singular: "ramp",
        plural: "ramps",
        target: "坡道",
        classifier: "條",
    },
    Facility {
        singular: "restroom",
        plural: "restrooms",
        target: "廁所",
        classifier: "間",
    },
    Facility {
        singular: "shower facility",
        plural: "shower facilities",
        target: "淋浴設施",
        classifier: "處",
    },
    Facility {
        singular: "wheelchair",
        plural: "wheelchairs",
        target: "輪椅",
        classifier: "台",
    },
    Facility {
        singular: "wheelchair-accessible restroom",
        plural: "wheelchair-accessible restrooms",
        target: "輪椅可進出的廁所",
        classifier: "間",
    },
];

struct Item {
    number: Number,
    target: String,
}

fn count(word: &str) -> Option<u32> {
    let number = match word {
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
    (1..=99).contains(&number).then_some(number)
}

fn item(words: &[&str]) -> Option<Item> {
    let (quantifier, name) = match words {
        [
            head @ ("the" | "a" | "an" | "some" | "several" | "many" | "limited"),
            name @ ..,
        ] => (*head, name),
        [head, name @ ..] if count(head).is_some() => (*head, name),
        _ => ("", words),
    };
    let name = name.join(" ");
    let (number, target, classifier) = match name.as_str() {
        "parking" => (Number::Mass, "停車位", ""),
        "outdoor seating" => (Number::Mass, "戶外座位", ""),
        "street parking" => (Number::Mass, "路邊停車位", ""),
        "drinking water" | "potable water" => (Number::Mass, "飲用水", ""),
        "men's and women's restrooms" => (Number::Plural, "男女廁所", "間"),
        "drinking fountain with water bottle fillers" => {
            (Number::Singular, "附有水瓶裝水設備的飲水機", "座")
        }
        "drinking fountains with water bottle fillers" => {
            (Number::Plural, "附有水瓶裝水設備的飲水機", "座")
        }
        _ => FACILITIES.iter().find_map(|facility| {
            let number = if name == facility.singular {
                Number::Singular
            } else if name == facility.plural {
                Number::Plural
            } else {
                return None;
            };
            Some((number, facility.target, facility.classifier))
        })?,
    };
    let quantifier = match (quantifier, number) {
        ("" | "the", _) => String::new(),
        ("a" | "an", Number::Singular) => format!("一{classifier}"),
        ("some", Number::Plural | Number::Mass) => "一些".to_owned(),
        ("several", Number::Plural) => format!("幾{classifier}"),
        ("many", Number::Plural) => format!("許多{classifier}"),
        ("limited", Number::Mass) => "數量有限的".to_owned(),
        (written, _) => {
            let n = count(written)?;
            if number
                != if n == 1 {
                    Number::Singular
                } else {
                    Number::Plural
                }
            {
                return None;
            }
            let written = if n == 2 {
                "兩".to_owned()
            } else {
                to_zh_numeral(n)
            };
            format!("{written}{classifier}")
        }
    };
    Some(Item {
        number,
        target: format!("{quantifier}{target}"),
    })
}

fn venue(words: &[&str]) -> Option<String> {
    let (quantifier, words) = match words {
        ["the", name @ ..] => ("", name),
        ["all", name @ ..] => ("所有", name),
        ["most", name @ ..] => ("大多數", name),
        ["each", name @ ..] => ("每一處", name),
        _ => ("", words),
    };
    let name = words.join(" ");
    let target = match name.as_str() {
        "center" | "centre" => "中心",
        "visitor center" | "visitor centers" | "visitor centre" | "visitor centres" => "遊客中心",
        "visitor information station" | "visitor information stations" => "遊客資訊站",
        "campground" | "campgrounds" => "露營區",
        "entrance" => "入口",
        "building" | "buildings" => "建築物",
        "park" => "園區",
        "parking lot" => "停車場",
        "visitor center parking lot" => "遊客中心停車場",
        "trailhead" | "trailheads" => "步道入口",
        "information desk" => "服務台",
        "lobby" => "大廳",
        "national archives" => "國家檔案館",
        "library of congress" => "美國國會圖書館",
        "library of congress buildings" => "美國國會圖書館的建築物",
        "7th street" | "seventh street" => "第七街",
        "constitution avenue" => "憲法大道",
        "neighborhood" | "neighbourhood" => "附近街區",
        _ => return None,
    };
    Some(format!("{quantifier}{target}"))
}

// A venue can carry one written spatial description. Requiring a complete
// head and a complete dependent keeps an unrelated clause out of the venue.
fn described_venue(words: &[&str]) -> Option<String> {
    if let Some(target) = venue(words) {
        return Some(target);
    }
    if let ["the", "rear", "entrance", "to", destination @ ..] = words {
        return Some(format!("{}後門", venue(destination)?));
    }
    let boundary = words.windows(2).position(|link| link == ["next", "to"])?;
    Some(format!(
        "{}旁的{}",
        venue(&words[boundary + 2..])?,
        venue(&words[..boundary])?
    ))
}

fn street_or_path(words: &[&str]) -> Option<String> {
    let words = words.strip_prefix(&["the"]).unwrap_or(words);
    match *words.last()? {
        "street" | "avenue" | "trail" | "trails" => venue(words),
        _ => None,
    }
}

fn location(words: &[&str]) -> Option<String> {
    let translate_place = if words.starts_with(&["on"]) {
        street_or_path
    } else {
        described_venue
    };
    let (suffix, words) = match words {
        ["here"] => return Some("這裡".to_owned()),
        ["inside"] => return Some("裡面".to_owned()),
        ["outside"] => return Some("外面".to_owned()),
        ["at" | "on", rest @ ..] => ("", rest),
        ["in" | "inside", rest @ ..] => ("內", rest),
        ["near", rest @ ..] => ("附近", rest),
        ["next", "to", rest @ ..] => ("旁", rest),
        ["outside", "of", rest @ ..] | ["outside", rest @ ..] => ("外", rest),
        ["throughout", rest @ ..] => ("各處", rest),
        _ => return None,
    };
    if let Some(position) = words.iter().position(|word| *word == "and") {
        // Each subsequent location is either governed by the same
        // preposition, or starts its own unambiguous location phrase.
        let mut places = vec![format!("{}{suffix}", translate_place(&words[..position])?)];
        for part in words[position + 1..].split(|word| *word == "and") {
            let target = translate_place(part)
                .map(|place| format!("{place}{suffix}"))
                .or_else(|| location(part))?;
            places.push(target);
        }
        let last = places.pop()?;
        return Some(format!("{}和{last}", places.join("、")));
    }
    Some(format!("{}{suffix}", translate_place(words)?))
}

enum Predicate {
    Available(Option<String>),
    At(String),
}

impl Predicate {
    fn presence(&self, item: &str, absent: bool) -> String {
        match self {
            Self::Available(place) => format!("{}可用", existence(place.as_deref(), item, absent)),
            Self::At(place) => existence(Some(place), item, absent),
        }
    }
}

fn predicate(words: &[&str]) -> Option<Predicate> {
    if let ["available", rest @ ..] = words {
        let rest = rest.strip_prefix(&["for", "use"]).unwrap_or(rest);
        let place = if rest.is_empty() {
            None
        } else {
            Some(location(rest)?)
        };
        return Some(Predicate::Available(place));
    }
    let rest = words.strip_prefix(&["located"]).unwrap_or(words);
    Some(Predicate::At(location(rest)?))
}

fn agrees(copula: &str, number: Number) -> bool {
    matches!(
        (copula, number),
        ("are", Number::Plural) | ("is", Number::Singular | Number::Mass)
    )
}

fn existence(place: Option<&str>, item: &str, absent: bool) -> String {
    let place = place.unwrap_or_default();
    let distributes = ["所有", "每一", "大多數"]
        .iter()
        .any(|prefix| place.starts_with(prefix));
    let verb = match (absent, distributes) {
        (true, _) => "沒有",
        (false, true) => "都有",
        (false, false) => "有",
    };
    format!("{place}{verb}{item}")
}

fn statement(words: &[&str]) -> Option<String> {
    let split = words
        .iter()
        .position(|word| matches!(*word, "is" | "are"))?;
    let subject = item(&words[..split])?;
    if !agrees(words[split], subject.number) {
        return None;
    }
    let tail = &words[split + 1..];
    let negative = tail.starts_with(&["not"]);
    let tail = tail.strip_prefix(&["not"]).unwrap_or(tail);
    if negative && has_unclear_negative_scope(tail) {
        return None;
    }
    match predicate(tail)? {
        available @ Predicate::Available(_) => Some(available.presence(&subject.target, negative)),
        Predicate::At(place) => {
            let marker = if negative { "不在" } else { "在" };
            Some(format!("{}{marker}{place}", subject.target))
        }
    }
}

fn has_unclear_negative_scope(words: &[&str]) -> bool {
    words
        .iter()
        .any(|word| matches!(*word, "every" | "all" | "each" | "most" | "and"))
}

fn inventory(subject_and_place: &[&str], copula: &str) -> Option<(Item, Option<Predicate>)> {
    for end in (1..=subject_and_place.len()).rev() {
        let Some(subject) = item(&subject_and_place[..end]) else {
            continue;
        };
        if !agrees(copula, subject.number) {
            continue;
        }
        let rest = &subject_and_place[end..];
        if rest.is_empty() {
            return Some((subject, None));
        }
        if let Some(tail) = predicate(rest) {
            return Some((subject, Some(tail)));
        }
    }
    None
}

fn existential(copula: &str, words: &[&str]) -> Option<String> {
    let absent = words.starts_with(&["no"]);
    let words = words.strip_prefix(&["no"]).unwrap_or(words);
    if absent && has_unclear_negative_scope(words) {
        return None;
    }
    if absent
        && words.first().is_some_and(|word| {
            matches!(*word, "the" | "a" | "an" | "some" | "several" | "many")
                || count(word).is_some()
        })
    {
        return None;
    }
    if let Some((subject, tail)) = inventory(words, copula) {
        return Some(match tail {
            Some(tail) => tail.presence(&subject.target, absent),
            None => existence(None, &subject.target, absent),
        });
    }
    let split = words.iter().position(|word| *word == "and")?;
    if absent {
        return None;
    }
    let first = &words[..split];
    let second = &words[split + 1..];

    // For a coordinated inventory, require either two bare items or two
    // independently located items. A lone trailing place has unclear scope.
    if let (Some(first), Some(second)) = (item(first), item(second))
        && (copula == "are" || agrees(copula, first.number))
    {
        return Some(format!("有{}和{}", first.target, second.target));
    }
    let (first, destination) = first.split_at(first.iter().position(|word| *word == "into")?);
    if !matches!(first.last(), Some(&("ramp" | "ramps"))) {
        return None;
    }
    let first = item(first)?;
    let destination = venue(&destination[1..])?;
    let (second, second_place) = inventory(second, "is").or_else(|| inventory(second, "are"))?;
    let Predicate::At(second_place) = second_place? else {
        return None;
    };
    let second_place = if second_place == "裡面" {
        format!("{destination}內")
    } else {
        second_place
    };
    agrees(copula, first.number).then(|| {
        format!(
            "有{}通往{destination}，{second_place}有{}",
            first.target, second.target
        )
    })
}

fn question(words: &[&str]) -> Option<String> {
    match words {
        ["where", copula @ ("is" | "are"), rest @ ..] => {
            let subject = item(rest.strip_suffix(&["located"]).unwrap_or(rest))?;
            agrees(copula, subject.number).then(|| format!("{}在哪裡", subject.target))
        }
        [copula @ ("is" | "are"), "there", rest @ ..] => {
            Some(format!("{}嗎", existential(copula, rest)?))
        }
        [copula @ ("is" | "are"), rest @ ..] => {
            let (subject, Some(available @ Predicate::Available(_))) = inventory(rest, copula)?
            else {
                return None;
            };
            Some(format!("{}嗎", available.presence(&subject.target, false)))
        }
        [auxiliary @ ("does" | "do"), rest @ ..] => {
            let split = rest.iter().position(|word| *word == "have")?;
            let place = &rest[..split];
            let plural = matches!(
                place.last()?,
                &("centers" | "centres" | "stations" | "campgrounds" | "buildings" | "trailheads")
            );
            if (*auxiliary == "do") != plural {
                return None;
            }
            let place = venue(place)?;
            let subject = item(&rest[split + 1..])?;
            Some(format!(
                "{}嗎",
                existence(Some(&place), &subject.target, false)
            ))
        }
        _ => None,
    }
}

pub(crate) fn translate(source: &str) -> Option<String> {
    let source = source.trim();
    let (body, punctuation) = if let Some(body) = source.strip_suffix('?') {
        (body, "？")
    } else if let Some(body) = source.strip_suffix('.') {
        (body, "。")
    } else {
        (source, "")
    };
    if !body
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, ' ' | '-' | '\'' | '’'))
    {
        return None;
    }
    let normalized = body.replace('’', "'").to_ascii_lowercase();
    let words: Vec<_> = normalized.split_ascii_whitespace().collect();
    if words.len() > 32 {
        return None;
    }

    let result = if punctuation == "？" {
        question(&words)?
    } else if let ["there", copula @ ("is" | "are"), rest @ ..] = words.as_slice() {
        existential(copula, rest)?
    } else {
        statement(&words)?
    };
    Some(format!("{result}{punctuation}"))
}

#[cfg(test)]
mod tests {
    use super::translate;

    #[test]
    fn binds_place_and_quantity_in_new_combinations() {
        assert_eq!(
            translate("There are three picnic tables outside the building.").as_deref(),
            Some("建築物外有三張野餐桌。")
        );
        assert_eq!(translate("Where are the showers located?"), None);
        assert_eq!(
            translate("Where are the picnic tables located?").as_deref(),
            Some("野餐桌在哪裡？")
        );
        assert_eq!(
            translate("Is there a restroom in the campground?").as_deref(),
            Some("露營區內有一間廁所嗎？")
        );
    }

    #[test]
    fn keeps_absence_separate_from_permission_and_does_not_guess_scope() {
        assert_eq!(
            translate("Parking is not available in the campground.").as_deref(),
            Some("露營區內沒有停車位可用。")
        );
        for unsupported in [
            "Parking is not allowed in the campground.",
            "Parking is not available at all visitor centers.",
            "Picnic tables are available on the visitor center.",
            "Does the campgrounds have picnic tables?",
            "There are benches and picnic tables near the visitor center.",
            "The picnic tables are being repaired outside the visitor center.",
            "There is no a restroom in the campground.",
        ] {
            assert_eq!(translate(unsupported), None, "{unsupported}");
        }
    }
}
