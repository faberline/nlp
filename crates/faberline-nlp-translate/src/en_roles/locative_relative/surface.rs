//! An observed property can restrict the place named by an evidential statement.

use super::super::{RoleMode, RoleVoice, Word, nominal, predicate};
use super::terms;

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let (places, relative) = split_at(words, "where")?;
    let place = terms::location(places)?;
    let agreement = nominal(places)?.agreement;
    let evidence_at = relative.iter().position(|word| {
        matches!(
            word.lower.as_str(),
            "reflect" | "reflects" | "indicate" | "indicates"
        )
    })?;
    let observation = surface_observation(&relative[..evidence_at])?;
    let evidence = predicate(relative, evidence_at, agreement, false)?;
    if evidence.voice != RoleVoice::Active
        || evidence.mode != RoleMode::Present
        || evidence.negative
    {
        return None;
    }
    let claim = &relative[evidence.end..];
    let (presence, caveat) = match split_at(claim, ",") {
        Some((presence, caveat)) => (presence, Some(caveat)),
        None => (claim, None),
    };
    let [the, presence, of, substance @ ..] = presence else {
        return None;
    };
    if the.lower != "the" || presence.lower != "presence" || of.lower != "of" {
        return None;
    }
    let resource = water_resource(substance)?;
    let qualification = match caveat {
        Some(caveat) => limit(caveat)?,
        None => String::new(),
    };
    Some(format!(
        "{observation}的{place}，顯示有{resource}。{qualification}"
    ))
}

fn surface_observation(words: &[Word<'_>]) -> Option<String> {
    let (location, forms) = split_at(words, "as")?;
    let [subject, copula, at, position @ ..] = location else {
        return None;
    };
    if subject.lower != "water" || copula.lower != "is" || at.lower != "at" {
        return None;
    }
    if !words_are(position, "the surface") && !words_are(position, "the land surface") {
        return None;
    }
    let forms = surface_forms(forms)?;
    Some(format!("水以{forms}的形式出現在地表"))
}

fn surface_forms(words: &[Word<'_>]) -> Option<String> {
    let Some(join) = words
        .iter()
        .position(|word| matches!(word.lower.as_str(), "and" | "or"))
    else {
        return Some(surface_form(words)?.to_owned());
    };
    let (first, tail) = words.split_at(join);
    let last = surface_form(&tail[1..])?;
    let first = match first.split_last()? {
        (comma, first) if comma.lower == "," => first,
        _ => first,
    };
    let first = first
        .split(|word| word.lower == ",")
        .map(surface_form)
        .collect::<Option<Vec<_>>>()?;
    let join = if tail[0].lower == "or" { "或" } else { "和" };
    Some(format!("{}{join}{last}", first.join("、")))
}

fn surface_form(words: &[Word<'_>]) -> Option<&'static str> {
    let [head] = words else {
        return None;
    };
    Some(match head.lower.as_str() {
        "spring" | "springs" => "泉水",
        "seep" | "seeps" => "滲水",
        "swamp" | "swamps" => "沼澤",
        "lake" | "lakes" => "湖泊",
        _ => return None,
    })
}

fn water_resource(words: &[Word<'_>]) -> Option<&'static str> {
    if words_are(words, "groundwater") || words_are(words, "ground water") {
        Some("地下水")
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Property {
    Abundance,
    Usability,
}

fn property(words: &[Word<'_>]) -> Option<Property> {
    if words_are(words, "in large quantities") {
        Some(Property::Abundance)
    } else if words_are(words, "of usable quality") {
        Some(Property::Usability)
    } else {
        None
    }
}

fn limit(words: &[Word<'_>]) -> Option<String> {
    let [although, not, necessarily, properties @ ..] = words else {
        return None;
    };
    if although.lower != "although" || not.lower != "not" || necessarily.lower != "necessarily" {
        return None;
    }
    let (first, second) = match split_at(properties, "or") {
        Some((first, second)) => (property(first)?, Some(property(second)?)),
        None => (property(properties)?, None),
    };
    if Some(first) == second {
        return None;
    }
    let describe = |property| match property {
        Property::Abundance => ("地下水量未必多", "水量也未必多"),
        Property::Usability => ("地下水質未必適合使用", "水質也未必適合使用"),
    };
    let (first, _) = describe(first);
    Some(match second {
        Some(second) => format!("不過，{first}，{}。", describe(second).1),
        None => format!("不過，{first}。"),
    })
}

fn split_at<'a, 's>(
    words: &'a [Word<'s>],
    marker: &str,
) -> Option<(&'a [Word<'s>], &'a [Word<'s>])> {
    let index = words.iter().position(|word| word.lower == marker)?;
    Some((&words[..index], &words[index + 1..]))
}

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}
