//! Resolve two noun-bound relative clauses and the property being compared.

mod survey;

use super::super::{Agreement, Word, basic_nominal, takes_participle};
use super::words_are;

#[derive(Clone, Copy)]
enum Cohort {
    Records,
    Groups,
    People,
}

#[derive(Clone, Copy)]
enum PassiveTime {
    Past,
    Present,
    Previously,
    Never,
}

enum Difference {
    Members,
    LikelyOnAverage,
    InformationNeeds {
        future: &'static str,
        variation: &'static str,
    },
}

struct Comparison {
    left: &'static str,
    right: &'static str,
    difference: Difference,
}

fn cohort(words: &[Word<'_>]) -> Option<Cohort> {
    let head = basic_nominal(words)?;
    let [noun] = (match words {
        [article, rest @ ..] if article.lower == "the" => rest,
        _ => words,
    }) else {
        return None;
    };
    match (head.head, noun.lower.as_str(), head.agreement) {
        ("record", "records", Agreement::Other) => Some(Cohort::Records),
        ("group", "groups", Agreement::Other) => Some(Cohort::Groups),
        // People is plural without a regular plural ending.
        ("people", "people", _) => Some(Cohort::People),
        _ => None,
    }
}

fn relative_marker(word: &Word<'_>) -> bool {
    matches!(word.lower.as_str(), "that" | "which" | "who")
}

fn passive_relative<'a, 'source>(
    noun: Cohort,
    words: &'a [Word<'source>],
) -> Option<(&'static str, &'a [Word<'source>])> {
    let [marker, clause @ ..] = words else {
        return None;
    };
    if !relative_marker(marker) || (marker.lower == "who" && !matches!(noun, Cohort::People)) {
        return None;
    }

    let (time, action, rest) = match clause {
        [aux, prior, action, rest @ ..] if aux.lower == "were" && prior.lower == "previously" => {
            (PassiveTime::Previously, action, rest)
        }
        [aux, never, been, action, rest @ ..]
            if aux.lower == "have" && never.lower == "never" && been.lower == "been" =>
        {
            (PassiveTime::Never, action, rest)
        }
        [aux, action, rest @ ..] if aux.lower == "were" => (PassiveTime::Past, action, rest),
        [aux, action, rest @ ..] if aux.lower == "are" => (PassiveTime::Present, action, rest),
        _ => return None,
    };

    let label = match (noun, time) {
        (Cohort::Records, PassiveTime::Previously) if takes_participle(action, "schedule") => {
            "先前已排定保存時程的紀錄"
        }
        (Cohort::Records, PassiveTime::Never) if takes_participle(action, "schedule") => {
            "從未排定保存時程的紀錄"
        }
        (Cohort::Groups, PassiveTime::Past) if takes_participle(action, "exclude") => {
            "被排除的群體"
        }
        (Cohort::Groups, PassiveTime::Past) if takes_participle(action, "include") => "納入的群體",
        (Cohort::People, PassiveTime::Present) if takes_participle(action, "miss") => {
            let (agent, rest) = rest.split_at_checked(3)?;
            return words_are(agent, "by the cps").then_some(("未被納入 CPS 調查的人", rest));
        }
        (Cohort::People, PassiveTime::Present) if takes_participle(action, "include") => {
            "已納入調查的人"
        }
        _ => return None,
    };
    Some((label, rest))
}

fn difference(noun: Cohort, words: &[Word<'_>]) -> Option<Difference> {
    if matches!(noun, Cohort::Groups) && words_are(words, "differed") {
        return Some(Difference::Members);
    }
    if matches!(noun, Cohort::People)
        && (words_are(words, "are on the average likely to be different")
            || words_are(words, "are on average likely to be different"))
    {
        return Some(Difference::LikelyOnAverage);
    }
    if !matches!(noun, Cohort::Records) {
        return None;
    }

    let (future, words) = match words {
        [will, have, words @ ..] if will.lower == "will" && have.lower == "have" => ("會", words),
        [have, words @ ..] if have.lower == "have" => ("", words),
        _ => return None,
    };
    let (variation, words) = match words {
        [slightly, words @ ..] if slightly.lower == "slightly" => ("略有不同", words),
        _ => ("有所不同", words),
    };
    words_are(words, "different information needs")
        .then_some(Difference::InformationNeeds { future, variation })
}

fn cohort_comparison(words: &[Word<'_>]) -> Option<Comparison> {
    let mut separators = words
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| words_are(pair, "from those"));
    let (from, _) = separators.next()?;
    if separators.next().is_some() {
        return None;
    }

    let left = &words[..from];
    let marker = left.iter().position(relative_marker)?;
    let noun = cohort(&left[..marker])?;
    let (left, predicate) = passive_relative(noun, &left[marker..])?;
    let difference = difference(noun, predicate)?;
    // The passive action on the right must apply to the same kind of entity.
    // In the archival frame, records are scheduled; their needs are compared.
    let (right, tail) = passive_relative(noun, &words[from + 2..])?;
    if !tail.is_empty() || left == right {
        return None;
    }
    Some(Comparison {
        left,
        right,
        difference,
    })
}

impl Comparison {
    fn clause(&self) -> String {
        let Self {
            left,
            right,
            difference,
        } = self;
        match difference {
            Difference::Members => format!("{left}與{right}有所不同"),
            Difference::LikelyOnAverage => format!("{left}，平均而言很可能與{right}不同"),
            Difference::InformationNeeds { future, variation } => {
                format!("{left}與{right}，兩者所需的資訊{future}{variation}")
            }
        }
    }

    fn degree_clause(&self) -> Option<String> {
        matches!(self.difference, Difference::Members)
            .then(|| format!("{}與{}有多大差異", self.left, self.right))
    }
}

fn coverage_effect(words: &[Word<'_>]) -> Option<String> {
    let because = words.iter().position(|word| word.lower == "because")?;
    if !words_are(
        &words[..because],
        "these lower coverage rates for minorities affect labor force estimates",
    ) {
        return None;
    }
    let reason = cohort_comparison(&words[because + 1..])?;
    if !matches!(reason.difference, Difference::LikelyOnAverage) {
        return None;
    }
    Some(format!(
        "少數族裔的涵蓋率較低，這會影響勞動力估計，因為{}。",
        reason.clause()
    ))
}

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    cohort_comparison(words)
        .map(|comparison| format!("{}。", comparison.clause()))
        .or_else(|| coverage_effect(words))
}

pub(super) fn translate_survey(source: &str) -> Option<String> {
    survey::translate(source)
}
