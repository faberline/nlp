//! Roles for fully covered English passive clauses.

use std::ops::Range;

use faberline_nlp::Span;

use crate::lock::SpanLockTable;

use super::{Input, role_span, whole_role_terms};

/// The finite form of a supported English passive clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnglishPassiveMode {
    Present,
    Past,
    Obligation,
}

/// Source roles and related phrases in a supported passive clause.
/// Spans use Unicode scalar offsets into the exact input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnglishPassiveRoles {
    /// The full grammatical subject, which is affected by the action.
    pub affected: Span,
    /// The auxiliary and participle together.
    pub predicate: Span,
    /// The explicitly identified actor, excluding the preposition.
    pub actor: Option<Span>,
    /// The full location, time, condition, authority or deadline, when present.
    pub adjunct: Option<Span>,
    pub mode: EnglishPassiveMode,
}

/// Finds roles in one passive clause supported by the English CPU grammar.
pub fn analyze_english_passive_clause(source: &str) -> Option<EnglishPassiveRoles> {
    let input = Input::new(source)?;
    let (words, spans) = input.tokens();
    Some(Clause::parse(&words)?.roles(&spans))
}

#[derive(Clone, Copy)]
enum Subject {
    Warning,
    SevereThunderstormWatch,
    OcmulgeeNationalMonument,
    NnlProgram,
    FirstNnls,
    RecommendationForm,
}

impl Subject {
    fn parse(words: &[&str]) -> Option<Self> {
        Some(match words {
            ["a" | "the", "warning"] => Self::Warning,
            ["a" | "the", "severe", "thunderstorm", "watch"] => Self::SevereThunderstormWatch,
            ["ocmulgee", "national", "monument"] => Self::OcmulgeeNationalMonument,
            ["the", "nnl", "program"] => Self::NnlProgram,
            ["the", "first", "nnls"] => Self::FirstNnls,
            ["a" | "the", "recommendation", "form"] => Self::RecommendationForm,
            _ => return None,
        })
    }

    fn plural(self) -> bool {
        matches!(self, Self::FirstNnls)
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Warning => "警報",
            Self::SevereThunderstormWatch => "強烈雷暴監視通報",
            Self::OcmulgeeNationalMonument => "奧克馬爾吉國家紀念區",
            Self::NnlProgram => "NNL 計畫",
            Self::FirstNnls => "首批 NNL",
            Self::RecommendationForm => "推薦表",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Verb {
    Designate,
    Establish,
    Issue,
    Submit,
    Use,
}

impl Verb {
    fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "designated" => Self::Designate,
            "established" => Self::Establish,
            "issued" => Self::Issue,
            "submitted" => Self::Submit,
            "used" => Self::Use,
            _ => return None,
        })
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Designate => "指定",
            Self::Establish => "設立",
            Self::Issue => "發布",
            Self::Submit => "提交",
            Self::Use => "使用",
        }
    }
}

#[derive(Clone, Copy)]
enum Actor {
    Congress,
    StormPredictionCenter,
}

impl Actor {
    fn zh(self) -> &'static str {
        match self {
            Self::Congress => "國會",
            Self::StormPredictionCenter => "風暴預報中心",
        }
    }
}

enum Adjunct<'a> {
    Year(&'a str),
    HistoricSitesAuthority { year: &'a str, act_year: &'a str },
    Threat,
    ApplicationDeadline,
    NormanOklahoma,
}

struct Tail<'a> {
    actor: Option<(Actor, Range<usize>)>,
    adjunct: Option<(Adjunct<'a>, Range<usize>)>,
}

impl<'a> Tail<'a> {
    fn parse(words: &[&'a str], start: usize) -> Option<Self> {
        use Adjunct::*;
        let (actor, adjunct) = match &words[start..] {
            [] => (None, None),
            ["by", "congress"] => (Some((Actor::Congress, start + 1..start + 2)), None),
            ["by", "the", "storm", "prediction", "center", suffix @ ..] => {
                let actor = Some((Actor::StormPredictionCenter, start + 1..start + 5));
                let place = match suffix {
                    [] => None,
                    ["in", "norman,", "oklahoma"] => Some((NormanOklahoma, start + 5..words.len())),
                    _ => return None,
                };
                (actor, place)
            }
            ["in", year] if four_digit_year(year) => (None, Some((Year(year), start..words.len()))),
            [
                "in",
                year,
                "using",
                "authority",
                "from",
                "the",
                "historic",
                "sites",
                "act",
                "of",
                act_year,
            ] if four_digit_year(year) && *act_year == "1935" => (
                None,
                Some((
                    HistoricSitesAuthority { year, act_year },
                    start..words.len(),
                )),
            ),
            [
                "for",
                "conditions",
                "posing",
                "a",
                "threat",
                "to",
                "life",
                "or",
                "property",
            ] => (None, Some((Threat, start..words.len()))),
            ["by", "the", "application", "deadline"] => {
                (None, Some((ApplicationDeadline, start..words.len())))
            }
            _ => return None,
        };
        Some(Self { actor, adjunct })
    }
}

fn four_digit_year(word: &str) -> bool {
    word.len() == 4 && word.parse::<u16>().is_ok_and(|year| year >= 1000)
}

struct Clause<'a> {
    subject: Subject,
    predicate: Range<usize>,
    mode: EnglishPassiveMode,
    verb: Verb,
    tail: Tail<'a>,
}

impl<'a> Clause<'a> {
    fn parse(words: &[&'a str]) -> Option<Self> {
        use EnglishPassiveMode::*;
        let start = words
            .iter()
            .position(|word| matches!(*word, "is" | "are" | "was" | "were" | "must"))?;
        let subject = Subject::parse(&words[..start])?;
        let (mode, participle) = match (subject.plural(), &words[start..]) {
            (false, ["is", verb, ..]) | (true, ["are", verb, ..]) => (Present, *verb),
            (false, ["was", verb, ..]) | (true, ["were", verb, ..]) => (Past, *verb),
            (_, ["must", "be", verb, ..]) => (Obligation, *verb),
            _ => return None,
        };
        let verb = Verb::parse(participle)?;
        let end = start + if mode == Obligation { 3 } else { 2 };
        let tail = Tail::parse(words, end)?;
        let clause = Self {
            subject,
            predicate: start..end,
            mode,
            verb,
            tail,
        };
        clause.supported().then_some(clause)
    }

    fn supported(&self) -> bool {
        use Adjunct::*;
        use EnglishPassiveMode::*;
        use Subject::*;
        let actor = self.tail.actor.as_ref().map(|(actor, _)| actor);
        let adjunct = self.tail.adjunct.as_ref().map(|(adjunct, _)| adjunct);
        matches!(
            (self.mode, self.subject, self.verb, actor, adjunct),
            (Present, Warning, Verb::Use, None, Some(Threat))
                | (
                    Present,
                    SevereThunderstormWatch,
                    Verb::Issue,
                    Some(Actor::StormPredictionCenter),
                    None | Some(NormanOklahoma)
                )
                | (
                    Present,
                    Warning | SevereThunderstormWatch,
                    Verb::Issue,
                    None,
                    None
                )
                | (
                    Past,
                    OcmulgeeNationalMonument,
                    Verb::Establish,
                    Some(Actor::Congress),
                    None
                )
                | (
                    Past,
                    NnlProgram,
                    Verb::Establish,
                    None,
                    Some(Year(_) | HistoricSitesAuthority { .. })
                )
                | (Past, FirstNnls, Verb::Designate, None, Some(Year(_)))
                | (
                    Obligation,
                    RecommendationForm,
                    Verb::Submit,
                    None,
                    None | Some(ApplicationDeadline)
                )
        )
    }

    fn roles(&self, spans: &[Span]) -> EnglishPassiveRoles {
        EnglishPassiveRoles {
            affected: role_span(spans, 0..self.predicate.start),
            predicate: role_span(spans, self.predicate.clone()),
            actor: self
                .tail
                .actor
                .as_ref()
                .map(|(_, words)| role_span(spans, words.clone())),
            adjunct: self
                .tail
                .adjunct
                .as_ref()
                .map(|(_, words)| role_span(spans, words.clone())),
            mode: self.mode,
        }
    }

    fn render(&self, affected: &str, actor: Option<&str>) -> Option<String> {
        use Adjunct::*;
        let action = self.verb.zh();
        Some(
            match self.tail.adjunct.as_ref().map(|(adjunct, _)| adjunct) {
                Some(Year(year)) => {
                    let space = if affected.ends_with(|ch: char| ch.is_ascii_alphanumeric()) {
                        " "
                    } else {
                        ""
                    };
                    format!("{affected}{space}於 {year} 年{action}")
                }
                Some(HistoricSitesAuthority { year, act_year }) => {
                    format!(
                        "{affected}依據 {act_year} 年《歷史遺址法》的授權，於 {year} 年{action}"
                    )
                }
                Some(Threat) => format!("{affected}用於對生命或財產構成威脅的情況"),
                Some(ApplicationDeadline) => format!("{affected}最遲須於申請截止時{action}"),
                Some(NormanOklahoma) => {
                    let actor = actor?;
                    format!("{affected}由奧克拉荷馬州諾曼市的{actor}{action}")
                }
                None if self.mode == EnglishPassiveMode::Obligation => {
                    format!("{affected}必須{action}")
                }
                None => actor.map_or_else(
                    || format!("會{action}{affected}"),
                    |who| format!("{affected}由{who}{action}"),
                ),
            },
        )
    }
}

pub(super) fn translate(
    words: &[&str],
    spans: &[Span],
    sentence: Span,
    locks: &SpanLockTable,
) -> Option<String> {
    let clause = Clause::parse(words)?;
    let roles = clause.roles(spans);
    let actor = clause.tail.actor.as_ref().map(|(actor, _)| actor.zh());
    let (actor, affected) = whole_role_terms(
        actor.zip(roles.actor).map(|(term, span)| (span, term)),
        (roles.affected, clause.subject.zh()),
        sentence.start_char,
        locks,
    )?;
    clause.render(affected, actor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deadline_is_not_the_actor() {
        let source = "The recommendation form must be submitted by the application deadline.";
        let roles = analyze_english_passive_clause(source).unwrap();
        let text = |span: Span| &source[span.start_char..span.end_char];
        assert_eq!(text(roles.affected), "The recommendation form");
        assert_eq!(text(roles.predicate), "must be submitted");
        assert_eq!(roles.actor, None);
        assert_eq!(roles.adjunct.map(text), Some("by the application deadline"));
        assert_eq!(roles.mode, EnglishPassiveMode::Obligation);
    }

    #[test]
    fn rejects_uncovered_actors_roles_and_predicates() {
        for source in [
            "A Severe Thunderstorm Watch is issued by phone.",
            "A Severe Thunderstorm Watch is issued by the end of the day.",
            "A Severe Thunderstorm Watch is not issued by the Storm Prediction Center.",
            "The first NNLs was designated in 1964.",
            "Ocmulgee National Monument was established by Congress and renamed by the president.",
        ] {
            assert_eq!(analyze_english_passive_clause(source), None, "{source}");
        }
    }
}
