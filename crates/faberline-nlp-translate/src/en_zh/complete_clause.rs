//! Source roles and Taiwan Traditional Chinese for supported English clauses.

mod passive;
mod terms;

pub use passive::{EnglishPassiveMode, EnglishPassiveRoles, analyze_english_passive_clause};

use std::ops::Range;

use faberline_nlp::Span;

use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;

use terms::{Kind, Phrase};

/// The finite form of a supported English clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnglishClauseMode {
    Imperative,
    Present,
    Obligation,
    Ability,
    Future,
}

/// Full roles for a supported active clause. Spans use original Unicode scalar offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnglishClauseRoles {
    /// The written subject. An imperative does not have a written subject.
    pub subject: Option<Span>,
    /// The verb itself, excluding auxiliaries and negation.
    pub action: Span,
    /// The complete direct object, including coordinated parts and their modifiers.
    pub direct_object: Span,
    /// The complete complement following the object, when present.
    pub complement: Option<Span>,
    pub mode: EnglishClauseMode,
    pub negated: bool,
}

/// Finds the roles of one English clause covered by the CPU translation grammar.
/// Returns no evidence for incomplete or ambiguous inputs.
pub fn analyze_english_clause(source: &str) -> Option<EnglishClauseRoles> {
    let input = Input::new(source)?;
    let (words, spans) = input.tokens();
    let clause = Clause::parse(&words)?;
    Some(clause.roles(&spans))
}

struct Input {
    lower: String,
    final_stop: &'static str,
}

impl Input {
    fn new(source: &str) -> Option<Self> {
        if !source.is_ascii() || source.contains(['\n', '\r']) {
            return None;
        }
        let text = source.trim_end_matches([' ', '\t']);
        let (body, final_stop) = text
            .strip_suffix('.')
            .map_or((text, ""), |body| (body, "。"));
        Some(Self {
            lower: body.to_ascii_lowercase(),
            final_stop,
        })
    }

    fn tokens(&self) -> (Vec<&str>, Vec<Span>) {
        let mut end_char = 0;
        self.lower
            .split_ascii_whitespace()
            .map(|word| {
                let rest = &self.lower[end_char..];
                let start_char = end_char + rest.len() - rest.trim_ascii_start().len();
                end_char = start_char + word.len();
                (
                    word,
                    Span {
                        start_char,
                        end_char,
                    },
                )
            })
            .unzip()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Subject {
    Reader,
    Speakers,
    CensusBureau,
    FoiaRequests,
}

impl Subject {
    fn parse(words: &[&str]) -> Option<(Self, usize)> {
        match words {
            ["you", ..] => Some((Self::Reader, 1)),
            ["we", ..] => Some((Self::Speakers, 1)),
            ["the", "census", "bureau", ..] => Some((Self::CensusBureau, 3)),
            ["foia", "requests", ..] => Some((Self::FoiaRequests, 2)),
            _ => None,
        }
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Reader => "你",
            Self::Speakers => "我們",
            Self::CensusBureau => "人口普查局",
            Self::FoiaRequests => "FOIA 申請",
        }
    }
}

struct FiniteForm {
    mode: EnglishClauseMode,
    negated: bool,
    additive: bool,
    words: usize,
}

impl FiniteForm {
    fn parse(words: &[&str], has_subject: bool) -> Option<Self> {
        use EnglishClauseMode::*;
        let (mode, words, negated, additive) = match (has_subject, words) {
            (false, ["please", "do", "not", ..]) => (Imperative, 3, true, false),
            (false, ["do", "not", ..]) => (Imperative, 2, true, false),
            (false, ["please", ..]) => return None,
            (false, _) => (Imperative, 0, false, false),
            (true, ["must", ..]) => (Obligation, 1, false, false),
            (true, ["can", ..]) => (Ability, 1, false, false),
            (true, ["will", ..]) => (Future, 1, false, false),
            (true, ["also", ..]) => (Present, 1, false, true),
            (true, _) => (Present, 0, false, false),
        };
        Some(Self {
            mode,
            negated,
            additive,
            words,
        })
    }

    fn zh(&self) -> &'static str {
        use EnglishClauseMode::*;
        match (self.mode, self.negated, self.additive) {
            (Imperative, true, _) => "請勿",
            (Present, _, true) => "也",
            (Obligation, _, _) => "必須",
            (Ability, _, _) => "可以",
            (Future, _, _) => "會",
            _ => "",
        }
    }
}

#[derive(Clone, Copy)]
enum Verb {
    Submit,
    Include,
    Leave,
    Keep,
    Collect,
    Provide,
    Maintain,
    Produce,
}

impl Verb {
    fn parse(word: &str, singular_present: bool) -> Option<Self> {
        let base = if singular_present {
            word.strip_suffix('s')?
        } else {
            word
        };
        Some(match base {
            "submit" => Self::Submit,
            "include" => Self::Include,
            "leave" => Self::Leave,
            "keep" => Self::Keep,
            "collect" => Self::Collect,
            "provide" => Self::Provide,
            "maintain" => Self::Maintain,
            "produce" => Self::Produce,
            _ => return None,
        })
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Submit => "提出",
            Self::Include => "包含",
            Self::Leave => "留下",
            Self::Keep => "保存",
            Self::Collect => "蒐集",
            Self::Provide => "提供",
            Self::Maintain => "維護",
            Self::Produce => "產製",
        }
    }

    fn licenses(self, subject: Option<Subject>, object: Kind, tail: &Complement) -> bool {
        use Complement::*;
        let person_or_agency = matches!(
            subject,
            Some(Subject::Reader | Subject::Speakers | Subject::CensusBureau)
        );
        match (self, object, tail) {
            (Self::Submit, Kind::Request, Empty | Written(_) | MultipleFormats) => {
                subject.is_none() || person_or_agency
            }
            (Self::Include, Kind::Description, Empty) => subject == Some(Subject::FoiaRequests),
            (Self::Leave, Kind::Plan, Empty)
            | (Self::Leave, Kind::Ropes, InCanyons)
            | (Self::Keep, Kind::Documents, InWaterproofContainer) => subject.is_none(),
            (Self::Collect, Kind::Information, Empty | ProduceStatistics)
            | (Self::Provide, Kind::Information | Kind::Supplies | Kind::Service, Empty)
            | (Self::Provide, Kind::Service, ForForeignGovernments)
            | (Self::Maintain, Kind::File, Empty | SupportCensuses)
            | (Self::Produce, Kind::Data, Empty) => person_or_agency,
            _ => false,
        }
    }
}

enum Complement {
    Empty,
    Written(String),
    MultipleFormats,
    InCanyons,
    InWaterproofContainer,
    ProduceStatistics,
    SupportCensuses,
    ForForeignGovernments,
}

impl Complement {
    fn parse(words: &[&str]) -> Option<Self> {
        Some(match words {
            [] => Self::Empty,
            ["in", "writing"] => Self::Written(String::new()),
            ["in", "writing", "by", methods @ ..] => Self::Written(written_methods(methods)?),
            ["in", "multiple", "formats"] => Self::MultipleFormats,
            ["in", "canyons"] => Self::InCanyons,
            ["in", "a", "waterproof", "container"] => Self::InWaterproofContainer,
            ["to", "produce", "statistics"] => Self::ProduceStatistics,
            ["to", "support", "censuses", "and", "surveys"] => Self::SupportCensuses,
            ["for", "foreign", "governments"] => Self::ForForeignGovernments,
            _ => return None,
        })
    }
}

fn written_methods(words: &[&str]) -> Option<String> {
    fn method(word: &str) -> Option<&'static str> {
        match word {
            "email" => Some("電子郵件"),
            "mail" => Some("郵寄"),
            "fax" => Some("傳真"),
            _ => None,
        }
    }
    match words {
        [only] => Some(method(only)?.to_owned()),
        [left, "or", right] => Some(format!("{}或{}", method(left)?, method(right)?)),
        [left, mid, "or", right] => Some(format!(
            "{}、{}或{}",
            method(left.strip_suffix(',')?)?,
            method(mid.strip_suffix(',')?)?,
            method(right)?,
        )),
        _ => None,
    }
}

struct Clause {
    subject: Option<(Subject, usize)>,
    form: FiniteForm,
    action: Verb,
    action_word: usize,
    object: Phrase,
    object_words: Range<usize>,
    complement: Complement,
}

impl Clause {
    fn parse(words: &[&str]) -> Option<Self> {
        let subject = Subject::parse(words);
        let subject_end = subject.map_or(0, |(_, count)| count);
        let form = FiniteForm::parse(&words[subject_end..], subject.is_some())?;
        let singular_present = form.mode == EnglishClauseMode::Present
            && subject.is_some_and(|(subject, _)| subject == Subject::CensusBureau);
        let action_word = subject_end + form.words;
        let action = Verb::parse(words.get(action_word)?, singular_present)?;
        let object_start = action_word + 1;
        let mut matches = (object_start + 1..=words.len()).filter_map(|end| {
            let complement = Complement::parse(&words[end..])?;
            let object = terms::object(&words[object_start..end])?;
            action
                .licenses(
                    subject.map(|(subject, _)| subject),
                    object.kind,
                    &complement,
                )
                .then_some((end, object, complement))
        });
        let (end, object, complement) = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        Some(Self {
            subject,
            form,
            action,
            action_word,
            object,
            object_words: object_start..end,
            complement,
        })
    }

    fn roles(&self, words: &[Span]) -> EnglishClauseRoles {
        let span = |range| role_span(words, range);
        EnglishClauseRoles {
            subject: self.subject.map(|(_, count)| span(0..count)),
            action: words[self.action_word],
            direct_object: span(self.object_words.clone()),
            complement: (self.object_words.end < words.len())
                .then(|| span(self.object_words.end..words.len())),
            mode: self.form.mode,
            negated: self.form.negated,
        }
    }

    fn render(&self, subject: &str, object: &str) -> String {
        use Complement::*;
        let form = self.form.zh();
        match &self.complement {
            Empty => format!("{subject}{form}{}{object}", self.action.zh()),
            Written(methods) if methods.is_empty() => {
                format!("{subject}{form}以書面方式提出{object}")
            }
            Written(methods) => {
                let space = if object.starts_with("FOIA") { " " } else { "" };
                format!("{subject}{form}以{methods}方式提出書面{space}{object}")
            }
            MultipleFormats => format!("{subject}{form}以多種格式送交{object}"),
            InCanyons => format!("{form}把{object}留在峽谷裡"),
            InWaterproofContainer => format!("{form}把{object}放在防水容器裡保存"),
            ProduceStatistics => format!("{subject}{form}蒐集{object}，以編製統計資料"),
            SupportCensuses => format!("{subject}{form}維護{object}，以支援人口普查和調查"),
            ForForeignGovernments => format!("{subject}{form}向外國政府提供{object}"),
        }
    }
}

fn role_span(spans: &[Span], range: Range<usize>) -> Span {
    Span {
        start_char: spans[range.start].start_char,
        end_char: spans[range.end - 1].end_char,
    }
}

fn whole_role_terms<'a>(
    actor: Option<(Span, &'a str)>,
    affected: (Span, &'a str),
    sentence_start: usize,
    locks: &'a SpanLockTable,
) -> Option<(Option<&'a str>, &'a str)> {
    let in_document = |span: Span| Span {
        start_char: span.start_char + sentence_start,
        end_char: span.end_char + sentence_start,
    };
    let mut actor_term = actor.map(|(_, term)| term);
    let mut affected_term = affected.1;
    for lock in &locks.locks {
        match &lock.origin {
            LockOrigin::Glossary {
                kind: GlossaryKind::Actor,
                ..
            } if actor.map(|(span, _)| in_document(span)) == Some(lock.source_span) => {
                actor_term = Some(lock.placeholder.as_str());
            }
            LockOrigin::Glossary {
                kind: GlossaryKind::Object,
                ..
            } if in_document(affected.0) == lock.source_span => {
                affected_term = lock.placeholder.as_str();
            }
            _ => return None,
        }
    }
    Some((actor_term, affected_term))
}

pub(crate) fn translate_clause(
    source: &str,
    sentence: Span,
    locks: &SpanLockTable,
) -> Option<String> {
    let input = Input::new(source)?;
    let (words, spans) = input.tokens();
    let output = if let Some(clause) = Clause::parse(&words) {
        let roles = clause.roles(&spans);
        let subject = clause.subject.map_or("", |(subject, _)| subject.zh());
        let actor = roles.subject.filter(|_| {
            clause
                .subject
                .is_some_and(|(subject, _)| subject != Subject::FoiaRequests)
        });
        let (actor, affected) = whole_role_terms(
            actor.map(|span| (span, subject)),
            (roles.direct_object, clause.object.zh.as_str()),
            sentence.start_char,
            locks,
        )?;
        clause.render(actor.unwrap_or(subject), affected)
    } else {
        passive::translate(&words, &spans, sentence, locks)?
    };
    Some(format!("{output}{}", input.final_stop))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_complete_roles_with_spacing_and_compound_objects() {
        let source = "  We  will provide blank paper and pencils.";
        let roles = analyze_english_clause(source).unwrap();
        let text = |span: Span| &source[span.start_char..span.end_char];
        assert_eq!(roles.subject.map(text), Some("We"));
        assert_eq!(text(roles.action), "provide");
        assert_eq!(text(roles.direct_object), "blank paper and pencils");
        assert_eq!(roles.complement, None);
        assert_eq!(roles.mode, EnglishClauseMode::Future);
        assert!(!roles.negated);
    }

    #[test]
    fn negative_imperative_has_no_written_subject_and_excludes_the_location_from_the_object() {
        let source = "Do not leave ropes in canyons.";
        let roles = analyze_english_clause(source).unwrap();
        let text = |span: Span| &source[span.start_char..span.end_char];
        assert_eq!(roles.subject, None);
        assert_eq!(text(roles.action), "leave");
        assert_eq!(text(roles.direct_object), "ropes");
        assert_eq!(roles.complement.map(text), Some("in canyons"));
        assert_eq!(roles.mode, EnglishClauseMode::Imperative);
        assert!(roles.negated);
    }

    #[test]
    fn refuses_incomplete_syntax_and_uncovered_complements() {
        for source in [
            "We will provide blank paper and return.",
            "We will not provide blank paper.",
            "The Census Bureau maintain a national address file.",
            "You must submit a FOIA request in writing by email and fax.",
            "Do not leave valuables visible in your vehicle.",
        ] {
            assert_eq!(analyze_english_clause(source), None, "{source}");
        }
    }
}
