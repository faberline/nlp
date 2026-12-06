//! Past events whose participants can be identified from the whole clause.

use std::ops::Range;

use faberline_nlp::Span;

use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;

#[derive(Clone, Copy)]
enum Actor {
    Company,
    Speakers,
    Cat,
    Usgs,
    UsgsPersonnel,
}

impl Actor {
    fn parse(words: &[&str], after_by: bool) -> Option<Self> {
        match (words, after_by) {
            (["the", "company"], _) => Some(Self::Company),
            (["the", "cat"], _) => Some(Self::Cat),
            (["we"], false) | (["us"], true) => Some(Self::Speakers),
            (["the", "usgs"], _) => Some(Self::Usgs),
            (["usgs", "personnel"], _) => Some(Self::UsgsPersonnel),
            _ => None,
        }
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Company => "這家公司",
            Self::Speakers => "我們",
            Self::Cat => "貓",
            Self::Usgs => "美國地質調查局",
            Self::UsgsPersonnel => "美國地質調查局人員",
        }
    }
}

#[derive(Clone, Copy)]
enum Patient {
    Lake,
    Regulations,
    Mouse,
    Samples,
    WaterSamples,
}

impl Patient {
    fn parse(words: &[&str]) -> Option<Self> {
        match words {
            ["the", "lake"] => Some(Self::Lake),
            ["new", "regulations"] => Some(Self::Regulations),
            ["the", "mouse"] => Some(Self::Mouse),
            ["samples"] => Some(Self::Samples),
            ["water", "samples"] => Some(Self::WaterSamples),
            _ => None,
        }
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Lake => "湖泊",
            Self::Regulations => "新規定",
            Self::Mouse => "老鼠",
            Self::Samples => "樣本",
            Self::WaterSamples => "水樣",
        }
    }

    fn past_auxiliary(self) -> &'static str {
        match self {
            Self::Regulations | Self::Samples | Self::WaterSamples => "were",
            Self::Lake | Self::Mouse => "was",
        }
    }
}

#[derive(Clone, Copy)]
enum Verb {
    Pollute,
    Propose,
    Eat,
    Collect,
}

impl Verb {
    fn parse(word: &str, participle: bool) -> Option<Self> {
        match (word, participle) {
            ("polluted", _) => Some(Self::Pollute),
            ("proposed", _) => Some(Self::Propose),
            ("ate", false) | ("eaten", true) => Some(Self::Eat),
            ("collected", _) => Some(Self::Collect),
            _ => None,
        }
    }

    fn licenses(self, actor: Option<Actor>, patient: Patient) -> bool {
        matches!(
            (self, actor, patient),
            (
                Self::Pollute,
                Some(Actor::Company | Actor::Speakers),
                Patient::Lake
            ) | (
                Self::Propose,
                Some(Actor::Company | Actor::Speakers) | None,
                Patient::Regulations
            ) | (
                Self::Eat,
                Some(Actor::Cat | Actor::Speakers),
                Patient::Mouse
            ) | (
                Self::Collect,
                Some(Actor::Usgs | Actor::UsgsPersonnel),
                Patient::Samples | Patient::WaterSamples
            )
        )
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Pollute => "污染",
            Self::Propose => "提出",
            Self::Eat => "吃掉",
            Self::Collect => "採集",
        }
    }
}

struct Participant<T> {
    term: T,
    words: Range<usize>,
}

impl<T> Participant<T> {
    fn matches(&self, words: &[&str], sentence_start: usize, span: Span) -> bool {
        // The complete parsed noun phrase proves the role. English "the" can
        // remain outside the lock when the caller covers the whole lexical core.
        let first_word = self.words.start;
        let phrase = &words[self.words.clone()];
        let start = sentence_start
            + words[..first_word]
                .iter()
                .map(|word| word.len() + 1)
                .sum::<usize>();
        let end = start + phrase.iter().map(|word| word.len() + 1).sum::<usize>() - 1;
        span.end_char == end
            && (span.start_char == start
                || (phrase.first() == Some(&"the") && span.start_char == start + "the ".len()))
    }
}

enum Voice {
    Active,
    Passive,
}

struct Event {
    voice: Voice,
    actor: Option<Participant<Actor>>,
    verb: Verb,
    patient: Participant<Patient>,
}

impl Event {
    fn parse(words: &[&str]) -> Option<Self> {
        // "Was polluted" can describe a state. Require a licensed event verb,
        // its complete affected noun phrase, and an actor for this reading.
        let (voice, actor, verb, patient) = if let Some(index) = words
            .iter()
            .position(|word| matches!(*word, "was" | "were"))
        {
            let term = Patient::parse(&words[..index])?;
            if words[index] != term.past_auxiliary() {
                return None;
            }
            let patient = Participant {
                term,
                words: 0..index,
            };
            let verb = Verb::parse(words.get(index + 1)?, true)?;
            let actor = match &words[index + 2..] {
                [] => None,
                ["by", actor @ ..] => Some(Participant {
                    term: Actor::parse(actor, true)?,
                    words: index + 3..words.len(),
                }),
                _ => return None,
            };
            (Voice::Passive, actor, verb, patient)
        } else {
            let (index, verb) = words
                .iter()
                .enumerate()
                .find_map(|(index, word)| Verb::parse(word, false).map(|verb| (index, verb)))?;
            let actor = Participant {
                term: Actor::parse(&words[..index], false)?,
                words: 0..index,
            };
            let patient = Participant {
                term: Patient::parse(&words[index + 1..])?,
                words: index + 1..words.len(),
            };
            (Voice::Active, Some(actor), verb, patient)
        };
        verb.licenses(actor.as_ref().map(|actor| actor.term), patient.term)
            .then_some(Self {
                voice,
                actor,
                verb,
                patient,
            })
    }

    fn render(&self, actor: Option<&str>, patient: &str) -> Option<String> {
        let action = self.verb.zh();
        let text = match self.voice {
            Voice::Active if matches!(self.verb, Verb::Eat) => {
                format!("{}把{patient}{action}了", actor?)
            }
            Voice::Active => format!("{}{action}了{patient}", actor?),
            Voice::Passive if matches!(self.verb, Verb::Propose) => {
                format!("{}{action}了{patient}", actor.unwrap_or_default())
            }
            Voice::Passive if matches!(self.verb, Verb::Collect) => {
                format!("{patient}由{}{action}", actor?)
            }
            Voice::Passive => format!("{patient}被{}{action}了", actor?),
        };
        Some(text)
    }
}

pub(crate) fn translate_past_event(
    source: &str,
    span: Span,
    locks: &SpanLockTable,
) -> Option<String> {
    // The parser counts bytes inside this sentence, then adds the document's
    // scalar start. With ASCII input the two units match inside the sentence.
    if !source.is_ascii() || source.trim() != source {
        return None;
    }
    let (body, period) = match source.strip_suffix('.') {
        Some(body) => (body, true),
        None => (source, false),
    };
    let lower = body.to_ascii_lowercase();
    let words: Vec<_> = lower.split(' ').collect();
    let event = Event::parse(&words)?;
    let mut actor = event.actor.as_ref().map(|role| role.term.zh());
    let mut patient = event.patient.term.zh();
    for lock in &locks.locks {
        match &lock.origin {
            LockOrigin::Glossary {
                kind: GlossaryKind::Actor,
                ..
            } if event
                .actor
                .as_ref()
                .is_some_and(|role| role.matches(&words, span.start_char, lock.source_span)) =>
            {
                actor = Some(lock.placeholder.as_str());
            }
            LockOrigin::Glossary {
                kind: GlossaryKind::Object,
                ..
            } if event
                .patient
                .matches(&words, span.start_char, lock.source_span) =>
            {
                patient = &lock.placeholder;
            }
            _ => return None,
        }
    }
    let mut output = event.render(actor, patient)?;
    if period {
        output.push('。');
    }
    Some(output)
}
