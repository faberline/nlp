//! Past events whose participants can be identified from the whole clause.

#[derive(Clone, Copy)]
enum Actor {
    Company,
    Speakers,
    Cat,
}

impl Actor {
    fn parse(words: &[&str], after_by: bool) -> Option<Self> {
        match (words, after_by) {
            (["the", "company"], _) => Some(Self::Company),
            (["the", "cat"], _) => Some(Self::Cat),
            (["we"], false) | (["us"], true) => Some(Self::Speakers),
            _ => None,
        }
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Company => "這家公司",
            Self::Speakers => "我們",
            Self::Cat => "貓",
        }
    }
}

#[derive(Clone, Copy)]
enum Patient {
    Lake,
    Regulations,
    Mouse,
}

impl Patient {
    fn parse(words: &[&str]) -> Option<Self> {
        match words {
            ["the", "lake"] => Some(Self::Lake),
            ["new", "regulations"] => Some(Self::Regulations),
            ["the", "mouse"] => Some(Self::Mouse),
            _ => None,
        }
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Lake => "湖泊",
            Self::Regulations => "新規定",
            Self::Mouse => "老鼠",
        }
    }

    fn past_auxiliary(self) -> &'static str {
        match self {
            Self::Regulations => "were",
            Self::Lake | Self::Mouse => "was",
        }
    }
}

#[derive(Clone, Copy)]
enum Verb {
    Pollute,
    Propose,
    Eat,
}

impl Verb {
    fn parse(word: &str, participle: bool) -> Option<Self> {
        match (word, participle) {
            ("polluted", _) => Some(Self::Pollute),
            ("proposed", _) => Some(Self::Propose),
            ("ate", false) | ("eaten", true) => Some(Self::Eat),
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
            )
        )
    }

    fn zh(self) -> &'static str {
        match self {
            Self::Pollute => "污染",
            Self::Propose => "提出",
            Self::Eat => "吃掉",
        }
    }
}

enum Voice {
    Active(Actor),
    Passive(Option<Actor>),
}

struct Event {
    voice: Voice,
    verb: Verb,
    patient: Patient,
}

impl Event {
    fn parse(words: &[&str]) -> Option<Self> {
        // "Was polluted" can describe a state. Require a licensed event verb,
        // its complete affected noun phrase, and an actor for this reading.
        let (voice, verb, patient) = if let Some(index) = words
            .iter()
            .position(|word| matches!(*word, "was" | "were"))
        {
            let patient = Patient::parse(&words[..index])?;
            if words[index] != patient.past_auxiliary() {
                return None;
            }
            let verb = Verb::parse(words.get(index + 1)?, true)?;
            let actor = match &words[index + 2..] {
                [] => None,
                ["by", actor @ ..] => Some(Actor::parse(actor, true)?),
                _ => return None,
            };
            (Voice::Passive(actor), verb, patient)
        } else {
            let (index, verb) = words
                .iter()
                .enumerate()
                .find_map(|(index, word)| Verb::parse(word, false).map(|verb| (index, verb)))?;
            let actor = Actor::parse(&words[..index], false)?;
            let patient = Patient::parse(&words[index + 1..])?;
            (Voice::Active(actor), verb, patient)
        };

        let actor = match voice {
            Voice::Active(actor) => Some(actor),
            Voice::Passive(actor) => actor,
        };
        verb.licenses(actor, patient).then_some(Self {
            voice,
            verb,
            patient,
        })
    }

    fn render(self) -> Option<String> {
        let patient = self.patient.zh();
        let action = self.verb.zh();
        let text = match self.voice {
            Voice::Active(actor) if matches!(self.verb, Verb::Eat) => {
                format!("{}把{patient}{action}了", actor.zh())
            }
            Voice::Active(actor) => format!("{}{action}了{patient}", actor.zh()),
            Voice::Passive(actor) if matches!(self.verb, Verb::Propose) => {
                format!("{}{action}了{patient}", actor.map_or("", Actor::zh))
            }
            Voice::Passive(actor) => format!("{patient}被{}{action}了", actor?.zh()),
        };
        Some(text)
    }
}

pub(crate) fn translate_past_event(source: &str) -> Option<String> {
    if !source.is_ascii() || source.trim() != source {
        return None;
    }
    let (body, period) = match source.strip_suffix('.') {
        Some(body) => (body, true),
        None => (source, false),
    };
    let lower = body.to_ascii_lowercase();
    let words: Vec<_> = lower.split(' ').collect();
    let mut output = Event::parse(&words)?.render()?;
    if period {
        output.push('。');
    }
    Some(output)
}
