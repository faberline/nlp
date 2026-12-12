//! Compose complete active English clauses with a bounded bilingual vocabulary.
//!
//! The English dependency analyzer can choose a nominal as the root of an
//! imperative or a modal clause. Here the source tokens establish the span.
//! Word order, inflection and the verb's arguments establish the reading.

mod vocabulary;

use faberline_nlp::{Span, doc::Token};
use vocabulary::{Class, adjective, noun};

struct Phrase {
    text: String,
    classes: Vec<Class>,
    plural: bool,
}

impl Phrase {
    fn all(&self, allowed: &[Class]) -> bool {
        self.classes.iter().all(|class| allowed.contains(class))
    }
}

fn nominal(words: &[&str]) -> Option<Phrase> {
    // The two noun complements attach only to heads that license them.
    for (marker, class, prefix) in [
        ("of", Class::Description, "對"),
        ("about", Class::Information, ""),
    ] {
        if let Some((left, right)) = split_word(words, marker)
            && let Some(mut head) = simple_nominal(left)
            && head.all(&[class])
        {
            let complement = nominal_list(right)?;
            let allowed = match class {
                Class::Description => &[Class::Document, Class::Information][..],
                _ => &[Class::Time, Class::Document, Class::Information][..],
            };
            if !complement.all(allowed) {
                return None;
            }
            head.text = format!("{prefix}{}的{}", complement.text, head.text);
            return Some(head);
        }
    }
    nominal_list(words)
}

fn nominal_list(words: &[&str]) -> Option<Phrase> {
    for (marker, joiner) in [("and", "和"), ("or", "或")] {
        if let Some((left, right)) = split_word(words, marker) {
            let mut first = simple_nominal(left)?;
            let last = simple_nominal(right)?;
            // Do not choose whether an adjective scopes over both heads.
            if adjective_applies_to(left, &last) {
                return None;
            }
            first.classes.extend(last.classes);
            first.plural = marker == "and" || (first.plural && last.plural);
            first.text = format!("{}{joiner}{}", first.text, last.text);
            return Some(first);
        }
    }
    simple_nominal(words)
}

fn adjective_applies_to(first: &[&str], other: &Phrase) -> bool {
    let (_, content) = determiner(first);
    content.first().is_some_and(|word| {
        other
            .classes
            .iter()
            .any(|&class| adjective(word, class).is_some())
    })
}

fn determiner<'a>(words: &'a [&'a str]) -> (Option<&'a str>, &'a [&'a str]) {
    match words {
        [
            det @ ("a" | "an" | "the" | "this" | "that" | "these" | "those" | "multiple" | "many"
            | "some" | "your" | "our" | "my"),
            tail @ ..,
        ] => (Some(det), tail),
        _ => (None, words),
    }
}

fn simple_nominal(words: &[&str]) -> Option<Phrase> {
    let (determiner, words) = determiner(words);
    let (words, requested) = match words {
        [record @ ("record" | "records"), "requested"] => (std::slice::from_ref(record), true),
        _ => (words, false),
    };
    let surface = words.join(" ");
    let (entry, plural, modifier) = if let Some((entry, plural)) = noun(&surface) {
        (entry, plural, "")
    } else {
        let (modifier, rest) = words.split_first()?;
        let (entry, plural) = noun(&rest.join(" "))?;
        (entry, plural, adjective(modifier, entry.class)?)
    };
    let possessive_or_quantity = match determiner {
        Some("a" | "an") if !plural && !entry.unit.is_empty() => format!("一{}", entry.unit),
        Some("a" | "an") if !plural && entry.class == Class::Description => String::new(),
        Some("this" | "that") if !plural && !entry.unit.is_empty() => {
            let pointer = if determiner == Some("this") {
                "這"
            } else {
                "那"
            };
            format!("{pointer}{}", entry.unit)
        }
        Some("these") if plural => "這些".into(),
        Some("those") if plural => "那些".into(),
        Some("multiple") if plural && !entry.unit.is_empty() => format!("多{}", entry.unit),
        Some("many") if plural => "許多".into(),
        Some("some") if plural || entry.unit.is_empty() => "一些".into(),
        Some("your") => "你的".into(),
        Some("our") => "我們的".into(),
        Some("my") => "我的".into(),
        Some("the") | None => String::new(),
        _ => return None,
    };
    let relative = if requested { "所申請" } else { "" };
    let space = if !possessive_or_quantity.is_empty()
        && entry.chinese.starts_with(|ch: char| ch.is_ascii())
    {
        " "
    } else {
        ""
    };
    Some(Phrase {
        text: format!(
            "{possessive_or_quantity}{space}{modifier}{relative}{}",
            entry.chinese
        ),
        classes: vec![entry.class],
        plural,
    })
}

fn split_word<'a>(words: &'a [&'a str], marker: &str) -> Option<(&'a [&'a str], &'a [&'a str])> {
    let index = words.iter().position(|word| *word == marker)?;
    Some((&words[..index], &words[index + 1..]))
}

struct Subject {
    text: String,
    third_singular: bool,
    classes: Vec<Class>,
}

impl Subject {
    fn parse(words: &[&str]) -> Option<Self> {
        let pronoun = match words {
            ["i"] => Some(("我", false)),
            ["we"] => Some(("我們", false)),
            ["you"] => Some(("你", false)),
            ["he"] => Some(("他", true)),
            ["she"] => Some(("她", true)),
            _ => None,
        };
        if let Some((text, third_singular)) = pronoun {
            return Some(Self {
                text: text.into(),
                third_singular,
                classes: vec![Class::Person],
            });
        }
        if words.contains(&"or") {
            return None;
        }
        let phrase = nominal_list(words)?;
        Some(Self {
            text: phrase.text,
            third_singular: !phrase.plural,
            classes: phrase.classes,
        })
    }
}

#[derive(Clone, Copy)]
struct Form {
    prefix: &'static str,
    third_singular: bool,
    negative: bool,
}

impl Form {
    const fn base(prefix: &'static str, negative: bool) -> Self {
        Self {
            prefix,
            third_singular: false,
            negative,
        }
    }

    fn imperative<'a>(words: &'a [&'a str]) -> (Self, &'a [&'a str]) {
        match words {
            ["please", "do", "not", rest @ ..] | ["please", "don't", rest @ ..] => {
                (Self::base("請勿", true), rest)
            }
            ["do", "not", rest @ ..] | ["don't", rest @ ..] => (Self::base("不要", true), rest),
            ["never", rest @ ..] => (Self::base("絕不要", true), rest),
            ["please", rest @ ..] => (Self::base("請", false), rest),
            _ => (Self::base("", false), words),
        }
    }

    fn finite<'a>(actor: &Subject, words: &'a [&'a str]) -> Option<(Self, &'a [&'a str])> {
        let (prefix, negative, rest) = match words {
            ["cannot" | "can't", rest @ ..] => ("不能", true, rest),
            ["can", rest @ ..] => (
                if actor.classes == [Class::Person] {
                    "可以"
                } else {
                    "可"
                },
                false,
                rest,
            ),
            ["must", "not", rest @ ..] | ["mustn't", rest @ ..] => ("不得", true, rest),
            ["must", rest @ ..] => ("必須", false, rest),
            ["should", "not", rest @ ..] | ["shouldn't", rest @ ..] => ("不應該", true, rest),
            ["should", rest @ ..] => ("應該", false, rest),
            // A negative “will” can express refusal or a prediction.
            ["will", "not", ..] | ["won't", ..] => return None,
            ["will", rest @ ..] => ("會", false, rest),
            ["might", "not", rest @ ..] => ("可能不會", true, rest),
            ["might", rest @ ..] => ("可能會", false, rest),
            ["do", "not", rest @ ..] | ["don't", rest @ ..] if !actor.third_singular => {
                ("不", true, rest)
            }
            ["does", "not", rest @ ..] | ["doesn't", rest @ ..] if actor.third_singular => {
                ("不", true, rest)
            }
            _ => {
                return Some((
                    Self {
                        third_singular: actor.third_singular,
                        ..Self::base("", false)
                    },
                    words,
                ));
            }
        };
        // A separate “can not” may also mean that not acting is possible.
        if rest.first() == Some(&"not") {
            return None;
        }
        Some((Self::base(prefix, negative), rest))
    }
}

#[derive(Clone, Copy)]
enum Verb {
    Carry,
    Check,
    Close,
    Collect,
    Download,
    Include,
    Keep,
    Leave,
    Open,
    Produce,
    Provide,
    Read,
    Save,
    Sign,
    Stay,
    Submit,
    Use,
    View,
}

impl Verb {
    fn parse(word: &str, third_singular: bool) -> Option<Self> {
        let base = match (word, third_singular) {
            ("carries", true) => "carry",
            (_, true) => word.strip_suffix('s')?,
            (_, false) => word,
        };
        Some(match base {
            "carry" if !third_singular || word == "carries" => Self::Carry,
            "check" => Self::Check,
            "close" => Self::Close,
            "collect" => Self::Collect,
            "download" => Self::Download,
            "include" => Self::Include,
            "keep" => Self::Keep,
            "leave" => Self::Leave,
            "open" => Self::Open,
            "produce" => Self::Produce,
            "provide" => Self::Provide,
            "read" => Self::Read,
            "save" => Self::Save,
            "sign" => Self::Sign,
            "stay" => Self::Stay,
            "submit" => Self::Submit,
            "use" => Self::Use,
            "view" => Self::View,
            _ => return None,
        })
    }

    fn licenses_subject(self, actor: &Subject) -> bool {
        actor.classes.iter().all(|class| match class {
            Class::Person | Class::Organization => true,
            Class::Document | Class::Request | Class::Information => matches!(self, Self::Include),
            _ => false,
        })
    }

    fn direct(self, object: &Phrase) -> Option<&'static str> {
        use Class::*;
        let (text, classes): (&str, &[Class]) = match self {
            Self::Carry => ("攜帶", &[Equipment, Document, Container]),
            Self::Check => ("檢查", &[Equipment, Document, Information]),
            Self::Close if object.all(&[Opening]) => ("關上", &[Opening]),
            Self::Close => ("關閉", &[Document]),
            Self::Collect => ("蒐集", &[Information, Document, Statistics]),
            Self::Download => ("下載", &[Information, Document, Statistics]),
            Self::Include => ("包含", &[Description, Document, Information]),
            Self::Keep => ("保留", &[Document, Request, Information]),
            Self::Leave => ("留下", &[Document, Equipment]),
            Self::Open => ("打開", &[Opening, Document]),
            Self::Produce => ("編製", &[Statistics]),
            Self::Provide => ("提供", &[Document, Information, Equipment, Paper]),
            Self::Read => ("閱讀", &[Document, Information]),
            Self::Save => ("儲存", &[Document, Information]),
            Self::Sign => ("簽署", &[Document]),
            Self::Submit => ("送交", &[Request, Document]),
            Self::Use => ("使用", &[Document, Equipment, Information, Paper]),
            Self::View => ("查看", &[Document, Information, Statistics]),
            Self::Stay => return None,
        };
        object.all(classes).then_some(text)
    }
}

fn location(source: &[&str]) -> Option<Phrase> {
    let result = nominal(source)?;
    result
        .all(&[Class::Place, Class::Container])
        .then_some(result)
}

fn stay(words: &[&str], negative: bool) -> Option<String> {
    match words {
        ["away", "from", rest @ ..] => {
            let place = nominal(rest)?;
            place
                .all(&[Class::Opening, Class::Place])
                .then(|| format!("遠離{}", place.text))
        }
        ["off", rest @ ..] if !negative => Some(format!("不要待在{}上", location(rest)?.text)),
        ["in" | "at" | "on", rest @ ..] => Some(format!("留在{}", location(rest)?.text)),
        ["indoors"] => Some("留在室內".into()),
        ["outside" | "outdoors"] => Some("留在戶外".into()),
        _ => None,
    }
}

fn media(words: &[&str]) -> Option<String> {
    let names = match words {
        [one] => vec![*one],
        [one, "or", two] => vec![*one, *two],
        [one, ",", two, ",", "or", three] | [one, ",", two, "or", three] => {
            vec![*one, *two, *three]
        }
        _ => return None,
    };
    let mut translated = names
        .into_iter()
        .map(|word| {
            let (entry, _) = noun(word)?;
            (entry.class == Class::Medium).then_some(entry.chinese)
        })
        .collect::<Option<Vec<_>>>()?;
    let last = translated.pop()?;
    Some(if translated.is_empty() {
        last.into()
    } else {
        format!("{}或{last}", translated.join("、"))
    })
}

fn with_submission_details(words: &[&str]) -> Option<String> {
    if let Some((object, routes)) = split_word(words, "by") {
        let (object, written) = match object {
            [object @ .., "in", "writing"] => (object, true),
            _ => (object, false),
        };
        let object = nominal(object)?;
        let verb = Verb::Submit.direct(&object)?;
        let media = media(routes)?;
        return Some(if written {
            format!("透過{media}，以書面方式{verb}{}", object.text)
        } else {
            format!("以{media}方式{verb}{}", object.text)
        });
    }
    let (object, format) = split_word(words, "in")?;
    let object = nominal(object)?;
    let verb = Verb::Submit.direct(&object)?;
    if format == ["writing"] {
        return Some(format!("以書面方式{verb}{}", object.text));
    }
    let formats = nominal(format)?;
    if !formats.all(&[Class::Format]) {
        return None;
    }
    Some(format!("以{}{verb}{}", formats.text, object.text))
}

fn action(verb: Verb, words: &[&str], negative: bool) -> Option<String> {
    match verb {
        Verb::Stay => return stay(words, negative),
        Verb::Submit if words.contains(&"by") || words.contains(&"in") => {
            return with_submission_details(words);
        }
        Verb::Keep | Verb::Leave => {
            if let Some((object, place)) = split_word(words, "in") {
                let object = nominal(object)?;
                let place = location(place)?;
                let allowed = [Class::Document, Class::Equipment, Class::Request];
                if !object.all(&allowed) {
                    return None;
                }
                return Some(match verb {
                    Verb::Keep => format!("把{}放在{}裡保存", object.text, place.text),
                    _ => format!("把{}留在{}裡", object.text, place.text),
                });
            }
        }
        _ => {}
    }
    let object = nominal(words)?;
    Some(format!("{}{}", verb.direct(&object)?, object.text))
}

fn predicate(words: &[&str], form: Form, subject: Option<&Subject>) -> Option<String> {
    let (head, remaining) = words.split_first()?;
    let verb = Verb::parse(head, form.third_singular)?;
    if subject.is_some_and(|actor| !verb.licenses_subject(actor)) {
        return None;
    }
    let result = if !form.negative
        && let Some((args, purpose)) = split_word(remaining, "to")
        && matches!(verb, Verb::Collect | Verb::Use)
    {
        let (verb2, args2) = purpose.split_first()?;
        let purpose = Verb::parse(verb2, false)?;
        if !matches!(purpose, Verb::Produce | Verb::Read | Verb::View) {
            return None;
        }
        format!(
            "{}，以{}",
            action(verb, args, false)?,
            action(purpose, args2, false)?
        )
    } else {
        action(verb, remaining, form.negative)?
    };
    Some(format!("{}{result}", form.prefix))
}

fn clause(words: &[&str]) -> Option<String> {
    let (form, remainder) = Form::imperative(words);
    let implicit = predicate(remainder, form, None);
    let mut explicit = (1..words.len()).filter_map(|split| {
        let actor = Subject::parse(&words[..split])?;
        let (form, predicate_words) = Form::finite(&actor, &words[split..])?;
        Some(format!(
            "{}{}",
            actor.text,
            predicate(predicate_words, form, Some(&actor))?
        ))
    });
    let first = explicit.next();
    if explicit.next().is_some() || (implicit.is_some() && first.is_some()) {
        return None;
    }
    implicit.or(first)
}

fn imperative(words: &[&str]) -> Option<String> {
    let (form, remainder) = Form::imperative(words);
    predicate(remainder, form, None)
}

fn covered_source(source: &str, span: Span, tokens: &[&Token]) -> bool {
    let chars: Vec<_> = source.chars().collect();
    if span.end_char.checked_sub(span.start_char) != Some(chars.len()) {
        return false;
    }
    let mut at = span.start_char;
    for token in tokens {
        if token.span.start_char < at
            || token.span.start_char >= token.span.end_char
            || token.span.end_char > span.end_char
            || !chars[at - span.start_char..token.span.start_char - span.start_char]
                .iter()
                .all(|ch| ch.is_ascii_whitespace())
        {
            return false;
        }
        at = token.span.end_char;
    }
    at == span.end_char
}

pub(crate) fn translate_finite_clause(
    source: &str,
    span: Span,
    tokens: &[&Token],
) -> Option<String> {
    let (body, ending) = match source.strip_suffix('.') {
        Some(body) => (body, "。"),
        None => (source.strip_suffix('!')?, "！"),
    };
    if !body
        .chars()
        .all(|ch| ch.is_ascii_alphabetic() || matches!(ch, ' ' | ',' | '\'' | '’'))
        || !covered_source(source, span, tokens)
    {
        return None;
    }
    let body = body
        .to_ascii_lowercase()
        .replace('’', "'")
        .replace(',', " , ");
    let words: Vec<_> = body.split_ascii_whitespace().collect();
    let text = if let Some(index) = words.windows(2).position(|pair| pair == [",", "and"]) {
        // A document can give two independent commands in one sentence.
        // Explicit subjects or extra clause material require a separate rule.
        let first = imperative(&words[..index])?;
        let last = imperative(&words[index + 2..])?;
        format!("{first}，也{last}")
    } else {
        clause(&words)?
    };
    Some(format!("{text}{ending}"))
}
