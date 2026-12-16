//! Translate whole English phrases and active clauses using reviewed senses.
//!
//! A lexical hit alone does not establish a translation. The parser must
//! account for every source word and resolve each sense in its grammatical role.

mod glosses;

use faberline_nlp::{Span, doc::Token, lexicon::en::analyze_en_token};
use glosses::{Gloss, Pos, lookup};

fn unique<T>(mut values: impl Iterator<Item = T>) -> Option<T> {
    let first = values.next()?;
    values.next().is_none().then_some(first)
}

fn accepts(selectors: &str, lemma: &str, class: &str) -> bool {
    selectors
        .split(',')
        .any(|selector| selector == class || selector.strip_prefix('@') == Some(lemma))
}

fn append(chinese: &str, next: &str) -> String {
    let space = if !chinese.is_empty() && next.starts_with(|ch: char| ch.is_ascii_alphanumeric()) {
        " "
    } else {
        ""
    };
    format!("{chinese}{space}{next}")
}

#[derive(Clone, Copy)]
enum Use<'a> {
    Standalone,
    Subject(&'a str),
    Object(&'a str),
}

impl Use<'_> {
    fn licenses(self, noun: Gloss) -> bool {
        match self {
            Self::Standalone => noun.subjects == "-" && noun.objects == "-",
            Self::Subject(verb) => permits_verb(noun.subjects, verb),
            Self::Object(verb) => permits_verb(noun.objects, verb),
        }
    }
}

fn permits_verb(required: &str, verb: &str) -> bool {
    required == "-" || required.split(',').any(|allowed| allowed == verb)
}

struct Nominal {
    chinese: String,
    heads: Vec<Gloss>,
    plural: bool,
}

impl Nominal {
    fn fits(&self, selectors: &str) -> bool {
        self.heads
            .iter()
            .all(|head| accepts(selectors, head.lemma, head.class))
    }
}

fn noun_start<'a>(words: &'a [&'a str]) -> (Option<&'a str>, &'a [&'a str]) {
    match words {
        [
            det @ ("a" | "an" | "the" | "my" | "your" | "our" | "some" | "multiple" | "these"
            | "those"),
            rest @ ..,
        ] => (Some(det), rest),
        _ => (None, words),
    }
}

fn adjective(word: &str, noun: Gloss) -> Option<&'static str> {
    unique(lookup(word, Pos::Adjective).filter(|adj| accepts(adj.objects, noun.lemma, noun.class)))
        .map(|adj| adj.chinese)
}

fn bare_nominal(words: &[&str], usage: Use<'_>) -> Option<Nominal> {
    let (det, body) = noun_start(words);
    for offset in 0..body.len() {
        let form = body[offset..].join(" ");
        let mut candidates = lookup(&form, Pos::Noun)
            .filter(|&noun| usage.licenses(noun))
            .filter_map(|noun| {
                let modifiers = body[..offset]
                    .iter()
                    .map(|word| adjective(word, noun))
                    .collect::<Option<Vec<_>>>()?;
                let plural = form != noun.lemma
                    || matches!(
                        noun.lemma,
                        "data" | "hours of operation" | "lungs" | "statistics"
                    );
                let prefix = match det {
                    None | Some("the") => "",
                    Some("a" | "an") if !plural => "",
                    Some("my") => "我的",
                    Some("your") => "你的",
                    Some("our") => "我們的",
                    Some("some") if plural || matches!(noun.class, "info" | "supply") => "一些",
                    Some("multiple") if plural && noun.class == "format" => "多種",
                    Some("multiple") if plural && noun.class == "text" => "多份",
                    Some("these") if plural => "這些",
                    Some("those") if plural => "那些",
                    _ => return None,
                };
                Some(Nominal {
                    chinese: append(&format!("{prefix}{}", modifiers.concat()), noun.chinese),
                    heads: vec![noun],
                    plural,
                })
            });
        // Prefer a reviewed compound to a reading composed from its words.
        if let Some(first) = candidates.next() {
            return candidates.next().is_none().then_some(first);
        }
    }
    None
}

fn split<'a>(words: &'a [&'a str], word: &str) -> Option<(&'a [&'a str], &'a [&'a str])> {
    let offset = words.iter().position(|&part| part == word)?;
    Some((&words[..offset], &words[offset + 1..]))
}

fn nominal(words: &[&str], usage: Use<'_>) -> Option<Nominal> {
    let plain = bare_nominal(words, usage);
    let linked = if let Some((head, topic)) = split(words, "about")
        && let Some(mut head) = bare_nominal(head, usage)
        && head.fits("@information")
        && let Some(topic) = nominal_list(topic, Use::Standalone)
        && topic.fits("time,info,text,event,abstract")
    {
        head.chinese = format!("{}的{}", topic.chinese, head.chinese);
        Some(head)
    } else {
        None
    };
    unique(
        plain
            .into_iter()
            .chain(linked)
            .chain(coordinated(words, usage)),
    )
}

fn nominal_list(words: &[&str], usage: Use<'_>) -> Option<Nominal> {
    bare_nominal(words, usage).or_else(|| coordinated(words, usage))
}

fn coordinated(words: &[&str], usage: Use<'_>) -> Option<Nominal> {
    let (first, second) = split(words, "and")?;
    let mut first_item = bare_nominal(first, usage)?;
    let next = bare_nominal(second, usage)?;
    let (next_det, next_body) = noun_start(second);
    let (_, first_body) = noun_start(first);
    // A lone first adjective can have shared scope. Do not silently pick one.
    if next_det.is_none()
        && next_body
            .first()
            .is_some_and(|word| lookup(word, Pos::Adjective).next().is_none())
        && first_body.first().is_some_and(|word| {
            next.heads
                .iter()
                .any(|&noun| adjective(word, noun).is_some())
        })
    {
        return None;
    }
    first_item.chinese = format!("{}和{}", first_item.chinese, next.chinese);
    first_item.heads.extend(next.heads);
    first_item.plural = true;
    Some(first_item)
}

struct Actor {
    chinese: String,
    nominal: Option<Nominal>,
    third_singular: bool,
}

impl Actor {
    fn read(words: &[&str], verb: Gloss) -> Option<Self> {
        let pronoun = match words {
            ["i"] => Some(("我", false)),
            ["you"] => Some(("你", false)),
            ["we"] => Some(("我們", false)),
            ["he"] => Some(("他", true)),
            ["she"] => Some(("她", true)),
            _ => None,
        };
        if let Some((chinese, third_singular)) = pronoun {
            return accepts(verb.subjects, "", "human").then(|| Self {
                chinese: chinese.into(),
                nominal: None,
                third_singular,
            });
        }
        let nominal = nominal_list(words, Use::Subject(verb.lemma))?;
        if !nominal.fits(verb.subjects) {
            return None;
        }
        Some(Self {
            chinese: nominal.chinese.clone(),
            third_singular: !nominal.plural,
            nominal: Some(nominal),
        })
    }

    fn fits(&self, verb: Gloss) -> bool {
        self.nominal.as_ref().map_or_else(
            || accepts(verb.subjects, "", "human"),
            |nominal| {
                nominal.fits(verb.subjects)
                    && nominal
                        .heads
                        .iter()
                        .all(|noun| permits_verb(noun.subjects, verb.lemma))
            },
        )
    }
}

#[derive(Clone, Copy)]
enum Agreement {
    Any,
    ThirdSingular,
    Other,
}

#[derive(Clone, Copy)]
struct Mood {
    translation: &'static str,
    negative: bool,
    forms: Agreement,
}

impl Mood {
    const fn auxiliary(translation: &'static str, negative: bool) -> Self {
        Self {
            translation,
            negative,
            forms: Agreement::Any,
        }
    }

    fn command<'a>(words: &'a [&'a str]) -> (Self, &'a [&'a str]) {
        match words {
            ["please", "do", "not", body @ ..] | ["please", "don't", body @ ..] => {
                (Self::auxiliary("請勿", true), body)
            }
            ["do", "not", body @ ..] | ["don't", body @ ..] => {
                (Self::auxiliary("不要", true), body)
            }
            ["please", body @ ..] => (Self::auxiliary("請", false), body),
            _ => (Self::auxiliary("", false), words),
        }
    }

    fn finite<'a>(words: &'a [&'a str]) -> (Self, &'a [&'a str]) {
        let (translation, negative, required, body) = match words {
            ["can", body @ ..] => ("可以", false, Agreement::Any, body),
            ["can't" | "cannot", body @ ..] => ("不能", true, Agreement::Any, body),
            ["must", "not", body @ ..] | ["mustn't", body @ ..] => {
                ("不得", true, Agreement::Any, body)
            }
            ["must", body @ ..] => ("必須", false, Agreement::Any, body),
            ["should", "not", body @ ..] | ["shouldn't", body @ ..] => {
                ("不應該", true, Agreement::Any, body)
            }
            ["should", body @ ..] => ("應該", false, Agreement::Any, body),
            ["will", body @ ..] if body.first() != Some(&"not") => {
                ("會", false, Agreement::Any, body)
            }
            ["do", "not", body @ ..] | ["don't", body @ ..] => ("不", true, Agreement::Other, body),
            ["does", "not", body @ ..] | ["doesn't", body @ ..] => {
                ("不", true, Agreement::ThirdSingular, body)
            }
            _ => return (Self::auxiliary("", false), words),
        };
        (
            Self {
                translation,
                negative,
                forms: required,
            },
            body,
        )
    }
}

fn third_person(surface: &str, verb: Gloss) -> bool {
    let base = verb.lemma;
    if let Some(stem) = base.strip_suffix('y')
        && stem
            .bytes()
            .last()
            .is_some_and(|ch| !b"aeiou".contains(&ch))
    {
        return surface.strip_suffix("ies") == Some(stem);
    }
    let suffix =
        if base.ends_with(['s', 'x', 'z', 'o']) || base.ends_with("ch") || base.ends_with("sh") {
            "es"
        } else {
            "s"
        };
    surface.strip_suffix(suffix) == Some(base)
}

fn action<'a>(words: &'a [&'a str]) -> Option<(&'a str, &'a [&'a str])> {
    let (head, tail) = words.split_first()?;
    Some((head, tail))
}

fn object(words: &[&str], verb: Gloss) -> Option<Nominal> {
    let object = nominal(words, Use::Object(verb.lemma))?;
    // Writing instructions use their established modifier and negation rules.
    if verb.lemma == "use" && object.fits("unit") {
        return None;
    }
    object.fits(verb.objects).then_some(object)
}

fn location(words: &[&str]) -> Option<Nominal> {
    let nominal = bare_nominal(words, Use::Standalone)?;
    nominal.fits("place,@container").then_some(nominal)
}

fn media(words: &[&str]) -> Option<String> {
    let methods = match words {
        [only] => vec![*only],
        [first, "or", rest] => vec![*first, *rest],
        [first, ",", second, ",", "or", last] | [first, ",", second, "or", last] => {
            vec![*first, *second, *last]
        }
        _ => return None,
    };
    let mut methods = methods
        .into_iter()
        .map(|term| unique(lookup(term, Pos::Noun).filter(|entry| entry.class == "medium")))
        .map(|entry| entry.map(|entry| entry.chinese))
        .collect::<Option<Vec<_>>>()?;
    let last = methods.pop()?;
    Some(if methods.is_empty() {
        last.into()
    } else {
        format!("{}或{last}", methods.join("、"))
    })
}

fn submission(verb: Gloss, words: &[&str]) -> Option<String> {
    if let Some((body, channels)) = split(words, "by") {
        let (body, manner) = match body {
            [body @ .., "in", "writing"] => (body, "，以書面方式"),
            _ => (body, "，"),
        };
        let nominal = object(body, verb)?;
        return Some(format!(
            "透過{}{manner}{}",
            media(channels)?,
            append(verb.chinese, &nominal.chinese)
        ));
    }
    let (body, form) = split(words, "in")?;
    let body = object(body, verb)?;
    let manner = if form == ["writing"] {
        "書面方式".to_owned()
    } else {
        let manner = bare_nominal(form, Use::Standalone)?;
        if !manner.fits("format") {
            return None;
        }
        manner.chinese
    };
    Some(format!("以{manner}{}", append(verb.chinese, &body.chinese)))
}

fn predicate(verb: Gloss, words: &[&str], actor: Option<&Actor>, mood: Mood) -> Option<String> {
    if verb.lemma == "stay" {
        let ["in" | "at", place @ ..] = words else {
            return None;
        };
        return Some(format!("{}{}", verb.chinese, location(place)?.chinese));
    }
    if verb.objects == "-" {
        return words.is_empty().then(|| verb.chinese.to_owned());
    }
    if verb.lemma == "submit" && words.iter().any(|word| matches!(*word, "by" | "in")) {
        return submission(verb, words);
    }
    if matches!(verb.lemma, "keep" | "leave")
        && let Some((item, place)) = split(words, "in")
    {
        let item = object(item, verb)?;
        let placement = if verb.lemma == "leave" {
            "留"
        } else {
            verb.chinese
        };
        return Some(format!(
            "把{}{}在{}裡",
            item.chinese,
            placement,
            location(place)?.chinese
        ));
    }
    if !mood.negative
        && matches!(verb.lemma, "collect" | "use")
        && let Some((item, purpose)) = split(words, "to")
    {
        let (purpose_word, purpose_args) = action(purpose)?;
        let purpose = unique(lookup(purpose_word, Pos::Verb).filter_map(|goal| {
            (goal.lemma == purpose_word
                && matches!(goal.lemma, "produce" | "read" | "write" | "save")
                && actor.map_or_else(
                    || accepts(goal.subjects, "", "human"),
                    |actor| actor.fits(goal),
                ))
            .then(|| object(purpose_args, goal).map(|target| append(goal.chinese, &target.chinese)))
            .flatten()
        }))?;
        return Some(format!(
            "{}，以{purpose}",
            append(verb.chinese, &object(item, verb)?.chinese)
        ));
    }
    let object = object(words, verb)?;
    Some(append(verb.chinese, &object.chinese))
}

fn command(words: &[&str]) -> Option<String> {
    let (mood, body) = Mood::command(words);
    let (surface, args) = action(body)?;
    unique(lookup(surface, Pos::Verb).filter_map(|verb| {
        if verb.lemma != surface || !accepts(verb.subjects, "", "human") {
            return None;
        }
        let text = predicate(verb, args, None, mood)?;
        Some(format!("{}{text}", mood.translation))
    }))
}

fn explicit(words: &[&str]) -> Option<String> {
    unique((1..words.len()).flat_map(|offset| {
        let (mood, body) = Mood::finite(&words[offset..]);
        let Some((surface, args)) = action(body) else {
            return Vec::new();
        };
        lookup(surface, Pos::Verb)
            .filter_map(|verb| {
                let actor = Actor::read(&words[..offset], verb)?;
                if (matches!(mood.forms, Agreement::ThirdSingular) && !actor.third_singular)
                    || (matches!(mood.forms, Agreement::Other) && actor.third_singular)
                {
                    return None;
                }
                let grammatical = if mood.translation.is_empty() && actor.third_singular {
                    third_person(surface, verb)
                } else {
                    verb.lemma == surface
                };
                if !grammatical {
                    return None;
                }
                let target = predicate(verb, args, Some(&actor), mood)?;
                Some(format!("{}{}{target}", actor.chinese, mood.translation))
            })
            .collect::<Vec<_>>()
    }))
}

fn nominal_label(words: &[&str]) -> Option<String> {
    if let [word] = words {
        let evidence = analyze_en_token(word);
        if evidence.decided_upos != Some(faberline_nlp::doc::Upos::Noun)
            || lookup(word, Pos::Verb).next().is_some()
        {
            return None;
        }
    }
    nominal(words, Use::Standalone).map(|phrase| phrase.chinese)
}

fn complete_source(source: &str, span: Span, tokens: &[&Token]) -> bool {
    let chars: Vec<_> = source.chars().collect();
    if span.end_char.checked_sub(span.start_char) != Some(chars.len()) {
        return false;
    }
    let mut cursor = span.start_char;
    for token in tokens {
        let from = token.span.start_char;
        let to = token.span.end_char;
        if from < cursor
            || to <= from
            || to > span.end_char
            || !chars[cursor - span.start_char..from - span.start_char]
                .iter()
                .all(|ch| ch.is_ascii_whitespace())
        {
            return false;
        }
        cursor = to;
    }
    cursor == span.end_char
}

pub(crate) fn translate(source: &str, span: Span, tokens: &[&Token]) -> Option<String> {
    let (body, stop) = if let Some(body) = source.strip_suffix('.') {
        (body, "。")
    } else if let Some(body) = source.strip_suffix('!') {
        (body, "！")
    } else {
        (source, "")
    };
    if body.is_empty()
        || !body
            .chars()
            .all(|ch| ch.is_ascii_alphabetic() || matches!(ch, ' ' | '\'' | '’' | '-' | ','))
        || !complete_source(source, span, tokens)
    {
        return None;
    }
    let body = body
        .to_ascii_lowercase()
        .replace('’', "'")
        .replace(',', " , ");
    let words: Vec<_> = body.split_ascii_whitespace().collect();
    let result = unique(
        [command(&words), explicit(&words), nominal_label(&words)]
            .into_iter()
            .flatten(),
    )?;
    Some(format!("{result}{stop}"))
}
