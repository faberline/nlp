//! Complete clauses whose actors, actions, and objects match the public vocabulary.

use std::collections::BTreeMap;
use std::sync::LazyLock;

#[derive(Clone, Copy)]
struct Noun {
    lemma: &'static str,
    class: &'static str,
    target: &'static str,
    plural: bool,
}

#[derive(Clone, Copy)]
struct Verb {
    forms: [&'static str; 4],
    target: &'static str,
    actors: &'static str,
    patients: &'static str,
}

struct Vocabulary {
    nouns: BTreeMap<&'static str, Noun>,
    verbs: Vec<Verb>,
}

fn rows(table: &'static str) -> impl Iterator<Item = &'static str> {
    table
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
}

static VOCABULARY: LazyLock<Vocabulary> = LazyLock::new(|| {
    let nouns = rows(include_str!("public_vocabulary/nouns.tsv"))
        .flat_map(|row| {
            let columns: Vec<_> = row.split('\t').collect();
            let [lemma, plural, class, target, _evidence] = columns[..] else {
                panic!("invalid public English noun row");
            };
            let noun = Noun {
                lemma,
                class,
                target,
                plural: false,
            };
            [
                Some((lemma, noun)),
                (plural != "-").then_some((
                    plural,
                    Noun {
                        plural: true,
                        ..noun
                    },
                )),
            ]
            .into_iter()
            .flatten()
        })
        .collect();
    let verbs = rows(include_str!("public_vocabulary/verbs.tsv"))
        .map(|row| {
            let columns: Vec<_> = row.split('\t').collect();
            let [
                base,
                present,
                past,
                participle,
                target,
                actors,
                patients,
                _evidence,
            ] = columns[..]
            else {
                panic!("invalid public English verb row");
            };
            Verb {
                forms: [base, present, past, participle],
                target,
                actors,
                patients,
            }
        })
        .collect();
    Vocabulary { nouns, verbs }
});

#[derive(Clone)]
struct Phrase {
    noun: Noun,
    prefix: &'static str,
}

impl Phrase {
    fn render(&self) -> String {
        format!("{}{}", self.prefix, self.noun.target)
    }

    fn fits(&self, slots: &str) -> bool {
        slots.split(',').any(|slot| {
            slot == self.noun.class
                || slot
                    .strip_prefix('@')
                    .is_some_and(|lemma| lemma == self.noun.lemma)
        })
    }
}

fn noun_phrase(source: &[&str]) -> Option<Phrase> {
    let (mut prefix, rest) = match source {
        ["the" | "a" | "an", rest @ ..] => ("", rest),
        ["your", rest @ ..] => ("您的", rest),
        ["our", rest @ ..] => ("我們的", rest),
        ["their", rest @ ..] => ("他們的", rest),
        _ => ("", source),
    };
    let noun = *VOCABULARY.nouns.get(rest.join(" ").as_str())?;
    if matches!(source.first(), Some(&("a" | "an"))) {
        if noun.plural {
            return None;
        }
        prefix = match noun.class {
            "text" => "一份",
            "human" => "一位",
            _ => "",
        };
    }
    Some(Phrase { noun, prefix })
}

struct Frame {
    form: usize,
    before: &'static str,
    after: &'static str,
    passive: bool,
    rest_start: usize,
}

fn be_agrees(be: &str, plural: bool, first_person: bool) -> bool {
    if first_person {
        matches!(be, "am" | "was")
    } else {
        matches!((be, plural), ("is" | "was", false) | ("are" | "were", true))
    }
}

fn frames(words: &[&str], plural: bool, first_person: bool) -> Vec<Frame> {
    let mut frames = Vec::new();
    let modal = match words {
        ["must", "not", ..] => Some(("不得", 2)),
        ["must", ..] => Some(("必須", 1)),
        ["can", "not", ..] => None,
        ["can", ..] => Some(("可以", 1)),
        ["will", "not", ..] => Some(("不會", 2)),
        ["will", ..] => Some(("將", 1)),
        _ => None,
    };
    if let Some((before, start)) = modal {
        let passive = words.get(start) == Some(&"be");
        frames.push(Frame {
            form: if passive { 3 } else { 0 },
            before,
            after: "",
            passive,
            rest_start: start + usize::from(passive),
        });
        return frames;
    }
    match words {
        [be, ..] if be_agrees(be, plural, first_person) => frames.push(Frame {
            form: 3,
            before: if matches!(*be, "was" | "were") {
                "已"
            } else {
                ""
            },
            after: "",
            passive: true,
            rest_start: 1,
        }),
        ["does", "not", ..] if !plural => frames.push(Frame {
            form: 0,
            before: "不",
            after: "",
            passive: false,
            rest_start: 2,
        }),
        ["do", "not", ..] if plural => frames.push(Frame {
            form: 0,
            before: "不",
            after: "",
            passive: false,
            rest_start: 2,
        }),
        _ => {
            frames.push(Frame {
                form: usize::from(!plural),
                before: "",
                after: "",
                passive: false,
                rest_start: 0,
            });
            frames.push(Frame {
                form: 2,
                before: "",
                after: "了",
                passive: false,
                rest_start: 0,
            });
        }
    }
    frames
}

#[derive(Clone)]
struct Object {
    text: String,
    method: String,
    location: Option<String>,
}

impl Object {
    fn render(&self, verb: &Verb, completion: &str) -> String {
        if let Some(location) = &self.location {
            let action = match verb.forms[0] {
                "keep" => "存放",
                _ => "留",
            };
            format!("把{}{action}{completion}在{location}裡", self.text)
        } else {
            format!("{}{}{completion}{}", self.method, verb.target, self.text)
        }
    }
}

fn object(words: &[&str], verb: &Verb) -> Option<Object> {
    let slots = verb.patients;
    if slots == "-" {
        return words.is_empty().then(|| Object {
            text: String::new(),
            method: String::new(),
            location: None,
        });
    }

    let resolve = |words| {
        noun_phrase(words)
            .filter(|noun| noun.fits(slots))
            .map(|noun| noun.render())
    };
    if let Some(text) = resolve(words) {
        return Some(Object {
            text,
            method: String::new(),
            location: None,
        });
    }
    if let Some(conjunction) = words.iter().position(|word| *word == "and")
        && !words.contains(&"by")
    {
        let first = resolve(&words[..conjunction])?;
        let second = resolve(&words[conjunction + 1..])?;
        return Some(Object {
            text: format!("{first}和{second}"),
            method: String::new(),
            location: None,
        });
    }
    let split = words.iter().position(|word| matches!(*word, "by" | "in"))?;
    let text = resolve(&words[..split])?;
    if let ["in", location @ ..] = &words[split..] {
        let slots = match verb.forms[0] {
            "keep" => "@waterproof container",
            "leave" => "@canyon",
            _ => "",
        };
        if !slots.is_empty() {
            let location = noun_phrase(location)
                .filter(|place| place.fits(slots))?
                .render();
            return Some(Object {
                text,
                method: String::new(),
                location: Some(location),
            });
        }
    }
    let method = adverbial(&words[split..], verb)?;
    Some(Object {
        text,
        method,
        location: None,
    })
}

fn adverbial(words: &[&str], verb: &Verb) -> Option<String> {
    match words {
        ["by", media @ ..] => method_phrase(media),
        ["in", "writing", "by", media @ ..] if verb.forms[0] == "submit" => {
            Some(format!("以書面{}", method_phrase(media)?))
        }
        ["in", manner @ ..] if verb.forms[0] == "submit" => {
            let manner = noun_phrase(manner)?;
            manner
                .fits("manner")
                .then(|| format!("以{}", manner.render()))
        }
        _ => None,
    }
}

fn method_phrase(words: &[&str]) -> Option<String> {
    let resolve = |words| {
        let method = noun_phrase(words)?;
        (method.fits("medium") && method.prefix.is_empty()).then(|| method.render())
    };
    if let Some(text) = resolve(words) {
        return Some(format!("透過{text}"));
    }
    let (before_last, last) = words.split_at(words.iter().position(|word| *word == "or")?);
    let last = resolve(&last[1..])?;
    let Some(&",") = before_last.last() else {
        let first = resolve(before_last)?;
        return Some(format!("透過{first}或{last}"));
    };
    let all = before_last[..before_last.len() - 1]
        .split(|word| *word == ",")
        .map(resolve)
        .collect::<Option<Vec<_>>>()?;
    if all.len() < 2 {
        return None;
    }
    let before = all.join("、");
    Some(format!("透過{before}或{last}"))
}

fn active(verb: &Verb, actor: &Phrase, words: &[&str], frame: &Frame) -> Option<String> {
    if !actor.fits(verb.actors) {
        return None;
    }
    let object = object(words, verb)?;
    Some(format!(
        "{}{}{}",
        actor.render(),
        frame.before,
        object.render(verb, frame.after)
    ))
}

fn passive(verb: &Verb, patient: &Phrase, words: &[&str], frame: &Frame) -> Option<String> {
    if !patient.fits(verb.patients) {
        return None;
    }
    let tail = match words {
        // An actorless be + participle can describe a state. A supported
        // modal is enough to establish the action reading in this route.
        [] if matches!(frame.before, "" | "已") => return None,
        [] => String::new(),
        ["by", words @ ..] => {
            if let Some(actor) = noun_phrase(words).filter(|actor| actor.fits(verb.actors)) {
                if frame.before == "已" {
                    return Some(format!(
                        "{}已{}{}",
                        actor.render(),
                        verb.target,
                        patient.render()
                    ));
                }
                format!("由{}", actor.render())
            } else {
                method_phrase(words)?
            }
        }
        _ => return None,
    };
    Some(format!(
        "{}{}{tail}{}",
        patient.render(),
        frame.before,
        verb.target
    ))
}

fn imperative<'a>(words: &'a [&str]) -> impl Iterator<Item = String> + 'a {
    let (before, words) = match words {
        ["please", "do", "not", rest @ ..] | ["do", "not", rest @ ..] => ("請勿", rest),
        ["please", rest @ ..] => ("請", rest),
        _ => ("", words),
    };
    VOCABULARY.verbs.iter().filter_map(move |verb| {
        let [first, rest @ ..] = words else {
            return None;
        };
        if verb.forms[0] != *first
            || verb.patients == "-"
            || !verb.actors.split(',').any(|slot| slot == "human")
        {
            return None;
        }
        let object = object(rest, verb)?;
        Some(format!("{before}{}", object.render(verb, "")))
    })
}

fn subject(words: &[&str]) -> Option<Phrase> {
    let (target, plural) = match words {
        ["you"] => ("您", true),
        ["i"] => ("我", true),
        ["we"] => ("我們", true),
        ["they"] => ("他們", true),
        _ => return noun_phrase(words),
    };
    Some(Phrase {
        noun: Noun {
            lemma: "",
            class: "human",
            target,
            plural,
        },
        prefix: "",
    })
}

fn finite(words: &[&str], split: usize) -> Vec<String> {
    let Some(subject) = subject(&words[..split]) else {
        return Vec::new();
    };
    let predicate = &words[split..];
    let mut found = Vec::new();
    for frame in frames(predicate, subject.noun.plural, words[..split] == ["i"]) {
        let Some((&source_verb, remainder)) = predicate
            .get(frame.rest_start..)
            .and_then(<[_]>::split_first)
        else {
            continue;
        };
        for verb in &VOCABULARY.verbs {
            if verb.forms[frame.form] != source_verb {
                continue;
            }
            let translation = if frame.passive {
                passive(verb, &subject, remainder, &frame)
            } else {
                active(verb, &subject, remainder, &frame)
            };
            found.extend(translation);
        }
    }
    found
}

pub(crate) fn translate(source: &str) -> Option<String> {
    let source = source.trim();
    let (body, end) = source
        .strip_suffix('.')
        .map_or((source, ""), |body| (body, "。"));
    // A comma is accepted only when fully consumed in a list of methods.
    if !body
        .bytes()
        .all(|byte| byte.is_ascii_alphabetic() || matches!(byte, b' ' | b'-' | b','))
    {
        return None;
    }
    // Unknown capitalized mid-sentence words may be names. FOIA and "I"
    // have their own lexical entries.
    if body
        .split_ascii_whitespace()
        .enumerate()
        .any(|(index, word)| {
            !matches!(word.trim_end_matches(','), "FOIA" | "I")
                && word.bytes().enumerate().any(|(position, byte)| {
                    byte.is_ascii_uppercase() && (index != 0 || position != 0)
                })
        })
    {
        return None;
    }
    let lower = body.to_ascii_lowercase().replace(',', " , ");
    let words: Vec<_> = lower.split_ascii_whitespace().collect();
    if words.len() > 24 {
        return None;
    }
    let mut candidates =
        imperative(&words).chain((1..words.len()).flat_map(|split| finite(&words, split)));
    let first = candidates.next()?;
    candidates
        .all(|candidate| candidate == first)
        .then(|| format!("{first}{end}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binds_roles_in_recombined_active_and_passive_clauses() {
        assert_eq!(
            translate("The applicant will submit the form.").as_deref(),
            Some("申請人將送交表單。")
        );
        assert_eq!(
            translate("The forms must be submitted by the applicants.").as_deref(),
            Some("表單必須由申請人送交。")
        );
        assert_eq!(
            translate("I was contacted by the applicant.").as_deref(),
            Some("申請人已聯絡我。")
        );
        assert_eq!(translate("I were contacted by the applicant."), None);
        assert_eq!(translate("The lake was polluted."), None);
        assert_eq!(
            translate("The forms must be submitted by the report."),
            None
        );
    }

    #[test]
    fn accepts_complete_method_lists_and_rejects_unknown_scope() {
        assert_eq!(
            translate("The forms must be submitted by email, mail, or fax.").as_deref(),
            Some("表單必須透過電子郵件、郵寄或傳真送交。")
        );
        assert_eq!(translate("The forms must be submitted by noon."), None);
        assert_eq!(translate("The forms must be submitted by the Chair."), None);
        assert_eq!(
            translate("Leave the trip plan visible in your vehicle."),
            None
        );
        assert_eq!(translate("Do not use headings and subheadings."), None);
    }

    #[test]
    fn keeps_explicit_indefinite_document_scope() {
        assert_eq!(
            translate("The applicant can submit a form.").as_deref(),
            Some("申請人可以送交一份表單。")
        );
        assert_eq!(translate("The applicant can submit a forms."), None);
    }
}
