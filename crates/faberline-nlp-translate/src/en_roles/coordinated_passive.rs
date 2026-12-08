//! Source proof for passive actions that share a written subject and auxiliary.

mod procedure;
mod shared_complement;

use faberline_nlp::{Span, doc::Upos};

pub(super) use procedure::render as render_procedure;
pub(super) use shared_complement::render as render_shared_complement;

use super::{
    Agreement, RoleAdjunct, RoleAdjunctKind, RoleMode, RoleVoice, Word, by_role, envelope,
    event_time::{CalendarDate, calendar_date},
    inflected, nominal, passive_tail, predicate, tokenize,
};

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PassiveHead {
    pub end: usize,
    pub lemma: String,
    pub mode: RoleMode,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Attachment {
    Receipt(Receipt),
    ReceiptWindow {
        span: Span,
        business_days: u32,
        received: Span,
    },
    Materials(Span),
    Site {
        location: Span,
        purchased_from: Span,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Receipt {
    pub recipient: Span,
    pub relative_subject: Span,
    pub predicate: Span,
    pub object: Span,
    pub time: Span,
    pub date: CalendarDate,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Event {
    pub predicate: Span,
    pub lemma: String,
    pub actor: Option<Span>,
    pub adjuncts: Vec<RoleAdjunct>,
    pub attachment: Option<Attachment>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Series {
    pub patient: Span,
    pub mode: RoleMode,
    pub first: Event,
    pub coordinated: Vec<(Span, Event)>,
}

pub(super) fn written_head(
    words: &[Word<'_>],
    start: usize,
    agreement: Agreement,
) -> Option<PassiveHead> {
    if let Some(action) = predicate(words, start, agreement, false) {
        return (action.voice == RoleVoice::Passive && !action.negative).then_some(PassiveHead {
            end: action.end,
            lemma: action.lemma,
            mode: action.mode,
        });
    }

    // These inflections can lack a verb lemma in the general lexicon. Only
    // recover them where the source provides a passive auxiliary and a tail.
    let [auxiliary, action, _, ..] = words.get(start..)? else {
        return None;
    };
    let mode = match (auxiliary.lower.as_str(), agreement) {
        ("is", Agreement::Singular | Agreement::Unknown)
        | ("are", Agreement::Other | Agreement::Unknown) => RoleMode::Present,
        ("was", Agreement::Singular | Agreement::Unknown)
        | ("were", Agreement::Other | Agreement::Unknown) => RoleMode::Past,
        _ => return None,
    };
    let lemma = irregular(action)?;
    Some(PassiveHead {
        end: start + 2,
        lemma: lemma.to_owned(),
        mode,
    })
}

fn irregular(word: &Word<'_>) -> Option<&'static str> {
    match word.lower.as_str() {
        "built" => Some("build"),
        "sent" => Some("send"),
        _ => None,
    }
}

fn participle(word: &Word<'_>) -> Option<String> {
    if word.possessive {
        return None;
    }
    inflected(word, true).or_else(|| irregular(word).map(str::to_owned))
}

/// A complete by-phrase may specify a person, means, or deadline. Bare
/// capitalization never supplies the missing evidence that a noun is a person.
pub(super) fn actor(words: &[Word<'_>]) -> Option<Span> {
    if let Some((actor, _)) = by_role(words) {
        return actor;
    }
    let [by, group @ ..] = words else {
        return None;
    };
    if by.lower != "by" {
        return None;
    }
    let occupation = nominal(group)?.head;
    matches!(occupation, "architect" | "artisan").then(|| envelope(group))
}

pub(super) fn analyze(source: &str) -> Option<Series> {
    if !source.ends_with('.')
        || !source
            .as_bytes()
            .windows(3)
            .any(|word| word.eq_ignore_ascii_case(b"and"))
    {
        return None;
    }
    let words = tokenize(source)?;
    let cuts: Vec<_> = words
        .iter()
        .enumerate()
        .filter_map(|(at, word)| {
            let (link, action) = match word.lower.as_str() {
                "," if words.get(at + 1)?.lower == "and" => (at + 1, at + 2),
                "," => (at, at + 1),
                "and" if at == 0 || words[at - 1].lower != "," => (at, at + 1),
                _ => return None,
            };
            Some((at, link, action, participle(words.get(action)?)?))
        })
        .collect();
    let (first_end, ..) = cuts.first()?;
    let (_, last_link, _, _) = cuts.last()?;
    if words[*last_link].lower != "and"
        || cuts[..cuts.len() - 1]
            .iter()
            .any(|(_, link, _, _)| words[*link].lower != ",")
    {
        return None;
    }

    let left = &words[..*first_end];
    let mut candidates = (1..left.len()).filter_map(|at| {
        let patient = nominal(&left[..at])?;
        let head = written_head(left, at, patient.agreement)?;
        let action = event(left, at, head.end, head.lemma)?;
        // Avoid treating an adjective with no event evidence as an earlier
        // passive action solely because a later participle is coordinated.
        if action.actor.is_none()
            && action.adjuncts.is_empty()
            && action.attachment.is_none()
            && head.mode != RoleMode::Must
            && left[head.end - 1].is(Upos::Adj)
        {
            return None;
        }
        Some((envelope(&left[..at]), head.mode, action))
    });
    let (patient, mode, first) = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }

    let mut coordinated = Vec::with_capacity(cuts.len());
    for (index, (_, link, start, lemma)) in cuts.iter().enumerate() {
        let end = cuts.get(index + 1).map_or(words.len(), |cut| cut.0);
        let action = event(words.get(..end)?, *start, start + 1, lemma.clone())?;
        coordinated.push((words[*link].span, action));
    }
    Some(Series {
        patient,
        mode,
        first,
        coordinated,
    })
}

fn event(words: &[Word<'_>], start: usize, end: usize, lemma: String) -> Option<Event> {
    let tail = words.get(end..)?;
    let predicate = envelope(words.get(start..end)?);
    let (tail, attachment) = attached(tail, &words[end - 1], &lemma)?;
    let lemma = if matches!(attachment, Some(Attachment::Site { .. })) {
        "site".to_owned()
    } else {
        lemma
    };
    let (actor, adjuncts) = if let Some(method) = written_method(tail) {
        (None, vec![method])
    } else if let Some(roles) = passive_tail(tail) {
        (roles.actor, roles.adjuncts)
    } else {
        (Some(actor(tail)?), Vec::new())
    };
    Some(Event {
        predicate,
        lemma,
        actor,
        adjuncts,
        attachment,
    })
}

fn written_method(words: &[Word<'_>]) -> Option<RoleAdjunct> {
    match words {
        [online] if online.lower == "online" => {}
        [via, email] if via.lower == "via" && email.lower == "email" => {}
        _ => return None,
    }
    Some(RoleAdjunct {
        kind: RoleAdjunctKind::Means,
        span: envelope(words),
    })
}

fn attached<'a, 'w>(
    words: &'a [Word<'w>],
    action: &Word<'w>,
    lemma: &str,
) -> Option<(&'a [Word<'w>], Option<Attachment>)> {
    if lemma == "send"
        && let [to, tail @ ..] = words
        && to.lower == "to"
    {
        let mut receipts = tail.iter().enumerate().filter_map(|(at, word)| {
            if word.lower != "," {
                return None;
            }
            let recipient = &tail[..at];
            let person = nominal(recipient)?;
            if person.agreement == Agreement::Other || !person.human_or_organization {
                return None;
            }
            receipt(&tail[at + 1..], envelope(recipient))
        });
        if let Some(receipt) = receipts.next() {
            return receipts
                .next()
                .is_none()
                .then_some((&words[..0], Some(Attachment::Receipt(receipt))));
        }
    }
    if let Some(at) = words.iter().position(|word| word.lower == "within")
        && let Some(window) = receipt_window(&words[at..])
    {
        return Some((&words[..at], Some(window)));
    }
    if let Some(using) = words.iter().position(|word| word.lower == "using") {
        let material = nominal(&words[using + 1..])?;
        if material.head != "material" && material.head != "materials" {
            return None;
        }
        return Some((
            &words[..using],
            Some(Attachment::Materials(envelope(&words[using..]))),
        ));
    }
    // The lexicon can read "sited" as "sit". The written siting verb
    // and its complete land complement prove the location sense here.
    if action.lower == "sited"
        && let [on, land, purchased, from, owner @ ..] = words
        && on.lower == "on"
        && land.lower == "land"
        && purchased.lower == "purchased"
        && from.lower == "from"
        && nominal(owner).is_some()
    {
        return Some((
            &words[..0],
            Some(Attachment::Site {
                location: envelope(words),
                purchased_from: envelope(owner),
            }),
        ));
    }
    Some((words, None))
}

fn receipt_window(words: &[Word<'_>]) -> Option<Attachment> {
    let [
        within,
        quantity,
        business,
        days,
        of,
        receiving,
        received @ ..,
    ] = words
    else {
        return None;
    };
    if within.lower != "within"
        || !quantity.number()
        || business.lower != "business"
        || days.lower != "days"
        || of.lower != "of"
        || receiving.lower != "receiving"
    {
        return None;
    }
    let business_days = quantity.lower.parse::<u32>().ok()?;
    if business_days < 2 {
        return None;
    }
    nominal(received)?;
    Some(Attachment::ReceiptWindow {
        span: envelope(words),
        business_days,
        received: envelope(received),
    })
}

fn receipt(words: &[Word<'_>], recipient: Span) -> Option<Receipt> {
    let who = words.first()?;
    if who.lower != "who" {
        return None;
    }
    let received = predicate(words, 1, Agreement::Singular, false)?;
    if received.voice != RoleVoice::Active
        || received.mode != RoleMode::Past
        || received.negative
        || received.lemma != "receive"
    {
        return None;
    }
    let time = &words[received.end..];
    let [object, on, date @ ..] = time else {
        return None;
    };
    if object.lower != "it" || on.lower != "on" {
        return None;
    }
    let date = calendar_date(date)?;
    if date.year.is_some() {
        return None;
    }
    Some(Receipt {
        recipient,
        relative_subject: who.span,
        predicate: envelope(&words[1..received.end]),
        object: object.span,
        time: envelope(&time[1..]),
        date,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::en_roles::part;

    #[test]
    fn documented_design_build_and_site_keep_separate_actors_and_modifiers() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/en_zh/project_location_control_v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["status"], "independently_adopted");
        let whole = fixture["source_text"].as_str().unwrap();
        let doc = faberline_nlp::doc::analyze_document_all_layers(
            whole,
            &faberline_nlp::doc::Options::default(),
        );
        let source = part(whole, doc.segmentation.sentences[1].span).unwrap();
        let series = analyze(source).expect("three passive actions with one patient");
        let [(comma, build), (and, site)] = series.coordinated.as_slice() else {
            panic!("two further events should share the written patient");
        };
        assert_eq!(part(source, series.patient), Some("The house"));
        assert_eq!(series.mode, RoleMode::Past);
        assert_eq!(part(source, *comma), Some(","));
        assert_eq!(part(source, *and), Some("and"));
        assert_eq!(part(source, series.first.predicate), Some("was designed"));
        assert_eq!(
            part(source, series.first.actor.unwrap()),
            Some("an unknown architect")
        );
        assert_eq!(series.first.attachment, None);
        assert_eq!(part(source, build.predicate), Some("built"));
        assert_eq!(part(source, build.actor.unwrap()), Some("local artisans"));
        let Some(Attachment::Materials(materials)) = build.attachment else {
            panic!("material choice belongs to the building action");
        };
        assert_eq!(
            part(source, materials),
            Some("using the finest available materials")
        );
        assert_eq!(part(source, site.predicate), Some("sited"));
        assert_eq!(site.actor, None);
        let Some(Attachment::Site {
            location,
            purchased_from,
        }) = site.attachment
        else {
            panic!("land source belongs only to the siting action");
        };
        assert_eq!(
            part(source, location),
            Some("on land purchased from Captain Penniman’s father")
        );
        assert_eq!(
            part(source, purchased_from),
            Some("Captain Penniman’s father")
        );
    }
}
