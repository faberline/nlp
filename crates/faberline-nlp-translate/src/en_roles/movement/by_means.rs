//! Keep the transport method distinct from the person or organization doing it.

use faberline_nlp::Span;

use super::super::{
    RoleAdjunctKind, RoleMode, RoleVoice, Word, by_role, envelope, nominal,
    nominal_roles::{analyze_english_nominal, tokenize_nominals},
    part, predicate,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportByRoles {
    pub affected: Span,
    pub predicate: Span,
    pub actor: Option<Span>,
    pub means: Span,
    pub destination: Span,
    pub owner: Span,
    pub institution: Span,
    pub locality: Span,
    pub region: Span,
}

/// Analyzes an express means and an owned, geographically qualified destination.
pub fn analyze(source: &str) -> Option<TransportByRoles> {
    if !source.ends_with('.') {
        return None;
    }
    let words = tokenize_nominals(source, 48)?;
    let mut candidates = (1..words.len()).filter_map(|start| at(source, &words, start));
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn at(source: &str, words: &[Word<'_>], start: usize) -> Option<TransportByRoles> {
    let subject = nominal(&words[..start])?;
    let verb = predicate(words, start, subject.agreement, false)?;
    if verb.lemma != "transport"
        || verb.voice != RoleVoice::Passive
        || verb.mode != RoleMode::Past
        || verb.negative
    {
        return None;
    }
    let tail = &words[verb.end..];
    let to = tail.iter().position(|word| word.lower == "to")?;
    let (actor, Some(means)) = by_role(&tail[..to])? else {
        return None;
    };
    if actor.is_some() || means.kind != RoleAdjunctKind::Means {
        return None;
    }

    let destination = &tail[to + 1..];
    let in_at = destination.iter().position(|word| word.lower == "in")?;
    let [owner, institution @ ..] = &destination[..in_at] else {
        return None;
    };
    if !owner.possessive || !owner.nominal_shape() {
        return None;
    }
    nominal(institution)?;
    let mut location = destination[in_at + 1..].split(|word| word.lower == ",");
    let locality = location.next()?;
    let region = location.next()?;
    if location.next().is_some() {
        return None;
    }
    nominal(locality)?;
    nominal(region)?;

    let affected = envelope(&words[..start]);
    let item = analyze_english_nominal(source, affected)?;
    if item.members.len() != 1 {
        return None;
    }
    Some(TransportByRoles {
        affected,
        predicate: envelope(&words[start..verb.end]),
        actor,
        means: means.span,
        destination: envelope(&tail[to..]),
        owner: owner.span,
        institution: envelope(institution),
        locality: envelope(locality),
        region: envelope(region),
    })
}

pub(super) fn translate(source: &str) -> Option<String> {
    let proof = analyze(source)?;
    let method = match part(source, proof.means)?.to_ascii_lowercase().as_str() {
        "by truck" => "以卡車",
        _ => return None,
    };
    let owner = part(source, proof.owner)?;
    let entity = owner
        .strip_suffix("’s")
        .or_else(|| owner.strip_suffix("'s"))?;
    if !entity.eq_ignore_ascii_case("wsdot") {
        return None;
    }
    let institution = match part(source, proof.institution)?
        .to_ascii_lowercase()
        .as_str()
    {
        "state materials laboratory" => "州立材料實驗室",
        _ => return None,
    };
    let location = match (
        part(source, proof.locality)?.to_ascii_lowercase().as_str(),
        part(source, proof.region)?.to_ascii_lowercase().as_str(),
    ) {
        ("tumwater", "washington") => "華盛頓州坦姆沃特",
        _ => return None,
    };
    let object = super::nominal_text(source, proof.affected)?;
    Some(format!(
        "{object}{method}運送至{location}的 {entity} {institution}。"
    ))
}
