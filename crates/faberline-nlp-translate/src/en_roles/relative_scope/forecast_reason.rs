//! Keep the reason on the area and the frequency limit on the forecast.

use super::super::{Agreement, RoleMode, RoleVoice, nominal, predicate};
use super::{Word, attached, words_are};

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let [because, rest @ ..] = words else {
        return None;
    };
    if because.lower != "because" {
        return None;
    }
    let mut clauses = rest.split(|word| word.lower == ",");
    let reason = area_reason(clauses.next()?)?;
    let forecast = forecast_claims(clauses.next()?)?;
    if clauses.next().is_some() {
        return None;
    }
    Some(format!("由於{reason}，{forecast}。"))
}

fn area_reason(words: &[Word<'_>]) -> Option<String> {
    let verb_at = words.iter().position(|word| word.lower == "covers")?;
    let subject = &words[..verb_at];
    if !words_are(subject, "each zone") {
        return None;
    }
    let action_tail = finite_action(words, verb_at, nominal(subject)?.agreement, "cover")?;
    let relative = attached(action_tail, "which")?;
    let area = match relative.host {
        host if words_are(host, "a large area") => "範圍很大",
        host if words_are(host, "a small area") => "範圍很小",
        _ => return None,
    };
    let frequency = match relative.clause.first()?.lower.as_str() {
        "often" => "通常",
        "sometimes" => "有時",
        _ => return None,
    };
    let terrain = finite_action(
        relative.clause,
        1,
        nominal(relative.host)?.agreement,
        "encompass",
    )?;
    if !words_are(terrain, "a variety of terrain") {
        return None;
    }
    Some(format!(
        "每個預報區涵蓋的{area}，而且區內{frequency}包含多種地形"
    ))
}

fn finite_action<'a, 's>(
    words: &'a [Word<'s>],
    at: usize,
    agreement: Agreement,
    lemma: &str,
) -> Option<&'a [Word<'s>]> {
    let verb = predicate(words, at, agreement, false)?;
    (verb.lemma == lemma
        && verb.mode == RoleMode::Present
        && verb.voice == RoleVoice::Active
        && !verb.negative)
        .then_some(&words[verb.end..])
}

fn forecast_claims(words: &[Word<'_>]) -> Option<String> {
    let [article, forecast, copula, tail @ ..] = words else {
        return None;
    };
    if article.lower != "the" || forecast.lower != "forecast" || copula.lower != "is" {
        return None;
    }
    let mut clauses = tail.split(|word| word.lower == "and");
    let estimate = clauses.next()?;
    let limitation = clauses.next()?;
    if clauses.next().is_some() || !words_are(estimate, "somewhat an average for the area") {
        return None;
    }
    let [modal, negation, frequency, state, complement @ ..] = limitation else {
        return None;
    };
    if modal.lower != "may"
        || negation.lower != "not"
        || frequency.lower != "always"
        || state.lower != "be"
        || !words_are(
            complement,
            "representative of any particular location within the zone",
        )
    {
        return None;
    }
    let estimate = "該區預報大致反映整區的平均情況";
    let limitation = "未必總能代表區內特定地點的情況";
    Some(format!("{estimate}，{limitation}"))
}
