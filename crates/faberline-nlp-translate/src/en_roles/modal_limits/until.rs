//! Apply a prohibition only before the source's stated boundary.

use super::super::{
    Agreement, RoleMode, RoleVoice, Word, basic_nominal, predicate, takes_participle,
    tokenize_bounded,
};

use super::words_are;

fn cut_at_until<'a, 'source>(
    words: &'a [Word<'source>],
) -> Option<(&'a [Word<'source>], &'a [Word<'source>])> {
    let mut bounds = words
        .iter()
        .enumerate()
        .filter(|(_, word)| word.lower == "until");
    let (at, _) = bounds.next()?;
    if bounds.next().is_some() {
        return None;
    }
    Some((&words[..at], &words[at + 1..]))
}

fn scheduled_approval(words: &[Word<'_>]) -> bool {
    let [
        pronoun,
        be,
        action,
        for_word,
        purpose,
        on,
        article,
        qualifier,
        domain,
        schedule,
    ] = words
    else {
        return false;
    };
    pronoun.lower == "they"
        && be.lower == "are"
        && takes_participle(action, "approve")
        && for_word.lower == "for"
        && purpose.lower == "destruction"
        && on.lower == "on"
        && article.lower == "an"
        && takes_participle(qualifier, "approve")
        && domain.lower == "records"
        && schedule.lower == "schedule"
}

fn agency_prohibition(words: &[Word<'_>]) -> Option<String> {
    let (prohibition, boundary) = cut_at_until(words)?;
    let [actor, action @ ..] = prohibition else {
        return None;
    };
    let subject = basic_nominal(std::slice::from_ref(actor))?;
    if subject.head != "agency" || subject.agreement != Agreement::Other {
        return None;
    }
    let action_proof = predicate(action, 0, subject.agreement, false)?;
    if action_proof.mode != RoleMode::Must
        || !action_proof.negative
        || action_proof.voice != RoleVoice::Active
        || action_proof.lemma != "destroy"
    {
        return None;
    }
    let affected = &action[action_proof.end..];
    let affected_head = basic_nominal(affected)?;
    // They denotes the records affected by the written destruction predicate.
    // The approval is for destruction, which rules out the agency as its object.
    if !words_are(affected, "records")
        || affected_head.agreement != Agreement::Other
        || !scheduled_approval(boundary)
    {
        return None;
    }
    Some("紀錄在已核准的紀錄時程表上列為可銷毀之前，機關不得銷毀。".to_owned())
}

fn completed_step(words: &[Word<'_>]) -> Option<&'static str> {
    let (action, subject) = words.split_last()?;
    let (be, subject) = subject.split_last()?;
    if be.lower != "is" {
        return None;
    }
    if words_are(subject, "digitization validation") && takes_participle(action, "approve") {
        return Some("數位化驗證獲准");
    }
    if words_are(subject, "a system backup") && takes_participle(action, "complete") {
        return Some("系統備份完成");
    }
    None
}

fn protected_originals(prefix: &str, rest: &str) -> Option<String> {
    let (example, rest) = rest.split_once(')')?;
    if !words_are(&tokenize_bounded(prefix, 4)?, "original source")
        || !example.eq_ignore_ascii_case("e.g., paper")
        || !rest.starts_with(' ')
    {
        return None;
    }
    let words = tokenize_bounded(rest, 36)?;
    let (prohibition, boundary) = cut_at_until(&words)?;
    let (destroyed, prefix) = prohibition.split_last()?;
    if !words_are(prefix, "records must not be") || !takes_participle(destroyed, "destroy") {
        return None;
    }
    let mut steps = boundary.split(|word| word.lower == "and");
    let first = completed_step(steps.next()?)?;
    let second = completed_step(steps.next()?)?;
    if first == second || steps.next().is_some() {
        return None;
    }
    Some(format!(
        "在{first}且{second}之前，不得銷毀紙本等原始來源紀錄。"
    ))
}

pub(super) fn translate(source: &str) -> Option<String> {
    let sentence = source.strip_suffix('.')?;
    let first = sentence.split_ascii_whitespace().next()?;
    if first.eq_ignore_ascii_case("agencies") {
        return agency_prohibition(&tokenize_bounded(sentence, 42)?);
    }
    if first.eq_ignore_ascii_case("original") {
        // Check the parenthesis as part of the records noun phrase.
        let (prefix, rest) = sentence.split_once('(')?;
        return protected_originals(prefix, rest);
    }
    None
}
