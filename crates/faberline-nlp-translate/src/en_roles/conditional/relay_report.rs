//! Preserve both coordinated options and the relayer's separate role.
use super::super::{Agreement, RoleMode, RoleVoice, Word, predicate, verb_lemma};
use super::{Conditional, words_at};
use faberline_nlp::{Span, doc::Relation};

pub(super) fn render(
    source: &str,
    form: &Conditional,
    relations: &[Relation],
    span: Span,
) -> Option<String> {
    if !form.full_document_edge(relations, span) {
        return None;
    }
    let antecedent = words_at(source, form.antecedent)?;
    let effect = words_at(source, form.consequence)?;
    if antecedent.first()?.lower != "you" || effect.first()?.lower != "you" {
        return None;
    }
    let unavailable = predicate(&antecedent, 1, Agreement::Other, false)?;
    if unavailable.mode != RoleMode::Can
        || !unavailable.negative
        || unavailable.voice != RoleVoice::Active
        || unavailable.lemma != "contact"
        || !words_are(&antecedent[unavailable.end..], "the nws directly")
    {
        return None;
    }
    let option = predicate(&effect, 1, Agreement::Other, false)?;
    if option.mode != RoleMode::May
        || option.negative
        || option.voice != RoleVoice::Active
        || option.lemma != "contact"
    {
        return None;
    }
    let after = &effect[option.end..];
    let (agency, requested) = after.split_at_checked(4)?;
    if !words_are(agency, "your local law-enforcement agency") {
        return None;
    }
    let (verb, message) = requested.split_at_checked(5)?;
    if !words_are(verb, "and ask them to relay")
        || verb_lemma(&verb[1].lower) != Some("ask")
        || verb_lemma(&verb[4].lower) != Some("relay")
        || !words_are(message, "the report to the national weather service")
    {
        return None;
    }

    // The immediate singular collective is asked to relay the already stated report.
    // Both of the addressee's actions share the source modal.
    Some(
        "如果你無法直接聯絡國家氣象局，可以聯絡當地的執法機關，請對方把通報轉交給國家氣象局。"
            .to_owned(),
    )
}

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}
