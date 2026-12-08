//! Scoped conditional and two ordered written instructions.
use super::super::{Word, basic_nominal, verb_lemma};
use super::{Conditional, ConditionalPlacement, words_at};
use faberline_nlp::{Span, doc::Relation};

fn is(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

fn participants(words: &[Word<'_>]) -> bool {
    let [there, copula, only, you, and, person @ ..] = words else {
        return false;
    };
    there.lower == "there"
        && copula.lower == "is"
        && only.lower == "only"
        && you.lower == "you"
        && and.lower == "and"
        && is(person, "the injured person")
        && basic_nominal(person).is_some()
}

fn first(words: &[Word<'_>]) -> bool {
    let [follow, object @ ..] = words else {
        return false;
    };
    if verb_lemma(&follow.lower) != Some("follow") {
        return false;
    }
    let Some(to) = object.iter().position(|word| word.lower == "to") else {
        return false;
    };
    if !is(&object[..to], "the steps above") {
        return false;
    }
    let [to, help, stabilize, referent] = &object[to..] else {
        return false;
    };
    to.lower == "to"
        && verb_lemma(&help.lower) == Some("help")
        && verb_lemma(&stabilize.lower) == Some("stabilize")
        && referent.lower == "them"
}

fn second(words: &[Word<'_>]) -> bool {
    let [go, look, for_word, help] = words else {
        return false;
    };
    verb_lemma(&go.lower) == Some("go")
        && verb_lemma(&look.lower) == Some("look")
        && for_word.lower == "for"
        && help.lower == "help"
}

pub(super) fn render(
    source: &str,
    form: &Conditional,
    relations: &[Relation],
    sentence: Span,
) -> Option<String> {
    if form.placement != ConditionalPlacement::Leading
        || form.marker.start_char != 0
        || form.outcome_marker.is_some()
        || form.consequence.end_char != form.punctuation.start_char
        || !form.full_document_edge(relations, sentence)
    {
        return None;
    }
    let condition = words_at(source, form.antecedent)?;
    if !participants(&condition) {
        return None;
    }
    let consequence = words_at(source, form.consequence)?;
    let mut joins = consequence
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0].lower == "and" && pair[1].lower == "then");
    let (index, _) = joins.next()?;
    if joins.next().is_some() || !first(&consequence[..index]) || !second(&consequence[index + 2..])
    {
        return None;
    }
    Some("如果只有你和傷者，請依照上述步驟協助穩定傷者的狀況，接著再去找人幫忙。".to_owned())
}
