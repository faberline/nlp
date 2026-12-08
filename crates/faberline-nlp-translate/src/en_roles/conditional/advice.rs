//! Written safety conditions with a comparative recommendation.
use super::super::{RoleMode, RoleVoice, Word, basic_nominal, predicate};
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
    let condition = words_at(source, form.antecedent)?;
    let [article, safety, concern, _, owner, activity] = condition.as_slice() else {
        return None;
    };
    if article.lower != "a"
        || safety.lower != "safety"
        || concern.lower != "concern"
        || owner.lower != "your"
        || activity.lower != "activity"
    {
        return None;
    }
    let subject = basic_nominal(&condition[..3])?;
    let verb = predicate(&condition, 3, subject.agreement, false)?;
    if verb.mode != RoleMode::Present
        || verb.voice != RoleVoice::Active
        || verb.negative
        || verb.lemma != "impact"
        || verb.end != 4
    {
        return None;
    }
    let consequence = words_at(source, form.consequence)?;
    is_tentative_reversal(&consequence)
        .then(|| "如果安全疑慮影響你的活動，折返可能比較好。".to_owned())
}

pub(super) fn is_tentative_reversal(words: &[Word<'_>]) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(["it", "may", "be", "better", "to", "turn", "around"])
}
