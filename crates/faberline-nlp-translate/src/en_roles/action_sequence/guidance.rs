//! Keep the purpose of a written instruction separate from its object modifier.

use super::super::{
    Agreement, RoleMode, RoleVoice, Word, basic_nominal, predicate, takes_participle,
    tokenize_bounded, verb_lemma,
};

fn words_are(words: &[Word<'_>], phrase: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(phrase.split_ascii_whitespace())
}

#[derive(Clone, Copy)]
enum Guidance {
    Guide,
    Payer,
}

impl Guidance {
    fn directive(self) -> &'static str {
        match self {
            Self::Guide => "請遵循本指南列出的原則",
            Self::Payer => "請遵循付款人提供的指示",
        }
    }

    fn purpose(self, words: &[Word<'_>]) -> Option<&'static str> {
        match self {
            Self::Guide => avoid_mistakes(words),
            Self::Payer => prevent_withholding(words),
        }
    }
}

fn instruction(words: &[Word<'_>]) -> Option<Guidance> {
    let [verb, article, noun, modifier, complement @ ..] = words else {
        return None;
    };
    if verb_lemma(&verb.lower) != Some("follow")
        || article.lower != "the"
        || basic_nominal(&words[1..3])?.agreement != Agreement::Other
    {
        return None;
    }
    match noun.lower.as_str() {
        "principles"
            if takes_participle(modifier, "outline") && words_are(complement, "in this guide") =>
        {
            Some(Guidance::Guide)
        }
        "instructions"
            if takes_participle(modifier, "provide") && words_are(complement, "by the payer") =>
        {
            Some(Guidance::Payer)
        }
        _ => None,
    }
}

fn common_mistakes(words: &[Word<'_>]) -> bool {
    let [article, most, common, noun, clause @ ..] = words else {
        return false;
    };
    let [people, ..] = clause else {
        return false;
    };
    if article.lower != "the"
        || most.lower != "most"
        || common.lower != "common"
        || noun.lower != "mistakes"
        || people.lower != "people"
        || !basic_nominal(std::slice::from_ref(noun)).is_some_and(|head| head.head == "mistake")
    {
        return false;
    }
    // The postnominal clause supplies its own subject and no object.
    // People is an irregular plural; the relative requires a plural active verb.
    predicate(clause, 1, Agreement::Other, false).is_some_and(|action| {
        action.lemma == "make"
            && action.mode == RoleMode::Present
            && action.voice == RoleVoice::Active
            && !action.negative
            && action.end == clause.len()
    })
}

fn avoid_mistakes(words: &[Word<'_>]) -> Option<&'static str> {
    let [to, help, recipient, avoid, mistakes @ ..] = words else {
        return None;
    };
    (to.lower == "to"
        && verb_lemma(&help.lower) == Some("help")
        && recipient.lower == "you"
        && verb_lemma(&avoid.lower) == Some("avoid")
        && common_mistakes(mistakes))
    .then_some("這樣可以幫你避開大家最常犯的錯誤")
}

fn prevent_withholding(words: &[Word<'_>]) -> Option<&'static str> {
    let [to, prevent, or, stop, object @ ..] = words else {
        return None;
    };
    // The two verbs share the single object that follows the coordination.
    (to.lower == "to"
        && verb_lemma(&prevent.lower) == Some("prevent")
        && or.lower == "or"
        && verb_lemma(&stop.lower) == Some("stop")
        && words_are(object, "backup withholding"))
    .then_some("以避免或停止備用預扣稅款")
}

pub(super) fn translate(source: &str) -> Option<String> {
    if !source
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("follow")
    {
        return None;
    }
    let words = tokenize_bounded(source, 48)?;
    let mut candidates = words.iter().enumerate().filter_map(|(index, word)| {
        if word.lower != "to" {
            return None;
        }
        let guidance = instruction(&words[..index])?;
        Some((guidance.directive(), guidance.purpose(&words[index..])?))
    });
    let (directive, purpose) = candidates.next()?;
    candidates
        .next()
        .is_none()
        .then(|| format!("{directive}，{purpose}。"))
}
