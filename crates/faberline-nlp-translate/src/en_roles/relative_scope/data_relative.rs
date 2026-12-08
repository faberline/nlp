//! Display data with a download-time relative describing possible further use.
use super::super::{Agreement, RoleMode, RoleVoice, Word, nominal, predicate, verb_lemma};
use super::{attached, words_are};

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let [use_verb, instruction @ ..] = words else {
        return None;
    };
    if use_verb.lower != "use" || verb_lemma(&use_verb.lower).is_none() {
        return None;
    }
    let (format, purpose) = instruction.split_at_checked(4)?;
    if !words_are(format, "this advanced download format") {
        return None;
    }
    let [to, display, with_relative @ ..] = purpose else {
        return None;
    };
    if to.lower != "to" || verb_lemma(&display.lower) != Some("display") {
        return None;
    }
    let relation = attached(with_relative, "that")?;
    if !words_are(relation.host, "data") {
        return None;
    }
    let data = nominal(relation.host)?;
    if data.head != "data" {
        return None;
    }
    let loaded = predicate(relation.clause, 0, Agreement::Other, false)?;
    if loaded.mode != RoleMode::Can
        || loaded.voice != RoleVoice::Passive
        || loaded.negative
        || loaded.lemma != "load"
        || !words_are(
            &relation.clause[loaded.end..],
            "into a database for further analysis",
        )
    {
        return None;
    }
    Some("請使用這種進階下載格式，顯示可匯入資料庫供進一步分析的資料。".to_owned())
}
