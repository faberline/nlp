use super::{Word, attached, words_are};

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let modal = words.iter().position(|w| w.lower == "must")?;
    let when = words.iter().position(|w| w.lower == "when")?;
    if modal >= when || !words_are(&words[..modal], "park visitors") {
        return None;
    }
    let obligation = &words[modal..when];
    let safety = obligation.iter().position(|w| w.lower == "for")?;
    if !words_are(
        &obligation[..safety],
        "must assume a substantial degree of risk and responsibility",
    ) || !words_are(&obligation[safety..], "for their own safety")
    {
        return None;
    }
    let visit = &words[when + 1..];
    let (action, relative_words) = visit.split_first()?;
    if action.lower != "visiting" {
        return None;
    }
    let relative = attached(relative_words, "that")?;
    if !words_are(relative.host, "areas") {
        return None;
    }
    let as_pos = relative.clause.iter().position(|w| w.lower == "as")?;
    if !words_are(&relative.clause[..as_pos], "are managed and maintained") {
        return None;
    }
    let environments = &relative.clause[as_pos + 1..];
    let environment = if words_are(
        environments,
        "natural , cultural , or recreational environments",
    ) {
        "自然、文化或遊憩環境"
    } else {
        return None;
    };
    Some(format!(
        "遊客造訪那些作為{environment}來管理及維護的區域時，必須為自身安全承擔相當程度的風險與責任。"
    ))
}
