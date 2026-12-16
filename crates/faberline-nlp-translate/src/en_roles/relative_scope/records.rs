use super::{Word, words_are};

pub(super) fn translate(words: &[Word<'_>]) -> Option<String> {
    let but = words.iter().position(|w| w.lower == "but")?;
    let (first, rest) = words.split_at(but);
    let (comma, first) = first.split_last()?;
    if comma.lower != "," {
        return None;
    }
    let in_pos = first.iter().position(|w| w.lower == "in")?;
    if !words_are(
        &first[..in_pos],
        "our history and our rights are found not only",
    ) || !words_are(
        &first[in_pos..],
        "in constitutional amendments and presidential proclamations",
    ) {
        return None;
    }
    let in_pos = rest.iter().position(|w| w.lower == "in")?;
    if !words_are(&rest[..in_pos], "but also , for example ,") {
        return None;
    }
    let records = &rest[in_pos + 1..];
    let who = records.iter().position(|w| w.lower == "who")?;
    let whose = records.iter().position(|w| w.lower == "whose")?;
    if who >= whose || !words_are(&records[..who], "veterans records of those") {
        return None;
    }
    let between = &records[who + 1..whose];
    let separator = between.iter().position(|w| w.lower == ",")?;
    if !words_are(&between[..separator], "fought for our rights")
        || !words_are(
            &between[separator..],
            ", and immigration records of the people",
        )
        || !words_are(&records[whose + 1..], "dreams have shaped our country")
    {
        return None;
    }
    let sources = "憲法修正案和總統公告";
    let veterans = "曾為我們權利而戰者的退伍軍人檔案";
    let immigrants = "夢想形塑了我們國家的人們的移民檔案";
    Some(format!(
        "我們的歷史與權利不只見於{sources}，也見於其他紀錄，例如{veterans}，以及{immigrants}。"
    ))
}
