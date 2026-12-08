//! A notice whose ellipsis splits a written explanation before its effect.
//! Use the adjacent English planning guard for all three source spans.

pub(crate) fn plan([context, cause, effect]: [&str; 3]) -> Option<[String; 3]> {
    let context = first_notice_sentence(context)?;
    if !cause.eq_ignore_ascii_case("Because it is not uniquely identified by WMO heading...") {
        return None;
    }
    let effect = transmission_effect(effect)?;
    Some([
        context,
        "這些訊息無法靠 WMO 標頭逐一識別。".to_owned(),
        effect,
    ])
}

fn first_notice_sentence(sentence: &str) -> Option<String> {
    let normalized = sentence.to_ascii_lowercase();
    let tail =
        normalized.strip_prefix("the second and subsequent versions of a product type /e.g. ")?;
    let (example, tail) = tail.split_once("/ transmitted within that same minute ")?;
    let example = match example {
        "tornado warning" => "龍捲風警報",
        _ => return None,
    };
    if tail
        != "do not have unique wmo headings which can be used by an automated dissemination system to distinguish one message from the other."
    {
        return None;
    }
    Some(format!(
        "同一分鐘內傳送的同類產品（例如{example}），從第二個版本起就沒有可供自動傳播系統區分各則訊息的專屬 WMO 標頭。"
    ))
}

fn transmission_effect(sentence: &str) -> Option<String> {
    let normalized = sentence.to_ascii_lowercase();
    let (event, filter) = normalized.split_once(" because ")?;
    if event
        != "some nws and customer dissemination systems do not transmit the second and subsequent messages"
        || filter != "they are filtered out as duplicate messages with identical wmo headings."
    {
        return None;
    }
    // “As duplicate messages” selects the transmitted messages, not the systems.
    Some("因此，有些 NWS 和客戶端的傳播系統不會傳送第二則及後續訊息，因為這些訊息會被當成 WMO 標頭相同的重複訊息濾除。".to_owned())
}
