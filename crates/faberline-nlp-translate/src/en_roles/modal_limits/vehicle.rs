//! Preserve the authorization condition and the complete group of vehicles.

fn vehicle_category(word: &str) -> Option<&'static str> {
    match word {
        "government" => Some("政府車輛"),
        "emergency" => Some("緊急車輛"),
        _ => None,
    }
}

fn location(words: &[&str]) -> Option<&'static str> {
    match words {
        ["on", "the", "beach"] => Some("海灘上"),
        ["on", "the", "road"] => Some("這條道路上"),
        ["on", "park", "roads"] => Some("園區道路上"),
        ["in", "the", "park"] => Some("園區內"),
        _ => None,
    }
}

pub(super) fn translate(source: &str) -> Option<String> {
    let lower = source.strip_suffix('.')?.to_ascii_lowercase();
    let (subject, place) = lower.split_once(" may be driven ")?;
    let subject = subject.strip_prefix("only authorized ")?;
    let written = subject.split_ascii_whitespace().collect::<Vec<_>>();
    let place = location(&place.split_ascii_whitespace().collect::<Vec<_>>())?;
    match written.as_slice() {
        [category, "vehicles"] => {
            let vehicle = vehicle_category(category)?;
            Some(format!("只有獲得授權的{vehicle}才能在{place}行駛。"))
        }
        [first, "and", second, "vehicles"]
        | [first, "vehicles", "and", "authorized", second, "vehicles"] => {
            let first = vehicle_category(first)?;
            let second = vehicle_category(second)?;
            if first == second {
                return None;
            }
            Some(format!(
                "在{place}，僅限{first}和{second}行駛，且這兩類車輛都須獲得授權。"
            ))
        }
        _ => None,
    }
}
