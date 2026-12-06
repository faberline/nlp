//! Complete English prohibitions with an explicit location list.

pub(crate) fn translate_locative_prohibition(source: &str) -> Option<String> {
    let (body, punctuation) = match source.strip_suffix('.') {
        Some(body) => (body, "。"),
        None => (source, ""),
    };
    let body = body.to_ascii_lowercase();
    let (subject, written_places) = [" are not allowed ", " are not permitted "]
        .into_iter()
        .find_map(|marker| body.split_once(marker))?;
    let places = translate_places(written_places)?;
    if subject == "pets" {
        return Some(format!("寵物不得進入{places}{punctuation}"));
    }
    let activity = match subject {
        "phone calls" => "打電話",
        "eating, drinking, and smoking" | "eating, drinking and smoking" => "飲食或吸菸",
        _ => return None,
    };
    if places == "研究室" {
        Some(format!("{places}內不得{activity}{punctuation}"))
    } else {
        Some(format!("不得在{places}{activity}{punctuation}"))
    }
}

fn translate_places(source: &str) -> Option<String> {
    let Some((preceding, last)) = source.rsplit_once(" or ") else {
        return place(source).map(str::to_owned);
    };
    // Each place keeps its own source preposition. Reject the whole list if
    // any part has unconsumed words, including times and exceptions.
    let preceding = preceding.strip_suffix(',').unwrap_or(preceding);
    let places = preceding
        .split(", ")
        .map(place)
        .collect::<Option<Vec<_>>>()?;
    Some(format!("{}或{}", places.join("、"), place(last)?))
}

fn place(source: &str) -> Option<&'static str> {
    let (preposition, noun) = source.split_once(' ')?;
    let noun = noun.strip_prefix("the ").unwrap_or(noun);
    Some(match (preposition, noun) {
        ("in", "visitor centers") => "遊客中心",
        ("in", "research room" | "research rooms") => "研究室",
        ("in", "public buildings") => "公共建築",
        ("in", "campgrounds") => "露營區",
        ("in", "off-trail areas") => "步道以外區域",
        ("on", "park trails") => "公園步道",
        ("on", "most trails") => "大多數步道",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::translate_locative_prohibition;

    #[test]
    fn every_place_must_be_in_the_restriction() {
        assert_eq!(
            translate_locative_prohibition(
                "Pets are not allowed in campgrounds or in visitor centers."
            )
            .as_deref(),
            Some("寵物不得進入露營區或遊客中心。")
        );
        for source in [
            "Pets are not allowed in campgrounds during the summer.",
            "Pets are not allowed in campgrounds or behind the building.",
            "Pets are not allowed in campgrounds unless they are on a leash.",
            "Pets are not allowed in campgrounds and visitors must leave at six.",
        ] {
            assert_eq!(translate_locative_prohibition(source), None, "{source}");
        }
    }
}
