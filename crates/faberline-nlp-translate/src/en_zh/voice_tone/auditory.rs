//! Interpret pitch and tone together when the sentence supplies a physical cause.

pub(super) fn translate(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?;
    let (subject, body) = body.split_once('—')?;
    let (attributes, cause) = body.split_once('—')?;
    let possessor = subject
        .strip_prefix("The quality of ")?
        .strip_suffix(" voice")?;
    let speaker = match possessor {
        "your" => "你的",
        "our" => "我們的",
        _ => return None,
    };

    let attributes = acoustic_attributes(attributes.strip_prefix("its ")?)?;
    let cause = cause.strip_prefix("is determined by the ")?;
    let (dimensions, anatomy) = cause.split_once(" of ")?;
    let dimensions = match dimensions {
        "size" => "大小",
        "shape" => "形狀",
        "size and shape" => "大小與形狀",
        "shape and size" => "形狀與大小",
        _ => return None,
    };
    let anatomy = anatomical_source(anatomy)?;
    Some(format!(
        "{speaker}嗓音特質，包括{attributes}，取決於{anatomy}的{dimensions}。"
    ))
}

fn acoustic_attributes(source: &str) -> Option<String> {
    let (leading, last) = source
        .rsplit_once(", and ")
        .or_else(|| source.rsplit_once(" and "))?;
    let parts = leading.split(", ").chain(std::iter::once(last));
    let mut labels = Vec::new();
    for part in parts {
        let label = match part {
            "pitch" => "音高",
            "volume" => "音量",
            "tone" => "音色",
            _ => return None,
        };
        if labels.contains(&label) {
            return None;
        }
        labels.push(label);
    }
    if !labels.contains(&"音高") || !labels.contains(&"音色") {
        return None;
    }
    let (last, leading) = labels.split_last()?;
    Some(format!("{}和{last}", leading.join("、")))
}

fn anatomical_source(source: &str) -> Option<String> {
    let label = |part| match part {
        "the vocal folds" => Some("聲帶"),
        "the resonating cavities" => Some("共鳴腔"),
        _ => None,
    };
    if let Some((first, second)) = source.split_once(" and ") {
        let first = label(first)?;
        let second = label(second)?;
        return (first != second).then(|| format!("{first}及{second}"));
    }
    label(source).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::translate;

    #[test]
    fn distinguishes_acoustic_tone_from_editorial_tone() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/auditory_voice_quality_v1.json"
        ))
        .expect("adopted auditory voice fixture");
        let source = fixture["examples"][0]["source_text"]
            .as_str()
            .expect("source sentence");
        assert_eq!(
            translate(source).as_deref(),
            Some("你的嗓音特質，包括音高、音量和音色，取決於聲帶及共鳴腔的大小與形狀。")
        );
    }
}
