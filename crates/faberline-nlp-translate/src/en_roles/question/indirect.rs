//! Coordinated destination and return-time questions inside a notice.

use super::super::{Word, envelope, nominal, part, tokenize_bounded};

#[derive(Clone, Copy)]
enum Notice {
    Tell,
    LetKnow,
}

struct Questions<'a, 'source> {
    notice: Notice,
    recipient: &'a [Word<'source>],
    destination: &'a [Word<'source>],
    return_time: &'a [Word<'source>],
}

fn split_questions<'a, 'source>(words: &'a [Word<'source>]) -> Option<Questions<'a, 'source>> {
    let where_at = words.iter().position(|word| word.lower == "where")?;
    let (main, tail) = words.split_at(where_at);
    let [
        where_word,
        you,
        are,
        motion,
        and,
        when,
        subject,
        attitude,
        to,
        return_verb,
    ] = tail
    else {
        return None;
    };
    if where_word.lower != "where"
        || you.lower != "you"
        || are.lower != "are"
        || !matches!(motion.lower.as_str(), "going" | "headed")
        || and.lower != "and"
        || when.lower != "when"
        || subject.lower != "you"
        || !matches!(attitude.lower.as_str(), "plan" | "expect")
        || to.lower != "to"
        || return_verb.lower != "return"
    {
        return None;
    }
    let (notice, recipient) = match main {
        [tell, recipient @ ..] if tell.lower == "tell" => (Notice::Tell, recipient),
        [let_word, recipient @ .., know] if let_word.lower == "let" && know.lower == "know" => {
            (Notice::LetKnow, recipient)
        }
        _ => return None,
    };
    if !matches!(recipient, [word] if word.lower == "someone")
        && !nominal(recipient)?.human_or_organization
    {
        return None;
    }
    Some(Questions {
        notice,
        recipient,
        destination: &tail[..4],
        return_time: &tail[5..],
    })
}

pub(super) fn translate(source: &str) -> Option<String> {
    if !source.ends_with('.') {
        return None;
    }
    let words = tokenize_bounded(source, 32)?;
    let questions = split_questions(&words)?;
    let recipient = match part(source, envelope(questions.recipient))?
        .to_ascii_lowercase()
        .as_str()
    {
        "someone" => "某個人",
        "a responsible person" => "一位可靠的人",
        _ => return None,
    };

    let opening = match questions.notice {
        Notice::Tell => format!("告訴{recipient}"),
        Notice::LetKnow => format!("讓{recipient}知道"),
    };
    let motion = &questions.destination[3].lower;
    let destination = match motion.as_str() {
        "going" | "headed" => "你要去哪裡",
        _ => return None,
    };
    let attitude = match questions.return_time[2].lower.as_str() {
        "plan" => "計畫",
        "expect" => "預計",
        _ => return None,
    };
    Some(format!(
        "{opening}{destination}，以及你{attitude}何時返回。"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destination_and_return_time_keep_separate_source_ranges() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/en_zh/indirect_return_questions_v1.json"
        ))
        .expect("adopted NPS and BLM source examples");
        for example in fixture["cases"].as_array().expect("public cases") {
            let source = example["source_text"].as_str().expect("source text");
            let words = tokenize_bounded(source, 32).expect("source words");
            let parsed = split_questions(&words).expect("two complete indirect questions");
            for (role, words) in [
                ("recipient", parsed.recipient),
                ("destination", parsed.destination),
                ("return_time", parsed.return_time),
            ] {
                let source_role = &example["source_spans"][role];
                let span = envelope(words);
                assert_eq!(Some(span.start_char as u64), source_role["start"].as_u64());
                assert_eq!(Some(span.end_char as u64), source_role["end"].as_u64());
                assert_eq!(part(source, span), source_role["text"].as_str());
            }
            assert_eq!(
                translate(source).as_deref(),
                example["reference_zh_Hant"].as_str()
            );
        }
    }
}
