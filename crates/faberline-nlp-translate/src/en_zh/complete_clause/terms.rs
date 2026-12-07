#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Request,
    Description,
    Plan,
    Ropes,
    Documents,
    Information,
    Supplies,
    Data,
    File,
    Service,
}

pub(super) struct Phrase {
    pub(super) kind: Kind,
    pub(super) zh: String,
}

/// Parse a complete noun phrase, including all modifiers and coordinated nouns.
pub(super) fn object(words: &[&str]) -> Option<Phrase> {
    use Kind::*;
    let (kind, zh) = match words {
        ["a", "foia", "request"] => (Request, "FOIA 申請"),
        ["your", "request"] => (Request, "你的申請"),
        [
            "a",
            "reasonable",
            "description",
            "of",
            "the",
            "records",
            "requested",
        ] => (Description, "對所申請紀錄的合理描述"),
        ["a", "trip", "plan"] => (Plan, "一份行程計畫"),
        ["ropes"] => (Ropes, "繩索"),
        ["important", "documents"] => (Documents, "重要文件"),
        ["information"] => (Information, "資訊"),
        [
            "information",
            "about",
            "hours",
            "of",
            "operation",
            "and",
            "holidays",
        ] => (Information, "開放時間和假日的資訊"),
        ["a", "national", "address", "file"] => (File, "一份全國地址檔案"),
        ["technical", "advisory", "services"] => (Service, "技術諮詢服務"),
        ["international", "demographic", items @ ..] => {
            return Some(Phrase {
                kind: Data,
                zh: format!("國際人口統計{}", statistics(items)?),
            });
        }
        _ => {
            return Some(Phrase {
                kind: Supplies,
                zh: supplies(words)?,
            });
        }
    };
    Some(Phrase {
        kind,
        zh: zh.to_owned(),
    })
}

fn supplies(words: &[&str]) -> Option<String> {
    let noun = |words: &[&str]| match words {
        ["blank", "paper"] => Some("空白紙張"),
        ["pencils"] => Some("鉛筆"),
        _ => None,
    };
    if let Some(single) = noun(words) {
        return Some(single.to_owned());
    }
    let separator = words.iter().position(|word| *word == "and")?;
    let left = noun(&words[..separator])?;
    let right = noun(&words[separator + 1..])?;
    (left != right).then(|| format!("{left}和{right}"))
}

fn statistics(words: &[&str]) -> Option<String> {
    let noun = |word: &str| match word {
        "data" => Some("資料"),
        "estimates" => Some("估計數"),
        "projections" => Some("預測"),
        "reports" => Some("報告"),
        _ => None,
    };
    match words {
        [word] => Some(noun(word)?.to_owned()),
        [left, "and", right] => {
            let (left, right) = (noun(left)?, noun(right)?);
            (left != right).then(|| format!("{left}和{right}"))
        }
        [first @ .., before_and, "and", last] if !first.is_empty() => {
            let mut items = Vec::with_capacity(first.len() + 2);
            for word in first {
                items.push(noun(word.strip_suffix(',')?)?);
            }
            items.push(noun(before_and.trim_end_matches(','))?);
            let last = noun(last)?;
            if items.contains(&last)
                || items
                    .iter()
                    .enumerate()
                    .any(|(index, item)| items[..index].contains(item))
            {
                return None;
            }
            Some(format!("{}及{last}", items.join("、")))
        }
        _ => None,
    }
}
