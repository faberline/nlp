//! Complete English FAQ exchanges with compatible questions and answers.

enum Topic {
    FieldTrip,
    WalkUpPermit,
    ScientistInterview,
    PassportRenewal,
    SeniorPass,
    MedicarePartD,
}

impl Topic {
    fn question(source: &str) -> Option<(Self, &'static str)> {
        let body = source.strip_suffix('?')?;
        if let Some(action) = body.strip_prefix("Can I ") {
            return Some(match action {
                "bring my students to the battlefield" => {
                    (Self::FieldTrip, "我可以帶我的學生到戰場嗎？")
                }
                "get a walk-up permit over the phone" => {
                    (Self::WalkUpPermit, "我可以打電話申請現場許可嗎？")
                }
                "interview a NOAA scientist for my school project" => (
                    Self::ScientistInterview,
                    "我可以為學校專題訪問 NOAA 的科學家嗎？",
                ),
                "renew at an acceptance facility" => {
                    (Self::PassportRenewal, "我可以在護照受理據點辦理換發嗎？")
                }
                _ => return None,
            });
        }
        match body {
            "Who qualifies for the Senior Pass" => {
                Some((Self::SeniorPass, "誰符合 Senior Pass 的資格？"))
            }
            "Who can get Medicare Part D" => {
                Some((Self::MedicarePartD, "誰符合 Medicare Part D 的資格？"))
            }
            _ => None,
        }
    }

    fn answer(self, source: &str) -> Option<String> {
        let body = source.strip_suffix('.')?;
        match self {
            Self::FieldTrip => {
                let plan = body.strip_prefix("Yes, park rangers can help you plan ")?;
                let visit = match plan {
                    "a field trip" => "校外教學",
                    _ => return None,
                };
                Some(format!("可以，園區巡守員可以協助你規劃{visit}。"))
            }
            // This answer supplies information, and does not give permission.
            Self::ScientistInterview => {
                let request = body.strip_prefix("NOAA receives many requests for ")?;
                let (role, task) = request.split_once(" to answer ")?;
                let role = match role {
                    "experts" => "專家",
                    _ => return None,
                };
                let task = match task {
                    "student questions" => "學生問題",
                    _ => return None,
                };
                Some(format!("NOAA 收到許多請{role}回答{task}的請求。"))
            }
            Self::SeniorPass => {
                let age = body
                    .strip_prefix("U.S. citizens or residents who are ")?
                    .strip_suffix(" years or older")?;
                if age.is_empty() || !age.bytes().all(|byte| byte.is_ascii_digit()) {
                    return None;
                }
                Some(format!("年滿 {age} 歲的美國公民或美國居民。"))
            }
            Self::MedicarePartD => {
                let plans = body
                    .strip_prefix("Anyone who has Original Medicare (")?
                    .strip_suffix(
                        ") is eligible for Medicare prescription drug coverage (Part D)",
                    )?;
                let (first, second) = plans.split_once(" or ")?;
                if !matches!((first, second), ("Part A", "Part B") | ("Part B", "Part A")) {
                    return None;
                }
                Some(format!(
                    "凡有 Original Medicare（{first} 或 {second}）的人，都符合 Medicare 處方藥保險（Part D）的資格。"
                ))
            }
            Self::WalkUpPermit | Self::PassportRenewal => None,
        }
    }

    fn reason_for_denial(self, source: &str) -> Option<String> {
        let body = source.strip_suffix('.')?;
        match self {
            Self::WalkUpPermit => {
                let channel = body.strip_prefix("Walk-up permits can only be obtained ")?;
                matches!(channel, "in-person" | "in person")
                    .then(|| "這類許可只能到現場辦理。".into())
            }
            Self::PassportRenewal => {
                let (condition, result) = body
                    .strip_prefix("If you are renewing your passport with Form ")?
                    .split_once(", ")?;
                if condition != "DS-82"
                    || result != "acceptance facilities will not take your application"
                {
                    return None;
                }
                Some(format!(
                    "如果你使用 {condition} 表格換發護照，受理據點不會收你的申請。"
                ))
            }
            _ => None,
        }
    }
}

pub(crate) fn translate_exchange(source: &[&str]) -> Option<Vec<String>> {
    let (question, answers) = source.split_first()?;
    let (topic, question) = Topic::question(question)?;
    let mut translated = vec![question.to_owned()];
    match answers {
        [answer] => {
            if let Some(reason) = answer.strip_prefix("No. ") {
                let reason = topic.reason_for_denial(reason)?;
                translated.push(format!("不行。{reason}"));
            } else {
                translated.push(topic.answer(answer)?);
            }
        }
        ["No.", reason] => {
            let reason = topic.reason_for_denial(reason)?;
            translated.extend(["不行。".to_owned(), reason]);
        }
        _ => return None,
    }
    Some(translated)
}

#[cfg(test)]
mod tests {
    use super::translate_exchange;

    #[test]
    fn faq_answers_keep_their_topic_and_eligibility_logic() {
        let age = [
            "Who qualifies for the Senior Pass?",
            "U.S. citizens or residents who are 70 years or older.",
        ];
        assert_eq!(
            translate_exchange(&age).unwrap()[1],
            "年滿 70 歲的美國公民或美國居民。"
        );
        let in_person = [
            "Can I get a walk-up permit over the phone?",
            "No.",
            "Walk-up permits can only be obtained in-person.",
        ];
        assert_eq!(
            translate_exchange(&in_person).unwrap(),
            [
                "我可以打電話申請現場許可嗎？",
                "不行。",
                "這類許可只能到現場辦理。"
            ]
        );
        for source in [
            [
                "Who qualifies for the Senior Pass?",
                "U.S. citizens and residents who are 62 years or older.",
            ],
            [
                "Can I bring my students to the battlefield?",
                "NOAA receives many requests for experts to answer student questions.",
            ],
            [
                "Can I renew at an acceptance facility?",
                "No. If you are renewing your passport with Form DS-11, acceptance facilities will not take your application.",
            ],
        ] {
            assert_eq!(translate_exchange(&source), None);
        }
    }
}
