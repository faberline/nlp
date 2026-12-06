//! Compensation statements with explicit participant roles and payment terms.

use faberline_nlp::{Span, doc::Relation};

use super::initial_condition::split_verified_condition;

pub(crate) fn translate_compensation(
    source: &str,
    span: Span,
    relations: &[Relation],
) -> Option<String> {
    let body = source.strip_suffix('.')?;
    pay_for_participation(body)
        .or_else(|| pay_for_time_and_effort(body))
        .or_else(|| receive_if_early(body))
        .or_else(|| payment_for_completed_parts(source, span, relations))
}

fn pay_for_participation(source: &str) -> Option<String> {
    let reason = ["We’ll ", "We'll ", "We will "]
        .into_iter()
        .find_map(|prefix| source.strip_prefix(prefix))?
        .strip_prefix("compensate you for joining us for ")?;
    let activity = match reason {
        "the session" => "這次活動",
        _ => return None,
    };
    Some(format!("你參加{activity}，我們會給你報酬。"))
}

fn pay_for_time_and_effort(source: &str) -> Option<String> {
    let dependency = source
        .strip_prefix("For your time and effort, ")?
        .strip_prefix("you will be compensated depending on ")?;
    let basis = match dependency {
        "the number and type of samples collected" => "採集樣本的數量與種類",
        _ => return None,
    };
    Some(format!("為回報你投入的時間與心力，你會依{basis}獲得補償。"))
}

fn receive_if_early(source: &str) -> Option<String> {
    let (statement, condition) = source.split_once(" if ")?;
    let activity = condition.strip_prefix("you end ")?.strip_suffix(" early")?;
    let activity = match activity {
        "the session" => "這次活動",
        _ => return None,
    };
    let payment = ["You’d ", "You'd ", "You would "]
        .into_iter()
        .find_map(|prefix| statement.strip_prefix(prefix))?;
    if payment != "still receive compensation" {
        return None;
    }
    Some(format!("即使你提早結束{activity}，仍會收到報酬。"))
}

fn payment_for_completed_parts(source: &str, span: Span, relations: &[Relation]) -> Option<String> {
    let (condition, payment) = split_verified_condition(source, span, relations)?;
    let activity = condition.strip_prefix("If you are unable to finish ")?;
    let activity = match activity {
        "the study" => "研究",
        _ => return None,
    };
    let payment = payment.strip_suffix(" for the parts you completed")?;
    let result = match payment {
        "you may receive a portion of the payment" => "你仍可能依已完成的部分領取部分款項",
        "you will receive compensation" => "你會獲得已完成部分的補償",
        _ => return None,
    };
    Some(format!("如果你無法完成{activity}，{result}。"))
}

#[cfg(test)]
mod tests {
    use super::translate_compensation;
    use faberline_nlp::Span;

    #[test]
    fn compensation_keeps_payer_and_payment_scope() {
        let translate = |source: &str| {
            translate_compensation(
                source,
                Span {
                    start_char: 0,
                    end_char: source.chars().count(),
                },
                &[],
            )
        };
        assert_eq!(
            translate("You would still receive compensation if you end the session early.")
                .as_deref(),
            Some("即使你提早結束這次活動，仍會收到報酬。")
        );
        for source in [
            "You might still receive compensation if you end the session early.",
            "You would still receive compensation if we end the session early.",
            "You would still receive compensation only if you end the session early.",
            "We will compensate them for joining us for the session.",
        ] {
            assert_eq!(translate(source), None, "{source}");
        }
    }
}
