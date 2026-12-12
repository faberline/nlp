//! Render only fully accounted, independently proved English questions.
use super::super::part;
use super::{Question, QuestionAdjunctKind, QuestionContext, QuestionKind};
use faberline_nlp::Span;

fn is(source: &str, span: Span, text: &str) -> bool {
    part(source, span).is_some_and(|s| s.eq_ignore_ascii_case(text))
}
fn optional(source: &str, span: Option<Span>, text: &str) -> bool {
    span.is_some_and(|s| is(source, s, text))
}

fn driving_permission(source: &str, question: &Question) -> Option<String> {
    let [location] = question.adjuncts.as_slice() else {
        return None;
    };
    if location.kind != QuestionAdjunctKind::Context
        || !(is(source, question.auxiliary, "can") || is(source, question.auxiliary, "may"))
        || question.choice.is_some()
    {
        return None;
    }

    let subject = part(source, question.subject?)?.to_ascii_lowercase();
    let vehicle = part(source, question.theme?)?.to_ascii_lowercase();
    let vehicle = match (subject.as_str(), vehicle.as_str()) {
        ("i", "my car") | ("we", "our car") | ("you", "your car") | ("they", "their car") => {
            "自己的車"
        }
        (_, "a car") => "車",
        (_, "an emergency vehicle") => "緊急車輛",
        (_, "a government vehicle") => "政府車輛",
        _ => return None,
    };
    let subject = match subject.as_str() {
        "i" => "我",
        "we" => "我們",
        "you" => "你",
        "they" => "他們",
        _ => return None,
    };
    match part(source, location.span)?.to_ascii_lowercase().as_str() {
        "on the beach" => Some(format!("{subject}可以在海灘上開{vehicle}嗎？")),
        "onto the beach" => Some(format!("{subject}可以開{vehicle}到海灘上嗎？")),
        "on the road" => Some(format!("{subject}可以在道路上開{vehicle}嗎？")),
        "on park roads" => Some(format!("{subject}可以在園區道路上開{vehicle}嗎？")),
        "in the park" => Some(format!("{subject}可以在園區內開{vehicle}嗎？")),
        _ => None,
    }
}

pub(super) fn render(source: &str, q: &Question, context: QuestionContext) -> Option<String> {
    if q.negative || !is(source, q.punctuation, "?") {
        return None;
    }
    let lemma = q.lemma.as_deref();
    let text = match q.kind {
        QuestionKind::Polar
            if matches!(context, QuestionContext::Independent) && lemma == Some("drive") =>
        {
            return driving_permission(source, q);
        }
        QuestionKind::Object
            if optional(source, q.interrogative, "what")
                && optional(source, q.subject, "I")
                && is(source, q.auxiliary, "may")
                && lemma == Some("bring")
                && optional(source, q.action, "bring")
                && q.theme.is_none()
                && q.choice.is_none()
                && q.adjuncts.len() == 1
                && q.adjuncts[0].kind == QuestionAdjunctKind::Accompaniment
                && is(source, q.adjuncts[0].span, "with me") =>
        {
            "我可以隨身帶什麼？"
        }
        QuestionKind::Definition
            if optional(source, q.interrogative, "what")
                && is(source, q.auxiliary, "is")
                && q.adjuncts.is_empty()
                && q.choice.is_some() =>
        {
            let c = q.choice.as_ref()?;
            if !is(source, c.left, "Severe Thunderstorm")
                || !is(source, c.right, "Tornado")
                || !is(source, c.head, "Watch")
                || !is(source, c.connector, "or")
            {
                return None;
            }
            "什麼是嚴重雷暴或龍捲風監視通報？"
        }
        QuestionKind::Definition
            if optional(source, q.interrogative, "what")
                && is(source, q.auxiliary, "is")
                && q.adjuncts.is_empty()
                && q.choice.is_none()
                && (optional(source, q.theme, "NASA's mission")
                    || optional(source, q.theme, "NASA’s mission")
                    || optional(source, q.subject, "NASA's mission")
                    || optional(source, q.subject, "NASA’s mission")) =>
        {
            "NASA 的使命是什麼？"
        }
        QuestionKind::Polar
            if optional(source, q.subject, "I")
                && is(source, q.auxiliary, "can")
                && lemma == Some("interview")
                && optional(source, q.action, "interview")
                && q.choice.is_none()
                && optional(source, q.theme, "a NOAA scientist")
                && q.adjuncts.len() == 1
                && q.adjuncts[0].kind == QuestionAdjunctKind::Purpose
                && is(source, q.adjuncts[0].span, "for my school project") =>
        {
            "我可以為學校專題訪問 NOAA 的科學家嗎？"
        }
        QuestionKind::Polar
            if matches!(context, QuestionContext::Passport)
                && optional(source, q.subject, "I")
                && is(source, q.auxiliary, "can")
                && lemma == Some("renew")
                && optional(source, q.action, "renew")
                && q.theme.is_none()
                && q.choice.is_none()
                && q.adjuncts.len() == 1
                && q.adjuncts[0].kind == QuestionAdjunctKind::Context
                && is(source, q.adjuncts[0].span, "at an acceptance facility") =>
        {
            "我能在護照受理機構辦理換發嗎？"
        }
        QuestionKind::Subject
            if optional(source, q.interrogative, "who")
                && is(source, q.auxiliary, "can")
                && lemma == Some("get")
                && optional(source, q.action, "get")
                && optional(source, q.theme, "Medicare Part D")
                && q.subject.is_none()
                && q.choice.is_none()
                && q.adjuncts.is_empty()
                && matches!(context, QuestionContext::Eligibility) =>
        {
            "哪些人可以參加 Medicare Part D？"
        }
        _ => return None,
    };
    Some(text.to_owned())
}
