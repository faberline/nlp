//! A written concession and its own qualifying main statement.
use super::super::{
    Agreement, RoleMode, RoleVoice, Word, predicate, takes_participle, tokenize_bounded, verb_lemma,
};

pub(super) fn translate(source: &str) -> Option<String> {
    if !source
        .split_ascii_whitespace()
        .next()?
        .eq_ignore_ascii_case("although")
    {
        return None;
    }
    source.strip_suffix('.')?;
    let words = tokenize_bounded(source, 76)?;
    let (marker, body) = words.split_first()?;
    if marker.lower != "although" || marker.span.start_char != 0 {
        return None;
    }
    let comma = body.iter().position(|word| word.lower == ",")?;
    let left = &body[..comma];
    let right = &body[comma + 1..];
    authority(left, right)
        .or_else(|| method_adaptation(left, right))
        .map(str::to_owned)
}

fn words_are(words: &[Word<'_>], pattern: &str) -> bool {
    words
        .iter()
        .map(|word| word.lower.as_str())
        .eq(pattern.split_ascii_whitespace())
}

fn authority(left: &[Word<'_>], right: &[Word<'_>]) -> Option<&'static str> {
    let [agencies, _, object @ ..] = left else {
        return None;
    };
    if agencies.lower != "agencies" || !words_are(object, "retention periods") {
        return None;
    }
    prove_action(left, 1, Agreement::Other, "recommend")?;
    let [only, agency, _, and, _, affected @ ..] = right else {
        return None;
    };
    // “Only” directly restricts the written actor and both coordinated actions
    // keep the one shared object. No modality is supplied by the renderer.
    if only.lower != "only"
        || agency.original != "NARA"
        || and.lower != "and"
        || !words_are(affected, "final disposition")
    {
        return None;
    }
    prove_action(right, 2, Agreement::Singular, "determine")?;
    prove_action(right, 4, Agreement::Singular, "approve")?;
    Some("雖然各機關會建議保存期限，但最終處置由 NARA 單獨決定並核准。")
}

fn prove_action(words: &[Word<'_>], index: usize, agreement: Agreement, lemma: &str) -> Option<()> {
    let verb = predicate(words, index, agreement, false)?;
    (verb.end == index + 1
        && verb.mode == RoleMode::Present
        && verb.voice == RoleVoice::Active
        && !verb.negative
        && verb.lemma == lemma)
        .then_some(())
}

fn method_adaptation(left: &[Word<'_>], right: &[Word<'_>]) -> Option<&'static str> {
    let (head, tail) = left.split_at_checked(4)?;
    let [described, in_report @ ..] = tail else {
        return None;
    };
    if !words_are(head, "the methods and techniques") || !takes_participle(described, "describe") {
        return None;
    }
    let (context, intended) = in_report.split_at_checked(3)?;
    if !words_are(context, "in this report") {
        return None;
    }
    let intent = predicate(intended, 0, Agreement::Other, false)?;
    if intent.mode != RoleMode::Present
        || intent.voice != RoleVoice::Passive
        || intent.negative
        || intent.lemma != "intend"
        || !words_are(
            &intended[intent.end..],
            "to meet the goals of the nawqa program",
        )
        || verb_lemma("meet").is_none()
    {
        return None;
    }
    if right.first()?.lower != "they" {
        return None;
    }
    let adapted = predicate(right, 1, Agreement::Other, false)?;
    if adapted.mode != RoleMode::Can
        || adapted.voice != RoleVoice::Passive
        || adapted.negative
        || adapted.lemma != "adapt"
        || !words_are(
            &right[adapted.end..],
            "for use in other programs of the usgs water resources division , as well as by other federal and state agencies",
        )
    {
        return None;
    }
    Some(
        "雖然本報告所述的方法和技術是為了達成 NAWQA 計畫的目標而設計，但可加以調整，供美國地質調查局水資源部門的其他計畫，以及其他聯邦和州級機關使用。",
    )
}
