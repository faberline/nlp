//! Distinguish acknowledgment of a mistake from permission for an action.

use super::{
    Atom, ClauseAlignment, Document, Span, Upos, render_clause_parts, verified_source_sentence,
};
use crate::lock::SpanLockTable;

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let (period, finite) = atoms.split_last()?;
    let (arguments, verb, negative) = match finite {
        [args @ .., verb, polite, neg, copula, past]
            if aux(polite, "ませ", verb)
                && aux(neg, "ん", verb)
                && aux(copula, "でし", verb)
                && aux(past, "た", verb) =>
        {
            (args, verb, true)
        }
        [args @ .., verb, polite, past] if aux(polite, "まし", verb) && aux(past, "た", verb) => {
            (args, verb, false)
        }
        _ => return None,
    };
    if verb.lemma.as_deref() != Some("認める")
        || verb.upos != Some(Upos::Verb)
        || verb.deprel != "root"
        || verb.head.is_some()
        || period.surface != "。"
        || !linked(period, "punct", verb)
    {
        return None;
    }

    let topic_index = arguments.iter().position(|word| word.surface == "は")?;
    let (subject, topic_and_rest) = arguments.split_at(topic_index);
    let [topic, date, comma, complement @ ..] = topic_and_rest else {
        return None;
    };
    let actor = subject.last()?;
    if nominal(subject)?.as_str() != "担当者"
        || !case(topic, "は", actor)
        || date.surface != "昨日"
        || date.upos != Some(Upos::Adv)
        || !matches!(comma.surface.as_str(), "、" | "，" | ",")
        || !linked(comma, "punct", verb)
    {
        return None;
    }

    let (action, embedded) =
        mistake(complement, verb, negative).or_else(|| permission(complement, verb, negative))?;
    // A surface topic and date can attach to the object marked as a verb, or
    // to the embedded action. Only admit those known attachments within an
    // otherwise fully verified frame, and keep both roles with one event.
    let attached = |head| linked(actor, "nsubj", head) && linked(date, "advmod", head);
    if !attached(verb) && !embedded.is_some_and(attached) {
        return None;
    }

    let sentence_span = verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    render_clause_parts(
        doc,
        sentence,
        [
            (
                Span {
                    start_char: sentence_span.start_char,
                    end_char: comma.span.start_char,
                },
                "承辦人昨天".to_owned(),
            ),
            (
                Span {
                    start_char: comma.span.end_char,
                    end_char: sentence_span.end_char,
                },
                action.to_owned(),
            ),
        ],
    )
}

fn mistake<'a>(
    atoms: &'a [Atom],
    verb: &Atom,
    negative: bool,
) -> Option<(&'static str, Option<&'a Atom>)> {
    let [owner @ .., of, error, wo] = atoms else {
        return None;
    };
    let holder = owner.last()?;
    if !case(of, "の", holder) || !case(wo, "を", error) || !linked(error, "obj", verb) {
        return None;
    }
    let holder_name = nominal(owner)?;
    let nominal_error = matches!(error.surface.as_str(), "間違い" | "誤り")
        && error.upos == Some(Upos::Noun)
        && linked(holder, "nmod", error);
    let recovered_nominal = holder_name == "自分"
        && error.surface == "間違い"
        && error.upos == Some(Upos::Verb)
        && error.lemma.as_deref() == Some("間違う")
        && linked(holder, "nmod", verb);
    if !nominal_error && !recovered_nominal {
        return None;
    }
    let translation = match (holder_name.as_str(), negative) {
        ("自分", false) => "承認了自己的錯誤。",
        ("自分", true) => "沒有承認自己的錯誤。",
        ("同僚", false) => "承認同事犯了錯。",
        ("同僚", true) => "沒有承認同事犯了錯。",
        _ => return None,
    };
    Some((translation, recovered_nominal.then_some(error)))
}

fn permission<'a>(
    atoms: &'a [Atom],
    verb: &Atom,
    negative: bool,
) -> Option<(&'static str, Option<&'a Atom>)> {
    let [
        student,
        ga,
        meeting,
        event_object,
        record,
        nominalizer,
        object,
    ] = atoms
    else {
        return None;
    };
    if student.surface != "学生"
        || student.upos != Some(Upos::Noun)
        || !case(ga, "が", student)
        || !linked(student, "nsubj", record)
        || meeting.surface != "会議"
        || meeting.upos != Some(Upos::Noun)
        || !case(event_object, "を", meeting)
        || !linked(meeting, "obj", record)
        || record.surface != "録音する"
        || record.upos != Some(Upos::Verb)
        || !linked(record, "acl", nominalizer)
        || nominalizer.surface != "こと"
        || nominalizer.upos != Some(Upos::Noun)
        || !case(object, "を", nominalizer)
        || !linked(nominalizer, "obj", verb)
    {
        return None;
    }
    let translation = if negative {
        "沒有允許學生錄下會議。"
    } else {
        "允許學生錄下會議。"
    };
    Some((translation, Some(record)))
}

fn nominal(atoms: &[Atom]) -> Option<String> {
    let (head, parts) = atoms.split_last()?;
    (head.upos == Some(Upos::Noun)
        && parts
            .iter()
            .all(|word| word.upos == Some(Upos::Noun) && linked(word, "compound", head)))
    .then(|| atoms.iter().map(|word| word.surface.as_str()).collect())
}

fn case(word: &Atom, surface: &str, head: &Atom) -> bool {
    word.surface == surface && word.upos == Some(Upos::Adp) && linked(word, "case", head)
}

fn aux(word: &Atom, surface: &str, head: &Atom) -> bool {
    word.surface == surface && word.upos == Some(Upos::Aux) && linked(word, "aux", head)
}

fn linked(child: &Atom, relation: &str, head: &Atom) -> bool {
    head.doc_tok_idx.is_some() && child.head == head.doc_tok_idx && child.deprel == relation
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn keeps_the_mistake_owner_polarity_and_permission_recipient() {
        for (source, expected) in [
            (
                "担当者は昨日、自分の間違いを認めました。",
                "承辦人昨天承認了自己的錯誤。",
            ),
            (
                "担当者は昨日、自分の誤りを認めませんでした。",
                "承辦人昨天沒有承認自己的錯誤。",
            ),
            (
                "担当者は昨日、同僚の誤りを認めました。",
                "承辦人昨天承認同事犯了錯。",
            ),
            (
                "担当者は昨日、学生が会議を録音することを認めました。",
                "承辦人昨天允許學生錄下會議。",
            ),
        ] {
            let translation = analyze_and_translate(
                source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(translation.target_text, expected, "{source}");
            let [first, second] = translation.clause_alignments.as_slice() else {
                panic!("expected two source clauses in {source}");
            };
            assert_eq!(first.target_span.end_char, second.target_span.start_char);
            assert_eq!(second.target_span.end_char, expected.chars().count());
        }
    }
}
