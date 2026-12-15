//! Render a reported plan and an explicitly unconfirmed decision.

use super::{
    Atom, Document, Segment, SpanLockTable, Upos, direct_quote_time, is_kana, localize_punct,
    translate_single_ja_term,
};
use crate::lock::LockOrigin;

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn word(atom: &Atom, locks: &SpanLockTable) -> Option<String> {
    if atom.is_locked {
        return locks
            .locks
            .iter()
            .any(|lock| {
                lock.source_span == atom.span && matches!(lock.origin, LockOrigin::Glossary { .. })
            })
            .then(|| atom.surface.clone());
    }
    let text = translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
    (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)
}

/// Recognize the beginning of a quotation only when the actor, time and object
/// all belong to the action governed by the plan noun.
pub(super) fn quoted_plan(
    atoms: &[Atom],
    doc: &Document,
    locks: &SpanLockTable,
) -> Option<(String, usize)> {
    let [actor, ga, time, comma, object, wo, rest @ ..] = atoms else {
        return None;
    };
    let (action, verb, plan, copula) = match rest {
        [action, plan, copula, ..] if action.surface.ends_with("する") => {
            (None, action, plan, copula)
        }
        [action, verb, plan, copula, ..] if verb.surface == "する" => {
            (Some(action), verb, plan, copula)
        }
        _ => return None,
    };
    if [ga, time, comma, wo, verb, plan, copula]
        .iter()
        .any(|a| a.is_locked)
        || !matches!(actor.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron))
        || !matches!(object.upos, Some(Upos::Noun | Upos::Propn))
        || verb.upos != Some(Upos::Verb)
        || ga.surface != "が"
        || !linked(ga, "case", actor)
        || !linked(actor, "nsubj", verb)
        || !linked(time, "advmod", verb)
        || comma.surface != "、"
        || wo.surface != "を"
        || !linked(wo, "case", object)
        || !linked(object, "obj", verb)
        || !linked(verb, "advcl", plan)
        || plan.surface != "予定"
        || copula.surface != "だ"
        || !linked(copula, "aux", plan)
    {
        return None;
    }
    let end = copula.span.end_char;
    if atoms
        .iter()
        .find(|a| a.span.start_char >= end)
        .is_some_and(|a| a.surface != "。")
    {
        return None;
    }
    let action_text = if let Some(action) = action {
        if action.is_locked || !linked(action, "compound", verb) {
            return None;
        }
        word(action, locks)?
    } else {
        let stem = verb.surface.strip_suffix("する")?;
        if stem.is_empty() {
            return None;
        }
        let text = translate_single_ja_term(stem, None, Some(Upos::Noun));
        (!text.is_empty() && !text.chars().any(is_kana)).then_some(text)?
    };
    let time_text = direct_quote_time(time, doc).or_else(|| {
        matches!(
            time.surface.as_str(),
            "来週" | "来月" | "来年" | "今週" | "来年度"
        )
        .then(|| word(time, locks))
        .flatten()
    })?;
    Some((
        format!(
            "{}預計{}{}{}",
            word(actor, locks)?,
            time_text,
            action_text,
            word(object, locks)?
        ),
        end,
    ))
}

pub(super) fn emit_plan_segment(
    plan: &mut Option<(String, usize)>,
    segment: &Segment,
    out: &mut String,
) -> bool {
    let Some((text, end)) = plan else {
        return false;
    };
    let Segment::Clause {
        span,
        trailing_punct,
        ..
    } = segment
    else {
        return false;
    };
    if span.start_char >= *end || span.end_char > *end {
        return false;
    }
    out.push_str(text);
    text.clear();
    if span.end_char == *end
        && let Some(punct) = trailing_punct
    {
        out.push_str(&localize_punct(punct));
    }
    true
}

/// The embedded question is the subject of a statement of uncertainty.
fn uncertain_status(atoms: &[Atom]) -> Option<&'static str> {
    let [
        pointer,
        plan,
        ga,
        formal,
        ni,
        decide,
        past,
        ka,
        how,
        ka2,
        wa,
        still,
        bright,
        ra,
        ka3,
        de,
        wa2,
        neg,
    ] = atoms
    else {
        return None;
    };
    if atoms.iter().any(|a| a.is_locked)
        || !matches!(pointer.surface.as_str(), "その" | "この")
        || !linked(pointer, "det", plan)
        || plan.surface != "予定"
        || !linked(plan, "nsubj", formal)
        || ga.surface != "が"
        || !linked(ga, "case", plan)
        || formal.surface != "正式"
        || !linked(formal, "advcl", decide)
        || ni.surface != "に"
        || !linked(ni, "case", formal)
        || decide.lemma.as_deref() != Some("決まる")
        || !linked(decide, "advcl", neg)
        || past.surface != "た"
        || !linked(past, "aux", decide)
        || ka.surface != "か"
        || !linked(ka, "discourse", decide)
        || how.surface != "どう"
        || ka2.surface != "か"
        || !linked(ka2, "discourse", how)
        || wa.surface != "は"
        || !linked(wa, "case", how)
        || still.surface != "まだ"
        || !linked(still, "advmod", neg)
        || bright.surface != "明"
        || ra.surface != "ら"
        || !linked(bright, "compound", ra)
        || !linked(ra, "nsubj", neg)
        || ka3.surface != "か"
        || !linked(ka3, "discourse", ra)
        || de.surface != "で"
        || !linked(de, "case", ra)
        || wa2.surface != "は"
        || !linked(wa2, "case", ra)
        || neg.surface != "ない"
    {
        return None;
    }
    Some("這項安排是否已正式定案，目前還不清楚")
}

/// Keep an outer judgment attached to the whole statement of uncertainty.
pub(super) fn scoped_status(atoms: &[Atom], inside_quote: bool) -> Option<String> {
    let terminal = |judgment: &Atom| {
        (judgment.deprel == "root" && judgment.head.is_none())
            || (inside_quote
                && judgment.deprel == "advcl"
                && judgment
                    .head
                    .is_some_and(|head| !atoms.iter().any(|a| a.doc_tok_idx == Some(head))))
    };
    if let Some(status) = uncertain_status(atoms)
        && atoms.last().is_some_and(terminal)
    {
        return Some(status.to_owned());
    }
    let (base, outer) = atoms.split_at_checked(18)?;
    uncertain_status(base)?;
    let inner = base.last()?;
    if outer.iter().any(|a| a.is_locked) {
        return None;
    }
    match outer {
        [to, wa, judgment, neg]
            if to.surface == "と"
                && wa.surface == "は"
                && linked(to, "case", inner)
                && linked(wa, "case", inner)
                && linked(inner, "advcl", judgment)
                && terminal(judgment)
                && neg.surface == "ない"
                && linked(neg, "aux", judgment) =>
        {
            match judgment.lemma.as_deref() {
                Some("言える") => Some("還不能說這項安排是否已正式定案仍不清楚".to_owned()),
                Some("限る") => Some("這項安排是否已正式定案，未必仍不清楚".to_owned()),
                _ => None,
            }
        }
        [to, judgment]
            if to.surface == "と"
                && linked(to, "case", inner)
                && linked(inner, "advcl", judgment)
                && (judgment.lemma.as_deref() == Some("言える")
                    || judgment.surface == "言える")
                && terminal(judgment) =>
        {
            Some("可以說這項安排是否已正式定案仍不清楚".to_owned())
        }
        _ => None,
    }
}
