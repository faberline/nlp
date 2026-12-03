//! Keep application obligations attached to their conditions and actions.
use super::{Atom, ClauseAlignment, Document, Span, Upos, ordinary_quote};
use crate::lock::SpanLockTable;

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let comma_at = atoms.iter().position(|atom| atom.surface == "、")?;
    let (comma, after) = atoms[comma_at..].split_first()?;
    let before = &atoms[..comma_at];
    let (prefix, result) =
        rewriting(before, comma, after).or_else(|| attaching_copy(before, comma, after))?;
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if atoms.iter().any(|atom| atom.is_locked)
        || !atoms
            .windows(2)
            .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
        || locks.locks.iter().any(|lock| {
            lock.source_span.start_char < span.end_char
                && span.start_char < lock.source_span.end_char
        })
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
        || ordinary_quote::prefix_touches_quote(chars, doc, 0, span.start_char)
    {
        return None;
    }
    let mut clauses = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, clause)| clause.sentence == sentence);
    let (first_id, first) = clauses.next()?;
    let (second_id, second) = clauses.next()?;
    if clauses.next().is_some()
        || first.span.start_char != span.start_char
        || first.span.end_char != comma.span.start_char
        || second.span.start_char != comma.span.end_char
        || second.span.end_char != span.end_char
    {
        return None;
    }
    let split = prefix.chars().count();
    let text = format!("{prefix}{result}");
    let alignments = [
        (first_id, first.span, 0, split),
        (second_id, second.span, split, text.chars().count()),
    ]
    .into_iter()
    .map(
        |(clause, source_span, start_char, end_char)| ClauseAlignment {
            clause,
            sentence,
            source_span,
            target_span: Span {
                start_char,
                end_char,
            },
        },
    )
    .collect();
    Some((text, alignments))
}

fn rewriting(
    before: &[Atom],
    comma: &Atom,
    after: &[Atom],
) -> Option<(&'static str, &'static str)> {
    let [application, form, ni, entry, omission, ga, exists, ba] = before else {
        return None;
    };
    let [
        counter,
        de,
        applicant,
        applicant_case,
        rewrite,
        must_not,
        ba_obligation,
        nara,
        nai,
        end,
    ] = after
    else {
        return None;
    };
    if application.surface != "申請"
        || form.surface != "書"
        || !linked(application, "compound", form)
        || !linked(form, "obl", omission)
        || ni.surface != "に"
        || !linked(ni, "case", form)
        || !missing_entry(entry, omission, ga, exists)
        || exists.lemma.as_deref() != Some("ある")
        || !linked(exists, "advcl", rewrite)
        || ba.surface != "ば"
        || !linked(ba, "mark", exists)
        || !linked(comma, "punct", exists)
        || !matches!(counter.surface.as_str(), "窓口" | "受付")
        || !linked(counter, "obl", rewrite)
        || de.surface != "で"
        || !linked(de, "case", counter)
        || applicant.surface != "本人"
        || !linked(applicant, "nsubj", rewrite)
        || applicant_case.surface != "が"
        || !linked(applicant_case, "case", applicant)
        || rewrite.lemma.as_deref() != Some("書き直す")
        || !finite(rewrite, end)
        || must_not.surface != "なけれ"
        || !linked(must_not, "aux", rewrite)
        || ba_obligation.surface != "ば"
        || !linked(ba_obligation, "mark", rewrite)
        || nara.surface != "なら"
        || !linked(nara, "mark", rewrite)
        || nai.surface != "ない"
        || !linked(nai, "aux", rewrite)
    {
        return None;
    }
    Some(("申請表若有漏填，", "申請人就必須在櫃台親自重填。"))
}

fn attaching_copy(
    before: &[Atom],
    comma: &Atom,
    after: &[Atom],
) -> Option<(&'static str, &'static str)> {
    let [application, no_time, occasion, wa] = before else {
        return None;
    };
    let [
        entry,
        omission,
        ga,
        absent,
        te,
        mo,
        id,
        proof,
        no_copy,
        copy,
        wo,
        attach,
        action,
        need,
        need_case,
        exists,
        end,
    ] = after
    else {
        return None;
    };
    if application.surface != "申請"
        || !linked(application, "nmod", occasion)
        || no_time.surface != "の"
        || !linked(no_time, "case", application)
        || occasion.surface != "際"
        || !linked(occasion, "nsubj", omission)
        || wa.surface != "は"
        || !linked(wa, "case", occasion)
        || !linked(comma, "punct", exists)
        || !missing_entry(entry, omission, ga, absent)
        || absent.lemma.as_deref() != Some("ない")
        || !linked(absent, "advcl", action)
        || te.surface != "て"
        || !linked(te, "mark", absent)
        || mo.surface != "も"
        || !linked(mo, "discourse", absent)
        || id.surface != "身分"
        || !linked(id, "compound", proof)
        || proof.surface != "証"
        || !linked(proof, "nmod", copy)
        || no_copy.surface != "の"
        || !linked(no_copy, "case", proof)
        || copy.surface != "コピー"
        || !linked(copy, "obj", action)
        || wo.surface != "を"
        || !linked(wo, "case", copy)
        || attach.surface != "添付"
        || !linked(attach, "compound", action)
        || action.surface != "する"
        || !linked(action, "advcl", need)
        || need.surface != "必要"
        || !linked(need, "advcl", exists)
        || need_case.surface != "が"
        || !linked(need_case, "case", need)
        || exists.surface != "ある"
        || !finite(exists, end)
    {
        return None;
    }
    Some(("申請時，", "即使沒有漏填，也必須附上身分證件影本。"))
}

fn missing_entry(entry: &Atom, omission: &Atom, ga: &Atom, state: &Atom) -> bool {
    matches!(entry.surface.as_str(), "記入" | "記載")
        && linked(entry, "obl", omission)
        && omission.surface == "漏れ"
        && linked(omission, "nsubj", state)
        && ga.surface == "が"
        && linked(ga, "case", omission)
}

fn finite(verb: &Atom, end: &Atom) -> bool {
    verb.upos == Some(Upos::Verb)
        && verb.deprel == "root"
        && verb.head.is_none()
        && end.surface == "。"
        && linked(end, "punct", verb)
}

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    fn translate(source: &str) -> crate::TranslatedDocument {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn omission_conditions_govern_the_right_application_action() {
        for (source, expected) in [
            (
                "申請書に記載漏れがあれば、受付で本人が書き直さなければならない。",
                "申請表若有漏填，申請人就必須在櫃台親自重填。",
            ),
            (
                "申請の際は、記載漏れがなくても身分証のコピーを添付する必要がある。",
                "申請時，即使沒有漏填，也必須附上身分證件影本。",
            ),
        ] {
            let translated = translate(source);
            assert_eq!(translated.target_text, expected);
            let [first, second] = translated.clause_alignments.as_slice() else {
                panic!("expected two aligned clauses");
            };
            assert_eq!(first.target_span.end_char, second.target_span.start_char);
        }
    }

    #[test]
    fn a_negated_attachment_obligation_does_not_become_a_requirement() {
        let source = "申請の際は、記入漏れがなくても身分証のコピーを添付する必要がない。";
        assert_eq!(
            translate(source).target_text,
            "申請的之際，記入不漏れ的，不添付必要的身分證的影印。"
        );
    }
}
