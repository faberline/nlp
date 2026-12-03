//! Preserve the concession or condition linking weather to a service desk.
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
    let [weather, ga, change, tense, relation] = &atoms[..comma_at] else {
        return None;
    };
    let weather_text = match weather.surface.as_str() {
        "雨" => "雨勢",
        "風" => "風勢",
        _ => return None,
    };
    let comma = &atoms[comma_at];
    if ga.surface != "が"
        || !linked(ga, "case", weather)
        || !linked(weather, "nsubj", change)
        || change.upos != Some(Upos::Verb)
        || change.lemma.as_deref().unwrap_or(&change.surface) != "強まる"
        || !linked(tense, "aux", change)
        || !linked(relation, "mark", change)
        || !linked(comma, "punct", change)
    {
        return None;
    }
    let (prefix, result) = match (tense.surface.as_str(), relation.surface.as_str()) {
        ("た", "ものの") => (
            format!("雖然{weather_text}變大，"),
            continued_service(&atoms[comma_at + 1..], change)?,
        ),
        ("よう", "なら") => (
            format!("如果{weather_text}轉強，"),
            move_service(&atoms[comma_at + 1..], change)?,
        ),
        _ => return None,
    };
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

fn continued_service(atoms: &[Atom], change: &Atom) -> Option<String> {
    let (place, desk, case, tail) = service_desk(atoms)?;
    let [plan, according, action, voice, past, end] = tail else {
        return None;
    };
    if case.surface != "は"
        || !linked(desk, "nsubj", action)
        || plan.surface != "予定"
        || according.surface != "どおり"
        || !linked(plan, "compound", according)
        || !linked(according, "obl", action)
        || action.lemma.as_deref() != Some("続ける")
        || voice.lemma.as_deref() != Some("られる")
        || !linked(voice, "aux", action)
        || past.surface != "た"
        || !linked(past, "aux", action)
        || !finite_result(action, change, end)
    {
        return None;
    }
    Some(format!("{place}服務台仍照原定安排繼續運作。"))
}

fn move_service(atoms: &[Atom], change: &Atom) -> Option<String> {
    let (place, desk, case, tail) = service_desk(atoms)?;
    let [entry, no, inner, side, he, action, end] = tail else {
        return None;
    };
    if case.surface != "を"
        || !linked(desk, "obj", action)
        || entry.surface != "入口"
        || no.surface != "の"
        || !linked(no, "case", entry)
        || !linked(entry, "nmod", side)
        || inner.surface != "内"
        || side.surface != "側"
        || !linked(inner, "compound", side)
        || he.surface != "へ"
        || !linked(he, "case", side)
        || !linked(side, "obl", action)
        || action.surface != "移す"
        || !finite_result(action, change, end)
    {
        return None;
    }
    Some(format!("就把{place}服務台移到入口內側。"))
}

fn service_desk(atoms: &[Atom]) -> Option<(&'static str, &Atom, &Atom, &[Atom])> {
    let [building, side, no, desk, case, tail @ ..] = atoms else {
        return None;
    };
    let place = match (building.surface.as_str(), side.surface.as_str()) {
        ("屋", "外") => "戶外",
        ("屋", "内") => "室內",
        _ => return None,
    };
    if !linked(building, "compound", side)
        || !linked(side, "nmod", desk)
        || no.surface != "の"
        || !linked(no, "case", side)
        || desk.surface != "受付"
        || !linked(case, "case", desk)
    {
        return None;
    }
    Some((place, desk, case, tail))
}

fn finite_result(action: &Atom, change: &Atom, end: &Atom) -> bool {
    action.upos == Some(Upos::Verb)
        && action.deprel == "root"
        && action.head.is_none()
        && linked(change, "advcl", action)
        && end.surface == "。"
        && linked(end, "punct", action)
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
    fn weather_concession_and_prospective_condition_stay_distinct() {
        for (source, expected) in [
            (
                "風が強まったものの、屋外の受付は予定どおり続けられた。",
                "雖然風勢變大，戶外服務台仍照原定安排繼續運作。",
            ),
            (
                "風が強まるようなら、屋外の受付を入口の内側へ移す。",
                "如果風勢轉強，就把戶外服務台移到入口內側。",
            ),
        ] {
            let translated = translate(source);
            assert_eq!(translated.target_text, expected);
            let [first, second] = translated.clause_alignments.as_slice() else {
                panic!("expected two aligned clauses");
            };
            assert_eq!(first.source_span.end_char, 9);
            assert_eq!(first.target_span.end_char, second.target_span.start_char);
        }
    }

    #[test]
    fn cause_and_other_destination_remain_on_their_own_paths() {
        assert_eq!(
            translate("雨が強まったので、屋外の受付は予定どおり続けられた。").target_text,
            "因為雨強まっ了，屋外面的受付被如期持續了。"
        );
        assert_eq!(
            translate("雨が強まるようなら、屋外の受付を建物の外側へ移す。").target_text,
            "如果雨強まる，往建物外面側搬遷屋外面的受付。"
        );
    }
}
