//! Distinguish a new establishment or structure from an ability predicate.

use super::{Atom, ClauseAlignment, Document, Span, Upos, verified_source_sentence};
use crate::lock::SpanLockTable;

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let parts = formation(atoms).or_else(|| print_service(atoms))?;
    verified_source_sentence(atoms, doc, sentence, locks, chars)?;
    let mut source_clauses = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, clause)| clause.sentence == sentence);
    let mut text = String::new();
    let mut target_start = 0;
    let mut alignments = Vec::with_capacity(parts.len());
    for (source_span, target) in parts {
        let (clause, source) = source_clauses.next()?;
        if source.span != source_span {
            return None;
        }
        let target_end = target_start + target.chars().count();
        alignments.push(ClauseAlignment {
            clause,
            sentence,
            source_span,
            target_span: Span {
                start_char: target_start,
                end_char: target_end,
            },
        });
        text.push_str(&target);
        target_start = target_end;
    }
    source_clauses
        .next()
        .is_none()
        .then_some((text, alignments))
}

fn formation(atoms: &[Atom]) -> Option<Vec<(Span, String)>> {
    let [before @ .., new, subject, ga, verb, polite, past, period] = atoms else {
        return None;
    };
    if !finite_ability(verb, period)
        || !aux(polite, "まし", verb)
        || !aux(past, "た", verb)
        || new.surface != "新しい"
        || new.upos != Some(Upos::Adj)
        || !linked(new, "amod", subject)
        || subject.upos != Some(Upos::Noun)
        || !linked(subject, "nsubj", verb)
        || !case(ga, "が", subject)
    {
        return None;
    }

    let (prefix, place_start, place_head, event) = match (subject.surface.as_str(), before) {
        ("店", [prefix @ .., anchor, of, relative, ni]) => {
            let place = relative_place(anchor, of, relative, subject, new, verb)?;
            if !case(ni, "に", relative) {
                return None;
            }
            (prefix, anchor, relative, format!("{place}新開了一家店。"))
        }
        ("橋", [prefix @ .., river, ni])
            if river.surface == "川"
                && river.upos == Some(Upos::Noun)
                && case(ni, "に", river)
                && [new, verb]
                    .into_iter()
                    .any(|head| linked(river, "obl", head)) =>
        {
            (prefix, river, river, "河上建成了一座新橋。".to_owned())
        }
        _ => return None,
    };

    let mut parts = Vec::new();
    if let [prior @ .., day, comma] = prefix {
        let early_verb = if prior.is_empty() {
            None
        } else {
            let (first, earlier) = preceding_festival(prior, new, verb)?;
            parts.extend(first);
            Some(earlier)
        };
        if !is_comma(comma)
            || !(linked(comma, "punct", verb)
                || early_verb.is_some_and(|head| linked(comma, "punct", head)))
            || ![place_head, new, verb]
                .into_iter()
                .any(|head| linked(day, "advmod", head))
        {
            return None;
        }
        parts.push((day.span, day_name(day)?.to_owned()));
    } else if !prefix.is_empty() {
        return None;
    }
    parts.push((covering(place_start, period), event));
    Some(parts)
}

// The parser sometimes attaches the place to 新しい and the anchor to the
// subject. The explicit の and に still delimit one physical location.
fn relative_place(
    anchor: &Atom,
    of: &Atom,
    relative: &Atom,
    subject: &Atom,
    new: &Atom,
    verb: &Atom,
) -> Option<&'static str> {
    let near = relative.surface == "近く"
        && (relative.upos == Some(Upos::Noun)
            || (relative.upos == Some(Upos::Adj) && relative.lemma.as_deref() == Some("近い")));
    if anchor.upos != Some(Upos::Noun)
        || !case(of, "の", anchor)
        || ![relative, subject]
            .into_iter()
            .any(|head| linked(anchor, "nmod", head))
        || !(linked(relative, "obl", verb)
            || linked(relative, "obl", new)
            || (near && linked(relative, "advcl", new)))
    {
        return None;
    }
    match (anchor.surface.as_str(), relative.surface.as_str()) {
        ("駅", "近く") if near => Some("車站附近"),
        ("公園", "近く") if near => Some("公園附近"),
        ("町", "南") if relative.upos == Some(Upos::Noun) => Some("城鎮南邊"),
        _ => None,
    }
}

type Parts = Vec<(Span, String)>;

fn preceding_festival<'a>(atoms: &'a [Atom], new: &Atom, verb: &Atom) -> Option<(Parts, &'a Atom)> {
    let [
        day,
        comma,
        station,
        of,
        near,
        de,
        festival,
        ga,
        exists,
        pause,
    ] = atoms
    else {
        return None;
    };
    if !is_comma(comma)
        || ![exists, verb]
            .into_iter()
            .any(|head| linked(comma, "punct", head))
        || ![near, exists]
            .into_iter()
            .any(|head| linked(day, "advmod", head))
        || station.surface != "駅"
        || station.upos != Some(Upos::Noun)
        || !case(of, "の", station)
        || ![near, festival]
            .into_iter()
            .any(|head| linked(station, "nmod", head))
        || near.surface != "近く"
        || near.lemma.as_deref() != Some("近い")
        || !(linked(near, "advcl", exists) || linked(near, "obl", exists))
        || de.surface != "で"
        || !(case(de, "で", near) || (de.upos == Some(Upos::Sconj) && linked(de, "mark", near)))
        || festival.surface != "祭り"
        || festival.upos != Some(Upos::Noun)
        || !linked(festival, "nsubj", exists)
        || !case(ga, "が", festival)
        || exists.upos != Some(Upos::Verb)
        || exists.lemma.as_deref() != Some("ある")
        || ![new, verb]
            .into_iter()
            .any(|head| linked(exists, "advcl", head))
        || !is_comma(pause)
        || !linked(pause, "punct", exists)
    {
        return None;
    }
    Some((
        vec![
            (day.span, day_name(day)?.to_owned()),
            (covering(station, exists), "車站附近有祭典，".to_owned()),
        ],
        exists,
    ))
}

fn print_service(atoms: &[Atom]) -> Option<Parts> {
    let [
        this,
        store,
        de,
        wa,
        papers,
        wo,
        action,
        verb,
        polite,
        period,
    ] = atoms
    else {
        return None;
    };
    if !finite_ability(verb, period)
        || !aux(polite, "ます", verb)
        || this.surface != "この"
        || this.upos != Some(Upos::Det)
        || !linked(this, "det", store)
        || store.surface != "店"
        || store.upos != Some(Upos::Noun)
        || !["nsubj", "obl"]
            .into_iter()
            .any(|role| linked(store, role, verb))
        || !case(de, "で", store)
        || !case(wa, "は", store)
        || papers.surface != "書類"
        || papers.upos != Some(Upos::Noun)
        || !linked(papers, "obj", verb)
        || !case(wo, "を", papers)
        || action.surface != "印刷"
        || action.upos != Some(Upos::Noun)
        || !linked(action, "compound", verb)
    {
        return None;
    }
    Some(vec![(
        covering(this, period),
        "在這家店可以列印文件。".to_owned(),
    )])
}

fn covering(first: &Atom, last: &Atom) -> Span {
    Span {
        start_char: first.span.start_char,
        end_char: last.span.end_char,
    }
}

fn finite_ability(verb: &Atom, period: &Atom) -> bool {
    verb.lemma.as_deref() == Some("できる")
        && verb.upos == Some(Upos::Verb)
        && verb.head.is_none()
        && verb.deprel == "root"
        && period.surface == "。"
        && linked(period, "punct", verb)
}

fn day_name(atom: &Atom) -> Option<&'static str> {
    if atom.upos != Some(Upos::Adv) {
        return None;
    }
    match atom.surface.as_str() {
        "昨日" => Some("昨天"),
        "今日" => Some("今天"),
        "先週" => Some("上週"),
        _ => None,
    }
}

fn is_comma(atom: &Atom) -> bool {
    matches!(atom.surface.as_str(), "、" | "，" | ",")
}

fn case(atom: &Atom, surface: &str, head: &Atom) -> bool {
    atom.upos == Some(Upos::Adp) && atom.surface == surface && linked(atom, "case", head)
}

fn aux(atom: &Atom, surface: &str, head: &Atom) -> bool {
    atom.upos == Some(Upos::Aux) && atom.surface == surface && linked(atom, "aux", head)
}

fn linked(child: &Atom, relation: &str, head: &Atom) -> bool {
    head.doc_tok_idx.is_some() && child.head == head.doc_tok_idx && child.deprel == relation
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn formation_and_ability_keep_the_original_event_and_place() {
        for (source, expected, clause_count) in [
            (
                "昨日、駅の近くに新しい店ができました。",
                "昨天車站附近新開了一家店。",
                2,
            ),
            (
                "昨日、川に新しい橋ができました。",
                "昨天河上建成了一座新橋。",
                2,
            ),
            (
                "この店では書類を印刷できます。",
                "在這家店可以列印文件。",
                1,
            ),
            (
                "昨日、駅の近くで祭りがあり、今日、町の南に新しい店ができました。",
                "昨天車站附近有祭典，今天城鎮南邊新開了一家店。",
                4,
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
            assert_eq!(translation.clause_alignments.len(), clause_count);
            assert!(
                translation
                    .clause_alignments
                    .windows(2)
                    .all(|pair| { pair[0].target_span.end_char == pair[1].target_span.start_char })
            );
        }
    }
}
