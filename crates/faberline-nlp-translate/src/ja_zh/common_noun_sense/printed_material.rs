//! Resolve a handout or physical print only when the source supplies its context.

use super::{Context, like};
use crate::ja_zh::{
    Atom, Document, LOCKED_OBJECT_ATOM, Upos, dasu_case_link, daytime, nominal_possession,
};

pub(super) const ORIGIN: &str = "__ja_printout_origin:";

pub(super) fn is_printout(atom: &Atom) -> bool {
    atom.surface == "プリント"
        && atom
            .lemma
            .as_deref()
            .is_some_and(|lemma| lemma.starts_with(ORIGIN))
}

pub(super) fn is_handout(context: &Context<'_>, atoms: &[Atom], chars: &[char]) -> bool {
    context.predicate("obj", &["配る", "渡す", "手渡す"])
        && context.case(&["を"])
        && context.relatives().next().is_none()
        && atoms.iter().any(|time| {
            daytime::is_modifier(time)
                && time.head == context.noun.head
                && time.span.end_char <= context.noun.span.start_char
                && chars
                    .get(time.span.start_char..time.span.end_char)
                    .is_some_and(|written| {
                        matches!(
                            written,
                            ['授', '業', '後', ..] | ['授', '業', 'の', '終', 'わ', 'り', 'に']
                        )
                    })
                && !atoms.iter().any(|atom| {
                    time.span.end_char <= atom.span.start_char
                        && atom.span.end_char <= context.noun.span.start_char
                        && (atom.upos == Some(Upos::Verb) || super::boundary(atom))
                })
        })
}

pub(super) fn bind_origin(atoms: &mut Vec<Atom>, doc: &Document, chars: &[char]) {
    let (actor, start) = match atoms.as_slice() {
        [actor, topic, ..]
            if actor.deprel == "nsubj"
                && matches!(topic.surface.as_str(), "は" | "が")
                && dasu_case_link(actor, topic) =>
        {
            (Some(actor), 2)
        }
        _ => (None, 0),
    };
    let [
        printer,
        origin,
        out,
        link,
        come,
        past,
        paper,
        object_case,
        destination,
        destination_case,
        placement,
        ..,
    ] = &atoms[start..]
    else {
        return;
    };
    let printer_reading = match printer.surface.as_str() {
        "プリンター" => "印表機",
        "印刷機" => "印刷機",
        _ => return,
    };
    let (Some(out_id), Some(come_id), Some(paper_id), Some(owner)) = (
        out.doc_tok_idx,
        come.doc_tok_idx,
        paper.doc_tok_idx,
        paper.head,
    ) else {
        return;
    };
    let material = if paper.is_locked {
        if paper.lemma.as_deref() != Some(LOCKED_OBJECT_ATOM)
            || !nominal_possession::whole_nominal_lock(paper, doc)
            || chars.get(paper.span.start_char..paper.span.end_char)
                != Some(&['プ', 'リ', 'ン', 'ト'])
        {
            return;
        }
        paper.surface.as_str()
    } else if paper.surface == "プリント" && paper.upos == Some(Upos::Noun) {
        "紙張"
    } else {
        return;
    };
    let paper_index = start + 6;
    let relative = &atoms[start..=paper_index];
    if actor
        .is_some_and(|actor| !matches!(actor.head, Some(head) if head == out_id || head == owner))
        || printer.deprel != "obl"
        || printer.head != Some(out_id)
        || origin.surface != "から"
        || !dasu_case_link(printer, origin)
        || !like(out, &["出る"])
        || out.upos != Some(Upos::Verb)
        || out.deprel != "advcl"
        || out.head != Some(come_id)
        || link.surface != "て"
        || link.deprel != "mark"
        || link.head != Some(out_id)
        || !like(come, &["くる", "来る"])
        || come.upos != Some(Upos::Verb)
        || come.deprel != "acl"
        || come.head != Some(paper_id)
        || past.surface != "た"
        || past.deprel != "aux"
        || past.head != Some(come_id)
        || paper.deprel != "obj"
        || object_case.surface != "を"
        || !dasu_case_link(paper, object_case)
        || destination.head != Some(owner)
        || destination.deprel != "obl"
        || !like(destination, &["床", "机", "テーブル", "棚"])
        || destination_case.surface != "に"
        || !dasu_case_link(destination, destination_case)
        || placement.doc_tok_idx != Some(owner)
        || placement.deprel != "root"
        || placement.upos != Some(Upos::Verb)
        || !like(placement, &["置く"])
        || atoms
            .iter()
            .enumerate()
            .any(|(index, atom)| atom.is_locked && index != paper_index)
        || relative
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
        || !relative.iter().all(|atom| {
            atom.doc_tok_idx
                .and_then(|token| doc.tokens.get(token))
                .is_some_and(|original| original.span == atom.span)
        })
    {
        return;
    }

    let has_actor = actor.is_some();
    let mut printed_phrase = paper.clone();
    printed_phrase.span.start_char = printer.span.start_char;
    // Keep the caller's whole object placeholder inside the reading.
    printed_phrase.surface = "プリント".to_owned();
    printed_phrase.upos = Some(Upos::Noun);
    printed_phrase.is_locked = false;
    printed_phrase.lemma = Some(format!("{ORIGIN}{printer_reading}印出的{material}"));
    // A written topic belongs to the placement, even when the analyzer
    // attaches it to 出る inside the relative.
    if has_actor {
        atoms[0].head = Some(owner);
    }
    atoms.splice(start..=paper_index, [printed_phrase]);
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;

    const PLACED_SHEET: &str = "私はプリンターから出てきたプリントを机に置きました。";

    #[test]
    fn classroom_and_printer_contexts_keep_the_noun_distinct_from_the_action() {
        for source_hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = source_hint;
            let glossary = TranslationGlossary::new();
            for (source, expected) in [
                (
                    "授業の終わりに、先生はプリントを配りました。",
                    "下課時，老師發放了講義。",
                ),
                (
                    "授業後、私はプリントを渡して、駅まで歩きました。",
                    "下課後，我把講義交出去，走到車站了。",
                ),
                (PLACED_SHEET, "我把印表機印出的紙張放在書桌上了。"),
                ("私は申込書をプリントしました。", "我列印了申請表。"),
            ] {
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(result.target_text, expected, "{source}");
            }
        }
    }

    #[test]
    fn a_caller_object_keeps_its_span_inside_the_printer_origin_phrase() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let mut glossary = TranslationGlossary::new();
        glossary.objects.push(GlossaryEntry {
            canonical: "プリント".to_owned(),
            surfaces: vec!["プリント".to_owned()],
            targets: [(TargetVariant::ZhHant, "指定印件".to_owned())].into(),
            ..GlossaryEntry::default()
        });
        let result =
            analyze_and_translate(PLACED_SHEET, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(result.target_text, "我把印表機印出的指定印件放在書桌上了。");
        let [hit] = result.glossary_hits.as_slice() else {
            panic!("expected one glossary hit");
        };
        assert_eq!(
            (hit.source_span.start_char, hit.source_span.end_char),
            (13, 17)
        );
        assert_eq!(
            result
                .target_text
                .chars()
                .skip(hit.target_span.start_char)
                .take(hit.target_span.end_char - hit.target_span.start_char)
                .collect::<String>(),
            "指定印件"
        );
    }
}
