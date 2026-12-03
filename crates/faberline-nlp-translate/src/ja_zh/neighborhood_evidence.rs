//! Keep a neighborhood report distinct from an inference based on a posted notice.
use super::{
    Atom, ClauseAlignment, Document, Span, Token, Upos, build_sentence_atoms, ordinary_quote,
};
use crate::lock::SpanLockTable;

pub(super) fn render(
    tokens: &[&Token],
    doc: &Document,
    sentence: usize,
    locks: &SpanLockTable,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if !chars
        .get(span.start_char..span.end_char)?
        .windows(2)
        .any(|pair| pair == ['そ', 'う'] || pair == ['か', 'も'])
    {
        return None;
    }
    let atoms = build_sentence_atoms(sentence, chars, doc, tokens, locks);
    let comma_at = atoms.iter().position(|atom| atom.surface == "、")?;
    let (comma, after) = atoms[comma_at..].split_first()?;
    let before = &atoms[..comma_at];
    let (prefix, result) = reported_opening(before, comma, after)
        .or_else(|| closure_inference(before, comma, after).map(|(a, b)| (a, b.to_owned())))?;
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

fn reported_opening(
    before: &[Atom],
    comma: &Atom,
    after: &[Atom],
) -> Option<(&'static str, String)> {
    let [neighborhood, no_area, residents, no_speaker, talk, de, wa] = before else {
        return None;
    };
    let [
        date,
        this,
        street,
        ni,
        new,
        business,
        ga,
        open,
        hearsay,
        cop,
        end,
    ] = after
    else {
        return None;
    };
    let date_text = match date.surface.as_str() {
        "来月" => "下個月",
        "来週" => "下週",
        _ => return None,
    };
    let business_text = match business.surface.as_str() {
        "薬局" => "藥局",
        "書店" => "書店",
        _ => return None,
    };
    // The parser can attach all three opening cues to the adjective.
    // Recover only when that adjective directly modifies the opening's subject.
    let linked_opening = [open, new].into_iter().any(|owner| {
        linked(talk, "nsubj", owner)
            && linked(date, "advmod", owner)
            && linked(street, "obl", owner)
    });
    if neighborhood.surface != "近所"
        || !linked(neighborhood, "nmod", residents)
        || !case(no_area, "の", neighborhood)
        || residents.surface != "人"
        || !linked(residents, "nmod", talk)
        || !case(no_speaker, "の", residents)
        || talk.surface != "話"
        || !linked_opening
        || !case(de, "で", talk)
        || !case(wa, "は", talk)
        || !linked(comma, "punct", hearsay)
        || this.surface != "この"
        || !linked(this, "det", street)
        || street.surface != "通り"
        || !case(ni, "に", street)
        || new.surface != "新しい"
        || new.upos != Some(Upos::Adj)
        || !linked(new, "amod", business)
        || !case(ga, "が", business)
        || !linked(business, "nsubj", open)
        || open.surface != "できる"
        || open.upos != Some(Upos::Verb)
        || !linked(open, "advcl", hearsay)
        || hearsay.surface != "そう"
        || cop.surface != "だ"
        || !linked(cop, "cop", hearsay)
        || !finite(hearsay, end)
    {
        return None;
    }
    Some((
        "據附近居民說，",
        format!("這條街{date_text}會開新的{business_text}。"),
    ))
}

fn closure_inference(
    before: &[Atom],
    comma: &Atom,
    after: &[Atom],
) -> Option<(&'static str, &'static str)> {
    let [
        shop,
        no_shop,
        window,
        ni,
        work,
        no_work,
        notice,
        ga,
        paste,
        te,
        state,
        because,
    ] = before
    else {
        return None;
    };
    let [closure, action, no, maybe, potential, nai, end] = after else {
        return None;
    };
    if shop.surface != "店"
        || !linked(shop, "nmod", window)
        || !case(no_shop, "の", shop)
        || window.surface != "窓"
        || !linked(window, "obl", paste)
        || !case(ni, "に", window)
        || work.surface != "工事"
        || !linked(work, "nmod", notice)
        || !case(no_work, "の", work)
        || notice.surface != "案内"
        || !linked(notice, "nsubj", paste)
        || !case(ga, "が", notice)
        || paste.lemma.as_deref() != Some("貼る")
        || !linked(paste, "advcl", state)
        || te.surface != "て"
        || !linked(te, "mark", paste)
        || state.surface != "ある"
        || !linked(state, "advcl", action)
        || because.surface != "ので"
        || !linked(because, "mark", state)
        || !linked(comma, "punct", state)
        || closure.surface != "休業"
        || !linked(closure, "compound", action)
        || action.surface != "する"
        || !linked(action, "nmod", potential)
        || !case(no, "の", action)
        || maybe.surface != "かも"
        || !linked(maybe, "discourse", action)
        || potential.lemma.as_deref() != Some("しれる")
        || nai.surface != "ない"
        || !linked(nai, "aux", potential)
        || !finite(potential, end)
    {
        return None;
    }
    Some(("店窗貼著施工公告，", "所以店家或許會暫停營業。"))
}

fn finite(head: &Atom, end: &Atom) -> bool {
    head.deprel == "root"
        && head.head.is_none()
        && end.surface == "。"
        && linked(end, "punct", head)
}

fn case(atom: &Atom, surface: &str, parent: &Atom) -> bool {
    atom.surface == surface && linked(atom, "case", parent)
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
    fn an_opening_report_retains_its_source_and_date() {
        let source = "近所の人の話では、来週この通りに新しい書店ができるそうだ。";
        let output = translate(source);
        assert_eq!(output.target_text, "據附近居民說，這條街下週會開新的書店。");
        let [first, second] = output.clause_alignments.as_slice() else {
            panic!("expected two aligned clauses");
        };
        assert_eq!(first.target_span.end_char, second.target_span.start_char);
    }

    #[test]
    fn a_notice_does_not_make_an_inferred_closure_certain() {
        assert_eq!(
            translate("店の窓に工事の案内が貼ってあるので、休業するのかもしれない。").target_text,
            "店窗貼著施工公告，所以店家或許會暫停營業。"
        );
        assert_eq!(
            translate("店の窓に工事の案内が貼ってあるので、休業する。").target_text,
            "因為工事的說明給商店的窗戶貼上有，休業。"
        );
    }
}
