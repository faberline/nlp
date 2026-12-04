//! Put the modal before the action in a source-linked polite ability question.

use super::{
    Atom, ClauseDiscourseCtx, TargetVariant, Upos, classify_bunsetsu, is_kana, ordinary_quote,
    render_bunsetsu_np, translate_single_ja_term,
};
use faberline_nlp::doc::Document;

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence_index: usize,
    ctx: &ClauseDiscourseCtx,
) -> Option<String> {
    let (question, body) = atoms.split_last()?;
    if question.surface != "か" || question.upos != Some(Upos::Part) {
        return None;
    }

    let (arguments, ability, polite, negative) = match body {
        [arguments @ .., ability, polite, negative]
            if polite.surface == "ませ" && negative.surface == "ん" =>
        {
            (arguments, ability, polite, Some(negative))
        }
        [arguments @ .., ability, polite] if polite.surface == "ます" => {
            (arguments, ability, polite, None)
        }
        _ => return None,
    };
    let [object @ .., case, action] = arguments else {
        return None;
    };
    let (object_head, modifiers) = object.split_last()?;

    if ctx.inside_quote
        || ctx.predicate_term.is_some()
        || ability.lemma.as_deref() != Some("できる")
        || ability.upos != Some(Upos::Verb)
        || ability.deprel != "root"
        || ability.head.is_some()
        || !linked(question, "discourse", ability)
        || !auxiliary(polite, ability)
        || negative.is_some_and(|atom| !auxiliary(atom, ability))
        || action.upos != Some(Upos::Noun)
        || !linked(action, "compound", ability)
        || object_head.upos != Some(Upos::Noun)
        || modifiers
            .iter()
            .any(|atom| atom.upos != Some(Upos::Noun) || !linked(atom, "compound", object_head))
        || !linked(object_head, "obj", ability)
        || case.surface != "を"
        || case.upos != Some(Upos::Adp)
        || !linked(case, "case", object_head)
        || atoms
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
    {
        return None;
    }

    for atom in atoms {
        let index = atom.doc_tok_idx?;
        let token = doc.tokens.get(index)?;
        let edge = doc
            .syntax
            .get(doc.syntax.partition_point(|entry| entry.token < index))?;
        if atom.is_locked
            || edge.token != index
            || edge.head != atom.head
            || edge.deprel != atom.deprel
            || token.span != atom.span
            || token.sentence != sentence_index
            || !ctx
                .source_chars
                .get(atom.span.start_char..atom.span.end_char)?
                .iter()
                .copied()
                .eq(atom.surface.chars())
        {
            return None;
        }
    }
    let sentence = doc.segmentation.sentences.get(sentence_index)?;
    if ctx.source_locks.is_some_and(|table| {
        table.locks.iter().any(|lock| {
            lock.source_span.start_char < sentence.span.end_char
                && sentence.span.start_char < lock.source_span.end_char
        })
    }) || ordinary_quote::sentence_touches_quote(ctx.source_chars, doc, sentence_index)
        || ordinary_quote::prefix_touches_quote(ctx.source_chars, doc, 0, sentence.span.start_char)
    {
        return None;
    }

    let action = translate_single_ja_term(&action.surface, action.lemma.as_deref(), action.upos);
    let object_group = classify_bunsetsu(
        arguments[..arguments.len() - 1].to_vec(),
        doc,
        sentence_index,
    );
    let object = render_bunsetsu_np(&object_group, TargetVariant::ZhHant);
    if [&action, &object]
        .iter()
        .any(|text| text.is_empty() || text.chars().any(is_kana))
    {
        return None;
    }
    let modal = if negative.is_some() {
        "不能"
    } else {
        "可以"
    };
    Some(format!("{modal}{action}{object}嗎"))
}

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

fn auxiliary(atom: &Atom, verb: &Atom) -> bool {
    atom.upos == Some(Upos::Aux) && linked(atom, "aux", verb)
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    fn translate(source: &str) -> String {
        analyze_and_translate(
            source,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
        .target_text
    }

    #[test]
    fn polite_ability_questions_keep_the_object_after_the_action() {
        for (source, expected) in [
            ("資料を印刷できますか。", "可以印刷資料嗎？"),
            ("資料を印刷できませんか。", "不能印刷資料嗎？"),
            ("会議資料を閲覧できますか。", "可以閱覽會議資料嗎？"),
        ] {
            assert_eq!(translate(source), expected, "{source}");
        }
    }

    #[test]
    fn existence_and_quoted_speech_keep_their_existing_path() {
        for (source, expected) in [
            ("新しい薬局ができますか。", "新藥局能夠嗎？"),
            ("「資料を印刷できますか。」", "「印刷能夠資料嗎？」"),
        ] {
            assert_eq!(translate(source), expected, "{source}");
        }
    }
}
