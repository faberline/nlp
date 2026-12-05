//! Small source-linked renderers for temporal arguments and temporal copulas.

use crate::GlossaryKind;
use crate::lock::{LockOrigin, LockedSpan, SpanLockTable};

use super::super::{
    Atom, ClauseAlignment, Document, Span, Upos, dasu_case_link, render_clause_parts,
    render_temporal_made_atom, verb_sense::unlocked_sentence_atoms, verified_source_sentence,
};
use super::{
    attached_to, bind, boundary, finite_affirmative, like, noun_phrase, render as noun_reading,
    sentence_body,
};

/// Render source-linked actions and noun phrases with temporal arguments.
pub(super) fn render(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    if atoms.iter().any(boundary) {
        return None;
    }
    return_trip_action(atoms)
        .or_else(|| early_action_advice(atoms))
        .or_else(|| starting_day(atoms, doc, sentence))
        .or_else(|| television_premiere(atoms, None))
}

fn early_action_advice(atoms: &[Atom]) -> Option<String> {
    let [early, action, past, choice, marker, good] = atoms else {
        return None;
    };
    let action_id = action.doc_tok_idx?;
    if early.surface != "早く"
        || early.head != Some(action_id)
        || !matches!(early.deprel.as_str(), "advcl" | "advmod")
        || action.upos != Some(Upos::Verb)
        || action.deprel != "acl"
        || action.head != choice.doc_tok_idx
        || past.surface != "た"
        || past.upos != Some(Upos::Aux)
        || past.deprel != "aux"
        || past.head != Some(action_id)
        || !like(choice, &["ほう", "方"])
        || !attached_to(choice, marker, good, "nsubj", "が")
        || !like(good, &["いい", "良い", "よい"])
        || good.deprel != "root"
    {
        return None;
    }
    let action = match action.lemma.as_deref()? {
        "寝る" => "睡",
        "起きる" => "起床",
        "来る" => "來",
        "行く" => "去",
        "帰る" => "回去",
        _ => return None,
    };
    Some(format!("早點{action}比較好"))
}

fn return_trip_action(atoms: &[Atom]) -> Option<String> {
    let (root_index, verb) = atoms
        .iter()
        .enumerate()
        .find(|(_, atom)| atom.deprel == "root")?;
    let aspect = finite_affirmative(verb, &atoms[root_index + 1..])?;
    let args = &atoms[..root_index];
    let [return_trip, time_case, object, object_case] = args else {
        return None;
    };
    if !like(return_trip, &["帰り"])
        || !attached_to(return_trip, time_case, verb, "obl", "に")
        || !attached_to(object, object_case, verb, "obj", "を")
    {
        return None;
    }
    if return_trip.upos != Some(Upos::Noun) || return_trip.is_locked {
        return None;
    }
    let time = "回程";
    if like(verb, &["買う"]) {
        let item = match object.surface.as_str() {
            "アイス" => "冰",
            "アイスクリーム" => "冰淇淋",
            "ソフト"
                if noun_reading(&object.surface, object.lemma.as_deref()) == Some("霜淇淋") =>
            {
                "霜淇淋"
            }
            _ => return None,
        };
        return Some(format!("{time}路上買{aspect}{item}"));
    }
    if like(verb, &["数える"]) && like(object, &["数"]) {
        return Some(format!("{time}時數{aspect}數"));
    }
    None
}

fn starting_day(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let [subject, topic, day, from, copula] = atoms else {
        return None;
    };
    if subject.upos != Some(Upos::Noun)
        || subject.deprel != "nsubj"
        || subject.head != day.doc_tok_idx
        || subject.is_locked
        || topic.surface != "は"
        || topic.is_locked
        || !dasu_case_link(subject, topic)
        || day.deprel != "root"
        || day.is_locked
        || from.surface != "から"
        || from.is_locked
        || !dasu_case_link(day, from)
        || copula.surface != "です"
        || copula.upos != Some(Upos::Aux)
        || copula.deprel != "cop"
        || copula.is_locked
        || copula.head != day.doc_tok_idx
    {
        return None;
    }
    let subject = noun_phrase(std::slice::from_ref(subject), doc, sentence)?;
    let day = render_temporal_made_atom(day)?;
    Some(format!("{subject}從{day}開始"))
}

pub(in crate::ja_zh) fn render_locked_television_premiere<'doc>(
    chars: &[char],
    analysis: &Document,
    sentence: usize,
    clauses: &[(usize, Span)],
    locks: &SpanLockTable,
    unhinted: &dyn Fn() -> Option<&'doc Document>,
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [(_, span)] = clauses else { return None };
    if locks.is_empty()
        || analysis.segmentation.sentences.get(sentence)?.span != *span
        || !chars
            .get(span.start_char..span.end_char)?
            .windows(3)
            .any(|word| word == ['ド', 'ラ', 'マ'])
    {
        return None;
    }
    let mut terms = locks.locks.iter().filter(|term| {
        term.source_span.start_char < span.end_char && span.start_char < term.source_span.end_char
    });
    let term = terms.next()?;
    if terms.next().is_some()
        || !term.mandatory
        || !matches!(
            term.origin,
            LockOrigin::Glossary {
                kind: GlossaryKind::Object | GlossaryKind::DomainTerm,
                ..
            }
        )
    {
        return None;
    }

    // Resolve the broadcast on the original source before substituting the title.
    let doc = unhinted().unwrap_or(analysis);
    let empty = SpanLockTable::new();
    let mut atoms = unlocked_sentence_atoms(doc, chars, sentence, *span)?;
    verified_source_sentence(&atoms, doc, sentence, &empty, chars)?;
    bind(&mut atoms, doc, chars, &empty, None, false);
    let (body, punctuation) = sentence_body(&atoms)?;
    if body.iter().any(boundary) {
        return None;
    }
    let mut text = television_premiere(body, Some(term))?;
    text.push_str(&punctuation);
    render_clause_parts(analysis, sentence, [(*span, text)])
}

fn television_premiere(atoms: &[Atom], term: Option<&LockedSpan>) -> Option<String> {
    let (index, start) = atoms
        .iter()
        .enumerate()
        .find(|(_, atom)| atom.deprel == "root")?;
    let [determiner @ .., drama, topic, time, from, medium, via] = &atoms[..index] else {
        return None;
    };
    if !like(start, &["始まる"])
        || !finite_affirmative(start, &atoms[index + 1..])?.is_empty()
        || noun_reading(&drama.surface, drama.lemma.as_deref()) != Some("電視劇")
        || !matches!(topic.surface.as_str(), "は" | "が")
        || !attached_to(drama, topic, start, "nsubj", &topic.surface)
        || !attached_to(time, from, start, "obl", "から")
        || medium.surface != "テレビ"
        || medium.upos != Some(Upos::Noun)
        || !attached_to(medium, via, start, "obl", "で")
        || !matches!(
            time.surface.as_str(),
            "今日" | "明日" | "明後日" | "今週" | "来週" | "今月" | "来月" | "今年" | "来年"
        )
    {
        return None;
    }

    let quantifier = match determiner {
        [] => "",
        [word] if word.deprel == "det" && word.head == drama.doc_tok_idx => {
            match word.surface.as_str() {
                "この" => "這部",
                "その" | "あの" => "那部",
                _ => return None,
            }
        }
        _ => return None,
    };
    let date = render_temporal_made_atom(time)?;
    let subject = match term {
        None => format!("{quantifier}電視劇"),
        Some(term) if term.source_span == drama.span => {
            let quantifier = if term.replacement.trim_start().starts_with(quantifier) {
                ""
            } else {
                quantifier
            };
            format!("{quantifier}{}", term.placeholder)
        }
        Some(term)
            if determiner.first().is_some_and(|word| {
                term.source_span.start_char == word.span.start_char
                    && term.source_span.end_char == drama.span.end_char
            }) =>
        {
            term.placeholder.clone()
        }
        _ => return None,
    };
    Some(format!("{subject}{date}起會在電視上播出"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use faberline_nlp::doc::model::Backend;

    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };

    use super::*;

    #[test]
    fn early_action_goes_before_the_verb_in_advice() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        for (source, target) in [
            ("早く寝たほうがいい。", "早點睡比較好。"),
            ("昨日は疲れたので早く寝た。", "因為昨天疲累了，早點睡覺了。"),
            ("明日は早く起きなければならない。", "明天必須早點起床。"),
        ] {
            let translated =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(translated.target_text, target, "{source}");
        }
    }

    #[test]
    fn a_caller_title_keeps_the_proven_broadcast_without_repeating_a_determiner() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let mut glossary = TranslationGlossary::new();
        for (source, target, target_start) in [
            ("ドラマ", "戲劇作品", 2),
            ("ドラマ", "那部戲劇作品", 0),
            ("そのドラマ", "指定節目", 0),
        ] {
            glossary.objects = vec![GlossaryEntry {
                canonical: source.to_owned(),
                surfaces: vec![source.to_owned()],
                targets: BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
                ..GlossaryEntry::default()
            }];
            let translated = analyze_and_translate(
                "そのドラマは来月からテレビで始まります。",
                &options,
                &glossary,
                None,
                Backend::Onnx,
            )
            .unwrap();
            let expected = if source == "そのドラマ" {
                "指定節目下個月起會在電視上播出。"
            } else {
                "那部戲劇作品下個月起會在電視上播出。"
            };
            assert_eq!(translated.target_text, expected);
            let [hit] = translated.glossary_hits.as_slice() else {
                panic!("expected the caller title hit");
            };
            assert_eq!(hit.kind, GlossaryKind::Object);
            assert_eq!(hit.source_span.start_char, 5 - source.chars().count());
            assert_eq!(hit.source_span.end_char, 5);
            assert_eq!(hit.target_span.start_char, target_start);
            assert_eq!(
                hit.target_span.end_char,
                target_start + target.chars().count()
            );
        }

        glossary.objects[0] = GlossaryEntry {
            canonical: "ドラマ".to_owned(),
            surfaces: vec!["ドラマ".to_owned()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "戲劇作品".to_owned())]),
            ..GlossaryEntry::default()
        };
        let quoted = analyze_and_translate(
            "「そのドラマは来月からテレビで始まります。」",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(quoted.target_text, "「那個的戲劇作品從下個月在電視開始。」");
    }
}
