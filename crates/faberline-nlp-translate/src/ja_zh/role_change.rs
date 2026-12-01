//! A proven person becomes the new person in charge.
use super::{Atom, Document, Span, Token, Upos, build_sentence_atoms};
use crate::{ClauseAlignment, lock::SpanLockTable};
use faberline_nlp::doc::{EntityKind, SemanticClass};

fn linked(child: &Atom, relation: &str, parent: &Atom) -> bool {
    parent.doc_tok_idx.is_some() && child.head == parent.doc_tok_idx && child.deprel == relation
}

pub(super) fn render(
    chars: &[char],
    sentence: usize,
    doc: &Document,
    tokens: &[&Token],
    locks: &SpanLockTable,
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !doc.options.cpu_syntax || !doc.options.enrich_morphology {
        return None;
    }
    let span = doc.segmentation.sentences.get(sentence)?.span;
    if !chars
        .get(span.start_char..span.end_char)?
        .windows(3)
        .any(|w| w == ['担', '当', '者'])
    {
        return None;
    }
    if locks.locks.iter().any(|l| {
        l.source_span.start_char < span.end_char && span.start_char < l.source_span.end_char
    }) {
        return None;
    }
    let atoms = build_sentence_atoms(sentence, chars, doc, tokens, &SpanLockTable::default());
    if atoms.iter().any(|a| {
        a.is_locked
            || matches!(
                a.surface.as_str(),
                "「" | "」" | "『" | "』" | "\"" | "“" | "”"
            )
    }) {
        return None;
    }
    let (prefix, name, suffix, subject_case, comma, tail) = match atoms.as_slice() {
        [gender, no, name, suffix, case, tail @ ..]
            if gender.surface == "男性" && no.surface == "の" && suffix.surface == "さん" =>
        {
            let mut chars = name.surface.chars();
            let one_han = chars
                .next()
                .is_some_and(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
                && chars.next().is_none();
            let name_span = Span {
                start_char: name.span.start_char,
                end_char: suffix.span.end_char,
            };
            let person = name
                .doc_tok_idx
                .and_then(|i| doc.tokens.get(i))
                .is_some_and(|t| t.sem_class == Some(SemanticClass::Person));
            let entity = doc
                .entities
                .iter()
                .any(|e| e.kind == EntityKind::Name && e.span == name_span);
            if !one_han
                || !person
                || !entity
                || !linked(gender, "nmod", suffix)
                || !linked(no, "case", gender)
            {
                return None;
            }
            (
                format!("{}姓男性", name.surface),
                name,
                suffix,
                case,
                None,
                tail,
            )
        }
        [
            teacher,
            object_case,
            doing,
            link,
            state,
            name,
            suffix,
            case,
            comma,
            tail @ ..,
        ] if teacher.surface == "教師"
            && object_case.surface == "を"
            && doing.lemma.as_deref() == Some("する")
            && link.surface == "て"
            && state.surface == "いる"
            && suffix.surface == "先生"
            && comma.surface == "、" =>
        {
            if !linked(teacher, "obj", doing)
                || !linked(object_case, "case", teacher)
                || !linked(doing, "advcl", state)
                || !linked(link, "mark", doing)
                || !linked(state, "acl", suffix)
                || !linked(comma, "punct", state)
            {
                return None;
            }
            (
                format!("身為教師的{}老師", name.surface),
                name,
                suffix,
                case,
                Some(comma),
                tail,
            )
        }
        _ => return None,
    };
    let [new, charge, person, ni, change, polite, past, terminal] = tail else {
        return None;
    };
    if name.upos != Some(Upos::Propn)
        || !linked(name, "compound", suffix)
        || subject_case.surface != "が"
        || !linked(subject_case, "case", suffix)
        || !linked(suffix, "nsubj", new)
        || new.surface != "新しい"
        || !linked(new, "amod", person)
        || charge.surface != "担当"
        || !linked(charge, "compound", person)
        || person.surface != "者"
        || !linked(person, "obl", change)
        || ni.surface != "に"
        || !linked(ni, "case", person)
        || change.lemma.as_deref() != Some("なる")
        || change.deprel != "root"
        || change.head.is_some()
        || polite.surface != "まし"
        || !linked(polite, "aux", change)
        || past.surface != "た"
        || !linked(past, "aux", change)
        || terminal.surface != "。"
        || !linked(terminal, "punct", change)
    {
        return None;
    }
    let clauses: Vec<_> = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, c)| c.sentence == sentence)
        .collect();
    let rest = "成了新的負責人。";
    let text = format!("{prefix}{rest}");
    let first_end = prefix.chars().count();
    let total = text.chars().count();
    let alignments = match (comma, clauses.as_slice()) {
        (None, [(i, c)]) if c.span == span => vec![ClauseAlignment {
            clause: *i,
            sentence,
            source_span: c.span,
            target_span: Span {
                start_char: 0,
                end_char: total,
            },
        }],
        (Some(comma), [(i, first), (j, second)])
            if first.span.start_char == span.start_char
                && first.span.end_char == comma.span.start_char
                && second.span.start_char == comma.span.end_char
                && second.span.end_char == span.end_char =>
        {
            vec![
                ClauseAlignment {
                    clause: *i,
                    sentence,
                    source_span: first.span,
                    target_span: Span {
                        start_char: 0,
                        end_char: first_end,
                    },
                },
                ClauseAlignment {
                    clause: *j,
                    sentence,
                    source_span: second.span,
                    target_span: Span {
                        start_char: first_end,
                        end_char: total,
                    },
                },
            ]
        }
        _ => return None,
    };
    Some((text, alignments))
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    fn translate(text: &str) -> crate::TranslatedDocument {
        analyze_and_translate(
            text,
            &TranslateOptions::new(TargetVariant::ZhHant),
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn proven_person_and_teaching_relative_become_new_person_in_charge() {
        assert_eq!(
            translate("男性の李さんが新しい担当者になりました。").target_text,
            "李姓男性成了新的負責人。"
        );
        let translated = translate("教師をしている李先生が、新しい担当者になりました。");
        assert_eq!(translated.target_text, "身為教師的李老師成了新的負責人。");
        assert_eq!(translated.clause_alignments.len(), 2);
        assert_eq!(
            translated.clause_alignments[0].target_span.end_char,
            translated.clause_alignments[1].target_span.start_char
        );
    }

    #[test]
    fn different_result_and_unproven_person_do_not_take_this_path() {
        assert_eq!(
            translate("その再会は、町じゅうが見守るドラマになりました。").target_text,
            "那場重逢成了全鎮居民關注的戲劇性事件。"
        );
        assert!(
            !translate("新しい担当者になりませんでした。")
                .target_text
                .contains("成了新的負責人")
        );
    }
}
