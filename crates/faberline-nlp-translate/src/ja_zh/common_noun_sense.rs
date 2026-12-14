//! Resolve common homographic nouns from their own Japanese syntactic context.

use crate::GlossaryKind;
use crate::lock::{LockOrigin, SpanLockTable};
use faberline_nlp::doc::{EntityKind, SemanticClass};
use faberline_nlp::lexicon::lookup_ja;

use super::{
    Atom, ClauseAlignment, Document, LOCKED_OBJECT_ATOM, Span, TargetVariant, Upos, dasu_case_link,
    localize_close_quote, localize_open_quote, localize_punct, nominal_possession, ordinary_quote,
    render_clause_parts, render_temporal_made_atom, translate_single_ja_term,
    verb_sense::unlocked_sentence_atoms, verified_source_sentence,
};

mod display;
mod printed_material;
mod situated;
mod social_activity;
mod timing;

pub(super) use timing::render_locked_television_premiere;

const MARKER: &str = "__ja_common_noun_sense:";
const CONNECTING: &str = "__ja_common_noun_connecting_cable";
const CONNECTED_WALL: &str = "__ja_common_noun_connected_wall";
const SHOWER_BATHE: &str = "__ja_common_shower_bathe";
const LIST_ARRANGE: &str = "__ja_common_list_arrange";
const WORK_INTRODUCE: &str = "__ja_common_work_introduce";
const MUSICAL_WORK: &str = "__ja_common_musical_work";
const TRIP_DESTINATION: &str = "__ja_common_trip_destination";
const LODGING_BATHROOM: &str = "__ja_common_lodging_bathroom:";
const AFTER_WORK: &str = "__ja_common_after_work";

pub(super) fn document_topic(prefix: &[Atom], following: &[Atom]) -> bool {
    let [material, place, topic] = prefix else {
        return false;
    };
    if prefix.iter().any(|a| a.is_locked)
        || material.surface != "資料"
        || material.upos != Some(Upos::Noun)
        || material.doc_tok_idx.is_none()
        || place.surface != "で"
        || topic.surface != "は"
        || place.deprel != "case"
        || topic.deprel != "case"
        || place.head != material.doc_tok_idx
        || topic.head != material.doc_tok_idx
    {
        return false;
    }
    following.iter().any(|action| {
        !action.is_locked
            && action.doc_tok_idx.is_some()
            && material.head == action.doc_tok_idx
            && matches!(action.lemma.as_deref(), Some(LIST_ARRANGE | WORK_INTRODUCE))
    })
}
pub(super) fn is_after_work(atom: &Atom) -> bool {
    atom.lemma.as_deref() == Some(AFTER_WORK)
}

fn appositive_title(descriptor: &Atom, case: &Atom, name: &Atom) -> bool {
    if descriptor.is_locked
        || case.is_locked
        || case.surface != "の"
        || descriptor.doc_tok_idx.is_none()
        || name.doc_tok_idx.is_none()
        || case.deprel != "case"
        || case.head != descriptor.doc_tok_idx
        || descriptor.deprel != "nmod"
        || descriptor.head != name.doc_tok_idx
    {
        return false;
    }
    let proper = faberline_nlp::lexicon::ja::lookup_ja_gloss(&name.surface, Some(Upos::Propn));
    let common = faberline_nlp::lexicon::ja::lookup_ja_gloss(&name.surface, Some(Upos::Noun));
    (matches!(descriptor.surface.as_str(), "同僚" | "同級生" | "上司")
        && super::honorific::is_bound_person(name))
        || (descriptor.surface == "作曲家"
            && proper.is_some()
            && proper != common
            && render(&name.surface, name.lemma.as_deref()) == proper)
}
const POSITION_TITLES: &[&str] = &["店長", "部長", "社長", "代表", "委員長"];
const MAIL_ITEMS: &[&str] = &["手紙", "葉書", "はがき", "郵便"];

fn supported(surface: &str) -> bool {
    matches!(
        surface,
        "ソフト" | "アルバム" | "ドラマ" | "ポスト" | "バッテリー" | "カウンター" | "ケーブル"
    )
}

fn contextual_katakana(surface: &str) -> bool {
    matches!(surface, "リスト" | "シャワー")
}

fn boundary(atom: &Atom) -> bool {
    atom.is_locked
        || matches!(
            atom.surface.as_str(),
            "「" | "」" | "『" | "』" | "“" | "”" | "‘" | "’" | "。" | "！" | "？"
        )
}

fn like(atom: &Atom, words: &[&str]) -> bool {
    words.contains(&atom.surface.as_str())
        || atom
            .lemma
            .as_deref()
            .is_some_and(|lemma| words.contains(&lemma))
}

// Preserve the noun's original surface and grammatical identity for rendering.
pub(super) fn bind(
    atoms: &mut Vec<Atom>,
    doc: &Document,
    chars: &[char],
    locks: &SpanLockTable,
    honorifics: Option<&super::honorific::HonorificContext>,
    allow_katakana: bool,
) {
    printed_material::bind_origin(atoms, doc, chars);
    if allow_katakana {
        bind_after_work(atoms, doc, chars, locks, honorifics);
    }
    let readings: Vec<_> = atoms
        .iter()
        .enumerate()
        .filter_map(|(index, noun)| {
            if noun.is_locked
                || (contextual_katakana(&noun.surface)
                    && (!allow_katakana
                        || honorifics
                            .is_some_and(|state| state.span_is_quoted(noun.span, doc, chars))))
                || noun.upos != Some(Upos::Noun)
                || noun.head.is_none()
                || (!supported(&noun.surface)
                    && !contextual_katakana(&noun.surface)
                    && noun.surface != "プリント")
            {
                return None;
            }
            let original = doc.tokens.get(noun.doc_tok_idx?)?;
            if original.span != noun.span
                || original.upos != noun.upos
                || !chars
                    .get(noun.span.start_char..noun.span.end_char)?
                    .iter()
                    .copied()
                    .eq(noun.surface.chars())
            {
                return None;
            }

            let start = atoms[..index]
                .iter()
                .rposition(boundary)
                .map_or(0, |i| i + 1);
            let end = atoms[index + 1..]
                .iter()
                .position(boundary)
                .map_or(atoms.len(), |i| index + 1 + i);
            let context = Context {
                noun,
                local: &atoms[start..end],
            };
            let gloss = if contextual_katakana(&noun.surface) {
                context.katakana_reading()?
            } else if noun.surface == "プリント" {
                printed_material::is_handout(&context, atoms, chars).then_some("講義")?
            } else {
                context.reading().unwrap_or("")
            };
            Some((index, gloss))
        })
        .collect();

    for (index, gloss) in readings {
        if atoms[index].surface == "シャワー"
            && gloss == "澡"
            && let Some(head) = atoms[index].head
            && let Some(verb) = atoms
                .iter_mut()
                .find(|a| a.doc_tok_idx == Some(head) && !a.is_locked && like(a, &["浴びる"]))
        {
            verb.lemma = Some(SHOWER_BATHE.to_owned());
        }
        if atoms[index].surface == "リスト"
            && gloss == "清單"
            && let Some(head) = atoms[index].head
            && let Some(verb) = atoms.iter_mut().find(|a| {
                a.doc_tok_idx == Some(head) && !a.is_locked && like(a, &["まとめる", "纏める"])
            })
        {
            verb.lemma = Some(LIST_ARRANGE.to_owned());
        }
        if atoms[index].surface == "リスト"
            && Some(gloss)
                == faberline_nlp::lexicon::ja::lookup_ja_gloss(
                    &atoms[index].surface,
                    Some(Upos::Propn),
                )
            && Some(gloss)
                != faberline_nlp::lexicon::ja::lookup_ja_gloss(
                    &atoms[index].surface,
                    Some(Upos::Noun),
                )
            && let Some(head) = atoms[index].head
            && let Some(work_index) = atoms.iter().position(|a| {
                a.doc_tok_idx == Some(head) && !a.is_locked && like(a, &["曲", "作品"])
            })
            && let Some(verb_id) = atoms[work_index].head
            && atoms[work_index].deprel == "obj"
            && let Some(verb_index) = atoms.iter().position(|a| {
                a.doc_tok_idx == Some(verb_id) && !a.is_locked && like(a, &["取り上げる"])
            })
        {
            if atoms[work_index].surface == "曲" {
                atoms[work_index].lemma = Some(MUSICAL_WORK.to_owned());
            }
            atoms[verb_index].lemma = Some(WORK_INTRODUCE.to_owned());
        }
        atoms[index].lemma = Some(format!("{MARKER}{gloss}"));
    }
    if allow_katakana {
        bind_trip_destination(atoms, locks, honorifics, doc, chars);
        bind_named_person(atoms, locks, honorifics, doc, chars);
        bind_appositions(atoms, locks, honorifics, doc, chars);
    }
    for index in 1..atoms.len() {
        let [action, cable] = &atoms[index - 1..=index] else {
            continue;
        };
        if !action.is_locked
            && !cable.is_locked
            && render(&cable.surface, cable.lemma.as_deref()) == Some("纜線")
            && action.upos == Some(Upos::Verb)
            && like(action, &["つなぐ", "繋ぐ"])
            && action.deprel == "acl"
            && cable.doc_tok_idx.is_some()
            && action.head == cable.doc_tok_idx
            && action.span.end_char == cable.span.start_char
        {
            let predicate = action.doc_tok_idx;
            atoms[index - 1].lemma = Some(CONNECTING.to_owned());
            for endpoint in &mut atoms[..index - 1] {
                if !endpoint.is_locked
                    && predicate.is_some()
                    && endpoint.head == predicate
                    && endpoint.deprel == "obj"
                    && endpoint.upos == Some(Upos::Noun)
                    && like(endpoint, &["壁"])
                {
                    endpoint.lemma = Some(CONNECTED_WALL.to_owned());
                }
            }
        }
    }
}

// Preserve an explicit trip destination in a source-proven lodging bathroom,
// whether that bathroom locates equipment or a bathing event.
fn bind_trip_destination(
    atoms: &mut Vec<Atom>,
    locks: &SpanLockTable,
    honorifics: Option<&super::honorific::HonorificContext>,
    doc: &Document,
    chars: &[char],
) {
    let Some(index) =
        atoms.windows(2).position(|pair| {
            let [trip, destination] = pair else {
                return false;
            };
            if trip.is_locked
                || destination.is_locked
                || trip.surface != "出張"
                || destination.surface != "先"
                || trip.deprel != "compound"
                || destination.doc_tok_idx.is_none()
                || trip.head != destination.doc_tok_idx
                || trip.span.end_char != destination.span.start_char
            {
                return false;
            }
            let Some(parent) = atoms.iter().find(|a| {
                a.doc_tok_idx.is_some() && a.doc_tok_idx == destination.head && !a.is_locked
            }) else {
                return false;
            };
            let Some(location) = atoms
                .iter()
                .find(|a| a.doc_tok_idx.is_some() && a.doc_tok_idx == parent.head && !a.is_locked)
            else {
                return false;
            };
            let Some(relative) = atoms.iter().find(|a| {
                a.doc_tok_idx.is_some() && a.doc_tok_idx == location.head && !a.is_locked
            }) else {
                return false;
            };
            if locks.locks.iter().any(|lock| {
                lock.source_span.start_char < location.span.end_char
                    && trip.span.start_char < lock.source_span.end_char
            }) || honorifics.is_some_and(|state| {
                state.span_is_quoted(trip.span, doc, chars)
                    || state.span_is_quoted(location.span, doc, chars)
            }) {
                return false;
            }
            let equipment = relative.deprel == "acl"
                && like(relative, &["ある"])
                && atoms.iter().any(|shower| {
                    !shower.is_locked
                        && shower.doc_tok_idx.is_some()
                        && relative.head == shower.doc_tok_idx
                        && shower.surface == "シャワー"
                        && render(&shower.surface, shower.lemma.as_deref()) == Some("淋浴設備")
                });
            let bathing = relative.deprel == "root"
                && (like(relative, &["浴びる"]) || relative.lemma.as_deref() == Some(SHOWER_BATHE))
                && atoms.iter().any(|shower| {
                    !shower.is_locked
                        && shower.surface == "シャワー"
                        && shower.deprel == "obj"
                        && shower.head == relative.doc_tok_idx
                        && render(&shower.surface, shower.lemma.as_deref()) == Some("澡")
                });
            destination.deprel == "nmod"
                && parent.deprel == "nmod"
                && location.deprel == "obl"
                && matches!(parent.surface.as_str(), "ホテル" | "旅館")
                && location.surface == "浴室"
                && atoms.iter().any(|case| {
                    !case.is_locked
                        && matches!(case.surface.as_str(), "に" | "で")
                        && dasu_case_link(location, case)
                })
                && (equipment || bathing)
        })
    else {
        return;
    };
    let mut destination = atoms[index + 1].clone();
    destination.span.start_char = atoms[index].span.start_char;
    destination.surface = atoms[index..=index + 1]
        .iter()
        .map(|a| a.surface.as_str())
        .collect();
    destination.lemma = Some(TRIP_DESTINATION.to_owned());
    atoms.splice(index..index + 2, [destination]);

    let Some(lodging_index) = atoms.windows(3).position(|w| {
        let [lodging, case, bathroom] = w else {
            return false;
        };
        !w.iter().any(|a| a.is_locked)
            && matches!(lodging.surface.as_str(), "ホテル" | "旅館")
            && bathroom.surface == "浴室"
            && lodging.deprel == "nmod"
            && bathroom.doc_tok_idx.is_some()
            && lodging.head == bathroom.doc_tok_idx
            && case.surface == "の"
            && dasu_case_link(lodging, case)
            && w.windows(2)
                .all(|p| p[0].span.end_char == p[1].span.start_char)
            && atoms[index].head == lodging.doc_tok_idx
    }) else {
        return;
    };
    let lodging = &atoms[lodging_index];
    let bathroom = &atoms[lodging_index + 2];
    let label = format!(
        "{}{}",
        translate_single_ja_term(&lodging.surface, lodging.lemma.as_deref(), lodging.upos),
        translate_single_ja_term(&bathroom.surface, bathroom.lemma.as_deref(), bathroom.upos)
    );
    let mut joined = bathroom.clone();
    let bathroom_id = bathroom.doc_tok_idx;
    joined.span.start_char = lodging.span.start_char;
    joined.surface = atoms[lodging_index..=lodging_index + 2]
        .iter()
        .map(|a| a.surface.as_str())
        .collect();
    joined.lemma = Some(format!("{LODGING_BATHROOM}{label}"));
    atoms[index].head = bathroom_id;
    atoms.splice(lodging_index..lodging_index + 3, [joined]);
}

fn named_person_title(atoms: &[Atom], doc: &Document) -> bool {
    let Some(head) = atoms.last() else {
        return false;
    };
    if atoms
        .iter()
        .any(|atom| atom.is_locked || atom.upos != Some(Upos::Noun))
    {
        return false;
    }
    let surface = atoms
        .iter()
        .map(|atom| atom.surface.as_str())
        .collect::<String>();
    // These roles lack a reliable person class in the lexicon, so list them by whole word.
    (atoms.len() == 1 && super::is_person_like_atom(head))
        || matches!(
            surface.as_str(),
            "男" | "女"
                | "男性"
                | "女性"
                | "人物"
                | "作曲家"
                | "作家"
                | "医師"
                | "医者"
                | "店員"
                | "係員"
                | "講師"
                | "研究者"
                | "看護師"
                | "教授"
                | "教師"
                | "運転手"
        )
        || atoms.iter().any(|atom| {
            atom.doc_tok_idx
                .and_then(|index| doc.tokens.get(index))
                .is_some_and(|token| token.sem_class == Some(SemanticClass::Person))
        })
}

fn named_person_title_end(atoms: &[Atom], marker_index: usize, doc: &Document) -> Option<usize> {
    let start = marker_index + 1;
    let mut end = start;
    while let (Some(current), Some(next)) = (atoms.get(end), atoms.get(end + 1)) {
        if current.is_locked
            || current.upos != Some(Upos::Noun)
            || current.deprel != "compound"
            || current.head != next.doc_tok_idx
            || current.span.end_char != next.span.start_char
        {
            break;
        }
        end += 1;
    }
    let title = atoms.get(start..=end)?;
    let head = title.last()?;
    (!head.is_locked
        && head.doc_tok_idx.is_some()
        && matches!(
            head.deprel.as_str(),
            "nsubj" | "obj" | "iobj" | "obl" | "conj"
        )
        && named_person_title(title, doc))
    .then_some(end)
}

fn has_name_entity(span: Span, doc: &Document) -> bool {
    doc.entities
        .iter()
        .any(|entity| entity.kind == EntityKind::Name && entity.span == span)
}

fn is_non_person_name(span: Span, doc: &Document, source_name: &str) -> bool {
    has_non_person_semantics(span, doc, source_name)
        || lookup_ja(source_name).is_some_and(|entry| {
            entry.sem_class.is_none() && !entry.upos_candidates.contains(&Upos::Propn)
        })
}

fn has_non_person_semantics(span: Span, doc: &Document, source_name: &str) -> bool {
    doc.tokens
        .iter()
        .filter(|token| {
            span.start_char <= token.span.start_char && token.span.end_char <= span.end_char
        })
        .any(|token| {
            matches!(
                token.sem_class,
                Some(
                    SemanticClass::Location
                        | SemanticClass::Organization
                        | SemanticClass::Time
                        | SemanticClass::Artifact
                )
            )
        })
        || lookup_ja(source_name).is_some_and(|entry| {
            matches!(
                entry.sem_class,
                Some(
                    SemanticClass::Location
                        | SemanticClass::Organization
                        | SemanticClass::Time
                        | SemanticClass::Artifact
                )
            )
        })
}

fn compound_name_source_evidence(
    span: Span,
    source_name: &str,
    doc: &Document,
    chars: &[char],
) -> bool {
    if source_name.ends_with('者') || lookup_ja(source_name).is_some() {
        return false;
    }
    let tokens: Vec<_> = doc
        .tokens
        .iter()
        .enumerate()
        .filter(|(_, token)| {
            token.span.start_char >= span.start_char && token.span.end_char <= span.end_char
        })
        .collect();
    let Some((_, first)) = tokens.first() else {
        return false;
    };
    let Some((last_index, last)) = tokens.last() else {
        return false;
    };
    if tokens.len() < 2
        || first.span.start_char != span.start_char
        || last.span.end_char != span.end_char
        || tokens
            .iter()
            .any(|(_, token)| token.upos != Some(Upos::Noun))
        || !(has_name_entity(span, doc)
            || tokens.iter().any(|(_, token)| {
                chars
                    .get(token.span.start_char..token.span.end_char)
                    .is_some_and(|surface| {
                        let surface: String = surface.iter().collect();
                        lookup_ja(&surface).is_none_or(|entry| entry.counterpart.is_none())
                    })
            }))
    {
        return false;
    }
    let edges: Vec<_> = tokens
        .iter()
        .filter_map(|(index, token)| {
            doc.syntax
                .iter()
                .find(|edge| edge.token == *index && edge.span == token.span)
        })
        .collect();
    edges.len() == tokens.len()
        && edges
            .windows(2)
            .all(|pair| pair[0].deprel == "compound" && pair[0].head == Some(pair[1].token))
        && edges.last().is_some_and(|edge| edge.deprel == "obl")
        && edges.last().is_some_and(|edge| edge.token == *last_index)
}

fn name_syntax_head(span: Span, doc: &Document) -> Option<(usize, String, Option<usize>)> {
    let (index, token) = doc.tokens.iter().enumerate().rev().find(|(_, token)| {
        token.span.end_char == span.end_char
            && token.span.start_char >= span.start_char
            && token.span.end_char <= span.end_char
    })?;
    let edge = doc
        .syntax
        .iter()
        .find(|edge| edge.token == index && edge.span == token.span)?;
    Some((index, edge.deprel.clone(), edge.head))
}

fn named_person_span(
    atoms: &[Atom],
    marker_index: usize,
    locks: &SpanLockTable,
    doc: &Document,
    chars: &[char],
) -> Option<std::ops::Range<usize>> {
    let last_index = marker_index.checked_sub(1)?;
    let last = &atoms[last_index];
    if matches!(last.surface.as_str(), "さん" | "氏")
        || last.doc_tok_idx.is_none() && !last.is_locked
    {
        return None;
    }
    let mut start = last_index;
    if !last.is_locked {
        while start > 0 {
            let previous = &atoms[start - 1];
            let current = &atoms[start];
            if previous.is_locked
                || previous.upos != Some(Upos::Noun)
                || previous.deprel != "compound"
                || previous.head != current.doc_tok_idx
                || previous.span.end_char != current.span.start_char
            {
                break;
            }
            start -= 1;
        }
    }
    let name = &atoms[start..marker_index];
    if name.is_empty()
        || name
            .iter()
            .any(|atom| matches!(atom.surface.as_str(), "さん" | "氏"))
        || name.len() > 1 && name.iter().any(|atom| atom.upos != Some(Upos::Noun))
    {
        return None;
    }
    let span = Span {
        start_char: name[0].span.start_char,
        end_char: name.last()?.span.end_char,
    };
    let source_name: String = chars.get(span.start_char..span.end_char)?.iter().collect();
    if doc.tokens.iter().any(|token| {
        token.span.start_char >= span.start_char
            && token.span.end_char <= span.end_char
            && token.upos == Some(Upos::Pron)
    }) {
        return None;
    }
    let locks_here: Vec<_> = locks
        .locks
        .iter()
        .filter(|lock| {
            lock.source_span.start_char < span.end_char
                && span.start_char < lock.source_span.end_char
        })
        .collect();
    let valid_lock = locks_here.len() == 1 && locks_here[0].source_span == span;
    let name_locked = name.iter().any(|atom| atom.is_locked);
    if name_locked && !valid_lock {
        return None;
    }
    let actor_name = valid_lock
        && matches!(
            &locks_here[0].origin,
            LockOrigin::Glossary {
                kind: GlossaryKind::Actor,
                ..
            }
        );
    if !actor_name && is_non_person_name(span, doc, &source_name) {
        return None;
    }
    let lexical_person = lookup_ja(&source_name).is_some_and(|entry| {
        entry.upos_candidates.contains(&Upos::Propn)
            && (entry.sem_class.is_none() || entry.sem_class == Some(SemanticClass::Person))
    });
    let proper_pos = doc.tokens.iter().any(|token| {
        token.span.start_char >= span.start_char
            && token.span.end_char <= span.end_char
            && token.upos == Some(Upos::Propn)
    });
    let compound_name = compound_name_source_evidence(span, &source_name, doc, chars);
    if !(actor_name || lexical_person || proper_pos && has_name_entity(span, doc) || compound_name)
    {
        return None;
    }

    // Some parsers attach every character in an ideographic-iteration compound directly to
    // its final kanji. Keep the preceding repeated character when the name suffix already has
    // person-name evidence and that adjacent kanji is part of the same compound.
    if !name_locked
        && source_name.starts_with('々')
        && start > 0
        && let (Some(previous), Some(first), Some(terminal)) = (
            atoms.get(start - 1),
            atoms.get(start),
            atoms.get(last_index),
        )
        && !previous.is_locked
        && previous.upos == Some(Upos::Noun)
        && previous.deprel == "compound"
        && previous.head == terminal.doc_tok_idx
        && previous.span.end_char == first.span.start_char
        && chars
            .get(previous.span.start_char..previous.span.end_char)
            .and_then(|surface| surface.last())
            .is_some_and(|ch| super::is_han(*ch))
    {
        start -= 1;
    }

    Some(start..marker_index)
}

fn bind_named_person(
    atoms: &mut Vec<Atom>,
    locks: &SpanLockTable,
    honorifics: Option<&super::honorific::HonorificContext>,
    doc: &Document,
    chars: &[char],
) {
    let mut marker_index = 0;
    while marker_index < atoms.len() {
        let marker = &atoms[marker_index];
        if marker.is_locked
            || marker.surface != "という"
            || marker.upos != Some(Upos::Adp)
            || marker.deprel != "case"
        {
            marker_index += 1;
            continue;
        }
        let Some(name_range) = named_person_span(atoms, marker_index, locks, doc, chars) else {
            marker_index += 1;
            continue;
        };
        let Some(title_end) = named_person_title_end(atoms, marker_index, doc) else {
            marker_index += 1;
            continue;
        };
        let title_start = marker_index + 1;
        let title_atoms = &atoms[title_start..=title_end];
        let title = &atoms[title_end];
        let name_span = Span {
            start_char: atoms[name_range.start].span.start_char,
            end_char: atoms[marker_index - 1].span.end_char,
        };
        let Some((name_head_index, name_relation, name_governor)) =
            name_syntax_head(name_span, doc)
        else {
            marker_index += 1;
            continue;
        };
        if marker.head != Some(name_head_index)
            || name_relation != "obl"
            || name_governor != title.head
            || !matches!(
                title.deprel.as_str(),
                "nsubj" | "obj" | "iobj" | "obl" | "conj"
            )
            || name_span.end_char != marker.span.start_char
            || marker.span.end_char != atoms[title_start].span.start_char
            || locks.locks.iter().any(|lock| {
                lock.source_span.start_char < title.span.end_char
                    && name_span.start_char < lock.source_span.end_char
                    && lock.source_span != name_span
            })
            || honorifics.is_some_and(|state| {
                atoms[name_range.clone()]
                    .iter()
                    .any(|atom| state.span_is_quoted(atom.span, doc, chars))
                    || title_atoms
                        .iter()
                        .any(|atom| state.span_is_quoted(atom.span, doc, chars))
            })
        {
            marker_index += 1;
            continue;
        }
        let name_locked = atoms[name_range.clone()].iter().any(|atom| atom.is_locked);
        let source_name: String = chars[name_span.start_char..name_span.end_char]
            .iter()
            .collect();
        let name_text = if name_locked {
            atoms[name_range.clone()]
                .iter()
                .map(|atom| atom.surface.as_str())
                .collect::<String>()
        } else {
            source_name.clone()
        };
        let name_text = if name_range.len() == 1 && !name_locked {
            render(&name_text, atoms[name_range.start].lemma.as_deref())
                .unwrap_or(&name_text)
                .to_owned()
        } else {
            name_text
        };
        let title_text = title_atoms
            .iter()
            .map(|atom| translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos))
            .collect::<String>();
        let lexical_name_translation = !name_locked
            && name_text != source_name
            && lookup_ja(&source_name)
                .is_some_and(|entry| entry.upos_candidates.contains(&Upos::Propn))
            && faberline_nlp::lexicon::ja::lookup_ja_gloss(&source_name, Some(Upos::Propn))
                .is_some_and(|gloss| gloss == name_text);
        let mut person = title.clone();
        person.span.start_char = name_span.start_char;
        person.surface = if lexical_name_translation {
            format!("{title_text}{name_text}")
        } else {
            format!("一個叫{name_text}的{title_text}")
        };
        person.is_locked = true;
        atoms.splice(name_range.start..=title_end, [person]);
        marker_index = name_range.start + 1;
    }
}

fn bind_appositions(
    atoms: &mut Vec<Atom>,
    locks: &SpanLockTable,
    honorifics: Option<&super::honorific::HonorificContext>,
    doc: &Document,
    chars: &[char],
) {
    let mut i = 0;
    while i + 2 < atoms.len() {
        let [descriptor, case, name] = &atoms[i..i + 3] else {
            break;
        };
        if !appositive_title(descriptor, case, name)
            || honorifics.is_some_and(|state| {
                state.span_is_quoted(descriptor.span, doc, chars)
                    || state.span_is_quoted(name.span, doc, chars)
            })
            || descriptor.span.end_char != case.span.start_char
            || case.span.end_char != name.span.start_char
            || locks.locks.iter().any(|lock| {
                lock.source_span.start_char < name.span.end_char
                    && descriptor.span.start_char < lock.source_span.end_char
            })
        {
            i += 1;
            continue;
        }
        let title = if descriptor.surface == "同僚" {
            "同事".to_owned()
        } else {
            translate_single_ja_term(
                &descriptor.surface,
                descriptor.lemma.as_deref(),
                descriptor.upos,
            )
        };
        let person = if name.is_locked {
            name.surface.clone()
        } else {
            render(&name.surface, name.lemma.as_deref())
                .unwrap_or(&name.surface)
                .to_owned()
        };
        if title.is_empty() || person.is_empty() {
            i += 1;
            continue;
        }
        let mut joined = name.clone();
        joined.span.start_char = descriptor.span.start_char;
        joined.surface = format!("{title}{person}");
        joined.is_locked = true;
        atoms.splice(i..i + 3, [joined]);
        i += 1;
    }
}

fn bind_after_work(
    atoms: &mut Vec<Atom>,
    doc: &Document,
    chars: &[char],
    locks: &SpanLockTable,
    honorifics: Option<&super::honorific::HonorificContext>,
) {
    let actions: Vec<_> = atoms
        .iter()
        .filter(|a| !a.is_locked && a.upos == Some(Upos::Verb) && like(a, &["運動する"]))
        .filter_map(|a| a.doc_tok_idx)
        .collect();
    let [action_id] = actions.as_slice() else {
        return;
    };
    let Some(action_index) = atoms.iter().position(|a| a.doc_tok_idx == Some(*action_id)) else {
        return;
    };
    let Some(sentence) = doc.tokens.get(*action_id).map(|t| t.sentence) else {
        return;
    };
    if super::ordinary_quote::sentence_touches_quote(chars, doc, sentence) {
        return;
    }
    let Some(index) = atoms.windows(3).position(|w| {
        !w.iter().any(|a| a.is_locked)
            && w[0].surface == "仕事"
            && w[0].upos == Some(Upos::Noun)
            && w[1].surface == "の"
            && dasu_case_link(&w[0], &w[1])
            && matches!(w[2].surface.as_str(), "あとで" | "後で")
            && w[2].upos == Some(Upos::Adv)
            && w.windows(2)
                .all(|p| p[0].span.end_char == p[1].span.start_char)
    }) else {
        return;
    };
    if index + 2 >= action_index
        || honorifics.is_some_and(|state| {
            state.span_is_quoted(atoms[index].span, doc, chars)
                || state.span_is_quoted(atoms[action_index].span, doc, chars)
        })
        || locks.locks.iter().any(|lock| {
            lock.source_span.start_char < atoms[action_index].span.start_char
                && atoms[index + 2].span.end_char < lock.source_span.end_char
        })
        || atoms[index + 3..action_index]
            .iter()
            .any(|a| a.upos == Some(Upos::Verb))
        || atoms[index..=action_index].iter().any(|a| {
            matches!(
                a.surface.as_str(),
                "、" | "，" | "。" | "「" | "」" | "『" | "』"
            )
        })
        || !doc.segmentation.clauses.iter().any(|clause| {
            clause.sentence == sentence
                && clause.span.start_char <= atoms[index].span.start_char
                && atoms[action_index].span.end_char <= clause.span.end_char
        })
    {
        return;
    }
    let mut time = atoms[index + 2].clone();
    time.span.start_char = atoms[index].span.start_char;
    time.surface = atoms[index..index + 3]
        .iter()
        .map(|a| a.surface.as_str())
        .collect();
    time.lemma = Some(AFTER_WORK.to_owned());
    time.head = Some(*action_id);
    time.deprel = "advmod".to_owned();
    atoms.splice(index..index + 3, [time]);
}

pub(super) fn render<'a>(surface: &'a str, lemma: Option<&'a str>) -> Option<&'a str> {
    if lemma == Some(TRIP_DESTINATION) {
        return Some("出差地點");
    }
    if let Some(label) = lemma.and_then(|l| l.strip_prefix(LODGING_BATHROOM)) {
        return Some(label);
    }
    if lemma == Some(AFTER_WORK) {
        return Some("工作後");
    }
    if lemma == Some(SHOWER_BATHE) {
        return Some("沖");
    }
    if lemma == Some(LIST_ARRANGE) {
        return Some("整理");
    }
    if lemma == Some(WORK_INTRODUCE) {
        return Some("介紹");
    }
    if lemma == Some(MUSICAL_WORK) {
        return Some("曲子");
    }
    if lemma == Some(CONNECTING) {
        return Some("連接");
    }
    if lemma == Some(CONNECTED_WALL) {
        return Some("牆壁");
    }
    if surface == "プリント"
        && let Some(reading) = lemma?.strip_prefix(printed_material::ORIGIN)
    {
        return Some(reading);
    }
    if !supported(surface) && !contextual_katakana(surface) && surface != "プリント" {
        return None;
    }
    let gloss = lemma?.strip_prefix(MARKER)?;
    Some(if gloss.is_empty() { surface } else { gloss })
}

pub(super) fn quoted_definition(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if atoms.iter().any(|atom| atom.is_locked) {
        return None;
    }
    let span = doc.segmentation.sentences.get(sentence)?.span;
    let source: String = chars.get(span.start_char..span.end_char)?.iter().collect();
    let (prefix, quoted) = source
        .strip_prefix("引用した")
        .map_or(("", source.as_str()), |rest| ("引述的", rest));
    let open = quoted.chars().next()?;
    let close = match open {
        '「' => '」',
        '『' => '』',
        _ => return None,
    };
    let (term, rest) = quoted.strip_prefix(open)?.split_once(close)?;
    if !supported(term) {
        return None;
    }
    let definition = rest
        .strip_prefix("という語は")
        .or_else(|| rest.strip_prefix("という言葉は"))?
        .trim_start_matches('、');
    let (location, definition) = definition
        .strip_prefix("ここでは")
        .map_or(("", definition), |rest| ("在這裡", rest));
    let role = match definition {
        "役職の意味です。" | "役職という意味です。" => "職位",
        "役職の意味です" | "役職という意味です" => "職位",
        _ => return None,
    };
    let subject = format!(
        "{prefix}{}{term}{}一詞",
        localize_open_quote(open, TargetVariant::ZhHant),
        localize_close_quote(close, TargetVariant::ZhHant)
    );
    let pivot = span.start_char + source.split_once(close)?.0.chars().count() + 1;
    let subject_end = subject.chars().count();
    let punctuation = if definition.ends_with('。') {
        "。"
    } else {
        ""
    };
    let text = format!("{subject}{location}是{role}的意思{punctuation}");
    let alignments = align_boundary(doc, sentence, pivot, subject_end, text.chars().count());
    Some((text, alignments))
}

struct TransferRoles<'a> {
    subject: Option<&'a [Atom]>,
    object: &'a [Atom],
    destination: &'a [Atom],
}

fn transfer_roles<'a>(arguments: &'a [Atom], verb: &Atom) -> Option<TransferRoles<'a>> {
    let governor = verb.doc_tok_idx?;
    let mut subject = None;
    let mut object = None;
    let mut destination = None;
    let mut start = 0;
    for (index, pair) in arguments.windows(2).enumerate() {
        let [noun, particle] = pair else { continue };
        if noun.head != Some(governor) || !dasu_case_link(noun, particle) {
            continue;
        }
        let slot = match (noun.deprel.as_str(), particle.surface.as_str()) {
            ("nsubj", "は" | "が") => &mut subject,
            ("obj", "を") => &mut object,
            ("obl", "に" | "へ") => &mut destination,
            _ => return None,
        };
        if slot.replace(arguments.get(start..=index)?).is_some() {
            return None;
        }
        start = index + 2;
    }
    if start != arguments.len() {
        return None;
    }
    Some(TransferRoles {
        subject,
        object: object?,
        destination: destination?,
    })
}

fn cable_length_modifier(object: &[Atom]) -> Option<&Atom> {
    let [length, cable] = object else { return None };
    (length.upos == Some(Upos::Adj)
        && like(length, &["長い"])
        && length.deprel == "amod"
        && length.head == cable.doc_tok_idx
        && length.span.end_char == cable.span.start_char)
        .then_some(length)
}

pub(super) fn render_transfer(
    source: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<String> {
    if !source
        .iter()
        .any(|atom| supported(&atom.surface) || printed_material::is_printout(atom))
        || source.iter().any(|atom| atom.is_locked)
    {
        return None;
    }
    let predicate = source
        .iter()
        .rposition(|atom| atom.upos == Some(Upos::Verb))?;
    let verb = &source[predicate];
    if !like(verb, &["入れる", "投函する", "インストールする", "置く"]) {
        return None;
    }
    let ending = &source[predicate + 1..];
    if ending.iter().any(|atom| atom.upos != Some(Upos::Aux)) {
        return None;
    }
    let surface: String = ending.iter().map(|atom| atom.surface.as_str()).collect();
    let aspect = match surface.as_str() {
        "ました" | "た" => "了",
        "" | "ます" => "",
        _ => return None,
    };
    let TransferRoles {
        subject,
        object,
        destination,
    } = transfer_roles(&source[..predicate], verb)?;
    let item = object.last()?;
    let place = destination.last()?;
    let item_reading = render(&item.surface, item.lemma.as_deref());
    let place_reading = render(&place.surface, place.lemma.as_deref());
    let install = item_reading == Some("軟體")
        && like(verb, &["入れる", "インストールする"])
        && like(place, &["パソコン", "コンピューター", "端末"]);
    let lay = like(verb, &["置く"])
        && ((item_reading == Some("纜線") && like(place, &["床", "机"]))
            || (printed_material::is_printout(item)
                && like(place, &["床", "机", "テーブル", "棚"])));
    let noun_phrase =
        |atoms| nominal_possession::noun_phrase(atoms, doc, sentence, TargetVariant::ZhHant);
    let subject = match subject {
        Some(subject) => noun_phrase(subject)?,
        None => String::new(),
    };
    let item = if lay
        && item_reading == Some("纜線")
        && cable_length_modifier(object).is_some()
        && !super::ordinary_quote::sentence_touches_quote(chars, doc, sentence)
    {
        "長纜線".to_owned()
    } else {
        noun_phrase(object)?
    };
    let place = situated::mailbox_in_front_of(destination).or_else(|| noun_phrase(destination))?;
    if install {
        return Some(format!("{subject}在{place}上安裝{aspect}{item}"));
    }
    if lay {
        return Some(format!("{subject}把{item}放在{place}上{aspect}"));
    }
    let action = match place_reading {
        Some("相簿") if like(verb, &["入れる"]) => "放進",
        Some("郵筒") if like(verb, &["入れる", "投函する"]) => "投進",
        _ => return None,
    };
    Some(format!("{subject}把{item}{action}{aspect}{place}"))
}

pub(super) fn render_locked_cable_placement<'doc>(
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
            .windows(4)
            .any(|word| word == ['ケ', 'ー', 'ブ', 'ル'])
    {
        return None;
    }
    let terms: Vec<_> = locks
        .locks
        .iter()
        .filter(|term| {
            term.source_span.start_char < span.end_char
                && span.start_char < term.source_span.end_char
        })
        .collect();
    if !(1..=3).contains(&terms.len()) || terms.iter().any(|term| !term.mandatory) {
        return None;
    }

    // Prove the source roles and modifier before applying any caller terms.
    let doc = unhinted().unwrap_or(analysis);
    let empty = SpanLockTable::new();
    let mut atoms = unlocked_sentence_atoms(doc, chars, sentence, *span)?;
    verified_source_sentence(&atoms, doc, sentence, &empty, chars)?;
    bind(&mut atoms, doc, chars, &empty, None, false);
    let (body, punctuation) = sentence_body(&atoms)?;
    let predicate = body.iter().position(|atom| atom.deprel == "root")?;
    let verb = &body[predicate];
    if !like(verb, &["置く"]) {
        return None;
    }
    let aspect = finite_affirmative(verb, &body[predicate + 1..])?;
    let TransferRoles {
        subject,
        object,
        destination,
    } = transfer_roles(&body[..predicate], verb)?;
    let [place] = destination else { return None };
    let cable = object.last()?;
    let length = cable_length_modifier(object);
    if !like(place, &["床", "机"])
        || render(&cable.surface, cable.lemma.as_deref()) != Some("纜線")
        || (object.len() != 1 && length.is_none())
    {
        return None;
    }
    let object_span = Span {
        start_char: object.first()?.span.start_char,
        end_char: cable.span.end_char,
    };
    let subject = match subject {
        Some(subject) => noun_phrase(subject, doc, sentence)?,
        None => String::new(),
    };
    let mut item_term = None;
    let mut length_term = None;
    let mut location = noun_phrase(destination, doc, sentence)?;
    for term in terms {
        let LockOrigin::Glossary { kind, .. } = &term.origin else {
            return None;
        };
        match kind {
            GlossaryKind::Object
                if term.source_span == object_span || term.source_span == cable.span =>
            {
                item_term = Some(term);
            }
            GlossaryKind::DomainTerm
                if length.is_some_and(|length| term.source_span == length.span) =>
            {
                length_term = Some(term);
            }
            GlossaryKind::Place if term.source_span == place.span => {
                location.clone_from(&term.placeholder);
            }
            _ => return None,
        }
    }
    let item = item_term.map_or("纜線", |term| term.placeholder.as_str());
    let (modifier, separator) = if let Some(term) = length_term {
        let separator = if term.replacement.trim_end().ends_with('的') {
            ""
        } else {
            "的"
        };
        (term.placeholder.as_str(), separator)
    } else if length.is_some() && item_term.is_none_or(|term| term.source_span == cable.span) {
        ("長", if item_term.is_some() { "的" } else { "" })
    } else {
        ("", "")
    };
    let text =
        format!("{subject}把{modifier}{separator}{item}放在{location}上{aspect}{punctuation}");
    render_clause_parts(analysis, sentence, [(*span, text)])
}

pub(super) fn render_locked_mailing<'doc>(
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
            .any(|word| word == ['ポ', 'ス', 'ト'])
    {
        return None;
    }
    let terms: Vec<_> = locks
        .locks
        .iter()
        .filter(|term| {
            term.source_span.start_char < span.end_char
                && span.start_char < term.source_span.end_char
        })
        .collect();
    if !(1..=2).contains(&terms.len()) || terms.iter().any(|term| !term.mandatory) {
        return None;
    }

    // Resolve the source roles before substituting any output term.
    let doc = unhinted().unwrap_or(analysis);
    let mut atoms = unlocked_sentence_atoms(doc, chars, sentence, *span)?;
    verified_source_sentence(&atoms, doc, sentence, &SpanLockTable::new(), chars)?;
    bind(&mut atoms, doc, chars, locks, None, false);
    let (body, punctuation) = sentence_body(&atoms)?;
    let root = body.iter().position(|atom| atom.deprel == "root")?;
    let verb = &body[root];
    let [destination @ .., goal, item, object_case] = &body[..root] else {
        return None;
    };
    let (landmark, mailbox) = situated::front_mailbox_parts(destination)?;
    if !like(verb, &["入れる", "投函する"])
        || !like(item, MAIL_ITEMS)
        || !matches!(goal.surface.as_str(), "に" | "へ")
        || !attached_to(mailbox, goal, verb, "obl", &goal.surface)
        || !attached_to(item, object_case, verb, "obj", "を")
    {
        return None;
    }

    let aspect = finite_affirmative(verb, &body[root + 1..])?;
    let item = noun_phrase(std::slice::from_ref(item), doc, sentence)?;
    let mut landmark_text =
        translate_single_ja_term(&landmark.surface, landmark.lemma.as_deref(), landmark.upos);
    let mut mailbox_text = "郵筒";
    for term in terms {
        let LockOrigin::Glossary { kind, .. } = &term.origin else {
            return None;
        };
        match kind {
            GlossaryKind::Place if term.source_span == landmark.span => {
                landmark_text.clone_from(&term.placeholder);
            }
            GlossaryKind::Object if term.source_span == mailbox.span => {
                mailbox_text = &term.placeholder;
            }
            _ => return None,
        }
    }
    let text = format!("把{item}投進{aspect}{landmark_text}前的{mailbox_text}{punctuation}");
    render_clause_parts(analysis, sentence, [(*span, text)])
}

fn attached_to(noun: &Atom, case: &Atom, verb: &Atom, relation: &str, particle: &str) -> bool {
    verb.doc_tok_idx.is_some()
        && noun.head == verb.doc_tok_idx
        && noun.deprel == relation
        && case.surface == particle
        && dasu_case_link(noun, case)
}

fn finite_affirmative(verb: &Atom, tail: &[Atom]) -> Option<&'static str> {
    if verb.is_locked
        || verb.upos != Some(Upos::Verb)
        || verb.deprel != "root"
        || verb.doc_tok_idx.is_none()
        || !tail.iter().all(|atom| {
            !atom.is_locked
                && atom.upos == Some(Upos::Aux)
                && atom.deprel == "aux"
                && atom.head == verb.doc_tok_idx
        })
    {
        return None;
    }
    let ending: String = tail.iter().map(|atom| atom.surface.as_str()).collect();
    match ending.as_str() {
        "" if verb.lemma.as_deref() == Some(verb.surface.as_str()) => Some(""),
        "ます" => Some(""),
        "ました" | "た" => Some("了"),
        _ => None,
    }
}

fn noun_phrase(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    nominal_possession::noun_phrase(atoms, doc, sentence, TargetVariant::ZhHant)
}

fn availability_frame(atoms: &[Atom]) -> Option<(&[Atom], &Atom, String)> {
    let (index, verb) = atoms
        .iter()
        .enumerate()
        .find(|(_, atom)| like(atom, &["使える"]))?;
    if !finite_affirmative(verb, &atoms[index + 1..])?.is_empty() || atoms.iter().any(boundary) {
        return None;
    }
    let [topic @ .., from, first_case, to, last_case] = &atoms[..index] else {
        return None;
    };
    if !attached_to(from, first_case, verb, "obl", "から")
        || !attached_to(to, last_case, verb, "obl", "まで")
    {
        return None;
    }
    let start = render_temporal_made_atom(from)?;
    let end = render_temporal_made_atom(to)?;
    Some((topic, verb, format!("從{start}到{end}都能使用")))
}

fn availability_window(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let (topic, verb, predicate) = availability_frame(atoms)?;
    let subject = match topic {
        [] => String::new(),
        [name @ .., head, case]
            if matches!(case.surface.as_str(), "は" | "が")
                && attached_to(head, case, verb, "nsubj", &case.surface) =>
        {
            noun_phrase(&topic[..name.len() + 1], doc, sentence)?
        }
        _ => return None,
    };
    Some(format!("{subject}{predicate}"))
}

fn paused_battery_window(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<(String, usize, usize)> {
    if !atoms.iter().any(|atom| atom.surface == "、") {
        return None;
    }
    let (topic, verb, predicate) = availability_frame(atoms)?;
    let [.., battery, case, comma] = topic else {
        return None;
    };
    let nominal = &topic[..topic.len() - 2];
    if comma.surface != "、"
        || comma.upos != Some(Upos::Punct)
        || comma.deprel != "punct"
        || comma.head != verb.doc_tok_idx
        || !attached_to(battery, case, verb, "nsubj", "は")
        || render(&battery.surface, battery.lemma.as_deref()) != Some("電池")
        || !owns_nominal(nominal)
        || ordinary_quote::sentence_touches_quote(chars, doc, sentence)
    {
        return None;
    }
    let subject = noun_phrase(nominal, doc, sentence)?;
    let subject_chars = subject.chars().count();
    Some((
        format!("{subject}{predicate}"),
        case.span.end_char,
        subject_chars,
    ))
}

fn competition_action(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    if atoms.iter().any(boundary) {
        return None;
    }
    let (index, verb) = atoms
        .iter()
        .enumerate()
        .find(|(_, atom)| atom.deprel == "root")?;
    let aspect = finite_affirmative(verb, &atoms[index + 1..])?;
    let arguments = &atoms[..index];
    if like(verb, &["当たる"])
        && let [ball, subject_case, modifiers @ .., post, goal_case] = arguments
        && like(ball, &["ボール"])
        && render(&post.surface, post.lemma.as_deref()) == Some("球門柱")
        && attached_to(ball, subject_case, verb, "nsubj", "が")
        && attached_to(post, goal_case, verb, "obl", "に")
        && (modifiers.is_empty()
            || matches!(modifiers, [goal, genitive]
                if like(goal, &["ゴール"]) && goal.head == post.doc_tok_idx
                    && goal.deprel == "nmod" && genitive.surface == "の"
                    && dasu_case_link(goal, genitive)))
    {
        return Some(format!("球撞到{aspect}球門柱"));
    }
    let [opposition @ .., attack, direction, counter, object_case] = arguments else {
        return None;
    };
    if !like(verb, &["仕掛ける"])
        || !like(attack, &["攻撃"])
        || render(&counter.surface, counter.lemma.as_deref()) != Some("反擊")
        || !attached_to(attack, direction, verb, "obl", "に")
        || !attached_to(counter, object_case, verb, "obj", "を")
    {
        return None;
    }
    let opposition = noun_phrase(&arguments[..opposition.len() + 1], doc, sentence)?;
    Some(format!("因應{opposition}發動{aspect}反擊"))
}

fn competition_setting(atoms: &[Atom]) -> Option<String> {
    let [sport, genitive, match_noun, position] = atoms else {
        return None;
    };
    if atoms.iter().any(boundary)
        || sport.head != match_noun.doc_tok_idx
        || sport.deprel != "nmod"
        || genitive.surface != "の"
        || !dasu_case_link(sport, genitive)
        || !like(match_noun, &["試合"])
        || match_noun.deprel != "obl"
        || position.surface != "で"
        || !dasu_case_link(match_noun, position)
    {
        return None;
    }
    let sport = match sport.surface.as_str() {
        "サッカー" => "足球",
        "野球" => "棒球",
        _ => return None,
    };
    Some(format!("{sport}比賽中"))
}

fn object_preference(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let [noun, topic, liking, ending @ ..] = atoms else {
        return None;
    };
    if !supported(&noun.surface)
        && !(noun.lemma.as_deref() == Some(LOCKED_OBJECT_ATOM)
            && nominal_possession::whole_nominal_lock(noun, doc))
    {
        return None;
    }
    let simple_copula = match ending {
        [] => true,
        [copula] => {
            !copula.is_locked
                && copula.head == liking.doc_tok_idx
                && copula.deprel == "cop"
                && matches!(copula.surface.as_str(), "です" | "だ")
        }
        _ => false,
    };
    if liking.is_locked
        || liking.upos != Some(Upos::Adj)
        || liking.deprel != "root"
        || !like(liking, &["好き", "大好き"])
        || !attached_to(noun, topic, liking, "nsubj", "は")
        || !simple_copula
    {
        return None;
    }
    let degree = if like(liking, &["大好き"]) {
        "很"
    } else {
        ""
    };
    let object = noun_phrase(std::slice::from_ref(noun), doc, sentence)?;
    Some(format!("{degree}喜歡{object}"))
}

fn counter_at_location(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let index = atoms.iter().position(|atom| atom.deprel == "root")?;
    let existence = &atoms[index];
    let [place, position, count @ .., item, subject] = &atoms[..index] else {
        return None;
    };
    let [number @ .., people, object_case, predicate] = count else {
        return None;
    };
    // This is the counting instrument reading. An ordinary counter or a
    // broader relative with its own location still uses the regular engine.
    if atoms.iter().any(boundary)
        || !like(place, &["入口", "出口"])
        || !like(predicate, &["数える", "計測する"])
        || !like(existence, &["ある"])
        || !finite_affirmative(existence, &atoms[index + 1..])?.is_empty()
        || !like(people, &["人数", "人員"])
        || render(&item.surface, item.lemma.as_deref()) != Some("計數器")
        || predicate.deprel != "acl"
        || predicate.head != item.doc_tok_idx
        || !attached_to(item, subject, existence, "nsubj", "が")
        || !attached_to(people, object_case, predicate, "obj", "を")
        || (!attached_to(place, position, existence, "obl", "に")
            && !attached_to(place, position, predicate, "obl", "に"))
    {
        return None;
    }
    let place = translate_single_ja_term(&place.surface, place.lemma.as_deref(), place.upos);
    let amount = noun_phrase(&count[..number.len() + 1], doc, sentence)?;
    Some(format!("{place}有計算{amount}的計數器"))
}

fn performance_seen(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let index = atoms.iter().position(|atom| atom.deprel == "root")?;
    let watch = &atoms[index];
    let aspect = finite_affirmative(watch, &atoms[index + 1..])?;
    let [
        location @ ..,
        performance,
        make,
        passive,
        past,
        work,
        object,
    ] = &atoms[..index]
    else {
        return None;
    };
    if atoms.iter().any(boundary)
        || !like(watch, &["見る"])
        || !like(performance, &["上演", "公演"])
        || make.upos != Some(Upos::Verb)
        || !like(make, &["する"])
        || make.doc_tok_idx.is_none()
        || work.doc_tok_idx.is_none()
        || make.head != work.doc_tok_idx
        || make.deprel != "acl"
        || performance.head != make.doc_tok_idx
        || ![passive, past].iter().all(|atom| {
            atom.upos == Some(Upos::Aux) && atom.head == make.doc_tok_idx && atom.deprel == "aux"
        })
        || passive.lemma.as_deref() != Some("れる")
        || past.surface != "た"
        || render(&work.surface, work.lemma.as_deref()) != Some("戲劇")
        || !attached_to(work, object, watch, "obj", "を")
    {
        return None;
    }
    let performed_at = match location {
        [] => "演出的".to_owned(),
        [modifiers @ .., place, marker] if attached_to(place, marker, make, "obl", "で") => {
            let place = noun_phrase(&location[..modifiers.len() + 1], doc, sentence)?;
            format!("在{place}演出的")
        }
        _ => return None,
    };
    Some(format!("看{aspect}{performed_at}戲劇"))
}

fn pitching_pair(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let [
        prefix @ ..,
        pitcher,
        together,
        catcher,
        genitive,
        battery,
        topic,
    ] = atoms
    else {
        return None;
    };
    if atoms.iter().any(boundary)
        || !like(pitcher, &["投手"])
        || !like(catcher, &["捕手"])
        || render(&battery.surface, battery.lemma.as_deref()) != Some("投捕搭檔")
        || catcher.head != battery.doc_tok_idx
        || catcher.deprel != "nmod"
        || together.surface != "と"
        || !dasu_case_link(pitcher, together)
        || genitive.surface != "の"
        || !dasu_case_link(catcher, genitive)
        || battery.deprel != "nsubj"
        || topic.surface != "は"
        || !dasu_case_link(battery, topic)
    {
        return None;
    }
    let owner = match prefix {
        [] => String::new(),
        [parts @ .., team, possessive]
            if team.head == pitcher.doc_tok_idx
                && team.deprel == "nmod"
                && possessive.surface == "の"
                && dasu_case_link(team, possessive) =>
        {
            format!(
                "{}的",
                noun_phrase(&prefix[..parts.len() + 1], doc, sentence)?
            )
        }
        _ => return None,
    };
    Some(format!("{owner}投捕搭檔"))
}

pub(super) fn contextual_nominal_prefix(atoms: &[Atom]) -> Option<(&'static str, usize)> {
    if let [baseball, team, ..] = atoms
        && !baseball.is_locked
        && !team.is_locked
        && like(baseball, &["野球"])
        && like(team, &["チーム"])
        && team.doc_tok_idx.is_some()
        && baseball.head == team.doc_tok_idx
        && baseball.deprel == "compound"
        && baseball.span.end_char == team.span.start_char
    {
        return Some(("棒球隊", 2));
    }
    None
}

pub(super) fn eye_side(
    modifier: &[Atom],
    nominal: &[Atom],
    source: &[Atom],
) -> Option<&'static str> {
    let [side, genitive] = modifier else {
        return None;
    };
    let [eye, subject, ..] = nominal else {
        return None;
    };
    if [side, genitive, eye, subject].into_iter().any(boundary)
        || side.upos != Some(Upos::Noun)
        || eye.upos != Some(Upos::Noun)
        || eye.surface != "目"
        || side.span.end_char != genitive.span.start_char
        || genitive.span.end_char != eye.span.start_char
        || !attached_to(side, genitive, eye, "nmod", "の")
        || !source.iter().any(|predicate| {
            !predicate.is_locked
                && predicate.upos == Some(Upos::Adj)
                && like(predicate, &["痛い"])
                && attached_to(eye, subject, predicate, "nsubj", "が")
        })
    {
        return None;
    }
    match side.surface.as_str() {
        "右" => Some("右眼"),
        "左" => Some("左眼"),
        _ => None,
    }
}

fn mountain_ride(atoms: &[Atom]) -> Option<(&Atom, &Atom)> {
    if let [mountain, genitive, ride, ..] = atoms
        && !mountain.is_locked
        && !ride.is_locked
        && like(mountain, &["山"])
        && ride.doc_tok_idx.is_some()
        && mountain.head == ride.doc_tok_idx
        && mountain.deprel == "nmod"
        && genitive.surface == "の"
        && dasu_case_link(mountain, genitive)
        && render(&ride.surface, ride.lemma.as_deref()) == Some("纜車")
    {
        return Some((mountain, ride));
    }
    None
}

fn sentence_body(atoms: &[Atom]) -> Option<(&[Atom], String)> {
    let [body @ .., punctuation] = atoms else {
        return None;
    };
    if punctuation.is_locked
        || !matches!(punctuation.surface.as_str(), "。" | "！" | "？" | "!" | "?")
    {
        return None;
    }
    Some((body, localize_punct(&punctuation.surface)))
}

fn cable_ride(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let index = atoms.iter().position(|atom| like(atom, &["乗る"]))?;
    let boarding = &atoms[index];
    let [time @ .., _, _, ride, direction] = &atoms[..index] else {
        return None;
    };
    if atoms.iter().any(boundary)
        || boarding.upos != Some(Upos::Verb)
        || !attached_to(ride, direction, boarding, "obl", "に")
    {
        return None;
    }
    mountain_ride(&atoms[time.len()..time.len() + 3])?;
    let time = match time {
        [] => String::new(),
        [when, marker]
            if matches!(marker.surface.as_str(), "は" | "に")
                && (attached_to(when, marker, boarding, "nsubj", &marker.surface)
                    || attached_to(when, marker, boarding, "obl", &marker.surface)) =>
        {
            render_temporal_made_atom(when)?
        }
        _ => return None,
    };
    if boarding.deprel == "root" {
        let aspect = finite_affirmative(boarding, &atoms[index + 1..])?;
        return Some(format!("{time}搭乘{aspect}山上的纜車"));
    }
    let [connector, destination @ ..] = &atoms[index + 1..] else {
        return None;
    };
    let go_index = destination.iter().position(|atom| atom.deprel == "root")?;
    let go = &destination[go_index];
    let aspect = finite_affirmative(go, &destination[go_index + 1..])?;
    let [place_parts @ .., place, case] = &destination[..go_index] else {
        return None;
    };
    if boarding.deprel != "advcl"
        || boarding.head != go.doc_tok_idx
        || connector.surface != "て"
        || connector.deprel != "mark"
        || connector.head != boarding.doc_tok_idx
        || boarding.span.end_char != connector.span.start_char
        || !like(go, &["行く"])
        || !matches!(case.surface.as_str(), "に" | "へ")
        || !attached_to(place, case, go, "obl", &case.surface)
    {
        return None;
    }
    let viewing_platform = place.upos == Some(Upos::Noun)
        && match place_parts {
            [] => place.surface == "展望台",
            [view] => {
                view.surface == "展望"
                    && place.surface == "台"
                    && view.upos == Some(Upos::Noun)
                    && view.deprel == "compound"
                    && view.head == place.doc_tok_idx
                    && view.span.end_char == place.span.start_char
            }
            _ => false,
        };
    let place = if viewing_platform {
        "觀景台".to_owned()
    } else {
        noun_phrase(&destination[..place_parts.len() + 1], doc, sentence)?
    };
    Some(format!("{time}搭乘山上的纜車去{aspect}{place}"))
}

fn additive_music_listening(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<String> {
    let index = atoms
        .iter()
        .position(|verb| verb.deprel == "root" && like(verb, &["聞く", "聴く"]))?;
    let [modifiers @ .., music, focus] = &atoms[..index] else {
        return None;
    };
    let verb = &atoms[index];
    // The parser can assign も the subject relation. A musical work in
    // this listening frame is the thing heard.
    if atoms.iter().any(boundary)
        || music.upos != Some(Upos::Noun)
        || !like(music, &["曲", "楽曲"])
        || !matches!(music.deprel.as_str(), "obj" | "nsubj")
        || !attached_to(music, focus, verb, &music.deprel, "も")
        || super::ordinary_quote::sentence_touches_quote(chars, doc, sentence)
    {
        return None;
    }
    match modifiers {
        [] => {}
        [modifier]
            if modifier.upos == Some(Upos::Adj)
                && modifier.deprel == "amod"
                && modifier.head == music.doc_tok_idx
                && modifier.span.end_char == music.span.start_char => {}
        _ => return None,
    }
    let aspect = finite_affirmative(verb, &atoms[index + 1..])?;
    let music = noun_phrase(&atoms[..index - 1], doc, sentence)?;
    Some(format!("也聽{aspect}{music}"))
}

fn watching_community(
    atoms: &[Atom],
    marker: &Atom,
    watch: &Atom,
    chars: &[char],
) -> Option<&'static str> {
    let first = atoms.first()?;
    let last = atoms.last()?;
    if first.upos != Some(Upos::Noun)
        || !atoms
            .windows(2)
            .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
        || marker.surface != "が"
        || marker.deprel != "case"
        || marker.upos != Some(Upos::Adp)
        || last.span.end_char != marker.span.start_char
        || marker.head.is_none()
        || watch.doc_tok_idx.is_none()
        || !atoms.iter().any(|actor| {
            actor.doc_tok_idx == marker.head
                && actor.head == watch.doc_tok_idx
                && actor.deprel == "nsubj"
        })
    {
        return None;
    }
    let suffix: String = chars
        .get(first.span.end_char..marker.span.start_char)?
        .iter()
        .collect();
    if suffix != "じゅう" {
        return None;
    }
    match first.surface.as_str() {
        "町" | "街" => Some("全鎮居民"),
        "村" => Some("全村居民"),
        "市" => Some("全市居民"),
        _ => None,
    }
}

fn watched_event(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<(String, usize, usize)> {
    let comma = atoms
        .iter()
        .position(|atom| matches!(atom.surface.as_str(), "、" | "，"))?;
    let [topic @ .., event, topic_case] = &atoms[..comma] else {
        return None;
    };
    let tail = &atoms[comma + 1..];
    let end = tail.iter().position(|atom| atom.deprel == "root")?;
    let result_verb = &tail[end];
    let [community @ .., actor_case, watch, drama, result_case] = &tail[..end] else {
        return None;
    };
    let aspect = finite_affirmative(result_verb, &tail[end + 1..])?;
    if atoms.iter().any(boundary)
        || !like(watch, &["見守る"])
        || watch.deprel != "acl"
        || watch.head != drama.doc_tok_idx
        || !like(result_verb, &["なる"])
        || render(&drama.surface, drama.lemma.as_deref()) != Some("戲劇性事件")
        || !attached_to(drama, result_case, result_verb, "obl", "に")
        || (!attached_to(event, topic_case, result_verb, "nsubj", "は")
            && !attached_to(event, topic_case, watch, "nsubj", "は"))
    {
        return None;
    }
    let people = watching_community(community, actor_case, watch, chars)?;
    let event_text = match topic {
        [det]
            if det.head == event.doc_tok_idx && det.surface == "その" && like(event, &["再会"]) =>
        {
            "那場重逢".to_owned()
        }
        _ => noun_phrase(&atoms[..comma - 1], doc, sentence)?,
    };
    let head = event_text.chars().count();
    let result = if aspect.is_empty() {
        "成為"
    } else {
        "成了"
    };
    Some((
        format!("{event_text}{result}{people}關注的戲劇性事件"),
        topic_case.span.end_char,
        head,
    ))
}

pub(super) fn contextual_sentence(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if let Some(utterance) = display::render(atoms, doc, sentence, chars) {
        return Some(utterance);
    }
    let (body, punctuation) = sentence_body(atoms)?;
    let (mut text, source_cut, target_cut) = match watched_event(body, doc, sentence, chars)
        .or_else(|| situated::weather_food(body, doc, sentence))
        .or_else(|| paused_battery_window(body, doc, sentence, chars))
    {
        Some(pieces) => pieces,
        None => {
            let clause = cable_ride(body, doc, sentence)
                .or_else(|| additive_music_listening(body, doc, sentence, chars))
                .or_else(|| situated::quoted_search(body, doc, sentence))
                .or_else(|| situated::purchases(body))
                .or_else(|| situated::unresolved_quality(body))
                .or_else(|| situated::scheduled_game(body))
                .or_else(|| situated::vacant_position(body, doc, sentence))
                .or_else(|| situated::charge_battery(body))
                .or_else(|| social_activity::render(body, doc, sentence))
                .or_else(|| timing::render(body, doc, sentence))?;
            let length = clause.chars().count() + punctuation.chars().count();
            (
                clause,
                doc.segmentation.sentences.get(sentence)?.span.end_char,
                length,
            )
        }
    };
    text.push_str(&punctuation);
    let alignments = align_boundary(doc, sentence, source_cut, target_cut, text.chars().count());
    Some((text, alignments))
}

pub(super) fn render_argument_frame(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
) -> Option<String> {
    located_shower_failure(atoms, doc, sentence)
        .or_else(|| installed_shower_use(atoms))
        .or_else(|| list_arrangement(atoms, doc, sentence))
        .or_else(|| availability_window(atoms, doc, sentence))
        .or_else(|| competition_action(atoms, doc, sentence))
        .or_else(|| competition_setting(atoms))
        .or_else(|| object_preference(atoms, doc, sentence))
        .or_else(|| counter_at_location(atoms, doc, sentence))
        .or_else(|| performance_seen(atoms, doc, sentence))
        .or_else(|| pitching_pair(atoms, doc, sentence))
        .or_else(|| timing::render(atoms, doc, sentence))
        .or_else(|| situated::purchases(atoms))
}

fn located_shower_failure(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    if atoms.iter().any(|a| a.is_locked) {
        return None;
    }
    let [
        place @ ..,
        place_case,
        relative,
        shower,
        subject_case,
        failure,
        action,
        past,
    ] = atoms
    else {
        return None;
    };
    let place_head = place.last()?;
    if place
        .iter()
        .any(|a| !matches!(a.upos, Some(Upos::Noun | Upos::Propn | Upos::Adp)))
        || place_case.surface != "に"
        || !dasu_case_link(place_head, place_case)
        || place_head.deprel != "obl"
        || place_head.head != relative.doc_tok_idx
        || relative.doc_tok_idx.is_none()
        || relative.deprel != "acl"
        || !like(relative, &["ある"])
        || relative.head != shower.doc_tok_idx
        || shower.doc_tok_idx.is_none()
        || render(&shower.surface, shower.lemma.as_deref()) != Some("淋浴設備")
        || shower.deprel != "nsubj"
        || shower.head != failure.doc_tok_idx
        || subject_case.surface != "が"
        || !dasu_case_link(shower, subject_case)
        || failure.surface != "故障"
        || failure.deprel != "advcl"
        || failure.head != action.doc_tok_idx
        || action.doc_tok_idx.is_none()
        || action.deprel != "root"
        || action.lemma.as_deref() != Some("する")
        || past.surface != "た"
        || past.deprel != "aux"
        || past.head != action.doc_tok_idx
    {
        return None;
    }
    let location = noun_phrase(place, doc, sentence)?;
    if location.is_empty() {
        return None;
    }
    Some(format!("{location}裡的淋浴設備故障了"))
}

fn installed_shower_use(atoms: &[Atom]) -> Option<String> {
    if atoms.iter().any(|a| a.is_locked) {
        return None;
    }
    let [prefix @ .., shower, object_case, action, past] = atoms else {
        return None;
    };
    if render(&shower.surface, shower.lemma.as_deref()) != Some("淋浴設備")
        || object_case.surface != "を"
        || !dasu_case_link(shower, object_case)
        || shower.deprel != "obj"
        || shower.head != action.doc_tok_idx
        || !like(action, &["使う"])
        || action.deprel != "root"
        || action.doc_tok_idx.is_none()
        || past.surface != "た"
        || past.deprel != "aux"
        || past.head != action.doc_tok_idx
    {
        return None;
    }
    let (modifier_case, before_case) = prefix.split_last()?;
    if modifier_case.surface != "の" {
        return None;
    }
    let modifier_end = before_case.last()?;
    if modifier_case.head != modifier_end.doc_tok_idx
        || modifier_case.deprel != "case"
        || modifier_end.deprel != "nmod"
        || modifier_end.head != shower.doc_tok_idx
    {
        return None;
    }
    let location_case_index = before_case.iter().rposition(|a| a.surface == "に")?;
    let (location_phrase, remainder) = before_case.split_at(location_case_index);
    let [location_case, modifier @ ..] = remainder else {
        return None;
    };
    let location = location_phrase.last()?;
    if !dasu_case_link(location, location_case)
        || location.deprel != "obl"
        || location.head != action.doc_tok_idx
        || !matches!(
            modifier
                .iter()
                .map(|a| a.surface.as_str())
                .collect::<String>()
                .as_str(),
            "備え付け" | "備付け"
        )
        || modifier
            .windows(2)
            .any(|w| w[0].span.end_char != w[1].span.start_char)
    {
        return None;
    }
    let time = match &location_phrase[..location_phrase.len() - 1] {
        [] => String::new(),
        [day, topic]
            if matches!(day.surface.as_str(), "昨日" | "今日" | "明日")
                && topic.surface == "は"
                && dasu_case_link(day, topic) =>
        {
            translate_single_ja_term(&day.surface, day.lemma.as_deref(), day.upos)
        }
        _ => return None,
    };
    let location_text =
        translate_single_ja_term(&location.surface, location.lemma.as_deref(), location.upos);
    if location_text.is_empty() {
        return None;
    }
    Some(format!("{time}使用了{location_text}附設的淋浴設備"))
}

fn list_arrangement(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let [object @ .., object_case, list, list_case, action, past] = atoms else {
        return None;
    };
    if object.is_empty()
        || atoms.iter().any(|a| a.is_locked)
        || action.lemma.as_deref() != Some(LIST_ARRANGE)
        || render(&list.surface, list.lemma.as_deref()) != Some("清單")
        || past.surface != "た"
        || !super::dasu_case_link(list, list_case)
        || list_case.surface != "に"
        || list.head != action.doc_tok_idx
        || list.deprel != "obl"
        || past.head != action.doc_tok_idx
        || past.deprel != "aux"
    {
        return None;
    }
    let object_head = object.last()?;
    if object_case.surface != "を"
        || !super::dasu_case_link(object_head, object_case)
        || object_head.head != action.doc_tok_idx
        || object_head.deprel != "obj"
    {
        return None;
    }
    let object_text = noun_phrase(object, doc, sentence)?;
    Some(format!("把{object_text}整理成清單"))
}

/// Keep the script and the material being written with their own predicate,
/// even when a reading pause follows the destination.
pub(super) fn script_addition(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
) -> Option<(String, Vec<ClauseAlignment>)> {
    let (body, punctuation) = match atoms {
        [body @ .., end] if matches!(end.surface.as_str(), "。" | "！" | "？" | "!" | "?") => {
            if end.is_locked {
                return None;
            }
            (body, localize_punct(&end.surface))
        }
        _ => (atoms, String::new()),
    };
    if body.iter().any(boundary)
        || !body.iter().any(|atom| {
            atom.surface == "ドラマ" && render(&atom.surface, atom.lemma.as_deref()) == Some("劇本")
        })
    {
        return None;
    }
    let root_index = body.iter().position(|atom| atom.deprel == "root")?;
    let root = &body[root_index];
    let root_id = root.doc_tok_idx?;
    if root.upos != Some(Upos::Verb) {
        return None;
    }
    let verb_index = if like(root, &["書き足す"]) {
        root_index
    } else {
        let before = root_index.checked_sub(1)?;
        let stem = &body[before];
        if !(like(root, &["足す"])
            && stem.surface == "書き"
            && like(stem, &["書く"])
            && stem.upos == Some(Upos::Verb)
            && stem.head == Some(root_id)
            && stem.deprel == "advcl"
            && stem.span.end_char == root.span.start_char)
        {
            return None;
        }
        before
    };
    let stem = &body[verb_index];
    let stem_id = stem.doc_tok_idx?;
    let ending = &body[root_index + 1..];
    if ending
        .iter()
        .any(|atom| atom.upos != Some(Upos::Aux) || atom.head != Some(root_id))
    {
        return None;
    }
    let finite: String = body[verb_index..]
        .iter()
        .map(|atom| atom.surface.as_str())
        .collect();
    let action = match finite.as_str() {
        "書き足す" | "書き足します" => "補寫",
        "書き足した" | "書き足しました" => "補寫了",
        _ => return None,
    };
    let owns_case = |noun: &Atom, particle: &Atom| {
        matches!(noun.head, Some(head) if head == stem_id || head == root_id)
            && dasu_case_link(noun, particle)
    };
    let [arguments @ .., object_head, object_case] = &body[..verb_index] else {
        return None;
    };
    if object_head.deprel != "obj"
        || object_case.surface != "を"
        || !owns_case(object_head, object_case)
    {
        return None;
    }
    let place_index = arguments.windows(2).position(|pair| {
        let place = &pair[0];
        let particle = &pair[1];
        place.deprel == "obl"
            && particle.surface == "に"
            && render(&place.surface, place.lemma.as_deref()) == Some("劇本")
            && owns_case(place, particle)
    })?;
    let location = &arguments[..=place_index];
    let placement_case = &arguments[place_index + 1];
    if !owns_nominal(location) {
        return None;
    }
    let material = &body[place_index + 2..verb_index - 1];
    let material = match material {
        [comma, remaining @ ..] if matches!(comma.surface.as_str(), "、" | "，") => {
            if !location
                .iter()
                .any(|atom| atom.doc_tok_idx.is_some() && atom.doc_tok_idx == comma.head)
            {
                return None;
            }
            remaining
        }
        _ => material,
    };
    if !owns_nominal(material) {
        return None;
    }
    let place = festival_performance_script(location)
        .map(str::to_owned)
        .or_else(|| {
            nominal_possession::noun_phrase(location, doc, sentence, TargetVariant::ZhHant)
        })?;
    let item = written_material(material, doc, sentence)?;
    let prefix = format!("{place}裡");
    let pivot = prefix.chars().count();
    let output = format!("{prefix}{action}{item}{punctuation}");
    let alignments = align_boundary(
        doc,
        sentence,
        placement_case.span.end_char,
        pivot,
        output.chars().count(),
    );
    Some((output, alignments))
}

fn festival_performance_script(atoms: &[Atom]) -> Option<&'static str> {
    let [festival, venue_case, predicate @ .., script] = atoms else {
        return None;
    };
    if festival.surface != "文化祭" || festival.upos != Some(Upos::Noun) {
        return None;
    }
    let verb = match predicate {
        [verb] if verb.surface == "上演する" => verb,
        [performance, verb]
            if performance.surface == "上演"
                && performance.upos == Some(Upos::Noun)
                && performance.deprel == "compound"
                && performance.head == verb.doc_tok_idx
                && performance.span.end_char == verb.span.start_char
                && verb.surface == "する" =>
        {
            verb
        }
        _ => return None,
    };
    (verb.upos == Some(Upos::Verb)
        && verb.deprel == "acl"
        && verb.head == script.doc_tok_idx
        && attached_to(festival, venue_case, verb, "obl", "で"))
    .then_some("要在文化祭上演的劇本")
}

fn align_boundary(
    doc: &Document,
    sentence: usize,
    source_cut: usize,
    target_cut: usize,
    target_end: usize,
) -> Vec<ClauseAlignment> {
    doc.segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, clause)| clause.sentence == sentence)
        .map(|(index, clause)| ClauseAlignment {
            sentence,
            clause: index,
            source_span: clause.span,
            target_span: Span {
                start_char: if clause.span.start_char >= source_cut {
                    target_cut
                } else {
                    0
                },
                end_char: if clause.span.end_char <= source_cut {
                    target_cut
                } else {
                    target_end
                },
            },
        })
        .collect()
}

fn owns_nominal(atoms: &[Atom]) -> bool {
    let Some((head, modifiers)) = atoms.split_last() else {
        return false;
    };
    let Some(head_id) = head.doc_tok_idx else {
        return false;
    };
    modifiers.iter().all(|atom| {
        if atom.upos == Some(Upos::Punct) {
            return false;
        }
        let mut governor = atom.head;
        for _ in modifiers {
            let Some(id) = governor else {
                return false;
            };
            if id == head_id {
                return true;
            }
            governor = modifiers
                .iter()
                .find(|part| part.doc_tok_idx == Some(id))
                .and_then(|part| part.head);
        }
        false
    })
}

fn written_material(atoms: &[Atom], doc: &Document, sentence: usize) -> Option<String> {
    let noun_phrase = |parts: &[Atom], split_coordination: Option<usize>| {
        if let [stage, genitive, direction] = parts
            && stage.upos == Some(Upos::Noun)
            && like(stage, &["舞台", "舞臺"])
            && genitive.surface == "の"
            && dasu_case_link(stage, genitive)
            && genitive.span.end_char == direction.span.start_char
            && direction.upos == Some(Upos::Noun)
            && direction.doc_tok_idx.is_some()
            && like(direction, &["指示"])
            && stage.deprel == "nmod"
            && (stage.head == direction.doc_tok_idx
                || (split_coordination.is_some()
                    && stage.head == split_coordination
                    && direction.deprel == "compound"
                    && direction.head == split_coordination))
        {
            return Some("舞台指示".to_owned());
        }
        nominal_possession::noun_phrase(parts, doc, sentence, TargetVariant::ZhHant)
    };
    let dialogue = |line: &Atom| {
        line.upos == Some(Upos::Noun) && like(line, &["せりふ", "セリフ", "台詞", "科白"])
    };
    if let [line] = atoms
        && dialogue(line)
    {
        return Some("台詞".to_owned());
    }
    if let [left @ .., conjunction, line] = atoms
        && dialogue(line)
        && conjunction.surface == "と"
        && let Some(other) = left.last()
        && owns_nominal(left)
        && (dasu_case_link(other, conjunction)
            || (conjunction.deprel == "cc" && conjunction.head == line.doc_tok_idx))
        && conjunction.span.end_char == line.span.start_char
    {
        return Some(format!("{}和台詞", noun_phrase(left, None)?));
    }
    let [left @ .., start, middle, end] = atoms else {
        return noun_phrase(atoms, None);
    };
    // The analyzer can tokenize とせりふ as とせ / り / ふ. Keep the
    // coordination only when each fragment belongs to the object.
    if start.surface == "とせ" && middle.surface == "り" && end.surface == "ふ" {
        let left_head = left.last()?;
        if !(start.head == end.doc_tok_idx
            && middle.head == start.doc_tok_idx
            && left_head.head == start.doc_tok_idx
            && left_head.span.end_char == start.span.start_char
            && start.span.end_char == middle.span.start_char
            && middle.span.end_char == end.span.start_char)
        {
            return None;
        }
        return Some(format!("{}和台詞", noun_phrase(left, start.doc_tok_idx)?));
    }
    noun_phrase(atoms, None)
}

pub(super) fn teamwork_idiom(atoms: &[Atom]) -> Option<&'static str> {
    if atoms.iter().any(|atom| atom.is_locked) {
        return None;
    }
    let (degree, words) = match atoms {
        [degree, words @ ..]
            if degree.upos == Some(Upos::Adv) && like(degree, &["とても", "よく"]) =>
        {
            (Some(degree), words)
        }
        _ => (None, atoms),
    };
    let [breath, case, verb, ..] = words else {
        return None;
    };
    if breath.surface != "息"
        || breath.deprel != "nsubj"
        || verb.doc_tok_idx.is_none()
        || breath.head != verb.doc_tok_idx
        || case.surface != "が"
        || !dasu_case_link(breath, case)
        || !like(verb, &["合う"])
        || degree.is_some_and(|word| word.head != verb.doc_tok_idx)
    {
        return None;
    }
    let finite: String = words[2..]
        .iter()
        .map(|atom| atom.surface.as_str())
        .collect();
    if !matches!(
        finite.as_str(),
        "合う" | "合います" | "合っている" | "合っています"
    ) {
        return None;
    }
    Some(match degree.map(|word| word.surface.as_str()) {
        Some("とても") => "非常有默契",
        Some("よく") => "很有默契",
        _ => "有默契",
    })
}

struct Context<'a> {
    noun: &'a Atom,
    local: &'a [Atom],
}

impl Context<'_> {
    fn compound_modifier(&self, first: &str, last: &str) -> bool {
        self.local.windows(2).any(|pair| {
            let [prefix, head] = pair else {
                return false;
            };
            !prefix.is_locked
                && !head.is_locked
                && prefix.surface == first
                && head.surface == last
                && prefix.deprel == "compound"
                && prefix.head == head.doc_tok_idx
                && head.deprel == "nmod"
                && head.head == self.noun.doc_tok_idx
                && prefix.span.end_char == head.span.start_char
        })
    }
    fn katakana_reading(&self) -> Option<&'static str> {
        match self.noun.surface.as_str() {
            "リスト" => {
                let list = self.case(&["に"]) && self.predicate("obl", &["まとめる", "纏める"]);
                let composer_work = (self.modifier(&["作曲家"])
                    || self.compound_modifier("作曲", "家"))
                    && self.noun.deprel == "nmod"
                    && self.head().is_some_and(|head| like(head, &["曲", "作品"]))
                    && self.case(&["の"]);
                let composer_subject = self.predicate("nsubj", &["書く"])
                    && self.head().is_some_and(|head| {
                        head.doc_tok_idx.is_some() && head.deprel == "root" && head.head.is_none()
                    })
                    && self.case(&["は", "が"])
                    && self.modifier(&["作曲家"])
                    && self.peer(&["曲", "作品"], "obj", &["を"]);
                let named_composer = self.predicate("obl", &["書く"])
                    && self.case(&["という"])
                    && self.peer(&["作曲家"], "nsubj", &["は", "が"])
                    && self.peer(&["曲", "作品"], "obj", &["を"]);
                let composer = composer_work || composer_subject || named_composer;
                let proper = faberline_nlp::lexicon::ja::lookup_ja_gloss(
                    &self.noun.surface,
                    Some(Upos::Propn),
                );
                let common = faberline_nlp::lexicon::ja::lookup_ja_gloss(
                    &self.noun.surface,
                    Some(Upos::Noun),
                );
                if composer && !list && proper.is_some() && proper != common {
                    proper
                } else if list && !composer {
                    Some("清單")
                } else {
                    None
                }
            }
            "シャワー" => {
                let bathing = self.case(&["を"]) && self.predicate("obj", &["浴びる"]);
                let equipment_use = (self.modifier(&["備え付け", "備付け"])
                    || self.compound_modifier("備え", "付け"))
                    && self.case(&["を"])
                    && self.predicate("obj", &["使う"]);
                let equipment_failure =
                    self.case(&["が", "は"]) && self.predicate("nsubj", &["壊れる", "故障"]);
                let equipment = equipment_use || equipment_failure;
                select(&[(bathing, "澡"), (equipment, "淋浴設備")])
            }
            _ => None,
        }
    }

    fn head(&self) -> Option<&Atom> {
        let head = self.noun.head?;
        self.local
            .iter()
            .find(|atom| atom.doc_tok_idx == Some(head))
    }

    fn predicate(&self, role: &str, words: &[&str]) -> bool {
        self.head().is_some_and(|head| {
            head.upos == Some(Upos::Verb) && self.noun.deprel == role && like(head, words)
        })
    }

    fn case_of(&self, noun: &Atom, choices: &[&str]) -> bool {
        noun.doc_tok_idx.is_some()
            && self
                .local
                .iter()
                .any(|case| dasu_case_link(noun, case) && choices.contains(&case.surface.as_str()))
    }

    fn case(&self, choices: &[&str]) -> bool {
        self.case_of(self.noun, choices)
    }

    fn modifier(&self, words: &[&str]) -> bool {
        self.local.iter().any(|atom| {
            atom.head == self.noun.doc_tok_idx
                && matches!(atom.deprel.as_str(), "amod" | "nmod" | "compound")
                && like(atom, words)
        })
    }

    fn relatives(&self) -> impl Iterator<Item = &Atom> {
        self.local.iter().filter(|atom| {
            atom.head == self.noun.doc_tok_idx
                && atom.upos == Some(Upos::Verb)
                && matches!(atom.deprel.as_str(), "acl" | "acl:relcl")
        })
    }

    fn relative(&self, words: &[&str]) -> bool {
        self.relatives().any(|atom| like(atom, words))
    }

    fn relative_argument(&self, verb: &[&str], term: &[&str], roles: &[&str]) -> bool {
        self.relatives().any(|predicate| {
            predicate.doc_tok_idx.is_some()
                && like(predicate, verb)
                && self.local.iter().any(|atom| {
                    atom.head == predicate.doc_tok_idx
                        && roles.contains(&atom.deprel.as_str())
                        && like(atom, term)
                })
        })
    }

    fn peers(&self, role: &str) -> impl Iterator<Item = &Atom> {
        self.local.iter().filter(move |atom| {
            self.noun.head.is_some()
                && atom.doc_tok_idx != self.noun.doc_tok_idx
                && atom.head == self.noun.head
                && atom.deprel == role
        })
    }

    fn peer(&self, words: &[&str], role: &str, particles: &[&str]) -> bool {
        self.peers(role)
            .any(|atom| like(atom, words) && self.case_of(atom, particles))
    }

    fn reading(&self) -> Option<&'static str> {
        match self.noun.surface.as_str() {
            "ソフト" => self.soft(),
            "アルバム" => self.album(),
            "ドラマ" => self.drama(),
            "ポスト" => self.post(),
            "バッテリー" => self.battery(),
            "カウンター" => self.counter(),
            "ケーブル" => self.cable(),
            _ => None,
        }
    }

    fn soft(&self) -> Option<&'static str> {
        let install = self.predicate("obj", &["入れる", "インストールする", "インストール"])
            && self.case(&["を"])
            && self.peer(&["パソコン", "コンピューター", "端末"], "obl", &["に"]);
        let software = self.modifier(&["ゲーム", "業務用"])
            || install
            || self.predicate("obj", &["起動する", "起動"]);
        let game = self.noun.deprel == "nmod"
            && self
                .head()
                .is_some_and(|head| like(head, &["試合", "大会"]));
        let play = self.predicate("obj", &["する", "プレーする", "プレー"])
            && self.peer(
                &["公園", "校庭", "球場", "グラウンド", "運動場"],
                "obl",
                &["で"],
            );
        select(&[
            (software, "軟體"),
            (
                self.predicate("obj", &["食べる", "舐める"]) && self.case(&["を"]),
                "霜淇淋",
            ),
            (game || play, "壘球"),
        ])
    }

    fn album(&self) -> Option<&'static str> {
        let photo = self.modifier(&["写真", "卒業"])
            || (self.case(&["に"])
                && self.predicate("obl", &["入れる", "貼る", "貼り付ける", "載せる"])
                && self.peer(&["写真"], "obj", &["を"]));
        let music = self.modifier(&["歌手", "アーティスト", "バンド", "音楽"])
            || self.predicate("obj", &["聴く", "試聴する", "試聴"]);
        select(&[(photo, "相簿"), (music, "音樂專輯")])
    }

    fn drama(&self) -> Option<&'static str> {
        let writing = &["書く", "書き足す", "書き直す"];
        let script = (self.predicate("obj", writing) && self.case(&["を"]))
            || (self.predicate("obl", writing) && self.case(&["に"]));
        let events = &["再会", "出会い", "試合", "事件", "逆転", "出来事", "結末"];
        let event = self.case(&["に"])
            && self.predicate("obl", &["なる"])
            && (self.peer(events, "nsubj", &["は", "が"])
                || self.relative_argument(&["見守る", "見届ける"], events, &["nsubj"]));
        let stage = self.modifier(&["舞台"])
            || self.predicate("obj", &["上演する", "上演"])
            || self.relative(&["上演する", "上演"])
            || self.relative_argument(&["する"], &["上演"], &["compound", "obl"]);
        let television = self.modifier(&["テレビ"])
            || self.peer(&["テレビ"], "obl", &["で"])
            || self.predicate("obj", &["放送する", "放送"]);
        select(&[
            (script, "劇本"),
            (event, "戲劇性事件"),
            (stage && !script, "戲劇"),
            (television, "電視劇"),
        ])
    }

    fn post(&self) -> Option<&'static str> {
        let mail = self.predicate("obl", &["入れる", "投函", "投函する"])
            && self.case(&["に", "へ"])
            && self.peer(MAIL_ITEMS, "obj", &["を"]);
        let vacancy =
            self.predicate("nsubj", &["空く", "空いている"]) && self.modifier(POSITION_TITLES);
        let job = self.modifier(&["役職"])
            || vacancy
            || (self.case(&["に"]) && self.predicate("obl", &["就く"]));
        let goal = self.modifier(&["ゴール", "ゴールバー"])
            && self.predicate("obl", &["当たる", "当てる", "かすめる"]);
        select(&[(mail, "郵筒"), (job, "職位"), (goal, "球門柱")])
    }

    fn battery(&self) -> Option<&'static str> {
        let unit = self.modifier(&["投手", "捕手", "ピッチャー", "キャッチャー", "野球"]);
        let duration = self.predicate("nsubj", &["使える", "持つ"])
            && self.peers("obl").any(|atom| self.case_of(atom, &["から"]))
            && self.peers("obl").any(|atom| self.case_of(atom, &["まで"]));
        let electricity = self.modifier(&["充電", "予備", "車", "携帯", "スマホ"])
            || self.predicate("obj", &["充電", "充電する", "買う", "放電する", "放電"])
            || duration;
        select(&[(unit, "投捕搭檔"), (electricity, "電池")])
    }

    fn counter(&self) -> Option<&'static str> {
        let desk = self.modifier(&["窓口", "受付", "レジ"])
            || (self.case(&["で"])
                && (self.predicate("obl", &["払う", "支払う"])
                    || (self.predicate("obl", &["買う"])
                        && self.peer(&["切符", "券", "チケット"], "obj", &["を"]))));
        let device = self.relative(&["数える", "計測する", "カウントする"])
            || self.modifier(&["人数", "回数", "計数"]);
        let response = self.predicate("obj", &["仕掛ける", "放つ", "返す"])
            && self.peer(&["攻撃"], "obl", &["に"]);
        select(&[(desk, "櫃檯"), (device, "計數器"), (response, "反擊")])
    }

    fn cable(&self) -> Option<&'static str> {
        let transport = self.predicate("obl", &["乗る", "乗り込む"])
            && self.case(&["に"])
            && self.modifier(&["山", "山頂", "索道"]);
        let structural = self.modifier(&["鋼", "鋼製", "ワイヤー"])
            || self.relative_argument(&["支える"], &["橋", "橋梁"], &["obj"]);
        let wire = self.modifier(&["電源", "ＵＳＢ", "USB", "充電", "通信"])
            || self.relative(&["つなぐ", "繋ぐ", "接続する", "接続"]);
        let placed = self.predicate("obj", &["置く"]) && self.peer(&["床", "机"], "obl", &["に"]);
        select(&[
            (transport, "纜車"),
            (structural, "纜索"),
            (wire || (placed && !structural), "纜線"),
        ])
    }
}

fn select(choices: &[(bool, &'static str)]) -> Option<&'static str> {
    let mut selected = choices
        .iter()
        .filter_map(|&(matched, gloss)| matched.then_some(gloss));
    let choice = selected.next();
    if selected.next().is_some() {
        None
    } else {
        choice
    }
}

#[cfg(test)]
mod tests {
    use crate::{GlossaryEntry, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;
    use serde_json::Value;
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn eye_with_a_side_uses_a_taiwanese_compound() {
        let output = analyze_and_translate(
            "右の目が痛いです。",
            &TranslateOptions::new(TargetVariant::ZhHant),
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(output.target_text, "右眼痛。");
    }

    #[test]
    fn caller_length_stays_attached_to_the_cable_under_other_glossary_terms() {
        let term = |source: &str, target: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..GlossaryEntry::default()
        };
        let mut glossary = TranslationGlossary::new();
        glossary.objects.push(term("ケーブル", "指定線材"));
        glossary.places.push(term("床", "指定地板"));
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for (replacement, target_end) in [("加長", 3), ("加長的", 4)] {
            glossary.domain_terms = vec![term("長い", replacement)];
            let placed = analyze_and_translate(
                "長いケーブルを床に置きました。",
                &options,
                &glossary,
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(placed.target_text, "把加長的指定線材放在指定地板上了。");
            let hits: Vec<_> = placed
                .glossary_hits
                .iter()
                .map(|hit| {
                    (
                        hit.kind,
                        hit.source_span.start_char,
                        hit.source_span.end_char,
                        hit.target_span.start_char,
                        hit.target_span.end_char,
                    )
                })
                .collect();
            assert_eq!(
                hits,
                [
                    (GlossaryKind::DomainTerm, 0, 2, 1, target_end),
                    (GlossaryKind::Object, 2, 6, 4, 8),
                    (GlossaryKind::Place, 7, 8, 10, 14),
                ]
            );
        }

        glossary.objects.clear();
        glossary.places.clear();
        glossary.domain_terms = vec![term("長い", "加長")];
        let quoted = analyze_and_translate(
            "「長いケーブルを床に置きました。」",
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(quoted.target_text, "「給地板加長放置了纜線。」");
    }

    #[test]
    fn locked_cable_and_floor_keep_the_placement_roles() {
        let term = |source: &str, target: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..GlossaryEntry::default()
        };
        let mut glossary = TranslationGlossary::new();
        glossary.objects.push(term("ケーブル", "指定線材"));
        glossary.places.push(term("床", "指定地板"));
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let translate = |source| {
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap()
        };

        let placed = translate("長いケーブルを床に置きました。");
        assert_eq!(placed.target_text, "把長的指定線材放在指定地板上了。");
        let span = |start_char, end_char| Span {
            start_char,
            end_char,
        };
        let [object, place] = placed.glossary_hits.as_slice() else {
            panic!("expected the cable and floor glossary hits");
        };
        assert_eq!(object.kind, GlossaryKind::Object);
        assert_eq!(object.source_span, span(2, 6));
        assert_eq!(object.target_span, span(3, 7));
        assert_eq!(place.kind, GlossaryKind::Place);
        assert_eq!(place.source_span, span(7, 8));
        assert_eq!(place.target_span, span(9, 13));

        let riding = translate("山のケーブルに乗って展望台へ行きました。");
        assert_eq!(riding.target_text, "搭乘到山的指定線材，往展望臺去了。");
        let [hit] = riding.glossary_hits.as_slice() else {
            panic!("expected the caller glossary hit for ケーブル");
        };
        assert_eq!(hit.source_span, span(2, 6));
        assert_eq!(hit.target_span, span(5, 9));
    }

    #[test]
    fn named_composer_subject_is_not_an_ordinary_list() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let translate = |source: &str| {
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                .unwrap()
                .target_text
        };
        let person = translate("リストという作曲家が交響曲を書いた。");
        assert!(
            person.contains("作曲家李斯特") && person.contains("交響曲"),
            "{person}"
        );
        assert!(
            !person.contains("という") && !person.contains("リスト"),
            "{person}"
        );
        let list = translate("作曲家のリストを見た。");
        assert!(list.contains("清單") && !list.contains("李斯特"), "{list}");
        let main_action = translate("作曲家のリストはピアノの曲を書いた。");
        assert!(
            main_action.contains("作曲家李斯特") && main_action.contains("鋼琴"),
            "{main_action}"
        );
        let relative = translate("作曲家のリストは海外で曲を書いた人だけを含む。");
        assert!(
            relative.contains("清單") && !relative.contains("李斯特"),
            "{relative}"
        );
    }

    #[test]
    fn named_person_titles_bind_only_a_proper_name_and_preserve_the_clause() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let translate = |source: &str| {
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                .unwrap()
                .target_text
        };

        let positives = [
            ("田中という男は本を読む。", "一個叫田中的男人"),
            ("杉山という先生は新聞を読む。", "一個叫杉山的老師"),
            ("佐藤という女性は本を読む。", "一個叫佐藤的女性"),
            ("佐藤という男性は本を読む。", "一個叫佐藤的男性"),
            ("佐藤という作曲家が交響曲を書いた。", "一個叫佐藤的作曲家"),
            ("佐藤という医師が診察を始めた。", "一個叫佐藤的醫師"),
            ("小林という店員を呼んだ。", "一個叫小林的店員"),
            ("田中という作家は本を書く。", "一個叫田中的作家"),
            ("田中という人物が来た。", "一個叫田中的人物"),
            ("田中という学生は本を読む。", "一個叫田中的學生"),
            ("私は田中という先生に会った。", "一個叫田中的老師"),
            ("私は田中という先生を呼んだ。", "一個叫田中的老師"),
            ("私は田中という先生が好きだ。", "一個叫田中的老師"),
            (
                "田中という先生は、用事がなければ電話をかけてこない。",
                "一個叫田中的老師",
            ),
            ("𠮷田という先生は本を読む。", "一個叫𠮷田的老師"),
        ];
        for (source, phrase) in positives {
            let target = translate(source);
            assert!(target.contains(phrase), "{source}: {target}");
            assert!(!target.contains("という"), "{source}: {target}");
            if source.contains("電話") {
                assert!(
                    target.contains("電話") && target.contains("不"),
                    "{source}: {target}"
                );
            }
        }

        let two_people = translate("田中という先生と杉山という先生が話した。");
        let tanaka = two_people.find("一個叫田中的老師").unwrap();
        let sugiyama = two_people.find("一個叫杉山的老師").unwrap();
        assert!(tanaka < sugiyama, "{two_people}");
        assert!(!two_people.contains("という"), "{two_people}");

        let called_student = translate("小林という先生が山田という学生を呼んだ。");
        let teacher = called_student.find("一個叫小林的老師").unwrap();
        let student = called_student.find("一個叫山田的學生").unwrap();
        assert!(
            teacher < student && called_student.contains("叫了"),
            "{called_student}"
        );
        assert!(!called_student.contains("という"), "{called_student}");

        let delivered = translate("田中という人は鈴木という人に本を渡した。");
        let sender = delivered.find("一個叫田中的人").unwrap();
        let receiver = delivered.find("一個叫鈴木的人").unwrap();
        assert!(sender < receiver && delivered.contains("給"), "{delivered}");
        assert!(!delivered.contains("という"), "{delivered}");

        for source in [
            "彼という男がいる。",
            "田中という話を聞いた。",
            "山ということを説明した。",
            "彼は来るという話を聞いた。",
            "田中は、先生が電話すると言った。",
            "「田中という男が来た。」と先生が言った。",
            "誰かが「杉山という先生」と書いた。",
            "田中という先生の書いた本を読んだ。",
            "田中という国家が存続した。",
            "田中という手が助けた。",
            "杉山という会社が存続した。",
            "杉山という組織が活動した。",
            "患者という先生が集まった。",
            "研究者という男が来た。",
            "山という人物が集まった。",
            "日本という男が来た。",
            "会社という男が来た。",
            "山田さんという人が来た。",
            "田中氏という人が来た。",
        ] {
            let target = translate(source);
            assert!(
                !target.contains("一個叫")
                    && !target.contains("叫さん")
                    && !target.contains("叫氏"),
                "{source}: {target}"
            );
        }

        let modifier = translate("鈴木という先生の説明を聞いた。");
        assert!(!modifier.contains("一個叫"), "{modifier}");
        assert!(
            modifier.contains("老師") && modifier.contains("說明"),
            "{modifier}"
        );

        let dictionary_name = translate("森という研究者が結果を発表した。");
        assert!(
            dictionary_name.contains("一個叫森的研究者"),
            "{dictionary_name}"
        );
        assert!(
            dictionary_name.contains("結果") && dictionary_name.contains("發表"),
            "{dictionary_name}"
        );

        let mut actor_name = TranslationGlossary::new();
        actor_name.actors.push(GlossaryEntry {
            canonical: "森".to_owned(),
            surfaces: vec!["森".to_owned()],
            targets: std::collections::BTreeMap::from([(TargetVariant::ZhHant, "森".to_owned())]),
            ..GlossaryEntry::default()
        });
        let actor_named = analyze_and_translate(
            "森という研究者が結果を発表した。",
            &options,
            &actor_name,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            actor_named.target_text.contains("一個叫森的研究者"),
            "{} {:?}",
            actor_named.target_text,
            actor_named.glossary_hits
        );
        assert_eq!(actor_named.glossary_hits.len(), 1);

        let list_target = translate("リストという作曲家が交響曲を書いた。");
        assert!(list_target.contains("作曲家李斯特"), "{list_target}");
        assert!(!list_target.contains("という"), "{list_target}");

        let mut named = TranslationGlossary::new();
        named.domain_terms.push(GlossaryEntry {
            canonical: "田中".to_owned(),
            surfaces: vec!["田中".to_owned()],
            targets: std::collections::BTreeMap::from([(TargetVariant::ZhHant, "張三".to_owned())]),
            ..GlossaryEntry::default()
        });
        let locked = analyze_and_translate(
            "田中という先生は本を読む。",
            &options,
            &named,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(
            locked.target_text.contains("一個叫張三的老師"),
            "{}",
            locked.target_text
        );
        assert_eq!(
            locked.glossary_hits[0].source_span,
            Span {
                start_char: 0,
                end_char: 2
            }
        );
        let target_start = locked.target_text.find("張三").unwrap();
        let target_start_char = locked.target_text[..target_start].chars().count();
        assert_eq!(
            locked.glossary_hits[0].target_span,
            Span {
                start_char: target_start_char,
                end_char: target_start_char + "張三".chars().count()
            }
        );

        let mut compound_name = TranslationGlossary::new();
        compound_name.domain_terms.push(GlossaryEntry {
            canonical: "杉山".to_owned(),
            surfaces: vec!["杉山".to_owned()],
            targets: std::collections::BTreeMap::from([(TargetVariant::ZhHant, "李四".to_owned())]),
            ..GlossaryEntry::default()
        });
        let locked_compound = analyze_and_translate(
            "杉山という先生は新聞を読む。",
            &options,
            &compound_name,
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert_eq!(locked_compound.target_text.matches("李四").count(), 1);
        assert_eq!(
            locked_compound.glossary_hits[0].source_span,
            Span {
                start_char: 0,
                end_char: 2
            }
        );
        let target_start = locked_compound.target_text.find("李四").unwrap();
        let target_start_char = locked_compound.target_text[..target_start].chars().count();
        assert_eq!(
            locked_compound.glossary_hits[0].target_span,
            Span {
                start_char: target_start_char,
                end_char: target_start_char + "李四".chars().count()
            }
        );
    }

    #[test]
    fn occupational_titles_bind_actor_terms_across_roles_and_keep_hits() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let person = |canonical: &str, surface: &str, target: &str| GlossaryEntry {
            canonical: canonical.to_owned(),
            surfaces: vec![surface.to_owned()],
            targets: std::collections::BTreeMap::from([(TargetVariant::ZhHant, target.to_owned())]),
            ..GlossaryEntry::default()
        };
        let mut actors = TranslationGlossary::new();
        actors
            .actors
            .push(person("kirihara_person", "桐原", "基里原"));
        actors
            .actors
            .push(person("nonomura_person", "野々村", "野野村"));
        actors.actors.push(person("saeki_person", "佐伯", "佐伯"));
        let translate = |source: &str, glossary: &TranslationGlossary| {
            analyze_and_translate(source, &options, glossary, None, Backend::Onnx).unwrap()
        };

        for (source, required, preserved) in [
            (
                "桐原という係員が受付を開けた。",
                "一個叫基里原的工作人員",
                "受付",
            ),
            (
                "桐原という係員に鍵を渡した。",
                "一個叫基里原的工作人員",
                "鑰匙",
            ),
            (
                "桐原という係員は鍵を渡さなかった。",
                "一個叫基里原的工作人員",
                "沒有",
            ),
        ] {
            let output = translate(source, &actors);
            assert!(
                output.target_text.contains(required),
                "{source}: {}",
                output.target_text
            );
            assert!(
                output.target_text.contains(preserved),
                "{source}: {}",
                output.target_text
            );
            assert!(
                !output.target_text.contains("という"),
                "{source}: {}",
                output.target_text
            );
        }

        let lecturer_modifier = translate("野々村という講師の説明を聞いた。", &actors);
        assert!(
            !lecturer_modifier.target_text.contains("一個叫"),
            "{}",
            lecturer_modifier.target_text
        );
        assert!(
            lecturer_modifier.target_text.contains("講師")
                && lecturer_modifier.target_text.contains("說明"),
            "{}",
            lecturer_modifier.target_text
        );

        let handed_off = translate(
            "野々村という講師は、佐伯という学生に課題を渡した。",
            &actors,
        );
        let teacher = handed_off.target_text.find("一個叫野野村的講師").unwrap();
        let student = handed_off.target_text.find("一個叫佐伯的學生").unwrap();
        assert!(teacher < student, "{}", handed_off.target_text);
        assert!(
            handed_off.target_text.contains("遞給"),
            "{}",
            handed_off.target_text
        );
        assert!(
            !handed_off.target_text.contains("という"),
            "{}",
            handed_off.target_text
        );

        let asked = translate("佐伯という学生は野々村という講師に質問した。", &actors);
        let student = asked.target_text.find("一個叫佐伯的學生").unwrap();
        let teacher = asked.target_text.find("一個叫野野村的講師").unwrap();
        assert!(student < teacher, "{}", asked.target_text);
        assert!(asked.target_text.contains("提問"), "{}", asked.target_text);
        assert!(
            !asked.target_text.contains("という"),
            "{}",
            asked.target_text
        );

        let negated = translate("野々村という講師は来ない。", &actors);
        assert!(
            negated.target_text.contains("一個叫野野村的講師"),
            "{}",
            negated.target_text
        );
        assert!(
            negated.target_text.contains("不來"),
            "{}",
            negated.target_text
        );
        assert!(
            !negated.target_text.contains("という"),
            "{}",
            negated.target_text
        );

        let mut domain_name = TranslationGlossary::new();
        domain_name
            .domain_terms
            .push(person("sugiyama_name", "杉山", "李四"));
        let locked = translate("杉山という先生は新聞を読む。", &domain_name);
        assert!(
            !locked.target_text.contains("一個叫"),
            "{}",
            locked.target_text
        );
        assert_eq!(locked.target_text.matches("李四").count(), 1);
        assert_eq!(locked.glossary_hits.len(), 1);
        assert_eq!(
            locked.glossary_hits[0].source_span,
            Span {
                start_char: 0,
                end_char: 2
            }
        );
        let target_start = locked.target_text.find("李四").unwrap();
        let target_start_char = locked.target_text[..target_start].chars().count();
        assert_eq!(
            locked.glossary_hits[0].target_span,
            Span {
                start_char: target_start_char,
                end_char: target_start_char + "李四".chars().count()
            }
        );

        let mut actor_name = TranslationGlossary::new();
        actor_name
            .actors
            .push(person("sugiyama_person", "杉山", "李四"));
        let named = translate("杉山という先生は新聞を読む。", &actor_name);
        assert!(
            named.target_text.contains("一個叫李四的老師"),
            "{}",
            named.target_text
        );
        assert_eq!(named.glossary_hits.len(), 1);
        assert_eq!(
            named.glossary_hits[0].source_span,
            Span {
                start_char: 0,
                end_char: 2
            }
        );
        let target_start = named.target_text.find("李四").unwrap();
        let target_start_char = named.target_text[..target_start].chars().count();
        assert_eq!(
            named.glossary_hits[0].target_span,
            Span {
                start_char: target_start_char,
                end_char: target_start_char + "李四".chars().count()
            }
        );
    }

    #[test]
    fn repeated_kanji_names_bind_as_complete_names_only() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let empty = TranslationGlossary::new();
        let translate = |source: &str, glossary: &TranslationGlossary| {
            analyze_and_translate(source, &options, glossary, None, Backend::Onnx).unwrap()
        };

        for (source, name, title, action) in [
            (
                "野々村という講師は来ない。",
                ["一個叫野野村的講師", "一個叫野々村的講師"],
                "講師",
                "不來",
            ),
            (
                "佐々木という先生は本を読む。",
                ["一個叫佐佐木的老師", "一個叫佐々木的老師"],
                "老師",
                "讀",
            ),
        ] {
            let output = translate(source, &empty);
            assert!(
                name.iter()
                    .any(|phrase| output.target_text.contains(phrase)),
                "{source}: {}",
                output.target_text
            );
            assert!(
                output.target_text.contains(title),
                "{source}: {}",
                output.target_text
            );
            assert!(
                output.target_text.contains(action),
                "{source}: {}",
                output.target_text
            );
            assert!(
                !output.target_text.contains("という"),
                "{source}: {}",
                output.target_text
            );
        }

        let two_people = translate("野々村という講師と佐々木という先生は来ない。", &empty);
        let lecturer = ["野野村的講師", "野々村的講師"]
            .iter()
            .find_map(|phrase| two_people.target_text.find(phrase))
            .unwrap();
        let teacher = ["佐佐木的老師", "佐々木的老師"]
            .iter()
            .find_map(|phrase| two_people.target_text.find(phrase))
            .unwrap();
        assert!(lecturer < teacher, "{}", two_people.target_text);
        assert!(
            two_people.target_text.contains("不來"),
            "{}",
            two_people.target_text
        );
        assert!(
            !two_people.target_text.contains("という"),
            "{}",
            two_people.target_text
        );

        let mut actors = TranslationGlossary::new();
        for (canonical, surface, target) in [
            ("nonomura", "野々村", "野野村"),
            ("sasaki", "佐々木", "佐佐木"),
        ] {
            actors.actors.push(GlossaryEntry {
                canonical: canonical.to_owned(),
                surfaces: vec![surface.to_owned()],
                targets: std::collections::BTreeMap::from([(
                    TargetVariant::ZhHant,
                    target.to_owned(),
                )]),
                ..GlossaryEntry::default()
            });
        }
        let locked = translate("野々村という講師と佐々木という先生は来ない。", &actors);
        assert!(
            locked.target_text.contains("一個叫野野村的講師")
                && locked.target_text.contains("一個叫佐佐木的老師"),
            "{}",
            locked.target_text
        );
        assert_eq!(locked.glossary_hits.len(), 2);
        assert!(
            !locked.target_text.contains("という"),
            "{}",
            locked.target_text
        );

        for source in [
            "時々という言葉を説明した。",
            "山々という人物が来ない。",
            "時々という先生が来ない。",
        ] {
            let output = translate(source, &empty);
            assert!(
                !output.target_text.contains("一個叫"),
                "{source}: {}",
                output.target_text
            );
        }

        let adverb = translate("時々、野々村という講師は来ない。", &actors);
        assert!(
            adverb.target_text.contains("一個叫野野村的講師"),
            "{}",
            adverb.target_text
        );
        assert!(
            adverb.target_text.contains("不來"),
            "{}",
            adverb.target_text
        );
        assert!(
            !adverb.target_text.contains("という"),
            "{}",
            adverb.target_text
        );
    }

    #[test]
    fn failure_subject_names_equipment_not_bathing() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let translate = |source: &str, glossary: &TranslationGlossary| {
            analyze_and_translate(source, &options, glossary, None, Backend::Onnx)
                .unwrap()
                .target_text
        };
        let failed = translate("会場の浴室のシャワーが壊れた。", &glossary);
        assert!(
            failed.contains("淋浴設備") && failed.contains("故障"),
            "{failed}"
        );
        let bathing = translate("浴室でシャワーを浴びた。", &glossary);
        assert!(
            !bathing.contains("淋浴設備") && bathing.contains("沖了澡"),
            "{bathing}"
        );
        let quoted = translate("「浴室のシャワーが壊れた。」", &glossary);
        assert!(!quoted.contains("淋浴設備"), "{quoted}");
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "シャワー".into(),
            surfaces: vec!["シャワー".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定裝置".into())]),
            ..GlossaryEntry::default()
        });
        let protected = translate("浴室のシャワーが壊れた。", &locked);
        assert!(
            protected.contains("指定裝置") && !protected.contains("淋浴設備"),
            "{protected}"
        );
    }

    #[test]
    fn trip_lodging_bathroom_keeps_failure_and_bathing_distinct() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let translate = |source: &str, terms: &TranslationGlossary| {
            analyze_and_translate(source, &options, terms, None, Backend::Onnx)
                .unwrap()
                .target_text
        };
        assert_eq!(
            translate("先週、出張先の旅館の浴室でシャワーを浴びた。", &glossary),
            "上週，在出差地點的旅館浴室沖了澡。"
        );
        assert_eq!(
            translate(
                "先週、出張先のホテルの浴室にあるシャワーが故障した。",
                &glossary
            ),
            "上週，出差地點的飯店浴室裡的淋浴設備故障了。"
        );
        let quoted = translate("「出張先のホテルの浴室でシャワーを浴びた。」", &glossary);
        assert!(
            quoted.contains("出張先") && !quoted.contains("出差地點"),
            "{quoted}"
        );
        let mut locked = TranslationGlossary::new();
        locked.domain_terms.push(GlossaryEntry {
            canonical: "ホテル".into(),
            surfaces: vec!["ホテル".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "指定飯店".into())]),
            ..GlossaryEntry::default()
        });
        let protected = translate("先週、出張先のホテルの浴室でシャワーを浴びた。", &locked);
        assert!(
            protected.contains("指定飯店") && !protected.contains("出差地點"),
            "{protected}"
        );
    }

    #[test]
    fn after_work_does_not_cross_another_predicate_or_an_old_quote() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let translate = |source: &str| {
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                .unwrap()
                .target_text
        };
        let later = translate("「今日は雨です。」\n\n仕事のあとでジムで運動した。");
        assert!(later.contains("工作後"), "{later}");
        let separate = translate("仕事のあとで本を読んでジムで運動した。");
        assert!(!separate.contains("工作後"), "{separate}");
    }

    #[test]
    fn open_mult_paragraph_quote_and_locked_action_block_new_bindings() {
        let mut glossary = TranslationGlossary::new();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: "雑誌を読んで".into(),
            surfaces: vec!["雑誌を読んで".into()],
            targets: BTreeMap::from([(TargetVariant::ZhHant, "讀完雜誌後".into())]),
            ..GlossaryEntry::default()
        });
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            let locked = analyze_and_translate(
                "仕事のあとで雑誌を読んでジムで運動した。",
                &options,
                &glossary,
                None,
                Backend::Onnx,
            )
            .unwrap()
            .target_text;
            assert!(
                locked.contains("讀完雜誌後") && !locked.contains("工作後"),
                "{locked}"
            );
            let quoted = analyze_and_translate(
                "彼は話した。「\n\n今日は浴室でシャワーを浴びた。\n\nそれだけだ。」",
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap()
            .target_text;
            assert!(
                quoted.contains("淋浴") && !quoted.contains("沖了澡"),
                "{quoted}"
            );
            for (open, close) in [('“', '”'), ('"', '"')] {
                let source = format!("彼は{open}今日は浴室でシャワーを浴びた。{close}と言った。");
                let text = analyze_and_translate(
                    &source,
                    &options,
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap()
                .target_text;
                assert!(text.contains("淋浴") && !text.contains("沖了澡"), "{text}");
            }
        }
    }

    #[test]
    fn document_topic_is_limited_to_the_list_frame() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let glossary = TranslationGlossary::new();
        let translate = |source: &str| {
            analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                .unwrap()
                .target_text
        };
        let list = translate("資料では、名前をリストにまとめた。");
        assert!(list.starts_with("資料中，"), "{list}");
        let other = translate("資料では、名前を確認した。");
        assert!(!other.starts_with("資料中，"), "{other}");
    }

    fn adopted_bank() -> Value {
        serde_json::from_str(include_str!(
            "../../tests/data/ja_zh/common_noun_sense_dev_v1.json"
        ))
        .unwrap()
    }

    #[test]
    fn adopted_mailing_terms_keep_the_address_and_item_roles() {
        let data: Value = serde_json::from_str(include_str!(
            "../../tests/data/ja_zh/mailbox_location_glossary_dev_v1.json"
        ))
        .unwrap();
        assert_eq!(data["review_status"], "independently_adopted");
        let span = |value: &Value| {
            let [start_char, end_char] = serde_json::from_value(value.clone()).unwrap();
            Span {
                start_char,
                end_char,
            }
        };
        for row in data["items"].as_array().unwrap() {
            assert_eq!(row["visibility"], "development-visible");
            assert_eq!(row["heldout"], false);
            let glossary = serde_json::from_value(row["glossary"].clone()).unwrap();
            let expected_hits = row["expected_glossary_matches"].as_array().unwrap();
            for source_hint in [None, Some(TargetVariant::Ja)] {
                let mut options = TranslateOptions::new(TargetVariant::ZhHant);
                options.source_hint = source_hint;
                let result = analyze_and_translate(
                    row["jp"].as_str().unwrap(),
                    &options,
                    &glossary,
                    None,
                    Backend::Onnx,
                )
                .unwrap();
                assert_eq!(result.target_text, row["zh_hant"].as_str().unwrap());
                assert_eq!(result.glossary_hits.len(), expected_hits.len());
                for expected in expected_hits {
                    let hit = result
                        .glossary_hits
                        .iter()
                        .find(|hit| expected["canonical"] == hit.canonical.as_str())
                        .unwrap();
                    let kind = match expected["role"].as_str().unwrap() {
                        "Object" => GlossaryKind::Object,
                        "Place" => GlossaryKind::Place,
                        role => panic!("Unexpected mailbox glossary role: {role}"),
                    };
                    assert_eq!(hit.kind, kind);
                    assert_eq!(hit.source_span, span(&expected["source_span_codepoints"]));
                    assert_eq!(hit.target_span, span(&expected["target_span_codepoints"]));
                }
            }
        }
    }

    fn run(bank: &Value, id: &str) -> crate::TranslatedDocument {
        let item = bank["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == id)
            .unwrap();
        assert_eq!(item["visibility"], "development-visible");
        assert_eq!(item["heldout"], false);
        let glossary: TranslationGlossary = serde_json::from_value(
            item.pointer("/fixture/glossary")
                .unwrap_or(&bank["fixture"]["glossary"])
                .clone(),
        )
        .unwrap();
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        analyze_and_translate(
            item["jp"].as_str().unwrap(),
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .unwrap()
    }

    #[test]
    fn adopted_noun_senses_are_selected_by_their_own_clause() {
        let bank = adopted_bank();
        for (id, wanted, unwanted) in [
            ("N03", "霜淇淋", "軟體"),
            ("N06", "壘球", "軟體"),
            ("N08", "音樂專輯", "相簿"),
            ("N10", "相簿", "音樂專輯"),
            ("N13", "劇本", "電視劇"),
            ("N14", "戲劇性事件", "連續劇"),
            ("N16", "劇本", "電視劇"),
            ("N19", "球門柱", "郵筒"),
            ("N24", "投捕搭檔", "電池"),
            ("N26", "電池", "投捕搭檔"),
            ("N29", "反擊", "櫃檯"),
            ("N31", "櫃檯", "計數器"),
            ("N34", "纜索", "纜車"),
            ("N39", "電池", "投捕搭檔"),
        ] {
            let result = run(&bank, id);
            assert!(
                result.target_text.contains(wanted),
                "{id}: {}",
                result.target_text
            );
            assert!(
                !result.target_text.contains(unwanted),
                "{id}: {}",
                result.target_text
            );
        }
        let cable = run(&bank, "N37").target_text;
        assert!(
            cable
                .find("纜線")
                .zip(cable.find("纜車"))
                .is_some_and(|(wire, car)| wire < car)
        );
        assert!(run(&bank, "N24").target_text.contains("非常有默契"));
        let placement = run(&bank, "N33").target_text;
        assert_eq!(placement, "把長纜線放在地板上了。");
        for id in ["N13", "N16"] {
            let text = run(&bank, id).target_text;
            assert!(text.contains("劇本裡補寫了舞台指示和台詞"), "{id}: {text}");
        }
        let festival = run(&bank, "N13").target_text;
        assert_eq!(festival, "要在文化祭上演的劇本裡補寫了舞台指示和台詞。");
        assert!(
            run(&bank, "N16")
                .target_text
                .ends_with("晚上看了電視新聞。")
        );
    }

    #[test]
    fn stage_directions_are_written_material_in_a_script() {
        let glossary = TranslationGlossary::new();
        for (source, expected) in [
            (
                "ドラマに舞台の指示を書き足しました。",
                "劇本裡補寫了舞台指示。",
            ),
            (
                "ドラマに照明の指示とせりふを書き足しました。",
                "劇本裡補寫了照明的指示和台詞。",
            ),
            ("劇場で舞台の指示を聞きました。", "在劇場聽了舞臺的指示。"),
        ] {
            let result = analyze_and_translate(
                source,
                &TranslateOptions::new(TargetVariant::ZhHant),
                &glossary,
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(result.target_text, expected, "{source}");
        }
    }

    #[test]
    fn adopted_weak_context_and_protected_spans_are_preserved() {
        let bank = adopted_bank();
        for (id, term) in [
            ("N05", "ソフト"),
            ("N09", "アルバム"),
            ("N15", "ドラマ"),
            ("N20", "ポスト"),
            ("N25", "バッテリー"),
            ("N30", "カウンター"),
            ("N36", "ケーブル"),
            ("N38", "アルバム"),
        ] {
            assert!(run(&bank, id).target_text.contains(term), "{id}");
        }
        let code = run(&bank, "N32").target_text;
        let guarded = format!("{0}カウンター.reset(){0}", char::from(96));
        assert!(code.contains("計數器") && code.contains(&guarded));
        let definition = run(&bank, "N22").target_text;
        assert!(definition.contains("『ポスト』") && definition.contains("職位"));

        let locked = run(&bank, "N40");
        assert!(locked.target_text.contains("戲劇作品"));
        let [hit] = locked.glossary_hits.as_slice() else {
            panic!("expected one caller glossary hit");
        };
        assert_eq!(hit.canonical, "ドラマ");
        assert_eq!(
            hit.source_span,
            Span {
                start_char: 0,
                end_char: 3
            }
        );
    }

    #[test]
    fn adopted_context_preserves_the_main_action_and_its_arguments() {
        let bank = adopted_bank();
        for (id, expected) in [
            ("N11", "那部電視劇下個月起會在電視上播出。"),
            ("N12", "看了在學校演出的戲劇。"),
            ("N14", "那場重逢成了全鎮居民關注的戲劇性事件。"),
            ("N18", "店長的職位目前空缺。"),
            ("N19", "足球比賽中，球撞到了球門柱。"),
            ("N23", "這顆電池從早上到傍晚都能使用。"),
            ("N24", "棒球隊的投捕搭檔，非常有默契。"),
            ("N28", "入口有計算人數的計數器。"),
            ("N29", "足球比賽中，因應對方的攻擊發動了反擊。"),
            ("N35", "搭乘山上的纜車去了觀景台。"),
            ("N40", "喜歡戲劇作品。"),
        ] {
            assert_eq!(run(&bank, id).target_text, expected, "{id}");
        }
        let battery = run(&bank, "N23");
        let clauses: Vec<_> = battery
            .clause_alignments
            .iter()
            .map(|alignment| {
                battery
                    .target_text
                    .chars()
                    .skip(alignment.target_span.start_char)
                    .take(alignment.target_span.end_char - alignment.target_span.start_char)
                    .collect::<String>()
            })
            .collect();
        assert_eq!(clauses, ["這顆電池", "從早上到傍晚都能使用。"]);
        let paired = run(&bank, "N37").target_text;
        assert!(paired.contains("連接電話機和牆壁的纜線"), "{paired}");
        assert!(paired.ends_with("下週搭乘山上的纜車。"), "{paired}");
    }

    #[test]
    fn adopted_sentence_frames_keep_settings_and_protected_content() {
        let bank = adopted_bank();
        for (id, expected) in [
            ("N01", "在電腦上安裝了新軟體。"),
            ("N02", "弟弟買了新遊戲軟體。"),
            ("N03", "炎熱的日子裡，在車站前吃了霜淇淋。"),
            ("N04", "午休時，大家一起打了壘球比賽。"),
            ("N06", "在公園打了壘球。回程路上買了冰。"),
            ("N07", "把旅行的照片放進了相簿。"),
            ("N08", "買了喜歡的歌手的音樂專輯。"),
            ("N10", "把照片放進了相簿。也聽了新曲。"),
            ("N17", "把信投進了車站前的郵筒。"),
            ("N20", "ポスト很舊。"),
            ("N21", "把信投進了郵筒。工作從明天開始。"),
            ("N26", "替電池充了電。棒球比賽明天舉行。"),
            ("N27", "在車站的售票櫃檯買了車票。"),
            ("N31", "在櫃檯付錢了。回程時數了數。"),
            ("N38", "買了現場演出的門票。在商店裡找『アルバム』。"),
            ("N39", "聊了棒球。買了電池。"),
        ] {
            assert_eq!(run(&bank, id).target_text, expected, "{id}");
        }
        let display = run(&bank, "N32").target_text;
        let code = format!("{0}カウンター.reset(){0}", char::from(96));
        assert_eq!(display, format!("計算人數的計數器畫面顯示著 {code}。"));
    }
}
