//! Source-bound arguments of a finite handover.

use faberline_nlp::doc::{EntityKind, Token};

pub(super) mod coordination;

use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;

use super::{
    Atom, Bunsetsu, BunsetsuRole, Document, LOCKED_OBJECT_ATOM, LOCKED_PLACE_ATOM,
    LOCKED_RESIDENT_ATOM, Segment, SemanticClass, Span, TargetVariant, Upos, classroom_role,
    dasu_case_link, daytime, honorific, is_demonstrative_person_noun, is_time_or_place_bunsetsu,
    purpose_stem_lemma, render_bunsetsu_np, return_endpoint, spatial_route_marker,
};

pub(super) struct Handover {
    pub(super) predicate: usize,
    pub(super) object_group: usize,
    pub(super) recipient_group: Option<usize>,
    pub(super) object: String,
    pub(super) verb: String,
}

pub(super) struct HandoverRenderLocks {
    pub(super) table: SpanLockTable,
    course_time: Option<(Span, usize)>,
    subject_pause: Option<Span>,
    teacher: Option<Span>,
    names_with_suffix: Vec<Span>,
}

impl HandoverRenderLocks {
    pub(super) fn apply(&self, atoms: &mut [Atom]) {
        for atom in atoms {
            if self.subject_pause == Some(atom.span) {
                super::homework_relative::keep_argument_pause(atom);
            } else if self.teacher == Some(atom.span) && atom.is_locked {
                super::homework_relative::mark_locked_teacher(atom);
            } else if let Some((span, governor)) = self.course_time
                && atom.span == span
                && atom.is_locked
            {
                daytime::mark_locked_course_time(atom, governor);
            }
        }
    }

    /// A lock on a name followed by さん names the same person as the source.
    pub(super) fn apply_bound_names(&self, atoms: &mut [Atom]) {
        for atom in atoms {
            if self.names_with_suffix.contains(&atom.span)
                && honorific::is_glossary_person_with_suffix(atom)
            {
                atom.lemma = Some(LOCKED_RESIDENT_ATOM.to_owned());
            }
        }
    }
}

pub(super) fn has_handover_glossary(text: &[char], locks: &SpanLockTable) -> bool {
    text.contains(&'渡')
        && !text
            .iter()
            .any(|ch| matches!(ch, '「' | '」' | '『' | '』'))
        && locks.locks.iter().any(|lock| {
            matches!(
                lock.origin,
                LockOrigin::Glossary {
                    kind: GlossaryKind::Actor | GlossaryKind::Object | GlossaryKind::DomainTerm,
                    ..
                }
            )
        })
}

/// Use the ordinary source parse when a caller's term hides handover syntax.
/// Only the render copy of a lock gives a grammatical particle back to
/// the parser. The original table still records the caller's full match.
pub(super) fn handover_render_locks(
    sentence: usize,
    source: &Document,
    tokens: &[&Token],
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<HandoverRenderLocks> {
    let mut roots = source
        .syntax
        .iter()
        .filter(|node| node.sentence == sentence && node.deprel == "root");
    let root = roots.next()?;
    let verb = root.token;
    let verb_token = source.tokens.get(verb)?;
    if roots.next().is_some()
        || verb_token.sentence != sentence
        || verb_token.span != root.span
        || !matches!(verb_token.lemma.as_deref(), Some("渡す" | "手渡す"))
    {
        return None;
    }

    let original =
        super::build_sentence_atoms(sentence, chars, source, tokens, &SpanLockTable::new());
    if original.iter().any(|atom| {
        atom.upos == Some(Upos::Verb) && atom.doc_tok_idx != Some(verb) && atom.deprel != "acl"
    }) {
        return None;
    }
    let predicate_start = original.iter().position(|a| a.doc_tok_idx == Some(verb))?;
    let predicate = super::classify_bunsetsu(
        super::core_non_punct(&original[predicate_start..]).to_vec(),
        source,
        sentence,
    );
    finite_handover(&[predicate], source)?;
    let teacher_pause = super::homework_relative::teaching_argument_pause(&original, source);
    let mut render = HandoverRenderLocks {
        table: locks.clone(),
        course_time: None,
        subject_pause: None,
        teacher: None,
        names_with_suffix: Vec::new(),
    };
    for lock in &mut render.table.locks {
        let LockOrigin::Glossary { kind, .. } = &mut lock.origin else {
            return None;
        };
        let span = lock.source_span;
        if *kind == GlossaryKind::DomainTerm
            && let Some(full) = original.iter().enumerate().find_map(|(i, noun)| {
                if noun.span.start_char != span.start_char {
                    return None;
                }
                let (end, owner, _) = daytime::course_time(noun, &original[i + 1..], &original)?;
                let short = span.end_char + 1 == end.span.end_char
                    && chars.get(span.end_char) == Some(&'に');
                (owner == verb && (span.end_char == end.span.end_char || short)).then_some(Span {
                    start_char: span.start_char,
                    end_char: end.span.end_char,
                })
            })
        {
            if render.course_time.replace((full, verb)).is_some() {
                return None;
            }
            lock.source_span = full;
            continue;
        }
        let first = source
            .tokens
            .partition_point(|token| token.span.start_char < span.start_char);
        let last = source
            .tokens
            .partition_point(|token| token.span.end_char <= span.end_char)
            .checked_sub(1)?;
        let covered = source.tokens.get(first..=last)?;
        if covered.first()?.span.start_char != span.start_char
            || covered.last()?.span.end_char != span.end_char
            || !covered
                .windows(2)
                .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
        {
            return None;
        }
        let with_suffix = lock.mandatory
            && matches!(*kind, GlossaryKind::Actor | GlossaryKind::DomainTerm)
            && covered.len() == 1
            && original
                .iter()
                .position(|atom| atom.doc_tok_idx == Some(last))
                .is_some_and(|name| {
                    original.get(name + 1).is_some_and(|suffix| {
                        suffix.doc_tok_idx == Some(last + 1)
                            && honorific::is_linked_person_suffix(
                                &original[..=name],
                                suffix,
                                source,
                            )
                            && !locks.locks.iter().any(|other| {
                                other.source_span.start_char < suffix.span.end_char
                                    && suffix.span.start_char < other.source_span.end_char
                            })
                    })
                });
        let last = last + usize::from(with_suffix);
        let tail = source.syntax.get(last)?;
        if tail.token != last
            || tail.sentence != sentence
            || tail.span != source.tokens.get(last)?.span
        {
            return None;
        }
        let (head, absorbed) = if tail.deprel == "case" {
            let index = tail.head?;
            let head = source.syntax.get(index)?;
            if head.token != index {
                return None;
            }
            (head, Some(tail))
        } else {
            (tail, None)
        };
        let token = source.tokens.get(head.token)?;
        if head.sentence != sentence
            || token.sentence != sentence
            || token.span != head.span
            || head.head != Some(verb)
            || head.token < first
            || !matches!(token.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron))
        {
            return None;
        }
        let case = absorbed.or_else(|| {
            source.syntax.get(last + 1).filter(|node| {
                node.token == last + 1
                    && node.sentence == sentence
                    && node.deprel == "case"
                    && node.head == Some(head.token)
                    && node.span.start_char == head.span.end_char
            })
        })?;
        if head.span.end_char != case.span.start_char {
            return None;
        }
        let role = match (head.deprel.as_str(), written_case(chars, case.span)) {
            ("obj", Some('を')) => GlossaryKind::Object,
            ("nsubj", Some('は' | 'が')) | ("obl" | "iobj", Some('に' | 'へ')) => {
                GlossaryKind::Actor
            }
            _ => return None,
        };
        if with_suffix && role != GlossaryKind::Actor {
            return None;
        }
        // A domain term does not say its role, so the case particle does.
        // Only a person can take the actor's place.
        if *kind == GlossaryKind::DomainTerm {
            if !lock.mandatory {
                return None;
            }
            // A title inside a longer name is not the whole person: 佐藤先生.
            if source.syntax.iter().any(|node| {
                node.sentence == sentence
                    && node.head == Some(head.token)
                    && node.token < first
                    && matches!(node.deprel.as_str(), "compound" | "flat" | "nmod")
                    && node.span.end_char == span.start_char
            }) {
                return None;
            }
            if role == GlossaryKind::Actor && !with_suffix {
                let argument = original
                    .iter()
                    .find(|atom| atom.doc_tok_idx == Some(head.token))?;
                if !human_recipient(span.start_char, argument, token, source) {
                    return None;
                }
            }
        } else if *kind != role {
            return None;
        }
        // The caller may wrap a whole relative clause, name, or compound.
        // Each covered token must still belong to this one argument.
        for index in first..=last {
            let mut node = index;
            for _ in first..=last {
                if node == head.token {
                    break;
                }
                let edge = source.syntax.get(node)?;
                if edge.token != node || edge.sentence != sentence {
                    return None;
                }
                node = edge.head.filter(|next| (first..=last).contains(next))?;
            }
            if node != head.token {
                return None;
            }
        }
        // Replacing a relative predicate must not strand one of its arguments.
        // A modifier attached directly to the argument head can stay outside
        // its lock (e.g. a teaching relative before a locked 先生).
        let covered = first..=last;
        if source.syntax.iter().any(|node| {
            node.sentence == sentence
                && node.deprel != "punct"
                && !covered.contains(&node.token)
                && node
                    .head
                    .is_some_and(|parent| parent != head.token && covered.contains(&parent))
        }) {
            return None;
        }
        // Only the render copy uses the proven source role. The caller still
        // receives the original glossary kind and span.
        *kind = role;
        if with_suffix {
            render.names_with_suffix.push(Span {
                start_char: span.start_char,
                end_char: head.span.end_char,
            });
        } else {
            lock.source_span.end_char = head.span.end_char;
        }
        if head.deprel == "nsubj"
            && let Some(pause) = teacher_pause
            && original[pause].span.start_char == case.span.end_char
        {
            render.subject_pause = Some(original[pause].span);
            if lock.source_span == head.span {
                render.teacher = Some(head.span);
            }
        }
    }
    if render
        .table
        .locks
        .windows(2)
        .any(|pair| pair[0].source_span.end_char > pair[1].source_span.start_char)
    {
        return None;
    }
    Some(render)
}

// The rendered atom can cover an entire name or glossary phrase. Its final
// original token must still prove the attachment to the case and governor.
fn written_head<'a>(atom: &Atom, doc: &'a Document) -> Option<&'a Token> {
    let index = atom.doc_tok_idx?;
    let token = doc.tokens.get(index)?;
    let syntax = doc.syntax.get(index)?;
    (syntax.token == index
        && syntax.span == token.span
        && syntax.sentence == token.sentence
        && syntax.head == atom.head
        && syntax.deprel == atom.deprel
        && atom.span.start_char <= token.span.start_char
        && atom.span.end_char == token.span.end_char)
        .then_some(token)
}

fn whole_glossary_atom(atom: &Atom, kind: &str, doc: &Document) -> bool {
    if !atom.is_locked || !atom.surface.starts_with("[[PH") || atom.lemma.as_deref() != Some(kind) {
        return false;
    }
    // The lock builder assigns these labels only to mandatory, token-aligned
    // glossaries. Check that the surviving atom still ends at its source head
    // and covers complete, adjacent tokens of the same sentence.
    let (Some(head), Some(end)) = (written_head(atom, doc), atom.doc_tok_idx) else {
        return false;
    };
    let start = doc
        .tokens
        .partition_point(|token| token.span.start_char < atom.span.start_char);
    doc.tokens.get(start..=end).is_some_and(|tokens| {
        tokens
            .first()
            .is_some_and(|token| token.span.start_char == atom.span.start_char)
            && tokens.iter().all(|token| token.sentence == head.sentence)
            && tokens
                .windows(2)
                .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
    })
}

fn finite_handover(groups: &[Bunsetsu], doc: &Document) -> Option<(usize, &'static str)> {
    let mut predicates = groups
        .iter()
        .filter(|group| group.role == BunsetsuRole::Predicate);
    let group = predicates.next()?;
    let [verb, tail @ ..] = group.atoms.as_slice() else {
        return None;
    };
    let id = verb.doc_tok_idx?;
    let original = written_head(verb, doc)?;
    if predicates.next().is_some()
        || group.sconj_tail.is_some()
        || verb.is_locked
        || verb.span != original.span
        || original.upos != Some(Upos::Verb)
        || verb.deprel != "root"
        || verb.head.is_some()
    {
        return None;
    }
    let manner = match original.lemma.as_deref().unwrap_or(&verb.surface) {
        "渡す" => "",
        "手渡す" => "親手",
        _ => return None,
    };
    let tail = match tail {
        [rest @ .., question]
            if !question.is_locked
                && question.surface == "か"
                && question.deprel == "discourse"
                && question.head == Some(id)
                && written_head(question, doc).is_some() =>
        {
            rest
        }
        _ => tail,
    };
    if group
        .atoms
        .windows(2)
        .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
        || tail.iter().any(|atom| {
            atom.is_locked
                || atom.upos != Some(Upos::Aux)
                || atom.head != Some(id)
                || atom.deprel != "aux"
                || written_head(atom, doc).is_none_or(|token| token.span != atom.span)
        })
    {
        return None;
    }
    let ending: String = tail.iter().map(|atom| atom.surface.as_str()).collect();
    match ending.as_str() {
        "" if matches!(verb.surface.as_str(), "渡す" | "手渡す") => Some((id, manner)),
        "た" | "ない" | "なかった" | "ます" | "ました" | "ません" | "ませんでした" => {
            Some((id, manner))
        }
        _ => None,
    }
}

fn human_recipient(start_char: usize, head: &Atom, token: &Token, doc: &Document) -> bool {
    if head.is_locked && head.surface.starts_with("[[PH") {
        return whole_glossary_atom(head, LOCKED_RESIDENT_ATOM, doc);
    }
    // A person mentioned inside a place name is not its grammatical head.
    // The name must cover the source head, including a linked さん suffix.
    let has_name = doc.entities.iter().any(|entity| {
        entity.kind == EntityKind::Name
            && entity.sentence == token.sentence
            && entity.span.end_char == head.span.end_char
            && entity.span.start_char >= start_char
            && entity.span.start_char <= token.span.start_char
    });
    if head.is_locked {
        return honorific::is_bound_person(head) && has_name;
    }
    if is_place_or_time(head, token, doc)
        || matches!(
            token.sem_class,
            Some(SemanticClass::Organization | SemanticClass::Artifact)
        )
    {
        return false;
    }
    has_name
        || token.sem_class == Some(SemanticClass::Person)
        || token.upos == Some(Upos::Noun)
            && head.upos == Some(Upos::Noun)
            && is_demonstrative_person_noun(head)
        || token.upos == Some(Upos::Pron)
            && matches!(
                head.surface.as_str(),
                "私" | "僕" | "俺" | "あなた" | "君" | "彼" | "彼女"
            )
}

fn is_place_or_time(head: &Atom, token: &Token, doc: &Document) -> bool {
    if head.is_locked {
        return whole_glossary_atom(head, LOCKED_PLACE_ATOM, doc);
    }
    matches!(
        token.sem_class,
        Some(SemanticClass::Location | SemanticClass::Time)
    ) || is_time_or_place_bunsetsu(std::slice::from_ref(head))
}

/// Check the source object on a particular predicate, including a complete
/// Object glossary. The same check can guard a reading pause before assembly.
pub(super) fn is_explicit_object(
    head: &Atom,
    case: &Atom,
    predicate: usize,
    doc: &Document,
) -> bool {
    head.head == Some(predicate)
        && head.deprel == "obj"
        && case.surface == "を"
        && dasu_case_link(head, case)
        && written_head(case, doc).is_some_and(|token| token.span == case.span)
        && if head.is_locked {
            whole_glossary_atom(head, LOCKED_OBJECT_ATOM, doc)
        } else {
            written_head(head, doc).is_some_and(|token| {
                matches!(token.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron))
            })
        }
}

fn written_case(source: &[char], span: Span) -> Option<char> {
    let [marker] = source.get(span.start_char..span.end_char)? else {
        return None;
    };
    Some(*marker)
}

fn travel_place(place: &Atom, doc: &Document, source: &[char]) -> bool {
    let Some(token) = written_head(place, doc) else {
        return false;
    };
    if !matches!(token.upos, Some(Upos::Noun | Upos::Propn))
        || matches!(
            token.sem_class,
            Some(SemanticClass::Person | SemanticClass::Time)
        )
        || matches!(
            source.get(token.span.start_char..token.span.end_char),
            Some(['方'] | ['方', '向'])
        )
    {
        return false;
    }
    if place.is_locked {
        return whole_glossary_atom(place, LOCKED_PLACE_ATOM, doc);
    }
    token.span == place.span
        && (token.sem_class == Some(SemanticClass::Location)
            || return_endpoint::is_place(place)
            || place.surface == "教室")
}

fn traversed_space(place: &Atom, doc: &Document, source: &[char]) -> bool {
    let Some(token) = written_head(place, doc) else {
        return false;
    };
    if token.upos != Some(Upos::Noun)
        || token.span != place.span
        || place.is_locked && !whole_glossary_atom(place, LOCKED_PLACE_ATOM, doc)
    {
        return false;
    }
    // A locked route hides the noun. Use its original surface so the same
    // spatial vocabulary applies to locked and unlocked routes.
    source
        .get(token.span.start_char..token.span.end_char)
        .is_some_and(|chars| spatial_route_marker(&chars.iter().collect::<String>()).is_some())
}

fn travel_past(past: &[Atom], motion_id: usize, doc: &Document) -> bool {
    let affirmative = match past {
        [ta] => ta.surface == "た",
        [mas, ta] => mas.surface == "まし" && ta.surface == "た",
        _ => false,
    };
    affirmative
        && past.iter().all(|atom| {
            !atom.is_locked
                && atom.head == Some(motion_id)
                && atom.deprel == "aux"
                && written_head(atom, doc)
                    .is_some_and(|token| token.span == atom.span && token.upos == Some(Upos::Aux))
        })
}

// Verify the handover and the following movement separately. A bare 渡し
// can be tagged as a noun, and a linked ず negates only the handover.
pub(super) fn before_travel(
    atoms: &[Atom],
    preceding: &[Atom],
    following: &[Segment],
    doc: &Document,
    source: &[char],
) -> Option<(String, Option<Span>)> {
    let [speaker, topic, tail @ ..] = atoms else {
        return None;
    };
    let (arguments, hand, connective) = match tail {
        [arguments @ .., hand, link]
            if matches!(
                (hand.surface.as_str(), link.surface.as_str()),
                ("渡し", "て") | ("渡さ", "ず")
            ) =>
        {
            (arguments, hand, Some(link))
        }
        [arguments @ .., hand] if hand.surface == "渡し" => (arguments, hand, None),
        _ => return None,
    };
    let (object, wo, recipient) = match arguments {
        [object, wo] => (object, wo, None),
        [first, first_case, second, second_case] if first_case.surface == "を" => {
            (first, first_case, Some((second, second_case)))
        }
        [first, first_case, second, second_case] => {
            (second, second_case, Some((first, first_case)))
        }
        _ => return None,
    };
    let [
        Segment::Clause {
            atoms: travel,
            trailing_punct,
            span: travel_span,
        },
    ] = following
    else {
        return None;
    };
    let [place, case, motion, past @ ..] = travel.as_slice() else {
        return None;
    };
    let motion_id = motion.doc_tok_idx?;
    let motion_source = written_head(motion, doc)?;
    if motion.is_locked
        || motion.span != motion_source.span
        || motion_source.upos != Some(Upos::Verb)
        || motion.deprel != "root"
        || motion.head.is_some()
        || place.head != Some(motion_id)
        || !dasu_case_link(place, case)
        || written_head(case, doc).is_none()
        || !matches!(trailing_punct.as_deref(), None | Some("。"))
        || !travel_past(past, motion_id, doc)
        || travel
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
    {
        return None;
    }
    let path_is_proven = match (
        motion_source.lemma.as_deref(),
        place.deprel.as_str(),
        case.surface.as_str(),
    ) {
        (Some("行く"), "obl", "へ" | "に") => travel_place(place, doc, source),
        (Some("歩く"), "obl", "まで") if recipient.is_none() => {
            travel_place(place, doc, source)
        }
        (Some("渡る"), "obj", "を") => traversed_space(place, doc, source),
        _ => false,
    };
    if !path_is_proven {
        return None;
    }
    let hand_id = hand.doc_tok_idx?;
    let hand_source = written_head(hand, doc)?;
    if hand.is_locked || hand.span != hand_source.span {
        return None;
    }
    let (owner, end, negated) = match connective {
        None if hand_source.upos == Some(Upos::Noun)
            && hand.deprel == "nmod"
            && hand.head == place.doc_tok_idx
            && purpose_stem_lemma(hand).as_deref() == Some("渡す") =>
        {
            (motion_id, hand.span.end_char, false)
        }
        Some(link)
            if hand_source.upos == Some(Upos::Verb)
                && hand_source.lemma.as_deref() == Some("渡す")
                && hand.deprel == "advcl"
                && hand.head == Some(motion_id)
                && !link.is_locked
                && link.head == Some(hand_id) =>
        {
            let original = written_head(link, doc)?;
            let negated = match (link.surface.as_str(), link.deprel.as_str()) {
                ("て", "mark") => false,
                ("ず", "aux") if original.upos == Some(Upos::Aux) && original.span == link.span => {
                    true
                }
                _ => return None,
            };
            (hand_id, link.span.end_char, negated)
        }
        _ => return None,
    };
    let sentence = doc.segmentation.sentences.get(motion_source.sentence)?.span;
    let starts_after_time = recipient.is_none()
        && matches!(preceding, [time] if daytime::is_modifier(time)
        && time.head == Some(owner) && time.span.start_char == sentence.start_char
        && matches!(source.get(time.span.end_char..speaker.span.start_char), Some(['、' | '，'])));
    if (speaker.span.start_char != sentence.start_char && !starts_after_time)
        || atoms
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
        || !matches!(source.get(end..place.span.start_char), Some(['、' | '，']))
        || !doc.syntax.iter().any(|node| {
            node.span.start_char == end
                && node.span.end_char == place.span.start_char
                && node.head == Some(owner)
                && node.deprel == "punct"
        })
    {
        return None;
    }
    if speaker.head != Some(owner)
        || speaker.deprel != "nsubj"
        || !matches!(topic.surface.as_str(), "は" | "が")
        || !dasu_case_link(speaker, topic)
        || written_head(topic, doc).is_none()
        || !is_explicit_object(object, wo, owner, doc)
    {
        return None;
    }
    let nominal = |head: &Atom, case: &Atom, role| Bunsetsu {
        atoms: vec![head.clone(), case.clone()],
        role,
        case_particle: Some(case.surface.clone()),
        sconj_tail: None,
        sfp_tail: None,
    };
    let mover = nominal(speaker, topic, BunsetsuRole::Subj);
    let item = nominal(object, wo, BunsetsuRole::Obj);
    if !human_recipient(
        mover.atoms[0].span.start_char,
        speaker,
        written_head(speaker, doc)?,
        doc,
    ) {
        return None;
    }
    let render_person = |group, atom: &Atom| {
        if !atom.is_locked
            && let Some((_, name)) = classroom_role(&[], atom)
        {
            return name.to_owned();
        }
        render_bunsetsu_np(group, TargetVariant::ZhHant)
    };
    let mover = render_person(&mover, speaker);
    let item = render_bunsetsu_np(&item, TargetVariant::ZhHant);
    if mover.is_empty() || item.is_empty() {
        return None;
    }
    let prefix = if negated { "沒有把" } else { "把" };
    let road = (motion_source.lemma.as_deref() == Some("渡る")
        && !place.is_locked
        && matches!(place.surface.as_str(), "道" | "道路"))
    .then_some(*travel_span);
    if let Some((receiver, dative)) = recipient {
        let recipient = nominal(receiver, dative, BunsetsuRole::IObj);
        if receiver.head != Some(owner)
            || !matches!(receiver.deprel.as_str(), "obl" | "iobj")
            || !matches!(dative.surface.as_str(), "に" | "へ")
            || !dasu_case_link(receiver, dative)
            || written_head(dative, doc).is_none()
            || !human_recipient(
                recipient.atoms[0].span.start_char,
                receiver,
                written_head(receiver, doc)?,
                doc,
            )
        {
            return None;
        }
        let recipient = render_person(&recipient, receiver);
        return (!recipient.is_empty())
            .then(|| (format!("{mover}{prefix}{item}交給{recipient}"), road));
    }
    Some((format!("{mover}{prefix}{item}交出去"), road))
}

/// Resolve the object and any stated recipient before consuming groups. This
/// leaves time, voice, modality and quotation rendering with the assembler.
pub(super) fn resolve(
    groups: &[Bunsetsu],
    source: &[char],
    doc: &Document,
    target: TargetVariant,
    allow_omitted: bool,
    source_locks: Option<&SpanLockTable>,
) -> Option<Handover> {
    if target != TargetVariant::ZhHant || source.len() != doc.text_chars {
        return None;
    }
    let (predicate, manner) = finite_handover(groups, doc)?;
    let mut object_nodes = doc
        .syntax
        .iter()
        .filter(|node| node.head == Some(predicate) && node.deprel == "obj");
    let only_object = object_nodes.next()?.token;
    if object_nodes.next().is_some() {
        return None;
    }
    // A separate counter needs its own object/count assembly. Keep it on
    // the current path rather than moving only the uncounted noun.
    if doc.syntax.iter().any(|node| {
        node.deprel == "nummod"
            && node
                .head
                .and_then(|index| doc.syntax.get(index))
                .is_some_and(|counter| counter.deprel == "obl" && counter.head == Some(predicate))
    }) {
        return None;
    }
    let mut subjects = doc
        .syntax
        .iter()
        .filter(|node| node.head == Some(predicate) && node.deprel == "nsubj");
    if let Some(subject) = subjects.next()
        && (subjects.next().is_some()
            || !groups.iter().flat_map(|group| &group.atoms).any(|atom| {
                atom.doc_tok_idx == Some(subject.token) && written_head(atom, doc).is_some()
            }))
    {
        return None;
    }
    let mut object_group = None;
    let mut recipient_group = None;
    let mut has_other_goal = false;
    let mut compound_recipient = false;
    for source_case in doc.syntax.iter().filter(|node| node.deprel == "case") {
        let Some(argument) = source_case.head.and_then(|index| doc.syntax.get(index)) else {
            continue;
        };
        let Some(marker) = written_case(source, source_case.span) else {
            has_other_goal |= argument.head == Some(predicate)
                && matches!(source.get(source_case.span.start_char), Some('に' | 'へ'));
            continue;
        };
        if matches!(marker, 'と' | 'や')
            && (argument.head == Some(predicate)
                || argument.deprel == "conj"
                    && argument
                        .head
                        .and_then(|index| doc.syntax.get(index))
                        .is_some_and(|head| head.head == Some(predicate)))
        {
            return None;
        }
        if argument.head != Some(predicate) || !matches!(marker, 'を' | 'に' | 'へ') {
            continue;
        }
        // Search by original case id. An argument hidden by a comma cannot
        // be inferred from a rendered name in another clause.
        let mut rendered = groups.iter().enumerate().filter_map(|(i, group)| {
            let [prefix @ .., head, case] = group.atoms.as_slice() else {
                return None;
            };
            (case.doc_tok_idx == Some(source_case.token)).then_some((i, group, prefix, head, case))
        });
        let Some((index, group, prefix, head, case)) = rendered.next() else {
            if marker == 'に'
                && groups.iter().flat_map(|group| &group.atoms).any(|atom| {
                    daytime::is_modifier(atom)
                        && atom.head == Some(predicate)
                        && atom.span.start_char <= argument.span.start_char
                        && atom.span.end_char == source_case.span.end_char
                })
            {
                continue;
            }
            return None;
        };
        let token = written_head(head, doc)?;
        let case_token = written_head(case, doc)?;
        if rendered.next().is_some()
            || !dasu_case_link(head, case)
            || case_token.sentence != token.sentence
            || case_token.span != case.span
            || !matches!(
                (marker, case.surface.as_str()),
                ('を', "を") | ('に', "に") | ('へ', "へ" | "に")
            )
            || prefix.iter().any(|atom| {
                atom.is_locked
                    && !(atom.doc_tok_idx.is_none()
                        && atom.upos.is_none()
                        && !atom.surface.contains("[[PH"))
            })
        {
            return None;
        }
        if marker == 'を' {
            if head.doc_tok_idx != Some(only_object)
                || !is_explicit_object(head, case, predicate, doc)
                || object_group.replace(index).is_some()
            {
                return None;
            }
        } else if !matches!(head.deprel.as_str(), "obl" | "iobj") {
            return None;
        } else if human_recipient(group.atoms[0].span.start_char, head, token, doc) {
            if recipient_group.replace(index).is_some() {
                return None;
            }
        } else if head.deprel == "iobj"
            && marker == 'に'
            && manner.is_empty()
            && groups.iter().flat_map(|g| &g.atoms).all(|a| !a.is_locked)
            && groups
                .iter()
                .find(|g| g.role == BunsetsuRole::Predicate)
                .is_some_and(|g| matches!(g.atoms.as_slice(), [_, tail] if tail.surface == "た"))
            && !head.is_locked
            && !is_place_or_time(head, token, doc)
            && !matches!(
                token.sem_class,
                Some(SemanticClass::Organization | SemanticClass::Artifact)
            )
            && !prefix.is_empty()
            && prefix
                .last()
                .is_some_and(|a| a.span.end_char == head.span.start_char)
            && prefix
                .windows(2)
                .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
            && prefix.iter().all(|a| {
                !a.is_locked
                    && a.doc_tok_idx.is_some()
                    && matches!(a.upos, Some(Upos::Noun | Upos::Propn))
                    && a.deprel == "compound"
                    && a.head == head.doc_tok_idx
            })
            && doc.syntax.iter().any(|edge| {
                edge.sentence == token.sentence
                    && edge.deprel == "advcl"
                    && edge.head == Some(predicate)
                    && edge.span.end_char <= prefix[0].span.start_char
                    && source.get(edge.span.end_char..prefix[0].span.start_char)
                        == Some(&['、'][..])
                    && !source_locks.is_some_and(|locks| {
                        let Some(sentence) = doc.segmentation.sentences.get(token.sentence) else {
                            return true;
                        };
                        locks.locks.iter().any(|lock| {
                            matches!(lock.origin, LockOrigin::Glossary { .. })
                                && lock.source_span.start_char < sentence.span.end_char
                                && sentence.span.start_char < lock.source_span.end_char
                        })
                    })
                    && doc
                        .tokens
                        .get(edge.token)
                        .is_some_and(|t| t.upos == Some(Upos::Verb))
            })
        {
            if recipient_group.replace(index).is_some() {
                return None;
            }
            compound_recipient = true;
        } else if !is_place_or_time(head, token, doc) {
            // An unresolved に／へ on this same action can compete for the
            // recipient slot. Its text is not evidence for a person.
            return None;
        } else {
            has_other_goal = true;
        }
    }
    let object_group = object_group?;
    let object = render_bunsetsu_np(&groups[object_group], target);
    if object.is_empty() {
        return None;
    }
    let verb = if let Some(index) = recipient_group {
        let recipient = render_bunsetsu_np(&groups[index], target);
        if recipient.is_empty() {
            return None;
        }
        format!(
            "{manner}交給{}{recipient}",
            if compound_recipient { "了" } else { "" }
        )
    } else {
        if !allow_omitted || has_other_goal {
            return None;
        }
        format!("{manner}交出去")
    };
    Some(Handover {
        predicate,
        object_group,
        recipient_group,
        object,
        verb,
    })
}

#[cfg(test)]
mod tests {
    use crate::{
        GlossaryEntry, TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
    };
    use faberline_nlp::doc::model::Backend;

    const HS_12: &str = "授業を担当する先生は、授業後に佐藤さんへ資料を渡しました。";

    #[test]
    fn sentence_glossary_lock_keeps_existing_path_but_unmatched_entry_does_not() {
        let entry = |source: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: [(TargetVariant::ZhHant, "指定時間".to_owned())].into(),
            ..GlossaryEntry::default()
        };
        let source = "放課後、私は健に会い、由美に本を渡した。";
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            let mut glossary = TranslationGlossary::new();
            glossary.domain_terms.push(entry("放課後"));
            let locked =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(
                locked.target_text.ends_with("給由美遞給了書。"),
                "{}",
                locked.target_text
            );
            assert_eq!(locked.glossary_hits.len(), 1);
            glossary.domain_terms = vec![entry("存在しない語")];
            let unmatched =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(
                unmatched.target_text,
                "放學後，我和健見面，把書交給了由美。"
            );
            assert!(unmatched.glossary_hits.is_empty());
        }
    }

    #[test]
    fn earlier_actor_lock_keeps_both_clauses_on_the_existing_path() {
        let mut glossary = TranslationGlossary::new();
        glossary.actors.push(GlossaryEntry {
            canonical: "健".to_owned(),
            surfaces: vec!["健".to_owned()],
            targets: [(TargetVariant::ZhHant, "同學乙".to_owned())].into(),
            ..GlossaryEntry::default()
        });
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                (
                    "放課後、私は健に会い、由美に本を渡した。",
                    "放學後，我給同學乙見面，給由美遞給了書。",
                ),
                (
                    "放課後、私は健に電話し、由美に本を渡した。",
                    "放學後，我給同學乙打電話，給由美遞給了書。",
                ),
            ] {
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(result.target_text, expected, "{source}");
                assert_eq!(result.glossary_hits.len(), 1);
                let hit = &result.glossary_hits[0];
                assert_eq!(
                    (hit.source_span.start_char, hit.source_span.end_char),
                    (6, 7)
                );
                assert_eq!(
                    (hit.target_span.start_char, hit.target_span.end_char),
                    (6, 9)
                );
                assert_eq!(
                    source
                        .chars()
                        .skip(hit.source_span.start_char)
                        .take(hit.source_span.end_char - hit.source_span.start_char)
                        .collect::<String>(),
                    "健"
                );
                assert_eq!(
                    result
                        .target_text
                        .chars()
                        .skip(hit.target_span.start_char)
                        .take(hit.target_span.end_char - hit.target_span.start_char)
                        .collect::<String>(),
                    "同學乙"
                );
            }
        }
    }

    #[test]
    fn coordinated_handover_keeps_each_recipient_with_its_own_action() {
        let glossary = TranslationGlossary::new();
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                (
                    "放課後、私は健に会い、由美に本を渡した。",
                    "放學後，我和健見面，把書交給了由美。",
                ),
                (
                    "放課後、私は健に電話し、由美に本を渡した。",
                    "放學後，我給健打電話，把書交給了由美。",
                ),
                (
                    "放課後、私は駅前で姉に本を渡した。",
                    "放學後，我在車站前把書交給姊姊。",
                ),
            ] {
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(result.target_text, expected, "{source}");
            }
            let negative = "放課後、私は健に会い、由美に本を渡さなかった。";
            let result =
                analyze_and_translate(negative, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(!result.target_text.contains("交給了"), "{negative}");
        }
    }

    #[test]
    fn a_handover_keeps_its_owner_recipient_and_polarity() {
        let glossary = TranslationGlossary::new();
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                (HS_12, "負責授課的老師下課後把資料交給佐藤。"),
                ("先生は佐藤さんへ資料を渡しました。", "老師把資料交給佐藤。"),
                ("先生は佐藤さんに資料を渡しました。", "老師把資料交給佐藤。"),
                ("佐藤さんは先生へ資料を渡しました。", "佐藤把資料交給老師。"),
                (
                    "授業後、私はノートを渡しました。",
                    "下課後，我把筆記本交出去了。",
                ),
                (
                    "先生は佐藤さんに資料を渡しませんでした。",
                    "老師沒有把資料交給佐藤。",
                ),
                ("先生は川を渡りました。", "老師渡過了川。"),
                ("先生は佐藤さんの家へ行きました。", "老師往佐藤的家去了。"),
                (
                    "先生は佐藤さんに資料を渡してもらいました。",
                    "佐藤幫老師遞給了資料。",
                ),
            ] {
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(result.target_text, expected, "{source}");
            }
            let literal = "「佐藤さんへ資料を渡す」";
            let source = format!("紙に{literal}と一字ずつ写しました。");
            let result =
                analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(result.target_text.contains(literal));
        }
    }

    #[test]
    fn a_whole_object_and_actor_glossary_preserve_the_handover() {
        let mut glossary = TranslationGlossary::new();
        let entry = |source: &str, target: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: [(TargetVariant::ZhHant, target.to_owned())].into(),
            ..GlossaryEntry::default()
        };
        glossary.actors.push(entry("佐藤さん", "佐藤代表"));
        glossary.objects.push(entry("資料", "講義材料"));
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        let result =
            analyze_and_translate(HS_12, &options, &glossary, None, Backend::Onnx).unwrap();
        assert_eq!(
            result.target_text,
            "負責授課的老師下課後把講義材料交給佐藤代表。"
        );
        let slice = |text: &str, start, end| {
            text.chars()
                .skip(start)
                .take(end - start)
                .collect::<String>()
        };
        let hits: Vec<_> = result
            .glossary_hits
            .iter()
            .map(|hit| {
                (
                    slice(HS_12, hit.source_span.start_char, hit.source_span.end_char),
                    slice(
                        &result.target_text,
                        hit.target_span.start_char,
                        hit.target_span.end_char,
                    ),
                )
            })
            .collect();
        assert_eq!(hits.len(), 2);
        assert!(
            hits.iter()
                .any(|(src, dst)| src == "佐藤さん" && dst == "佐藤代表")
        );
        assert!(
            hits.iter()
                .any(|(src, dst)| src == "資料" && dst == "講義材料")
        );
    }

    #[test]
    fn coordinated_actions_keep_the_handover_and_travel_roles_separate() {
        let glossary = TranslationGlossary::new();
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                (
                    "先生は生徒に資料を渡し、教室へ行きました。",
                    "老師把資料交給學生，往教室去了。",
                ),
                (
                    "先生は資料を生徒に渡し、図書館へ行きました。",
                    "老師把資料交給學生，往圖書館去了。",
                ),
                (
                    "先生は生徒に資料を渡して、教室へ行きました。",
                    "老師把資料交給學生，往教室去了。",
                ),
                (
                    "先生は生徒に資料を渡し、橋を渡りました。",
                    "老師把資料交給學生，渡過了橋。",
                ),
                (
                    "先生は資料を生徒に渡し、川を渡りました。",
                    "老師把資料交給學生，渡過了川。",
                ),
                (
                    "先生は生徒に資料を渡して、橋を渡りました。",
                    "老師把資料交給學生，渡過了橋。",
                ),
                (
                    "先生は資料を渡し、教室へ行きました。",
                    "老師把資料交出去，往教室去了。",
                ),
                (
                    "先生は生徒に資料を渡さず、教室へ行きました。",
                    "老師沒有把資料交給學生，往教室去了。",
                ),
                (
                    "先生は生徒に資料を渡さず、橋を渡りました。",
                    "老師沒有把資料交給學生，渡過了橋。",
                ),
                (
                    "私は妹に本を渡さず、橋を渡りました。",
                    "我沒有把書交給妹妹，渡過了橋。",
                ),
                (
                    "彼は傘を渡さず、道を渡りました。",
                    "他沒有把傘交出去，過了馬路。",
                ),
                (
                    "父は母に鍵を渡し、道を渡りました。",
                    "父親把鑰匙交給母親，過了馬路。",
                ),
                (
                    "先生は生徒に資料を渡し、資料を渡りました。",
                    "老師給生徒渡し資料，渡過了資料。",
                ),
                (
                    "先生は橋を渡って図書館へ行きました。",
                    "老師渡過橋，往圖書館去了。",
                ),
                (
                    "先生は生徒に資料を渡し、教室の方へ行きました。",
                    "老師給生徒渡し資料，往教室的位去了。",
                ),
                ("私は渡しの近くへ行きました。", "我往渡し的近近地去了。"),
            ] {
                let result =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(result.target_text, expected, "{source}");
            }
            let literal = "「先生は生徒に資料を渡し、教室へ行きました」";
            let source = format!("紙に{literal}と一字ずつ写しました。");
            let result =
                analyze_and_translate(&source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert!(result.target_text.contains(literal));
        }
    }

    #[test]
    fn an_omitted_recipient_does_not_take_the_next_destination() {
        let source = "授業後、私はプリントを渡して、駅まで歩きました。";
        let mut glossary = TranslationGlossary::new();
        glossary.objects.push(GlossaryEntry {
            canonical: "プリント".to_owned(),
            surfaces: vec!["プリント".to_owned()],
            targets: [(TargetVariant::ZhHant, "講義".to_owned())].into(),
            ..GlossaryEntry::default()
        });
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            let result =
                analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap();
            assert_eq!(result.target_text, "下課後，我把講義交出去，走到車站了。");
            let [hit] = result.glossary_hits.as_slice() else {
                panic!("expected one glossary hit: {:?}", result.glossary_hits);
            };
            let slice = |text: &str, start, end| {
                text.chars()
                    .skip(start)
                    .take(end - start)
                    .collect::<String>()
            };
            assert_eq!(
                slice(source, hit.source_span.start_char, hit.source_span.end_char),
                "プリント"
            );
            assert_eq!(
                slice(
                    &result.target_text,
                    hit.target_span.start_char,
                    hit.target_span.end_char
                ),
                "講義"
            );
        }
    }

    #[test]
    fn coordinated_actions_keep_all_glossary_spans() {
        let mut glossary = TranslationGlossary::new();
        let entry = |source: &str, target: &str| GlossaryEntry {
            canonical: source.to_owned(),
            surfaces: vec![source.to_owned()],
            targets: [(TargetVariant::ZhHant, target.to_owned())].into(),
            ..GlossaryEntry::default()
        };
        glossary.actors.push(entry("先生", "教師甲"));
        glossary.actors.push(entry("生徒", "學生乙"));
        glossary.objects.push(entry("資料", "指定資料"));
        glossary.places.push(entry("教室", "指定教室"));
        glossary.places.push(entry("橋", "指定橋"));
        glossary.places.push(entry("道", "指定路段"));
        let slice = |text: &str, start, end| {
            text.chars()
                .skip(start)
                .take(end - start)
                .collect::<String>()
        };
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, handover, movement, route, glossed_route) in [
                (
                    "先生は生徒に資料を渡し、教室へ行きました。",
                    "教師甲把指定資料交給學生乙",
                    "往指定教室去了",
                    "教室",
                    "指定教室",
                ),
                (
                    "先生は資料を生徒に渡し、教室へ行きました。",
                    "教師甲把指定資料交給學生乙",
                    "往指定教室去了",
                    "教室",
                    "指定教室",
                ),
                (
                    "先生は生徒に資料を渡して、教室へ行きました。",
                    "教師甲把指定資料交給學生乙",
                    "往指定教室去了",
                    "教室",
                    "指定教室",
                ),
                (
                    "先生は生徒に資料を渡し、橋を渡りました。",
                    "教師甲把指定資料交給學生乙",
                    "渡過了指定橋",
                    "橋",
                    "指定橋",
                ),
                (
                    "先生は生徒に資料を渡さず、道を渡りました。",
                    "教師甲沒有把指定資料交給學生乙",
                    "渡過了指定路段",
                    "道",
                    "指定路段",
                ),
            ] {
                let output =
                    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx)
                        .unwrap();
                assert_eq!(
                    output.target_text,
                    format!("{handover}，{movement}。"),
                    "{source}"
                );
                let mut hits: Vec<_> = output
                    .glossary_hits
                    .iter()
                    .map(|hit| {
                        (
                            slice(source, hit.source_span.start_char, hit.source_span.end_char),
                            slice(
                                &output.target_text,
                                hit.target_span.start_char,
                                hit.target_span.end_char,
                            ),
                        )
                    })
                    .collect();
                hits.sort();
                let mut expected = [
                    ("先生".to_owned(), "教師甲".to_owned()),
                    (route.to_owned(), glossed_route.to_owned()),
                    ("生徒".to_owned(), "學生乙".to_owned()),
                    ("資料".to_owned(), "指定資料".to_owned()),
                ];
                expected.sort();
                assert_eq!(hits, expected, "{source}");
            }
        }
    }
}
