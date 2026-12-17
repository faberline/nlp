use super::{Atom, ClauseDiscourseCtx, Document, TargetVariant, Upos};

pub(super) fn normalize_terminal(atoms: &mut Vec<Atom>, chars: &[char]) {
    let Some(mut end) = atoms.iter().rposition(|atom| !super::is_punct_atom(atom)) else {
        return;
    };
    if end > 0
        && !atoms[end].is_locked
        && atoms[end].surface == "か"
        && atoms[end].deprel == "discourse"
    {
        end -= 1;
    }
    let end_char = atoms[end].span.end_char;
    let suffix: String = ["でしょう", "だろう"]
        .into_iter()
        .find(|suffix| {
            end_char >= suffix.chars().count()
                && chars[end_char - suffix.chars().count()..end_char]
                    .iter()
                    .copied()
                    .eq(suffix.chars())
        })
        .unwrap_or_default()
        .to_owned();
    if suffix.is_empty() {
        return;
    }
    let start_char = end_char - suffix.chars().count();
    let Some(start) = atoms[..=end]
        .iter()
        .position(|atom| atom.span.start_char <= start_char && atom.span.end_char > start_char)
    else {
        return;
    };
    let range = &atoms[start..=end];
    if range.iter().any(|atom| atom.is_locked)
        || range
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
        || range
            .last()
            .is_none_or(|atom| atom.span.end_char != end_char)
    {
        return;
    }
    let prefix = (range[0].span.start_char < start_char).then(|| {
        let mut prefix = range[0].clone();
        prefix.span.end_char = start_char;
        prefix.surface = chars[prefix.span.start_char..start_char].iter().collect();
        if prefix.surface == "の" {
            prefix.lemma = None;
            prefix.upos = Some(Upos::Sconj);
            prefix.deprel = "mark".to_owned();
        }
        prefix
    });
    let recovered = start.checked_sub(1).and_then(|prior_idx| {
        let prior = &atoms[prior_idx];
        let root = &range[0];
        if prefix.is_none()
            || prior.is_locked
            || root.is_locked
            || root.upos != Some(Upos::Verb)
            || prior.upos != Some(Upos::Noun)
            || prior.head != root.doc_tok_idx
            || prior.span.end_char != root.span.start_char
        {
            return None;
        }
        let stem = &chars[prior.span.start_char..start_char];
        let analyzed = faberline_nlp::lexicon::ja::segment_ja(stem, 0);
        let [verb] = analyzed.as_slice() else {
            return None;
        };
        if verb.decided_upos != Some(Upos::Verb)
            || verb.span.start_char != 0
            || verb.span.end_char != stem.len()
        {
            return None;
        }
        Some((
            prior_idx,
            Atom {
                span: super::Span {
                    start_char: prior.span.start_char,
                    end_char: start_char,
                },
                surface: stem.iter().collect(),
                lemma: verb.lemma.clone(),
                upos: Some(Upos::Verb),
                doc_tok_idx: root.doc_tok_idx,
                head: root.head,
                deprel: root.deprel.clone(),
                is_locked: false,
            },
        ))
    });
    let mut modal = range[0].clone();
    modal.surface = suffix;
    modal.lemma = Some(modal.surface.clone());
    modal.upos = Some(Upos::Aux);
    modal.span.start_char = start_char;
    modal.span.end_char = end_char;
    modal.deprel = "aux".to_owned();
    if let Some(last) = range.last() {
        modal.head = last.head.or(modal.head);
        modal.doc_tok_idx = last.doc_tok_idx.or(modal.doc_tok_idx);
    }
    let (splice_start, recovered) =
        recovered.map_or((start, prefix), |(start, verb)| (start, Some(verb)));
    atoms.splice(splice_start..=end, recovered.into_iter().chain([modal]));
}

pub(super) fn has_terminal_modal(atoms: &[Atom]) -> bool {
    let Some(end) = atoms.iter().rposition(|atom| !super::is_punct_atom(atom)) else {
        return false;
    };
    let mut end_char = atoms[end].span.end_char;
    let suffix_limit = "でしょうか".chars().count();
    let mut reversed_tail = Vec::with_capacity(suffix_limit);
    for atom in atoms[..=end].iter().rev() {
        if atom.is_locked || atom.span.end_char != end_char {
            break;
        }
        for ch in atom.surface.chars().rev() {
            if reversed_tail.len() == suffix_limit {
                break;
            }
            reversed_tail.push(ch);
        }
        end_char = atom.span.start_char;
        if reversed_tail.len() == suffix_limit || atom.surface.is_empty() {
            break;
        }
    }
    let source_tail: String = reversed_tail.into_iter().rev().collect();
    ["だろうか", "でしょうか", "だろう", "でしょう"]
        .iter()
        .any(|suffix| source_tail.ends_with(suffix))
}

pub(super) fn render(
    atoms: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    conditioning: Option<&crate::SentenceConditioning>,
    allow_pro_drop_inject: bool,
    ctx: &ClauseDiscourseCtx,
    target: TargetVariant,
) -> Option<(String, bool)> {
    if target != TargetVariant::ZhHant || atoms.is_empty() {
        return None;
    }
    if ctx.following.iter().any(|segment| {
        matches!(segment, super::Segment::Clause { atoms, .. }
            if atoms.iter().any(|atom| !super::is_punct_atom(atom)))
    }) {
        return None;
    }

    let end = atoms.iter().rposition(|atom| !super::is_punct_atom(atom))? + 1;
    let content = &atoms[..end];
    let last = content.last()?;
    let source: String = content.iter().map(|atom| atom.surface.as_str()).collect();
    let (suffix, question_particle) = [
        ("のだろうか", true),
        ("のでしょうか", true),
        ("だろうか", true),
        ("でしょうか", true),
        ("のだろう", false),
        ("のでしょう", false),
        ("だろう", false),
        ("でしょう", false),
    ]
    .into_iter()
    .find(|(suffix, _)| source.ends_with(suffix))?;

    let suffix_start = last.span.end_char.checked_sub(suffix.chars().count())?;
    if content.iter().any(|atom| {
        atom.is_locked
            && atom.span.start_char < last.span.end_char
            && atom.span.end_char > suffix_start
    }) {
        return None;
    }

    let body_end = content
        .iter()
        .rposition(|atom| atom.span.end_char <= suffix_start)?
        + 1;
    let body = &content[..body_end];
    if !has_conjectural_predicate(body) {
        return None;
    }

    let body_end_char = body.last()?.span.end_char;
    if body_end_char < suffix_start {
        return None;
    }
    let body = &content[..body_end];
    if body.is_empty() {
        return None;
    }

    let written_question = ctx
        .source_chars
        .get(last.span.end_char..)
        .unwrap_or_default()
        .iter()
        .find(|&&ch| !matches!(ch, '」' | '』' | ' ' | '\t'))
        .is_some_and(|&ch| matches!(ch, '？' | '?'));
    let wh_question = is_wh_question(body);
    let modal_ctx = ClauseDiscourseCtx {
        conjectural_modal: true,
        ..ctx.clone()
    };
    let (mut text, subject_only) = super::translate_clause_atoms(
        body,
        doc,
        sentence_idx,
        conditioning,
        allow_pro_drop_inject,
        &modal_ctx,
        target,
    );
    if !ctx.inside_quote
        && let Some(sentence) = doc.segmentation.sentences.get(sentence_idx)
        && let Some(rendered) = render_direct_employment_role(
            body,
            ctx.source_chars,
            sentence.span.start_char,
            ctx.source_locks,
        )
    {
        text = rendered;
    }
    keep_negative_indefinite_predicate(body, &mut text);
    if has_attached_indefinite_particle(body)
        && let Some(rephrased) = render_equipment_existential(body, doc, sentence_idx, target)
    {
        text = rephrased;
    } else if has_attached_indefinite_particle(body)
        && let Some(rephrased) =
            render_demonstrative_equipment_subject(body, doc, sentence_idx, target, &text)
    {
        text = rephrased;
    }
    let mut specialized = false;
    if let Some(rephrased) =
        render_dative_talk_question(body, ctx, target, question_particle, written_question)
    {
        text = rephrased;
        specialized = true;
    }
    if let Some(rephrased) = render_demonstrative_kind_question(body, target, question_particle) {
        text = rephrased;
        specialized = true;
    }
    if !specialized
        && let Some(rephrased) =
            add_nominal_predicate_copula(body, doc, sentence_idx, target, &text)
    {
        text = rephrased;
    }
    if !specialized
        && let Some(rephrased) = render_locative_indefinite(body, doc, sentence_idx, target)
    {
        text = rephrased;
    }
    if !question_particle
        && has_attached_indefinite_particle(body)
        && !body.iter().any(|atom| atom.is_locked)
        && let Some(statement) = text.strip_suffix('嗎')
    {
        text = statement.to_owned();
    }
    if !specialized
        && written_question
        && !question_particle
        && !wh_question
        && has_affirmative_event_predicate(body)
    {
        insert_after_source_subject(body, doc, sentence_idx, target, &mut text, "會");
    }
    if question_particle {
        if !wh_question && !text.ends_with('嗎') && !has_locked_question_tail(body, &text, ctx) {
            text.push('嗎');
        }
        text.push('？');
    } else if written_question {
        if wh_question {
            text.push('？');
        } else {
            text.push('吧');
        }
    } else if wh_question {
        text.push('？');
    } else {
        text.insert_str(0, "大概");
        text.push('吧');
    }
    Some((text, subject_only))
}

// Recognize an affirmative employment relative that directly modifies the
// role noun. Require a local subject, employer and copular predicate.
fn render_direct_employment_role(
    body: &[Atom],
    source: &[char],
    sentence_start: usize,
    locks: Option<&super::SpanLockTable>,
) -> Option<String> {
    let [subject, topic, employer, case, rest @ ..] = body else {
        return None;
    };
    if subject.span.start_char != sentence_start
        || !matches!(subject.upos, Some(Upos::Pron | Upos::Noun | Upos::Propn))
        || !matches!(subject.deprel.as_str(), "nsubj" | "obl")
        || topic.is_locked
        || !matches!(topic.surface.as_str(), "は" | "が")
        || topic.head != subject.doc_tok_idx
        || !matches!(employer.upos, Some(Upos::Noun | Upos::Propn))
        || case.is_locked
        || case.surface != "に"
        || case.deprel != "case"
        || case.head != employer.doc_tok_idx
    {
        return None;
    }
    let role_index = rest
        .iter()
        .position(|atom| !atom.is_locked && atom.surface == "社員")?;
    let role = &rest[role_index];
    if role.upos != Some(Upos::Noun) || !matches!(role.deprel.as_str(), "root" | "nsubj" | "obl") {
        return None;
    }
    let relative = source.get(case.span.end_char..role.span.start_char)?;
    let relative: String = relative.iter().collect();
    let past = match relative.as_str() {
        "雇用されている" | "雇われている" => false,
        "雇用されていた" | "雇われていた" | "雇用された" | "雇われた" => true,
        _ => return None,
    };
    let relative_atoms = &rest[..role_index];
    let mut action_lock = None;
    for atom in relative_atoms.iter().filter(|atom| atom.is_locked) {
        let lock = locks?.locks.iter().find(|lock| {
            lock.placeholder == atom.surface
                && matches!(lock.origin, super::LockOrigin::Glossary { .. })
        })?;
        let whole = lock.source_span.start_char == case.span.end_char
            && lock.source_span.end_char == role.span.start_char;
        let stem = relative.starts_with("雇用")
            && lock.source_span.start_char == case.span.end_char
            && lock.source_span.end_char == case.span.end_char + 2;
        if action_lock.is_some() || !(whole || stem) {
            return None;
        }
        action_lock = Some((atom.surface.as_str(), whole, lock.replacement.as_str()));
    }
    let reaches_role = |atom: &Atom| {
        let mut head = atom.head;
        for _ in 0..=relative_atoms.len() {
            if head.is_some() && head == role.doc_tok_idx {
                return true;
            }
            let Some(next) = relative_atoms
                .iter()
                .find(|candidate| candidate.doc_tok_idx.is_some() && candidate.doc_tok_idx == head)
            else {
                return false;
            };
            head = next.head;
        }
        false
    };
    if !relative_atoms.iter().any(|atom| {
        (atom.upos == Some(Upos::Verb)
            || atom.is_locked
                && action_lock.is_some_and(|(placeholder, _, _)| placeholder == atom.surface))
            && reaches_role(atom)
    }) {
        return None;
    }
    if !(subject.head == role.doc_tok_idx
        || body
            .last()
            .is_some_and(|last| subject.head == last.doc_tok_idx)
        || relative_atoms.iter().any(|atom| {
            atom.doc_tok_idx.is_some() && atom.doc_tok_idx == subject.head && reaches_role(atom)
        }))
    {
        return None;
    }
    let tail: String = rest[role_index + 1..]
        .iter()
        .map(|atom| atom.surface.as_str())
        .collect();
    if !matches!(
        tail.as_str(),
        "ではない"
            | "ではなかった"
            | "じゃない"
            | "じゃなかった"
            | "ではありません"
            | "ではありませんでした"
    ) {
        return None;
    }
    let render = |atom: &Atom| {
        let group = super::Bunsetsu {
            atoms: vec![atom.clone()],
            role: super::BunsetsuRole::Subj,
            case_particle: None,
            sconj_tail: None,
            sfp_tail: None,
        };
        super::render_bunsetsu_np(&group, TargetVariant::ZhHant)
    };
    let employment = if let Some((action, true, target)) = action_lock {
        // A final 於 explicitly introduces the employer. Otherwise keep the
        // opaque predicate intact in a locative phrase. Its first character
        // cannot establish its voice or argument structure.
        if target.ends_with('於') {
            format!(
                "{}{action}{}",
                if past { "曾" } else { "" },
                render(employer)
            )
        } else {
            format!(
                "{}在{}{action}",
                if past { "曾" } else { "" },
                render(employer)
            )
        }
    } else if let Some((action, _, _)) = action_lock {
        format!(
            "{}受{}{action}",
            if past { "曾" } else { "" },
            render(employer)
        )
    } else {
        format!("{}受僱於{}", if past { "曾" } else { "" }, render(employer))
    };
    Some(format!("{}不是{employment}的員工", render(subject)))
}

// A nominal predicate under copular negation includes its indefinite
// modifier. Keep the negation before the complete translated noun phrase.
fn keep_negative_indefinite_predicate(body: &[Atom], text: &mut String) {
    let Some((index, modifier)) = body
        .iter()
        .enumerate()
        .find(|(_, atom)| atom.lemma.as_deref() == Some(super::INDEFINITE_GENITIVE_NANI))
    else {
        return;
    };
    let Some(noun) = body.get(index + 1) else {
        return;
    };
    let mut noun_end = index + 2;
    let mut group_start = index;
    let mut phrase = String::new();
    while let Some(next) = body.get(noun_end) {
        let prior = &body[noun_end - 1];
        if !next.is_locked
            && next.surface == "の"
            && next.deprel == "case"
            && next.head == prior.doc_tok_idx
            && prior.span.end_char == next.span.start_char
            && let Some(owner) = body.get(noun_end + 1)
            && matches!(owner.upos, Some(Upos::Noun | Upos::Propn | Upos::Adj))
            && owner.span.start_char == next.span.end_char
            && (prior.head == owner.doc_tok_idx || owner.head.is_some() && prior.head == owner.head)
        {
            let group = super::Bunsetsu {
                atoms: body[group_start..noun_end].to_vec(),
                role: super::BunsetsuRole::Subj,
                case_particle: None,
                sconj_tail: None,
                sfp_tail: None,
            };
            phrase.push_str(&super::render_bunsetsu_np(&group, TargetVariant::ZhHant));
            phrase.push('的');
            group_start = noun_end + 1;
            noun_end += 2;
            continue;
        }
        if next.is_locked
            || prior.span.end_char != next.span.start_char
            || !matches!(next.upos, Some(Upos::Noun | Upos::Propn | Upos::Adj))
            || !(prior.head == next.doc_tok_idx
                || next.head == prior.doc_tok_idx
                || prior.head.is_some() && prior.head == next.head)
        {
            break;
        }
        noun_end += 1;
    }
    let tail: String = body[noun_end..]
        .iter()
        .map(|atom| atom.surface.as_str())
        .collect();
    let direct = |value: &str| {
        matches!(
            value,
            "ではない"
                | "ではなかった"
                | "じゃない"
                | "じゃなかった"
                | "ではありません"
                | "ではありませんでした"
                | "じゃありません"
                | "じゃありませんでした"
        )
    };
    let double = [
        "わけではない",
        "わけではなかった",
        "わけではありません",
        "わけではありませんでした",
    ]
    .iter()
    .find_map(|suffix| tail.strip_suffix(suffix))
    .is_some_and(direct);
    if modifier.head != noun.doc_tok_idx
        || modifier.span.end_char != noun.span.start_char
        || !(body[group_start + usize::from(group_start == index)..noun_end]
            .iter()
            .any(|atom| matches!(atom.deprel.as_str(), "nsubj" | "root" | "obl"))
            || double
                && body.get(noun_end).is_some_and(|aux| {
                    aux.upos == Some(Upos::Aux) && aux.head == body[noun_end - 1].doc_tok_idx
                }))
        || body[noun_end..].iter().any(|atom| atom.is_locked)
        || !(direct(&tail) || double)
    {
        return;
    }
    let Some(start) = text.find(&modifier.surface) else {
        return;
    };
    let prefix = &text[..start];
    let prefix = prefix.strip_suffix('是').unwrap_or(prefix);
    let group = super::Bunsetsu {
        atoms: body[group_start..noun_end].to_vec(),
        role: super::BunsetsuRole::Subj,
        case_particle: None,
        sconj_tail: None,
        sfp_tail: None,
    };
    phrase.push_str(&super::render_bunsetsu_np(&group, TargetVariant::ZhHant));
    if phrase.is_empty() {
        return;
    }
    *text = format!(
        "{prefix}{}{phrase}",
        if double { "不是說不是" } else { "不是" },
    );
}

fn is_wh_question(body: &[Atom]) -> bool {
    body.iter().enumerate().any(|(index, atom)| {
        if atom.is_locked
            || !matches!(
                atom.surface.as_str(),
                "いつ" | "何時" | "なぜ" | "どうして" | "どこ" | "誰" | "どれ"
            )
        {
            return false;
        }
        let has_attached_indefinite = body.get(index + 1).is_some_and(|ka| {
            !ka.is_locked
                && ka.surface == "か"
                && ka.upos == Some(Upos::Part)
                && ka.deprel == "discourse"
                && ka.head == atom.doc_tok_idx
                && atom.span.end_char == ka.span.start_char
        });
        !has_attached_indefinite
    })
}

fn has_conjectural_predicate(body: &[Atom]) -> bool {
    body.iter()
        .any(|atom| !atom.is_locked && matches!(atom.upos, Some(Upos::Verb | Upos::Adj)))
        || body.iter().any(|atom| {
            (atom.is_locked || matches!(atom.upos, Some(Upos::Noun | Upos::Propn)))
                && matches!(atom.deprel.as_str(), "root" | "obl")
        })
}

fn has_affirmative_event_predicate(body: &[Atom]) -> bool {
    let Some(predicate) = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Verb)
            && matches!(atom.deprel.as_str(), "root" | "advcl")
    }) else {
        return false;
    };
    let lemma = predicate.lemma.as_deref().unwrap_or(&predicate.surface);
    if matches!(
        lemma,
        "ある" | "いる" | "おる" | "なる" | "できる" | "出来る" | "見える" | "聞こえる"
    ) {
        return false;
    }
    !body.iter().any(|atom| {
        !atom.is_locked
            && atom.head == predicate.doc_tok_idx
            && (matches!(
                atom.surface.as_str(),
                "ない" | "なかっ" | "なかった" | "ず" | "ぬ"
            ) || matches!(atom.lemma.as_deref(), Some("ない" | "ぬ" | "ず")))
    })
}

fn insert_after_source_subject(
    body: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    target: TargetVariant,
    text: &mut String,
    marker: &str,
) {
    let Some(predicate) = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Verb)
            && matches!(atom.deprel.as_str(), "root" | "advcl")
    }) else {
        return;
    };
    let groups = super::group_into_bunsetsus(body, doc, sentence_idx);
    let subject = groups.iter().find(|group| {
        group.role == super::BunsetsuRole::Subj
            && group
                .atoms
                .iter()
                .any(|atom| atom.deprel == "nsubj" && atom.head == predicate.doc_tok_idx)
    });
    let offset = if let Some(subject) = subject {
        let subject = super::render_bunsetsu_np(subject, target);
        if !text.starts_with(&subject) || text[subject.len()..].starts_with(marker) {
            return;
        }
        subject.len()
    } else {
        if text.starts_with(marker) {
            return;
        }
        0
    };
    text.insert_str(offset, marker);
}

fn has_attached_indefinite_particle(body: &[Atom]) -> bool {
    body.windows(2).any(|pair| {
        !pair[0].is_locked
            && !pair[1].is_locked
            && matches!(pair[0].surface.as_str(), "何" | "誰" | "いつ" | "どこ")
            && pair[1].surface == "か"
            && pair[1].upos == Some(Upos::Part)
            && pair[1].deprel == "discourse"
            && pair[1].head == pair[0].doc_tok_idx
            && pair[0].span.end_char == pair[1].span.start_char
    })
}

fn has_locked_question_tail(body: &[Atom], text: &str, ctx: &ClauseDiscourseCtx) -> bool {
    let (Some(first), Some(last), Some(locks)) = (body.first(), body.last(), ctx.source_locks)
    else {
        return false;
    };
    locks.locks.iter().any(|lock| {
        lock.source_span.start_char >= first.span.start_char
            && lock.source_span.end_char <= last.span.end_char
            && lock.replacement.ends_with('嗎')
            && text.ends_with(&lock.placeholder)
    })
}

fn render_demonstrative_equipment_subject(
    body: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    target: TargetVariant,
    text: &str,
) -> Option<String> {
    let (current_subject, target_subject) =
        demonstrative_equipment_subject(body, doc, sentence_idx, target)?;
    let rest = text.strip_prefix(&current_subject)?;
    Some(format!("{target_subject}{rest}"))
}

fn demonstrative_equipment_subject(
    body: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    target: TargetVariant,
) -> Option<(String, String)> {
    if target != TargetVariant::ZhHant || body.iter().any(|atom| atom.is_locked) {
        return None;
    }
    let groups = super::group_into_bunsetsus(body, doc, sentence_idx);
    let subject = groups
        .iter()
        .find(|group| group.role == super::BunsetsuRole::Subj)?;
    let noun = subject.atoms.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Noun)
            && equipment_target_noun(&atom.surface).is_some()
    })?;
    let demonstrative = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Det)
            && atom.head == noun.doc_tok_idx
            && atom.span.end_char == noun.span.start_char
    })?;
    let deictic = super::attached_demonstrative(demonstrative, noun)?;
    let modifier_groups = groups
        .iter()
        .filter(|group| {
            group.atoms.iter().any(|atom| {
                !atom.is_locked
                    && atom.head == noun.doc_tok_idx
                    && matches!(atom.deprel.as_str(), "amod" | "compound" | "nmod")
            })
        })
        .collect::<Vec<_>>();
    if modifier_groups
        .iter()
        .any(|group| group.atoms.iter().any(|atom| atom.is_locked))
    {
        return None;
    }
    let subject_text = super::render_bunsetsu_np(subject, target);
    let current_subject = format!("{deictic}{subject_text}");
    let mut modifiers = modifier_groups
        .iter()
        .filter_map(|group| {
            let atom = group.atoms.iter().find(|atom| {
                atom.head == noun.doc_tok_idx
                    && matches!(atom.deprel.as_str(), "amod" | "compound" | "nmod")
            })?;
            Some((
                atom.span.start_char,
                super::render_bunsetsu_np(group, target),
            ))
        })
        .collect::<Vec<_>>();
    modifiers.sort_by_key(|(start, _)| *start);
    let modifier_text = modifiers
        .into_iter()
        .map(|(_, rendered)| rendered)
        .collect::<String>();
    let noun_text = equipment_target_noun(&noun.surface)?;
    let target_subject = format!("{deictic}台{modifier_text}{noun_text}");
    Some((current_subject, target_subject))
}

fn render_equipment_existential(
    body: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    target: TargetVariant,
) -> Option<String> {
    let (_, topic) = demonstrative_equipment_subject(body, doc, sentence_idx, target)?;
    let [what, ka] = body.windows(2).find_map(|pair| {
        (!pair[0].is_locked
            && !pair[1].is_locked
            && pair[0].surface == "何"
            && pair[0].upos == Some(Upos::Pron)
            && pair[1].surface == "か"
            && pair[1].upos == Some(Upos::Part)
            && pair[1].deprel == "discourse"
            && pair[1].head == pair[0].doc_tok_idx
            && pair[0].span.end_char == pair[1].span.start_char)
            .then_some([&pair[0], &pair[1]])
    })?;
    let predicate = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Verb)
            && matches!(atom.surface.as_str(), "ある" | "有る")
            && matches!(atom.deprel.as_str(), "root" | "advcl")
    })?;
    if body.iter().any(|atom| {
        !atom.is_locked
            && atom.head == predicate.doc_tok_idx
            && matches!(
                atom.surface.as_str(),
                "ない" | "なかっ" | "なかった" | "ず" | "ぬ"
            )
    }) {
        return None;
    }
    let attribute = body.iter().find(|atom| {
        !atom.is_locked
            && atom.span.start_char >= ka.span.end_char
            && matches!(atom.upos, Some(Upos::Noun | Upos::Adj))
            && body.iter().any(|case| {
                !case.is_locked
                    && case.surface == "が"
                    && case.upos == Some(Upos::Adp)
                    && case.deprel == "case"
                    && case.head == atom.doc_tok_idx
            })
    })?;
    if !body.iter().any(|atom| {
        !atom.is_locked
            && atom.surface == "が"
            && atom.upos == Some(Upos::Adp)
            && atom.deprel == "case"
            && atom.head == attribute.doc_tok_idx
    }) {
        return None;
    }
    let groups = super::group_into_bunsetsus(body, doc, sentence_idx);
    let group = groups.iter().find(|group| {
        group
            .atoms
            .iter()
            .any(|atom| atom.doc_tok_idx == attribute.doc_tok_idx)
    })?;
    let mut attribute_text = if attribute.upos == Some(Upos::Adj) {
        super::translate_single_ja_term(
            &attribute.surface,
            attribute.lemma.as_deref(),
            attribute.upos,
        )
    } else {
        super::render_bunsetsu_np(group, target)
    };
    if attribute.upos == Some(Upos::Adj)
        && let Some(nominal) = attribute_text.strip_suffix('的')
    {
        attribute_text = nominal.to_owned();
    }
    if attribute_text.is_empty() {
        return None;
    }
    let topic_id = body
        .iter()
        .find(|atom| {
            !atom.is_locked
                && atom.upos == Some(Upos::Noun)
                && equipment_target_noun(&atom.surface).is_some()
        })?
        .doc_tok_idx;
    let all_content_accounted = body.iter().all(|atom| {
        atom.doc_tok_idx == attribute.doc_tok_idx
            || atom.doc_tok_idx == what.doc_tok_idx
            || atom.doc_tok_idx == ka.doc_tok_idx
            || atom.doc_tok_idx == predicate.doc_tok_idx
            || atom.head == attribute.doc_tok_idx
                && matches!(atom.deprel.as_str(), "compound" | "amod" | "nmod" | "case")
            || atom.doc_tok_idx == topic_id
            || atom.head == topic_id && matches!(atom.deprel.as_str(), "det" | "case")
    });
    all_content_accounted.then(|| format!("{topic}有什麼{attribute_text}"))
}

fn equipment_target_noun(source: &str) -> Option<&'static str> {
    match source {
        "機械" | "機器" => Some("機器"),
        "装置" => Some("裝置"),
        "設備" => Some("設備"),
        _ => None,
    }
}

fn render_locative_indefinite(
    body: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    target: TargetVariant,
) -> Option<String> {
    if target != TargetVariant::ZhHant || body.iter().any(|atom| atom.is_locked) {
        return None;
    }
    let [indefinite, ka] = body.windows(2).find_map(|pair| {
        (pair[0].surface == "何"
            && pair[0].upos == Some(Upos::Pron)
            && pair[1].surface == "か"
            && pair[1].upos == Some(Upos::Part)
            && pair[1].deprel == "discourse"
            && pair[1].head == pair[0].doc_tok_idx
            && pair[0].span.end_char == pair[1].span.start_char)
            .then_some([&pair[0], &pair[1]])
    })?;
    let aspect = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Verb)
            && matches!(atom.deprel.as_str(), "root" | "advcl")
            && matches!(atom.surface.as_str(), "いる" | "いた" | "ある" | "あった")
    })?;
    let action = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Verb)
            && atom.deprel == "advcl"
            && atom.head == aspect.doc_tok_idx
            && matches!(atom.lemma.as_deref(), Some("入る" | "置く"))
    })?;
    if !body.iter().any(|atom| {
        !atom.is_locked
            && atom.surface == "て"
            && atom.deprel == "mark"
            && atom.head == action.doc_tok_idx
    }) {
        return None;
    }
    let container = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Noun)
            && atom.deprel == "nsubj"
            && atom.head == action.doc_tok_idx
            && body.iter().any(|case| {
                !case.is_locked
                    && matches!(case.surface.as_str(), "に" | "は")
                    && case.deprel == "case"
                    && case.head == atom.doc_tok_idx
            })
    })?;
    if indefinite.head != action.doc_tok_idx && indefinite.head != aspect.doc_tok_idx {
        return None;
    }
    let groups = super::group_into_bunsetsus(body, doc, sentence_idx);
    let mut place_parts = groups
        .iter()
        .filter_map(|group| {
            let member = group.atoms.iter().find(|atom| {
                atom.doc_tok_idx == container.doc_tok_idx
                    || atom.head == container.doc_tok_idx
                        && matches!(atom.deprel.as_str(), "det" | "amod" | "compound" | "nmod")
            })?;
            let rendered = if member.doc_tok_idx == container.doc_tok_idx {
                let noun = super::translate_single_ja_term(
                    &member.surface,
                    member.lemma.as_deref(),
                    member.upos,
                );
                super::standalone_noun(&noun).to_owned()
            } else {
                super::render_bunsetsu_np(group, target)
            };
            Some((group.atoms.first()?.span.start_char, rendered))
        })
        .collect::<Vec<_>>();
    place_parts.sort_by_key(|(start, _)| *start);
    place_parts.dedup_by_key(|(start, _)| *start);
    let place = place_parts
        .into_iter()
        .map(|(_, part)| part)
        .collect::<String>();
    let indefinite_group = groups.iter().find(|group| {
        group
            .atoms
            .iter()
            .any(|atom| atom.doc_tok_idx == indefinite.doc_tok_idx)
    })?;
    let indefinite_text = super::render_bunsetsu_np(indefinite_group, target);
    if place.is_empty() || indefinite_text.is_empty() {
        return None;
    }
    let allowed = body.iter().all(|atom| {
        atom.doc_tok_idx == container.doc_tok_idx
            || atom.head == container.doc_tok_idx
                && matches!(
                    atom.deprel.as_str(),
                    "det" | "amod" | "compound" | "nmod" | "case"
                )
            || atom.doc_tok_idx == indefinite.doc_tok_idx
            || atom.doc_tok_idx == ka.doc_tok_idx
            || atom.doc_tok_idx == action.doc_tok_idx
            || atom.doc_tok_idx == aspect.doc_tok_idx
            || atom.deprel == "mark" && atom.head == action.doc_tok_idx
    });
    if !allowed {
        return None;
    }
    let verb = if matches!(action.lemma.as_deref(), Some("置く")) {
        "放著"
    } else {
        "有"
    };
    let past = matches!(aspect.surface.as_str(), "いた" | "あった");
    Some(if past {
        format!("{place}裡曾經{verb}{indefinite_text}")
    } else {
        format!("{place}裡{verb}{indefinite_text}")
    })
}

fn add_nominal_predicate_copula(
    body: &[Atom],
    doc: &Document,
    sentence_idx: usize,
    target: TargetVariant,
    text: &str,
) -> Option<String> {
    if target != TargetVariant::ZhHant {
        return None;
    }
    if body.iter().any(|atom| {
        !atom.is_locked
            && atom.deprel == "root"
            && matches!(atom.upos, Some(Upos::Verb | Upos::Adj))
    }) || body.iter().any(|atom| {
        !atom.is_locked
            && (matches!(
                atom.surface.as_str(),
                "ない" | "なかっ" | "なかった" | "ではない" | "じゃない"
            ) || atom.lemma.as_deref() == Some("ない"))
    }) {
        return None;
    }

    let groups = super::group_into_bunsetsus(body, doc, sentence_idx);
    let predicate = body.iter().find(|atom| {
        (atom.is_locked || matches!(atom.upos, Some(Upos::Noun | Upos::Propn)))
            && matches!(atom.deprel.as_str(), "root" | "obl")
    })?;
    if predicate.is_locked
        && !body.iter().any(|atom| {
            !atom.is_locked
                && matches!(atom.surface.as_str(), "な" | "の")
                && atom.head == predicate.doc_tok_idx
                && atom.span.start_char >= predicate.span.end_char
        })
    {
        return None;
    }
    let mut subjects = groups
        .iter()
        .filter(|group| group.role == super::BunsetsuRole::Subj);
    let subject = subjects.next();
    if subjects.next().is_some() {
        return None;
    }
    let mut rendered = text.to_owned();
    if let Some(subject) = subject {
        let subject_text = super::render_bunsetsu_np(subject, target);
        let rest = rendered.strip_prefix(&subject_text)?;
        if rest.starts_with("是") || rest.starts_with("不是") {
            return Some(rendered);
        }
        rendered.insert(subject_text.len(), '是');
    } else if !rendered.starts_with("是") && !rendered.starts_with("不是") {
        rendered.insert(0, '是');
    }
    Some(rendered)
}

fn render_dative_talk_question(
    body: &[Atom],
    ctx: &ClauseDiscourseCtx,
    target: TargetVariant,
    question_particle: bool,
    written_question: bool,
) -> Option<String> {
    if target != TargetVariant::ZhHant
        || !ctx.inside_quote
        || question_particle
        || !written_question
        || body.len() != 5
        || body.iter().any(|atom| atom.is_locked)
    {
        return None;
    }
    let talk = body.iter().find(|atom| {
        !atom.is_locked
            && atom.surface == "話"
            && atom.upos == Some(Upos::Noun)
            && atom.deprel == "nsubj"
    })?;
    let predicate = body.iter().find(|atom| {
        !atom.is_locked
            && ((atom.upos == Some(Upos::Verb) && atom.lemma.as_deref() == Some("ある"))
                || matches!(atom.surface.as_str(), "ある" | "有る")
                || (atom.upos == Some(Upos::Adj)
                    && (matches!(atom.lemma.as_deref(), Some("ない" | "無い"))
                        || matches!(atom.surface.as_str(), "ない" | "無い"))))
            && atom.doc_tok_idx == talk.head
    })?;
    if !body.iter().any(|atom| {
        !atom.is_locked
            && atom.surface == "が"
            && atom.upos == Some(Upos::Adp)
            && atom.deprel == "case"
            && atom.head == talk.doc_tok_idx
    }) {
        return None;
    }
    let recipient = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Pron)
            && atom.deprel == "obl"
            && atom.head == predicate.doc_tok_idx
            && matches!(
                atom.surface.as_str(),
                "私" | "わたし" | "僕" | "ぼく" | "俺" | "おれ" | "彼" | "彼女"
            )
            && body.iter().any(|case| {
                !case.is_locked
                    && case.surface == "に"
                    && case.upos == Some(Upos::Adp)
                    && case.deprel == "case"
                    && case.head == atom.doc_tok_idx
            })
    })?;
    if body.iter().any(|atom| {
        !atom.is_locked
            && atom.deprel == "nsubj"
            && atom.doc_tok_idx != talk.doc_tok_idx
            && atom.head == predicate.doc_tok_idx
    }) {
        return None;
    }
    let recipient_zh = match recipient.surface.as_str() {
        "私" | "わたし" | "僕" | "ぼく" | "俺" | "おれ" => "我",
        "彼" => "他",
        "彼女" => "她",
        _ => return None,
    };
    let negative = matches!(predicate.lemma.as_deref(), Some("ない" | "無い"))
        || matches!(predicate.surface.as_str(), "ない" | "無い")
        || body.iter().any(|atom| {
            !atom.is_locked
                && atom.head == predicate.doc_tok_idx
                && (matches!(atom.surface.as_str(), "ない" | "なかっ" | "ず" | "ぬ")
                    || atom.lemma.as_deref() == Some("ない"))
        });
    Some(if negative {
        format!("你沒有話要跟{recipient_zh}說")
    } else {
        format!("你有話要跟{recipient_zh}說")
    })
}

fn render_demonstrative_kind_question(
    body: &[Atom],
    target: TargetVariant,
    question_particle: bool,
) -> Option<String> {
    if target != TargetVariant::ZhHant
        || !question_particle
        || body.iter().any(|atom| atom.is_locked)
    {
        return None;
    }
    let demonstrative = body.iter().find(|atom| {
        !atom.is_locked
            && matches!(atom.surface.as_str(), "あれ" | "それ" | "これ")
            && body.iter().any(|topic| {
                !topic.is_locked
                    && topic.surface == "は"
                    && topic.head == atom.doc_tok_idx
                    && atom.span.end_char == topic.span.start_char
            })
    })?;
    let unknown = body.iter().find(|atom| {
        !atom.is_locked
            && atom.surface == "何"
            && atom.upos == Some(Upos::Pron)
            && atom.deprel == "nmod"
    })?;
    let indefinite = body.iter().find(|atom| {
        !atom.is_locked
            && atom.surface == "か"
            && atom.upos == Some(Upos::Part)
            && atom.deprel == "discourse"
            && atom.head == unknown.doc_tok_idx
            && atom.span.start_char == unknown.span.end_char
    })?;
    let genitive = body.iter().find(|atom| {
        !atom.is_locked
            && atom.surface == "の"
            && atom.upos == Some(Upos::Adp)
            && atom.deprel == "case"
            && atom.head == unknown.doc_tok_idx
            && atom.span.start_char == indefinite.span.end_char
    })?;
    let noun = body.iter().find(|atom| {
        !atom.is_locked
            && atom.upos == Some(Upos::Noun)
            && (atom.deprel == "root" || atom.deprel == "nsubj" && atom.head.is_some())
            && atom.span.start_char == genitive.span.end_char
    })?;
    let other_content = body.iter().any(|atom| {
        atom.span.start_char != demonstrative.span.start_char
            && atom.span.start_char != unknown.span.start_char
            && atom.span.start_char != indefinite.span.start_char
            && atom.span.start_char != genitive.span.start_char
            && atom.span.start_char != noun.span.start_char
            && !matches!(atom.surface.as_str(), "は" | "が" | "だ")
            && !super::is_punct_atom(atom)
    });
    if other_content {
        return None;
    }
    let subject = match demonstrative.surface.as_str() {
        "これ" => "這",
        _ => "那",
    };
    let noun = super::translate_single_ja_term(&noun.surface, noun.lemma.as_deref(), noun.upos);
    Some(format!("{subject}是什麼{noun}"))
}
