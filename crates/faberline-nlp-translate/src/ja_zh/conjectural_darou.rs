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

    let mut body_end = content
        .iter()
        .rposition(|atom| atom.span.end_char <= suffix_start)?
        + 1;
    let body = &content[..body_end];
    if !body.iter().any(|atom| {
        !atom.is_locked
            && (matches!(atom.upos, Some(Upos::Verb | Upos::Adj))
                || atom.deprel == "root" && atom.upos == Some(Upos::Noun))
    }) {
        return None;
    }

    let body_end_char = body.last()?.span.end_char;
    if body_end_char < suffix_start {
        return None;
    }
    // `の` in these sentence-final forms belongs to the explanatory modal.
    if matches!(suffix, "のだろう" | "のでしょう") {
        body_end = content
            .iter()
            .rposition(|atom| atom.span.end_char <= suffix_start)?
            + 1;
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
    let wh_question = content[..body_end].iter().any(|atom| {
        !atom.is_locked
            && matches!(
                atom.surface.as_str(),
                "いつ" | "何時" | "なぜ" | "どうして" | "どこ" | "誰" | "どれ"
            )
    });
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
    if let Some(rephrased) =
        render_dative_talk_question(body, ctx, target, question_particle, written_question)
    {
        text = rephrased;
    }
    if let Some(rephrased) = render_demonstrative_kind_question(body, target, question_particle) {
        text = rephrased;
    }
    if question_particle {
        if text.ends_with('嗎') {
            text.pop();
        }
        if !wh_question {
            text.push('嗎');
        }
    } else if written_question {
        text.push('吧');
    } else {
        text.insert_str(0, "大概");
        text.push('吧');
    }
    Some((text, subject_only))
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
