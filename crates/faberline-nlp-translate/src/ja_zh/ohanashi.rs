//! Contextual readings for nominal お話.
use super::{
    Atom, ClauseAlignment, Document, Span, SpanLockTable, Upos, is_person_like_atom,
    normalized_sentence_atoms, translate_single_ja_term, verb_sense::reading,
};

const PREFIX: &str = "__ja_ohanashi:";
pub(super) const CONVERSE: &str = "__ja_ohanashi_converse";
pub(super) const LATER: &str = "__ja_ohanashi_later";
const SPOKEN_CONTENT: &str = "spoken_content";
const EXPLAINED_SCHEDULE: &str = "__ja_ohanashi_explained_schedule";

// Merge only a visibly marked nominal, preserving the original head token.
pub(super) fn normalize(atoms: &mut Vec<Atom>) {
    if protected(atoms) {
        return;
    }
    let mut i = 0;
    while i + 2 < atoms.len() {
        let prefix = &atoms[i];
        let head = &atoms[i + 1];
        let marker = &atoms[i + 2];
        let nominal = match marker.upos {
            Some(Upos::Adp) if marker.deprel == "case" => {
                matches!(marker.surface.as_str(), "を" | "が" | "の")
                    || (marker.surface == "は"
                        && atoms
                            .get(i + 3)
                            .is_some_and(|a| matches!(a.surface.as_str(), "、" | "，")))
            }
            Some(Upos::Aux) => matches!(marker.surface.as_str(), "です" | "だ"),
            _ => false,
        };
        if prefix.surface != "お"
            || prefix.upos != Some(Upos::Intj)
            || head.surface != "話"
            || !matches!(head.upos, Some(Upos::Noun | Upos::Verb))
            || prefix.doc_tok_idx.is_none()
            || head.doc_tok_idx.is_none()
            || (marker.head != prefix.doc_tok_idx && marker.head != head.doc_tok_idx)
            || prefix.span.end_char != head.span.start_char
            || head.span.end_char != marker.span.start_char
            || !nominal
        {
            i += 1;
            continue;
        }
        let old = prefix.doc_tok_idx;
        let mut joined = head.clone();
        joined.surface = "お話".to_owned();
        joined.span.start_char = prefix.span.start_char;
        joined.upos = Some(Upos::Noun);
        joined.lemma = None;
        let new = joined.doc_tok_idx;
        atoms.splice(i..=i + 1, [joined]);
        for atom in atoms.iter_mut() {
            if old.is_some() && atom.head == old {
                atom.head = new;
            }
        }
        i += 1;
    }
}

fn protected(atoms: &[Atom]) -> bool {
    atoms.iter().any(|a| {
        a.is_locked
            || matches!(
                a.surface.as_str(),
                "「" | "」" | "『" | "』" | "\"" | "“" | "”"
            )
    })
}

fn like(a: &Atom, words: &[&str]) -> bool {
    words.contains(&a.surface.as_str()) || a.lemma.as_deref().is_some_and(|l| words.contains(&l))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reading {
    Story,
    Explanation,
}

fn belongs_to(atom: &Atom, head: &Atom) -> bool {
    head.doc_tok_idx.is_some() && atom.head == head.doc_tok_idx
}

fn copula(atom: &Atom, head: &Atom) -> bool {
    atom.upos == Some(Upos::Aux)
        && matches!(atom.surface.as_str(), "です" | "だ")
        && belongs_to(atom, head)
}

fn opening_topic(atoms: &[Atom]) -> Option<&[Atom]> {
    let [topic @ .., modifier, noun, ending, punctuation] = atoms else {
        return None;
    };
    let head = topic.last()?;
    (noun.surface == "お話"
        && noun.upos == Some(Upos::Noun)
        && noun.deprel == "root"
        && modifier.surface == "の"
        && modifier.deprel == "case"
        && belongs_to(modifier, head)
        && head.deprel == "nmod"
        && belongs_to(head, noun)
        && topic
            .iter()
            .all(|token| matches!(token.upos, Some(Upos::Noun | Upos::Propn)))
        && topic
            .windows(2)
            .all(|pair| pair[0].deprel == "compound" && belongs_to(&pair[0], &pair[1]))
        && copula(ending, noun)
        && matches!(punctuation.surface.as_str(), "。" | "！" | "!"))
    .then_some(topic)
}

fn positive_root(atoms: &[Atom]) -> Option<&Atom> {
    let root = atoms.iter().find(|atom| atom.deprel == "root")?;
    (!protected(atoms)
        && !atoms.iter().any(|atom| {
            matches!(atom.surface.as_str(), "？" | "?" | "別" | "別の" | "別な")
                || (belongs_to(atom, root)
                    && atom.upos == Some(Upos::Aux)
                    && like(atom, &["ない", "ぬ", "ず", "ません", "ん"]))
        }))
    .then_some(root)
}

fn same_topic(words: &[Atom], topic: &[Atom]) -> bool {
    words.iter().zip(topic).all(|(a, b)| a.surface == b.surface)
}

fn topic_link<'a>(atoms: &'a [Atom], topic: &[Atom], object: &Atom) -> Option<&'a Atom> {
    atoms.windows(topic.len() + 1).find_map(|candidate| {
        let (modifier, words) = candidate.split_last()?;
        let head = words.last()?;
        (modifier.surface == "の"
            && modifier.deprel == "case"
            && belongs_to(modifier, head)
            && head.deprel == "nmod"
            && belongs_to(head, object)
            && same_topic(words, topic))
        .then_some(head)
    })
}

fn linked_object(
    atoms: &[Atom],
    topic: &[Atom],
    root: &Atom,
    accept: impl Fn(&Atom) -> bool,
) -> bool {
    atoms.iter().any(|object| {
        object.deprel == "obj"
            && belongs_to(object, root)
            && accept(object)
            && topic_link(atoms, topic, object).is_some()
    })
}

fn animal_story_theme(theme: &Atom) -> bool {
    // A short list of literal common nouns. An unidentified or explanatory
    // book subject cannot establish a narrative from storytime alone.
    theme.upos == Some(Upos::Noun)
        && matches!(
            theme.surface.as_str(),
            "うさぎ"
                | "ウサギ"
                | "兎"
                | "兔"
                | "犬"
                | "猫"
                | "狐"
                | "キツネ"
                | "鳥"
                | "小鳥"
                | "馬"
        )
}

fn storytime_topic_matches(topic: &[Atom], theme: &Atom) -> bool {
    matches!(topic, [topic] if topic.surface == "動物" || topic.surface == theme.surface)
        && animal_story_theme(theme)
}

fn prior_opening_cue(atoms: &[Atom], topic: &[Atom], same_paragraph: bool) -> Option<Reading> {
    let root = positive_root(atoms)?;
    if like(root, &["説明", "説明する", "説明し"]) && linked_object(atoms, topic, root, |_| true)
    {
        Some(Reading::Explanation)
    } else if (reading::is_completed_reading(atoms)
        && linked_object(atoms, topic, root, |atom| like(atom, &["物語", "童話"])))
        || (same_paragraph
            && reading::completed_storytime(atoms)
                .and_then(|event| event.theme)
                .is_some_and(|theme| storytime_topic_matches(topic, theme)))
    {
        Some(Reading::Story)
    } else {
        None
    }
}

fn explanation_setting(atoms: &[Atom]) -> Option<&[Atom]> {
    let (this, noun, from, marker, rest) = match atoms {
        [this, noun, from, marker, rest @ ..] if noun.surface == "お話" => {
            (this, noun, from, marker, rest)
        }
        [this, prefix, noun, from, marker, rest @ ..]
            if prefix.surface == "お"
                && noun.surface == "話"
                && prefix.span.end_char == noun.span.start_char =>
        {
            (this, noun, from, marker, rest)
        }
        _ => return None,
    };
    (this.surface == "この"
        && belongs_to(this, noun)
        && linked_case(from, noun, "で")
        && linked_case(marker, noun, "は"))
    .then_some(rest)
}

fn following_opening_cue(atoms: &[Atom], topic: &[Atom], adjacent: bool) -> Option<Reading> {
    let root = positive_root(atoms)?;
    // The demonstrative needs a topic match as well as an adjacent sentence.
    // Otherwise it could introduce a different subject.
    let this_subject = adjacent
        && matches!(atoms, [this, marker, ..]
        if this.surface == "これ" && marker.surface == "は" && belongs_to(marker, this));
    let refers_back = this_subject
        && atoms
            .windows(topic.len())
            .any(|words| same_topic(words, topic));
    let story_about_this_topic = topic_link(atoms, topic, root).is_some_and(|head| {
        atoms
            .iter()
            .any(|atom| atom.surface == "この" && belongs_to(atom, head))
            && atoms
                .iter()
                .filter(|atom| atom.deprel == "nsubj" && belongs_to(atom, root))
                .all(|atom| like(atom, &["絵本", "本", "読み物"]))
    });
    if like(root, &["物語", "童話"])
        && atoms.iter().any(|atom| copula(atom, root))
        && (refers_back || story_about_this_topic)
    {
        return Some(Reading::Story);
    }
    (explanation_setting(atoms).is_some()
        && like(root, &["説明", "説明する", "説明し"])
        && linked_object(atoms, topic, root, |_| true))
    .then_some(Reading::Explanation)
}

pub(super) fn render_opening(
    atoms: &[Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
    locks: &SpanLockTable,
) -> Option<String> {
    let topic = opening_topic(atoms)?;
    if protected(atoms) {
        return None;
    }
    let sentences = &doc.segmentation.sentences;
    let sentence_atoms = |index: usize| {
        let start = doc.tokens.partition_point(|token| token.sentence < index);
        let end = doc.tokens.partition_point(|token| token.sentence <= index);
        let tokens: Vec<_> = doc.tokens[start..end].iter().collect();
        normalized_sentence_atoms(index, chars, doc, &tokens, locks)
    };
    let continuous = |before: usize, after: usize| {
        sentences.get(after).is_some_and(|next| {
            let prior = &sentences[before];
            if prior.paragraph == next.paragraph {
                return true;
            }
            // Japanese sentence-final punctuation also splits wrapped lines
            // into analysis paragraphs. A lone, unindented LF or CRLF is
            // still a continuation for explicitly linked discourse.
            let gap = &chars[prior.span.end_char..next.span.start_char];
            let gap = gap.strip_prefix(&['\r']).unwrap_or(gap);
            gap == ['\n']
        })
    };
    let mut reading = sentence
        .checked_sub(1)
        .filter(|&index| continuous(index, sentence))
        .and_then(|index| {
            prior_opening_cue(
                &sentence_atoms(index),
                topic,
                sentences[index].paragraph == sentences[sentence].paragraph,
            )
        });
    for next in (sentence + 1..=sentence + 3).take_while(|&index| continuous(index - 1, index)) {
        let mut context = sentence_atoms(next);
        normalize(&mut context);
        if opening_topic(&context).is_some() {
            break;
        }
        if let Some(cue) = following_opening_cue(&context, topic, next == sentence + 1) {
            if reading.is_some_and(|previous| previous != cue) {
                reading = None;
                break;
            }
            reading = Some(cue);
        }
    }
    let target: String = topic
        .iter()
        .map(|atom| translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos))
        .collect();
    let punctuation = if atoms.last()?.surface == "。" {
        "。"
    } else {
        "！"
    };
    Some(match reading {
        Some(Reading::Story) => format!("這是一則關於{target}的故事{punctuation}"),
        Some(Reading::Explanation) => format!("這是關於{target}的說明{punctuation}"),
        None => format!("這是關於{target}的內容{punctuation}"),
    })
}

fn story_goal(atoms: &[Atom], topic: &Atom) -> Option<String> {
    let [destination @ .., object, aim, actor] = atoms else {
        return None;
    };
    let head = destination.last()?;
    if topic.surface != "これ"
        || topic.deprel != "nsubj"
        || !belongs_to(topic, aim)
        || aim.upos != Some(Upos::Verb)
        || aim.deprel != "acl"
        || !like(aim, &["目指す"])
        || !belongs_to(aim, actor)
        || !matches!(actor.upos, Some(Upos::Noun | Upos::Propn))
        || head.deprel != "obj"
        || !belongs_to(head, aim)
        || object.surface != "を"
        || object.deprel != "case"
        || !belongs_to(object, head)
    {
        return None;
    }
    // A known noun can use its gloss. A split, all-Han destination is one
    // written unit here. Its internal pieces may get stray adverb analyses.
    let place = if let [noun] = destination {
        if !matches!(noun.upos, Some(Upos::Noun | Upos::Propn)) {
            return None;
        }
        translate_single_ja_term(&noun.surface, noun.lemma.as_deref(), noun.upos)
    } else {
        if !destination.iter().all(|atom| {
            matches!(atom.upos, Some(Upos::Noun | Upos::Propn | Upos::Adv))
                && (belongs_to(atom, aim) || belongs_to(atom, head))
                && atom.surface.chars().all(super::is_han)
        }) {
            return None;
        }
        let written: String = destination
            .iter()
            .map(|atom| atom.surface.as_str())
            .collect();
        translate_single_ja_term(&written, None, Some(Upos::Noun))
    };
    let actor = translate_single_ja_term(&actor.surface, actor.lemma.as_deref(), actor.upos);
    Some(format!("以{place}為目標的{actor}的"))
}

fn current_book_story(left: &[Atom], owner: &[Atom], story: &Atom) -> Option<(String, String)> {
    let [now, read, connective, ongoing, book] = left else {
        return None;
    };
    let [pointer, theme] = owner else {
        return None;
    };
    if !(now.surface == "今"
        && belongs_to(now, read)
        && like(read, &["読む"])
        && read.upos == Some(Upos::Verb)
        && read.deprel == "advcl"
        && belongs_to(read, ongoing)
        && like(connective, &["て"])
        && connective.deprel == "mark"
        && belongs_to(connective, read)
        && ongoing.surface == "いる"
        && ongoing.deprel == "acl"
        && belongs_to(ongoing, book)
        && like(book, &["絵本", "本", "読み物"])
        && book.upos == Some(Upos::Noun)
        && book.deprel == "nsubj"
        && belongs_to(book, story)
        && theme.upos == Some(Upos::Noun))
    {
        return None;
    }
    let pointer = demonstrative(pointer, theme)?;
    let book = translate_single_ja_term(&book.surface, book.lemma.as_deref(), book.upos);
    let name = translate_single_ja_term(&theme.surface, theme.lemma.as_deref(), theme.upos);
    let classifier = if theme.surface == "動物" || animal_story_theme(theme) {
        "隻"
    } else {
        super::demonstrative_classifier(&name, theme, Some(super::TargetVariant::ZhHant))
    };
    (!book.is_empty() && !name.is_empty() && !classifier.is_empty()).then(|| {
        (
            format!("現在正在讀的{book}，"),
            format!("是關於{pointer}{classifier}{name}的"),
        )
    })
}

fn linked_case(marker: &Atom, noun: &Atom, surface: &str) -> bool {
    marker.surface == surface && marker.deprel == "case" && belongs_to(marker, noun)
}

fn render_story(left: &[Atom], right: &[Atom]) -> Option<(String, String)> {
    let [topic @ .., marker] = left else {
        return None;
    };
    let [owner @ .., genitive, story, ending, period] = right else {
        return None;
    };
    let subject = topic.last()?;
    let possessor = owner.last()?;
    if !linked_case(marker, subject, "は")
        || possessor.deprel != "nmod"
        || !belongs_to(possessor, story)
        || !linked_case(genitive, possessor, "の")
        || story.deprel != "root"
        || !like(story, &["物語", "童話"])
        || !copula(ending, story)
        || period.surface != "。"
    {
        return None;
    }
    let (text, relation) = match topic {
        [demonstrative] => ("這是".to_owned(), story_goal(owner, demonstrative)?),
        _ => current_book_story(topic, owner, story)?,
    };
    let story_word = if story.surface == "童話" {
        "童話"
    } else {
        "故事"
    };
    Some((text, format!("{relation}{story_word}。")))
}

fn demonstrative(pointer: &Atom, noun: &Atom) -> Option<&'static str> {
    if pointer.deprel != "det" || !belongs_to(pointer, noun) {
        return None;
    }
    match pointer.surface.as_str() {
        "この" => Some("這"),
        "その" | "あの" => Some("那"),
        _ => None,
    }
}

fn aid_classifier(noun: &Atom) -> Option<&'static str> {
    if noun.upos != Some(Upos::Noun) {
        return None;
    }
    match noun.surface.as_str() {
        "写真" | "図" | "図表" | "地図" => Some("張"),
        "絵" => Some("幅"),
        "資料" => Some("份"),
        _ => None,
    }
}

struct NameExplanation<'a> {
    prefix: &'a [Atom],
    verb: &'a Atom,
    object: String,
    past: bool,
}

fn name_explanation(atoms: &[Atom]) -> Option<NameExplanation<'_>> {
    let root = atoms.iter().position(|atom| atom.deprel == "root")?;
    let ([prefix @ .., owner, genitive, name, name_case], [explain, ending @ .., period]) =
        atoms.split_at(root)
    else {
        return None;
    };
    if period.surface != "。"
        || owner.upos != Some(Upos::Noun)
        || owner.deprel != "nmod"
        || !belongs_to(owner, name)
        || !linked_case(genitive, owner, "の")
        || name.surface != "名前"
        || name.deprel != "obj"
        || !belongs_to(name, explain)
        || !linked_case(name_case, name, "を")
        || !like(explain, &["説明する"])
        || !ending.iter().all(|atom| {
            atom.upos == Some(Upos::Aux) && atom.deprel == "aux" && belongs_to(atom, explain)
        })
    {
        return None;
    }
    let past = match ending {
        [] if explain.surface == "説明する" => false,
        [polite] if polite.surface == "ます" => false,
        [past] if past.surface == "た" => true,
        [polite, past] if polite.surface == "まし" && past.surface == "た" => true,
        _ => return None,
    };
    let noun = translate_single_ja_term(&owner.surface, owner.lemma.as_deref(), owner.upos);
    let (prefix, object) = if let [prefix @ .., pointer] = prefix
        && let Some(demonstrative) = demonstrative(pointer, owner)
    {
        let classifier = match owner.surface.as_str() {
            "動物" | "犬" | "猫" | "鳥" | "狐" => "隻",
            _ => super::demonstrative_classifier(&noun, owner, Some(super::TargetVariant::ZhHant)),
        };
        if classifier.is_empty() {
            return None;
        }
        (prefix, format!("{demonstrative}{classifier}{noun}的名字"))
    } else {
        (prefix, format!("{noun}的名字"))
    };
    Some(NameExplanation {
        prefix,
        verb: explain,
        object,
        past,
    })
}

fn render_explanation(left: &[Atom], right: &[Atom]) -> Option<(String, String)> {
    let explanation = name_explanation(right)?;
    if explanation_setting(left).is_some_and(<[Atom]>::is_empty) {
        return render_explanation_using_aid(explanation);
    }
    render_explanation_showing_aid(left, explanation)
}

fn render_explanation_using_aid(explanation: NameExplanation<'_>) -> Option<(String, String)> {
    let [pointer, aid, aid_case, use_aid, link @ ..] = explanation.prefix else {
        return None;
    };
    if !linked_case(aid_case, aid, "を")
        || aid.deprel != "obj"
        || !belongs_to(aid, use_aid)
        || use_aid.lemma.as_deref() != Some("使う")
        || !belongs_to(use_aid, explanation.verb)
    {
        return None;
    }
    let used = match link {
        [te] if te.surface == "て"
            && te.deprel == "mark"
            && use_aid.deprel == "advcl"
            && belongs_to(te, use_aid) =>
        {
            true
        }
        [zu, ni]
            if zu.surface == "ず"
                && zu.upos == Some(Upos::Aux)
                && zu.deprel == "aux"
                && use_aid.deprel == "obl"
                && belongs_to(zu, use_aid)
                && linked_case(ni, use_aid, "に") =>
        {
            false
        }
        _ => return None,
    };
    let pointer = demonstrative(pointer, aid)?;
    let unit = aid_classifier(aid)?;
    let aid = translate_single_ja_term(&aid.surface, aid.lemma.as_deref(), aid.upos);
    let aid = format!("{pointer}{unit}{aid}");
    let object = explanation.object;
    let text = match (used, explanation.past) {
        (true, false) => format!("會用{aid}說明{object}。"),
        (true, true) => format!("用{aid}說明了{object}。"),
        (false, false) => format!("會說明{object}，過程中不會用{aid}。"),
        (false, true) => format!("說明了{object}，過程中沒有用{aid}。"),
    };
    Some(("在這段介紹中，".to_owned(), text))
}

fn render_explanation_showing_aid(
    left: &[Atom],
    explanation: NameExplanation<'_>,
) -> Option<(String, String)> {
    if !explanation.prefix.is_empty() {
        return None;
    }
    let topic = left.iter().position(|atom| atom.surface == "は")?;
    let (actor, [topic, aid, object, predicate @ .., while_]) = left.split_at(topic) else {
        return None;
    };
    let head = actor.last()?;
    let show = predicate.last()?;
    let shows = match predicate {
        [verb] => verb.lemma.as_deref() == Some("見せる"),
        [look, stem] => {
            look.surface == "見"
                && stem.surface == "せ"
                && look.deprel == "obl"
                && belongs_to(look, stem)
        }
        _ => false,
    };
    if !linked_case(topic, head, "は")
        || !matches!(head.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron))
        || head.deprel != "nsubj"
        || (!belongs_to(head, show) && !belongs_to(head, explanation.verb))
        || !actor
            .windows(2)
            .all(|pair| pair[0].deprel == "compound" && belongs_to(&pair[0], &pair[1]))
        || !shows
        || show.upos != Some(Upos::Verb)
        || show.deprel != "advcl"
        || !belongs_to(show, explanation.verb)
        || !linked_case(object, aid, "を")
        || aid.deprel != "obj"
        || !belongs_to(aid, show)
        || while_.surface != "ながら"
        || while_.deprel != "mark"
        || !belongs_to(while_, show)
    {
        return None;
    }
    aid_classifier(aid)?;
    let actor: String = actor.iter().map(|atom| atom.surface.as_str()).collect();
    let actor = translate_single_ja_term(&actor, None, head.upos);
    let aid = translate_single_ja_term(&aid.surface, aid.lemma.as_deref(), aid.upos);
    let past = if explanation.past { "了" } else { "" };
    Some((
        format!("{actor}一邊展示{aid}，"),
        format!("一邊說明{past}{}。", explanation.object),
    ))
}

/// Recognize the split nominal 打ち合わせ as an attached event time.
pub(super) fn meeting_time_prefix(left: &[Atom], right: &[Atom]) -> Option<&'static str> {
    let (event, aux, no, time, case) = match left {
        [event, aux, no, time] => (event, aux, no, time, None),
        [event, aux, no, time, case] => (event, aux, no, time, Some(case)),
        _ => return None,
    };
    let root = right.iter().find(|atom| atom.deprel == "root")?;
    if protected(left)
        || event.surface != "打ち合わ"
        || event.lemma.as_deref() != Some("打ち合う")
        || event.deprel != "nmod"
        || event.doc_tok_idx.is_none()
        || !(belongs_to(event, time) || right.iter().any(|atom| belongs_to(event, atom)))
        || aux.surface != "せ"
        || aux.deprel != "aux"
        || !belongs_to(aux, event)
        || !linked_case(no, event, "の")
        || !left
            .windows(2)
            .all(|pair| pair[0].span.end_char == pair[1].span.start_char)
        || !(belongs_to(time, root)
            || right.iter().any(|atom| {
                atom.deprel == "advcl" && belongs_to(atom, root) && belongs_to(time, atom)
            }))
    {
        return None;
    }
    match (time.surface.as_str(), time.deprel.as_str(), case) {
        ("前", "obl", Some(case)) if linked_case(case, time, "に") => Some("會議前"),
        ("前", "advmod", None) => Some("會議前"),
        ("後", "advmod", None) | ("後に", "advmod", None) => Some("會議後"),
        ("後", "obl", Some(case)) if linked_case(case, time, "に") => Some("會議後"),
        _ => None,
    }
}

pub(super) fn event_time_prefix(left: &[Atom], right: &[Atom]) -> Option<&'static str> {
    let [event, genitive, after] = left else {
        return None;
    };
    let root = right.iter().find(|atom| atom.deprel == "root")?;
    if protected(left)
        || event.upos != Some(Upos::Noun)
        || event.deprel != "nmod"
        || !linked_case(genitive, event, "の")
        || !matches!(after.surface.as_str(), "あと" | "後")
        || after.upos != Some(Upos::Adv)
        || after.deprel != "advmod"
        || !belongs_to(after, root)
        || event.span.end_char != genitive.span.start_char
        || genitive.span.end_char != after.span.start_char
    {
        return None;
    }
    match event.surface.as_str() {
        "朝食" | "朝ご飯" => Some("早餐後"),
        "昼食" | "昼ご飯" => Some("午餐後"),
        "夕食" | "晩ご飯" => Some("晚餐後"),
        "相談" => Some("商量後"),
        "会議" => Some("開會後"),
        "授業" => Some("下課後"),
        _ => None,
    }
}

fn shared_talk_after_event(left: &[Atom], right: &[Atom]) -> Option<(String, String)> {
    let time = event_time_prefix(left, right)?;
    let [participants @ .., period] = right else {
        return None;
    };
    let root = participants.iter().position(|atom| atom.deprel == "root")?;
    let [partner, with, speaker, topic, matter @ .., about] = &participants[..root] else {
        return None;
    };
    let head = matter.last()?;
    let action = &participants[root];
    if period.surface != "。"
        || action.lemma.as_deref() != Some(CONVERSE)
        || !matches!(partner.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron))
        || !linked_case(with, partner, "と")
        || partner.deprel != "obl"
        || !belongs_to(partner, action)
        || speaker.upos != Some(Upos::Pron)
        || !linked_case(topic, speaker, "は")
        || speaker.deprel != "nsubj"
        || !belongs_to(speaker, action)
        || head.upos != Some(Upos::Noun)
        || head.deprel != "obl"
        || !linked_case(about, head, "について")
        || !belongs_to(head, action)
    {
        return None;
    }
    let term =
        |atom: &Atom| translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos);
    let noun = if head.surface == "予定" {
        "安排".to_owned()
    } else {
        term(head)
    };
    let subject = match matter {
        [_] => noun,
        [owner, genitive, _]
            if owner.upos == Some(Upos::Noun)
                && owner.deprel == "nmod"
                && linked_case(genitive, owner, "の")
                && belongs_to(owner, head) =>
        {
            format!("{}的{noun}", term(owner))
        }
        _ => return None,
    };
    let tail = &participants[root + 1..];
    let tense = match super::verb_sense::aspect(action, tail) {
        Some(super::verb_sense::Aspect::Plain) => "聊",
        Some(super::verb_sense::Aspect::Past) => "聊了",
        Some(super::verb_sense::Aspect::Continuing) => "正在聊",
        None => {
            if super::verb_sense::negative_past(action, tail)? {
                "沒有聊"
            } else {
                "不聊"
            }
        }
    };
    Some((
        format!("{time}，"),
        format!("{}和{}{tense}{subject}。", term(partner), term(speaker)),
    ))
}

pub(super) fn render_linked_clauses(
    atoms: &[Atom],
    locks: &SpanLockTable,
    sentence: usize,
    clauses: &[(usize, Span)],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let [(first, first_span), (second, second_span)] = clauses else {
        return None;
    };
    if !locks.is_empty()
        || protected(atoms)
        || atoms
            .windows(2)
            .any(|pair| pair[0].span.end_char != pair[1].span.start_char)
    {
        return None;
    }
    let split = atoms.partition_point(|atom| atom.span.end_char <= first_span.end_char);
    let (left, [comma, right @ ..]) = atoms.split_at(split) else {
        return None;
    };
    if left.first()?.span.start_char != first_span.start_char
        || left.last()?.span.end_char != first_span.end_char
        || right.first()?.span.start_char != second_span.start_char
        || right.last()?.span.end_char != second_span.end_char
        || comma.surface != "、"
    {
        return None;
    }
    let (mut text, rest) = render_story(left, right)
        .or_else(|| render_explanation(left, right))
        .or_else(|| reading::render_described_book(left, right))
        .or_else(|| shared_talk_after_event(left, right))?;
    let first_end = text.chars().count();
    text.push_str(&rest);
    let last_end = text.chars().count();
    Some((
        text,
        vec![
            ClauseAlignment {
                clause: *first,
                sentence,
                source_span: *first_span,
                target_span: Span {
                    start_char: 0,
                    end_char: first_end,
                },
            },
            ClauseAlignment {
                clause: *second,
                sentence,
                source_span: *second_span,
                target_span: Span {
                    start_char: first_end,
                    end_char: last_end,
                },
            },
        ],
    ))
}

fn nominal_before(atoms: &[Atom], particle: usize) -> Option<String> {
    let end = particle.checked_sub(1)?;
    let last = atoms.get(end)?;
    if !matches!(last.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron)) {
        return None;
    }
    let mut start = end;
    while start > 0
        && atoms[start - 1].head == atoms[start].doc_tok_idx
        && atoms[start - 1].deprel == "compound"
        && atoms[start - 1].span.end_char == atoms[start].span.start_char
    {
        start -= 1;
    }
    Some(
        atoms[start..=end]
            .iter()
            .map(|a| a.surface.as_str())
            .collect(),
    )
}

// In a long object phrase, the parser can attach the preceding marked
// subject to one of the object's nominal modifiers.
fn reaches_object(atoms: &[Atom], mut head: Option<usize>, object: &Atom) -> bool {
    for _ in atoms {
        let Some(index) = head else { return false };
        if Some(index) == object.doc_tok_idx {
            return true;
        }
        let Some(modifier) = atoms.iter().find(|atom| atom.doc_tok_idx == Some(index)) else {
            return false;
        };
        if !matches!(
            modifier.deprel.as_str(),
            "amod" | "det" | "compound" | "nmod"
        ) {
            return false;
        }
        head = modifier.head;
    }
    false
}

fn prior_reading(atoms: &[Atom], speaker: &str) -> Option<&'static str> {
    let predicate = positive_root(atoms)?;
    if predicate.upos != Some(Upos::Verb) {
        return None;
    }
    let predicate_token = predicate.doc_tok_idx?;
    let completed = reading::is_completed_reading(atoms);
    let storytime = reading::completed_storytime(atoms);
    let story_object = atoms.iter().find(|a| {
        ((completed && like(a, &["物語", "童話"]))
            || storytime.as_ref().is_some_and(|event| {
                event.book.doc_tok_idx == a.doc_tok_idx
                    && event.theme.is_some_and(animal_story_theme)
            }))
            && a.deprel == "obj"
            && a.head == Some(predicate_token)
    });
    let mut subjects = atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.deprel == "case" && matches!(a.surface.as_str(), "は" | "が"))
        .filter_map(|(i, a)| {
            let topic = atoms.get(i.checked_sub(1)?)?;
            let linked = topic.head == Some(predicate_token)
                || story_object.is_some_and(|object| {
                    topic.span.end_char <= object.span.start_char
                        && reaches_object(atoms, topic.head, object)
                });
            (linked && topic.deprel == "nsubj" && a.head == topic.doc_tok_idx)
                .then(|| nominal_before(atoms, i))
                .flatten()
        });
    if subjects.next().as_deref() != Some(speaker) || subjects.next().is_some() {
        return None;
    }
    let explanation = like(predicate, &["説明", "説明する", "説明し"])
        || (like(predicate, &["する", "し"])
            && atoms
                .iter()
                .any(|a| like(a, &["説明"]) && a.head == predicate.doc_tok_idx));
    match (story_object.is_some(), explanation) {
        (true, false) => Some("故事"),
        (false, true) => Some("說明"),
        _ => None,
    }
}

pub(super) fn bind(
    atoms: &mut [Atom],
    doc: &Document,
    sentence: usize,
    chars: &[char],
    locks: &SpanLockTable,
) {
    if protected(atoms) {
        return;
    }
    bind_explained_schedule(atoms);
    if !atoms.iter().any(|a| a.surface == "お話") {
        return;
    }
    let previous = sentence
        .checked_sub(1)
        .filter(|&p| {
            doc.segmentation.sentences[p].paragraph
                == doc.segmentation.sentences[sentence].paragraph
        })
        .map(|p| {
            let start = doc.tokens.partition_point(|token| token.sentence < p);
            let end = doc.tokens.partition_point(|token| token.sentence <= p);
            let tokens: Vec<_> = doc.tokens[start..end].iter().collect();
            normalized_sentence_atoms(p, chars, doc, &tokens, locks)
        });
    let readings: Vec<_> = atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            if a.surface != "お話" || a.upos != Some(Upos::Noun) || a.is_locked {
                return None;
            }
            let original = doc.tokens.get(a.doc_tok_idx?)?;
            let exact = original.span == a.span && original.upos == a.upos;
            let split = original.span.start_char == a.span.start_char + 1
                && original.span.end_char == a.span.end_char
                && chars.get(a.span.start_char) == Some(&'お');
            if !(exact || split)
                || !chars
                    .get(a.span.start_char..a.span.end_char)?
                    .iter()
                    .copied()
                    .eq(a.surface.chars())
            {
                return None;
            }
            let governor = atoms
                .iter()
                .find(|v| v.doc_tok_idx.is_some() && v.doc_tok_idx == a.head);
            let reciprocal = a.deprel == "obj"
                && governor.is_some_and(|v| {
                    like(v, &["する", "し"])
                        && atoms.iter().any(|peer| {
                            peer.head == v.doc_tok_idx
                                && peer.deprel == "obl"
                                && atoms.iter().any(|case| {
                                    case.head == peer.doc_tok_idx && case.surface == "と"
                                })
                        })
                });
            let speaker = i
                .checked_sub(1)
                .filter(|&j| atoms[j].surface == "の")
                .and_then(|j| nominal_before(atoms, j));
            let spoken = a.deprel == "obj"
                && governor.is_some_and(|verb| like(verb, &["聞く", "聞き"]))
                && matches!(&atoms[..i], [.., person, no]
                    if person.deprel == "nmod"
                        && belongs_to(person, a)
                        && linked_case(no, person, "の")
                        && (is_person_like_atom(person)
                            || person.upos == Some(Upos::Noun) && person.surface.ends_with('者')));
            let reading = if reciprocal {
                "交談"
            } else {
                speaker
                    .as_deref()
                    .and_then(|s| previous.as_deref().and_then(|p| prior_reading(p, s)))
                    .unwrap_or_else(|| {
                        if i > 0 && atoms[i - 1].surface == "その" {
                            "段內容"
                        } else if spoken {
                            SPOKEN_CONTENT
                        } else {
                            "內容"
                        }
                    })
            };
            Some((i, reading))
        })
        .collect();
    for (i, reading) in readings {
        atoms[i].lemma = Some(format!("{PREFIX}{reading}"));
    }
    if let Some(head) = atoms.iter().find_map(|a| {
        (a.lemma.as_deref() == Some("__ja_ohanashi:段內容"))
            .then_some(a.head)
            .flatten()
    }) && atoms
        .iter()
        .any(|a| a.doc_tok_idx == Some(head) && like(a, &["聞く", "聞き"]))
    {
        for time in atoms.iter_mut().filter(|a| {
            a.head == Some(head)
                && a.deprel == "advmod"
                && a.surface == "あとで"
                && a.upos == Some(Upos::Adv)
        }) {
            time.lemma = Some(LATER.to_owned());
        }
    }
}

fn bind_explained_schedule(atoms: &mut [Atom]) {
    if !atoms.iter().any(|atom| atom.surface == "予定") {
        return;
    }
    let Some(root) = positive_root(atoms) else {
        return;
    };
    if !like(root, &["説明", "説明する", "説明し"]) {
        return;
    }
    let Some(schedule) = atoms.windows(4).position(|words| {
        let [owner, no, schedule, wo] = words else {
            return false;
        };
        schedule.surface == "予定"
            && schedule.upos == Some(Upos::Noun)
            && schedule.deprel == "obj"
            && belongs_to(schedule, root)
            && owner.surface == "仕事"
            && owner.upos == Some(Upos::Noun)
            && owner.deprel == "nmod"
            && belongs_to(owner, schedule)
            && linked_case(no, owner, "の")
            && linked_case(wo, schedule, "を")
    }) else {
        return;
    };
    atoms[schedule + 2].lemma = Some(EXPLAINED_SCHEDULE.to_owned());
}

pub(super) fn render<'a>(surface: &str, lemma: Option<&'a str>) -> Option<&'a str> {
    if surface == "予定" && lemma == Some(EXPLAINED_SCHEDULE) {
        return Some("安排");
    }
    if surface != "お話" {
        return None;
    }
    let reading = lemma?.strip_prefix(PREFIX)?;
    Some(if reading == SPOKEN_CONTENT {
        "內容"
    } else {
        reading
    })
}

pub(super) fn has_speaker(noun: &Atom, relation: &Atom) -> bool {
    !relation.is_locked
        && relation.surface == "の"
        && relation.deprel == "case"
        && !noun.is_locked
        && relation.span.end_char == noun.span.start_char
        && noun.surface == "お話"
        && matches!(
            noun.lemma
                .as_deref()
                .and_then(|lemma| lemma.strip_prefix(PREFIX)),
            Some("故事" | SPOKEN_CONTENT)
        )
}

// Keep the finite verb and its auxiliaries, but treat this light-verb
// construction as one action. Its other arguments remain attached to it.
pub(super) fn join_light_verb(atoms: &mut Vec<Atom>) {
    let mut i = 0;
    while i + 2 < atoms.len() {
        let noun = &atoms[i];
        let case = &atoms[i + 1];
        let verb = &atoms[i + 2];
        if noun.lemma.as_deref() != Some("__ja_ohanashi:交談")
            || case.surface != "を"
            || case.head != noun.doc_tok_idx
            || noun.head != verb.doc_tok_idx
            || !like(verb, &["する", "し"])
            || noun.span.end_char != case.span.start_char
            || case.span.end_char != verb.span.start_char
        {
            i += 1;
            continue;
        }
        let mut action = verb.clone();
        action.span.start_char = noun.span.start_char;
        action.surface = "話す".to_owned();
        action.lemma = Some(CONVERSE.to_owned());
        atoms.splice(i..=i + 2, [action]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::{Span, doc::model::Backend};

    #[test]
    fn split_meeting_time_preserves_order_and_name_uncertainty() {
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                ("打ち合わせの前、書類を確認した。", "會議前"),
                ("打ち合わせの後、書類を確認した。", "會議後"),
                ("打ち合わせの前に、書類を確認した。", "會議前"),
                ("打ち合わせの後に、書類を確認した。", "會議後"),
            ] {
                let result = analyze_and_translate(
                    source,
                    &options,
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap();
                assert!(
                    result.target_text.starts_with(expected),
                    "{source}: {}",
                    result.target_text
                );
                assert_eq!(result.clause_alignments.len(), 2);
                assert_eq!(
                    result.clause_alignments[0].target_span.end_char,
                    result.clause_alignments[1].target_span.start_char
                );
            }
            let source = "打ち合わせの前、リュックさんに会った。";
            let result = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(result.target_text, "會議前，和リュックさん見面了。");
            assert_eq!(result.unknown.len(), 1);
            assert_eq!(
                result.unknown[0].source_span,
                Span {
                    start_char: 8,
                    end_char: 14
                }
            );
        }
    }

    #[test]
    fn meeting_time_leaves_other_events_and_quotes_on_their_path() {
        let options = TranslateOptions::new(TargetVariant::ZhHant);
        for source in [
            "相談の前、書類を確認した。",
            "彼は「打ち合わせの前、書類を確認した。」と言った。",
            "彼は話した。「\n\n打ち合わせの前、書類を確認した。\n\n以上。」",
        ] {
            let result = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert!(
                !result.target_text.contains("會議前"),
                "{source}: {}",
                result.target_text
            );
        }
    }

    #[test]
    fn an_explanation_and_an_unspecified_talk_keep_their_speaker() {
        for hint in [None, Some(TargetVariant::Ja)] {
            let mut options = TranslateOptions::new(TargetVariant::ZhHant);
            options.source_hint = hint;
            for (source, expected) in [
                (
                    "相談のあと、司会者は仕事の予定を説明しました。私は司会者のお話を聞きました。",
                    "商量後，主持人說明了工作的安排。我聽了主持人的說明。",
                ),
                ("私は司会者のお話を聞きました。", "我聽了主持人講的內容。"),
                ("動物のお話です。", "這是關於動物的內容。"),
            ] {
                let output = analyze_and_translate(
                    source,
                    &options,
                    &TranslationGlossary::new(),
                    None,
                    Backend::Onnx,
                )
                .unwrap();
                assert_eq!(output.target_text, expected, "{source}");
            }
        }
    }

    #[test]
    fn after_an_event_keeps_the_conversation_participants_and_negation() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, expected) in [
            (
                "朝食のあと、父と私は来週の予定についてお話をしました。",
                "早餐後，父親和我聊了下週的安排。",
            ),
            (
                "夕食のあと、母と私は明日の予定についてお話をしませんでした。",
                "晚餐後，母親和我沒有聊明天的安排。",
            ),
            (
                "夕食のあと、母は明日の予定を説明しました。",
                "晚餐後，母親說明了明天的預定。",
            ),
        ] {
            let output = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(output.target_text, expected, "{source}");
            assert_eq!(output.clause_alignments.len(), 2);
        }
    }

    #[test]
    fn explicit_story_clauses_keep_the_action_with_the_right_participant() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, expected) in [
            (
                "これは、北極星を目指す旅人の物語です。",
                "這是以北極星為目標的旅人的故事。",
            ),
            (
                "今読んでいる絵本は、この動物の物語です。",
                "現在正在讀的繪本，是關於這隻動物的故事。",
            ),
        ] {
            let output = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(output.sentences[0].target_text, expected, "{source}");
            assert_eq!(output.clause_alignments.len(), 2, "{source}");
            assert_eq!(
                output.clause_alignments[0].target_span.end_char,
                output.clause_alignments[1].target_span.start_char,
                "{source}"
            );
        }
    }

    #[test]
    fn the_visual_aid_stays_linked_to_the_explanation() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, expected) in [
            (
                "このお話では、その写真を使って植物の名前を説明しました。",
                "在這段介紹中，用那張照片說明了植物的名字。",
            ),
            (
                "このお話では、この写真を使わずに動物の名前を説明します。",
                "在這段介紹中，會說明動物的名字，過程中不會用這張照片。",
            ),
            (
                "司会者は地図を見せながら、町の名前を説明します。",
                "主持人一邊展示地圖，一邊說明城鎮的名字。",
            ),
        ] {
            let output = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(output.sentences[0].target_text, expected, "{source}");
            assert_eq!(output.clause_alignments.len(), 2, "{source}");
        }
        for (source, word, unexpected) in [
            (
                "このお話では、この写真を使って動物の名前を書きます。",
                "寫",
                "說明",
            ),
            (
                "飼育員は写真を見せながら、先生はこの動物の名前を説明しました。",
                "老師一邊說明",
                "飼育員一邊展示照片，一邊說明",
            ),
            (
                "飼育員は写真を見ながら、この動物の名前を説明しました。",
                "照片",
                "展示",
            ),
        ] {
            let output = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            let text = &output.sentences[0].target_text;
            assert!(
                text.contains(word) && !text.contains(unexpected),
                "{source}: {text}"
            );
        }
    }

    #[test]
    fn a_story_cue_must_refer_to_the_opening_in_the_same_paragraph() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, sentence, expected) in [
            (
                "山のお話です。これは、山へ向かう人の物語です。",
                0,
                "這是一則關於山的故事。",
            ),
            (
                "山のお話です。\nこれは、山へ向かう人の物語です。",
                0,
                "這是一則關於山的故事。",
            ),
            (
                "山のお話です。\n\nこれは、山へ向かう人の物語です。",
                0,
                "這是關於山的內容。",
            ),
            (
                "山のお話です。\n これは、山へ向かう人の物語です。",
                0,
                "這是關於山的內容。",
            ),
            (
                "山のお話です。これは、電車の物語です。",
                0,
                "這是關於山的內容。",
            ),
            (
                "機械の名前を説明しました。機械のお話です。これは、機械の物語です。",
                1,
                "這是關於機械的內容。",
            ),
        ] {
            let output = analyze_and_translate(
                source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(output.sentences[sentence].target_text, expected, "{source}");
        }
    }

    #[test]
    fn an_animal_opening_requires_a_completed_storytime_with_a_linked_book() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (previous, separation, topic, reading) in [
            (
                "図書館のおはなし会で、先生は猫の絵本を子どもたちに読みました。",
                "",
                "動物",
                "故事",
            ),
            (
                "図書館のおはなし会で、先生は電車の絵本を子どもたちに読みました。",
                "",
                "動物",
                "內容",
            ),
            (
                "図書館のおはなし会で、先生は猫の絵本を子どもたちに読みました。",
                "",
                "天気",
                "內容",
            ),
            (
                "図書館のおはなし会で、先生は猫の絵本を子どもたちに読みませんでした。",
                "",
                "動物",
                "內容",
            ),
            (
                "図書館のおはなし会で、先生は猫の絵本を子どもたちに読みました。",
                "\n\n",
                "動物",
                "內容",
            ),
            (
                "図書館のおはなし会で、先生は猫の生態の絵本を子どもたちに読みました。",
                "",
                "動物",
                "內容",
            ),
            (
                "学校のおはなし会で、先生は猫の絵本を子どもたちに読みました。",
                "",
                "動物",
                "內容",
            ),
        ] {
            let source = format!("{previous}{separation}{topic}のお話です。");
            let output = analyze_and_translate(
                &source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            let opening = &output.sentences.last().unwrap().target_text;
            assert!(opening.contains(reading), "{source}: {opening}");
        }
    }

    #[test]
    fn a_speakers_picture_book_is_not_always_a_story() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (book, second, wanted) in [
            ("猫の絵本", "私は先生のお話を聞きました。", "老師講的故事"),
            ("猫の生態の絵本", "私は先生のお話を聞きました。", "內容"),
            ("猫の生態の絵本", "生態のお話です。", "內容"),
        ] {
            let source =
                format!("図書館のおはなし会で、先生は{book}を子どもたちに読みました。{second}");
            let output = analyze_and_translate(
                &source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            let tail = &output.sentences.last().unwrap().target_text;
            assert!(tail.contains(wanted), "{source}: {tail}");
        }
    }

    fn atom(
        surface: &str,
        start: usize,
        index: usize,
        upos: Upos,
        head: Option<usize>,
        relation: &str,
    ) -> Atom {
        Atom {
            span: Span {
                start_char: start,
                end_char: start + surface.chars().count(),
            },
            surface: surface.to_owned(),
            lemma: None,
            upos: Some(upos),
            doc_tok_idx: Some(index),
            head,
            deprel: relation.to_owned(),
            is_locked: false,
        }
    }

    #[test]
    fn split_nominal_preserves_head_and_retargets_case() {
        let mut atoms = vec![
            atom("お", 0, 0, Upos::Intj, Some(2), "dep"),
            atom("話", 1, 1, Upos::Noun, Some(3), "obj"),
            atom("を", 2, 2, Upos::Adp, Some(0), "case"),
        ];
        normalize(&mut atoms);
        assert_eq!(atoms.len(), 2);
        assert_eq!(atoms[0].surface, "お話");
        assert_eq!(
            atoms[0].span,
            Span {
                start_char: 0,
                end_char: 2
            }
        );
        assert_eq!(atoms[0].head, Some(3));
        assert_eq!(atoms[1].head, Some(1));
    }

    #[test]
    fn conditional_and_protected_prefix_are_not_joined() {
        let mut atoms = vec![
            atom("お", 0, 0, Upos::Intj, Some(1), "dep"),
            atom("話", 1, 1, Upos::Verb, None, "root"),
            atom("は", 2, 2, Upos::Adp, Some(1), "case"),
            atom("続く", 3, 3, Upos::Verb, None, "root"),
        ];
        normalize(&mut atoms);
        assert_eq!(atoms.len(), 4);
        atoms[2].surface = "を".to_owned();
        atoms[0].is_locked = true;
        normalize(&mut atoms);
        assert_eq!(atoms.len(), 4);
    }

    #[test]
    fn prior_speaker_and_story_object_must_match() {
        let mut atoms = vec![
            atom("先生", 0, 0, Upos::Noun, Some(4), "nsubj"),
            atom("は", 2, 1, Upos::Adp, Some(0), "case"),
            atom("童話", 3, 2, Upos::Noun, Some(4), "obj"),
            atom("を", 5, 3, Upos::Adp, Some(2), "case"),
            atom("読ん", 6, 4, Upos::Verb, None, "root"),
            atom("だ", 8, 5, Upos::Aux, Some(4), "aux"),
        ];
        atoms[4].lemma = Some("読む".to_owned());
        assert_eq!(prior_reading(&atoms, "先生"), Some("故事"));
        assert_eq!(prior_reading(&atoms, "母"), None);
        let mut other = atoms.clone();
        other[2].surface = "手紙".to_owned();
        assert_eq!(prior_reading(&other, "先生"), None);
    }

    #[test]
    fn same_clause_nominal_misattachment_can_reach_the_story_object() {
        let mut atoms = vec![
            atom("先生", 0, 0, Upos::Noun, Some(2), "nsubj"),
            atom("は", 2, 1, Upos::Adp, Some(0), "case"),
            atom("古い", 3, 2, Upos::Adj, Some(3), "amod"),
            atom("童話", 5, 3, Upos::Noun, Some(5), "obj"),
            atom("を", 7, 4, Upos::Adp, Some(3), "case"),
            atom("読ん", 8, 5, Upos::Verb, None, "root"),
            atom("だ", 10, 6, Upos::Aux, Some(5), "aux"),
        ];
        atoms[5].lemma = Some("読む".to_owned());
        assert_eq!(prior_reading(&atoms, "先生"), Some("故事"));
        let mut other = atoms;
        other[2].deprel = "acl".to_owned();
        assert_eq!(prior_reading(&other, "先生"), None);
    }
}
