use super::{
    Atom, ClauseAlignment, Document, Span, TelephoneCall, TelephoneCallForce, Upos, adjacent,
    linked, localize_punct, read_nominal, translate_single_ja_term, verified_source_sentence,
};
use crate::lock::SpanLockTable;
use faberline_nlp::doc::SemanticClass;
use std::collections::HashSet;

fn is_kakeru(atom: &Atom) -> bool {
    atom.upos == Some(Upos::Verb)
        && matches!(
            atom.lemma.as_deref().unwrap_or(&atom.surface),
            "掛ける" | "かける"
        )
}

fn is_time_argument(atom: &Atom, source: &[char]) -> bool {
    let surface = source
        .get(atom.span.start_char..atom.span.end_char)
        .map(|chars| chars.iter().collect::<String>())
        .unwrap_or_else(|| atom.surface.clone());
    atom.upos == Some(Upos::Num)
        || matches!(
            surface.as_str(),
            "昨日" | "今日" | "明日" | "午前" | "午後" | "朝" | "昼" | "夕方" | "夜"
        )
        || surface.ends_with('時')
        || surface.ends_with('分')
        || surface.ends_with('間')
}

pub(super) fn recognize(
    source: &[Atom],
    doc: &Document,
    chars: &[char],
    inside_quote: bool,
) -> Option<TelephoneCall> {
    let (phone_index, phone) = source
        .iter()
        .enumerate()
        .find(|(_, atom)| !atom.is_locked && atom.surface == "電話")?;
    let case = source.get(phone_index + 1)?;
    if phone.upos != Some(Upos::Noun)
        || case.surface != "を"
        || case.is_locked
        || !adjacent(phone, case)
        || !linked(case, phone, "case")
    {
        return None;
    }
    let verb = source
        .iter()
        .find(|atom| is_kakeru(atom) && linked(phone, atom, "obj"))?;
    if verb.is_locked || verb.doc_tok_idx.is_none() {
        return None;
    }
    let phone_objects = source
        .iter()
        .filter(|atom| atom.deprel == "obj" && atom.head == verb.doc_tok_idx)
        .count();
    if phone_objects != 1 {
        return None;
    }

    let root = source.iter().find(|atom| atom.deprel == "root");
    let quoted_kuru = source
        .iter()
        .find(|atom| {
            matches!(
                atom.lemma.as_deref().unwrap_or(&atom.surface),
                "来る" | "くる"
            ) && atom.deprel == "advcl"
        })
        .filter(|kuru| {
            inside_quote
                && root.is_none()
                && kuru
                    .head
                    .is_some_and(|head| source.iter().all(|atom| atom.doc_tok_idx != Some(head)))
        });
    let call_te = source.iter().any(|atom| {
        matches!(atom.surface.as_str(), "て" | "で")
            && atom.deprel == "mark"
            && linked(atom, verb, "mark")
            && adjacent(verb, atom)
            && (root.is_some_and(|kuru| adjacent(atom, kuru))
                || quoted_kuru.is_some_and(|kuru| adjacent(atom, kuru)))
    });
    let incoming = (root.is_some_and(|root| {
        matches!(
            root.lemma.as_deref().unwrap_or(&root.surface),
            "来る" | "くる"
        )
    }) && root.is_some_and(|root| linked(verb, root, "advcl"))
        || quoted_kuru.is_some_and(|kuru| linked(verb, kuru, "advcl")))
        && verb.deprel == "advcl"
        && call_te;

    // A receiver comes before the phone object. A destination after 電話を
    // belongs to a physical掛ける frame, so leave that sentence to the base renderer.
    let mut recipient = false;
    for candidate in source {
        if (candidate.head != verb.doc_tok_idx
            && !(incoming && candidate.head == root.and_then(|atom| atom.doc_tok_idx)))
            || candidate.deprel != "obl"
        {
            continue;
        }
        if !matches!(candidate.upos, Some(Upos::Propn | Upos::Noun | Upos::Pron)) {
            return None;
        }
        let Some(marker) = source
            .iter()
            .find(|atom| atom.head == candidate.doc_tok_idx && atom.deprel == "case")
        else {
            continue;
        };
        if !matches!(marker.surface.as_str(), "に" | "へ") {
            continue;
        }
        if is_time_argument(candidate, chars) {
            continue;
        }
        if candidate.span.start_char >= phone.span.start_char {
            return None;
        }
        let original: String = chars
            .get(candidate.span.start_char..candidate.span.end_char)?
            .iter()
            .collect();
        let class = candidate
            .doc_tok_idx
            .and_then(|index| doc.tokens.get(index))
            .and_then(|token| token.sem_class)
            .or_else(|| {
                faberline_nlp::lexicon::lookup_ja(&original).and_then(|entry| entry.sem_class)
            });
        if matches!(
            class,
            Some(SemanticClass::Time | SemanticClass::Quantity | SemanticClass::Artifact)
        ) {
            return None;
        }
        let verb_surface: String = chars
            .get(verb.span.start_char..verb.span.end_char)?
            .iter()
            .collect();
        let kanji_kakeru = verb_surface.contains('掛')
            || verb
                .lemma
                .as_deref()
                .is_some_and(|lemma| lemma.contains('掛'));
        if kanji_kakeru
            && marker.surface == "に"
            && super::super::common_noun_sense::wall_noun_sense(candidate).is_some()
        {
            return None;
        }
        recipient = true;
    }

    let detached_action = verb.deprel == "advcl"
        && verb
            .head
            .is_some_and(|head| source.iter().all(|atom| atom.doc_tok_idx != Some(head)))
        && source.iter().any(|atom| {
            atom.surface == "て"
                && atom.deprel == "mark"
                && linked(atom, verb, "mark")
                && adjacent(verb, atom)
        });
    let request_link = root.is_some_and(|root| root.lemma.as_deref() == Some("くださる"))
        && verb.deprel == "advcl"
        && root.is_some_and(|root| linked(verb, root, "advcl"))
        && source.iter().any(|atom| {
            matches!(atom.surface.as_str(), "て" | "で")
                && atom.deprel == "mark"
                && linked(atom, verb, "mark")
        });
    if verb.deprel != "root" && !incoming && !detached_action && !request_link {
        return None;
    }

    let root_id = root.and_then(|atom| atom.doc_tok_idx);
    let inflection_id = root_id.or_else(|| quoted_kuru.and_then(|atom| atom.doc_tok_idx));
    let is_negative = inflection_id.is_some_and(|root_id| {
        source.iter().any(|atom| {
            atom.deprel == "aux"
                && atom.head == Some(root_id)
                && (atom.lemma.as_deref() == Some("ない")
                    || matches!(atom.surface.as_str(), "ない" | "なかっ" | "ん"))
        })
    });
    let is_past = inflection_id.is_some_and(|root_id| {
        source
            .iter()
            .any(|atom| atom.deprel == "aux" && atom.head == Some(root_id) && atom.surface == "た")
    });
    let polite_negative_request = request_link
        && source.iter().any(|atom| {
            atom.deprel == "aux"
                && atom.head == verb.doc_tok_idx
                && (atom.lemma.as_deref() == Some("ない") || atom.surface == "ない")
        });
    let prohibited = root.and_then(|atom| atom.doc_tok_idx) == verb.doc_tok_idx
        && source.iter().any(|atom| {
            atom.surface == "な"
                && atom.upos == Some(Upos::Part)
                && atom.deprel == "discourse"
                && atom.head == verb.doc_tok_idx
        });
    let force = if polite_negative_request {
        TelephoneCallForce::PoliteNegativeRequest
    } else if request_link {
        TelephoneCallForce::PoliteRequest
    } else if prohibited {
        TelephoneCallForce::Prohibition
    } else if is_negative && is_past {
        TelephoneCallForce::NegativePast
    } else if is_negative {
        TelephoneCallForce::Negative
    } else {
        TelephoneCallForce::Normal
    };
    Some(TelephoneCall {
        incoming,
        force,
        recipient,
        past: is_past,
    })
}

fn render_physical_phone_hanging(
    atoms: &[Atom],
    sentence: usize,
    clause: usize,
    span: Span,
    source: &[char],
) -> Option<(String, Vec<ClauseAlignment>)> {
    let phone = atoms.iter().find(|atom| atom.surface == "電話")?;
    let phone_case = atoms
        .iter()
        .find(|atom| atom.surface == "を" && linked(atom, phone, "case"))?;
    if phone.is_locked
        || phone.upos != Some(Upos::Noun)
        || phone_case.is_locked
        || !adjacent(phone, phone_case)
    {
        return None;
    }
    let verb = atoms
        .iter()
        .find(|atom| is_kakeru(atom) && atom.deprel == "root" && linked(phone, atom, "obj"))?;
    let verb_surface: String = source
        .get(verb.span.start_char..verb.span.end_char)?
        .iter()
        .collect();
    if !verb_surface.contains('掛') {
        return None;
    }
    let phone_objects = atoms
        .iter()
        .filter(|atom| atom.deprel == "obj" && atom.head == verb.doc_tok_idx)
        .count();
    if phone_objects != 1 {
        return None;
    }
    let support = atoms.iter().find(|atom| {
        atom.deprel == "obl"
            && atom.head == verb.doc_tok_idx
            && atoms.iter().any(|marker| {
                marker.head == atom.doc_tok_idx && marker.deprel == "case" && marker.surface == "に"
            })
            && !is_time_argument(atom, source)
    })?;
    let support_sense = super::super::common_noun_sense::wall_noun_sense(support)?;
    let support_case = atoms.iter().find(|marker| {
        marker.head == support.doc_tok_idx && marker.deprel == "case" && marker.surface == "に"
    })?;
    let root_id = verb.doc_tok_idx?;
    let subject = atoms.iter().find(|atom| {
        atom.deprel == "nsubj"
            && atom.head == Some(root_id)
            && atoms.iter().any(|marker| {
                marker.head == atom.doc_tok_idx
                    && marker.deprel == "case"
                    && matches!(marker.surface.as_str(), "は" | "が")
            })
    });
    let subject_text = match subject {
        Some(atom) => Some(read_nominal(std::slice::from_ref(atom))?.text()),
        None => None,
    };
    let support_text = support_sense.strip_suffix('壁').unwrap_or(support_sense);
    let past = atoms
        .iter()
        .any(|atom| atom.deprel == "aux" && atom.head == Some(root_id) && atom.surface == "た");
    let mut included = HashSet::from([
        phone.doc_tok_idx?,
        phone_case.doc_tok_idx?,
        verb.doc_tok_idx?,
        support.doc_tok_idx?,
        support_case.doc_tok_idx?,
    ]);
    if let Some(subject) = subject {
        included.insert(subject.doc_tok_idx?);
        let marker = atoms.iter().find(|marker| {
            marker.head == subject.doc_tok_idx
                && marker.deprel == "case"
                && matches!(marker.surface.as_str(), "は" | "が")
        })?;
        included.insert(marker.doc_tok_idx?);
    }
    let mut punct = String::new();
    for atom in atoms {
        if atom
            .doc_tok_idx
            .is_some_and(|index| included.contains(&index))
        {
            continue;
        }
        if atom.upos == Some(Upos::Aux)
            && atom.head == Some(root_id)
            && matches!(atom.surface.as_str(), "ます" | "まし" | "た" | "だ")
        {
            included.insert(atom.doc_tok_idx?);
        } else if atom.upos == Some(Upos::Punct)
            && matches!(atom.surface.as_str(), "。" | "！" | "!")
        {
            punct = localize_punct(&atom.surface);
            included.insert(atom.doc_tok_idx?);
        } else {
            return None;
        }
    }
    let text = format!(
        "{}把電話掛在{support_text}上{}{punct}",
        subject_text.as_deref().unwrap_or_default(),
        if past { "了" } else { "" }
    );
    Some((
        text.clone(),
        vec![ClauseAlignment {
            clause,
            sentence,
            source_span: span,
            target_span: Span {
                start_char: 0,
                end_char: text.chars().count(),
            },
        }],
    ))
}

pub(super) fn render_sentence(
    atoms: &[Atom],
    doc: &Document,
    source: &[char],
    sentence: usize,
    clauses: &[(usize, Span)],
) -> Option<(String, Vec<ClauseAlignment>)> {
    if !atoms.iter().any(|atom| atom.surface == "電話") || !atoms.iter().any(is_kakeru) {
        return None;
    }
    let [(clause, span)] = clauses else {
        return None;
    };
    let verified = verified_source_sentence(atoms, doc, sentence, &SpanLockTable::new(), source);
    if atoms.iter().any(|atom| atom.is_locked) || verified != Some(*span) {
        return None;
    }
    let Some(call) = recognize(atoms, doc, source, false) else {
        return render_physical_phone_hanging(atoms, sentence, *clause, *span, source);
    };
    let phone = atoms.iter().find(|atom| atom.surface == "電話")?;
    let verb = atoms
        .iter()
        .find(|atom| is_kakeru(atom) && linked(phone, atom, "obj"))?;
    let root = atoms.iter().find(|atom| atom.deprel == "root")?;
    let root_id = root.doc_tok_idx?;
    let mut included = HashSet::new();
    included.insert(phone.doc_tok_idx?);
    included.insert(verb.doc_tok_idx?);
    included.insert(root_id);
    let phone_case = atoms
        .iter()
        .find(|atom| atom.surface == "を" && linked(atom, phone, "case"))?;
    included.insert(phone_case.doc_tok_idx?);
    if call.incoming
        || matches!(
            call.force,
            TelephoneCallForce::PoliteRequest | TelephoneCallForce::PoliteNegativeRequest
        )
    {
        let te = atoms.iter().find(|atom| {
            matches!(atom.surface.as_str(), "て" | "で")
                && atom.deprel == "mark"
                && linked(atom, verb, "mark")
        })?;
        included.insert(te.doc_tok_idx?);
    }

    let recipient = atoms.iter().find(|atom| {
        atom.deprel == "obl"
            && (atom.head == verb.doc_tok_idx || atom.head == Some(root_id))
            && atoms.iter().any(|case| {
                case.head == atom.doc_tok_idx
                    && case.deprel == "case"
                    && matches!(case.surface.as_str(), "に" | "へ")
            })
            && !is_time_argument(atom, source)
    });
    let recipient_text = recipient.map(|atom| {
        read_nominal(std::slice::from_ref(atom))
            .map(super::telephone_recipient_text)
            .unwrap_or_else(|| {
                translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos)
            })
    });
    if let Some(recipient) = recipient {
        included.insert(recipient.doc_tok_idx?);
        let marker = atoms.iter().find(|case| {
            case.head == recipient.doc_tok_idx
                && case.deprel == "case"
                && matches!(case.surface.as_str(), "に" | "へ")
        })?;
        included.insert(marker.doc_tok_idx?);
    }

    let subject = atoms.iter().find(|atom| {
        atom.deprel == "nsubj"
            && (atom.head == verb.doc_tok_idx || atom.head == Some(root_id))
            && atoms.iter().any(|case| {
                case.head == atom.doc_tok_idx
                    && case.deprel == "case"
                    && matches!(case.surface.as_str(), "が" | "は")
            })
    });
    let subject_text = subject.map(|atom| {
        read_nominal(std::slice::from_ref(atom))
            .map(|nominal| nominal.text())
            .unwrap_or_else(|| {
                translate_single_ja_term(&atom.surface, atom.lemma.as_deref(), atom.upos)
            })
    });
    if let Some(subject) = subject {
        included.insert(subject.doc_tok_idx?);
        let marker = atoms.iter().find(|case| {
            case.head == subject.doc_tok_idx
                && case.deprel == "case"
                && matches!(case.surface.as_str(), "が" | "は")
        })?;
        included.insert(marker.doc_tok_idx?);
    }

    for atom in atoms {
        if atom
            .doc_tok_idx
            .is_some_and(|index| included.contains(&index))
        {
            continue;
        }
        let auxiliary = atom.upos == Some(Upos::Aux)
            && (atom.head == Some(root_id)
                || call.force == TelephoneCallForce::PoliteNegativeRequest
                    && atom.head == verb.doc_tok_idx)
            && matches!(
                atom.surface.as_str(),
                "まし" | "ます" | "た" | "だ" | "ない" | "なかっ" | "ん"
            );
        let prohibition = atom.upos == Some(Upos::Part)
            && atom.surface == "な"
            && atom.deprel == "discourse"
            && atom.head == Some(root_id);
        let punctuation =
            atom.upos == Some(Upos::Punct) && matches!(atom.surface.as_str(), "。" | "！" | "!");
        if !auxiliary && !prohibition && !punctuation {
            return None;
        }
        included.insert(atom.doc_tok_idx?);
    }

    let phrase = match call.force {
        TelephoneCallForce::PoliteRequest => format!(
            "請打電話{}",
            recipient_text
                .as_deref()
                .map_or_else(String::new, |name| format!("給{name}"))
        ),
        TelephoneCallForce::PoliteNegativeRequest => format!(
            "請不要打電話{}",
            recipient_text
                .as_deref()
                .map_or_else(String::new, |name| format!("給{name}"))
        ),
        TelephoneCallForce::Prohibition => format!(
            "不要打電話{}",
            recipient_text
                .as_deref()
                .map_or_else(String::new, |name| format!("給{name}"))
        ),
        TelephoneCallForce::NegativePast => format!(
            "沒有打電話{}",
            recipient_text.as_deref().map_or_else(
                || if call.incoming {
                    "來".to_owned()
                } else {
                    String::new()
                },
                |name| format!("給{name}"),
            )
        ),
        TelephoneCallForce::Negative => {
            let suffix = recipient_text.as_deref().map_or_else(
                || {
                    if call.incoming {
                        "來".to_owned()
                    } else {
                        String::new()
                    }
                },
                |name| format!("給{name}"),
            );
            format!(
                "{}打電話{suffix}",
                if call.incoming { "不會" } else { "不" }
            )
        }
        TelephoneCallForce::Normal if call.incoming && call.past && recipient_text.is_none() => {
            "打電話來了".to_owned()
        }
        TelephoneCallForce::Normal if call.past => format!(
            "打了電話{}",
            recipient_text
                .as_deref()
                .map_or(String::new(), |name| format!("給{name}"))
        ),
        TelephoneCallForce::Normal if call.incoming && recipient_text.is_none() => {
            "打電話來".to_owned()
        }
        TelephoneCallForce::Normal => format!(
            "打電話{}",
            recipient_text
                .as_deref()
                .map_or(String::new(), |name| format!("給{name}"))
        ),
    };
    let subject_text = subject_text.unwrap_or_default();
    let punctuation = atoms
        .last()
        .filter(|atom| atom.upos == Some(Upos::Punct))
        .map(|atom| localize_punct(&atom.surface))
        .unwrap_or_default();
    let text = format!("{subject_text}{phrase}{punctuation}");
    let target_span = Span {
        start_char: 0,
        end_char: text.chars().count(),
    };
    Some((
        text,
        vec![ClauseAlignment {
            clause: *clause,
            sentence,
            source_span: *span,
            target_span,
        }],
    ))
}
