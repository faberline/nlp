//! Preserve the audience and the reading material when someone reads aloud.

use super::{
    Aspect, Atom, Nominal, RenderedFrame, Upos, adjacent, aspect, core_non_punct, linked,
    read_frame,
};

#[derive(Clone, Copy)]
enum ReadingForm {
    Affirmative(Aspect),
    Negative { past: bool },
}

pub(super) fn is_predicate(verb: &Atom, tail: &[Atom]) -> bool {
    matches!(verb.lemma.as_deref(), Some("読む" | "読み聞かせる"))
        && (verb.deprel == "root" || matches!(aspect(verb, tail), Some(Aspect::Continuing)))
}

fn form(verb: &Atom, tail: &[Atom]) -> Option<ReadingForm> {
    if let Some(affirmative) = aspect(verb, tail) {
        return Some(ReadingForm::Affirmative(affirmative));
    }
    if verb.deprel != "root"
        || !adjacent(verb, tail.first()?)
        || !tail
            .iter()
            .all(|a| a.upos == Some(Upos::Aux) && linked(a, verb, "aux"))
        || !tail.windows(2).all(|pair| adjacent(&pair[0], &pair[1]))
    {
        return None;
    }
    let words = tail.iter().map(|a| a.surface.as_str()).collect::<Vec<_>>();
    let past = match words.as_slice() {
        ["ない"] | ["ませ", "ん"] => false,
        ["なかっ", "た"] | ["ませ", "ん", "でし", "た"] => true,
        _ => return None,
    };
    Some(ReadingForm::Negative { past })
}

fn child(noun: &Atom) -> bool {
    matches!(noun.surface.as_str(), "子ども" | "子供" | "幼児" | "児童")
}

fn library_picture_reading(location: Nominal<'_>, book: Nominal<'_>, listener: &Atom) -> bool {
    location.head().surface == "図書館" && book.head().surface == "絵本" && child(listener)
}

fn person(noun: Nominal<'_>) -> bool {
    if noun.head().upos == Some(Upos::Pron) {
        return matches!(
            noun.head().surface.as_str(),
            "私" | "わたし" | "僕" | "俺" | "あなた" | "君" | "彼" | "彼女" | "誰"
        );
    }
    noun.person()
        || child(noun.head())
        || matches!(
            noun.head().surface.as_str(),
            "先生"
                | "学生"
                | "生徒"
                | "親"
                | "父"
                | "母"
                | "兄"
                | "弟"
                | "姉"
                | "妹"
                | "観客"
                | "聴衆"
                | "司会者"
        )
}

fn audience(noun: Nominal<'_>) -> Option<(String, &Atom)> {
    if let [person_words @ .., suffix] = noun.0
        && suffix.surface == "たち"
        && let Some(head) = person_words.last()
        && linked(head, suffix, "compound")
    {
        let singular = Nominal(person_words);
        return person(singular).then(|| (format!("{}們", singular.text()), head));
    }
    person(noun).then(|| (noun.text(), noun.head()))
}

fn reading_text(noun: Nominal<'_>) -> Option<String> {
    let (label, classifier) = match noun.head().surface.as_str() {
        "絵本" => ("繪本", "本"),
        "本" => ("書", "本"),
        "物語" => ("故事", "則"),
        "童話" => ("童話", "則"),
        "手紙" => ("信", "封"),
        _ => return None,
    };
    match noun.0 {
        [_] => Some(label.to_owned()),
        [words @ .., no, _] if no.surface == "の" => {
            Some(format!("{}的{label}", Nominal(words).text()))
        }
        [det, _] if det.upos == Some(Upos::Det) => {
            let pointer = match det.surface.as_str() {
                "この" => "這",
                "その" | "あの" => "那",
                _ => return None,
            };
            Some(format!("{pointer}{classifier}{label}"))
        }
        [modifier, _] if modifier.upos == Some(Upos::Adj) => Some(noun.text()),
        _ => None,
    }
}

fn setting_text(
    setting: Nominal<'_>,
    book: Nominal<'_>,
    listener: &Atom,
    form: ReadingForm,
) -> Option<String> {
    if setting.head().surface == "おはなし会" {
        let location = match setting.0 {
            [_] => None,
            [place @ .., no, _] if no.surface == "の" && Nominal(place).place() => {
                Some(Nominal(place))
            }
            _ => return None,
        };
        // Libraries use おはなし会 for reading picture books to children.
        // The same event noun alone carries no such distinction.
        let library_storytime =
            location.is_some_and(|place| library_picture_reading(place, book, listener));
        let event = if matches!(form, ReadingForm::Affirmative(_))
            && (matches!(book.head().surface.as_str(), "物語" | "童話") || library_storytime)
        {
            "說故事活動"
        } else {
            "聚會"
        };
        return Some(match location {
            Some(place) => format!("在{}的{event}中", place.text()),
            None => format!("在{event}中"),
        });
    }
    setting.place().then(|| format!("在{}", setting.text()))
}

fn completed_reading(atoms: &[Atom]) -> Option<(&[Atom], &Atom)> {
    let words = core_non_punct(atoms);
    let index = words.iter().position(|word| word.deprel == "root")?;
    let verb = &words[index];
    let tail = &words[index + 1..];
    (is_predicate(verb, tail) && aspect(verb, tail) == Some(Aspect::Past))
        .then_some((&words[..index], verb))
}

pub(in crate::ja_zh) fn is_completed_reading(atoms: &[Atom]) -> bool {
    completed_reading(atoms).is_some()
}

pub(in crate::ja_zh) struct Storytime<'a> {
    pub book: &'a Atom,
    pub theme: Option<&'a Atom>,
}

pub(in crate::ja_zh) fn completed_storytime(atoms: &[Atom]) -> Option<Storytime<'_>> {
    let (prefix, verb) = completed_reading(atoms)?;
    let frame = read_frame(prefix, verb)?;
    if !person(frame.subject?) {
        return None;
    }
    let (listener, "に") = frame.goal? else {
        return None;
    };
    let (_, listener_head) = audience(listener)?;
    let book = frame.object?;
    let [place @ .., relation, event] = frame.setting?.0 else {
        return None;
    };
    if event.surface != "おはなし会"
        || relation.surface != "の"
        || place.is_empty()
        || !library_picture_reading(Nominal(place), book, listener_head)
    {
        return None;
    }
    // read_frame has already verified that this genitive attaches to the
    // actual direct object, rather than to the audience or setting.
    let theme = match book.0 {
        [owner @ .., marker, _] if marker.surface == "の" => owner.last(),
        _ => None,
    };
    Some(Storytime {
        book: book.head(),
        theme,
    })
}

pub(super) fn render(prefix: &[Atom], verb: &Atom, tail: &[Atom]) -> Option<RenderedFrame> {
    let form = form(verb, tail)?;
    let frame = read_frame(prefix, verb)?;
    if frame.source.is_some()
        || frame.direction.is_some()
        || frame.time.is_some()
        || frame.adverb.is_some()
        || frame.topic.is_some()
    {
        return None;
    }
    let (listener, "に") = frame.goal? else {
        return None;
    };
    let (listener, listener_head) = audience(listener)?;
    let book = frame.object?;
    let object = reading_text(book)?;
    let place = frame
        .setting
        .map(|location| setting_text(location, book, listener_head, form));
    let place = match place {
        Some(Some(label)) => label,
        Some(None) => return None,
        None => String::new(),
    };
    let mut text = place;
    let cut = frame.pause.map(|span| {
        text.push('，');
        (span, text.chars().count())
    });
    if let Some(subject) = frame.subject {
        text.push_str(&subject.text());
    }
    let (lead, end) = match form {
        ReadingForm::Affirmative(Aspect::Plain) => ("", ""),
        ReadingForm::Affirmative(Aspect::Past) => ("", "了"),
        ReadingForm::Affirmative(Aspect::Continuing) => ("正在", ""),
        ReadingForm::Negative { past: true } => ("沒有", ""),
        ReadingForm::Negative { past: false } => ("不", ""),
    };
    text.push_str(&format!("{lead}把{object}讀給{listener}聽{end}"));
    Some(RenderedFrame { text, cut })
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn reads_to_a_marked_listener_without_changing_polarity_or_location() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, target) in [
            (
                "先生はこの絵本を学生に読みました。",
                "老師把這本繪本讀給學生聽了。",
            ),
            (
                "先生はこの絵本を学生に読みませんでした。",
                "老師沒有把這本繪本讀給學生聽。",
            ),
            (
                "先生は子どもたちの前で絵本を読みました。",
                "老師在孩子們前面讀了繪本。",
            ),
            ("先生はこの絵本を読みました。", "老師讀了這繪本。"),
            (
                "図書館のおはなし会で、先生は絵本を子どもたちに読みました。",
                "在圖書館的說故事活動中，老師把繪本讀給孩子們聽了。",
            ),
            (
                "図書館のおはなし会で、先生は絵本を学生に読みました。",
                "在圖書館的聚會中，老師把繪本讀給學生聽了。",
            ),
            (
                "図書館のおはなし会で、先生は童話を子どもたちに読みました。",
                "在圖書館的說故事活動中，老師把童話讀給孩子們聽了。",
            ),
            (
                "図書館のおはなし会で、先生は童話を子どもたちに読みませんでした。",
                "在圖書館的聚會中，老師沒有把童話讀給孩子們聽。",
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
            assert_eq!(output.target_text, target, "{source}");
        }
    }
}
