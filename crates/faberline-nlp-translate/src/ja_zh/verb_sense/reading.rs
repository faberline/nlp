//! Preserve the audience and the reading material when someone reads aloud.

use super::{
    Aspect, Atom, Nominal, RenderedFrame, Upos, aspect, core_non_punct, linked, negative_past,
    read_frame,
};
use crate::ja_zh::{is_daypart_surface, is_transport_term, translate_single_ja_term};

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
    negative_past(verb, tail).map(|past| ReadingForm::Negative { past })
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

fn describes_book_topic(topic: &[Atom], book: &Atom) -> Option<String> {
    match topic {
        [noun] if noun.upos == Some(Upos::Noun) => Some(Nominal(topic).text()),
        [owner, no, head]
            if owner.upos == Some(Upos::Noun)
                && owner.deprel == "nmod"
                && no.surface == "の"
                && linked(no, owner, "case") =>
        {
            let owner_text = Nominal(&topic[..1]).text();
            let mechanism = matches!(head.surface.as_str(), "しくみ" | "仕組み");
            // The kana noun may be analyzed as the verb しくむ. In this
            // object phrase, the two case links prove the nominal reading.
            let repaired_owner = mechanism
                && (head.lemma.as_deref() == Some("しくむ")
                    || crate::ja_zh::mechanism::gloss(head.lemma.as_deref()).is_some())
                && linked(owner, book, "nmod");
            if !(linked(owner, head, "nmod") || repaired_owner) {
                return None;
            }
            if mechanism
                && (matches!(
                    owner.surface.as_str(),
                    "時計" | "機械" | "装置" | "エンジン"
                ) || is_transport_term(&owner_text))
            {
                return Some(format!("{owner_text}構造"));
            }
            (head.upos == Some(Upos::Noun)).then(|| Nominal(topic).text())
        }
        _ => None,
    }
}

pub(in crate::ja_zh) fn render_described_book(
    left: &[Atom],
    right: &[Atom],
) -> Option<(String, String)> {
    let (day, pivot, topic_case) = match left {
        [day, topic_case] if is_daypart_surface(&day.surface) => (day, day, topic_case),
        [day, middle, topic_case] if day.surface == "午前" && middle.surface == "中" => {
            (day, middle, topic_case)
        }
        _ => return None,
    };
    if !matches!(topic_case.surface.as_str(), "は" | "に") || !linked(topic_case, pivot, "case") {
        return None;
    }
    let [words @ .., terminal] = right else {
        return None;
    };
    let root = words.iter().position(|atom| atom.deprel == "root")?;
    let [topic @ .., inner_case, introduce, book, outer_case] = &words[..root] else {
        return None;
    };
    let subject = topic.last()?;
    let read = &words[root];
    if terminal.surface != "。"
        || read.lemma.as_deref() != Some("読む")
        || !matches!(pivot.deprel.as_str(), "nsubj" | "obl" | "advmod")
        || ![read.doc_tok_idx, introduce.doc_tok_idx, subject.doc_tok_idx].contains(&pivot.head)
        || introduce.upos != Some(Upos::Verb)
        || introduce.surface != "紹介する"
        || !linked(introduce, book, "acl")
        || !linked(book, read, "obj")
        || !linked(subject, introduce, "obj")
        || inner_case.surface != "を"
        || !linked(inner_case, subject, "case")
        || outer_case.surface != "を"
        || !linked(outer_case, book, "case")
    {
        return None;
    }
    let book_label = match book.surface.as_str() {
        "絵本" => "繪本",
        "本" => "書",
        _ => return None,
    };
    let action = match form(read, &words[root + 1..])? {
        ReadingForm::Affirmative(Aspect::Plain) => "讀一本",
        ReadingForm::Affirmative(Aspect::Past) => "讀了一本",
        ReadingForm::Affirmative(Aspect::Continuing) => "正在讀一本",
        ReadingForm::Negative { past: false } => "不讀",
        ReadingForm::Negative { past: true } => "沒有讀",
    };
    let subject = describes_book_topic(topic, book)?;
    let time = translate_single_ja_term(&day.surface, day.lemma.as_deref(), day.upos);
    Some((time, format!("{action}介紹{subject}的{book_label}。")))
}

fn moon_rabbit_book(book: Nominal<'_>) -> bool {
    matches!(book.0, [moon, first_no, rabbit, second_no, head]
        if moon.surface == "月"
            && matches!(rabbit.surface.as_str(), "うさぎ" | "ウサギ" | "兎" | "兔")
            && head.surface == "絵本"
            && first_no.surface == "の" && linked(first_no, moon, "case")
            && second_no.surface == "の" && linked(second_no, rabbit, "case")
            && linked(moon, rabbit, "nmod") && linked(rabbit, head, "nmod"))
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
    let object = if moon_rabbit_book(book)
        && frame
            .setting
            .is_some_and(|location| location.head().surface == "おはなし会")
    {
        "月兔繪本".to_owned()
    } else {
        reading_text(book)?
    };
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
    fn a_descriptive_book_stays_the_thing_read() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (source, leading, ending) in [
            (
                "午前中は、時計のしくみを紹介する本を読みました。",
                "上午讀了一本介紹",
                "構造的書。",
            ),
            (
                "午前中は、時計のしくみを紹介する本を読みませんでした。",
                "上午沒有讀介紹",
                "構造的書。",
            ),
            (
                "午後は、植物を紹介する本を読みました。",
                "下午讀了一本介紹",
                "植物的書。",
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
            assert!(
                output.target_text.starts_with(leading),
                "{source}: {}",
                output.target_text
            );
            assert!(
                output.target_text.ends_with(ending),
                "{source}: {}",
                output.target_text
            );
            assert_eq!(output.clause_alignments.len(), 2, "{source}");
        }
        let writing = analyze_and_translate(
            "午前中は、時計のしくみを紹介する本を書きました。",
            &options,
            &TranslationGlossary::new(),
            None,
            Backend::Onnx,
        )
        .unwrap();
        assert!(writing.target_text.contains("寫了") && !writing.target_text.contains("讀了"));
    }

    #[test]
    fn the_moon_rabbit_is_not_applied_to_an_unrelated_book_topic() {
        let mut options = TranslateOptions::new(TargetVariant::ZhHant);
        options.source_hint = Some(TargetVariant::Ja);
        for (theme, lunar) in [("月", true), ("星", false)] {
            let source = format!(
                "図書館のおはなし会で、司会者は{theme}のうさぎの絵本を子どもたちに読みました。"
            );
            let output = analyze_and_translate(
                &source,
                &options,
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap();
            assert_eq!(output.target_text.contains("月兔繪本"), lunar, "{source}");
            assert!(output.target_text.contains("讀給孩子們聽了"), "{source}");
        }
    }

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
