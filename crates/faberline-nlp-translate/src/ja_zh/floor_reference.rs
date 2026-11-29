//! Resolve 床上 from local flood or clinical context.

use super::{Atom, Upos, dasu_case_link, is_japanese_numeral, normalize_decimal_digits};

const FLOOD: &str = "__ja_floor_reference_flood";
const FLOOD_OUTCOME: &str = "__ja_floor_reference_flood_outcome";
const BED_REST: &str = "__ja_floor_reference_bed_rest";
const ABOVE: &str = "__ja_floor_reference_above";
const BELOW: &str = "__ja_floor_reference_below";
const HEIGHT: &str = "__ja_floor_reference_height:";

fn touches(left: &Atom, right: &Atom) -> bool {
    !left.is_locked && !right.is_locked && left.span.end_char == right.span.start_char
}

fn boundary(atom: &Atom) -> bool {
    atom.is_locked
        || matches!(
            atom.surface.as_str(),
            "、" | "，" | "," | "。" | "！" | "？" | "；" | "「" | "」" | "『" | "』"
        )
}

fn water(atom: &Atom) -> bool {
    matches!(
        atom.surface.as_str(),
        "水" | "水位" | "水面" | "浸水" | "洪水" | "雨水"
    )
}

fn water_movement(atom: &Atom) -> bool {
    let matches = |word| {
        matches!(
            word,
            "来る"
                | "来"
                | "くる"
                | "き"
                | "達する"
                | "達し"
                | "達"
                | "上がる"
                | "上がっ"
                | "上がり"
                | "上昇"
                | "つかる"
                | "つかっ"
                | "つかり"
                | "浸かる"
                | "浸かっ"
                | "浸かり"
        )
    };
    matches(&atom.surface) || atom.lemma.as_deref().is_some_and(matches)
}

fn measure(atoms: &[Atom]) -> Option<(&Atom, &str)> {
    let [floor, amount, unit, ..] = atoms else {
        return None;
    };
    if !touches(floor, amount)
        || !touches(amount, unit)
        || amount.upos != Some(Upos::Num)
        || !is_japanese_numeral(&amount.surface)
    {
        return None;
    }
    let name = match unit.surface.as_str() {
        "センチ" | "cm" => "公分",
        "メートル" | "m" => "公尺",
        _ => return None,
    };
    Some((amount, name))
}

fn floor_context(atoms: &[Atom], index: usize, case: usize) -> bool {
    let before = &atoms[..index];
    let after = &atoms[case..];
    let preceding = &before[before.iter().rposition(boundary).map_or(0, |i| i + 1)..];
    let following = &after[..after.iter().position(boundary).unwrap_or(after.len())];
    let [particle, rest @ ..] = following else {
        return false;
    };
    let location = &atoms[case - 1];
    if !dasu_case_link(location, particle)
        || !matches!(particle.surface.as_str(), "まで" | "に" | "から")
    {
        return false;
    }
    let related_water = |surface: &Atom, particle: &Atom, movement: &Atom| {
        water(surface)
            && dasu_case_link(surface, particle)
            && matches!(surface.deprel.as_str(), "nsubj" | "obl")
            && movement.doc_tok_idx.is_some()
            && surface.head == movement.doc_tok_idx
            && location.head == movement.doc_tok_idx
            && water_movement(movement)
    };
    if let [source, case, movement, ..] = rest
        && touches(case, movement)
        && matches!(case.surface.as_str(), "に" | "が")
        && related_water(source, case, movement)
    {
        return true;
    }
    let [movement, ..] = rest else {
        return false;
    };
    preceding.windows(2).any(|pair| {
        matches!(pair[1].surface.as_str(), "は" | "が")
            && related_water(&pair[0], &pair[1], movement)
    })
}

fn same_flood_contrast(atoms: &[Atom], index: usize) -> bool {
    let [lower, through, copula, ..] = &atoms[index..] else {
        return false;
    };
    if !touches(lower, through)
        || through.surface != "まで"
        || !touches(through, copula)
        || !matches!(copula.surface.as_str(), "でし" | "で" | "です" | "だ")
    {
        return false;
    }
    let earlier = &atoms[..index];
    let Some(comma) = earlier.iter().rposition(boundary) else {
        return false;
    };
    if !matches!(earlier[comma].surface.as_str(), "、" | "，" | ",")
        || !matches!(
            earlier[..comma].last().map(|atom| atom.surface.as_str()),
            Some("が" | "けれど" | "けれども")
        )
    {
        return false;
    }
    let prior_clause = earlier[..comma]
        .iter()
        .rposition(boundary)
        .map_or(0, |i| i + 1);
    earlier[comma + 1..]
        .iter()
        .any(|atom| matches!(atom.surface.as_str(), "家" | "家屋" | "住宅" | "建物"))
        && (prior_clause..comma)
            .any(|i| atoms[i].surface == "床上" && floor_context(atoms, i, i + 1))
}

fn flood_outcome(atoms: &[Atom]) -> Option<Atom> {
    let [floor, flood, particle, change, ..] = atoms else {
        return None;
    };
    if particle.surface != "に"
        || !dasu_case_link(flood, particle)
        || !touches(particle, change)
        || change.lemma.as_deref() != Some("なる")
        || change.doc_tok_idx.is_none()
        || flood.head != change.doc_tok_idx
    {
        return None;
    }
    let mut predicate = change.clone();
    predicate.span.start_char = floor.span.start_char;
    predicate.lemma = Some(FLOOD_OUTCOME.to_owned());
    Some(predicate)
}

pub(super) fn normalize(atoms: &mut Vec<Atom>) {
    for index in (0..atoms.len()).rev() {
        let floor = &atoms[index];
        if floor.is_locked || floor.upos != Some(Upos::Noun) {
            continue;
        }
        if floor.surface == "床下" && same_flood_contrast(atoms, index) {
            atoms[index].lemma = Some(BELOW.to_owned());
            continue;
        }
        if floor.surface != "床上" {
            continue;
        }
        if let Some(tail) = atoms.get(index + 1)
            && touches(floor, tail)
            && tail.doc_tok_idx.is_some()
            && floor.head == tail.doc_tok_idx
            && let Some(marker) = match tail.surface.as_str() {
                "浸水" => Some(FLOOD),
                "安静" => Some(BED_REST),
                _ => None,
            }
        {
            if marker == FLOOD
                && let Some(event) = flood_outcome(&atoms[index..])
            {
                atoms.splice(index..index + 4, [event]);
                continue;
            }
            // The final part carries the compound's case and predicate links.
            let mut phrase = tail.clone();
            phrase.surface.insert_str(0, &floor.surface);
            phrase.span.start_char = floor.span.start_char;
            phrase.lemma = Some(marker.to_owned());
            phrase.upos = Some(Upos::Noun);
            atoms.splice(index..=index + 1, [phrase]);
        } else if let Some((amount, unit)) = measure(&atoms[index..])
            && floor_context(atoms, index, index + 3)
        {
            let count = normalize_decimal_digits(&amount.surface);
            let mut phrase = atoms[index + 2].clone();
            phrase.span.start_char = floor.span.start_char;
            phrase.surface.clone_from(&floor.surface);
            phrase.lemma = Some(format!("{HEIGHT}地板上方{count}{unit}"));
            phrase.upos = Some(Upos::Noun);
            atoms.splice(index..=index + 2, [phrase]);
        } else if floor_context(atoms, index, index + 1) {
            atoms[index].lemma = Some(ABOVE.to_owned());
        }
    }
}

pub(super) fn render<'a>(surface: &str, lemma: Option<&'a str>) -> Option<&'a str> {
    match (surface, lemma?) {
        ("床上浸水", FLOOD) => Some("淹水到地板以上"),
        (_, FLOOD_OUTCOME) => Some("淹到地板以上"),
        ("床上安静", BED_REST) => Some("臥床休息"),
        ("床上", ABOVE) => Some("地板以上"),
        ("床下", BELOW) => Some("地板下方"),
        ("床上", height) => height.strip_prefix(HEIGHT),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::{TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate};
    use faberline_nlp::doc::model::Backend;

    #[test]
    fn floor_reference_uses_local_context_and_preserves_other_readings() {
        let data: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/data/ja_zh/inherited_noun_context_dev_v1.json"
        ))
        .unwrap();
        let translate = |id| {
            let name = format!("floor-bed-{id}");
            let case = data["items"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["id"] == name)
                .unwrap();
            analyze_and_translate(
                case["jp"].as_str().unwrap(),
                &TranslateOptions::new(TargetVariant::ZhHant),
                &TranslationGlossary::new(),
                None,
                Backend::Onnx,
            )
            .unwrap()
        };

        for (id, expected) in [
            ("flood-compound", "淹到地板以上"),
            ("flood-height", "地板上方30公分"),
            ("flood-floor-contrast", "地板下方"),
            ("clinical-rest", "臥床休息"),
        ] {
            let translated = translate(id);
            assert!(
                translated.target_text.contains(expected),
                "{id}: {}",
                translated.target_text
            );
        }

        let control = translate("separate-context-control");
        assert!(control.sentences[0].target_text.contains("床上"));
        assert!(!control.sentences[0].target_text.contains("地板"));
        assert!(control.sentences[1].target_text.contains("地板以上"));
        let negative = translate("flood-negative");
        assert!(negative.target_text.contains("沒有淹到地板以上"));
        assert_eq!(translate("ambiguous").target_text, "床上。");
    }
}
