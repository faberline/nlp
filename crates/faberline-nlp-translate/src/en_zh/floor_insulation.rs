//! Preserve the actor, obligation and contact surface in supported floor
//! insulation instructions.

use faberline_nlp::{Span, doc::Relation};

use super::initial_condition::has_initial_if_boundary;

fn space_without_heating_or_cooling(condition: &str) -> Option<&'static str> {
    match condition.strip_prefix("if you have an unconditioned ")? {
        "basement" => Some("地下室"),
        "crawlspace" | "crawl space" => Some("地板下的低矮空間"),
        "basement or crawlspace" | "basement or crawl space" => Some("地下室或地板下的低矮空間"),
        _ => None,
    }
}

fn contact_surface(phrase: &str) -> Option<&'static str> {
    match phrase {
        "the floor above" => Some("上方地板的底面"),
        "the rim joist" => Some("邊托梁"),
        "the exterior rim board" => Some("外側的邊板"),
        _ => None,
    }
}

fn contractor_advice(condition: &str, advice: &str) -> Option<String> {
    let space = space_without_heating_or_cooling(condition)?;
    let placement = advice.strip_prefix("your contractor should fully install insulation ")?;
    let surface =
        contact_surface(placement.strip_prefix("between the floor joists and against ")?)?;
    Some(format!(
        "如果{space}沒有暖氣或冷氣，你的承包商應在地板托梁之間完整裝設隔熱材料，並讓材料貼緊{surface}。"
    ))
}

fn permanent_contact_requirement(instruction: &str) -> Option<String> {
    let (action, surface) =
        instruction.split_once(" such that the insulation maintain permanent contact with ")?;
    let subject = match action.strip_suffix(" must be insulated")? {
        "rim joists" => "邊托梁",
        _ => return None,
    };
    Some(format!(
        "{subject}必須裝設隔熱材料，且隔熱材料必須永久貼合{}。",
        contact_surface(surface)?
    ))
}

pub(crate) fn translate(source: &str, sentence: Span, relations: &[Relation]) -> Option<String> {
    // Offsets in these frames count ASCII characters.
    if !source.is_ascii() {
        return None;
    }
    let body = source.strip_suffix('.')?.to_ascii_lowercase();
    let Some((condition, advice)) = body.split_once(", ") else {
        return permanent_contact_requirement(&body);
    };
    let comma = sentence.start_char + condition.len();
    let proven_boundary = |end_char| {
        has_initial_if_boundary(
            sentence.start_char,
            comma,
            Span {
                start_char: comma + 2,
                end_char,
            },
            relations,
        )
    };
    if condition == "if using batts" {
        let (placement, exclusions) = advice.split_once(" without ")?;
        let surface = contact_surface(
            placement.strip_prefix("just cut the insulation to fit and place against ")?,
        )?;
        let tail = exclusions.strip_prefix("compression")?;
        if tail != ", gaps, or voids" {
            return None;
        }
        // The analyzer can end the condition's consequence at the first
        // exclusion. Require the complete list above before allowing that span.
        let first_exclusion_end = sentence.start_char + body.len() - tail.len();
        if !proven_boundary(sentence.end_char) && !proven_boundary(first_exclusion_end) {
            return None;
        }
        return Some(format!(
            "如果使用片狀隔熱材料，只要裁成合適的尺寸，再貼著{surface}放好。材料不要壓縮，也不要留下縫隙或空洞。"
        ));
    }
    if !proven_boundary(sentence.end_char) {
        return None;
    }
    contractor_advice(condition, advice)
}
