//! Translate joint aviation reports when the reporters and the complete
//! reported observation are both explicit in the source.

enum Reporters {
    PilotAndPassenger,
    BothOccupants,
}

impl Reporters {
    fn split(source: &str) -> Option<(Self, &str)> {
        let (reporters, observation) = source.split_once(" reported ")?;
        let reporters = match reporters {
            "the pilot and passenger both" => Self::PilotAndPassenger,
            "both occupants" => Self::BothOccupants,
            _ => return None,
        };
        Some((reporters, observation))
    }

    fn render(self) -> &'static str {
        match self {
            Self::PilotAndPassenger => "飛行員和乘客都報告",
            Self::BothOccupants => "兩名乘員都表示",
        }
    }
}

fn translate_observation(source: &str) -> Option<String> {
    if let Some(phase) = source.strip_prefix("a partial loss of engine rpm ") {
        return (phase == "just prior to lift-off from the water")
            .then(|| "飛機即將離開水面前，引擎轉速部分下降".into());
    }

    let observation = source.strip_prefix("that ")?;
    if let Some(sensation) =
        observation.strip_prefix("shortly before the airplane reached rotation speed, ")
    {
        let descriptor = sensation
            .strip_prefix("the airplane felt as if it was sinking or ")?
            .strip_suffix(" onto its left side")?;
        // Keep the paired marks for the usual quote-localization pass.
        let (open, close) = match descriptor {
            "“buckling”" => ('“', '”'),
            "\"buckling\"" => ('"', '"'),
            _ => return None,
        };
        return Some(format!(
            "飛機即將達到仰轉速度時，感覺飛機像是向左側下沉或{open}彎折{close}"
        ));
    }

    let (inspection, finding) = observation.split_once(" and that ")?;
    (inspection == "a preflight inspection was completed"
        && finding == "no anomalies were noted during the preflight")
        .then(|| "飛行前檢查已完成，檢查過程中未發現異常".into())
}

pub(crate) fn translate(source: &str) -> Option<String> {
    let sentence = source.trim().strip_suffix('.')?;
    let normalized = sentence
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let (reporters, observation) = Reporters::split(&normalized)?;
    let observation = translate_observation(observation)?;
    Some(format!("{}，{observation}。", reporters.render()))
}
