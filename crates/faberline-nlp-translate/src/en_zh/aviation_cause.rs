//! Complete causal clauses in aviation narratives. A belief remains attributed
//! to its holder, and an indirect report covers both the action and the cause.

pub(crate) fn translate_aviation_cause(source: &str) -> Option<String> {
    let body = source.strip_suffix('.')?.to_ascii_lowercase();
    let body = body.replace('’', "'");
    let (attribution, clause) = Attribution::parse(&body)?;
    let (action, reason) = if let Some((action, reason)) = clause.split_once(" because ") {
        (Action::parse(action)?, Reason::clause(reason)?)
    } else if let Some((action, reason)) = clause.split_once(", due to ") {
        if reason != "a lack of airspeed" {
            return None;
        }
        (Action::parse(action)?, Reason::LowAirspeed)
    } else {
        let (reason, action) = clause.strip_prefix("with ")?.split_once(", he ")?;
        if reason != "no airports within gliding distance" {
            return None;
        }
        (Action::parse(action)?, Reason::NoReachableAirport)
    };
    let (prefix, actor) = attribution.render();
    let predicate = action.render();
    let translation = match reason {
        Reason::Belief(belief) => {
            format!("{prefix}{actor}{predicate}，因為{}。", belief.render())
        }
        Reason::NoReachableAirport if matches!(action, Action::ChooseLanding(_)) => {
            format!("{prefix}因為滑翔距離內沒有機場，{actor}{predicate}。")
        }
        Reason::LowAirspeed if matches!(action, Action::AbortTakeoff(_)) => {
            format!("{prefix}{actor}因空速不足，{predicate}。")
        }
        Reason::MostFuel if matches!(action, Action::SwitchFuel { .. }) => {
            // The action names two tanks. Keep the source pronoun unresolved.
            format!("{prefix}{actor}{predicate}，因為該油箱的燃油最多。")
        }
        _ => return None,
    };
    Some(translation)
}

enum Attribution {
    Narrative,
    Pilot,
    RelayedByInspector,
    Student,
    Pronoun,
}

impl Attribution {
    fn parse(body: &str) -> Option<(Self, &str)> {
        if let Some(clause) = body.strip_prefix("according to the student, he ") {
            return Some((Self::Student, clause));
        }
        if let Some(clause) = body.strip_prefix("according to the inspector, the pilot ") {
            return Some((Self::RelayedByInspector, stated_action(clause)?));
        }
        if let Some(clause) = body.strip_prefix("he ") {
            // The source does not name the reporter in this sentence.
            return Some((Self::Pronoun, stated_action(clause)?));
        }
        let clause = body.strip_prefix("the pilot ")?;
        if let Some(action) = stated_action(clause) {
            return Some((Self::Pilot, action));
        }
        Some((Self::Narrative, clause))
    }

    fn render(&self) -> (&'static str, &'static str) {
        match self {
            Self::Narrative => ("", "飛行員"),
            Self::Pilot => ("飛行員表示，", "他"),
            Self::RelayedByInspector => ("據檢查員轉述，飛行員表示，", "他"),
            Self::Student => ("據這名學員所述，", "他"),
            Self::Pronoun => ("他表示，", "他"),
        }
    }
}

fn stated_action(source: &str) -> Option<&str> {
    let complement = source
        .strip_prefix("stated that ")
        .or_else(|| source.strip_prefix("reported that "))?;
    if complement.starts_with("with ") {
        // The leading reason has its own delimiter and an explicit actor
        // before the effect. Check both when parsing the reason.
        return Some(complement);
    }
    complement.strip_prefix("he ")
}

enum Action {
    AbortTakeoff(bool),
    GoAround(&'static str),
    LowerNose,
    ChooseLanding(&'static str),
    SwitchFuel { from: Wing, to: Wing },
}

impl Action {
    fn parse(source: &str) -> Option<Self> {
        if let Some(number) = source
            .strip_prefix("made ")
            .and_then(|clause| clause.strip_suffix(" balked landing go-arounds"))
        {
            let number = match number {
                "two" => "兩",
                "three" => "三",
                _ => return None,
            };
            return Some(Self::GoAround(number));
        }
        if let Some(tanks) = source.strip_prefix("then switched from ") {
            let (from, to) = tanks.split_once(" to ")?;
            let from = Wing::parse_tank(from)?;
            let to = Wing::parse_tank(to)?;
            return (from != to).then_some(Self::SwitchFuel { from, to });
        }
        Some(match source {
            "aborted the takeoff" => Self::AbortTakeoff(false),
            "aborted the takeoff, near the end of the runway" => Self::AbortTakeoff(true),
            "pushed the nose down during the landing flare" => Self::LowerNose,
            "selected a field for a forced landing" | "selected a field for the forced landing" => {
                Self::ChooseLanding("選了一塊空地迫降")
            }
            "elected to land in a farmer's field" => Self::ChooseLanding("選擇降落在一塊農田"),
            _ => return None,
        })
    }

    fn render(&self) -> String {
        match self {
            Self::AbortTakeoff(false) => "中止起飛".into(),
            Self::AbortTakeoff(true) => "在跑道末端附近中止起飛".into(),
            Self::GoAround(number) => format!("{number}次中止降落並重飛"),
            Self::LowerNose => "在降落拉平時壓低機頭".into(),
            Self::ChooseLanding(predicate) => (*predicate).into(),
            Self::SwitchFuel { from, to } => {
                format!("接著把供油來源從{}切換到{}", from.render(), to.render())
            }
        }
    }
}

#[derive(PartialEq, Eq)]
enum Wing {
    Left,
    Right,
}

impl Wing {
    fn parse_tank(source: &str) -> Option<Self> {
        match source
            .strip_prefix("the ")?
            .strip_suffix("-wing fuel tank")?
        {
            "left" => Some(Self::Left),
            "right" => Some(Self::Right),
            _ => None,
        }
    }

    fn render(&self) -> &'static str {
        match self {
            Self::Left => "左翼油箱",
            Self::Right => "右翼油箱",
        }
    }
}

enum Reason {
    Belief(Belief),
    NoReachableAirport,
    LowAirspeed,
    MostFuel,
}

impl Reason {
    fn clause(source: &str) -> Option<Self> {
        if let Some(belief) = source.strip_prefix("he thought ") {
            return Some(Self::Belief(Belief::parse(belief)?));
        }
        Some(match source {
            "no airport was within gliding distance"
            | "no airports were within gliding distance" => Self::NoReachableAirport,
            "it contained the most fuel" => Self::MostFuel,
            _ => return None,
        })
    }
}

enum Belief {
    TooFast,
    TooHigh,
    DoorOpen,
}

impl Belief {
    fn parse(source: &str) -> Option<Self> {
        Some(match source.strip_prefix("that ").unwrap_or(source) {
            "he was too fast" => Self::TooFast,
            "he was too high" => Self::TooHigh,
            "the passenger's door was open" => Self::DoorOpen,
            _ => return None,
        })
    }

    fn render(&self) -> &'static str {
        match self {
            Self::TooFast => "他認為速度太快",
            Self::TooHigh => "他認為當時飛得太高",
            Self::DoorOpen => "他以為乘客座旁的艙門開著",
        }
    }
}
