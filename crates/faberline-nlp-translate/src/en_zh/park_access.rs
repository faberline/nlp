//! Accessible actors, vehicles, and permit scope in complete park rules.

pub(crate) fn translate_park_access(source: &str) -> Option<String> {
    if let Some((question, _)) = translate_drive_question(source) {
        return Some(question);
    }
    if let Some((permission, _)) = translate_restricted_driving(source) {
        return Some(permission);
    }
    let (body, stop) = statement_body(source)?;
    let result = permit_holders(&body)
        .or_else(|| permit_scope(&body))
        .or_else(|| agency_vehicle_access(&body))?;
    Some(format!("{result}{stop}"))
}

pub(super) fn translate_driving_exchange(question: &str, answer: &str) -> Option<Vec<String>> {
    let (question, question_place) = translate_drive_question(question)?;
    let (answer, answer_place) = translate_restricted_driving(answer)?;
    (question_place == answer_place).then_some(vec![question, answer])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DrivePlace {
    Park,
    Beach,
    OffRoadRoutes,
    ParkRoads,
    DesignatedRoutes,
}

fn translate_drive_question(source: &str) -> Option<(String, DrivePlace)> {
    if !source.is_ascii() {
        return None;
    }
    let body = source.strip_suffix('?')?.to_ascii_lowercase();
    let driving = body.strip_prefix("can i drive ")?;
    let (mode, destination, place) = [
        (" into the park", "進園區", DrivePlace::Park),
        (" on orv routes", "走越野車路線", DrivePlace::OffRoadRoutes),
        (" on the beach", "上沙灘", DrivePlace::Beach),
    ]
    .into_iter()
    .find_map(|(location, rendered, place)| {
        Some((driving.strip_suffix(location)?, rendered, place))
    })?;
    let vehicle = match mode {
        "my own vehicle" => "自己的車",
        "my two-wheel-drive vehicle" => "自己的兩輪驅動車",
        "my car" => "車",
        _ => return None,
    };
    Some((format!("我可以開{vehicle}{destination}嗎？"), place))
}

fn translate_restricted_driving(source: &str) -> Option<(String, DrivePlace)> {
    let (body, stop) = statement_body(source)?;
    let restriction = body.strip_prefix("only authorized ")?;
    let (vehicles, place) = restriction.split_once(" may be driven ")?;
    let vehicles = match vehicles {
        "government and emergency vehicles" => "獲准的政府車輛和獲准的緊急車輛",
        "government vehicles" => "獲准的政府車輛",
        "emergency vehicles" => "獲准的緊急車輛",
        "vehicles" => "獲准的車輛",
        _ => return None,
    };
    let (action, place) = match place {
        "on the beach" => ("在沙灘上行駛", DrivePlace::Beach),
        "on park roads" => ("在園區道路上行駛", DrivePlace::ParkRoads),
        "on designated routes" => ("在指定路線上行駛", DrivePlace::DesignatedRoutes),
        "on orv routes" => ("在越野車路線上行駛", DrivePlace::OffRoadRoutes),
        "into the park" => ("駛入園區", DrivePlace::Park),
        _ => return None,
    };
    Some((format!("只有{vehicles}可以{action}{stop}"), place))
}

fn permit_holders(body: &str) -> Option<&'static str> {
    let holders = body
        .strip_prefix("only the authorized holder and their ")?
        .strip_suffix(" may conduct business under this permit")?;
    matches!(holders, "employee" | "employees" | "employee(s)")
        .then_some("只有獲授權的持有人及其員工可以依這份許可營業")
}

fn permit_scope(body: &str) -> Option<&'static str> {
    let scope = body
        .strip_prefix("the permit is only for use of the specific ")?
        .strip_suffix(" designated on the permit")?;
    Some(match scope {
        "area and time period" => "這份許可只適用於許可證上指定的區域與時段",
        "area" => "這份許可只適用於許可證上指定的區域",
        "time period" => "這份許可只適用於許可證上指定的時段",
        _ => return None,
    })
}

fn agency_vehicle_access(body: &str) -> Option<&'static str> {
    let vehicles = body
        .strip_prefix("vehicles from nps and ")?
        .strip_suffix(" have access to all tracts")?;
    match vehicles {
        "emergency vehicles (police/firefighting/ambulance)" => {
            Some("國家公園管理局的車輛及緊急應變車輛（警車、消防車、救護車）可進入所有區段")
        }
        "emergency vehicles" => Some("國家公園管理局的車輛及緊急應變車輛可進入所有區段"),
        _ => None,
    }
}

pub(super) fn statement_body(source: &str) -> Option<(String, &'static str)> {
    if !source.is_ascii() {
        return None;
    }
    let (body, stop) = match source.strip_suffix('.') {
        Some(body) => (body, "。"),
        None => (source, ""),
    };
    Some((body.to_ascii_lowercase(), stop))
}
