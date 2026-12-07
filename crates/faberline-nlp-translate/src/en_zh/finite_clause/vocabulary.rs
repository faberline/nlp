//! First-party MIT glosses. Each entry has a supported reading and number.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    Person,
    Organization,
    Document,
    Request,
    Information,
    Description,
    Statistics,
    Place,
    Opening,
    Equipment,
    Container,
    Paper,
    Medium,
    Format,
    Time,
}

use Class::*;

pub(super) struct Entry {
    singular: &'static str,
    plural: &'static str,
    pub(super) chinese: &'static str,
    pub(super) class: Class,
    pub(super) unit: &'static str,
}

const fn term(
    singular: &'static str,
    plural: &'static str,
    chinese: &'static str,
    class: Class,
    unit: &'static str,
) -> Entry {
    Entry {
        singular,
        plural,
        chinese,
        class,
        unit,
    }
}

const TERMS: &[Entry] = &[
    term("agency", "agencies", "機關", Organization, "個"),
    term("applicant", "applicants", "申請人", Person, "位"),
    term("application", "applications", "申請", Request, "份"),
    term("box", "boxes", "箱子", Container, "個"),
    term("camera", "cameras", "相機", Equipment, "台"),
    term("canyon", "canyons", "峽谷", Place, "座"),
    term("cell phone", "cell phones", "手機", Equipment, "支"),
    term("census bureau", "", "美國人口普查局", Organization, ""),
    term("container", "containers", "容器", Container, "個"),
    term("copy", "copies", "副本", Document, "份"),
    term("data", "", "資料", Information, ""),
    term("description", "descriptions", "描述", Description, ""),
    term("document", "documents", "文件", Document, "份"),
    term("door", "doors", "門", Opening, "扇"),
    term("email", "emails", "電子郵件", Medium, "封"),
    term("employee", "employees", "員工", Person, "位"),
    term("fax", "faxes", "傳真", Medium, "份"),
    term("file", "files", "檔案", Document, "個"),
    term("foia request", "foia requests", "FOIA 申請", Request, "份"),
    term("form", "forms", "表單", Document, "份"),
    term("format", "formats", "格式", Format, "種"),
    term("holiday", "holidays", "假日", Time, "個"),
    term("hours of operation", "", "開放時間", Time, ""),
    term("information", "", "資訊", Information, ""),
    term("instruction", "instructions", "說明", Document, "則"),
    term("mail", "", "郵寄", Medium, ""),
    term("map", "maps", "地圖", Document, "張"),
    term("paper", "papers", "紙張", Paper, "張"),
    term("park", "parks", "公園", Place, "座"),
    term("pencil", "pencils", "鉛筆", Equipment, "支"),
    term("permit", "permits", "許可證", Document, "張"),
    term("porch", "porches", "門廊", Place, "座"),
    term("record", "records", "紀錄", Document, "筆"),
    term("report", "reports", "報告", Document, "份"),
    term("request", "requests", "申請", Request, "份"),
    term("research room", "research rooms", "研究室", Place, "間"),
    term("researcher", "researchers", "研究人員", Person, "位"),
    term("rope", "ropes", "繩索", Equipment, "條"),
    term("shelter", "shelters", "避難處", Place, "處"),
    term("statistics", "", "統計資料", Statistics, ""),
    term("table", "tables", "表格", Document, "份"),
    term("trail", "trails", "步道", Place, "條"),
    term("trip plan", "trip plans", "行程計畫", Document, "份"),
    term("vehicle", "vehicles", "車輛", Place, "輛"),
    term("visitor", "visitors", "訪客", Person, "位"),
    term("window", "windows", "窗戶", Opening, "扇"),
];

pub(super) fn noun(source: &str) -> Option<(&'static Entry, bool)> {
    TERMS.iter().find_map(|entry| {
        if entry.singular == source {
            Some((
                entry,
                matches!(source, "data" | "hours of operation" | "statistics"),
            ))
        } else if !entry.plural.is_empty() && entry.plural == source {
            Some((entry, true))
        } else {
            None
        }
    })
}

pub(super) fn adjective(source: &str, class: Class) -> Option<&'static str> {
    Some(match (source, class) {
        ("approved", Document | Request) => "已核准的",
        ("completed", Document | Request) => "已填妥的",
        ("blank", Paper) => "空白",
        ("digital", Document | Equipment) => "數位",
        ("important", Document | Information) => "重要",
        ("original", Document) => "原始",
        ("printed", Document) => "紙本",
        ("reasonable", Description) => "合理",
        ("safe", Place) => "安全的",
        ("waterproof", Container) => "防水",
        _ => return None,
    })
}
