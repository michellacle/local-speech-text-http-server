use regex::{Captures, Regex};
use std::sync::LazyLock;

const DIGITS: [&str; 10] = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];
const UNITS: [&str; 16] = [
    "", "十", "百", "千", "万", "十", "百", "千", "亿", "十", "百", "千", "万", "十", "百", "千",
];

static DATE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(\d{2,4}年)?(\d{1,2}月)?(\d{1,2}日)?").unwrap());
static DATE_NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+").unwrap());
static FRACTION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\d+)/(\d+)").unwrap());
static PERCENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(-?(?:\d+\.)?\d+)%").unwrap());
static CELSIUS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\d+)℃").unwrap());
static NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"-?(?:\d+\.)?\d+").unwrap());

fn digit(c: char) -> Option<usize> {
    match c {
        '0'..='9' => Some(c as usize - '0' as usize),
        '０'..='９' => Some(c as usize - '０' as usize),
        _ => None,
    }
}

fn cardinal(text: &str) -> Option<String> {
    let negative = text.starts_with('-');
    let text = text.strip_prefix('-').unwrap_or(text);
    let (integer, decimal) = text.split_once('.').unwrap_or((text, ""));
    let digits = integer.chars().map(digit).collect::<Option<Vec<_>>>()?;
    let decimal = decimal.chars().map(digit).collect::<Option<Vec<_>>>()?;
    let significant = digits.iter().position(|&d| d != 0).unwrap_or(digits.len());
    let digits = &digits[significant..];
    if digits.len() > UNITS.len() {
        return None;
    }
    let mut result = String::new();
    for (i, &d) in digits.iter().enumerate() {
        let position = digits.len() - i - 1;
        if d != 0 || position % 4 == 0 {
            result.push_str(DIGITS[d]);
            result.push_str(UNITS[position]);
        }
        if d == 0 && i > 0 && !result.ends_with('零') {
            result.push('零');
        }
    }
    let result = result
        .replace("零零", "零")
        .replace("零万", "万")
        .replace("零亿", "亿")
        .replace("亿万", "亿");
    let result = result.trim_matches('零');
    let result = if result.starts_with("一十") {
        result.strip_prefix('一').unwrap()
    } else if result.is_empty() {
        "零"
    } else {
        result
    };
    let mut out = if negative {
        "负".to_owned()
    } else {
        String::new()
    };
    out.push_str(result);
    if !decimal.is_empty() {
        out.push('点');
        out.extend(decimal.into_iter().take(16).map(|d| DIGITS[d]));
    }
    Some(out)
}

fn date(raw: &str) -> String {
    DATE_NUMBER
        .replace_all(raw, |capture: &Captures| {
            let word = capture.get(0).unwrap();
            if raw[word.end()..].starts_with('年') {
                word.as_str()
                    .chars()
                    .map(|c| digit(c).map(|d| DIGITS[d]))
                    .collect::<Option<String>>()
            } else {
                cardinal(word.as_str())
            }
            .unwrap_or_else(|| word.as_str().to_owned())
        })
        .into_owned()
}

pub fn normalize(input: &str) -> String {
    let text = DATE.replace_all(input, |capture: &Captures| date(&capture[0]));
    let text = FRACTION.replace_all(&text, |c: &Captures| {
        match (cardinal(&c[1]), cardinal(&c[2])) {
            (Some(top), Some(bottom)) => format!("{bottom}分之{top}"),
            _ => c[0].to_owned(),
        }
    });
    let text = PERCENT.replace_all(&text, |c: &Captures| {
        cardinal(&c[1]).map_or_else(|| c[0].to_owned(), |n| format!("百分之{n}"))
    });
    let text = CELSIUS.replace_all(&text, |c: &Captures| {
        cardinal(&c[1]).map_or_else(|| c[0].to_owned(), |n| format!("{n}摄氏度"))
    });
    NUMBER
        .replace_all(&text, |c: &Captures| {
            cardinal(&c[0]).unwrap_or_else(|| c[0].to_owned())
        })
        .into_owned()
}
