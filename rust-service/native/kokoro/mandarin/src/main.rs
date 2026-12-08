mod numbers;

use jieba_rs::Jieba;
use std::{
    collections::HashMap,
    error::Error,
    fs::{self, File},
    io::{self, BufReader, Read, Write},
    path::Path,
};

type Table = HashMap<String, String>;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Frontend {
    jieba: Jieba,
    characters: Table,
    phrases: Table,
    syllables: Table,
    max_phrase_chars: usize,
}

fn table(path: &Path) -> Result<Table> {
    let mut table = HashMap::new();
    for line in fs::read_to_string(path)?.lines() {
        let (key, value) = line.split_once('\t').ok_or("malformed table row")?;
        if key.is_empty() || value.is_empty() || table.insert(key.into(), value.into()).is_some() {
            return Err(format!("invalid table: {}", path.display()).into());
        }
    }
    Ok(table)
}

fn is_han(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

fn punctuation(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        out.push_str(match c {
            '、' | '，' => ", ",
            '。' | '．' => ". ",
            '！' => "! ",
            '：' => ": ",
            '；' => "; ",
            '？' => "? ",
            '«' | '《' | '「' | '【' => " “",
            '»' | '》' | '」' | '】' => "” ",
            '（' => " (",
            '）' => ") ",
            _ => {
                out.push(c);
                continue;
            }
        });
    }
    out
}

impl Frontend {
    fn load(assets: &Path) -> Result<Self> {
        let jieba = Jieba::with_dict(&mut BufReader::new(File::open(assets.join("jieba.dict"))?))?;
        let characters = table(&assets.join("characters.tsv"))?;
        let phrases = table(&assets.join("phrases.tsv"))?;
        let syllables = table(&assets.join("syllables.tsv"))?;
        let max_phrase_chars = phrases
            .keys()
            .map(|word| word.chars().count())
            .max()
            .ok_or("empty phrase dictionary")?;
        Ok(Self {
            jieba,
            characters,
            phrases,
            syllables,
            max_phrase_chars,
        })
    }

    fn word(&self, mut word: &str, out: &mut String) -> Result<()> {
        while !word.is_empty() {
            // Pypinyin does a second, longest-valid-phrase pass within each
            // Jieba word. A dictionary prefix alone is not a phrase match.
            let mut boundaries = word
                .char_indices()
                .skip(1)
                .map(|(i, _)| i)
                .chain([word.len()])
                .take(self.max_phrase_chars)
                .collect::<Vec<_>>();
            let mut match_ = None;
            while let Some(end) = boundaries.pop() {
                if let Some(reading) = self.phrases.get(&word[..end]) {
                    match_ = Some((end, reading));
                    break;
                }
            }
            let (end, reading) = if let Some(matched) = match_ {
                matched
            } else {
                let first = word.chars().next().unwrap();
                let end = first.len_utf8();
                (
                    end,
                    self.characters
                        .get(&word[..end])
                        .ok_or_else(|| format!("no reading for U+{:04X}", first as u32))?,
                )
            };
            for syllable in reading.split_whitespace() {
                out.push_str(
                    self.syllables
                        .get(syllable)
                        .ok_or("unsupported syllable in legacy IPA table")?,
                );
            }
            word = &word[end..];
        }
        Ok(())
    }

    fn phonemize(&self, text: &str) -> Result<String> {
        let text = punctuation(&numbers::normalize(text));
        let mut out = String::new();
        let mut runs = text.trim();
        while let Some(first) = runs.chars().next() {
            let han = is_han(first);
            let end = runs.find(|c| is_han(c) != han).unwrap_or(runs.len());
            let (run, rest) = runs.split_at(end);
            if han {
                for (i, word) in self.jieba.cut(run, true).into_iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    self.word(word, &mut out)?;
                }
            } else {
                out.push_str(run);
            }
            runs = rest;
        }
        Ok(out.replace('\u{32f}', ""))
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let assets = args
        .next()
        .ok_or("usage: kokoro-mandarin ASSET_DIRECTORY")?;
    if args.next().is_some() {
        return Err("usage: kokoro-mandarin ASSET_DIRECTORY".into());
    }
    let mut input = String::new();
    io::stdin().take(16_385).read_to_string(&mut input)?;
    if input.len() > 16_384 || input.chars().count() > 4096 {
        return Err("input exceeds preview text limit".into());
    }
    let frontend = Frontend::load(Path::new(&assets))?;
    let ipa = match frontend.phonemize(&input) {
        Ok(ipa) => ipa,
        Err(err) => {
            eprintln!("Unsupported Mandarin input: {err}");
            std::process::exit(2);
        }
    };
    io::stdout().write_all(ipa.as_bytes())?;
    Ok(())
}
