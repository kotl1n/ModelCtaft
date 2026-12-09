//! Dataset inspection: format detection, preview, column suggestions and
//! beginner-friendly validation. Runs natively, before Python is installed.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::catalog::TaskKind;
use crate::i18n::{count_examples, t};
use crate::project::{DataConfig, ProblemKind};
use crate::tf;

/// How many rows are kept in memory for statistics.
const SAMPLE_ROWS: usize = 50_000;
/// How many bytes of a text file are analysed.
const MAX_READ_BYTES: usize = 64 * 1024 * 1024;
pub const IMAGE_EXTS: [&str; 7] = ["jpg", "jpeg", "png", "webp", "bmp", "gif", "tif"];

#[derive(Clone, Debug, PartialEq)]
pub enum DataFormat {
    Csv { delimiter: u8 },
    Excel,
    JsonLines,
    Json,
    PlainText,
    TextFolder,
    ImageFolder,
}

impl DataFormat {
    pub fn label(&self) -> String {
        match self {
            DataFormat::Csv { delimiter: b'\t' } => "TSV".into(),
            DataFormat::Csv { delimiter } => format!("CSV («{}»)", *delimiter as char),
            DataFormat::Excel => "Excel".into(),
            DataFormat::JsonLines => "JSON Lines".into(),
            DataFormat::Json => "JSON".into(),
            DataFormat::PlainText => t("Текст", "Plain text").into(),
            DataFormat::TextFolder => t("Папка с текстами", "Folder of texts").into(),
            DataFormat::ImageFolder => t("Папки с картинками", "Image folders").into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatLayout {
    /// `{"messages": [{"role": "user", ...}]}` (OpenAI / ShareGPT).
    Messages,
    /// `instruction` / `input` / `output` (Alpaca).
    Alpaca,
    /// Two columns chosen by the user: question → answer.
    Columns,
    /// Raw text: the model continues/imitates it.
    PlainText,
}

impl ChatLayout {
    pub fn label(self) -> &'static str {
        match self {
            ChatLayout::Messages => t("Диалоги (messages)", "Conversations (messages)"),
            ChatLayout::Alpaca => t("Инструкции (instruction/output)", "Instructions (instruction/output)"),
            ChatLayout::Columns => t("Вопрос → ответ", "Question → answer"),
            ChatLayout::PlainText => t("Просто текст (обучение стилю)", "Plain text (style learning)"),
        }
    }

    pub fn api_name(self) -> &'static str {
        match self {
            ChatLayout::Messages => "messages",
            ChatLayout::Alpaca => "alpaca",
            ChatLayout::Columns => "columns",
            ChatLayout::PlainText => "text",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Ok,
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub struct Issue {
    pub level: Level,
    pub msg: String,
}

impl Issue {
    fn new(level: Level, msg: impl Into<String>) -> Self {
        Self { level, msg: msg.into() }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ColumnStats {
    pub name: String,
    pub numeric: bool,
    pub unique: usize,
    pub empty: usize,
    pub avg_len: f32,
}

#[derive(Clone, Debug)]
pub struct DataReport {
    pub format: DataFormat,
    /// Number of examples (rows, dialogues, images…).
    pub rows: u64,
    pub columns: Vec<String>,
    pub stats: Vec<ColumnStats>,
    /// Up to [`SAMPLE_ROWS`] rows, used for preview and statistics.
    pub table: Vec<Vec<String>>,
    pub sheets: Vec<String>,
    pub encoding: &'static str,
    pub chat_layout: Option<ChatLayout>,
    pub text_chars: u64,
    /// For image folders: class → image count.
    pub image_classes: Vec<(String, u64)>,
    pub sample_images: Vec<(String, PathBuf)>,
    pub skipped_files: u64,
    pub has_val_split: bool,
    /// Problems found while reading (independent of column mapping).
    pub read_issues: Vec<Issue>,
}

impl DataReport {
    fn empty(path: &Path, format: DataFormat) -> Self {
        let _ = path;
        Self {
            format,
            rows: 0,
            columns: Vec::new(),
            stats: Vec::new(),
            table: Vec::new(),
            sheets: Vec::new(),
            encoding: "UTF-8",
            chat_layout: None,
            text_chars: 0,
            image_classes: Vec::new(),
            sample_images: Vec::new(),
            skipped_files: 0,
            has_val_split: false,
            read_issues: Vec::new(),
        }
    }

    pub fn is_tabular(&self) -> bool {
        matches!(self.format, DataFormat::Csv { .. } | DataFormat::Excel | DataFormat::JsonLines | DataFormat::Json)
    }

    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == name)
    }

    /// Value counts of a column (most frequent first).
    pub fn value_counts(&self, column: &str) -> Vec<(String, u64)> {
        let Some(idx) = self.column_index(column) else { return Vec::new() };
        let mut counts: HashMap<&str, u64> = HashMap::new();
        for row in &self.table {
            let v = row.get(idx).map(|s| s.trim()).unwrap_or("");
            if !v.is_empty() {
                *counts.entry(v).or_default() += 1;
            }
        }
        let mut out: Vec<(String, u64)> = counts.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    pub fn stat(&self, column: &str) -> Option<&ColumnStats> {
        self.stats.iter().find(|s| s.name == column)
    }

    /// Classification or regression for a tabular target column.
    pub fn infer_problem(&self, target: &str) -> ProblemKind {
        match self.stat(target) {
            Some(s) if s.numeric && s.unique > 20 => ProblemKind::Regression,
            Some(_) => ProblemKind::Classification,
            None => ProblemKind::Auto,
        }
    }
}

pub fn inspect(path: &Path, task: TaskKind, sheet: &str) -> anyhow::Result<DataReport> {
    if !path.exists() {
        anyhow::bail!("{}", t("Файл или папка не найдены", "File or folder not found"));
    }
    if path.is_dir() {
        return match task {
            TaskKind::ImageClassification => inspect_image_folder(path),
            TaskKind::Chat => inspect_text_folder(path),
            _ => anyhow::bail!(
                "{}",
                t(
                    "Для этой задачи нужен файл-таблица (CSV, Excel или JSONL), а не папка.",
                    "This task needs a table file (CSV, Excel or JSONL), not a folder."
                )
            ),
        };
    }
    if task == TaskKind::ImageClassification {
        anyhow::bail!(
            "{}",
            t(
                "Для распознавания картинок выберите папку, внутри которой лежат папки-категории (например «кошки» и «собаки»).",
                "For image recognition pick a folder that contains one sub-folder per category (e.g. “cats” and “dogs”)."
            )
        );
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let mut report = match ext.as_str() {
        "xlsx" | "xlsm" | "xls" | "xlsb" | "ods" => inspect_excel(path, sheet)?,
        "jsonl" | "ndjson" => inspect_json(path, true)?,
        "json" => inspect_json(path, false)?,
        "txt" | "md" if task == TaskKind::Chat => inspect_plain_text(path)?,
        _ => inspect_csv(path)?,
    };
    compute_stats(&mut report);
    if task == TaskKind::Chat && report.chat_layout.is_none() {
        report.chat_layout = Some(detect_chat_layout(&report.columns));
    }
    Ok(report)
}

fn read_text_lossy(path: &Path) -> anyhow::Result<(String, &'static str, bool)> {
    let file = std::fs::File::open(path)?;
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut bytes = Vec::new();
    file.take(MAX_READ_BYTES as u64).read_to_end(&mut bytes)?;
    let truncated = size > MAX_READ_BYTES as u64;
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        bytes.drain(..3);
    }
    if bytes.starts_with(&[0xFF, 0xFE]) || bytes.starts_with(&[0xFE, 0xFF]) {
        let (text, enc, _) = encoding_rs::UTF_16LE.decode(&bytes);
        return Ok((text.into_owned(), enc.name(), truncated));
    }
    match String::from_utf8(bytes) {
        Ok(s) => Ok((s, "UTF-8", truncated)),
        Err(e) => {
            let bytes = e.into_bytes();
            // When the file is cut at MAX_READ_BYTES a multi-byte char may be split.
            let valid_up_to = std::str::from_utf8(&bytes).err().map(|e| e.valid_up_to()).unwrap_or(0);
            if truncated && bytes.len() - valid_up_to < 4 {
                return Ok((String::from_utf8_lossy(&bytes[..valid_up_to]).into_owned(), "UTF-8", truncated));
            }
            // Excel on Russian Windows saves CSV in Windows-1251.
            let (text, _, _) = encoding_rs::WINDOWS_1251.decode(&bytes);
            Ok((text.into_owned(), "Windows-1251", truncated))
        }
    }
}

fn count_lines(path: &Path) -> u64 {
    let Ok(mut file) = std::fs::File::open(path) else { return 0 };
    let mut buf = vec![0u8; 1 << 20];
    let mut lines = 0u64;
    let mut last = b'\n';
    loop {
        match file.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                lines += buf[..n].iter().filter(|&&b| b == b'\n').count() as u64;
                last = buf[n - 1];
            }
        }
    }
    if last != b'\n' { lines + 1 } else { lines }
}

fn sniff_delimiter(text: &str) -> u8 {
    let header: Vec<&str> = text.lines().take(5).collect();
    let mut best = (b',', 0usize);
    for &d in b",;\t|" {
        let counts: Vec<usize> = header.iter().map(|l| l.matches(d as char).count()).collect();
        let first = counts.first().copied().unwrap_or(0);
        // A good delimiter appears the same number of times in each line.
        let consistent = counts.iter().all(|&c| c == first);
        let score = if consistent { first * 2 } else { first };
        if score > best.1 {
            best = (d, score);
        }
    }
    best.0
}

fn inspect_csv(path: &Path) -> anyhow::Result<DataReport> {
    let (text, encoding, truncated) = read_text_lossy(path)?;
    let delimiter = sniff_delimiter(&text);
    let mut report = DataReport::empty(path, DataFormat::Csv { delimiter });
    report.encoding = encoding;
    let mut reader =
        csv::ReaderBuilder::new().delimiter(delimiter).flexible(true).has_headers(true).from_reader(text.as_bytes());
    report.columns = reader
        .headers()?
        .iter()
        .enumerate()
        .map(|(i, h)| if h.trim().is_empty() { format!("column_{}", i + 1) } else { h.trim().to_string() })
        .collect();
    let mut rows = 0u64;
    let mut bad = 0u64;
    for record in reader.records() {
        match record {
            Ok(r) => {
                rows += 1;
                if report.table.len() < SAMPLE_ROWS {
                    report.table.push(r.iter().map(|s| s.to_string()).collect());
                }
            }
            Err(_) => bad += 1,
        }
    }
    report.rows = if truncated {
        // Estimate from the line count of the whole file.
        count_lines(path).saturating_sub(1)
    } else {
        rows
    };
    if bad > 0 {
        report.read_issues.push(Issue::new(
            Level::Warn,
            tf!(
                "{} строк не удалось прочитать — они будут пропущены.",
                "{} rows could not be read and will be skipped.",
                bad
            ),
        ));
    }
    if encoding != "UTF-8" {
        report.read_issues.push(Issue::new(
            Level::Info,
            tf!(
                "Кодировка файла: {} — это нормально, мы её учтём.",
                "File encoding: {} — that's fine, we'll handle it.",
                encoding
            ),
        ));
    }
    Ok(report)
}

fn cell_to_string(cell: &calamine::Data) -> String {
    use calamine::Data;
    match cell {
        Data::Empty => String::new(),
        Data::String(s) => s.clone(),
        Data::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{}", *f as i64)
            } else {
                format!("{f}")
            }
        }
        Data::Int(i) => i.to_string(),
        Data::Bool(b) => b.to_string(),
        Data::DateTime(d) => d.to_string(),
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => format!("#{e:?}"),
    }
}

fn inspect_excel(path: &Path, sheet: &str) -> anyhow::Result<DataReport> {
    use calamine::{Reader, open_workbook_auto};
    let mut wb = open_workbook_auto(path)?;
    let sheets = wb.sheet_names().to_vec();
    let name = if sheet.is_empty() || !sheets.iter().any(|s| s == sheet) {
        sheets
            .first()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("{}", t("В книге нет листов", "The workbook has no sheets")))?
    } else {
        sheet.to_string()
    };
    let range = wb.worksheet_range(&name)?;
    let mut report = DataReport::empty(path, DataFormat::Excel);
    report.sheets = sheets;
    let mut rows = range.rows();
    if let Some(header) = rows.next() {
        report.columns = header
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let s = cell_to_string(c);
                if s.trim().is_empty() { format!("column_{}", i + 1) } else { s.trim().to_string() }
            })
            .collect();
    }
    for row in rows {
        if row.iter().all(|c| matches!(c, calamine::Data::Empty)) {
            continue;
        }
        report.rows += 1;
        if report.table.len() < SAMPLE_ROWS {
            report.table.push(row.iter().map(cell_to_string).collect());
        }
    }
    Ok(report)
}

fn json_value_to_string(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn inspect_json(path: &Path, lines: bool) -> anyhow::Result<DataReport> {
    let (text, encoding, _) = read_text_lossy(path)?;
    let mut report = DataReport::empty(path, if lines { DataFormat::JsonLines } else { DataFormat::Json });
    report.encoding = encoding;
    let mut objects: Vec<serde_json::Map<String, serde_json::Value>> = Vec::new();
    let mut bad = 0u64;
    if lines {
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            report.rows += 1;
            match serde_json::from_str::<serde_json::Value>(line) {
                Ok(serde_json::Value::Object(o)) => {
                    if objects.len() < SAMPLE_ROWS {
                        objects.push(o)
                    }
                }
                _ => bad += 1,
            }
        }
    } else {
        let value: serde_json::Value = serde_json::from_str(&text)?;
        let items = match value {
            serde_json::Value::Array(a) => a,
            serde_json::Value::Object(mut o) => {
                // {"data": [...]} style
                match o.iter_mut().find(|(_, v)| v.is_array()) {
                    Some((_, v)) => v.take().as_array().cloned().unwrap_or_default(),
                    None => vec![serde_json::Value::Object(o)],
                }
            }
            _ => Vec::new(),
        };
        for item in items {
            report.rows += 1;
            match item {
                serde_json::Value::Object(o) => {
                    if objects.len() < SAMPLE_ROWS {
                        objects.push(o)
                    }
                }
                _ => bad += 1,
            }
        }
    }
    let mut columns: Vec<String> = Vec::new();
    for o in objects.iter().take(200) {
        for k in o.keys() {
            if !columns.contains(k) {
                columns.push(k.clone());
            }
        }
    }
    report.table = objects
        .iter()
        .map(|o| columns.iter().map(|c| o.get(c).map(json_value_to_string).unwrap_or_default()).collect())
        .collect();
    report.columns = columns;
    if bad > 0 {
        report.read_issues.push(Issue::new(
            Level::Warn,
            tf!(
                "{} записей имеют неверный формат и будут пропущены.",
                "{} records are malformed and will be skipped.",
                bad
            ),
        ));
    }
    if report.columns.iter().any(|c| c == "messages" || c == "conversations") {
        report.chat_layout = Some(ChatLayout::Messages);
    }
    Ok(report)
}

fn inspect_plain_text(path: &Path) -> anyhow::Result<DataReport> {
    let (text, encoding, _) = read_text_lossy(path)?;
    let mut report = DataReport::empty(path, DataFormat::PlainText);
    report.encoding = encoding;
    report.text_chars = std::fs::metadata(path).map(|m| m.len()).unwrap_or(text.len() as u64);
    let paragraphs: Vec<&str> = text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()).collect();
    report.rows = paragraphs.len() as u64;
    report.columns = vec!["text".into()];
    report.table = paragraphs.iter().take(SAMPLE_ROWS).map(|p| vec![p.to_string()]).collect();
    report.chat_layout = Some(ChatLayout::PlainText);
    Ok(report)
}

fn inspect_text_folder(path: &Path) -> anyhow::Result<DataReport> {
    let mut report = DataReport::empty(path, DataFormat::TextFolder);
    report.columns = vec!["file".into(), "text".into()];
    for file in walk_files(path, 4) {
        let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if ext != "txt" && ext != "md" {
            report.skipped_files += 1;
            continue;
        }
        report.rows += 1;
        report.text_chars += std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
        if report.table.len() < 200
            && let Ok((text, _, _)) = read_text_lossy(&file)
        {
            let name = file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            report.table.push(vec![name, text.chars().take(400).collect()]);
        }
    }
    report.chat_layout = Some(ChatLayout::PlainText);
    compute_stats(&mut report);
    Ok(report)
}

fn walk_files(root: &Path, max_depth: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let p = entry.path();
            let hidden = entry.file_name().to_string_lossy().starts_with('.');
            if hidden {
                continue;
            }
            if p.is_dir() {
                if depth < max_depth {
                    stack.push((p, depth + 1));
                }
            } else {
                out.push(p);
            }
        }
    }
    out
}

pub fn is_image(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).map(|e| IMAGE_EXTS.contains(&e.to_lowercase().as_str())).unwrap_or(false)
}

fn subdirs(path: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(path)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && !p.file_name().map(|n| n.to_string_lossy().starts_with('.')).unwrap_or(true))
                .collect()
        })
        .unwrap_or_default();
    dirs.sort();
    dirs
}

fn inspect_image_folder(path: &Path) -> anyhow::Result<DataReport> {
    let mut report = DataReport::empty(path, DataFormat::ImageFolder);
    let mut root = path.to_path_buf();
    // Support "train/ + val/" layouts.
    let split_names = ["train", "training", "обучение"];
    for d in subdirs(path) {
        let name = d.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        if split_names.contains(&name.as_str()) {
            report.has_val_split = subdirs(path).iter().any(|s| {
                let n = s.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
                ["val", "valid", "validation", "test", "проверка"].contains(&n.as_str())
            });
            root = d;
            break;
        }
    }
    let mut classes = BTreeMap::new();
    for class_dir in subdirs(&root) {
        let class = class_dir.file_name().unwrap_or_default().to_string_lossy().to_string();
        let mut n = 0u64;
        let mut samples = 0;
        for file in walk_files(&class_dir, 2) {
            if is_image(&file) {
                n += 1;
                if samples < 3 && report.sample_images.len() < 24 {
                    report.sample_images.push((class.clone(), file));
                    samples += 1;
                }
            } else {
                report.skipped_files += 1;
            }
        }
        if n > 0 {
            classes.insert(class, n);
        }
    }
    let loose = std::fs::read_dir(&root).map(|it| it.flatten().filter(|e| is_image(&e.path())).count()).unwrap_or(0);
    if loose > 0 {
        report.read_issues.push(Issue::new(
            Level::Warn,
            tf!(
                "{} картинок лежат прямо в папке, а не в папках-категориях, — они будут пропущены.",
                "{} images are directly in the folder instead of category folders — they will be skipped.",
                loose
            ),
        ));
    }
    report.image_classes = classes.into_iter().collect();
    report.image_classes.sort_by_key(|c| std::cmp::Reverse(c.1));
    report.rows = report.image_classes.iter().map(|(_, n)| n).sum();
    report.columns = vec!["image".into(), "label".into()];
    Ok(report)
}

fn compute_stats(report: &mut DataReport) {
    report.stats = report
        .columns
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let mut uniq = std::collections::HashSet::new();
            let (mut numeric, mut filled, mut empty, mut total_len) = (0usize, 0usize, 0usize, 0usize);
            for row in &report.table {
                let v = row.get(i).map(|s| s.trim()).unwrap_or("");
                if v.is_empty() {
                    empty += 1;
                    continue;
                }
                filled += 1;
                total_len += v.chars().count();
                if v.replace(',', ".").parse::<f64>().is_ok() {
                    numeric += 1;
                }
                if uniq.len() < 10_000 {
                    uniq.insert(v);
                }
            }
            ColumnStats {
                name: name.clone(),
                numeric: filled > 0 && numeric as f32 / filled as f32 > 0.95,
                unique: uniq.len(),
                empty,
                avg_len: if filled > 0 { total_len as f32 / filled as f32 } else { 0.0 },
            }
        })
        .collect();
}

fn detect_chat_layout(columns: &[String]) -> ChatLayout {
    let has = |n: &str| columns.iter().any(|c| c.eq_ignore_ascii_case(n));
    if has("messages") || has("conversations") {
        ChatLayout::Messages
    } else if has("instruction") && has("output") {
        ChatLayout::Alpaca
    } else {
        ChatLayout::Columns
    }
}

fn find_column(report: &DataReport, names: &[&str], exclude: &[&str]) -> Option<String> {
    for wanted in names {
        if let Some(c) = report.columns.iter().find(|c| c.to_lowercase() == *wanted && !exclude.contains(&c.as_str())) {
            return Some(c.clone());
        }
    }
    // Then whole words inside the name ("review_text", "ТекстОтзыва"), but not parts of
    // words: "workclass" is not a "class" column.
    for wanted in names {
        if wanted.chars().count() >= 4
            && let Some(c) = report
                .columns
                .iter()
                .find(|c| name_words(c).iter().any(|w| w == wanted) && !exclude.contains(&c.as_str()))
        {
            return Some(c.clone());
        }
    }
    None
}

/// Lower-case words of a column name, split at separators and camelCase humps.
fn name_words(name: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut prev_lower = false;
    for ch in name.chars() {
        if !ch.is_alphanumeric() {
            if !current.is_empty() {
                words.push(std::mem::take(&mut current));
            }
            prev_lower = false;
            continue;
        }
        if ch.is_uppercase() && prev_lower && !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
        prev_lower = ch.is_lowercase();
        current.extend(ch.to_lowercase());
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

const TEXT_NAMES: &[&str] = &[
    "text",
    "текст",
    "review",
    "отзыв",
    "message",
    "сообщение",
    "comment",
    "комментарий",
    "content",
    "body",
    "sentence",
    "title",
    "заголовок",
];
const LABEL_NAMES: &[&str] = &[
    "label",
    "метка",
    "class",
    "класс",
    "category",
    "категория",
    "sentiment",
    "тональность",
    "topic",
    "тема",
    "target",
    "tag",
    "тег",
    "y",
];
const PROMPT_NAMES: &[&str] =
    &["question", "вопрос", "prompt", "instruction", "инструкция", "input", "user", "query", "запрос", "q"];
const RESPONSE_NAMES: &[&str] = &["answer", "ответ", "response", "output", "completion", "assistant", "reply", "a"];
const TARGET_NAMES: &[&str] =
    &["target", "label", "y", "class", "класс", "result", "результат", "price", "цена", "passed", "churn", "outcome"];

/// Fills empty column mappings with sensible guesses.
pub fn suggest_mapping(report: &DataReport, task: TaskKind, cfg: &mut DataConfig) {
    let valid = |c: &str| report.column_index(c).is_some();
    match task {
        TaskKind::TextClassification => {
            if !valid(&cfg.text_col) {
                cfg.text_col = find_column(report, TEXT_NAMES, &[])
                    .or_else(|| {
                        report
                            .stats
                            .iter()
                            .max_by(|a, b| a.avg_len.partial_cmp(&b.avg_len).unwrap_or(std::cmp::Ordering::Equal))
                            .map(|s| s.name.clone())
                    })
                    .unwrap_or_default();
            }
            if !valid(&cfg.label_col) || cfg.label_col == cfg.text_col {
                let text = cfg.text_col.clone();
                cfg.label_col = find_column(report, LABEL_NAMES, &[&text])
                    .or_else(|| {
                        report
                            .stats
                            .iter()
                            .filter(|s| s.name != text && s.unique >= 2)
                            .min_by_key(|s| s.unique)
                            .map(|s| s.name.clone())
                    })
                    .unwrap_or_default();
            }
        }
        TaskKind::Chat => {
            if report.chat_layout == Some(ChatLayout::Columns) {
                if !valid(&cfg.prompt_col) {
                    cfg.prompt_col = find_column(report, PROMPT_NAMES, &[])
                        .or_else(|| report.columns.first().cloned())
                        .unwrap_or_default();
                }
                if !valid(&cfg.response_col) || cfg.response_col == cfg.prompt_col {
                    let p = cfg.prompt_col.clone();
                    cfg.response_col = find_column(report, RESPONSE_NAMES, &[&p])
                        .or_else(|| report.columns.iter().find(|c| **c != p).cloned())
                        .unwrap_or_default();
                }
            }
        }
        TaskKind::Tabular => {
            if !valid(&cfg.target_col) {
                cfg.target_col = find_column(report, TARGET_NAMES, &[])
                    .or_else(|| report.columns.last().cloned())
                    .unwrap_or_default();
            }
            if cfg.ignored_cols.is_empty() {
                // ID-like columns (unique for every row) only confuse the model.
                cfg.ignored_cols = report
                    .stats
                    .iter()
                    .filter(|s| {
                        s.name != cfg.target_col
                            && report.table.len() > 20
                            && s.unique >= report.table.len().min(10_000)
                            && (s.name.to_lowercase().contains("id") || !s.numeric)
                    })
                    .map(|s| s.name.clone())
                    .collect();
            }
        }
        TaskKind::ImageClassification => {}
    }
}

/// Beginner-friendly checks that depend on the chosen columns.
pub fn validate(report: &DataReport, task: TaskKind, cfg: &DataConfig) -> Vec<Issue> {
    let mut issues = report.read_issues.clone();
    let n = report.rows;
    let need_col = |col: &str, what: &str, issues: &mut Vec<Issue>| -> bool {
        if col.is_empty() || report.column_index(col).is_none() {
            issues.push(Issue::new(Level::Error, tf!("Выберите столбец: {}.", "Choose the column: {}.", what)));
            false
        } else {
            true
        }
    };
    match task {
        TaskKind::Chat => {
            match report.chat_layout {
                Some(ChatLayout::PlainText) => {
                    let kb = report.text_chars / 1024;
                    if report.text_chars < 20_000 {
                        issues.push(Issue::new(
                            Level::Warn,
                            tf!(
                                "Текста мало ({} КБ). Для обучения стилю лучше от 100 КБ.",
                                "Not much text ({} KB). 100 KB+ is better for learning a style.",
                                kb
                            ),
                        ));
                    } else {
                        issues.push(Issue::new(
                            Level::Ok,
                            tf!(
                                "{} КБ текста — модель научится его стилю.",
                                "{} KB of text — the model will learn its style.",
                                kb
                            ),
                        ));
                    }
                }
                Some(ChatLayout::Columns) => {
                    let ok1 = need_col(&cfg.prompt_col, t("вопрос / запрос", "question / prompt"), &mut issues);
                    let ok2 = need_col(&cfg.response_col, t("ответ", "answer"), &mut issues);
                    if ok1 && ok2 && cfg.prompt_col == cfg.response_col {
                        issues.push(Issue::new(
                            Level::Error,
                            t(
                                "Вопрос и ответ должны быть в разных столбцах.",
                                "Question and answer must be different columns.",
                            ),
                        ));
                    }
                }
                _ => {}
            }
            if report.chat_layout != Some(ChatLayout::PlainText) {
                push_count_issue(&mut issues, n, 20, 100);
            }
        }
        TaskKind::TextClassification => {
            let ok1 = need_col(&cfg.text_col, t("текст", "text"), &mut issues);
            let ok2 = need_col(&cfg.label_col, t("категория (метка)", "category (label)"), &mut issues);
            if ok1 && ok2 {
                if cfg.text_col == cfg.label_col {
                    issues.push(Issue::new(
                        Level::Error,
                        t(
                            "Текст и категория должны быть в разных столбцах.",
                            "Text and category must be different columns.",
                        ),
                    ));
                }
                class_issues(&mut issues, &report.value_counts(&cfg.label_col), 5, 20);
            }
            push_count_issue(&mut issues, n, 30, 200);
        }
        TaskKind::ImageClassification => {
            class_issues(&mut issues, &report.image_classes, 5, 20);
            push_count_issue(&mut issues, n, 20, 100);
            if report.has_val_split {
                issues.push(Issue::new(
                    Level::Info,
                    t(
                        "Найдена отдельная папка для проверки — она будет использована.",
                        "Found a separate validation folder — it will be used.",
                    ),
                ));
            }
            if report.skipped_files > 0 {
                issues.push(Issue::new(
                    Level::Info,
                    tf!(
                        "{} файлов не являются картинками и будут пропущены.",
                        "{} files are not images and will be skipped.",
                        report.skipped_files
                    ),
                ));
            }
        }
        TaskKind::Tabular => {
            if need_col(&cfg.target_col, t("что предсказывать", "what to predict"), &mut issues) {
                let features =
                    report.columns.iter().filter(|c| **c != cfg.target_col && !cfg.ignored_cols.contains(c)).count();
                if features == 0 {
                    issues.push(Issue::new(
                        Level::Error,
                        t(
                            "Нужен хотя бы один столбец с признаками, по которым делать прогноз.",
                            "At least one feature column is needed to make predictions.",
                        ),
                    ));
                }
                let problem = match cfg.problem {
                    ProblemKind::Auto => report.infer_problem(&cfg.target_col),
                    p => p,
                };
                if let Some(s) = report.stat(&cfg.target_col) {
                    if s.empty > 0 {
                        issues.push(Issue::new(
                            Level::Info,
                            tf!(
                                "В {} строках не заполнен целевой столбец — они будут пропущены.",
                                "{} rows have an empty target — they will be skipped.",
                                s.empty
                            ),
                        ));
                    }
                    if problem == ProblemKind::Regression && !s.numeric {
                        issues.push(Issue::new(
                            Level::Error,
                            t(
                                "Для прогноза числа целевой столбец должен содержать числа.",
                                "To predict a number the target column must contain numbers.",
                            ),
                        ));
                    }
                }
                if problem == ProblemKind::Classification {
                    class_issues(&mut issues, &report.value_counts(&cfg.target_col), 3, 10);
                }
            }
            push_count_issue(&mut issues, n, 30, 200);
        }
    }
    issues.sort_by_key(|i| std::cmp::Reverse(i.level));
    issues
}

fn push_count_issue(issues: &mut Vec<Issue>, n: u64, min: u64, good: u64) {
    if n == 0 {
        issues.push(Issue::new(
            Level::Error,
            t("Данные пустые — не найдено ни одного примера.", "No examples found — the data is empty."),
        ));
    } else if n < min {
        issues.push(Issue::new(
            Level::Error,
            tf!(
                "Найдено только {}. Нужно хотя бы {}, а лучше от {}.",
                "Only {} found. At least {} are needed, {}+ is better.",
                count_examples(n),
                min,
                good
            ),
        ));
    } else if n < good {
        issues.push(Issue::new(
            Level::Warn,
            tf!(
                "Найдено {}. Обучение возможно, но с {}+ результат будет заметно лучше.",
                "Found {}. Training will work, but {}+ would be noticeably better.",
                count_examples(n),
                good
            ),
        ));
    } else {
        issues.push(Issue::new(Level::Ok, tf!("Найдено {} — отлично!", "Found {} — great!", count_examples(n))));
    }
}

fn class_issues(issues: &mut Vec<Issue>, classes: &[(String, u64)], min: u64, good: u64) {
    if classes.len() < 2 {
        issues.push(Issue::new(
            Level::Error,
            t(
                "Нужно хотя бы 2 разные категории, чтобы модели было что различать.",
                "At least 2 different categories are needed so the model has something to tell apart.",
            ),
        ));
        return;
    }
    if classes.len() > 200 {
        issues.push(Issue::new(
            Level::Warn,
            tf!(
                "Категорий очень много ({}). Возможно, выбран не тот столбец?",
                "There are very many categories ({}). Maybe the wrong column is selected?",
                classes.len()
            ),
        ));
    }
    let small: Vec<&str> = classes.iter().filter(|(_, n)| *n < min).map(|(c, _)| c.as_str()).take(5).collect();
    if !small.is_empty() {
        issues.push(Issue::new(
            Level::Error,
            tf!(
                "В категориях {} меньше {} примеров. Добавьте примеры или удалите эти категории.",
                "Categories {} have fewer than {} examples. Add examples or remove them.",
                small.join(", "),
                min
            ),
        ));
    } else if classes.iter().any(|(_, n)| *n < good) {
        issues.push(Issue::new(
            Level::Warn,
            tf!(
                "В некоторых категориях меньше {} примеров — модель может их путать.",
                "Some categories have fewer than {} examples — the model may confuse them.",
                good
            ),
        ));
    }
    let max = classes.iter().map(|c| c.1).max().unwrap_or(0);
    let min_count = classes.iter().map(|c| c.1).min().unwrap_or(0).max(1);
    if max / min_count >= 10 {
        issues.push(Issue::new(
            Level::Warn,
            t(
                "Категории сильно неравны по размеру. Модель может «лениться» и чаще выбирать самую большую.",
                "Categories are very unbalanced. The model may lazily favour the biggest one.",
            ),
        ));
    }
}

pub fn has_errors(issues: &[Issue]) -> bool {
    issues.iter().any(|i| i.level == Level::Error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_names_match_whole_words() {
        assert_eq!(name_words("review_text"), ["review", "text"]);
        assert_eq!(name_words("ТекстОтзыва"), ["текст", "отзыва"]);
        assert_eq!(name_words("education.num"), ["education", "num"]);
        assert_eq!(name_words("workclass"), ["workclass"]);
        assert_eq!(name_words("HTTPStatus"), ["httpstatus"]);
    }

    fn tmp(name: &str, content: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mc-ds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, content).unwrap();
        p
    }

    #[test]
    fn csv_semicolon_and_mapping() {
        let mut csv = String::from("id;текст;метка\n");
        for i in 0..60 {
            csv.push_str(&format!("{i};пример текста номер {i};{}\n", if i % 2 == 0 { "да" } else { "нет" }));
        }
        let p = tmp("a.csv", csv.as_bytes());
        let r = inspect(&p, TaskKind::TextClassification, "").unwrap();
        assert_eq!(r.format, DataFormat::Csv { delimiter: b';' });
        assert_eq!(r.rows, 60);
        let mut cfg = DataConfig::default();
        suggest_mapping(&r, TaskKind::TextClassification, &mut cfg);
        assert_eq!(cfg.text_col, "текст");
        assert_eq!(cfg.label_col, "метка");
        let issues = validate(&r, TaskKind::TextClassification, &cfg);
        assert!(!has_errors(&issues), "{issues:?}");
    }

    #[test]
    fn cp1251_is_decoded() {
        let (bytes, _, _) = encoding_rs::WINDOWS_1251.encode("вопрос,ответ\nпривет,здравствуйте\n");
        let p = tmp("b.csv", &bytes);
        let r = inspect(&p, TaskKind::Chat, "").unwrap();
        assert_eq!(r.encoding, "Windows-1251");
        assert_eq!(r.columns, vec!["вопрос", "ответ"]);
        let mut cfg = DataConfig::default();
        suggest_mapping(&r, TaskKind::Chat, &mut cfg);
        assert_eq!(cfg.prompt_col, "вопрос");
        assert_eq!(cfg.response_col, "ответ");
    }

    #[test]
    fn jsonl_messages() {
        let line = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}"#;
        let p = tmp("c.jsonl", format!("{line}\n{line}\n").as_bytes());
        let r = inspect(&p, TaskKind::Chat, "").unwrap();
        assert_eq!(r.chat_layout, Some(ChatLayout::Messages));
        assert_eq!(r.rows, 2);
    }

    #[test]
    fn tabular_problem_inference() {
        let mut csv = String::from("a,b,price,kind\n");
        for i in 0..100 {
            csv.push_str(&format!("{i},{},{}.5,{}\n", i % 7, i * 13 % 97, if i % 3 == 0 { "x" } else { "y" }));
        }
        let p = tmp("d.csv", csv.as_bytes());
        let r = inspect(&p, TaskKind::Tabular, "").unwrap();
        assert_eq!(r.infer_problem("price"), ProblemKind::Regression);
        assert_eq!(r.infer_problem("kind"), ProblemKind::Classification);
    }
}
