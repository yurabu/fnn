use std::{
    collections::BTreeMap,
    io::{BufRead, Write},
    path::Path,
};

use clap::ValueEnum;
use serde_json::Value;

use crate::formula::Result;

#[derive(Clone, Copy, ValueEnum)]
pub enum Format {
    Csv,
    Tsv,
    Json,
    Jsonl,
}

impl Format {
    pub fn resolve(explicit: Option<Self>, path: &Path) -> Result<Self> {
        if let Some(format) = explicit {
            return Ok(format);
        }
        match path.extension().map(|ext| ext.to_ascii_lowercase()) {
            None => Ok(Self::Csv),
            Some(ext) => match ext.to_str() {
                Some("csv") => Ok(Self::Csv),
                Some("tsv") => Ok(Self::Tsv),
                Some("json") => Ok(Self::Json),
                Some("jsonl" | "ndjson") => Ok(Self::Jsonl),
                _ => Err(format!(
                    "cannot infer format for {}; specify a format explicitly",
                    path.display()
                )
                .into()),
            },
        }
    }

    fn delimiter(self) -> u8 {
        if matches!(self, Self::Tsv) {
            b'\t'
        } else {
            b','
        }
    }
}

pub fn rows<'a>(
    reader: impl BufRead + 'a,
    format: Format,
    columns: &'a [String],
) -> Result<Box<dyn Iterator<Item = Result<Vec<f64>>> + 'a>> {
    match format {
        Format::Csv | Format::Tsv => {
            let mut reader = csv::ReaderBuilder::new()
                .delimiter(format.delimiter())
                .from_reader(reader);
            let headers = reader.headers()?;
            let indices = columns
                .iter()
                .map(|name| {
                    let mut matches = headers
                        .iter()
                        .enumerate()
                        .filter(|(_, header)| *header == name);
                    match (matches.next(), matches.next()) {
                        (Some((index, _)), None) => Ok(index),
                        (None, _) => Err(format!("missing column {name:?}")),
                        (_, Some(_)) => Err(format!("ambiguous column {name:?}")),
                    }
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(Box::new(reader.into_records().enumerate().map(move |(row, record)| {
                let record = record?;
                indices.iter().zip(columns).map(|(&index, name)| {
                    let field = &record[index];
                    match field.trim().parse::<f64>() {
                        Ok(value) if value.is_finite() => Ok(value),
                        _ => Err(format!("data row {}, column {name:?}: expected a finite number, got {field:?}", row + 1).into()),
                    }
                }).collect()
            })))
        }
        Format::Json => {
            let records: Vec<Value> = serde_json::from_reader(reader)?;
            Ok(Box::new(records.into_iter().enumerate().map(
                move |(index, record)| {
                    object_row(record, columns)
                        .map_err(|error| format!("data row {}: {error}", index + 1).into())
                },
            )))
        }
        Format::Jsonl => Ok(Box::new(reader.lines().enumerate().filter_map(
            move |(index, line)| {
                if matches!(&line, Ok(line) if line.trim().is_empty()) {
                    return None;
                }
                let row = (|| object_row(serde_json::from_str(&line?)?, columns))();
                Some(row.map_err(|error| format!("line {}: {error}", index + 1).into()))
            },
        ))),
    }
}

fn object_row(record: Value, columns: &[String]) -> Result<Vec<f64>> {
    let object = record
        .as_object()
        .ok_or("expected an object with named columns")?;
    columns
        .iter()
        .map(|name| {
            let value = object
                .get(name)
                .ok_or_else(|| format!("missing column {name:?}"))?;
            value
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    format!("column {name:?}: expected a finite JSON number, got {value}").into()
                })
        })
        .collect()
}

pub fn write_rows(
    mut writer: impl Write,
    format: Format,
    columns: &[String],
    rows: impl Iterator<Item = Result<Vec<f64>>>,
) -> Result<()> {
    match format {
        Format::Csv | Format::Tsv => {
            let mut writer = csv::WriterBuilder::new()
                .delimiter(format.delimiter())
                .from_writer(writer);
            writer.write_record(columns)?;
            for row in rows {
                writer.serialize(row?)?;
            }
            writer.flush()?;
        }
        Format::Json | Format::Jsonl => {
            let array = matches!(format, Format::Json);
            if array {
                writer.write_all(b"[")?;
            }
            let mut first = true;
            for row in rows {
                let object: BTreeMap<_, _> = columns.iter().zip(row?).collect();
                if array && !first {
                    writer.write_all(b",")?;
                }
                serde_json::to_writer(&mut writer, &object)?;
                if !array {
                    writer.write_all(b"\n")?;
                }
                first = false;
            }
            if array {
                writer.write_all(b"]\n")?;
            }
            writer.flush()?;
        }
    }
    Ok(())
}
