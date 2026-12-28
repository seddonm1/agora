//! Shared fixtures that write actual Parquet pages.
use anyhow::Result;
use parquet::{
    basic::Compression,
    data_type::{ByteArray, ByteArrayType, Int32Type},
    file::{properties::WriterProperties, writer::SerializedFileWriter},
    schema::parser::parse_message_type,
};
use std::{fs::File, path::Path};
pub fn parquet(
    path: &Path,
    root: &str,
    optional: bool,
    rows: &[Option<String>],
    group_size: usize,
    compression: Compression,
) -> Result<()> {
    let rep = if optional { "OPTIONAL" } else { "REQUIRED" };
    let schema = parse_message_type(&format!(
        "message {root} {{ REQUIRED INT32 other; {rep} BYTE_ARRAY text (UTF8); }}"
    ))?;
    let props = WriterProperties::builder()
        .set_compression(compression)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    for group in rows.chunks(group_size) {
        let mut rg = writer.next_row_group()?;
        let mut first = rg.next_column()?.unwrap();
        first
            .typed::<Int32Type>()
            .write_batch(&vec![42; group.len()], None, None)?;
        first.close()?;
        let mut column = rg.next_column()?.unwrap();
        let values = group
            .iter()
            .flatten()
            .map(|s| ByteArray::from(s.as_str()))
            .collect::<Vec<_>>();
        let levels = group
            .iter()
            .map(|s| i16::from(s.is_some()))
            .collect::<Vec<_>>();
        column
            .typed::<ByteArrayType>()
            .write_batch(&values, optional.then_some(&levels), None)?;
        column.close()?;
        rg.close()?;
    }
    writer.close()?;
    Ok(())
}
