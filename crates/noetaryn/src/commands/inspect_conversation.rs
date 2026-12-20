// SPDX-License-Identifier: Apache-2.0
//! Read-only integrity and provenance summary of a local conversation record.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::PathBuf;

use clap::Args;
use noetaryn_cognition::conversation::inspect_record;

#[derive(Args, Debug)]
pub struct InspectArgs {
    /// Existing private conversation JSONL file.
    #[arg(long)]
    pub record: PathBuf,
    /// Maximum bytes of a single record line, including its newline.
    #[arg(long, default_value_t = 16 * 1024 * 1024)]
    pub max_line_bytes: usize,
}

pub fn run(args: &InspectArgs) -> io::Result<()> {
    let summary = inspect_record(BufReader::new(File::open(&args.record)?), args.max_line_bytes)?;
    println!("{}", serde_json::to_string_pretty(&summary).map_err(io::Error::other)?);
    Ok(())
}
