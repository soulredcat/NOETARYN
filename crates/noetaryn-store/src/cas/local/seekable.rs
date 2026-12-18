// SPDX-License-Identifier: Apache-2.0
//! The Zstandard representation, in the Zstandard seekable format: frames
//! of at most [`FRAME_BYTES`] logical bytes are compressed independently,
//! on every core, each with its content size and checksum, and a seek table
//! in a skippable frame follows them. Any Zstandard decoder reads a copy as
//! one stream; the seek table gives the logical size without decoding.

use std::cell::RefCell;
use std::fs::File;
use std::io::{self, Cursor, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

use rayon::prelude::*;
use zstd::bulk::{Compressor, Decompressor};
use zstd::zstd_safe::{self, CParameter};

use crate::identity::digest::{Digest, StreamHasher};

use super::*;

/// Logical bytes per frame: large enough that independent frames cost
/// little ratio, small enough that one batch of frames fills every core.
pub const FRAME_BYTES: usize = 4 << 20;
/// Compression level: fast, with most of the ratio of higher levels on text.
const LEVEL: i32 = 3;
const SKIPPABLE_MAGIC: u32 = 0x184D_2A5E;
const SEEKABLE_MAGIC: u32 = 0x8F92_EAB1;
/// The seekable format's frame limit.
const MAX_FRAMES: u64 = 0x0800_0000;
const HEADER_BYTES: u64 = 8;
const ENTRY_BYTES: u64 = 8;
const FOOTER_BYTES: u64 = 9;

thread_local! {
    static COMPRESSOR: RefCell<Option<Compressor<'static>>> = const { RefCell::new(None) };
}

fn compress_frame(bytes: &[u8]) -> io::Result<Vec<u8>> {
    COMPRESSOR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let mut compressor = match slot.take() {
            Some(c) => c,
            None => {
                let mut c = Compressor::new(LEVEL)?;
                c.set_parameter(CParameter::ChecksumFlag(true))?;
                c
            }
        };
        let frame = compressor.compress(bytes);
        *slot = Some(compressor);
        frame
    })
}

/// The seek table: one (compressed, logical) size pair per frame, without
/// per-frame checksums (every frame carries its own).
fn seek_table(frames: &[(u32, u32)]) -> Vec<u8> {
    let content = frames.len() as u64 * ENTRY_BYTES + FOOTER_BYTES;
    let mut table = Vec::with_capacity((HEADER_BYTES + content) as usize);
    table.extend_from_slice(&SKIPPABLE_MAGIC.to_le_bytes());
    table.extend_from_slice(&(content as u32).to_le_bytes());
    for (compressed, logical) in frames {
        table.extend_from_slice(&compressed.to_le_bytes());
        table.extend_from_slice(&logical.to_le_bytes());
    }
    table.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    table.push(0);
    table.extend_from_slice(&SEEKABLE_MAGIC.to_le_bytes());
    table
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn malformed() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "malformed Zstandard seekable representation")
}

fn read_at(file: &File, bytes: &mut [u8], offset: u64) -> io::Result<()> {
    file.read_exact_at(bytes, offset).map_err(|e| match e.kind() {
        io::ErrorKind::UnexpectedEof => malformed(),
        _ => e,
    })
}

struct SeekTable {
    start: u64,
    frames: u64,
}

impl SeekTable {
    fn open(file: &File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        let mut footer = [0u8; FOOTER_BYTES as usize];
        read_at(file, &mut footer, len.checked_sub(FOOTER_BYTES).ok_or_else(malformed)?)?;
        let frames = u64::from(word(&footer[0..4]));
        if footer[4] != 0 || word(&footer[5..9]) != SEEKABLE_MAGIC || frames > MAX_FRAMES {
            return Err(malformed());
        }
        let content = frames * ENTRY_BYTES + FOOTER_BYTES;
        let start = len.checked_sub(HEADER_BYTES + content).ok_or_else(malformed)?;
        let mut header = [0u8; HEADER_BYTES as usize];
        read_at(file, &mut header, start)?;
        if word(&header[0..4]) != SKIPPABLE_MAGIC || u64::from(word(&header[4..8])) != content {
            return Err(malformed());
        }
        Ok(Self { start, frames })
    }

    fn entry(&self, file: &File, index: u64) -> io::Result<(usize, usize)> {
        let mut entry = [0u8; ENTRY_BYTES as usize];
        read_at(file, &mut entry, self.start + HEADER_BYTES + index * ENTRY_BYTES)?;
        let compressed = word(&entry[0..4]) as usize;
        let logical = word(&entry[4..8]) as usize;
        if compressed == 0 || compressed > zstd_safe::compress_bound(FRAME_BYTES)
            || logical == 0 || logical > FRAME_BYTES
            || (index + 1 < self.frames && logical != FRAME_BYTES)
        {
            return Err(malformed());
        }
        Ok((compressed, logical))
    }
}

/// The logical size recorded in the seek table, checked against the file size.
/// The table is read entry by entry, so a malformed count cannot allocate memory.
pub(super) fn logical_size(file: &File) -> io::Result<u64> {
    let table = SeekTable::open(file)?;
    let (mut physical, mut logical) = (0u64, 0u64);
    for index in 0..table.frames {
        let (compressed, bytes) = table.entry(file, index)?;
        physical += compressed as u64;
        logical += bytes as u64;
    }
    if physical != table.start {
        return Err(malformed());
    }
    Ok(logical)
}

/// A streaming reader that checks the seek table against each actual frame,
/// including its content size and checksum, using bounded frame buffers.
pub(super) struct Decoded {
    file: File,
    table: SeekTable,
    index: u64,
    offset: u64,
    compressed: Vec<u8>,
    decoded: Cursor<Vec<u8>>,
    decoder: Decompressor<'static>,
}

impl Decoded {
    pub(super) fn open(file: File) -> io::Result<Self> {
        let table = SeekTable::open(&file)?;
        Ok(Self {
            file, table, index: 0, offset: 0,
            compressed: Vec::new(), decoded: Cursor::new(Vec::new()), decoder: Decompressor::new()?,
        })
    }

    fn next_frame(&mut self) -> io::Result<bool> {
        if self.index == self.table.frames {
            return if self.offset == self.table.start { Ok(false) } else { Err(malformed()) };
        }
        let (compressed, logical) = self.table.entry(&self.file, self.index)?;
        if self.offset + compressed as u64 > self.table.start {
            return Err(malformed());
        }
        self.compressed.resize(compressed, 0);
        read_at(&self.file, &mut self.compressed, self.offset)?;
        if self.compressed.get(4).is_none_or(|flags| flags & 4 == 0)
            || zstd_safe::find_frame_compressed_size(&self.compressed) != Ok(compressed)
            || zstd_safe::get_frame_content_size(&self.compressed).ok() != Some(Some(logical as u64))
        {
            return Err(malformed());
        }
        let output = self.decoded.get_mut();
        output.resize(logical, 0);
        let count = self.decoder.decompress_to_buffer(&self.compressed, output.as_mut_slice()).map_err(|_| malformed())?;
        if count != logical {
            return Err(malformed());
        }
        self.decoded.set_position(0);
        self.offset += compressed as u64;
        self.index += 1;
        Ok(true)
    }
}

impl Read for Decoded {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.decoded.position() == self.decoded.get_ref().len() as u64 && !self.next_frame()? {
            return Ok(0);
        }
        self.decoded.read(buf)
    }
}

/// Decodes and validates every frame, returning the logical size when the
/// result has the expected digest.
pub(super) fn check(file: &File, digest: &Digest, buffer_bytes: usize) -> io::Result<Option<u64>> {
    let result = Decoded::open(file.try_clone()?).and_then(|mut decoded| Digest::of_reader(&mut decoded, buffer_bytes));
    match result {
        Ok((actual, bytes)) => Ok((actual == *digest).then_some(bytes)),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => Ok(None),
        Err(e) => Err(e),
    }
}

impl LocalCas {
    /// Compresses `reader` to EOF into `file` as a seekable copy and hashes
    /// the logical bytes. The frames of each batch, one per worker thread,
    /// are compressed in parallel and written in order.
    pub(super) fn compress_into(&self, reader: &mut dyn Read, file: &mut File, path: &Path) -> Result<(Digest, u64), CasError> {
        let batch_frames = rayon::current_num_threads().max(1);
        let mut hasher = StreamHasher::new();
        let mut frames: Vec<(u32, u32)> = Vec::new();
        let mut done = false;
        while !done {
            let mut batch = Vec::with_capacity(batch_frames);
            while batch.len() < batch_frames {
                let mut frame = vec![0u8; FRAME_BYTES];
                let n = read_full(reader, &mut frame).ctx("read", Path::new("<input>"))?;
                frame.truncate(n);
                if n > 0 {
                    hasher.update(&frame);
                    batch.push(frame);
                }
                if n < FRAME_BYTES {
                    done = true;
                    break;
                }
            }
            if frames.len() as u64 + batch.len() as u64 > MAX_FRAMES {
                let e = io::Error::new(io::ErrorKind::InvalidInput, "object exceeds the seekable format's frame limit");
                return Err(e).ctx("compress", path);
            }
            let compressed: Vec<Vec<u8>> = batch.par_iter().map(|f| compress_frame(f)).collect::<io::Result<_>>().ctx("compress", path)?;
            for (frame, bytes) in batch.iter().zip(&compressed) {
                file.write_all(bytes).ctx("write", path)?;
                frames.push((bytes.len() as u32, frame.len() as u32));
            }
        }
        file.write_all(&seek_table(&frames)).ctx("write", path)?;
        Ok(hasher.finish())
    }
}
