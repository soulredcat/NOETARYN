// SPDX-License-Identifier: Apache-2.0
//! Deterministic synthetic byte streams for benchmarks and tests. Generated on
//! the fly (SplitMix64), so multi-GiB inputs never occupy RAM. Not a source of
//! research data and not cryptographically random.

use std::io::{self, Read};

/// `len` pseudo-random bytes derived from `seed`.
#[derive(Debug, Clone)]
pub struct SyntheticReader {
    state: u64,
    remaining: u64,
    pending: [u8; 8],
    pending_len: usize,
}

impl SyntheticReader {
    pub fn new(seed: u64, len: u64) -> Self {
        Self { state: seed ^ 0x6A09_E667_F3BC_C908, remaining: len, pending: [0; 8], pending_len: 0 }
    }

    #[inline]
    fn next_word(&mut self) -> u64 {
        // SplitMix64 (Steele, Lea, Flood 2014).
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl Read for SyntheticReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let want = (buf.len() as u64).min(self.remaining) as usize;
        let mut i = 0;
        while i < want && self.pending_len > 0 {
            buf[i] = self.pending[8 - self.pending_len];
            self.pending_len -= 1;
            i += 1;
        }
        while want - i >= 8 {
            buf[i..i + 8].copy_from_slice(&self.next_word().to_le_bytes());
            i += 8;
        }
        if i < want {
            self.pending = self.next_word().to_le_bytes();
            self.pending_len = 8;
            while i < want {
                buf[i] = self.pending[8 - self.pending_len];
                self.pending_len -= 1;
                i += 1;
            }
        }
        self.remaining -= want as u64;
        Ok(want)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunking_does_not_change_the_stream() {
        let mut whole = Vec::new();
        SyntheticReader::new(7, 1003).read_to_end(&mut whole).unwrap();
        assert_eq!(whole.len(), 1003);
        let mut r = SyntheticReader::new(7, 1003);
        let mut pieces = Vec::new();
        let mut step = 1;
        loop {
            let mut b = vec![0u8; step];
            let n = r.read(&mut b).unwrap();
            if n == 0 {
                break;
            }
            pieces.extend_from_slice(&b[..n]);
            step = step % 13 + 1;
        }
        assert_eq!(pieces, whole);
        let mut other = Vec::new();
        SyntheticReader::new(8, 1003).read_to_end(&mut other).unwrap();
        assert_ne!(other, whole);
    }
}
