// SPDX-License-Identifier: Apache-2.0
//! Verified transfer of an exact physical representation between stores.

use std::io::{self, Read, Seek, SeekFrom};

use crate::identity::digest::Digest;

use super::*;

impl LocalCas {
    pub(super) fn import_copy(&self, reader: &mut dyn Read, digest: &Digest, bytes: u64, rep: &Representation) -> Result<(), CasError> {
        let (path, mut file) = self.create_staging()?;
        let mut guard = StagingGuard(Some(path.clone()));
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "physical representation does not match its recorded identity or size");
        let (physical, size) = self.stream_into(&mut reader.take(rep.physical_bytes.saturating_add(1)), &mut file, &path)?;
        if physical != rep.physical_sha256 || size != rep.physical_bytes {
            return Err(invalid()).ctx("import", &path);
        }
        file.seek(SeekFrom::Start(0)).ctx("seek", &path)?;
        let logical = match rep.encoding {
            Encoding::Raw => (physical == *digest).then_some(size),
            Encoding::Zstd => seekable::check(&file, digest, self.opts.buffer_bytes).ctx("verify", &path)?,
        };
        if logical != Some(bytes) {
            return Err(invalid()).ctx("import", &path);
        }
        self.finish_staging(file, &path, &mut guard)?;
        let outcome = self.publish_copy(*digest, rep.encoding, &path, &mut guard)?;
        if outcome != PutOutcome::Deduplicated {
            return Ok(());
        }
        let copy = self.copy_path(digest, rep.encoding);
        let file = open_nofollow(&copy).ctx("open", &copy)?;
        let actual = Digest::of_reader(&mut &file, self.opts.buffer_bytes).ctx("verify", &copy)?;
        if actual != (physical, size) {
            return Err(invalid()).ctx("import", &copy);
        }
        Ok(())
    }
}
