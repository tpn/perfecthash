// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: BSD-3-Clause

use std::fmt;

/// Build or query failure. Native failures retain the original HRESULT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    EmptyKeys,
    TooManyKeys,
    AllocationFailed,
    ExactLookupDisabled,
    LengthMismatch,
    IncompatibleAbi(u32),
    WorkerUnavailable,
    InvalidTable,
    HResult(i32),
}

impl Error {
    /// Decode common OnlineJit statuses, including the solver's failure reasons.
    pub fn description(&self) -> &'static str {
        match *self {
            Self::EmptyKeys => "a table needs at least one key",
            Self::TooManyKeys => "too many keys for the selected table mode",
            Self::AllocationFailed => "could not allocate slot verification data",
            Self::ExactLookupDisabled => "exact lookup disabled: build with .exact(true)",
            Self::LengthMismatch => "query and output lengths differ",
            Self::IncompatibleAbi(_) => "incompatible PerfectHash hash ABI",
            Self::WorkerUnavailable => "could not start table creation thread",
            Self::InvalidTable => "invalid table or non-bijective slot mapping",
            Self::HResult(code) => match code as u32 {
                0x80070057 => "invalid argument",
                0x8007000e | 0xe0040086 => "out of memory",
                0x80004005 => "operation failed",
                0xe0040081 => "no solution found",
                0xe0040082 => "maximum solve attempts reached",
                0xe0040202 => "too many keys",
                0xe0040211 => "duplicate keys",
                0xe0040218 => "keys are not sorted",
                0xe0040223 => "table locked",
                0xe0040224 => "system call failed",
                0xe0040230 => "unsupported table, key width, or JIT configuration",
                0xe0040236 => "native invariant failed",
                0xe004041c => "LLVM backend unavailable",
                0xe004041e => "solve timed out",
                0xe004041f => "key projection search exhausted",
                _ => "PerfectHash operation failed",
            },
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.description())?;
        match *self {
            Self::HResult(code) => write!(f, " (HRESULT {code:#010x})"),
            Self::IncompatibleAbi(version) => write!(f, " ({version})"),
            _ => Ok(()),
        }
    }
}

impl std::error::Error for Error {}

#[inline]
pub(crate) fn check(status: i32) -> Result<(), Error> {
    if status < 0 {
        Err(Error::HResult(status))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hresult() {
        assert_eq!(check(1), Ok(()));
        let err = check(0xe0040211u32 as i32).unwrap_err();
        assert_eq!(err.to_string(), "duplicate keys (HRESULT 0xe0040211)");
        assert_eq!(check(-1), Err(Error::HResult(-1)));
    }
}
