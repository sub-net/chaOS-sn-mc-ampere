//! Model-agnostic `sm_120a` Ring-0 kernel bundle parser (`CHQ4KERN`, `CHNCKERN`, ...).

#[derive(Debug, Clone, Copy, Default)]
pub struct KernelMeta {
    pub code_offset: u32,
    pub code_size: u32,
    pub regs: u16,
    pub barriers: u8,
    pub smem_bytes: u32,
}

/// Parsed Ring-0 kernel bundle referencing raw aligned SASS blobs inside `-initrd`.
#[derive(Debug, Clone, Copy)]
pub struct KernelBundle<'a, const N: usize> {
    pub raw: &'a [u8],
    pub entries: [KernelMeta; N],
}

impl<'a, const N: usize> KernelBundle<'a, N> {
    pub fn parse(raw: &'a [u8], expected_magic: &[u8; 8], expected_version: u32) -> Option<Self> {
        let hdr_len = 16 + N * 16;
        if raw.len() < hdr_len {
            return None;
        }
        if &raw[0..8] != expected_magic {
            return None;
        }
        let ver = u32::from_le_bytes(raw[8..12].try_into().ok()?);
        let cnt = u32::from_le_bytes(raw[12..16].try_into().ok()?);
        if ver != expected_version || cnt as usize != N {
            return None;
        }
        let mut entries = [KernelMeta::default(); N];
        for (i, slot) in entries.iter_mut().enumerate() {
            let o = 16 + i * 16;
            let code_offset = u32::from_le_bytes(raw[o..o + 4].try_into().ok()?);
            let code_size = u32::from_le_bytes(raw[o + 4..o + 8].try_into().ok()?);
            let regs = u16::from_le_bytes(raw[o + 8..o + 10].try_into().ok()?);
            let barriers = raw[o + 10];
            let smem_bytes = u32::from_le_bytes(raw[o + 12..o + 16].try_into().ok()?);
            let end = (code_offset as usize).checked_add(code_size as usize)?;
            if end > raw.len() || (code_offset & 0xF) != 0 {
                return None;
            }
            *slot = KernelMeta {
                code_offset,
                code_size,
                regs,
                barriers,
                smem_bytes,
            };
        }
        Some(Self { raw, entries })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_parse_accepts_valid_and_rejects_corrupt_header_or_bounds() {
        let mut raw = [0u8; 64];
        raw[0..8].copy_from_slice(b"CHNCKERN");
        raw[8..12].copy_from_slice(&1u32.to_le_bytes());
        raw[12..16].copy_from_slice(&1u32.to_le_bytes());
        // entry 0: off=32 (16B-aligned), size=16, regs=64, bar=2, smem=1024
        raw[16..20].copy_from_slice(&32u32.to_le_bytes());
        raw[20..24].copy_from_slice(&16u32.to_le_bytes());
        raw[24..26].copy_from_slice(&64u16.to_le_bytes());
        raw[26] = 2;
        raw[28..32].copy_from_slice(&1024u32.to_le_bytes());

        let parsed = KernelBundle::<1>::parse(&raw, b"CHNCKERN", 1).expect("valid bundle");
        assert_eq!(parsed.entries[0].code_offset, 32);
        assert_eq!(parsed.entries[0].regs, 64);
        assert_eq!(parsed.entries[0].smem_bytes, 1024);

        // Wrong magic or wrong version rejected.
        assert!(KernelBundle::<1>::parse(&raw, b"CHQ4KERN", 1).is_none());
        assert!(KernelBundle::<1>::parse(&raw, b"CHNCKERN", 2).is_none());

        // Unaligned code_offset rejected.
        let mut unaligned = raw;
        unaligned[16..20].copy_from_slice(&36u32.to_le_bytes());
        assert!(KernelBundle::<1>::parse(&unaligned, b"CHNCKERN", 1).is_none());

        // Out-of-bounds code_offset + code_size rejected.
        let mut oob = raw;
        oob[20..24].copy_from_slice(&48u32.to_le_bytes());
        assert!(KernelBundle::<1>::parse(&oob, b"CHNCKERN", 1).is_none());
    }
}
