use qpeek_core::{QpeekError, QpeekResult};

/// WonderTrader block magic `"&^%$#@!\0"` (first 7 ASCII bytes `"&^%$#@!"`).
pub const DSB_MAGIC_PREFIX: &[u8; 7] = b"&^%$#@!";
/// Standard Zstd frame magic `0xFD2FB528` (little-endian `[0x28, 0xB5, 0x2F, 0xFD]`).
pub const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// WonderTrader block data category (`WTSMarcos.h` / `WtDataStorage/DataDefine.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsbBlockKind {
    RtMinute1,
    RtMinute5,
    RtTicks,
    RtCache,
    RtTransaction,
    RtOrderDetail,
    RtOrderQueue,
    HisTicks,
    HisMinute1,
    HisMinute5,
    HisDay,
    HisTransaction,
    HisOrderDetail,
    HisOrderQueue,
    Unknown(u16),
}

impl DsbBlockKind {
    pub fn from_raw(raw_type: u16) -> Self {
        match raw_type {
            1 => Self::RtMinute1,
            2 => Self::RtMinute5,
            3 => Self::RtTicks,
            4 => Self::RtCache,
            5 => Self::RtTransaction,
            6 => Self::RtOrderDetail,
            7 => Self::RtOrderQueue,
            // Canonical WonderTrader `BlockType` (`DataDefine.h`):
            // 21=m1, 22=m5, 23=d1, 24=ticks, 25=trans, 26=orddtl, 27=ordque
            // (20 kept as legacy alias for third-party tick writers; multi-row layout scoring disambiguates all cases)
            20 | 24 => Self::HisTicks,
            21 => Self::HisMinute1,
            22 => Self::HisMinute5,
            23 => Self::HisDay,
            25 => Self::HisTransaction,
            26 => Self::HisOrderDetail,
            27 => Self::HisOrderQueue,
            other => Self::Unknown(other),
        }
    }

    pub const fn short_code(self) -> &'static str {
        match self {
            Self::RtMinute1 => "rt_m1",
            Self::RtMinute5 => "rt_m5",
            Self::RtTicks => "rt_tick",
            Self::RtCache => "rt_cache",
            Self::RtTransaction => "rt_trans",
            Self::RtOrderDetail => "rt_orddtl",
            Self::RtOrderQueue => "rt_ordque",
            Self::HisTicks => "tick",
            Self::HisMinute1 => "m1",
            Self::HisMinute5 => "m5",
            Self::HisDay => "d1",
            Self::HisTransaction => "trans",
            Self::HisOrderDetail => "orddtl",
            Self::HisOrderQueue => "ordque",
            Self::Unknown(_) => "unknown",
        }
    }

    pub fn description_with_raw(self, raw_type: u16) -> String {
        match self {
            Self::RtMinute1 => format!("{raw_type} (BT_RT_Minute1 · Realtime 1m K-Line)"),
            Self::RtMinute5 => format!("{raw_type} (BT_RT_Minute5 · Realtime 5m K-Line)"),
            Self::RtTicks => format!("{raw_type} (BT_RT_Ticks · Realtime Tick)"),
            Self::RtCache => format!("{raw_type} (BT_RT_Cache · Realtime Quote Cache)"),
            Self::RtTransaction => format!("{raw_type} (BT_RT_Trnsctn · Realtime Transaction)"),
            Self::RtOrderDetail => format!("{raw_type} (BT_RT_OrdDtl · Realtime Order Detail)"),
            Self::RtOrderQueue => format!("{raw_type} (BT_RT_OrdQue · Realtime Order Queue)"),
            Self::HisTicks => format!("{raw_type} (BT_HIS_Ticks · Historical Tick)"),
            Self::HisMinute1 => format!("{raw_type} (BT_HIS_Minute1 · Historical 1m K-Line)"),
            Self::HisMinute5 => format!("{raw_type} (BT_HIS_Minute5 · Historical 5m K-Line)"),
            Self::HisDay => format!("{raw_type} (BT_HIS_Day · Historical Daily K-Line)"),
            Self::HisTransaction => format!("{raw_type} (BT_HIS_Trnsctn · Historical Transaction)"),
            Self::HisOrderDetail => {
                format!("{raw_type} (BT_HIS_OrdDtl · Historical Order Detail)")
            }
            Self::HisOrderQueue => format!("{raw_type} (BT_HIS_OrdQue · Historical Order Queue)"),
            Self::Unknown(code) => format!("{code} (Unknown BlockType)"),
        }
    }

    pub const fn is_realtime(self) -> bool {
        matches!(
            self,
            Self::RtMinute1
                | Self::RtMinute5
                | Self::RtTicks
                | Self::RtCache
                | Self::RtTransaction
                | Self::RtOrderDetail
                | Self::RtOrderQueue
        )
    }

    pub const fn is_kline(self) -> bool {
        matches!(
            self,
            Self::HisMinute1
                | Self::HisMinute5
                | Self::HisDay
                | Self::RtMinute1
                | Self::RtMinute5
        )
    }

    pub const fn is_tick(self) -> bool {
        matches!(self, Self::HisTicks | Self::RtTicks)
    }

    pub const fn is_rt_cache(self) -> bool {
        matches!(self, Self::RtCache)
    }

    pub const fn is_order_queue(self) -> bool {
        matches!(self, Self::HisOrderQueue | Self::RtOrderQueue)
    }

    pub const fn is_order_detail(self) -> bool {
        matches!(self, Self::HisOrderDetail | Self::RtOrderDetail)
    }

    pub const fn is_transaction(self) -> bool {
        matches!(self, Self::HisTransaction | Self::RtTransaction)
    }
}

/// Parsed packed `.dsb` / `.dmb` header (`#pragma pack(push, 1)` safe via explicit byte offsets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsbHeader {
    pub raw_type: u16,
    pub kind: DsbBlockKind,
    pub version: u16,
    /// Exact byte offset where the record payload (raw or zstd-compressed) begins.
    pub header_len: usize,
    /// Byte length of the record payload inside the file.
    pub payload_size: u64,
    /// Whether the payload is Zstd-compressed.
    pub is_zstd_compressed: bool,
    /// Optional explicit active record count stored in RT mmap block headers (`_size` out of `_capacity`).
    pub rt_record_count: Option<usize>,
    /// Optional pre-allocated capacity stored in RT mmap block headers (`_capacity`).
    pub rt_capacity: Option<usize>,
    /// Optional trading date stored in RT block headers.
    pub rt_date: Option<u32>,
}

impl DsbHeader {
    pub fn version_description(&self) -> String {
        match (self.version, self.is_zstd_compressed) {
            (4, true) => "4 (BLOCK_VERSION_CMP_V2 · V2 Zstd)".to_string(),
            (3, false) => "3 (BLOCK_VERSION_RAW_V2 · V2 Raw)".to_string(),
            (2, true) => "2 (BLOCK_VERSION_CMP · V1 Zstd)".to_string(),
            (1, false) => "1 (BLOCK_VERSION_RAW · V1 Raw)".to_string(),
            (0, false) => "0 (Raw Array)".to_string(),
            (v, true) => format!("{v} (Zstd Compressed)"),
            (v, false) => format!("{v} (Uncompressed)"),
        }
    }
}

#[inline]
fn is_plausible_header_date(d: u32) -> bool {
    if !(1990_01_01..=2099_12_31).contains(&d) {
        return false;
    }
    let m = (d / 100) % 100;
    let day = d % 100;
    (1..=12).contains(&m) && (1..=31).contains(&day)
}

/// Parses the leading header bytes (`>= 12` bytes, typically first 64 bytes) and total file size.
pub fn parse_dsb_header(prefix: &[u8], file_len: u64) -> QpeekResult<DsbHeader> {
    if prefix.len() < 12 || file_len < 12 {
        return Err(QpeekError::engine(
            "dsb",
            format!("file too small ({file_len} bytes) to contain a valid WonderTrader DSB header"),
        ));
    }

    if &prefix[0..7] != DSB_MAGIC_PREFIX {
        return Err(QpeekError::engine(
            "dsb",
            "invalid DSB/DMB magic header (expected '&^%$#@!')",
        ));
    }

    let raw_type = u16::from_le_bytes([prefix[8], prefix[9]]);
    let version = u16::from_le_bytes([prefix[10], prefix[11]]);
    let kind = DsbBlockKind::from_raw(raw_type);

    // 1. Realtime `.dmb` mmap block headers (`BT_RT_*`, types 1..=7):
    if kind.is_realtime() && file_len >= 20 && prefix.len() >= 20 {
        // Special case: `cache.dmb` (`type == 4`, `RTBlockHeader`, 20 bytes, NO `date` field):
        // `[0..8] flag`, `[8..10] type`, `[10..12] version`, `[12..16] size`, `[16..20] capacity`.
        if kind.is_rt_cache() {
            let zstd_at_20 = prefix.len() >= 24 && prefix[20..24] == ZSTD_FRAME_MAGIC;
            let count = u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;
            let cap = u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]) as usize;
            if count <= cap && cap > 0 {
                return Ok(DsbHeader {
                    raw_type,
                    kind,
                    version,
                    header_len: 20,
                    payload_size: file_len - 20,
                    is_zstd_compressed: zstd_at_20 || version == 2 || version == 4,
                    rt_record_count: Some(count),
                    rt_capacity: Some(cap),
                    rt_date: None,
                });
            }
        }

        // Regular `RTDayBlockHeader` (24 bytes packed):
        // `[0..8] flag`, `[8..10] type`, `[10..12] version`,
        // `[12..16] size (u32)`, `[16..20] capacity (u32)`, `[20..24] date (u32 YYYYMMDD)`.
        if file_len >= 24 && prefix.len() >= 24 {
            let zstd_at_20 = prefix[20..24] == ZSTD_FRAME_MAGIC;
            if !zstd_at_20 {
                let sz =
                    u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;
                let cap =
                    u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]) as usize;
                let date20 = u32::from_le_bytes([prefix[20], prefix[21], prefix[22], prefix[23]]);
                let zstd_at_24 = prefix.len() >= 28 && prefix[24..28] == ZSTD_FRAME_MAGIC;

                let rem24 = file_len - 24;
                let matches_cap_formula = cap > 0
                    && [60u64, 68, 88, 96, 104, 112, 280, 402, 432, 480, 512]
                        .iter()
                        .any(|&rec_sz| rem24 == (cap as u64).saturating_mul(rec_sz));

                if sz <= cap
                    && cap > 0
                    && (is_plausible_header_date(date20) || matches_cap_formula || zstd_at_24)
                {
                    return Ok(DsbHeader {
                        raw_type,
                        kind,
                        version,
                        header_len: 24,
                        payload_size: rem24,
                        is_zstd_compressed: zstd_at_24 || version == 2 || version == 4,
                        rt_record_count: Some(sz),
                        rt_capacity: Some(cap),
                        rt_date: is_plausible_header_date(date20).then_some(date20),
                    });
                }

                // Alternate ordering `[12..16] date`, `[16..20] size`, `[20..24] capacity`
                let date12 = u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]);
                let sz16 =
                    u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]) as usize;
                let cap20 =
                    u32::from_le_bytes([prefix[20], prefix[21], prefix[22], prefix[23]]) as usize;
                if is_plausible_header_date(date12) && sz16 <= cap20 && cap20 > 0 {
                    return Ok(DsbHeader {
                        raw_type,
                        kind,
                        version,
                        header_len: 24,
                        payload_size: rem24,
                        is_zstd_compressed: zstd_at_24 || version == 2 || version == 4,
                        rt_record_count: Some(sz16),
                        rt_capacity: Some(cap20),
                        rt_date: Some(date12),
                    });
                }
            }
        }
    }

    // 2. Standard `BlockHeaderV2` (20 bytes packed: `flag[8] + type(u16) + version(u16) + size(u64)`)
    //    Used by all historical `.dsb` blocks (versions 0, 1, 2, 3, 4).
    if file_len >= 20 && prefix.len() >= 20 {
        let declared_size = u64::from_le_bytes([
            prefix[12], prefix[13], prefix[14], prefix[15], prefix[16], prefix[17], prefix[18],
            prefix[19],
        ]);
        let zstd_at_20 = prefix.len() >= 24 && prefix[20..24] == ZSTD_FRAME_MAGIC;
        let is_known_his_version = matches!(version, 0..=4);

        if is_known_his_version || declared_size == file_len - 20 || zstd_at_20 {
            let max_avail = file_len - 20;
            let payload_size = if declared_size > 0 && declared_size <= max_avail {
                declared_size
            } else {
                max_avail
            };
            let is_zstd = zstd_at_20 || version == 2 || version == 4;
            return Ok(DsbHeader {
                raw_type,
                kind,
                version,
                header_len: 20,
                payload_size,
                is_zstd_compressed: is_zstd,
                rt_record_count: None,
                rt_capacity: None,
                rt_date: None,
            });
        }
    }

    // 3. Legacy 12-byte `BlockHeader` (`flag[8] + type(u16) + version(u16)`)
    let zstd_at_12 = prefix.len() >= 16 && prefix[12..16] == ZSTD_FRAME_MAGIC;
    Ok(DsbHeader {
        raw_type,
        kind,
        version,
        header_len: 12,
        payload_size: file_len - 12,
        is_zstd_compressed: zstd_at_12 || version == 2 || version == 4,
        rt_record_count: None,
        rt_capacity: None,
        rt_date: None,
    })
}
