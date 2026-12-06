use qpeek_core::{QpeekError, QpeekResult};

/// WonderTrader block magic `"&^%$#@!\0"` (first 7 ASCII bytes `"&^%$#@!"`).
pub const DSB_MAGIC_PREFIX: &[u8; 7] = b"&^%$#@!";
/// Standard Zstd frame magic `0xFD2FB528` (little-endian `[0x28, 0xB5, 0x2F, 0xFD]`).
pub const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// WonderTrader block data category (`DataDefine.h`).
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
    HisOrderQueue,
    HisOrderDetail,
    HisTransaction,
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
            20 => Self::HisTicks,
            21 => Self::HisMinute1,
            22 => Self::HisMinute5,
            23 => Self::HisDay,
            24 => Self::HisOrderQueue,
            25 => Self::HisOrderDetail,
            26 => Self::HisTransaction,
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
            Self::HisOrderQueue => "ordque",
            Self::HisOrderDetail => "orddtl",
            Self::HisTransaction => "trans",
            Self::Unknown(_) => "unknown",
        }
    }

    pub fn description(self) -> String {
        match self {
            Self::RtMinute1 => "1 (BT_RT_Minute1 · Realtime 1m K-Line)".to_string(),
            Self::RtMinute5 => "2 (BT_RT_Minute5 · Realtime 5m K-Line)".to_string(),
            Self::RtTicks => "3 (BT_RT_Ticks · Realtime Tick)".to_string(),
            Self::RtCache => "4 (BT_RT_Cache · Realtime Quote Cache)".to_string(),
            Self::RtTransaction => "5 (BT_RT_Trnsctn · Realtime Transaction)".to_string(),
            Self::RtOrderDetail => "6 (BT_RT_OrdDtl · Realtime Order Detail)".to_string(),
            Self::RtOrderQueue => "7 (BT_RT_OrdQue · Realtime Order Queue)".to_string(),
            Self::HisTicks => "20 (BT_HIS_Ticks · Historical Tick)".to_string(),
            Self::HisMinute1 => "21 (BT_HIS_Minute1 · Historical 1m K-Line)".to_string(),
            Self::HisMinute5 => "22 (BT_HIS_Minute5 · Historical 5m K-Line)".to_string(),
            Self::HisDay => "23 (BT_HIS_Day · Historical Daily K-Line)".to_string(),
            Self::HisOrderQueue => "24 (BT_HIS_OrderQueue · Historical Order Queue)".to_string(),
            Self::HisOrderDetail => "25 (BT_HIS_OrderDetail · Historical Order Detail)".to_string(),
            Self::HisTransaction => "26 (BT_HIS_Transaction · Historical Transaction)".to_string(),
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
            Self::HisMinute1 | Self::HisMinute5 | Self::HisDay | Self::RtMinute1 | Self::RtMinute5
        )
    }

    pub const fn is_tick(self) -> bool {
        matches!(self, Self::HisTicks | Self::RtTicks)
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
    /// Optional trading date stored in RT block headers.
    pub rt_date: Option<u32>,
}

impl DsbHeader {
    pub fn version_description(&self) -> String {
        match (self.version, self.is_zstd_compressed) {
            (4, true) => "4 (BLOCK_VERSION_CMP_V2 · Zstd)".to_string(),
            (3, false) => "3 (BLOCK_VERSION_RAW_V2 · Raw)".to_string(),
            (0, false) => "0 (Raw Array)".to_string(),
            (1, false) => "1 (BLOCK_VERSION_RAW · V1 Raw)".to_string(),
            (v, true) => format!("{v} (Zstd Compressed)"),
            (v, false) => format!("{v} (Uncompressed)"),
        }
    }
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
            "invalid DSB magic header (expected '&^%$#@!')",
        ));
    }

    let raw_type = u16::from_le_bytes([prefix[8], prefix[9]]);
    let version = u16::from_le_bytes([prefix[10], prefix[11]]);
    let kind = DsbBlockKind::from_raw(raw_type);

    // 1. Realtime mmap block headers (`BT_RT_*`, types 1..=7):
    //    `BlockHeader` (24 bytes in WT: `char flag[8]; u16 type; u16 version; u32 date;` OR
    //    `RTBlockHeader`: `BlockHeader(12/16) + u32 size + u32 capacity`).
    if kind.is_realtime() && file_len >= 24 && prefix.len() >= 24 {
        // Check if offset 20 has Zstd magic (in case someone wrote a V2 header with RT type)
        let zstd_at_20 = prefix.len() >= 24 && prefix[20..24] == ZSTD_FRAME_MAGIC;
        if !zstd_at_20 {
            // Standard WonderTrader `RTBlockHeader`:
            // `BlockHeader` (`flag[8] + type(u16) + version(u16) + date(u32)` = 16 bytes)
            // + `_size(u32)` + `_capacity(u32)` = 24 bytes total!
            let maybe_date = u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]);
            let count = u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]) as usize;
            let cap = u32::from_le_bytes([prefix[20], prefix[21], prefix[22], prefix[23]]) as usize;
            if (19900101..=20991231).contains(&maybe_date) && count <= cap && cap > 0 {
                return Ok(DsbHeader {
                    raw_type,
                    kind,
                    version,
                    header_len: 24,
                    payload_size: file_len - 24,
                    is_zstd_compressed: false,
                    rt_record_count: Some(count),
                    rt_date: Some(maybe_date),
                });
            }
            // Alternate RT header without date (`12 + size(u32) + capacity(u32) = 20` bytes)
            let count20 = u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;
            let cap20 = u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]) as usize;
            if count20 <= cap20 && cap20 > 0 {
                return Ok(DsbHeader {
                    raw_type,
                    kind,
                    version,
                    header_len: 20,
                    payload_size: file_len - 20,
                    is_zstd_compressed: false,
                    rt_record_count: Some(count20),
                    rt_date: None,
                });
            }
        }
    }

    // 2. Standard `BlockHeaderV2` (20 bytes packed: `flag[8] + type(u16) + version(u16) + size(u64)`)
    if file_len >= 20 && prefix.len() >= 20 {
        let declared_size = u64::from_le_bytes([
            prefix[12], prefix[13], prefix[14], prefix[15], prefix[16], prefix[17], prefix[18],
            prefix[19],
        ]);
        let zstd_at_20 = prefix.len() >= 24 && prefix[20..24] == ZSTD_FRAME_MAGIC;
        let is_v2_version = matches!(version, 0 | 3 | 4);

        // If version is V2 (0/3/4), OR declared_size matches remaining file bytes, OR Zstd magic sits at 20:
        if is_v2_version || declared_size == file_len - 20 || zstd_at_20 {
            let max_avail = file_len - 20;
            let payload_size = if declared_size > 0 && declared_size <= max_avail {
                declared_size
            } else {
                max_avail
            };
            let is_zstd = zstd_at_20 || version == 4 || (version == 1 && zstd_at_20);
            return Ok(DsbHeader {
                raw_type,
                kind,
                version,
                header_len: 20,
                payload_size,
                is_zstd_compressed: is_zstd,
                rt_record_count: None,
                rt_date: None,
            });
        }
    }

    // 3. Legacy V1 `BlockHeader` (12 bytes packed: `flag[8] + type(u16) + version(u16)`) or 16-byte with u32 date
    let zstd_at_12 = prefix.len() >= 16 && prefix[12..16] == ZSTD_FRAME_MAGIC;
    Ok(DsbHeader {
        raw_type,
        kind,
        version,
        header_len: 12,
        payload_size: file_len - 12,
        is_zstd_compressed: zstd_at_12 || version == 2 || version == 4,
        rt_record_count: None,
        rt_date: None,
    })
}
