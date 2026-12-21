//! Zero-UAC Windows File Associations (`HKCU\Software\Classes`) for portable `qpeek.exe`.
//!
//! Uses direct Win32 `advapi32.dll` and `shell32.dll` FFI with zero external crates:
//! - Writes strictly to `HKEY_CURRENT_USER\Software\Classes` (never requires Administrator / UAC).
//! - Registers `qpeek.DataFile` ProgID with embedded icon (`"<exe>",0`) + `Applications\<exe_name>`
//!   for Windows Explorer's **Open with** menu.
//! - Calls `SHChangeNotify(SHCNE_ASSOCCHANGED, ...)` so Explorer icons & menus refresh instantly.
//! - Cleanly unregisters only entries owned by `qpeek.DataFile` (never clobbers third-party ProgIDs).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const PROG_ID: &str = "qpeek.DataFile";
pub const PROG_ID_FRIENDLY: &str = "qpeek Quant Data File";

/// Logical format group displayed in the `File Associations` modal.
#[derive(Debug, Clone, Copy)]
pub struct FormatAssocGroup {
    pub id: &'static str,
    pub label: &'static str,
    pub extensions: &'static [&'static str],
    pub recommended_default: bool,
    pub note: &'static str,
}

pub const ASSOC_GROUPS: &[FormatAssocGroup] = &[
    FormatAssocGroup {
        id: "parquet",
        label: "Parquet",
        extensions: &[".parquet", ".parq", ".pq"],
        recommended_default: true,
        note: "Columnar quant datasets",
    },
    FormatAssocGroup {
        id: "arrow",
        label: "Arrow / Feather",
        extensions: &[".arrow", ".arrows", ".feather", ".ipc", ".ftr"],
        recommended_default: true,
        note: "Arrow IPC & Feather v2",
    },
    FormatAssocGroup {
        id: "pickle",
        label: "Pickle",
        extensions: &[".pkl", ".pickle", ".pk"],
        recommended_default: true,
        note: "Python / Pandas Pickle",
    },
    FormatAssocGroup {
        id: "numpy",
        label: "NumPy",
        extensions: &[".npy", ".npz"],
        recommended_default: true,
        note: "NumPy arrays & archives",
    },
    FormatAssocGroup {
        id: "hdf5",
        label: "HDF5",
        extensions: &[".h5", ".hdf5"],
        recommended_default: true,
        note: "Hierarchical matrices & ticks",
    },
    FormatAssocGroup {
        id: "dsb",
        label: "WonderTrader DSB",
        extensions: &[".dsb", ".dmb"],
        recommended_default: true,
        note: "Binary bars, ticks & L2 books",
    },
    FormatAssocGroup {
        id: "sqlite",
        label: "SQLite",
        extensions: &[".sqlite", ".sqlite3", ".db3", ".s3db", ".sl3", ".sqlitedb"],
        recommended_default: true,
        note: "Plaintext & encrypted SQLite",
    },
    FormatAssocGroup {
        id: "duckdb",
        label: "DuckDB",
        extensions: &[".duckdb", ".ddb"],
        recommended_default: true,
        note: "Requires plugins\\duckdb.dll",
    },
    FormatAssocGroup {
        id: "csv",
        label: "CSV / TSV / TXT / LOG",
        extensions: &[".csv", ".tsv", ".txt", ".log"],
        recommended_default: false,
        note: "Opt-in (preserves Excel / editor defaults)",
    },
    FormatAssocGroup {
        id: "json",
        label: "JSON / JSONL",
        extensions: &[".json", ".jsonl", ".ndjson"],
        recommended_default: false,
        note: "Opt-in (preserves code editor defaults)",
    },
    FormatAssocGroup {
        id: "db",
        label: "Generic .db",
        extensions: &[".db"],
        recommended_default: false,
        note: "Opt-in (auto-routes SQLite & DuckDB)",
    },
];

/// Snapshot of current `HKCU\Software\Classes` file association state.
#[derive(Debug, Clone)]
pub struct AssocStatus {
    pub current_exe: PathBuf,
    pub registered_exe: Option<PathBuf>,
    pub registered_extensions: HashSet<String>,
}

impl AssocStatus {
    pub fn has_path_mismatch(&self) -> bool {
        match &self.registered_exe {
            Some(reg) => !paths_equal_ci(reg, &self.current_exe),
            None => false,
        }
    }

    /// Computes initial group checkbox selection:
    /// if anything is already registered in HKCU, reflects registered groups;
    /// otherwise selects the `recommended_default` groups.
    pub fn initial_selected_groups(&self) -> HashSet<&'static str> {
        if !self.registered_extensions.is_empty() {
            let mut sel = HashSet::new();
            for group in ASSOC_GROUPS {
                if group
                    .extensions
                    .iter()
                    .any(|ext| self.registered_extensions.contains(*ext))
                {
                    sel.insert(group.id);
                }
            }
            return sel;
        }
        recommended_group_ids()
    }
}

pub fn recommended_group_ids() -> HashSet<&'static str> {
    ASSOC_GROUPS
        .iter()
        .filter(|g| g.recommended_default)
        .map(|g| g.id)
        .collect()
}

pub fn all_group_ids() -> HashSet<&'static str> {
    ASSOC_GROUPS.iter().map(|g| g.id).collect()
}

pub fn extensions_for_groups(selected_groups: &HashSet<&'static str>) -> Vec<&'static str> {
    let mut out = Vec::new();
    for g in ASSOC_GROUPS {
        if selected_groups.contains(g.id) {
            out.extend_from_slice(g.extensions);
        }
    }
    out
}

pub fn all_known_extensions() -> Vec<&'static str> {
    let mut out = Vec::new();
    for g in ASSOC_GROUPS {
        out.extend_from_slice(g.extensions);
    }
    out
}

/// Formats `shell\open\command` value: `"C:\path\to\qpeek.exe" "%1"`.
pub fn format_open_command(exe_path: &Path) -> String {
    format!("\"{}\" \"%1\"", exe_path.display())
}

/// Formats `DefaultIcon` value: `"C:\path\to\qpeek.exe",0`.
pub fn format_default_icon(exe_path: &Path) -> String {
    format!("\"{}\",0", exe_path.display())
}

/// Parses the executable path back out of a `"C:\path\to\qpeek.exe" "%1"` command string.
pub fn parse_exe_from_command(cmd: &str) -> Option<PathBuf> {
    let trimmed = cmd.trim();
    if let Some(rest) = trimmed.strip_prefix('"') {
        let end = rest.find('"')?;
        let exe = &rest[..end];
        if !exe.is_empty() {
            return Some(PathBuf::from(exe));
        }
        return None;
    }
    trimmed
        .split_whitespace()
        .next()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn paths_equal_ci(a: &Path, b: &Path) -> bool {
    a.to_string_lossy()
        .eq_ignore_ascii_case(&b.to_string_lossy())
}

fn current_exe_path() -> PathBuf {
    std::env::current_exe().unwrap_or_else(|_| PathBuf::from("qpeek.exe"))
}

fn exe_file_name(exe: &Path) -> String {
    exe.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("qpeek.exe")
        .to_string()
}

// ============================================================================
// Windows HKCU Registry & Shell Implementation (Zero External Crates)
// ============================================================================

#[cfg(windows)]
mod win_reg {
    use std::ffi::OsStr;
    use std::os::raw::c_void;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::ptr;

    pub type HKEY = isize;
    pub const HKEY_CURRENT_USER: HKEY = -2147483647isize; // 0x8000_0001
    pub const KEY_READ: u32 = 0x0002_0019;
    pub const KEY_WRITE: u32 = 0x0002_0006;
    pub const REG_SZ: u32 = 1;
    pub const ERROR_SUCCESS: u32 = 0;
    pub const ERROR_FILE_NOT_FOUND: u32 = 2;

    const SHCNE_ASSOCCHANGED: i32 = 0x0800_0000;
    const SHCNF_IDLIST: u32 = 0x0000;
    const SW_SHOWNORMAL: i32 = 1;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(
            h_key: HKEY,
            lp_sub_key: *const u16,
            reserved: u32,
            lp_class: *const u16,
            dw_options: u32,
            sam_desired: u32,
            lp_security_attributes: *const c_void,
            phk_result: *mut HKEY,
            lpdw_disposition: *mut u32,
        ) -> u32;
        fn RegOpenKeyExW(
            h_key: HKEY,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut HKEY,
        ) -> u32;
        fn RegSetValueExW(
            h_key: HKEY,
            lp_value_name: *const u16,
            reserved: u32,
            dw_type: u32,
            lp_data: *const u8,
            cb_data: u32,
        ) -> u32;
        fn RegQueryValueExW(
            h_key: HKEY,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> u32;
        fn RegDeleteValueW(h_key: HKEY, lp_value_name: *const u16) -> u32;
        fn RegDeleteTreeW(h_key: HKEY, lp_sub_key: *const u16) -> u32;
        fn RegCloseKey(h_key: HKEY) -> u32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHChangeNotify(
            w_event_id: i32,
            u_flags: u32,
            dw_item1: *const c_void,
            dw_item2: *const c_void,
        );
        fn ShellExecuteW(
            hwnd: *const c_void,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn set_sz(subkey: &str, value_name: Option<&str>, data: &str) -> Result<(), String> {
        let sub_w = to_wide(subkey);
        let mut hkey: HKEY = 0;
        let rc = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                sub_w.as_ptr(),
                0,
                ptr::null(),
                0,
                KEY_WRITE,
                ptr::null(),
                &mut hkey,
                ptr::null_mut(),
            )
        };
        if rc != ERROR_SUCCESS {
            return Err(format!("RegCreateKeyExW('{subkey}') failed (code {rc})"));
        }

        let name_w = value_name.map(to_wide);
        let name_ptr = name_w.as_ref().map_or(ptr::null(), |v| v.as_ptr());
        let data_w = to_wide(data);
        let byte_len = (data_w.len() * 2) as u32;
        let rc = unsafe {
            RegSetValueExW(
                hkey,
                name_ptr,
                0,
                REG_SZ,
                data_w.as_ptr() as *const u8,
                byte_len,
            )
        };
        unsafe { RegCloseKey(hkey) };
        if rc != ERROR_SUCCESS {
            return Err(format!("RegSetValueExW('{subkey}') failed (code {rc})"));
        }
        Ok(())
    }

    pub fn get_sz(subkey: &str, value_name: Option<&str>) -> Option<String> {
        let sub_w = to_wide(subkey);
        let mut hkey: HKEY = 0;
        let rc = unsafe {
            RegOpenKeyExW(HKEY_CURRENT_USER, sub_w.as_ptr(), 0, KEY_READ, &mut hkey)
        };
        if rc != ERROR_SUCCESS {
            return None;
        }

        let name_w = value_name.map(to_wide);
        let name_ptr = name_w.as_ref().map_or(ptr::null(), |v| v.as_ptr());
        let mut ty: u32 = 0;
        let mut byte_len: u32 = 0;
        let rc = unsafe {
            RegQueryValueExW(
                hkey,
                name_ptr,
                ptr::null_mut(),
                &mut ty,
                ptr::null_mut(),
                &mut byte_len,
            )
        };
        if rc != ERROR_SUCCESS || ty != REG_SZ {
            unsafe { RegCloseKey(hkey) };
            return None;
        }
        if byte_len == 0 {
            unsafe { RegCloseKey(hkey) };
            return Some(String::new());
        }

        let mut buf: Vec<u16> = vec![0u16; (byte_len as usize).div_ceil(2)];
        let rc = unsafe {
            RegQueryValueExW(
                hkey,
                name_ptr,
                ptr::null_mut(),
                &mut ty,
                buf.as_mut_ptr() as *mut u8,
                &mut byte_len,
            )
        };
        unsafe { RegCloseKey(hkey) };
        if rc != ERROR_SUCCESS {
            return None;
        }
        let u16_len = (byte_len as usize) / 2;
        buf.truncate(u16_len);
        while buf.last() == Some(&0) {
            buf.pop();
        }
        Some(std::ffi::OsString::from_wide(&buf).to_string_lossy().into_owned())
    }

    pub fn value_exists(subkey: &str, value_name: &str) -> bool {
        let sub_w = to_wide(subkey);
        let mut hkey: HKEY = 0;
        let rc = unsafe {
            RegOpenKeyExW(HKEY_CURRENT_USER, sub_w.as_ptr(), 0, KEY_READ, &mut hkey)
        };
        if rc != ERROR_SUCCESS {
            return false;
        }
        let name_w = to_wide(value_name);
        let mut ty: u32 = 0;
        let mut byte_len: u32 = 0;
        let rc = unsafe {
            RegQueryValueExW(
                hkey,
                name_w.as_ptr(),
                ptr::null_mut(),
                &mut ty,
                ptr::null_mut(),
                &mut byte_len,
            )
        };
        unsafe { RegCloseKey(hkey) };
        rc == ERROR_SUCCESS
    }

    pub fn delete_value(subkey: &str, value_name: Option<&str>) {
        let sub_w = to_wide(subkey);
        let mut hkey: HKEY = 0;
        let rc = unsafe {
            RegOpenKeyExW(HKEY_CURRENT_USER, sub_w.as_ptr(), 0, KEY_WRITE, &mut hkey)
        };
        if rc != ERROR_SUCCESS {
            return;
        }
        let name_w = value_name.map(to_wide);
        let name_ptr = name_w.as_ref().map_or(ptr::null(), |v| v.as_ptr());
        let _ = unsafe { RegDeleteValueW(hkey, name_ptr) };
        unsafe { RegCloseKey(hkey) };
    }

    pub fn delete_tree(subkey: &str) -> Result<(), String> {
        let sub_w = to_wide(subkey);
        let rc = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, sub_w.as_ptr()) };
        if rc == ERROR_SUCCESS || rc == ERROR_FILE_NOT_FOUND {
            Ok(())
        } else {
            Err(format!("RegDeleteTreeW('{subkey}') failed (code {rc})"))
        }
    }

    pub fn notify_shell_assoc_changed() {
        unsafe {
            SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, ptr::null(), ptr::null());
        }
    }

    pub fn open_windows_default_apps() -> Result<(), String> {
        let op = to_wide("open");
        let uri = to_wide("ms-settings:defaultapps");
        let rc = unsafe {
            ShellExecuteW(
                ptr::null(),
                op.as_ptr(),
                uri.as_ptr(),
                ptr::null(),
                ptr::null(),
                SW_SHOWNORMAL,
            )
        };
        if rc <= 32 {
            Err(format!("Failed to launch Windows Default Apps (code {rc})"))
        } else {
            Ok(())
        }
    }
}

/// Inspects current user-level (`HKCU\Software\Classes`) file associations for `qpeek`.
pub fn inspect_associations() -> AssocStatus {
    let current_exe = current_exe_path();
    #[cfg(not(windows))]
    {
        return AssocStatus {
            current_exe,
            registered_exe: None,
            registered_extensions: HashSet::new(),
        };
    }

    #[cfg(windows)]
    {
        let cmd_key = format!("Software\\Classes\\{PROG_ID}\\shell\\open\\command");
        let registered_exe = win_reg::get_sz(&cmd_key, None).and_then(|c| parse_exe_from_command(&c));

        let mut registered_extensions = HashSet::new();
        for ext in all_known_extensions() {
            let ext_key = format!("Software\\Classes\\{ext}");
            let open_with_key = format!("{ext_key}\\OpenWithProgids");
            let is_default = win_reg::get_sz(&ext_key, None)
                .is_some_and(|v| v.eq_ignore_ascii_case(PROG_ID));
            let in_open_with = win_reg::value_exists(&open_with_key, PROG_ID);
            if is_default || in_open_with {
                registered_extensions.insert(ext.to_string());
            }
        }

        AssocStatus {
            current_exe,
            registered_exe,
            registered_extensions,
        }
    }
}

/// Applies the user's selected extension groups to `HKCU\Software\Classes` (zero UAC).
/// Unselected extensions previously owned by `qpeek.DataFile` are cleanly detached.
pub fn apply_associations(selected_groups: &HashSet<&'static str>) -> Result<usize, String> {
    let selected_exts = extensions_for_groups(selected_groups);
    if selected_exts.is_empty() {
        unregister_all_associations()?;
        return Ok(0);
    }

    #[cfg(not(windows))]
    {
        let _ = selected_exts;
        return Err("File association registration is only supported on Windows".to_string());
    }

    #[cfg(windows)]
    {
        let exe = current_exe_path();
        let exe_name = exe_file_name(&exe);
        let cmd = format_open_command(&exe);
        let icon = format_default_icon(&exe);

        // 1. Register `HKCU\Software\Classes\qpeek.DataFile` ProgID
        let prog_root = format!("Software\\Classes\\{PROG_ID}");
        win_reg::set_sz(&prog_root, None, PROG_ID_FRIENDLY)?;
        win_reg::set_sz(&format!("{prog_root}\\DefaultIcon"), None, &icon)?;
        win_reg::set_sz(&format!("{prog_root}\\shell\\open"), Some("FriendlyAppName"), "qpeek")?;
        win_reg::set_sz(&format!("{prog_root}\\shell\\open"), Some("Icon"), &icon)?;
        win_reg::set_sz(&format!("{prog_root}\\shell\\open\\command"), None, &cmd)?;

        // 2. Register `HKCU\Software\Classes\Applications\<exe_name>` for Explorer's "Open with" menu
        let app_root = format!("Software\\Classes\\Applications\\{exe_name}");
        let _ = win_reg::delete_tree(&format!("{app_root}\\SupportedTypes"));
        win_reg::set_sz(&app_root, Some("FriendlyAppName"), "qpeek — Quant Data Explorer")?;
        win_reg::set_sz(&format!("{app_root}\\DefaultIcon"), None, &icon)?;
        win_reg::set_sz(&format!("{app_root}\\shell\\open\\command"), None, &cmd)?;

        let selected_set: HashSet<&str> = selected_exts.iter().copied().collect();

        // 3. Bind selected extensions & cleanly detach unselected extensions owned by qpeek
        for ext in all_known_extensions() {
            let ext_key = format!("Software\\Classes\\{ext}");
            let open_with_key = format!("{ext_key}\\OpenWithProgids");
            if selected_set.contains(ext) {
                win_reg::set_sz(&open_with_key, Some(PROG_ID), "")?;
                win_reg::set_sz(&format!("{app_root}\\SupportedTypes"), Some(ext), "")?;
                // Set (Default) to our ProgID so unowned quant extensions open directly on double-click
                let existing = win_reg::get_sz(&ext_key, None);
                if existing
                    .as_deref()
                    .map(|s| s.trim().is_empty() || s.eq_ignore_ascii_case(PROG_ID))
                    .unwrap_or(true)
                {
                    win_reg::set_sz(&ext_key, None, PROG_ID)?;
                }
            } else {
                win_reg::delete_value(&open_with_key, Some(PROG_ID));
                if win_reg::get_sz(&ext_key, None)
                    .is_some_and(|v| v.eq_ignore_ascii_case(PROG_ID))
                {
                    win_reg::delete_value(&ext_key, None);
                }
            }
        }

        win_reg::notify_shell_assoc_changed();
        Ok(selected_exts.len())
    }
}

/// Cleanly removes all `qpeek` file associations and ProgID keys from `HKCU\Software\Classes`.
pub fn unregister_all_associations() -> Result<(), String> {
    #[cfg(not(windows))]
    {
        return Err("File association unregistration is only supported on Windows".to_string());
    }

    #[cfg(windows)]
    {
        let exe = current_exe_path();
        let exe_name = exe_file_name(&exe);

        for ext in all_known_extensions() {
            let ext_key = format!("Software\\Classes\\{ext}");
            let open_with_key = format!("{ext_key}\\OpenWithProgids");
            win_reg::delete_value(&open_with_key, Some(PROG_ID));
            if win_reg::get_sz(&ext_key, None).is_some_and(|v| v.eq_ignore_ascii_case(PROG_ID)) {
                win_reg::delete_value(&ext_key, None);
            }
        }

        win_reg::delete_tree(&format!("Software\\Classes\\{PROG_ID}"))?;
        win_reg::delete_tree(&format!("Software\\Classes\\Applications\\{exe_name}"))?;
        if !exe_name.eq_ignore_ascii_case("qpeek.exe") {
            let _ = win_reg::delete_tree("Software\\Classes\\Applications\\qpeek.exe");
        }
        if !exe_name.eq_ignore_ascii_case("qpeek-windows-x64.exe") {
            let _ = win_reg::delete_tree("Software\\Classes\\Applications\\qpeek-windows-x64.exe");
        }

        win_reg::notify_shell_assoc_changed();
        Ok(())
    }
}

/// Launches Windows Settings -> Default Apps so the user can change protected `UserChoice` defaults.
pub fn open_system_default_apps() -> Result<(), String> {
    #[cfg(windows)]
    {
        win_reg::open_windows_default_apps()
    }
    #[cfg(not(windows))]
    {
        Err("Only supported on Windows".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[core::prelude::v1::test]
    fn recommended_groups_cover_quant_formats_and_skip_general_text_formats() {
        let rec = recommended_group_ids();
        assert!(rec.contains("parquet"));
        assert!(rec.contains("arrow"));
        assert!(rec.contains("pickle"));
        assert!(rec.contains("numpy"));
        assert!(rec.contains("hdf5"));
        assert!(rec.contains("dsb"));
        assert!(rec.contains("sqlite"));
        assert!(rec.contains("duckdb"));
        // Must NOT hijack CSV/JSON/.db by default
        assert!(!rec.contains("csv"));
        assert!(!rec.contains("json"));
        assert!(!rec.contains("db"));

        let exts = extensions_for_groups(&rec);
        assert!(exts.contains(&".parquet"));
        assert!(exts.contains(&".duckdb"));
        assert!(exts.contains(&".sqlite"));
        assert!(!exts.contains(&".csv"));
        assert!(!exts.contains(&".db"));
    }

    #[core::prelude::v1::test]
    fn command_and_icon_quoting_round_trip_with_spaces() {
        let p = Path::new(r"C:\Program Files\qpeek\qpeek-windows-x64.exe");
        let cmd = format_open_command(p);
        assert_eq!(
            cmd,
            r#""C:\Program Files\qpeek\qpeek-windows-x64.exe" "%1""#
        );
        assert_eq!(parse_exe_from_command(&cmd).as_deref(), Some(p));
        assert_eq!(
            format_default_icon(p),
            r#""C:\Program Files\qpeek\qpeek-windows-x64.exe",0"#
        );
    }
}
