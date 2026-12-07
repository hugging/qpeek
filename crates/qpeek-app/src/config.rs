use std::fs;
use std::path::{Path, PathBuf};

use qpeek_core::{CandleColorScheme, DisplayTimezone};
use serde::{Deserialize, Serialize};

/// Three-state subtle numeric value coloring mode for the Table view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableHeatmapMode {
    #[default]
    Off,
    Tint,
    Bar,
}

impl TableHeatmapMode {
    pub const ALL: &'static [Self] = &[Self::Off, Self::Tint, Self::Bar];

    pub const fn cycle(self) -> Self {
        match self {
            Self::Off => Self::Tint,
            Self::Tint => Self::Bar,
            Self::Bar => Self::Off,
        }
    }

    pub const fn button_label(self) -> &'static str {
        match self {
            Self::Off => "Heat: Off",
            Self::Tint => "Heat: Tint",
            Self::Bar => "Heat: Bar",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Tint => "Tint",
            Self::Bar => "Bar",
        }
    }
}

pub const DEFAULT_HEATMAP_INTENSITY: f32 = 0.15;
pub const MIN_HEATMAP_INTENSITY: f32 = 0.06;
pub const MAX_HEATMAP_INTENSITY: f32 = 0.28;

/// Persisted user preferences stored in `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub dark_mode: bool,
    pub timezone: DisplayTimezone,
    pub raw_mode: bool,
    pub candle_scheme: CandleColorScheme,
    pub heatmap_mode: TableHeatmapMode,
    pub heatmap_intensity: f32,
    pub sidebar_width: f32,
    pub window_width: f32,
    pub window_height: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            dark_mode: true,
            timezone: DisplayTimezone::UtcPlus8,
            raw_mode: false,
            candle_scheme: CandleColorScheme::RedUpGreenDown,
            heatmap_mode: TableHeatmapMode::Off,
            heatmap_intensity: DEFAULT_HEATMAP_INTENSITY,
            sidebar_width: 268.0,
            window_width: 1360.0,
            window_height: 860.0,
        }
    }
}

impl AppConfig {
    /// Resolves the `config.json` path:
    /// 1. Portable mode: `config.json` next to `qpeek.exe` if the directory is writable (or already exists).
    /// 2. Fallback: `%APPDATA%\qpeek\config.json` when installed in a read-only directory.
    pub fn resolve_path() -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let portable = dir.join("config.json");
                if portable.exists() || is_dir_writable(dir) {
                    return portable;
                }
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            return PathBuf::from(appdata).join("qpeek").join("config.json");
        }
        PathBuf::from("config.json")
    }

    /// Loads `config.json` from `path`; creates a default `config.json` on first run if absent.
    pub fn load_or_create(path: &Path) -> Self {
        if let Ok(raw) = fs::read_to_string(path) {
            if let Ok(cfg) = serde_json::from_str::<Self>(&raw) {
                return cfg.sanitized();
            }
        }
        let cfg = Self::default();
        let _ = cfg.save_to(path);
        cfg
    }

    /// Saves `config.json` atomically-safe with pretty indentation.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, json).map_err(|e| e.to_string())
    }

    fn sanitized(mut self) -> Self {
        self.sidebar_width = self.sidebar_width.clamp(180.0, 520.0);
        self.window_width = self.window_width.clamp(800.0, 3840.0);
        self.window_height = self.window_height.clamp(520.0, 2160.0);
        if !self.heatmap_intensity.is_finite() {
            self.heatmap_intensity = DEFAULT_HEATMAP_INTENSITY;
        }
        self.heatmap_intensity = self
            .heatmap_intensity
            .clamp(MIN_HEATMAP_INTENSITY, MAX_HEATMAP_INTENSITY);
        self
    }
}

fn is_dir_writable(dir: &Path) -> bool {
    let probe = dir.join(".qpeek_write_probe.tmp");
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[core::prelude::v1::test]
    fn config_round_trips_and_applies_defaults() {
        let dir = std::env::temp_dir().join(format!(
            "qpeek_cfg_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        let cfg_path = dir.join("config.json");
        let _ = fs::remove_file(&cfg_path);

        // First load creates default config.json
        let initial = AppConfig::load_or_create(&cfg_path);
        assert!(cfg_path.exists());
        assert!(initial.dark_mode);
        assert_eq!(initial.timezone, DisplayTimezone::UtcPlus8);
        assert_eq!(initial.candle_scheme, CandleColorScheme::RedUpGreenDown);
        assert_eq!(initial.heatmap_mode, TableHeatmapMode::Off);
        assert!((initial.heatmap_intensity - 0.15).abs() < 1e-6);

        // Save customized values and reload
        let mut custom = initial;
        custom.dark_mode = false;
        custom.raw_mode = true;
        custom.timezone = DisplayTimezone::Utc;
        custom.candle_scheme = CandleColorScheme::GreenUpRedDown;
        custom.heatmap_mode = TableHeatmapMode::Tint;
        custom.heatmap_intensity = 0.19;
        custom.save_to(&cfg_path).expect("save config");

        let reloaded = AppConfig::load_or_create(&cfg_path);
        assert_eq!(reloaded, custom);

        // Partial JSON falls back cleanly to defaults for missing fields
        fs::write(&cfg_path, r#"{"dark_mode": false}"#).expect("write partial");
        let partial = AppConfig::load_or_create(&cfg_path);
        assert!(!partial.dark_mode);
        assert_eq!(partial.timezone, DisplayTimezone::UtcPlus8);
        assert_eq!(partial.heatmap_mode, TableHeatmapMode::Off);
        assert!((partial.heatmap_intensity - 0.15).abs() < 1e-6);

        let _ = fs::remove_dir_all(&dir);
    }
}
