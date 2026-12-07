#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod actions;
mod app_view;
mod chart_view;
mod config;
mod dataset_panel;
mod file_assoc;
mod hybrid_tree;
mod quick_nav;
mod schema_view;
mod table_view;

use std::path::PathBuf;
use std::sync::Arc;

use app_view::QpeekWorkspaceView;
use config::AppConfig;
use gpui_kit::component::theme::{Theme, ThemeMode};
use gpui_kit::component::TitleBar;
use gpui_kit::*;
use qpeek_core::{EngineRegistry, IoWorkerHandle};
use qpeek_csv::{CsvEngine, JsonEngine};
use qpeek_dsb::DsbEngine;
use qpeek_duckdb::{duckdb_runtime_badge, DuckDbEngine};
use qpeek_hdf5::{init_hdf5_runtime, Hdf5Engine};
use qpeek_parquet::{ArrowEngine, ParquetEngine};
use qpeek_pickle::{NumpyEngine, PickleEngine};
use qpeek_sqlite::{sqlite_runtime_badge, SqliteEngine};

// S2: Embed only the minimal Lucide/Window SVG icons actually referenced by gpui-component
// (`TitleBar`, `Table`, `Input`, `Button`) so Fat LTO + `/OPT:REF` dead-strips ~1,810 unused SVGs.
gpui_kit::assets::icon_assets!(
    QpeekAssets,
    [
        WindowMinimize,
        WindowRestore,
        WindowMaximize,
        WindowClose,
        Close,
        Check,
        ChevronDown,
        ChevronRight,
        ChevronLeft,
        ChevronsUpDown,
        SortAscending,
        SortDescending,
        Inbox,
        Loader,
        Search,
        Plus,
        Minus,
        Eye,
        EyeOff,
    ]
);

fn build_engine_registry() -> EngineRegistry {
    let mut registry = EngineRegistry::new();
    registry.register(Arc::new(CsvEngine::new()));
    registry.register(Arc::new(JsonEngine::new()));
    registry.register(Arc::new(ParquetEngine::new()));
    registry.register(Arc::new(ArrowEngine::new()));
    registry.register(Arc::new(PickleEngine::new()));
    registry.register(Arc::new(NumpyEngine::new()));
    registry.register(Arc::new(Hdf5Engine::new()));
    registry.register(Arc::new(DsbEngine::new()));
    registry.register(Arc::new(SqliteEngine::new()));
    registry.register(Arc::new(DuckDbEngine::new()));
    registry
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();

    if raw_args.iter().any(|a| a == "--version" || a == "-V") {
        println!("qpeek {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    if raw_args.iter().any(|a| a == "--register-assoc") {
        let groups = file_assoc::recommended_group_ids();
        match file_assoc::apply_associations(&groups) {
            Ok(count) => {
                println!(
                    "Registered {count} recommended quant file extensions in HKCU\\Software\\Classes."
                );
                return;
            }
            Err(err) => {
                eprintln!("Failed to register file associations: {err}");
                std::process::exit(1);
            }
        }
    }

    if raw_args.iter().any(|a| a == "--unregister-assoc") {
        match file_assoc::unregister_all_associations() {
            Ok(()) => {
                println!("Removed all qpeek file associations from HKCU\\Software\\Classes.");
                return;
            }
            Err(err) => {
                eprintln!("Failed to unregister file associations: {err}");
                std::process::exit(1);
            }
        }
    }

    let hdf5_info = init_hdf5_runtime().map_err(|e| e.to_string());

    if raw_args.iter().any(|a| a == "--check-runtime") {
        match hdf5_info {
            Ok(info) => {
                println!(
                    "qpeek {} | CSV / TXT + JSON / JSONL + Parquet + Arrow / Feather + Pickle + NumPy + {} + {} + {} + WonderTrader DSB Ready | Zero-Hold Handle OK",
                    env!("CARGO_PKG_VERSION"),
                    sqlite_runtime_badge(),
                    duckdb_runtime_badge(),
                    info.summary_badge()
                );
                if !(info.deflate && info.blosc && info.lzf && info.zstd) {
                    eprintln!("Missing required HDF5 filter(s): {info:?}");
                    std::process::exit(2);
                }
                return;
            }
            Err(err) => {
                eprintln!("HDF5 static initialization failed: {err}");
                std::process::exit(1);
            }
        }
    }

    let startup_paths: Vec<PathBuf> = raw_args
        .into_iter()
        .filter(|arg| !arg.starts_with('-'))
        .map(PathBuf::from)
        .collect();

    let config_path = AppConfig::resolve_path();
    let app_config = AppConfig::load_or_create(&config_path);
    let initial_theme = if app_config.dark_mode {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };

    let worker = IoWorkerHandle::spawn(build_engine_registry());

    application()
        .with_assets(QpeekAssets)
        .run(move |cx: &mut App| {
            init(cx);
            actions::bind_default_keys(cx);
            Theme::change(initial_theme, None, cx);

            let bounds = Bounds::centered(
                None,
                size(px(app_config.window_width), px(app_config.window_height)),
                cx,
            );
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..TitleBar::window_options()
            };

            let hdf5_info_clone = hdf5_info.clone();
            let startup_paths_clone = startup_paths.clone();
            let config_clone = app_config.clone();
            let config_path_clone = config_path.clone();
            let mut worker_opt = Some(worker);

            open_window(options, cx, move |window, cx| {
                let worker_handle = worker_opt
                    .take()
                    .unwrap_or_else(|| IoWorkerHandle::spawn(build_engine_registry()));
                cx.new(|cx| {
                    QpeekWorkspaceView::new(
                        worker_handle,
                        hdf5_info_clone.clone(),
                        startup_paths_clone.clone(),
                        config_clone.clone(),
                        config_path_clone.clone(),
                        window,
                        cx,
                    )
                })
            })
            .expect("failed to open qpeek main window");
        });
}
