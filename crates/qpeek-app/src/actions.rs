use gpui_kit::{App, KeyBinding};

gpui_kit::actions!(
    qpeek,
    [
        OpenFiles,
        OpenFolder,
        CloseActiveTab,
        NextTab,
        PrevTab,
        QuickSwitcher,
        GoToRowOrTime,
        ShowAbout,
        CloseOverlay,
        ReloadHot,
        ToggleRaw,
        ToggleTimezone,
        ToggleTheme,
        ToggleCandleScheme,
        SwitchToTable,
        SwitchToChart,
        SwitchToSchema,
        CopySelection,
        RowDown,
        RowUp,
        PageDown,
        PageUp,
    ]
);

pub const WORKSPACE_CONTEXT: &str = "QpeekWorkspace";
/// Active only when viewing `[Table]` with no text-input overlay open (prevents `j`/`k`/arrows/`Ctrl+C` from hijacking `Input`s).
pub const TABLE_NAV_CONTEXT: &str = "QpeekTableNav";
/// Active only when the `Ctrl+P` Quick Switcher overlay is open (allows Up/Down list navigation without hijacking `j`/`k`/`Ctrl+C`).
pub const QUICK_SWITCHER_CONTEXT: &str = "QpeekQuickSwitcher";

pub fn bind_default_keys(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("ctrl-o", OpenFiles, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-shift-o", OpenFolder, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-w", CloseActiveTab, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-tab", NextTab, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-shift-tab", PrevTab, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-pagedown", NextTab, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-pageup", PrevTab, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-p", QuickSwitcher, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-g", GoToRowOrTime, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("f1", ShowAbout, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("escape", CloseOverlay, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("f5", ReloadHot, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-r", ReloadHot, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-1", SwitchToTable, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-2", SwitchToChart, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-3", SwitchToSchema, Some(WORKSPACE_CONTEXT)),
        // Table-only navigation & TSV copy bindings (never active when any text Input is active)
        KeyBinding::new("ctrl-c", CopySelection, Some(TABLE_NAV_CONTEXT)),
        KeyBinding::new("j", RowDown, Some(TABLE_NAV_CONTEXT)),
        KeyBinding::new("k", RowUp, Some(TABLE_NAV_CONTEXT)),
        KeyBinding::new("down", RowDown, Some(TABLE_NAV_CONTEXT)),
        KeyBinding::new("up", RowUp, Some(TABLE_NAV_CONTEXT)),
        KeyBinding::new("pagedown", PageDown, Some(TABLE_NAV_CONTEXT)),
        KeyBinding::new("pageup", PageUp, Some(TABLE_NAV_CONTEXT)),
        // QuickSwitcher Up/Down list selection
        KeyBinding::new("down", RowDown, Some(QUICK_SWITCHER_CONTEXT)),
        KeyBinding::new("up", RowUp, Some(QUICK_SWITCHER_CONTEXT)),
    ]);
}
