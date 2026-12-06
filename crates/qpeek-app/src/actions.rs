use gpui_kit::{App, KeyBinding};

gpui_kit::actions!(
    qpeek,
    [
        OpenFiles,
        OpenFolder,
        CloseActiveTab,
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

pub fn bind_default_keys(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("ctrl-o", OpenFiles, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-shift-o", OpenFolder, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-w", CloseActiveTab, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-p", QuickSwitcher, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-g", GoToRowOrTime, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("f1", ShowAbout, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("escape", CloseOverlay, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("f5", ReloadHot, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-r", ReloadHot, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-c", CopySelection, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-1", SwitchToTable, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-2", SwitchToChart, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("ctrl-3", SwitchToSchema, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("j", RowDown, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("k", RowUp, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("down", RowDown, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("up", RowUp, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("pagedown", PageDown, Some(WORKSPACE_CONTEXT)),
        KeyBinding::new("pageup", PageUp, Some(WORKSPACE_CONTEXT)),
    ]);
}
