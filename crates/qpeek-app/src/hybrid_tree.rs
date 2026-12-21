use std::collections::HashSet;
use std::path::{Path, PathBuf};

use qpeek_core::{
    badge_for_path, detect_supported_file_fast, DatasetAddress, FileFormat, TreeNode, TreeNodeKind,
};

/// Flattened visible row in the left-hand hybrid navigation tree.
#[derive(Debug, Clone)]
pub struct FlatTreeRow {
    pub id: String,
    pub depth: usize,
    pub name: String,
    pub badge: Option<String>,
    pub expandable: bool,
    pub expanded: bool,
    pub is_loading: bool,
    pub kind: TreeNodeKind,
    pub file_path: Option<PathBuf>,
}

/// Inserts a top-level workspace directory or supported data file into `roots`, avoiding duplicates.
/// Uses a single `fs::metadata` stat and pure extension classification (`detect_supported_file_fast`,
/// 0 file opens on the UI thread so SMB `.db` files never stall the UI!).
pub fn upsert_root_path(roots: &mut Vec<TreeNode>, path: PathBuf) -> Option<String> {
    let meta = std::fs::metadata(&path).ok()?;
    if meta.is_dir() {
        let id = format!("dir:{}", path.display());
        if roots.iter().any(|n| n.id == id) {
            return Some(id);
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| path.display().to_string());
        roots.push(TreeNode {
            id: id.clone(),
            name,
            kind: TreeNodeKind::Directory { path },
            expandable: true,
            badge: Some("DIR".to_string()),
            children: None,
        });
        return Some(id);
    }

    if meta.is_file() {
        let detected = detect_supported_file_fast(&path)?;
        let id = format!("file:{}", path.display());
        if roots.iter().any(|n| n.id == id) {
            return Some(id);
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| path.display().to_string());
        let size_bytes = meta.len();
        let badge = Some(badge_for_path(&path, detected));
        roots.push(TreeNode {
            id: id.clone(),
            name,
            kind: TreeNodeKind::File {
                path,
                detected,
                size_bytes,
            },
            expandable: true,
            badge,
            children: None,
        });
        return Some(id);
    }

    None
}

/// Recursively locates the directory node matching `dir` and replaces its lazy-loaded `children`.
pub fn set_directory_children(nodes: &mut [TreeNode], dir: &Path, children: Vec<TreeNode>) -> bool {
    for node in nodes.iter_mut() {
        if let TreeNodeKind::Directory { path } = &node.kind {
            if path == dir {
                node.children = Some(children);
                return true;
            }
        }
        if let Some(sub) = node.children.as_mut() {
            if set_directory_children(sub, dir, children.clone()) {
                return true;
            }
        }
    }
    false
}

/// Recursively locates the file node matching `file_path` and replaces its inspected internal nodes.
pub fn set_file_children(
    nodes: &mut [TreeNode],
    file_path: &Path,
    children: Vec<TreeNode>,
) -> bool {
    let mut updated = false;
    for node in nodes.iter_mut() {
        if let TreeNodeKind::File { path, .. } = &node.kind {
            if path == file_path {
                node.children = Some(children.clone());
                updated = true;
            }
        }
        if let Some(sub) = node.children.as_mut() {
            if set_file_children(sub, file_path, children.clone()) {
                updated = true;
            }
        }
    }
    updated
}

/// Recursively locates all group nodes matching `node_id` and populates their lazy-loaded `children`.
pub fn set_group_children(nodes: &mut [TreeNode], node_id: &str, children: Vec<TreeNode>) -> bool {
    let mut updated = false;
    for node in nodes.iter_mut() {
        if node.id == node_id {
            let count = children.len();
            node.expandable = count > 0;
            node.badge = Some(format!("({count})"));
            if let TreeNodeKind::Group { child_count, .. } = &mut node.kind {
                *child_count = Some(count);
            }
            node.children = Some(children.clone());
            updated = true;
        }
        if let Some(sub) = node.children.as_mut() {
            if set_group_children(sub, node_id, children.clone()) {
                updated = true;
            }
        }
    }
    updated
}

/// Checks whether `target_file` is still present anywhere in the workspace navigation tree.
pub fn contains_file_path(nodes: &[TreeNode], target_file: &Path) -> bool {
    for node in nodes {
        match &node.kind {
            TreeNodeKind::File { path, .. } if path == target_file => return true,
            TreeNodeKind::Directory { path } if target_file.starts_with(path) => return true,
            TreeNodeKind::Group { address, .. }
            | TreeNodeKind::Dataset { address, .. }
            | TreeNodeKind::ScalarPreview { address, .. }
                if address.file_path == target_file =>
            {
                return true;
            }
            _ => {}
        }
        if let Some(sub) = node.children.as_deref() {
            if contains_file_path(sub, target_file) {
                return true;
            }
        }
    }
    false
}

/// Finds a node by `id` in the tree.
pub fn find_node<'a>(nodes: &'a [TreeNode], id: &str) -> Option<&'a TreeNode> {
    for node in nodes {
        if node.id == id {
            return Some(node);
        }
        if let Some(sub) = node.children.as_deref() {
            if let Some(found) = find_node(sub, id) {
                return Some(found);
            }
        }
    }
    None
}

/// Produces the flattened list of currently visible tree rows according to `expanded_ids`.
pub fn flatten_tree(
    roots: &[TreeNode],
    expanded_ids: &HashSet<String>,
    loading_ids: &HashSet<String>,
) -> Vec<FlatTreeRow> {
    let mut out = Vec::new();
    for node in roots {
        flatten_recursive(node, 0, expanded_ids, loading_ids, &mut out);
    }
    out
}

fn flatten_recursive(
    node: &TreeNode,
    depth: usize,
    expanded_ids: &HashSet<String>,
    loading_ids: &HashSet<String>,
    out: &mut Vec<FlatTreeRow>,
) {
    let expanded = expanded_ids.contains(&node.id);
    let file_path = match &node.kind {
        TreeNodeKind::File { path, .. } => Some(path.clone()),
        TreeNodeKind::Dataset { address, .. }
        | TreeNodeKind::Group { address, .. }
        | TreeNodeKind::ScalarPreview { address, .. } => Some(address.file_path.clone()),
        _ => None,
    };

    out.push(FlatTreeRow {
        id: node.id.clone(),
        depth,
        name: node.name.clone(),
        badge: node.badge.clone(),
        expandable: node.expandable,
        expanded,
        is_loading: loading_ids.contains(&node.id),
        kind: node.kind.clone(),
        file_path,
    });

    if expanded {
        if let Some(children) = node.children.as_deref() {
            for child in children {
                flatten_recursive(child, depth + 1, expanded_ids, loading_ids, out);
            }
        }
    }
}

/// Extracts a directly openable `DatasetAddress` if clicking/double-clicking `kind` should open a tab.
pub fn openable_address_for_node(kind: &TreeNodeKind) -> Option<DatasetAddress> {
    match kind {
        TreeNodeKind::Dataset { address, .. } | TreeNodeKind::ScalarPreview { address, .. } => {
            Some(address.clone())
        }
        // Convenience: clicking a `.parquet`/`.arrow`/`.feather`/`.pkl`/`.npy`/`.csv`/`.json`/`.sqlite`/`.duckdb`/`.db`/`.dsb` file directly opens its table/summary!
        TreeNodeKind::File { path, detected, .. }
            if matches!(
                detected.format,
                FileFormat::Parquet
                    | FileFormat::Arrow
                    | FileFormat::Pickle
                    | FileFormat::Numpy
                    | FileFormat::Csv
                    | FileFormat::Json
                    | FileFormat::Sqlite
                    | FileFormat::DuckDb
                    | FileFormat::Dsb
            ) =>
        {
            Some(DatasetAddress::new(path, detected.format, "/"))
        }
        _ => None,
    }
}
