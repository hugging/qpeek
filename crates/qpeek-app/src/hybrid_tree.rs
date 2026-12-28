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
    pub has_loaded_children: bool,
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

/// Recursively locates the directory node matching `dir` and replaces its lazy-loaded `children`
/// without cloning `children` or traversing unrelated file subtrees.
pub fn set_directory_children(nodes: &mut [TreeNode], dir: &Path, children: Vec<TreeNode>) -> bool {
    fn set_inner(nodes: &mut [TreeNode], dir: &Path, slot: &mut Option<Vec<TreeNode>>) -> bool {
        for node in nodes.iter_mut() {
            if let TreeNodeKind::Directory { path } = &node.kind {
                if path == dir {
                    node.children = slot.take();
                    return true;
                }
                if dir.starts_with(path) {
                    if let Some(sub) = node.children.as_mut() {
                        if set_inner(sub, dir, slot) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
    let mut slot = Some(children);
    set_inner(nodes, dir, &mut slot)
}

/// Recursively locates the file node(s) matching `file_path` and replaces inspected internal nodes
/// without cloning `children` across non-matching branches or descending into unrelated directories.
pub fn set_file_children(
    nodes: &mut [TreeNode],
    file_path: &Path,
    children: Vec<TreeNode>,
) -> bool {
    fn collect_matching_slots<'a>(
        nodes: &'a mut [TreeNode],
        file_path: &Path,
        out: &mut Vec<&'a mut Option<Vec<TreeNode>>>,
    ) {
        for node in nodes.iter_mut() {
            match &node.kind {
                TreeNodeKind::File { path, .. } if path == file_path => {
                    out.push(&mut node.children);
                }
                TreeNodeKind::Directory { path } if file_path.starts_with(path) => {
                    if let Some(sub) = node.children.as_mut() {
                        collect_matching_slots(sub, file_path, out);
                    }
                }
                _ => {}
            }
        }
    }

    let mut targets = Vec::new();
    collect_matching_slots(nodes, file_path, &mut targets);
    let Some((last, rest)) = targets.split_last_mut() else {
        return false;
    };
    for slot in rest.iter_mut() {
        **slot = Some(children.clone());
    }
    **last = Some(children);
    true
}

/// Recursively locates all group nodes matching `node_id` and populates their lazy-loaded `children`
/// without cloning `children` across non-matching branches.
pub fn set_group_children(nodes: &mut [TreeNode], node_id: &str, children: Vec<TreeNode>) -> bool {
    fn collect_group_targets<'a>(
        nodes: &'a mut [TreeNode],
        node_id: &str,
        out: &mut Vec<&'a mut TreeNode>,
    ) {
        for node in nodes.iter_mut() {
            if node.id == node_id {
                out.push(node);
                continue;
            }
            if matches!(
                node.kind,
                TreeNodeKind::Directory { .. }
                    | TreeNodeKind::File { .. }
                    | TreeNodeKind::Group { .. }
            ) {
                if let Some(sub) = node.children.as_mut() {
                    collect_group_targets(sub, node_id, out);
                }
            }
        }
    }

    let mut targets = Vec::new();
    collect_group_targets(nodes, node_id, &mut targets);
    let Some((last, rest)) = targets.split_last_mut() else {
        return false;
    };
    let count = children.len();
    for node in rest.iter_mut() {
        node.expandable = count > 0;
        node.badge = Some(format!("({count})"));
        if let TreeNodeKind::Group { child_count, .. } = &mut node.kind {
            *child_count = Some(count);
        }
        node.children = Some(children.clone());
    }
    last.expandable = count > 0;
    last.badge = Some(format!("({count})"));
    if let TreeNodeKind::Group { child_count, .. } = &mut last.kind {
        *child_count = Some(count);
    }
    last.children = Some(children);
    true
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
        has_loaded_children: node.children.is_some(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use qpeek_core::{CompressionKind, DetectedFileKind};

    #[test]
    fn large_10k_h5_directory_tree_mutations_and_flattening_stay_fast() {
        let dir = PathBuf::from("/workspace/h5_future");
        let children: Vec<TreeNode> = (0..10_000)
            .map(|i| {
                let p = dir.join(format!("C_{i:04}.h5"));
                TreeNode {
                    id: format!("file:{}", p.display()),
                    name: format!("C_{i:04}.h5"),
                    kind: TreeNodeKind::File {
                        path: p,
                        detected: DetectedFileKind {
                            format: FileFormat::Hdf5,
                            compression: CompressionKind::None,
                        },
                        size_bytes: 65_536,
                    },
                    expandable: true,
                    badge: Some("H5".to_string()),
                    children: None,
                }
            })
            .collect();

        let target_last = dir.join("C_9999.h5");
        let mut roots = vec![
            TreeNode {
                id: format!("dir:{}", dir.display()),
                name: "h5_future".to_string(),
                kind: TreeNodeKind::Directory { path: dir.clone() },
                expandable: true,
                badge: Some("DIR".to_string()),
                children: None,
            },
            // Duplicate standalone file root for the same file ensures multi-slot update works without losing either
            TreeNode {
                id: format!("file:{}", target_last.display()),
                name: "C_9999.h5".to_string(),
                kind: TreeNodeKind::File {
                    path: target_last.clone(),
                    detected: DetectedFileKind {
                        format: FileFormat::Hdf5,
                        compression: CompressionKind::None,
                    },
                    size_bytes: 65_536,
                },
                expandable: true,
                badge: Some("H5".to_string()),
                children: None,
            },
        ];

        assert!(set_directory_children(&mut roots, &dir, children));
        assert!(contains_file_path(&roots, &target_last));

        let ds_children = vec![TreeNode {
            id: format!("h5:{}:/data", target_last.display()),
            name: "data".to_string(),
            kind: TreeNodeKind::Dataset {
                address: DatasetAddress::new(&target_last, FileFormat::Hdf5, "/data"),
                shape: vec![1_000_000, 8],
                dtype_summary: "Compound(8)".to_string(),
            },
            expandable: false,
            badge: Some("Tick[1000000×8]".to_string()),
            children: None,
        }];
        assert!(set_file_children(&mut roots, &target_last, ds_children));

        let mut expanded = HashSet::new();
        expanded.insert(format!("dir:{}", dir.display()));
        expanded.insert(format!("file:{}", target_last.display()));
        let flat = flatten_tree(&roots, &expanded, &HashSet::new());
        // 1 dir + 10,000 files + 1 expanded dataset under C_9999 inside dir + 1 standalone file + 1 expanded dataset
        assert_eq!(flat.len(), 10_004);
        let expanded_rows: Vec<&FlatTreeRow> = flat
            .iter()
            .filter(|r| r.name == "C_9999.h5")
            .collect();
        assert_eq!(expanded_rows.len(), 2);
        assert!(expanded_rows.iter().all(|r| r.has_loaded_children && r.expanded));
    }
}
