use std::collections::HashMap;

use serde_json::Value;

/// Parsed Pandas Footer JSON metadata embedded in Parquet `key_value_metadata["pandas"]`.
#[derive(Debug, Default, Clone)]
pub struct PandasMetadata {
    /// Maps Arrow column `field_name` -> `MultiIndex` level (0-based).
    pub index_levels: HashMap<String, usize>,
    /// Maps Arrow column `field_name` -> human-readable Pandas/NumPy type label.
    pub column_types: HashMap<String, String>,
    /// Optional Pandas display name overrides when `field_name` is `__index_level_0__` etc.
    pub display_names: HashMap<String, String>,
    pub pandas_version: Option<String>,
}

impl PandasMetadata {
    pub fn parse(json_str: &str) -> Option<Self> {
        let root: Value = serde_json::from_str(json_str).ok()?;
        let obj = root.as_object()?;

        let mut meta = Self::default();
        meta.pandas_version = obj
            .get("pandas_version")
            .and_then(Value::as_str)
            .map(ToString::to_string);

        if let Some(index_cols) = obj.get("index_columns").and_then(Value::as_array) {
            let mut level = 0usize;
            for item in index_cols {
                match item {
                    Value::String(field_name) => {
                        meta.index_levels.insert(field_name.clone(), level);
                        level += 1;
                    }
                    Value::Object(map) => {
                        // RangeIndex dicts ({"kind": "range", ...}) have no physical column;
                        // other dict descriptors may reference "field_name" or "name".
                        if map.get("kind").and_then(Value::as_str) != Some("range") {
                            if let Some(name) = map
                                .get("field_name")
                                .or_else(|| map.get("name"))
                                .and_then(Value::as_str)
                            {
                                meta.index_levels.insert(name.to_string(), level);
                                level += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(columns) = obj.get("columns").and_then(Value::as_array) {
            for col in columns {
                let Some(map) = col.as_object() else {
                    continue;
                };
                let Some(field_name) = map.get("field_name").and_then(Value::as_str) else {
                    continue;
                };

                if let Some(name_val) = map.get("name").and_then(Value::as_str) {
                    if !name_val.is_empty() && name_val != field_name {
                        meta.display_names
                            .insert(field_name.to_string(), name_val.to_string());
                    }
                }

                let pandas_type = map.get("pandas_type").and_then(Value::as_str);
                let numpy_type = map.get("numpy_type").and_then(Value::as_str);
                let combined = match (pandas_type, numpy_type) {
                    (Some(pt), Some(nt)) if pt != nt => format!("{pt} ({nt})"),
                    (Some(pt), _) => pt.to_string(),
                    (_, Some(nt)) => nt.to_string(),
                    (None, None) => continue,
                };
                meta.column_types.insert(field_name.to_string(), combined);
            }
        }

        Some(meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pandas_single_and_multi_index_footer_json() {
        let json = r#"{
            "index_columns": ["trade_date", "symbol"],
            "columns": [
                {"name": "trade_date", "field_name": "trade_date", "pandas_type": "datetime", "numpy_type": "datetime64[ns]"},
                {"name": "symbol", "field_name": "symbol", "pandas_type": "unicode", "numpy_type": "object"},
                {"name": "close", "field_name": "close", "pandas_type": "float64", "numpy_type": "float64"}
            ],
            "pandas_version": "2.2.3"
        }"#;
        let parsed = PandasMetadata::parse(json).expect("parse pandas json");
        assert_eq!(parsed.index_levels.get("trade_date"), Some(&0));
        assert_eq!(parsed.index_levels.get("symbol"), Some(&1));
        assert_eq!(parsed.index_levels.get("close"), None);
        assert_eq!(parsed.pandas_version.as_deref(), Some("2.2.3"));
        assert_eq!(
            parsed.column_types.get("trade_date").map(String::as_str),
            Some("datetime (datetime64[ns])")
        );
    }

    #[test]
    fn handles_range_index_without_false_positive_columns() {
        let json = r#"{
            "index_columns": [{"kind": "range", "name": null, "start": 0, "stop": 100, "step": 1}],
            "columns": [
                {"name": "price", "field_name": "price", "pandas_type": "float64", "numpy_type": "float64"}
            ]
        }"#;
        let parsed = PandasMetadata::parse(json).expect("parse range index");
        assert!(parsed.index_levels.is_empty());
    }
}
