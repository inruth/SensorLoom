//! Param values, coercion from strings and the precedence layers (docs/MODULES.md):
//! module default < profile override < pipeline node params < preset < simple controls (control.rs)
//! < `--set` < preview.
use crate::manifest::{Module, ParamSpec};
use crate::util::py_float;
use crate::{bail_cfg, ConfigError, Result};
use indexmap::IndexMap;
use serde::Serialize;
use toml::{Table, Value};

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum PVal {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<PVal>),
    Null,
}

impl PVal {
    pub fn from_toml(v: &Value) -> PVal {
        match v {
            Value::String(s) => PVal::Str(s.clone()),
            Value::Integer(i) => PVal::Int(*i),
            Value::Float(f) => PVal::Float(*f),
            Value::Boolean(b) => PVal::Bool(*b),
            Value::Array(a) => PVal::List(a.iter().map(PVal::from_toml).collect()),
            other => PVal::Str(other.to_string()),
        }
    }

    /// Python `str(x)` of the value.
    pub fn py_str(&self) -> String {
        match self {
            PVal::Bool(b) => {
                if *b {
                    "True".into()
                } else {
                    "False".into()
                }
            }
            PVal::Int(i) => i.to_string(),
            PVal::Float(f) => py_float(*f),
            PVal::Str(s) => s.clone(),
            PVal::List(l) => format!("[{}]", l.iter().map(PVal::py_str).collect::<Vec<_>>().join(", ")),
            PVal::Null => "None".into(),
        }
    }

    /// How the value reaches an entry as `LOOM_P_<NAME>`.
    pub fn env_str(&self) -> String {
        match self {
            PVal::Bool(b) => {
                if *b {
                    "1".into()
                } else {
                    "0".into()
                }
            }
            PVal::List(l) => l.iter().map(PVal::py_str).collect::<Vec<_>>().join(" "),
            PVal::Null => String::new(),
            other => other.py_str(),
        }
    }

    /// Text for an edit field / `--set` value that coerces back to the same value.
    pub fn edit_str(&self) -> String {
        match self {
            PVal::Bool(b) => {
                if *b {
                    "true".into()
                } else {
                    "false".into()
                }
            }
            other => other.env_str(),
        }
    }
}

/// Only strings are converted, other values are kept.
pub fn coerce(spec: &ParamSpec, v: PVal) -> Result<PVal> {
    let PVal::Str(s) = &v else { return Ok(v) };
    Ok(match spec.kind.as_str() {
        "int" => PVal::Int(s.trim().parse().map_err(|_| ConfigError(format!("invalid int {s:?}")))?),
        "float" => PVal::Float(s.trim().parse().map_err(|_| ConfigError(format!("invalid float {s:?}")))?),
        "bool" => PVal::Bool(matches!(s.to_lowercase().as_str(), "1" | "true" | "yes" | "on")),
        "list" => PVal::List(s.replace(',', " ").split_whitespace().map(|x| PVal::Str(x.into())).collect()),
        "enum" if !spec.choices.contains(s) => {
            bail_cfg!("'{s}' not in [{}]", spec.choices.iter().map(|c| format!("'{c}'")).collect::<Vec<_>>().join(", "))
        }
        _ => v,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Default,
    Profile,
    Node,
    Preset,
    Control,
    Set,
    Preview,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::Default => "default",
            Source::Profile => "profile",
            Source::Node => "pipeline",
            Source::Preset => "preset",
            Source::Control => "control",
            Source::Set => "set",
            Source::Preview => "preview",
        }
    }
}

pub type Resolved = IndexMap<String, (PVal, Source)>;

/// Merge all layers for `module`. `node_params` is the pipeline node's `params` table (plain keys
/// for any module, or a sub-table keyed by module id); `cli` are `--set` values for this node.
pub fn resolve(module: &Module, profile: &Module, preset: Option<&Table>, node_params: Option<&Table>, cli: &IndexMap<String, String>) -> Result<Resolved> {
    let mid = &module.id;
    let mut out: Resolved =
        module.params.iter().map(|(k, spec)| (k.clone(), (spec.default.as_ref().map(PVal::from_toml).unwrap_or(PVal::Null), Source::Default))).collect();
    let mut node_layer: IndexMap<String, PVal> = IndexMap::new();
    if let Some(np) = node_params {
        for (k, v) in np {
            if !v.is_table() {
                node_layer.insert(k.clone(), PVal::from_toml(v));
            }
        }
        if let Some(Value::Table(t)) = np.get(mid) {
            for (k, v) in t {
                node_layer.insert(k.clone(), PVal::from_toml(v));
            }
        }
    }
    let table_layer =
        |t: Option<&Table>| -> IndexMap<String, PVal> { t.map(|t| t.iter().map(|(k, v)| (k.clone(), PVal::from_toml(v))).collect()).unwrap_or_default() };
    let preset_layer = preset.and_then(|p| p.get("params")).and_then(Value::as_table).and_then(|p| p.get(mid)).and_then(Value::as_table);
    let layers = [
        (table_layer(profile.overrides.get(mid)), Source::Profile),
        (node_layer, Source::Node),
        (table_layer(preset_layer), Source::Preset),
        (cli.iter().map(|(k, v)| (k.clone(), PVal::Str(v.clone()))).collect(), Source::Set),
    ];
    for (layer, src) in layers {
        for (k, v) in layer {
            let Some(spec) = module.params.get(&k) else { bail_cfg!("{mid}: unknown param '{k}'") };
            let v = coerce(spec, v).map_err(|e| ConfigError(format!("{mid}: param {k}: {}", e.0)))?;
            out.insert(k, (v, src));
        }
    }
    Ok(out)
}

/// params set by the user (--set / GUI edits): the memory fit step leaves them as they are
pub fn pinned(r: &Resolved) -> String {
    r.iter().filter(|(_, (_, src))| matches!(src, Source::Set)).map(|(k, _)| k.as_str()).collect::<Vec<_>>().join(" ")
}

pub fn values(r: &Resolved) -> IndexMap<String, PVal> {
    r.iter().map(|(k, (v, _))| (k.clone(), v.clone())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_strings() {
        assert_eq!(PVal::Bool(true).env_str(), "1");
        assert_eq!(PVal::Float(30000.0).env_str(), "30000.0");
        assert_eq!(PVal::List(vec![PVal::Str("0".into()), PVal::Str("-1".into())]).env_str(), "0 -1");
        assert_eq!(PVal::Null.env_str(), "");
    }
}
