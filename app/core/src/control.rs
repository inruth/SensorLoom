//! Simple controls: a few choices in plain words (quality, file size) that a module offers over
//! its params, and the module's settings for a quick preview (docs/MODULES.md, "Controls and preview").
//!
//! They come after profile, pipeline and preset, and before the user's own `--set`; a preview goes
//! over everything. Unlike `--set` values they are not pinned: the memory fit may still lower them.
use crate::manifest::{Module, Modules, ParamSpec, Pipeline};
use crate::params::{self, coerce, PVal, Resolved, Source};
use crate::{bail_cfg, ConfigError, Result};
use indexmap::IndexMap;
use toml::{Table, Value};

#[derive(Debug, Clone)]
pub struct Choice {
    pub id: String,
    pub label: String,
    pub help: String,
    /// param -> value, "x0.5" (times) or "<=7000" (at most; 0 counts as no limit)
    pub set: Table,
}

#[derive(Debug, Clone)]
pub struct Control {
    pub id: String,
    pub label: String,
    pub help: String,
    pub choices: Vec<Choice>,
}

impl Control {
    /// The choice that changes nothing.
    pub fn default(&self) -> &Choice {
        self.choices.iter().find(|c| c.set.is_empty()).expect("checked in parse")
    }
}

/// `[[control]]` tables of a module.toml.
pub fn parse(mid: &str, t: &Table) -> Result<Vec<Control>> {
    let s = |t: &Table, k: &str| t.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let tables = |t: &Table, k: &str| -> Vec<Table> {
        t.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_table).cloned().collect()).unwrap_or_default()
    };
    let mut out = Vec::new();
    for c in tables(t, "control") {
        let choices: Vec<Choice> = tables(&c, "choice")
            .iter()
            .map(|x| Choice {
                id: s(x, "id"),
                label: s(x, "label"),
                help: s(x, "help"),
                set: x.get("set").and_then(Value::as_table).cloned().unwrap_or_default(),
            })
            .collect();
        let c = Control { id: s(&c, "id"), label: s(&c, "label"), help: s(&c, "help"), choices };
        if c.id.is_empty() || c.choices.iter().any(|x| x.id.is_empty()) {
            bail_cfg!("{mid}: every [[control]] and [[control.choice]] needs an id");
        }
        if c.choices.iter().filter(|x| x.set.is_empty()).count() != 1 {
            bail_cfg!("{mid}: control {} needs exactly one choice without `set` (the default)", c.id);
        }
        out.push(c);
    }
    Ok(out)
}

/// `rule` applied to the value a param has so far.
fn apply(spec: &ParamSpec, now: &PVal, rule: &Value) -> Result<PVal> {
    let num = |v: &PVal| match v {
        PVal::Int(i) => Some(*i as f64),
        PVal::Float(f) => Some(*f),
        _ => None,
    };
    let make = |x: f64| if spec.kind == "int" { PVal::Int(x.round() as i64) } else { PVal::Float(x) };
    if let (Value::String(r), Some(x)) = (rule, num(now)) {
        let bad = || ConfigError(format!("bad rule {r:?}"));
        if let Some(f) = r.strip_prefix('x') {
            return Ok(make(x * f.trim().parse::<f64>().map_err(|_| bad())?));
        }
        if let Some(m) = r.strip_prefix("<=") {
            let m: f64 = m.trim().parse().map_err(|_| bad())?;
            return Ok(if x == 0.0 || x > m { make(m) } else { now.clone() });
        }
    }
    coerce(spec, PVal::from_toml(rule))
}

fn apply_all(m: &Module, r: &mut Resolved, set: &Table, src: Source) -> Result<()> {
    for (k, rule) in set {
        let Some(spec) = m.params.get(k) else { bail_cfg!("{}: unknown param '{k}'", m.id) };
        let Some((now, was)) = r.get(k) else { continue };
        // the user's own value stays, except in a preview
        if *was == Source::Set && src == Source::Control {
            continue;
        }
        let v = apply(spec, now, rule).map_err(|e| ConfigError(format!("{}: param {k}: {}", m.id, e.0)))?;
        if v != *now {
            r.insert(k.clone(), (v, src));
        }
    }
    Ok(())
}

/// The chosen controls this module has, then its preview settings.
pub fn adjust(m: &Module, r: &mut Resolved, chosen: &IndexMap<String, String>, preview: bool) -> Result<()> {
    for c in &m.controls {
        let Some(id) = chosen.get(&c.id) else { continue };
        let Some(x) = c.choices.iter().find(|x| x.id == *id) else {
            bail_cfg!("{}: {} has no choice '{id}' ({})", m.id, c.id, c.choices.iter().map(|x| x.id.as_str()).collect::<Vec<_>>().join(", "))
        };
        apply_all(m, r, &x.set, Source::Control)?;
    }
    if preview {
        apply_all(m, r, &m.preview, Source::Preview)?;
    }
    Ok(())
}

/// The controls of a pipeline with these modules in its slots, and for every choice whether it
/// makes a difference with this profile. One id offered by several steps is one control.
pub fn offered(mods: &Modules, pl: &Pipeline, slots: &IndexMap<String, String>, profile: &str) -> Vec<(Control, Vec<bool>)> {
    let mut out: Vec<(Control, Vec<bool>)> = Vec::new();
    for n in pl.nodes.iter().filter(|n| n.entry == "main") {
        let m = match (&n.slot, &n.module) {
            (Some(s), _) => slots.get(s).and_then(|c| mods.get(c, Some(s)).ok()),
            (_, Some(m)) => mods.get(m, None).ok(),
            _ => None,
        };
        let (Some(m), Ok(p)) = (m, mods.get(profile, Some("profiles"))) else { continue };
        let Ok(base) = params::resolve(m, p, None, Some(&n.params), &IndexMap::new()) else { continue };
        for c in &m.controls {
            let differs = |x: &Choice| {
                let mut r = base.clone();
                x.set.is_empty() || (apply_all(m, &mut r, &x.set, Source::Control).is_ok() && params::values(&r) != params::values(&base))
            };
            let d: Vec<bool> = c.choices.iter().map(differs).collect();
            match out.iter_mut().find(|(o, _)| o.id == c.id) {
                Some((o, was)) => {
                    for (x, d) in c.choices.iter().zip(d) {
                        if let Some(i) = o.choices.iter().position(|y| y.id == x.id) {
                            was[i] |= d;
                        }
                    }
                }
                None => out.push((c.clone(), d)),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(kind: &str) -> ParamSpec {
        ParamSpec { kind: kind.into(), default: None, help: String::new(), choices: vec!["a".into(), "x1".into()] }
    }

    #[test]
    fn rules() {
        let i = |now: i64, r: &str| apply(&spec("int"), &PVal::Int(now), &Value::String(r.into())).unwrap();
        assert_eq!(i(960, "x1.5"), PVal::Int(1440));
        assert_eq!(i(30000, "<=7000"), PVal::Int(7000));
        assert_eq!(i(3000, "<=7000"), PVal::Int(3000));
        assert_eq!(i(0, "<=640"), PVal::Int(640), "0 is no limit");
        assert_eq!(i(0, "x1.5"), PVal::Int(0));
        assert_eq!(apply(&spec("float"), &PVal::Float(0.0002), &Value::String("x0.5".into())).unwrap(), PVal::Float(0.0001));
        assert_eq!(apply(&spec("int"), &PVal::Int(1), &Value::Integer(5)).unwrap(), PVal::Int(5));
        assert_eq!(apply(&spec("enum"), &PVal::Str("a".into()), &Value::String("x1".into())).unwrap(), PVal::Str("x1".into()));
        assert!(apply(&spec("int"), &PVal::Int(1), &Value::String("xyz".into())).is_err());
    }

    #[test]
    fn one_default() {
        let t = |s: &str| parse("m", &s.parse::<Table>().unwrap());
        assert!(t("[[control]]\nid='q'\n[[control.choice]]\nid='a'\nset={x=1}").is_err());
        let c = t("[[control]]\nid='q'\n[[control.choice]]\nid='a'\nset={x=1}\n[[control.choice]]\nid='b'").unwrap();
        assert_eq!(c[0].default().id, "b");
    }
}
