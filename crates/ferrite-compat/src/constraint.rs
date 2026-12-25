use serde_json::Value;

/// Finite-language JSON schema subset used for exact constrained decoding.
#[derive(Clone, Debug)]
pub struct JsonSchemaGrammar {
    alternatives: Vec<Vec<u8>>,
}

impl JsonSchemaGrammar {
    pub fn compile(schema: &Value) -> Result<Self, String> {
        let values = expand(schema)?;
        if values.is_empty() { return Err("schema has no valid JSON alternatives".into()); }
        let mut alternatives = Vec::with_capacity(values.len());
        for value in values {
            let encoded = serde_json::to_vec(&value).map_err(|e| e.to_string())?;
            if encoded.len() > 16 * 1024 { return Err("schema alternative exceeds 16 KiB".into()); }
            alternatives.push(encoded);
        }
        Ok(Self { alternatives })
    }

    pub fn accepts(&self, json: &[u8]) -> bool {
        self.alternatives.iter().any(|candidate| candidate == json)
    }

    pub fn utf8_alternatives(&self) -> &[Vec<u8>] { &self.alternatives }
}

fn expand(schema: &Value) -> Result<Vec<Value>, String> {
    if let Some(value) = schema.get("const") { return Ok(vec![value.clone()]); }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        if values.is_empty() { return Err("enum must not be empty".into()); }
        if values.len() > 256 { return Err("enum exceeds 256 alternatives".into()); }
        return Ok(values.clone());
    }
    if schema.get("type").and_then(Value::as_str) != Some("object") {
        return Err("supported schema subset: enum, const, or finite object properties".into());
    }
    let props = schema.get("properties").and_then(Value::as_object)
        .ok_or("object schema requires properties")?;
    let required = schema.get("required").and_then(Value::as_array);
    if props.is_empty() || required.map_or(false, |r| r.len() != props.len())
        || required.is_some_and(|r| props.keys().any(|k| !r.iter().any(|v| v.as_str() == Some(k))))
        || schema.get("additionalProperties").and_then(Value::as_bool) == Some(true)
    { return Err("finite objects require every property and forbid additional properties".into()); }
    let mut rows = vec![serde_json::Map::new()];
    for (key, value_schema) in props {
        let values = expand(value_schema)?;
        let mut next = Vec::new();
        for row in &rows {
            for value in &values {
                let mut item = row.clone();
                item.insert(key.clone(), value.clone());
                next.push(item);
                if next.len() > 256 { return Err("object schema exceeds 256 alternatives".into()); }
            }
        }
        rows = next;
    }
    Ok(rows.into_iter().map(Value::Object).collect())
}

/// CPU token mask. Idle masks return sampled tokens without allocation or launches.
#[derive(Clone, Debug)]
pub struct TokenMask { alternatives: Option<Vec<Vec<u32>>> }

impl TokenMask {
    pub fn new(alternatives: Vec<Vec<u32>>) -> Result<Self, String> {
        if alternatives.is_empty() || alternatives.iter().any(Vec::is_empty) { return Err("token grammar must be non-empty".into()); }
        Ok(Self { alternatives: Some(alternatives) })
    }

    pub const fn idle() -> Self { Self { alternatives: None } }

    pub fn select(&self, prefix: &[u32], sampled: u32) -> Option<u32> {
        let Some(alternatives) = &self.alternatives else { return Some(sampled); };
        let mut fallback = None;
        for sequence in alternatives {
            if sequence.starts_with(prefix) && sequence.len() > prefix.len() {
                let next = sequence[prefix.len()];
                fallback.get_or_insert(next);
                if next == sampled { return Some(sampled); }
            }
        }
        fallback
    }

    pub const fn mask_kernel_launches(&self) -> usize { 0 }

    pub fn max_tokens(&self) -> Option<usize> {
        self.alternatives.as_ref()?.iter().map(Vec::len).max()
    }

    pub fn accepts(&self, prefix: &[u32]) -> bool {
        self.alternatives.as_ref().is_some_and(|items| items.iter().any(|seq| seq == prefix))
    }

    pub fn is_complete(&self, prefix: &[u32]) -> bool {
        let Some(items) = &self.alternatives else { return false; };
        items.iter().any(|seq| seq == prefix)
            && !items.iter().any(|seq| seq.len() > prefix.len() && seq.starts_with(prefix))
    }
}
