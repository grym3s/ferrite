#![cfg(feature = "http-compat")]

use ferrite_compat::constraint::{JsonSchemaGrammar, TokenMask};
use serde_json::json;

#[test]
fn compiles_finite_json_schema_and_rejects_unsupported_schema() {
    let grammar = JsonSchemaGrammar::compile(&json!({"enum": ["red", "blue"]})).unwrap();
    assert!(grammar.accepts(br#""red""#));
    assert!(!grammar.accepts(br#""green""#));
    assert!(JsonSchemaGrammar::compile(&json!({"type": "string"})).is_err());
}

#[test]
fn compiles_const_and_fixed_finite_object_schemas() {
    let constant = JsonSchemaGrammar::compile(&json!({"const": 7})).unwrap();
    assert!(constant.accepts(b"7"));
    let object = JsonSchemaGrammar::compile(&json!({
        "type": "object",
        "properties": {"mode": {"enum": ["safe", "fast"]}, "ok": {"const": true}},
        "required": ["mode", "ok"],
        "additionalProperties": false
    })).unwrap();
    assert!(object.accepts(br#"{"mode":"safe","ok":true}"#));
    assert!(!object.accepts(br#"{"mode":"safe","ok":true,"extra":0}"#));
}

#[test]
fn token_mask_replaces_invalid_sample_with_valid_next_token() {
    let mask = TokenMask::new(vec![vec![1, 2, 3], vec![1, 4]]).unwrap();
    assert_eq!(mask.select(&[], 9), Some(1));
    assert_eq!(mask.select(&[1], 4), Some(4));
    assert_eq!(mask.select(&[1], 9), Some(2));
    assert_eq!(mask.select(&[1, 2, 3], 8), None);
    assert_eq!(mask.max_tokens(), Some(3));
}

#[test]
fn scripted_constrained_generation_stays_in_grammar_and_idle_has_zero_mask_kernels() {
    let grammar = JsonSchemaGrammar::compile(&json!({"enum": ["ok"]})).unwrap();
    let sequence = grammar.utf8_alternatives().first().unwrap();
    let mask = TokenMask::new(vec![sequence.iter().map(|b| *b as u32).collect()]).unwrap();
    let scripted = [b'x' as u32, b'o' as u32, b'k' as u32, b'!' as u32];
    let mut emitted = Vec::new();
    for token in scripted {
        if let Some(token) = mask.select(&emitted, token) { emitted.push(token); }
    }
    assert_eq!(emitted, sequence.iter().map(|b| *b as u32).collect::<Vec<_>>());
    let idle = TokenMask::idle();
    assert_eq!(idle.select(&[], 77), Some(77));
    assert_eq!(idle.mask_kernel_launches(), 0);
}
