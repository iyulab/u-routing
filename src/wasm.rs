//! WASM bindings for u-routing.
//!
//! Exposes a VRP solver to JavaScript via `wasm-bindgen`. Only compiled when
//! the `wasm` feature is enabled.
//!
//! # Usage (JavaScript)
//! ```js
//! import { solve_vrp } from '@iyulab/u-routing';
//!
//! // Nearest neighbor (default)
//! const result = solve_vrp({
//!   customers: [
//!     { id: 1, x: 1.0, y: 2.0, demand: 10.0 },
//!     { id: 2, x: 3.0, y: 4.0, demand: 15.0 },
//!   ],
//!   vehicles: [{ capacity: 100.0 }],
//!   depots: [{ x: 0.0, y: 0.0 }],
//!   method: "nn",   // "nn" | "savings" | "ga" | "alns"
//! });
//! console.log(result.routes, result.total_distance, result.num_vehicles);
//!
//! // GA with custom config
//! const gaResult = solve_vrp({
//!   customers: [...],
//!   vehicles: [{ capacity: 100.0 }],
//!   depots: [{ x: 0.0, y: 0.0 }],
//!   method: "ga",
//!   config: { population_size: 100, max_generations: 500 },
//! });
//!
//! // Time windows (every method keeps them)
//! const twResult = solve_vrp({
//!   customers: [
//!     { id: 1, x: 1.0, y: 2.0, demand: 10.0, time_window: [8.0, 12.0] },
//!     { id: 2, x: 3.0, y: 4.0, demand: 15.0, time_window: [10.0, 16.0] },
//!   ],
//!   vehicles: [{ capacity: 100.0 }],
//!   depots: [{ x: 0.0, y: 0.0 }],
//!   method: "ga",
//!   config: { population_size: 100, max_generations: 500 },
//! });
//! ```

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::service::{
    self, Arg, InputConfig, InputCustomer, InputDepot, InputSolution, InputVehicle, ServiceError,
};

// ============================================================================
// Error helper
// ============================================================================

/// Every refusal crosses into JavaScript as an `Error` whose `message` is the
/// readable text and which carries `code` -- a stable reason -- and the values
/// behind it as further properties (`id`, `index`, `parameter`, ...). A program
/// branches on `err.code` and reads the fields; `err.message` reads as it
/// always did.
fn js_err(error: ServiceError) -> JsValue {
    let js = js_sys::Error::new(&error.message);
    // `json_compatible` turns the map into a plain object; the default would
    // produce a JavaScript `Map`, which `Object.assign` does not read.
    if let Ok(fields) = error
        .fields
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
    {
        js_sys::Object::assign(&js, &fields.into());
    }
    js.into()
}

/// A NaN or ±Infinity found in a JS argument, and where it sits.
///
/// JSON has no non-finite numbers, so on the way to the wire schema
/// `serde_json` turns one into `null` and the caller would be told a value has
/// the wrong type. [`find_non_finite`] looks before that happens, so the
/// refusal names the real reason and the place.
struct NonFinite {
    /// The argument's name, then `.key` and `[i]` steps down to the array or
    /// field that holds the number.
    parameter: String,
    /// The number's position, when it is an array element.
    index: Option<usize>,
    value: f64,
}

impl NonFinite {
    fn message(&self) -> String {
        let at = match self.index {
            Some(i) => format!("{}[{i}]", self.parameter),
            None => self.parameter.clone(),
        };
        let got = if self.value.is_nan() {
            "NaN"
        } else if self.value > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        };
        format!("{at}: expected a finite number, got {got}")
    }

    /// `parameter` and `index` (`null` when the number is not an array element).
    fn fields(&self) -> serde_json::Value {
        serde_json::json!({ "parameter": self.parameter, "index": self.index })
    }
}

/// The first NaN or ±Infinity in `value`, searching arrays, iterables and
/// plain objects. `allow_nan` lets NaN through for an input that reads it as a
/// missing value; it then arrives as `null`.
fn find_non_finite(value: &JsValue, parameter: &str, allow_nan: bool) -> Option<NonFinite> {
    let refused = |n: f64| !n.is_finite() && !(allow_nan && n.is_nan());
    let found = |index: Option<usize>, value: f64| NonFinite {
        parameter: parameter.to_string(),
        index,
        value,
    };
    if let Some(n) = value.as_f64() {
        return refused(n).then(|| found(None, n));
    }
    if !value.is_object() {
        return None;
    }
    if let Ok(Some(items)) = js_sys::try_iter(value) {
        for (i, item) in items.enumerate() {
            // An iterator that throws is left for serde to report.
            let item = item.ok()?;
            match item.as_f64() {
                Some(n) if refused(n) => return Some(found(Some(i), n)),
                Some(_) => {}
                None => {
                    let inner = find_non_finite(&item, &format!("{parameter}[{i}]"), allow_nan);
                    if inner.is_some() {
                        return inner;
                    }
                }
            }
        }
        return None;
    }
    let object: &js_sys::Object = wasm_bindgen::JsCast::unchecked_ref(value);
    for entry in js_sys::Object::entries(object).iter() {
        let pair: js_sys::Array = wasm_bindgen::JsCast::unchecked_into(entry);
        let key = pair.get(0).as_string().unwrap_or_default();
        let inner = find_non_finite(
            &pair.get(1),
            &service::field_path(parameter, &key),
            allow_nan,
        );
        if inner.is_some() {
            return inner;
        }
    }
    None
}

/// Deserialize a native JS value, rejecting JSON strings with an actionable
/// message and prefixing the offending parameter name to any serde error.
fn from_js<T: serde::de::DeserializeOwned>(value: JsValue, arg: Arg) -> Result<T, JsValue> {
    let param = arg.name();
    let refuse = |message: String| js_err(ServiceError::malformed_input(param, message));
    if value.as_string().is_some() {
        return Err(refuse(format!(
            "{param}: expected a native JS object/array, got a string — \
             pass the value directly, not JSON.stringify(...)"
        )));
    }
    if let Some(mut found) = find_non_finite(&value, arg.root(), false) {
        if found.parameter.is_empty() {
            found.parameter.push_str(param);
        }
        return Err(js_err(ServiceError::value_not_finite(
            found.message(),
            found.fields(),
        )));
    }
    // serde-wasm-bindgen reads only a struct's declared fields from a JS
    // object, so `deny_unknown_fields` never sees extra keys. Round-trip
    // through serde_json::Value so the strict wire schema is enforced.
    let json: serde_json::Value =
        serde_wasm_bindgen::from_value(value).map_err(|e| refuse(format!("{param}: {e}")))?;
    from_json(json, arg).map_err(js_err)
}

/// The half of [`from_js`] that enforces the wire schema, apart from the
/// `JsValue` (which cannot be built off `wasm32`) so tests walk the same path a
/// JS caller does. A refusal names where it stopped: see
/// [`service::failure_site`].
fn from_json<T: serde::de::DeserializeOwned>(
    json: serde_json::Value,
    arg: Arg,
) -> Result<T, ServiceError> {
    serde_path_to_error::deserialize(crate::objects_only::ObjectsOnly(json))
        .map_err(|e| service::malformed_at(arg, &e))
}

// ============================================================================
// Input shape
// ============================================================================
//
// Customers, vehicles and solver settings are the shared wire types in
// `service`. Only the top level is this binding's own.

#[derive(Deserialize, tsify::Tsify)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
struct VrpInput {
    customers: Vec<InputCustomer>,
    #[serde(default)]
    #[tsify(optional)]
    vehicles: Vec<InputVehicle>,
    /// The depots, at least one: where routes start and end. A vehicle's `depot`
    /// is an index into this list.
    depots: Vec<InputDepot>,
    /// Distance (and travel time) between every two points, the depots first
    /// and then the customers in the order given -- with one depot,
    /// `distances[0][1]` is the depot to `customers[0]`. Square and symmetric, entries finite and not
    /// negative. Absent or `null`: the Euclidean distance between `x`/`y`.
    #[serde(default)]
    #[tsify(optional, type = "number[][] | null")]
    distances: Option<Vec<Vec<f64>>>,
    /// Travel time between every two points, laid out as `distances`. Time
    /// windows, `max_duration` and each route's `duration` are kept on it;
    /// lengths and costs stay the distances. Absent or `null`: travel time
    /// equals distance.
    #[serde(default)]
    #[tsify(optional, type = "number[][] | null")]
    durations: Option<Vec<Vec<f64>>>,
    #[serde(default = "service::default_method")]
    #[tsify(optional)]
    #[tsify(type = "\"nn\" | \"savings\" | \"ga\" | \"alns\"")]
    #[cfg_attr(test, schemars(schema_with = "crate::service::schema::method"))]
    method: String,
    #[serde(default)]
    #[tsify(optional)]
    #[tsify(type = "InputConfig | null")]
    config: Option<InputConfig>,
}

// ============================================================================
// Public WASM entry point
// ============================================================================

/// Checks a plan against the problem it was solved for: every customer served
/// once or reported unassigned, each route within its vehicle's capacity,
/// time windows, `max_distance` and `max_duration`, the fleet's
/// `max_vehicles` and (for `"nn"`) one route per vehicle, and the reported
/// `total_distance`. `problem` is the `solve_vrp` request, read the same way;
/// `solution` is a plan in the shape `solve_vrp` returns -- its `routes`,
/// `route_vehicles`, `unassigned` and `total_distance`, from `solve_vrp` or
/// from anywhere else.
///
/// # Errors
/// The refusals of `solve_vrp` for the problem, and `dimension_mismatch` when
/// `solution.route_vehicles` does not have one entry per route. A plan that
/// breaks the problem is not an error: its violations are the result.
#[wasm_bindgen(unchecked_return_type = "CheckOutput")]
pub fn check_vrp_solution(
    #[wasm_bindgen(unchecked_param_type = "VrpInput")] problem: JsValue,
    #[wasm_bindgen(unchecked_param_type = "InputSolution")] solution: JsValue,
) -> Result<JsValue, JsValue> {
    let input: VrpInput = from_js(problem, Arg::Request("problem"))?;
    let solution: InputSolution = from_js(solution, Arg::Part("solution"))?;
    let config = input.config.unwrap_or_default();
    let output = service::check(
        &service::ProblemInput {
            depots: &service::depot_points(&input.depots),
            customers: &input.customers,
            vehicles: &input.vehicles,
            distances: input.distances.as_deref(),
            durations: input.durations.as_deref(),
        },
        &input.method,
        &config,
        &solution,
    )
    .map_err(js_err)?;
    #[cfg(test)]
    crate::finite_out::assert_finite(&output);
    serde_wasm_bindgen::to_value(&output)
        .map_err(|e| js_err(ServiceError::internal(&e.to_string())))
}

/// Every method `solve_vrp` takes, with the `config` settings each reads:
/// `[{ name: "nn", reads: ["max_vehicles"] }, { name: "ga", reads: [...] }, ...]`.
///
/// It is the table `solve_vrp`'s refusal of a setting the method does not read
/// (`invalid_option`) comes from, so a form can show only the settings that
/// change the chosen method's run.
#[wasm_bindgen(unchecked_return_type = "MethodInfo[]")]
pub fn available_methods() -> Result<JsValue, JsValue> {
    serde_wasm_bindgen::to_value(&service::methods())
        .map_err(|e| js_err(ServiceError::internal(&e.to_string())))
}

/// Every refusal `code` this package's functions throw, with the fields that
/// can come with it, and every violation `code` `check_vrp_solution` reports:
/// `{ refusals: [{ code, fields }], violations: [{ code, fields, checkers }] }`.
///
/// It is built from the tables the refusals and violations come from, so a
/// caller that translates codes can check its list against the package's.
#[wasm_bindgen(unchecked_return_type = "Codes")]
pub fn codes() -> Result<JsValue, JsValue> {
    serde_wasm_bindgen::to_value(&service::codes())
        .map_err(|e| js_err(ServiceError::internal(&e.to_string())))
}

/// Solve a capacitated VRP problem.
///
/// # Arguments
/// * `problem` — A native JS object matching the VRP input schema.
///
/// # Supported methods
/// - `"nn"` — Nearest Neighbor (default, fast)
/// - `"savings"` — Clarke-Wright Savings
/// - `"ga"` — Hybrid genetic algorithm (Prins 2004): split, a population seeded
///   with constructive solutions, and local search after each mutation
/// - `"alns"` — Adaptive Large Neighborhood Search + local search
///
/// Only `"nn"` reads each vehicle; the others plan with one capacity. Every
/// method keeps time windows.
///
/// # Returns
/// A JS object with `routes`, `total_distance`, `num_vehicles`,
/// `method_used`, and `computation_time_ms`.
///
/// # Errors
/// Throws an `Error` carrying `code` and the values behind it: an unknown
/// method (`unknown_option`), a repeated customer id (`duplicate_id`), a time
/// window with `ready > due` (`invalid_time_window`), a demand or capacity
/// that is not a whole number of units (`not_whole_units`), a number outside
/// the range it takes -- a negative demand, a `max_vehicles` of 0, a solver
/// setting the method's runner bounds (`parameter_out_of_range`), a mixed
/// fleet the method cannot model (`mixed_fleet`), solver settings wrong only
/// beside the others (`invalid_option`), or an input of the wrong shape
/// (`malformed_input`).
#[wasm_bindgen(unchecked_return_type = "VrpOutput")]
pub fn solve_vrp(
    #[wasm_bindgen(unchecked_param_type = "VrpInput")] problem: JsValue,
) -> Result<JsValue, JsValue> {
    let input: VrpInput = from_js(problem, Arg::Request("problem"))?;
    let config = input.config.unwrap_or_default();

    let start = web_time();
    let mut output = service::solve(
        &service::ProblemInput {
            depots: &service::depot_points(&input.depots),
            customers: &input.customers,
            vehicles: &input.vehicles,
            distances: input.distances.as_deref(),
            durations: input.durations.as_deref(),
        },
        &input.method,
        &config,
    )
    .map_err(js_err)?;
    output.computation_time_ms = elapsed_ms(start);

    #[cfg(test)]
    crate::finite_out::assert_finite(&output);
    serde_wasm_bindgen::to_value(&output)
        .map_err(|e| js_err(ServiceError::internal(&e.to_string())))
}

// ============================================================================
// Timing utilities (WASM-compatible)
// ============================================================================

/// Returns a timestamp in milliseconds: `Date.now()` in WASM; native test
/// builds read no clock and report 0.
#[cfg(target_arch = "wasm32")]
fn web_time() -> f64 {
    js_sys::Date::now()
}

#[cfg(not(target_arch = "wasm32"))]
fn web_time() -> f64 {
    // For native testing — not actually used in WASM builds
    0.0
}

#[cfg(target_arch = "wasm32")]
fn elapsed_ms(start: f64) -> f64 {
    js_sys::Date::now() - start
}

#[cfg(not(target_arch = "wasm32"))]
fn elapsed_ms(_start: f64) -> f64 {
    0.0
}

// ── Wire-schema strictness tests ─────────────────────────────────────

#[cfg(test)]
mod dto_strictness_tests {
    use serde_json::json;

    fn assert_rejects_unknown<T: serde::de::DeserializeOwned>(v: serde_json::Value) {
        match serde_json::from_value::<T>(v) {
            Ok(_) => panic!("unknown key must be rejected"),
            Err(e) => assert!(e.to_string().contains("unknown field"), "{e}"),
        }
    }

    #[test]
    fn vrp_input_rejects_unknown_keys() {
        // Real consumer defect class: GA options sent under `ga_config`
        // (schema key is `config`) were silently dropped before this guard.
        assert_rejects_unknown::<super::VrpInput>(json!({
            "customers": [
                { "id": 1, "x": 0.0, "y": 0.0 },
                { "id": 2, "x": 1.0, "y": 1.0 }
            ],
            "depots": [{ "x": 0.0, "y": 0.0 }],
            "method": "ga",
            "ga_config": { "population_size": 60 }
        }));
    }

    #[test]
    fn depot_rejects_unknown_keys() {
        assert_rejects_unknown::<super::InputDepot>(json!({
            "x": 0.0, "y": 0.0, "id": 0
        }));
    }
}

#[cfg(test)]
mod path_tests {
    //! A value of the wrong type deep inside an argument is refused where it
    //! sits: `parameter` names the field, `index` its array position.

    #[test]
    fn a_bad_coordinate_is_refused_at_its_customer() {
        let err = super::from_json::<Vec<crate::service::InputCustomer>>(
            serde_json::json!([
                { "id": 1, "x": 1.0, "y": 2.0 },
                { "id": 2, "x": "far", "y": 0.0 }
            ]),
            super::Arg::Part("customers"),
        )
        .err()
        .expect("a string is not a number");
        assert_eq!(err.fields["code"], "malformed_input");
        assert_eq!(err.fields["parameter"], "customers[1].x");
        assert_eq!(err.fields["index"], 1);
    }

    /// `from_json` is the half of `from_js` after serde-wasm-bindgen has read
    /// the JS value into JSON. That reader turns a JS number that is a safe
    /// integer (`3`, `-1`, `3.0` -- the same number in JS) into a JSON integer
    /// and any other number (`2.5`) into a JSON float, so these JSON values
    /// are what a JS caller's arguments arrive as.
    fn problem(config: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "customers": [
                { "id": 1, "x": 1.0, "y": 2.0, "demand": 1.0 },
                { "id": 2, "x": 3.0, "y": 1.0, "demand": 1.0 },
                { "id": 3, "x": -2.0, "y": 4.0, "demand": 1.0 }
            ],
            "depots": [{ "x": 0.0, "y": 0.0 }],
            "method": "ga",
            "config": config,
        })
    }

    fn solve(
        problem: serde_json::Value,
    ) -> Result<crate::service::VrpOutput, crate::service::ServiceError> {
        let input: super::VrpInput = super::from_json(problem, super::Arg::Request("problem"))?;
        crate::service::solve(
            &crate::service::ProblemInput {
                depots: &crate::service::depot_points(&input.depots),
                customers: &input.customers,
                vehicles: &input.vehicles,
                distances: input.distances.as_deref(),
                durations: input.durations.as_deref(),
            },
            &input.method,
            &input.config.unwrap_or_default(),
        )
    }

    #[test]
    fn a_negative_count_is_a_range_refusal() {
        let err =
            solve(problem(serde_json::json!({ "population_size": -1 }))).expect_err("negative");
        assert_eq!(
            err.fields,
            serde_json::json!({ "code": "parameter_out_of_range",
                "parameter": "config.population_size", "method": "ga",
                "min": 2.0, "max": null, "got": -1.0 })
        );
    }

    #[test]
    fn a_fractional_count_is_malformed_at_its_field() {
        let err =
            solve(problem(serde_json::json!({ "max_generations": 2.5 }))).expect_err("not whole");
        assert_eq!(
            err.fields,
            serde_json::json!({ "code": "malformed_input",
                "parameter": "config.max_generations" })
        );
        assert!(
            err.message.contains("must be a whole number, got 2.5"),
            "{}",
            err.message
        );
    }

    #[test]
    fn a_whole_count_reads_as_itself() {
        let out = solve(problem(serde_json::json!({
            "population_size": 10, "max_generations": 2.0, "seed": 7, "max_vehicles": 3
        })))
        .expect("whole numbers");
        assert_eq!(out.method_used, "ga");
    }
}

#[cfg(test)]
mod engine_card_tests {
    //! The engine card's operations are this binding's exports, and the
    //! schemas it points at are generated from the types they read and return.

    use super::VrpInput;
    use crate::engine_card::{arg, Schemas};
    use crate::service::{CheckOutput, InputSolution, MethodInfo, VrpOutput};

    fn schemas() -> Schemas {
        let s = Schemas::new();
        s.op(
            "solve_vrp",
            vec![arg("problem", s.of::<VrpInput>())],
            s.of::<VrpOutput>(),
        );
        s.op(
            "check_vrp_solution",
            vec![
                arg("problem", s.of::<VrpInput>()),
                arg("solution", s.of::<InputSolution>()),
            ],
            s.of::<CheckOutput>(),
        );
        s.op("available_methods", vec![], s.of::<Vec<MethodInfo>>());
        s
    }

    #[test]
    fn the_schemas_are_generated_from_the_binding_types() {
        schemas().check("u-routing WebAssembly operations");
    }

    #[test]
    fn every_export_is_a_card_operation_with_its_arguments() {
        let s = schemas();
        s.check_exports(include_str!("wasm.rs"));
        s.check_card();
    }

    /// The only clocks the crate reads measure a call for
    /// `computation_time_ms`; the searches' deadline and their unseeded draw
    /// are in u-metaheur's runners, which the card declares for "ga" and
    /// "alns".
    #[test]
    fn the_clocks_only_time_the_call() {
        let expected: Vec<(String, &str)> =
            [("src/ffi.rs", "Instant::now"), ("src/wasm.rs", "Date::now")]
                .iter()
                .map(|(f, c)| (f.to_string(), *c))
                .collect();
        assert_eq!(crate::engine_card::clock_and_entropy_uses(), expected);
    }
}
