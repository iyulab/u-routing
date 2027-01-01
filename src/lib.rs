//! # u-routing
//!
//! Vehicle routing optimization library providing models, heuristics, and
//! metaheuristic bridges for TSP, CVRP, and VRPTW variants.
//!
//! ## Modules
//!
//! - [`models`] — Domain model types (Customer, Vehicle, Route, Solution, Problem trait)
//! - [`distance`] — Distance and travel time matrix
//! - [`evaluation`] — Route feasibility checking and cost evaluation
//! - [`constructive`] — Constructive heuristics (Nearest Neighbor, Clarke-Wright)
//! - [`local_search`] — Local search operators (2-opt, Relocate)
//! - [`ga`] — Genetic algorithm with Prins split (giant tour encoding)
//! - [`alns`] — ALNS with destroy/repair operators
//! - [`fleet`] — Bringing a plan within a fixed number of vehicles

/// This crate's version, as published (`CARGO_PKG_VERSION`) — for a consumer
/// that reports what it was built against without reading a lock file.
///
/// ```
/// assert!(!u_routing::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod alns;
pub mod assignment;
pub mod balance;
pub mod constructive;
pub mod distance;
pub mod evaluation;
pub mod fleet;
pub mod ga;
pub mod local_search;
pub mod models;

#[cfg(any(feature = "wasm", feature = "ffi"))]
mod service;

#[cfg(all(test, any(feature = "wasm", feature = "ffi")))]
mod finite_out;

#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(any(feature = "wasm", feature = "ffi"))]
mod objects_only;

#[cfg(all(test, feature = "wasm"))]
mod engine_card;

#[cfg(feature = "ffi")]
pub mod ffi;

// The README's Rust examples are the first code most users copy, so they are
// compiled and run with the doc-tests. Without this they were checked by
// nothing.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
