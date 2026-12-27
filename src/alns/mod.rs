//! ALNS (Adaptive Large Neighborhood Search) components for vehicle routing.
//!
//! - [`RoutingSolution`] — Lightweight solution representation for ALNS
//! - [`RoutingAlnsProblem`] — [`AlnsProblem`](u_metaheur::alns::AlnsProblem) implementation
//! - [`destroy`] — Destroy operators (random, worst, Shaw, route, strings)
//! - [`repair`] — Repair operators (greedy insertion, regret insertion, insertion with blinks)
//! - [`fewer_routes`] — A phase before the search that empties routes
//! - [`Destroy`] / [`Repair`] — every operator as one type, so a run adapts among them

pub mod destroy;
mod fewer_routes;
mod improve;
mod portfolio;
mod problem;
pub mod repair;
#[cfg(test)]
mod soft_tests;
mod solution_repr;

pub use fewer_routes::fewer_routes;
pub use portfolio::{Destroy, Repair};
pub use problem::RoutingAlnsProblem;
pub use solution_repr::RoutingSolution;
