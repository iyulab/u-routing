//! ALNS (Adaptive Large Neighborhood Search) components for vehicle routing.
//!
//! - [`RoutingSolution`] — Lightweight solution representation for ALNS
//! - [`RoutingAlnsProblem`] — [`AlnsProblem`](u_metaheur::alns::AlnsProblem) implementation
//! - [`destroy`] — Destroy operators (random, worst, Shaw, route, strings)
//! - [`repair`] — Repair operators (greedy insertion, regret insertion, insertion with blinks)
//! - [`fewer_routes`] — A phase before the search that empties routes
//! - [`mixed_fleet`] — The search where every route has a kind of vehicle of its own
//! - [`linked_fleet`] — The search where routes wait for each other
//! - [`Destroy`] / [`Repair`] — every operator as one type, so a run adapts among them

pub mod destroy;
mod fewer_routes;
mod improve;
mod linked;
mod mixed;
mod portfolio;
mod problem;
pub mod repair;
#[cfg(test)]
mod soft_tests;
mod solution_repr;

pub use fewer_routes::fewer_routes;
pub use linked::linked_fleet;
pub use mixed::{mixed_fleet, MixedFleetPlan};
pub use portfolio::{Destroy, Repair};
pub use problem::RoutingAlnsProblem;
pub use solution_repr::RoutingSolution;
