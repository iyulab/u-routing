//! Pair relocation: lift a pickup-delivery pair out of its route and put it back where the plan
//! costs least.
//!
//! The single-customer moves cannot move a pair at all (each half alone is not a route), so a
//! plan with pairs would otherwise stay as the construction made it. This move takes both
//! stops of a pair, tries every pair of positions in every route (the pickup first), and keeps
//! the cheapest placement that keeps the routes feasible: windows, limits, the pair's order and
//! the vehicle's capacity along the way.
//!
//! # Complexity
//!
//! O(P · R · L²) placements per pass for P pairs and R routes of at most L stops; only one that
//! would be the best so far is checked against its whole route, in O(L).

use super::gain_floor;
use crate::distance::DistanceMatrix;
use crate::evaluation::{effective_cost, has_soft_windows, RouteEvaluator, RouteLimits};
use crate::fleet::cheapest_pair_in_route;
use crate::models::{Customer, Solution, Vehicle};

/// The most passes over the pairs: each pass takes every pair that has an improving placement.
const MAX_PASSES: usize = 50;

/// Moves each pickup-delivery pair of `solution` to its cheapest placement, until no pair has an
/// improving one: the pair leaves its route and both stops are inserted -- the pickup first -- at
/// the positions of any route (its own included) that keep the route within the vehicle's
/// capacity, windows and limits. The cost compared is the routes' priced distance (distance plus
/// the cost of lateness at a soft window). The plan is returned as it is when it has no pairs.
///
/// # Examples
///
/// ```
/// use u_routing::constructive::nearest_neighbor;
/// use u_routing::distance::DistanceMatrix;
/// use u_routing::local_search::pair_relocate_improve;
/// use u_routing::models::{Customer, Vehicle};
///
/// let customers = vec![
///     Customer::depot(0.0, 0.0),
///     Customer::new(1, 1.0, 0.0, 5, 0.0).pickup_of(2),
///     Customer::new(2, 2.0, 0.0, 0, 0.0).delivery_of(1),
///     Customer::new(3, 1.0, 1.0, 5, 0.0).pickup_of(4),
///     Customer::new(4, 2.0, 1.0, 0, 0.0).delivery_of(3),
/// ];
/// let dm = DistanceMatrix::from_customers(&customers);
/// let vehicles = vec![Vehicle::new(0, 5), Vehicle::new(1, 5)];
///
/// let before = nearest_neighbor(&customers, &dm, &vehicles);
/// let after = u_routing::local_search::pair_relocate_improve(&before, &customers, &dm, &vehicles[0]);
/// assert!(after.total_distance() <= before.total_distance() + 1e-10);
/// ```
pub fn pair_relocate_improve(
    solution: &Solution,
    customers: &[Customer],
    distances: &DistanceMatrix,
    vehicle: &Vehicle,
) -> Solution {
    let pickups: Vec<usize> = (0..customers.len())
        .filter(|&c| customers[c].delivery_index().is_some())
        .collect();
    if pickups.is_empty() {
        return solution.clone();
    }

    let depot = vehicle.depot_id();
    let limits = RouteLimits::of(vehicle);
    let floor = gain_floor(distances);
    let soft = has_soft_windows(customers);
    let cost = |route: &[usize]| effective_cost(route, depot, distances, customers, &limits);
    let mut routes: Vec<Vec<usize>> = solution.routes().iter().map(|r| r.customer_ids()).collect();
    let mut costs: Vec<f64> = routes.iter().map(|r| cost(r)).collect();

    for _ in 0..MAX_PASSES {
        let mut improved = false;
        for &pickup in &pickups {
            let delivery = customers[pickup]
                .delivery_index()
                .expect("a pickup has a delivery");
            let Some(from) = routes.iter().position(|r| r.contains(&pickup)) else {
                continue;
            };
            if !routes[from].contains(&delivery) {
                continue;
            }
            let without: Vec<usize> = routes[from]
                .iter()
                .copied()
                .filter(|&c| c != pickup && c != delivery)
                .collect();
            let without_cost = cost(&without);

            // The best placement over every route, the pair's own included: what taking the pair
            // out saves, less what putting it back costs.
            let saved = costs[from] - without_cost;
            let mut best: Option<(usize, usize, usize)> = None;
            let mut best_cost = saved - floor;
            for (to, route) in routes.iter().enumerate() {
                let found = cheapest_pair_in_route(
                    if to == from { &without } else { route },
                    depot,
                    vehicle.capacity(),
                    &limits,
                    soft,
                    pickup,
                    delivery,
                    distances,
                    customers,
                    best_cost,
                    || false,
                );
                if let Some((i, j, placed)) = found {
                    best = Some((to, i, j));
                    best_cost = placed;
                }
            }

            if let Some((to, i, j)) = best {
                routes[from] = without;
                // The delivery first: `j` counts the route as it stands.
                routes[to].insert(j, delivery);
                routes[to].insert(i, pickup);
                costs[from] = cost(&routes[from]);
                costs[to] = cost(&routes[to]);
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    let evaluator = RouteEvaluator::new(customers, distances, vehicle);
    let mut rebuilt = Solution::new();
    for route in routes.iter().filter(|r| !r.is_empty()) {
        rebuilt.add_route(evaluator.build_route(route).0);
    }
    for &u in solution.unassigned() {
        rebuilt.add_unassigned(u);
    }
    rebuilt.price(|_| vehicle);
    rebuilt
}
