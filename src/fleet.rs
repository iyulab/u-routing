//! Planning within a fixed fleet.
//!
//! The constructive and metaheuristic methods open as many routes as the
//! demand needs. When the fleet is fixed at `K` vehicles, [`limit_routes`]
//! brings such a plan down to at most `K` routes: it empties the routes whose
//! removal loses the least demand, moves their customers into the routes that
//! remain wherever capacity and time windows allow, and reports the customers
//! no remaining route can take. A pickup-delivery pair is emptied and reinserted as one unit --
//! the pickup before its delivery in a route that keeps both -- or goes unserved whole.
//!
//! # Algorithm
//!
//! Route elimination with cheapest feasible reinsertion, the route-reduction
//! step of route-minimisation heuristics (Bräysy & Gendreau 2005, §3; Nagata
//! & Bräysy 2009). Removing the route with the smallest load first keeps the
//! most demand served when not every customer fits.
//!
//! # References
//!
//! - Bräysy, O. & Gendreau, M. (2005). "Vehicle Routing Problem with Time
//!   Windows, Part I: Route Construction and Local Search Algorithms",
//!   *Transportation Science* 39(1), 104-118.
//! - Nagata, Y. & Bräysy, O. (2009). "A powerful route minimization heuristic
//!   for the vehicle routing problem with time windows", *Operations Research
//!   Letters* 37(5), 333-338.

use crate::distance::DistanceMatrix;
use crate::evaluation::{
    effective_cost, has_pairs, has_soft_windows, has_time_windows, in_pair, load_change,
    route_checks_needed, route_feasible, route_peak_load, RouteLimits, Run,
};
use crate::models::{Customer, SkillSet, Vehicle};

/// Whether inserting `customer_id` at `pos` of `route` keeps every customer
/// of the route on time. Always true when `windowed` is false.
pub(crate) fn insertion_on_time(
    route: &[usize],
    pos: usize,
    customer_id: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    limits: &RouteLimits,
    constrained: bool,
) -> bool {
    if !constrained {
        return true;
    }
    let mut candidate = Vec::with_capacity(route.len() + 1);
    candidate.extend_from_slice(&route[..pos]);
    candidate.push(customer_id);
    candidate.extend_from_slice(&route[pos..]);
    route_feasible(&candidate, 0, distances, customers, limits)
}

/// What inserting `customer_id` at `pos` of `route` adds to the route's priced distance (distance
/// plus the cost of lateness at soft windows), where `route_value` is that of `route` as it stands;
/// `None` when the route would no longer be allowed. For a problem with a soft window, where
/// the change in distance of the edges alone says nothing of the lateness a detour causes.
pub(crate) fn soft_insertion_cost(
    route: &[usize],
    route_value: f64,
    pos: usize,
    customer_id: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    limits: &RouteLimits,
) -> Option<f64> {
    let mut candidate = Vec::with_capacity(route.len() + 1);
    candidate.extend_from_slice(&route[..pos]);
    candidate.push(customer_id);
    candidate.extend_from_slice(&route[pos..]);
    let with = effective_cost(&candidate, 0, distances, customers, limits);
    with.is_finite().then_some(with - route_value)
}

/// The cheapest position for `customer_id` across `routes`, as
/// `(route_index, position, cost_increase)`, among positions that keep the
/// route within `capacity_of(route_index)` and every customer on time.
/// `None` when no route can take the customer.
///
/// # Complexity
/// O(R·n) positions, each checked in O(n) when customers carry windows.
pub fn cheapest_insertion(
    routes: &[Vec<usize>],
    capacity_of: impl Fn(usize) -> i32,
    limits_of: impl Fn(usize) -> RouteLimits,
    customer_id: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
) -> Option<(usize, usize, f64)> {
    // What the instance says does not change from route to route: read it once, not per route.
    let soft = has_soft_windows(customers);
    let windowed = has_time_windows(customers) || has_pairs(customers);
    let asked = customers
        .iter()
        .fold(SkillSet::NONE, |all, c| all.union(c.skills()));
    let mut best: Option<(usize, usize, f64)> = None;
    for (ri, route) in routes.iter().enumerate() {
        let limits = limits_of(ri);
        let bound = best.map_or(f64::INFINITY, |b| b.2);
        if let Some((pos, cost)) = cheapest_in_route(
            route,
            capacity_of(ri),
            &limits,
            InstanceKind {
                soft,
                constrained: windowed
                    || !limits.is_unlimited()
                    || limits.skills.is_some_and(|has| !has.covers(asked)),
            },
            customer_id,
            distances,
            customers,
            bound,
        ) {
            best = Some((ri, pos, cost));
        }
    }
    best
}

/// What an instance's customers and a route's limits say about how an insertion is judged:
/// each is a scan of every customer, so a search that makes many insertions reads them once.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InstanceKind {
    /// Some window is soft: an insertion costs its change in distance plus lateness, evaluated
    /// whole.
    pub(crate) soft: bool,
    /// A window or a limit applies: an insertion has to be checked against the whole route.
    pub(crate) constrained: bool,
}

impl InstanceKind {
    /// Reads `customers` and `limits`.
    pub(crate) fn of(customers: &[Customer], limits: &RouteLimits) -> Self {
        Self {
            soft: has_soft_windows(customers),
            constrained: route_checks_needed(customers, limits),
        }
    }
}

/// The cheapest position for `customer_id` in `route` alone, as `(position, cost_increase)`,
/// strictly below `bound` (the cheapest found so far in other routes, or infinity): the least
/// cost, the earliest position among equals. `None` when the route cannot take the customer
/// within `capacity` and `limits`, or no position beats `bound`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cheapest_in_route(
    route: &[usize],
    capacity: i32,
    limits: &RouteLimits,
    kind: InstanceKind,
    customer_id: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    bound: f64,
) -> Option<(usize, f64)> {
    let load: i32 = route.iter().map(|&c| customers[c].demand()).sum();
    if load + customers[customer_id].demand() > capacity {
        return None;
    }
    cheapest_position(
        route,
        limits,
        kind,
        customer_id,
        distances,
        customers,
        bound,
        || false,
    )
}

/// [`cheapest_in_route`] for a route known to have room for the customer. A position for which
/// `skip` answers `true` is not looked at.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cheapest_position(
    route: &[usize],
    limits: &RouteLimits,
    kind: InstanceKind,
    customer_id: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    bound: f64,
    mut skip: impl FnMut() -> bool,
) -> Option<(usize, f64)> {
    let depot = 0;
    let mut best_cost = bound;
    let mut best_pos = None;
    if kind.soft {
        // The change in the route's distance plus lateness cost, evaluated whole.
        let value = effective_cost(route, depot, distances, customers, limits);
        if !value.is_finite() {
            return None;
        }
        let whole = limits.rest.is_some()
            || in_pair(&customers[customer_id])
            || route.iter().any(|&c| in_pair(&customers[c]));
        if !whole {
            return cheapest_soft_position(
                route,
                value,
                limits,
                customer_id,
                distances,
                customers,
                bound,
                skip,
            );
        }
        for pos in 0..=route.len() {
            if skip() {
                continue;
            }
            let cost =
                soft_insertion_cost(route, value, pos, customer_id, distances, customers, limits);
            if let Some(cost) = cost {
                if cost < best_cost {
                    best_cost = cost;
                    best_pos = Some(pos);
                }
            }
        }
        return best_pos.map(|pos| (pos, best_cost));
    }
    for pos in 0..=route.len() {
        if skip() {
            continue;
        }
        let prev = if pos == 0 { depot } else { route[pos - 1] };
        let next = if pos == route.len() {
            depot
        } else {
            route[pos]
        };
        let cost = distances.get(prev, customer_id) + distances.get(customer_id, next)
            - distances.get(prev, next);
        if cost < best_cost
            && insertion_on_time(
                route,
                pos,
                customer_id,
                distances,
                customers,
                limits,
                kind.constrained,
            )
        {
            best_cost = cost;
            best_pos = Some(pos);
        }
    }
    best_pos.map(|pos| (pos, best_cost))
}

/// [`cheapest_position`] where lateness is priced, for a route of `value` without pairs or a break:
/// what stands before the position is driven once for all of them, and a position is left as soon
/// as the way so far costs what the cheapest one does. It answers what evaluating every position
/// whole answers, to the bit.
#[allow(clippy::too_many_arguments)]
fn cheapest_soft_position(
    route: &[usize],
    value: f64,
    limits: &RouteLimits,
    customer_id: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    bound: f64,
    mut skip: impl FnMut() -> bool,
) -> Option<(usize, f64)> {
    let depot = 0;
    let mut best = None;
    let mut best_cost = bound;
    let mut before = Run::from(depot);
    for pos in 0..=route.len() {
        if !skip() {
            let mut run = before;
            let arrives = run.visit(customer_id, distances, customers, limits)
                && route[pos..].iter().all(|&c| {
                    run.priced_distance() - value < best_cost
                        && run.visit(c, distances, customers, limits)
                });
            if arrives {
                if let Some(whole) = run.end(depot, distances, limits) {
                    let cost = whole.priced_distance() - value;
                    if cost < best_cost {
                        best_cost = cost;
                        best = Some((pos, cost));
                    }
                }
            }
        }
        if let Some(&next) = route.get(pos) {
            if !before.visit(next, distances, customers, limits) {
                return None;
            }
        }
    }
    best
}

/// The cheapest placement of the pickup-delivery pair (`pickup`, `delivery`) across `routes`, as
/// `(route_index, pickup_position, delivery_position, cost_increase)`: the cheapest of
/// [`cheapest_pair_in_route`], the first route among equals. `None` when no route can take the
/// pair.
///
/// # Complexity
/// O(R·L²) placements, as [`cheapest_pair_in_route`].
pub(crate) fn cheapest_pair_insertion(
    routes: &[Vec<usize>],
    capacity_of: impl Fn(usize) -> i32,
    limits_of: impl Fn(usize) -> RouteLimits,
    pickup: usize,
    delivery: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
) -> Option<(usize, usize, usize, f64)> {
    let soft = has_soft_windows(customers);
    let mut best: Option<(usize, usize, usize, f64)> = None;
    for (ri, route) in routes.iter().enumerate() {
        let found = cheapest_pair_in_route(
            route,
            0,
            capacity_of(ri),
            &limits_of(ri),
            soft,
            pickup,
            delivery,
            distances,
            customers,
            best.map_or(f64::INFINITY, |b| b.3),
            || false,
        );
        if let Some((i, j, cost)) = found {
            best = Some((ri, i, j, cost));
        }
    }
    best
}

/// The cheapest placement of the pickup-delivery pair in `route` alone, as
/// `(pickup_position, delivery_position, cost_increase)`, strictly below `bound`: the pickup is
/// inserted first and the delivery after it (positions in the route as it stands,
/// `pickup_position <= delivery_position`), so that the route stays within `capacity` along the
/// way and keeps every window, limit and pair in order. The increase is that of the route's
/// priced distance; the first position among equals. `None` when the route cannot take the pair,
/// or no placement beats `bound`. A pickup position for which `skip` answers `true` is not looked at.
///
/// # Complexity
/// O(L²) placements of a route of `L` stops. A delivery position that follows an overload or a
/// missed window is not looked at, and without soft windows the placement is priced in O(1) from
/// the edges it changes; only one cheaper than the best so far is checked against the whole route,
/// in O(L).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cheapest_pair_in_route(
    route: &[usize],
    depot: usize,
    capacity: i32,
    limits: &RouteLimits,
    soft: bool,
    pickup: usize,
    delivery: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    bound: f64,
    mut skip: impl FnMut() -> bool,
) -> Option<(usize, usize, f64)> {
    let value = effective_cost(route, depot, distances, customers, limits);
    if !value.is_finite() || route_peak_load(route, customers) > capacity {
        return None;
    }
    let carried = customers[pickup].demand();
    let stop = |k: usize| route.get(k).copied().unwrap_or(depot);
    let detour = |a: usize, c: usize, b: usize| {
        distances.get(a, c) + distances.get(c, b) - distances.get(a, b)
    };
    // When the vehicle leaves `to`, coming from `from` which it left at `time`; `None` when it
    // gets there after a hard window closes. A break only makes it later.
    let leave = |time: f64, from: usize, to: usize| {
        let arrival = time + distances.travel_time(from, to);
        let customer = &customers[to];
        let wait = match customer.time_window() {
            Some(tw) if tw.is_violated(arrival) && customer.lateness_penalty().is_none() => {
                return None;
            }
            Some(tw) => tw.waiting_time(arrival),
            None => 0.0,
        };
        Some(arrival + wait + customer.service_duration())
    };

    let mut best_cost = bound;
    let mut best = None;
    let mut candidate = Vec::with_capacity(route.len() + 2);
    // The load and the clock on leaving the stop before position `i`.
    let (mut load, mut time, mut prev) = (0, 0.0, depot);
    for i in 0..=route.len() {
        if i > 0 {
            load += load_change(customers, route[i - 1]);
            time = leave(time, prev, route[i - 1])?;
            prev = route[i - 1];
        }
        if skip() {
            continue;
        }
        let Some(mut with_pair) = leave(time, prev, pickup) else {
            continue;
        };
        let mut aboard = load + carried;
        if aboard > capacity {
            continue;
        }
        let pickup_detour = detour(prev, pickup, stop(i));
        for j in i..=route.len() {
            // The stop before position `j`, with the pair's load aboard.
            let before = if j == i { pickup } else { route[j - 1] };
            if j > i {
                aboard += load_change(customers, before);
                let from = if j == i + 1 { pickup } else { route[j - 2] };
                match leave(with_pair, from, before) {
                    Some(t) if aboard <= capacity => with_pair = t,
                    _ => break,
                }
            }
            let priced = if j == i {
                distances.get(prev, pickup)
                    + distances.get(pickup, delivery)
                    + distances.get(delivery, stop(i))
                    - distances.get(prev, stop(i))
            } else {
                pickup_detour + detour(before, delivery, stop(j))
            };
            if !soft && priced >= best_cost {
                continue;
            }
            candidate.clear();
            candidate.extend_from_slice(&route[..i]);
            candidate.push(pickup);
            candidate.extend_from_slice(&route[i..j]);
            candidate.push(delivery);
            candidate.extend_from_slice(&route[j..]);
            // With a soft window the lateness a detour causes counts too: evaluated whole.
            let cost = if soft {
                effective_cost(&candidate, depot, distances, customers, limits) - value
            } else if route_feasible(&candidate, depot, distances, customers, limits) {
                priced
            } else {
                continue;
            };
            if cost < best_cost {
                best_cost = cost;
                best = Some((i, j));
            }
        }
    }
    best.map(|(i, j)| (i, j, best_cost))
}

/// What is left to place after a route is emptied: a customer on its own, or a pickup-delivery
/// pair, which moves as one.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Unit {
    One(usize),
    Pair { pickup: usize, delivery: usize },
}

impl Unit {
    /// The customers of the unit.
    pub(crate) fn customers(self) -> impl Iterator<Item = usize> {
        let (a, b) = match self {
            Unit::One(c) => (c, None),
            Unit::Pair { pickup, delivery } => (pickup, Some(delivery)),
        };
        std::iter::once(a).chain(b)
    }
}

/// The units of the customers of an emptied route: a pickup with its delivery when both are
/// there, every other customer alone.
pub(crate) fn units_of(pending: &[usize], customers: &[Customer]) -> Vec<Unit> {
    let has = |c: usize| pending.contains(&c);
    pending
        .iter()
        .filter_map(|&c| {
            let customer = &customers[c];
            match (customer.delivery_index(), customer.pickup_index()) {
                (Some(delivery), _) if has(delivery) => Some(Unit::Pair {
                    pickup: c,
                    delivery,
                }),
                // The delivery is placed with its pickup.
                (None, Some(pickup)) if has(pickup) => None,
                _ => Some(Unit::One(c)),
            }
        })
        .collect()
}

/// A plan brought within a route limit by [`limit_routes`].
#[derive(Debug, Clone, PartialEq)]
pub struct LimitedPlan {
    /// At most `max_routes` routes of customer indices (depot excluded).
    pub routes: Vec<Vec<usize>>,
    /// The vehicle of each route in `routes` -- its index in the fleet the
    /// plan was limited with -- in the same order.
    pub vehicles: Vec<usize>,
    /// Customers of eliminated routes that no remaining route could take,
    /// in ascending index order.
    pub unserved: Vec<usize>,
}

/// Where a unit goes: the route, the positions of the customer (or the pickup) and of the delivery,
/// and what it costs.
type Place = (usize, usize, usize, f64);

/// Brings `routes` down to at most `max_routes`.
///
/// While there are too many routes, the one with the smallest load (then the
/// fewest customers) is emptied and its customers are reinserted, cheapest
/// first, into the routes that remain -- never past a route's capacity and
/// never making a customer late. A customer that fits nowhere is `unserved`.
/// A plan already within the limit is returned unchanged.
///
/// `vehicles[i]` is the index in `fleet` of the vehicle that drives
/// `routes[i]`, so a fleet of mixed vehicles keeps each route's own capacity
/// and distance/duration limits.
///
/// # Panics
/// If `vehicles` and `routes` differ in length, or a vehicle index is outside
/// `fleet` (a caller bug).
///
/// # Examples
///
/// ```
/// use u_routing::models::Vehicle;
/// use u_routing::distance::DistanceMatrix;
/// use u_routing::fleet::limit_routes;
/// use u_routing::models::Customer;
///
/// // Three customers of demand 10 on three routes; two vehicles of 20.
/// let customers = vec![
///     Customer::depot(0.0, 0.0),
///     Customer::new(1, 1.0, 0.0, 10, 0.0),
///     Customer::new(2, 2.0, 0.0, 10, 0.0),
///     Customer::new(3, 0.0, 5.0, 10, 0.0),
/// ];
/// let dm = DistanceMatrix::from_customers(&customers);
/// let plan = limit_routes(vec![vec![1], vec![2], vec![3]], vec![0; 3], &[Vehicle::new(0, 20)], 2, &dm, &customers);
/// assert_eq!(plan.routes.len(), 2);
/// assert!(plan.unserved.is_empty()); // one route took a second customer
/// ```
pub fn limit_routes(
    routes: Vec<Vec<usize>>,
    vehicles: Vec<usize>,
    fleet: &[Vehicle],
    max_routes: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
) -> LimitedPlan {
    assert_eq!(
        routes.len(),
        vehicles.len(),
        "one vehicle per route is required"
    );
    assert!(
        vehicles.iter().all(|&v| v < fleet.len()),
        "every route's vehicle is in the fleet"
    );
    let mut routes = routes;
    let mut vehicles = vehicles;
    let mut unserved = Vec::new();

    while routes.len() > max_routes {
        let load = |r: &Vec<usize>| -> i32 { r.iter().map(|&c| customers[c].demand()).sum() };
        let victim = (0..routes.len())
            .min_by_key(|&i| (load(&routes[i]), routes[i].len()))
            .expect("more routes than the limit, so at least one");
        let pending = routes.remove(victim);
        vehicles.remove(victim);
        let mut units = units_of(&pending, customers);

        // The cheapest place of `unit` in any route, or in route `only`.
        let place = |routes: &[Vec<usize>], unit: Unit, only: Option<usize>| -> Option<Place> {
            let first = only.unwrap_or(0);
            let routes = only.map_or(routes, |ri| &routes[ri..=ri]);
            let capacity_of = |ri: usize| fleet[vehicles[first + ri]].capacity();
            let limits_of = |ri: usize| RouteLimits::of(&fleet[vehicles[first + ri]]);
            match unit {
                Unit::One(cid) => {
                    cheapest_insertion(routes, capacity_of, limits_of, cid, distances, customers)
                        .map(|(ri, pos, cost)| (first + ri, pos, pos, cost))
                }
                Unit::Pair { pickup, delivery } => cheapest_pair_insertion(
                    routes,
                    capacity_of,
                    limits_of,
                    pickup,
                    delivery,
                    distances,
                    customers,
                )
                .map(|(ri, i, j, cost)| (first + ri, i, j, cost)),
            }
        };
        let mut places: Vec<Option<Place>> =
            units.iter().map(|&u| place(&routes, u, None)).collect();

        // Cheapest insertion first -- a pair as one unit, the pickup before its delivery -- until
        // nothing pending fits anywhere.
        while let Some((ui, (ri, i, j, _))) = places
            .iter()
            .enumerate()
            .filter_map(|(ui, p)| p.map(|p| (ui, p)))
            .min_by(|a, b| a.1 .3.total_cmp(&b.1 .3))
        {
            places.remove(ui);
            match units.remove(ui) {
                Unit::One(cid) => routes[ri].insert(i, cid),
                Unit::Pair { pickup, delivery } => {
                    // The delivery first: `j` counts the route as it stands.
                    routes[ri].insert(j, delivery);
                    routes[ri].insert(i, pickup);
                }
            }
            // One route changed: a unit whose cheapest place was elsewhere is asked about that
            // route alone.
            for (held, &unit) in places.iter_mut().zip(&units) {
                match *held {
                    Some((best, ..)) if best == ri => *held = place(&routes, unit, None),
                    _ => {
                        let here = place(&routes, unit, Some(ri));
                        let ahead = here.is_some_and(|(_, _, _, cost)| {
                            held.is_none_or(|(best, _, _, least)| {
                                cost < least || (cost == least && ri < best)
                            })
                        });
                        if ahead {
                            *held = here;
                        }
                    }
                }
            }
        }
        unserved.extend(units.into_iter().flat_map(Unit::customers));
    }

    unserved.sort_unstable();
    LimitedPlan {
        routes,
        vehicles,
        unserved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pruned scan answers what evaluating every placement whole answers: hard and soft
    /// windows, a distance limit, a break, tight capacity, a single customer among the pairs.
    #[test]
    fn the_cheapest_pair_placement_is_the_best_of_every_placement() {
        use rand::RngExt;
        let mut rng = u_numflow::random::create_rng(11);
        let (mut placed, mut refused) = (0, 0);
        for round in 0..400 {
            let pairs = 5;
            let mut customers = vec![Customer::depot(50.0, 50.0)];
            for id in 1..=2 * pairs + 1 {
                let (x, y) = (
                    f64::from(rng.random_range(0..100u32)),
                    f64::from(rng.random_range(0..100u32)),
                );
                let demand = if id % 2 == 1 {
                    rng.random_range(1..6u32) as i32
                } else {
                    0
                };
                let mut c = Customer::new(id, x, y, demand, 2.0);
                if id <= 2 * pairs {
                    c = if id % 2 == 1 {
                        c.pickup_of(id + 1)
                    } else {
                        c.delivery_of(id - 1)
                    };
                }
                if round % 4 != 0 {
                    let open = f64::from(rng.random_range(0..150u32));
                    let width = f64::from(rng.random_range(100..500u32));
                    c = c.with_time_window(TimeWindow::new(open, open + width).expect("window"));
                    if round % 4 == 1 {
                        c = c.with_lateness_penalty(0.5).expect("penalty");
                    }
                }
                customers.push(c);
            }
            let dm = DistanceMatrix::from_customers(&customers);
            let limits = RouteLimits {
                max_distance: (round % 5 == 0).then_some(450.0),
                rest: (round % 7 == 0).then(|| crate::models::VehicleBreak::new(50.0, 400.0, 20.0)),
                ..RouteLimits::NONE
            };
            let capacity = 5 + round % 8;
            // Pairs whole in the route, some nested, the single customer (11) in the middle.
            let route: &[usize] = match round % 3 {
                0 => &[1, 2, 3, 11, 4, 5, 6],
                1 => &[1, 3, 2, 4, 11],
                _ => &[5, 1, 3, 4, 6, 2],
            };
            let (pickup, delivery) = (7, 8);
            let value = effective_cost(route, 0, &dm, &customers, &limits);
            let mut best: Option<(usize, usize, f64)> = None;
            if value.is_finite() && route_peak_load(route, &customers) <= capacity {
                for i in 0..=route.len() {
                    for j in i..=route.len() {
                        let mut c = route.to_vec();
                        c.insert(j, delivery);
                        c.insert(i, pickup);
                        if route_peak_load(&c, &customers) > capacity {
                            continue;
                        }
                        let cost = effective_cost(&c, 0, &dm, &customers, &limits) - value;
                        if cost.is_finite() && best.is_none_or(|b| cost < b.2 - 1e-9) {
                            best = Some((i, j, cost));
                        }
                    }
                }
            }
            let soft = has_soft_windows(&customers);
            let found = cheapest_pair_in_route(
                route,
                0,
                capacity,
                &limits,
                soft,
                pickup,
                delivery,
                &dm,
                &customers,
                f64::INFINITY,
                || false,
            );
            assert_eq!(found.is_some(), best.is_some(), "round {round}");
            if let (Some(f), Some(b)) = (found, best) {
                assert!((f.2 - b.2).abs() < 1e-8, "round {round}: {f:?} {b:?}");
                placed += 1;
            } else {
                refused += 1;
            }
        }
        assert!(
            placed > 50 && refused > 50,
            "{placed} placed, {refused} refused"
        );
    }
    use crate::models::TimeWindow;

    /// The #301 report: six customers of demand 10 on a ring, vehicles of 20.
    /// Driving the beginning of a route once for all positions finds the position, and the cost to
    /// the bit, that evaluating every position whole finds.
    #[test]
    fn the_cheapest_soft_position_is_that_of_every_position_evaluated_whole() {
        let mut state = 7u64;
        let mut next = move |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let mut found = 0;
        for case in 0..400 {
            let n = 2 + next(8) as usize;
            let customers: Vec<Customer> = std::iter::once(Customer::depot(5.0, 5.0))
                .chain((1..=n).map(|i| {
                    let (x, y) = (next(100) as f64 / 10.0, next(100) as f64 / 10.0);
                    let c = Customer::new(i, x, y, 1, next(3) as f64);
                    let c = c.with_skills(SkillSet::from_bits(u128::from(next(9) == 0)));
                    let open = next(40) as f64;
                    let window = TimeWindow::new(open, open + next(20) as f64).expect("a window");
                    match next(4) {
                        0 => c,
                        1 => c.with_time_window(window),
                        _ => c
                            .with_time_window(window)
                            .with_lateness_penalty(0.5 + next(3) as f64)
                            .expect("a penalty"),
                    }
                }))
                .collect();
            let dm = DistanceMatrix::from_customers(&customers);
            let limits = RouteLimits {
                max_duration: (next(3) == 0).then_some(60.0),
                skills: (next(2) == 0).then_some(SkillSet::NONE),
                ..RouteLimits::NONE
            };
            let route: Vec<usize> = (1..n).collect();
            let value = effective_cost(&route, 0, &dm, &customers, &limits);
            let bound = [f64::INFINITY, 6.0][case % 2];
            let mut whole: Option<(usize, f64)> = None;
            for pos in 0..=route.len() {
                let cost = soft_insertion_cost(&route, value, pos, n, &dm, &customers, &limits);
                if let Some(cost) = cost.filter(|&c| c < whole.map_or(bound, |w| w.1)) {
                    whole = Some((pos, cost));
                }
            }
            let whole = whole.filter(|_| value.is_finite());
            let kind = InstanceKind {
                soft: true,
                constrained: true,
            };
            let got = cheapest_position(&route, &limits, kind, n, &dm, &customers, bound, || false);
            assert_eq!(got, whole, "case {case}");
            found += usize::from(got.is_some());
        }
        assert!(found > 50, "{found} routes take the customer");
    }

    fn six_on_a_ring() -> (Vec<Customer>, DistanceMatrix) {
        let mut customers = vec![Customer::depot(0.0, 0.0)];
        for i in 1..=6 {
            let a = 2.0 * std::f64::consts::PI * i as f64 / 6.0;
            customers.push(Customer::new(i, 10.0 * a.cos(), 10.0 * a.sin(), 10, 0.0));
        }
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    #[test]
    fn a_plan_within_the_limit_is_unchanged() {
        let (customers, dm) = six_on_a_ring();
        let routes = vec![vec![1, 2], vec![3, 4], vec![5, 6]];
        let plan = limit_routes(
            routes.clone(),
            vec![0; 3],
            &[Vehicle::new(0, 20)],
            3,
            &dm,
            &customers,
        );
        assert_eq!(plan.routes, routes);
        assert!(plan.unserved.is_empty());
    }

    #[test]
    fn a_full_fleet_leaves_one_routes_customers_unserved() {
        let (customers, dm) = six_on_a_ring();
        let plan = limit_routes(
            vec![vec![1, 2], vec![3, 4], vec![5, 6]],
            vec![0; 3],
            &[Vehicle::new(0, 20)],
            2,
            &dm,
            &customers,
        );
        assert_eq!(plan.routes.len(), 2);
        assert_eq!(plan.unserved.len(), 2, "{plan:?}");
        let served: usize = plan.routes.iter().map(Vec::len).sum();
        assert_eq!(served + plan.unserved.len(), 6);
    }

    #[test]
    fn spare_capacity_absorbs_an_eliminated_route() {
        let (customers, dm) = six_on_a_ring();
        let plan = limit_routes(
            vec![vec![1, 2], vec![3, 4], vec![5, 6]],
            vec![0; 3],
            &[Vehicle::new(0, 30)],
            2,
            &dm,
            &customers,
        );
        assert_eq!(plan.routes.len(), 2);
        assert!(plan.unserved.is_empty(), "{plan:?}");
        for r in &plan.routes {
            let load: i32 = r.iter().map(|&c| customers[c].demand()).sum();
            assert!(load <= 30);
        }
    }

    #[test]
    fn the_lightest_route_goes_first() {
        let (mut customers, _) = six_on_a_ring();
        customers[6] = Customer::new(6, customers[6].x(), customers[6].y(), 1, 0.0);
        let dm = DistanceMatrix::from_customers(&customers);
        // Route [6] carries 1 unit; it is the one emptied, and it fits elsewhere.
        let plan = limit_routes(
            vec![vec![1, 2], vec![3, 4], vec![5], vec![6]],
            vec![0; 4],
            &[Vehicle::new(0, 21)],
            3,
            &dm,
            &customers,
        );
        assert_eq!(plan.routes.len(), 3);
        assert!(plan.unserved.is_empty(), "{plan:?}");
    }

    /// Three pairs (pickup, delivery) on three rays from the depot; every delivery has to be
    /// reached by `latest`, which only the first pair of a route can do.
    fn three_pairs(latest: f64) -> (Vec<Customer>, DistanceMatrix) {
        let window = TimeWindow::new(0.0, latest).expect("window");
        let mut customers = vec![Customer::depot(0.0, 0.0)];
        for (k, (dx, dy)) in [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
            .into_iter()
            .enumerate()
        {
            let (pickup, delivery) = (1 + 2 * k, 2 + 2 * k);
            customers.push(Customer::new(pickup, dx, dy, 5, 0.0).pickup_of(delivery));
            customers.push(
                Customer::new(delivery, 2.0 * dx, 2.0 * dy, 0, 0.0)
                    .delivery_of(pickup)
                    .with_time_window(window),
            );
        }
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    #[test]
    fn a_pair_of_an_emptied_route_moves_whole_and_in_order() {
        let (customers, dm) = three_pairs(1e9);
        let plan = limit_routes(
            vec![vec![1, 2], vec![3, 4], vec![5, 6]],
            vec![0; 3],
            &[Vehicle::new(0, 10)],
            2,
            &dm,
            &customers,
        );
        assert_eq!(plan.routes.len(), 2);
        assert!(plan.unserved.is_empty(), "{plan:?}");
        for r in &plan.routes {
            assert!(
                route_feasible(r, 0, &dm, &customers, &RouteLimits::NONE),
                "{r:?}"
            );
            assert_eq!(r.len() % 2, 0, "a pair is never split: {r:?}");
        }
        let served: usize = plan.routes.iter().map(Vec::len).sum();
        assert_eq!(served, 6);
    }

    #[test]
    fn a_pair_that_fits_nowhere_is_unserved_whole() {
        // Each delivery has to be reached by t = 2.5: only as the first pair of a route.
        let (customers, dm) = three_pairs(2.5);
        let plan = limit_routes(
            vec![vec![1, 2], vec![3, 4], vec![5, 6]],
            vec![0; 3],
            &[Vehicle::new(0, 10)],
            2,
            &dm,
            &customers,
        );
        assert_eq!(plan.routes.len(), 2);
        assert_eq!(plan.unserved.len(), 2, "{plan:?}");
        let (a, b) = (plan.unserved[0], plan.unserved[1]);
        assert_eq!(
            customers[a]
                .delivery_index()
                .or(customers[a].pickup_index()),
            Some(b),
            "the two unserved are one pair: {plan:?}"
        );
        for r in &plan.routes {
            assert!(
                route_feasible(r, 0, &dm, &customers, &RouteLimits::NONE),
                "{r:?}"
            );
        }
    }

    #[test]
    fn the_capacity_of_a_route_bounds_the_load_along_it() {
        // Capacity 5: a pair can only be added after another, never nested.
        let (customers, dm) = three_pairs(1e9);
        let plan = limit_routes(
            vec![vec![1, 2], vec![3, 4], vec![5, 6]],
            vec![0; 3],
            &[Vehicle::new(0, 5)],
            2,
            &dm,
            &customers,
        );
        assert!(plan.unserved.is_empty(), "{plan:?}");
        for r in &plan.routes {
            assert!(route_peak_load(r, &customers) <= 5, "{r:?}");
        }
    }

    #[test]
    fn a_pair_is_not_nested_in_another_when_the_vehicle_cannot_carry_both() {
        // Nested, the second pair adds the least distance (0 -> 1 -> 1.5 -> 2.5 -> 3 -> 0), but
        // it would carry 10 on a vehicle of 5: the pairs have to follow one another.
        let customers = vec![
            Customer::depot(0.0, 0.0),
            Customer::new(1, 1.0, 0.0, 5, 0.0).pickup_of(2),
            Customer::new(2, 3.0, 0.0, 0, 0.0).delivery_of(1),
            Customer::new(3, 1.5, 0.0, 5, 0.0).pickup_of(4),
            Customer::new(4, 2.5, 0.0, 0, 0.0).delivery_of(3),
        ];
        let dm = DistanceMatrix::from_customers(&customers);
        let plan = limit_routes(
            vec![vec![1, 2], vec![3, 4]],
            vec![0; 2],
            &[Vehicle::new(0, 5)],
            1,
            &dm,
            &customers,
        );
        assert!(plan.unserved.is_empty(), "{plan:?}");
        assert_eq!(plan.routes.len(), 1);
        assert_eq!(plan.routes[0].len(), 4);
        assert!(
            route_peak_load(&plan.routes[0], &customers) <= 5,
            "{plan:?}"
        );
    }

    #[test]
    fn reinsertion_never_makes_a_customer_late() {
        let (mut customers, _) = six_on_a_ring();
        // Customer 1 must be reached by t = 11 -- only first on its route.
        let c1 = &customers[1];
        customers[1] = Customer::new(1, c1.x(), c1.y(), 10, 0.0)
            .with_time_window(TimeWindow::new(0.0, 11.0).expect("window"));
        let dm = DistanceMatrix::from_customers(&customers);
        let plan = limit_routes(
            vec![vec![1], vec![2, 3], vec![4, 5, 6]],
            vec![0; 3],
            &[Vehicle::new(0, 40)],
            2,
            &dm,
            &customers,
        );
        for r in &plan.routes {
            assert!(
                route_feasible(r, 0, &dm, &customers, &RouteLimits::NONE),
                "{r:?}"
            );
        }
        let served: usize = plan.routes.iter().map(Vec::len).sum();
        assert_eq!(served + plan.unserved.len(), 6);
    }
}
