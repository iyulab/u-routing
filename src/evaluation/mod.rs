//! Route feasibility checking and cost evaluation.

mod check;
mod evaluator;
pub(crate) mod links;
mod schedule;

pub use check::{check_solution, Fleet};
pub use evaluator::RouteEvaluator;
pub(crate) use schedule::BreakClock;

use crate::distance::DistanceMatrix;
use crate::models::{Customer, SkillSet, Vehicle, VehicleBreak};

/// Whether any customer carries a time window.
pub fn has_time_windows(customers: &[Customer]) -> bool {
    customers.iter().any(|c| c.time_window().is_some())
}

/// Whether any customer belongs to a pickup-delivery pair
/// ([`Customer::pickup_of`], [`Customer::delivery_of`]) -- the case where the order of a route
/// matters beyond its times and where a route's load is not the sum of its demands.
pub fn has_pairs(customers: &[Customer]) -> bool {
    customers
        .iter()
        .any(|c| c.delivery_index().is_some() || c.pickup_index().is_some())
}

/// Whether any customer's start is tied to another's ([`Customer::with_link`]) -- the case where
/// the clock of a route depends on the other routes of the plan.
pub fn has_links(customers: &[Customer]) -> bool {
    customers.iter().any(|c| !c.links().is_empty())
}

/// Appends to `route` the deliveries of the pickups on it that it does not deliver yet, in the order
/// of their pickups: the shortest way to make a route that ends with open pickups whole.
pub(crate) fn close_pairs(route: &mut Vec<usize>, customers: &[Customer]) {
    let open: Vec<usize> = route
        .iter()
        .filter_map(|&id| customers[id].delivery_index())
        .filter(|delivery| !route.contains(delivery))
        .collect();
    route.extend(open);
}

/// Whether `route` followed by `next` can still end as a whole route: the deliveries it then owes
/// ([`close_pairs`]) added, the route keeps its windows, limits and pairs. A constructive search
/// that adds one stop at a time asks this of every candidate, so that it never strands a pickup.
/// `route` is left as it was.
pub(crate) fn closes_feasibly(
    route: &mut Vec<usize>,
    next: usize,
    depot: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    limits: &RouteLimits,
) -> bool {
    let kept = route.len();
    route.push(next);
    close_pairs(route, customers);
    let fits = route_feasible(route, depot, distances, customers, limits);
    route.truncate(kept);
    fits
}

/// How much a stop at `id` changes the load: a customer adds its demand, a pickup adds the
/// demand it loads, and a delivery takes off what its pickup loaded.
pub(crate) fn load_change(customers: &[Customer], id: usize) -> i32 {
    let customer = &customers[id];
    match customer.pickup_index() {
        Some(pickup) => -customers[pickup].demand(),
        None => customer.demand(),
    }
}

/// The most a vehicle carries at any point of `route` (customer ids, depot to depot): what its
/// capacity has to cover. Without pickup-delivery pairs the load only grows, so this is the sum
/// of the demands; with them it rises at a pickup and falls at its delivery, and the peak is the
/// highest load after any stop.
pub fn route_peak_load(route: &[usize], customers: &[Customer]) -> i32 {
    let paired = route.iter().any(|&id| {
        customers[id].delivery_index().is_some() || customers[id].pickup_index().is_some()
    });
    if !paired {
        return route.iter().map(|&id| customers[id].demand()).sum();
    }
    let mut load = 0;
    let mut peak = 0;
    for &id in route {
        load += load_change(customers, id);
        peak = peak.max(load);
    }
    peak
}

/// Whether any customer has a time window whose end is soft
/// ([`Customer::with_lateness_penalty`]) -- the case where a route's lateness is a cost the
/// searches have to weigh, not a limit they check.
pub fn has_soft_windows(customers: &[Customer]) -> bool {
    customers
        .iter()
        .any(|c| c.time_window().is_some() && c.lateness_penalty().is_some())
}

/// The most the lateness of any complete solution can cost, in distance: 0 when no window is soft.
/// A customer is at most the latest window plus every other customer's travel and service late, at
/// the dearest penalty, and there are n of them. The penalty a search puts on an unserved
/// customer has to outrank this, or leaving a customer out would beat serving it late.
pub(crate) fn lateness_bound(customers: &[Customer], distances: &DistanceMatrix) -> f64 {
    if !has_soft_windows(customers) {
        return 0.0;
    }
    let n = customers.len();
    let slowest = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| distances.travel_time(i, j))
        .fold(0.0, f64::max);
    let service = customers
        .iter()
        .map(Customer::service_duration)
        .fold(0.0, f64::max);
    let ready = customers
        .iter()
        .filter_map(|c| c.time_window().map(|tw| tw.ready().max(tw.due())))
        .fold(0.0, f64::max);
    let penalty = customers
        .iter()
        .filter_map(Customer::lateness_penalty)
        .fold(0.0, f64::max);
    n as f64 * penalty * (ready + n as f64 * (slowest + service))
}

/// What a vehicle allows one route besides its capacity: how far it may
/// travel and how long it may take, depot to depot -- the limits
/// [`RouteEvaluator::build_route`] reports as violations. The capacity itself is carried for
/// one case only: a route with pickup-delivery pairs, whose load goes up and down along the
/// route, so that visiting the same stops in another order can overload it (see
/// [`RouteLimits::capacity`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RouteLimits {
    /// Longest total distance, including the return to the depot.
    pub max_distance: Option<f64>,
    /// Latest return to the depot, on the clock that starts at 0.
    pub max_duration: Option<f64>,
    /// The break the driver takes during the route ([`VehicleBreak`]).
    pub rest: Option<VehicleBreak>,
    /// The most the vehicle carries at any point. [`route_feasible`] and [`route_eval`] check it
    /// against the peak load of a route that has pickup-delivery pairs and against nothing else:
    /// the load of any other route is the sum of its demands, which does not depend on the order,
    /// and the searches that add a customer to a route check that sum themselves. `None`: not
    /// checked.
    pub capacity: Option<i32>,
    /// The skills of the vehicle: a route through a customer that asks for one not among them is
    /// not allowed. `None`: not checked.
    pub skills: Option<SkillSet>,
}

impl RouteLimits {
    /// No limit: every route is allowed whatever its length.
    pub const NONE: RouteLimits = RouteLimits {
        max_distance: None,
        max_duration: None,
        rest: None,
        capacity: None,
        skills: None,
    };

    /// The limits `vehicle` sets.
    pub fn of(vehicle: &Vehicle) -> Self {
        RouteLimits {
            max_distance: vehicle.max_distance(),
            max_duration: vehicle.max_duration(),
            rest: vehicle.rest(),
            capacity: Some(vehicle.capacity()),
            skills: Some(vehicle.skills()),
        }
    }

    /// A vehicle of `capacity` that sets these limits, for what plans with a vehicle. Limits that do
    /// not check the skills give a vehicle that has every one.
    pub(crate) fn vehicle(&self, capacity: i32) -> Vehicle {
        // Every field by name: a limit added later and left out here would silently plan with
        // another vehicle.
        let RouteLimits {
            max_distance,
            max_duration,
            rest,
            capacity: _,
            skills,
        } = *self;
        let mut vehicle = Vehicle::new(0, capacity)
            .with_skills(skills.unwrap_or_else(|| SkillSet::from_bits(u128::MAX)));
        if let Some(max) = max_distance {
            vehicle = vehicle.with_max_distance(max);
        }
        if let Some(max) = max_duration {
            vehicle = vehicle.with_max_duration(max);
        }
        if let Some(rest) = rest {
            vehicle = vehicle.with_break(rest);
        }
        vehicle
    }

    /// Whether the vehicle may visit `customer`, going by the skills it asks for.
    #[inline]
    pub fn may_visit(&self, customer: &Customer) -> bool {
        self.skills.is_none_or(|has| has.covers(customer.skills()))
    }

    /// Whether nothing is set: no limit, no break. (The capacity is not a limit in this sense: it
    /// is only checked for routes with pairs, and the skills only matter where a customer asks for
    /// one: [`route_checks_needed`] asks about both.)
    pub fn is_unlimited(&self) -> bool {
        self.max_distance.is_none() && self.max_duration.is_none() && self.rest.is_none()
    }

    /// Whether a route that travels `distance` in all and is back at the depot
    /// at `duration` keeps both limits.
    pub fn allow(&self, distance: f64, duration: f64) -> bool {
        self.max_distance.is_none_or(|max| distance <= max)
            && self.max_duration.is_none_or(|max| duration <= max)
    }
}

/// Whether a search has to ask [`route_feasible`] about its candidates at all:
/// only when a customer has a time window, the vehicle sets a limit, or a
/// customer belongs to a pickup-delivery pair or asks for a skill the vehicle
/// does not have. Without any of them, every sequence is feasible apart from
/// capacity.
pub fn route_checks_needed(customers: &[Customer], limits: &RouteLimits) -> bool {
    has_time_windows(customers)
        || !limits.is_unlimited()
        || has_pairs(customers)
        || !customers.iter().all(|c| limits.may_visit(c))
}

/// Whether the pairs a route touches are whole on it: every pickup on the route has its delivery
/// later on the route, and every delivery has its pickup earlier. A route without pairs is
/// ordered. O(n).
pub fn pairs_ordered(route: &[usize], customers: &[Customer]) -> bool {
    if route.len() > SCANNED_ROUTE {
        return long_pairs_ordered(route, customers);
    }
    route.iter().enumerate().all(|(index, &id)| {
        let customer = &customers[id];
        customer
            .delivery_index()
            .is_none_or(|delivery| route[index + 1..].contains(&delivery))
            && customer
                .pickup_index()
                .is_none_or(|pickup| route[..index].contains(&pickup))
    })
}

/// The longest route whose pairs are looked up by scanning it, without allocating: on a longer
/// one a scan per stop costs more than the set of the stops already made.
const SCANNED_ROUTE: usize = 64;

/// [`pairs_ordered`] in one pass: every delivery follows its pickup, and as many deliveries as
/// pickups were made, so none is missing.
fn long_pairs_ordered(route: &[usize], customers: &[Customer]) -> bool {
    let mut made: Vec<bool> = Vec::new();
    let mut open = 0usize;
    for &id in route {
        let customer = &customers[id];
        if customer.delivery_index().is_some() {
            made.resize(customers.len(), false);
            made[id] = true;
            open += 1;
        } else if let Some(pickup) = customer.pickup_index() {
            if !made.get(pickup).is_some_and(|&m| m) {
                return false;
            }
            open -= 1;
        }
    }
    open == 0
}

/// Whether `customer` is half of a pickup-delivery pair.
#[inline]
pub(crate) fn in_pair(customer: &Customer) -> bool {
    customer.delivery_index().is_some() || customer.pickup_index().is_some()
}

/// Whether a route with pickup-delivery pairs keeps within `limits.capacity` at every stop. A route
/// without pairs, or limits without a capacity, always does: see [`RouteLimits::capacity`].
fn pair_load_fits(route: &[usize], customers: &[Customer], limits: &RouteLimits) -> bool {
    let Some(capacity) = limits.capacity else {
        return true;
    };
    let (mut paired, mut load, mut peak) = (false, 0, 0);
    for &id in route {
        let customer = &customers[id];
        paired |= customer.delivery_index().is_some() || customer.pickup_index().is_some();
        load += load_change(customers, id);
        peak = peak.max(load);
    }
    !paired || peak <= capacity
}

/// Whether a route `depot → route[0] → … → depot` reaches every customer by
/// its due time -- or, at a customer whose window is soft
/// ([`Customer::with_lateness_penalty`]), reaches it at all -- and keeps
/// `limits`, with the same clock as
/// [`RouteEvaluator::build_route`]: departure at 0, travel times from
/// [`DistanceMatrix::travel_time`] (the distances unless it has times of its
/// own), waiting for a window that has not opened, and service before
/// moving on, and keeps every pickup-delivery pair whole and in order
/// ([`pairs_ordered`]) within the capacity at every stop ([`RouteLimits::capacity`]; the capacity of
/// a route without pairs is not checked here), and visits no customer that asks for a skill the
/// vehicle does not have ([`RouteLimits::skills`]). O(n), and allocation-free but
/// for a long route with pairs, so a search can ask it about every candidate
/// move.
pub fn route_feasible(
    route: &[usize],
    depot: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    limits: &RouteLimits,
) -> bool {
    if let Some(rest) = &limits.rest {
        return pairs_ordered(route, customers)
            && pair_load_fits(route, customers, limits)
            && route.iter().all(|&c| limits.may_visit(&customers[c]))
            && schedule::schedule(route, depot, distances, customers, rest)
                .is_some_and(|s| limits.allow(s.distance, s.duration));
    }
    let mut time = 0.0;
    let mut distance = 0.0;
    let mut prev = depot;
    let mut paired = false;
    for &cid in route {
        distance += distances.get(prev, cid);
        let arrival = time + distances.travel_time(prev, cid);
        let customer = &customers[cid];
        if !limits.may_visit(customer) {
            return false;
        }
        if !paired && in_pair(customer) {
            paired = true;
            if !pairs_ordered(route, customers) {
                return false;
            }
        }
        let start = match customer.time_window() {
            Some(tw) => {
                if tw.is_violated(arrival) && customer.lateness_penalty().is_none() {
                    return false;
                }
                arrival + tw.waiting_time(arrival)
            }
            None => arrival,
        };
        time = start + customer.service_duration();
        prev = cid;
    }
    (!paired || pair_load_fits(route, customers, limits))
        && limits.allow(
            distance + distances.get(prev, depot),
            time + distances.travel_time(prev, depot),
        )
}

/// What [`route_eval`] reports of a route that is allowed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RouteEval {
    /// Total distance, depot to depot.
    pub distance: f64,
    /// Return to the depot, on the clock that starts at 0.
    pub duration: f64,
    /// Time the vehicle is late, summed over the customers whose time window
    /// is soft ([`Customer::with_lateness_penalty`]); a late arrival at a hard
    /// window is not allowed at all.
    pub lateness: f64,
    /// That lateness times each customer's penalty, summed.
    pub lateness_cost: f64,
    /// Where the driver's break goes ([`VehicleBreak`]): the index in the route of the stop it comes
    /// before the service of, and when it starts. `None` without a break, or when the vehicle
    /// is back at the depot by the break's `earliest`.
    pub rest: Option<(usize, f64)>,
}

impl RouteEval {
    /// The distance the route is priced at: its distance plus the cost of its lateness (the
    /// penalty is in units of distance, so a late arrival is a detour not taken).
    pub fn priced_distance(&self) -> f64 {
        self.distance + self.lateness_cost
    }
}

/// What the searches minimise on one route: its [`priced distance`](RouteEval::priced_distance),
/// infinite if the route is not allowed ([`route_eval`] is `None`).
pub(crate) fn effective_cost(
    route: &[usize],
    depot: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    limits: &RouteLimits,
) -> f64 {
    route_eval(route, depot, distances, customers, limits)
        .map_or(f64::INFINITY, |e| e.priced_distance())
}

/// The distance, duration and lateness of a route `depot → route[0] → … →
/// depot`, or `None` if it is not allowed: a late arrival at a hard window, a customer the vehicle
/// has not the skills for, or a limit of `limits` broken. The clock and the allowed set are those of
/// [`route_feasible`] -- `route_eval(…).is_some()` is `route_feasible(…)` -- and
/// the totals are those of [`RouteEvaluator::build_route`]. Capacity is checked as in
/// [`route_feasible`]. O(n), allocating as it does.
pub fn route_eval(
    route: &[usize],
    depot: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    limits: &RouteLimits,
) -> Option<RouteEval> {
    if let Some(rest) = &limits.rest {
        if !pairs_ordered(route, customers)
            || !pair_load_fits(route, customers, limits)
            || !route.iter().all(|&c| limits.may_visit(&customers[c]))
        {
            return None;
        }
        let s = schedule::schedule(route, depot, distances, customers, rest)?;
        return limits.allow(s.distance, s.duration).then_some(RouteEval {
            distance: s.distance,
            duration: s.duration,
            lateness: s.lateness,
            lateness_cost: s.lateness_cost,
            rest: s.rest,
        });
    }
    let mut run = Run::from(depot);
    let mut paired = false;
    for &cid in route {
        if !paired && in_pair(&customers[cid]) {
            paired = true;
            if !pairs_ordered(route, customers) {
                return None;
            }
        }
        if !run.visit(cid, distances, customers, limits) {
            return None;
        }
    }
    if paired && !pair_load_fits(route, customers, limits) {
        return None;
    }
    run.end(depot, distances, limits)
}

/// A route driven so far: where the vehicle is, when its service there ends, and what the way cost.
/// [`route_eval`] drives a whole route with it; a search that tries many routes with the same
/// beginning drives the beginning once. Pairs and breaks are not its business.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Run {
    at: usize,
    time: f64,
    distance: f64,
    lateness: f64,
    lateness_cost: f64,
}

impl Run {
    /// Leaves `depot` at time 0.
    pub(crate) fn from(depot: usize) -> Self {
        Self {
            at: depot,
            time: 0.0,
            distance: 0.0,
            lateness: 0.0,
            lateness_cost: 0.0,
        }
    }

    /// Goes on to `cid` and serves it; `false` when it asks for a skill the vehicle has not, or is
    /// reached late at a hard window.
    #[inline(always)]
    pub(crate) fn visit(
        &mut self,
        cid: usize,
        distances: &DistanceMatrix,
        customers: &[Customer],
        limits: &RouteLimits,
    ) -> bool {
        let customer = &customers[cid];
        if !limits.may_visit(customer) {
            return false;
        }
        self.distance += distances.get(self.at, cid);
        let arrival = self.time + distances.travel_time(self.at, cid);
        let start = match customer.time_window() {
            Some(tw) => {
                if tw.is_violated(arrival) {
                    let Some(penalty) = customer.lateness_penalty() else {
                        return false;
                    };
                    let late = tw.lateness(arrival);
                    self.lateness += late;
                    self.lateness_cost += penalty * late;
                }
                arrival + tw.waiting_time(arrival)
            }
            None => arrival,
        };
        self.time = start + customer.service_duration();
        self.at = cid;
        true
    }

    /// The priced distance so far; no stop that follows lowers it.
    pub(crate) fn priced_distance(&self) -> f64 {
        self.distance + self.lateness_cost
    }

    /// Returns to `depot`; `None` when the route then breaks a limit.
    pub(crate) fn end(
        self,
        depot: usize,
        distances: &DistanceMatrix,
        limits: &RouteLimits,
    ) -> Option<RouteEval> {
        let distance = self.distance + distances.get(self.at, depot);
        let duration = self.time + distances.travel_time(self.at, depot);
        limits.allow(distance, duration).then_some(RouteEval {
            distance,
            duration,
            lateness: self.lateness,
            lateness_cost: self.lateness_cost,
            rest: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TimeWindow;

    fn line() -> (Vec<Customer>, DistanceMatrix) {
        // depot at 0, customers at 3 and 6 on a line, 1 unit of service each.
        let customers = vec![
            Customer::depot(0.0, 0.0),
            Customer::new(1, 3.0, 0.0, 1, 1.0),
            Customer::new(2, 6.0, 0.0, 1, 1.0),
        ];
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    #[test]
    fn limits_bound_the_whole_round_trip() {
        let (customers, dm) = line();
        // 0 → 1 → 2 → 0 travels 12 and returns at 14 (two services of 1).
        let route = [1, 2];
        assert!(route_feasible(
            &route,
            0,
            &dm,
            &customers,
            &RouteLimits::NONE
        ));
        let d = |max| RouteLimits {
            max_distance: Some(max),
            ..RouteLimits::NONE
        };
        let t = |max| RouteLimits {
            max_duration: Some(max),
            ..RouteLimits::NONE
        };
        assert!(route_feasible(&route, 0, &dm, &customers, &d(12.0)));
        assert!(!route_feasible(&route, 0, &dm, &customers, &d(11.9)));
        assert!(route_feasible(&route, 0, &dm, &customers, &t(14.0)));
        assert!(!route_feasible(&route, 0, &dm, &customers, &t(13.9)));
        // The same as the evaluator says, at the same boundaries.
        for max in [11.9, 12.0] {
            let vehicle = Vehicle::new(0, 100).with_max_distance(max);
            let (_, violations) =
                RouteEvaluator::new(&customers, &dm, &vehicle).build_route(&route);
            assert_eq!(
                violations.is_empty(),
                route_feasible(&route, 0, &dm, &customers, &RouteLimits::of(&vehicle)),
                "max_distance {max}"
            );
        }
    }

    /// Two pairs of 3 on a line: the same four stops are within a capacity of 4 when each pair is
    /// delivered before the next is loaded (peak 3) and over it when both are loaded first (peak 6),
    /// though the demands add up to 6 either way -- so the order alone decides whether the route
    /// overloads the vehicle.
    #[test]
    fn the_order_of_a_route_with_pairs_decides_whether_it_overloads_the_vehicle() {
        let customers = vec![
            Customer::depot(0.0, 0.0),
            Customer::new(1, 1.0, 0.0, 3, 0.0).pickup_of(3),
            Customer::new(2, 2.0, 0.0, 3, 0.0).pickup_of(4),
            Customer::new(3, 3.0, 0.0, 0, 0.0).delivery_of(1),
            Customer::new(4, 4.0, 0.0, 0, 0.0).delivery_of(2),
        ];
        let dm = DistanceMatrix::from_customers(&customers);
        let (in_turn, together) = ([1, 3, 2, 4], [1, 2, 3, 4]);
        assert_eq!(route_peak_load(&in_turn, &customers), 3);
        assert_eq!(route_peak_load(&together, &customers), 6);
        let loose_break = VehicleBreak::new(0.0, 1000.0, 1.0);
        for rest in [None, Some(loose_break)] {
            let capacity = |capacity| RouteLimits {
                capacity,
                rest,
                ..RouteLimits::NONE
            };
            let fits = |route: &[usize], limits: &RouteLimits| {
                let feasible = route_feasible(route, 0, &dm, &customers, limits);
                assert_eq!(
                    feasible,
                    route_eval(route, 0, &dm, &customers, limits).is_some(),
                    "route_feasible and route_eval agree on {route:?}"
                );
                feasible
            };
            assert!(fits(&in_turn, &capacity(Some(4))), "{rest:?}");
            assert!(!fits(&together, &capacity(Some(4))), "{rest:?}");
            assert!(!fits(&together, &capacity(Some(5))), "{rest:?}");
            assert!(fits(&together, &capacity(Some(6))), "{rest:?}");
            // No capacity given: the order alone is all that is asked.
            assert!(fits(&together, &capacity(None)), "{rest:?}");
        }
        // A route without pairs is not asked about its capacity here, whatever it carries.
        let plain = vec![
            Customer::depot(0.0, 0.0),
            Customer::new(1, 1.0, 0.0, 9, 0.0),
            Customer::new(2, 2.0, 0.0, 9, 0.0),
        ];
        let plain_dm = DistanceMatrix::from_customers(&plain);
        let limits = RouteLimits {
            capacity: Some(4),
            ..RouteLimits::NONE
        };
        assert!(route_feasible(&[1, 2], 0, &plain_dm, &plain, &limits));
        assert!(route_eval(&[1, 2], 0, &plain_dm, &plain, &limits).is_some());
    }

    #[test]
    fn checks_are_needed_only_for_windows_or_limits() {
        let (mut customers, _) = line();
        assert!(!route_checks_needed(&customers, &RouteLimits::NONE));
        let limited = RouteLimits {
            max_duration: Some(5.0),
            ..RouteLimits::NONE
        };
        assert!(route_checks_needed(&customers, &limited));
        customers[1] = customers[1]
            .clone()
            .with_time_window(TimeWindow::new(0.0, 1.0).expect("valid"));
        assert!(route_checks_needed(&customers, &RouteLimits::NONE));
    }

    /// A route's figures by the plainest clock there is: a simulation that
    /// carries the time and the lateness along, written without sharing a line
    /// of the evaluators it checks.
    fn simulate(
        route: &[usize],
        customers: &[Customer],
        dm: &DistanceMatrix,
    ) -> (f64, f64, f64, f64, bool) {
        let (mut t, mut d, mut late, mut cost, mut hard_late) = (0.0, 0.0, 0.0, 0.0, false);
        let mut at = 0;
        for &c in route {
            d += dm.get(at, c);
            t += dm.travel_time(at, c);
            if let Some(tw) = customers[c].time_window() {
                if t < tw.ready() {
                    t = tw.ready();
                }
                if t > tw.due() {
                    match customers[c].lateness_penalty() {
                        Some(p) => {
                            late += t - tw.due();
                            cost += p * (t - tw.due());
                        }
                        None => hard_late = true,
                    }
                }
            }
            t += customers[c].service_duration();
            at = c;
        }
        d += dm.get(at, 0);
        t += dm.travel_time(at, 0);
        (d, t, late, cost, hard_late)
    }

    fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
        if items.len() <= 1 {
            return vec![items.to_vec()];
        }
        let mut all = Vec::new();
        for i in 0..items.len() {
            let mut rest = items.to_vec();
            let head = rest.remove(i);
            for mut tail in permutations(&rest) {
                tail.insert(0, head);
                all.push(tail);
            }
        }
        all
    }

    #[test]
    fn a_soft_window_lets_a_late_arrival_through_and_charges_for_it() {
        let (mut customers, dm) = line();
        // 0 → 1 → 2: arrives at 3, serves to 4, arrives at 2 at 7.
        let window = TimeWindow::new(0.0, 5.0).expect("valid");
        customers[2] = customers[2].clone().with_time_window(window);
        let route = [1, 2];
        assert!(!route_feasible(
            &route,
            0,
            &dm,
            &customers,
            &RouteLimits::NONE
        ));
        assert_eq!(
            route_eval(&route, 0, &dm, &customers, &RouteLimits::NONE),
            None
        );

        customers[2] = customers[2]
            .clone()
            .with_lateness_penalty(4.0)
            .expect("valid");
        assert!(route_feasible(
            &route,
            0,
            &dm,
            &customers,
            &RouteLimits::NONE
        ));
        let eval = route_eval(&route, 0, &dm, &customers, &RouteLimits::NONE).expect("soft");
        assert_eq!(eval.lateness, 2.0);
        assert_eq!(eval.lateness_cost, 8.0);
        assert_eq!(eval.distance, 12.0);
        assert_eq!(eval.duration, 14.0);
    }

    #[test]
    fn a_penalty_without_a_window_is_inert() {
        let (mut customers, dm) = line();
        customers[2] = customers[2]
            .clone()
            .with_lateness_penalty(100.0)
            .expect("valid");
        let eval = route_eval(&[1, 2], 0, &dm, &customers, &RouteLimits::NONE).expect("allowed");
        assert_eq!((eval.lateness, eval.lateness_cost), (0.0, 0.0));
        assert!(!has_time_windows(&customers));
    }

    #[test]
    fn the_evaluators_agree_with_a_plain_simulation_on_every_order() {
        // Mixed hard and soft windows, early and late, on a small instance per seed.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: f64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 * bound
        };
        let (mut checked, mut soft_late) = (0, 0);
        for _ in 0..200 {
            let mut customers = vec![Customer::depot(0.0, 0.0)];
            for id in 1..=4 {
                let mut c = Customer::new(id, next(20.0), next(20.0), 1, next(3.0));
                if next(1.0) < 0.8 {
                    let ready = next(25.0);
                    let tw = TimeWindow::new(ready, ready + next(15.0)).expect("valid");
                    c = c.with_time_window(tw);
                    if next(1.0) < 0.6 {
                        c = c.with_lateness_penalty(next(5.0)).expect("valid");
                    }
                }
                customers.push(c);
            }
            let dm = DistanceMatrix::from_customers(&customers);
            let vehicle = Vehicle::new(0, 100);
            let limits = RouteLimits {
                max_duration: Some(60.0),
                ..RouteLimits::NONE
            };
            for route in permutations(&[1, 2, 3, 4]) {
                let (d, t, late, cost, hard_late) = simulate(&route, &customers, &dm);
                let allowed = !hard_late && t <= 60.0;
                let eval = route_eval(&route, 0, &dm, &customers, &limits);
                assert_eq!(eval.is_some(), allowed, "route {route:?}");
                assert_eq!(route_feasible(&route, 0, &dm, &customers, &limits), allowed);
                if let Some(e) = eval {
                    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
                    assert!(
                        close(e.distance, d) && close(e.duration, t),
                        "route {route:?}"
                    );
                    assert!(close(e.lateness, late) && close(e.lateness_cost, cost));
                    // The route the evaluator builds says the same, and its violations are the
                    // hard ones only.
                    let (built, violations) =
                        RouteEvaluator::new(&customers, &dm, &vehicle).build_route(&route);
                    assert!(close(built.total_distance(), d));
                    assert!(close(built.total_lateness(), late));
                    assert!(close(built.lateness_cost(), cost));
                    assert!(violations.iter().all(|v| !matches!(
                        v.kind,
                        crate::models::ViolationType::TimeWindowViolated { .. }
                    )));
                    checked += 1;
                    soft_late += usize::from(e.lateness > 0.0);
                }
            }
        }
        assert!(
            checked > 300,
            "too few allowed routes to mean anything: {checked}"
        );
        assert!(soft_late > 100, "too few late soft routes: {soft_late}");
    }
}
