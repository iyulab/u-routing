//! The search for plans whose routes wait for each other ([`Customer::with_link`]).
//!
//! With links a change to one route moves the clock of others, so a route can be neither checked
//! nor priced on its own. The search keeps the clock of the whole plan. A customer is tried at
//! every place against the clock as it stands, which says what the place costs its own route; the
//! places are then tried on the whole plan from the cheapest on, until the next one is dearer
//! already on its own route than the best one is in full.
//!
//! Linked customers leave the plan together and come back together: a plan never serves a part of
//! them.
//!
//! # Reference
//!
//! - Christiaens, J. & Vanden Berghe, G. (2020). "Slack Induction by String Removals for Vehicle
//!   Routing Problems", *Transportation Science* 54(2), 417-433 (the removal and the insertion).
//! - Bredström, D. & Rönnqvist, M. (2008). "Combined vehicle routing and scheduling with temporal
//!   precedence and synchronization constraints", *European Journal of Operational Research*
//!   191(1), 19-31 (the problem).

use rand::{Rng, RngExt};
use u_metaheur::alns::{AlnsConfig, AlnsProblem, AlnsRunner, DestroyOperator, RepairOperator};
use u_metaheur::{ConfigError, Deadline};

use crate::assignment::VehicleType;
use crate::distance::DistanceMatrix;
use crate::evaluation::lateness_bound;
use crate::fleet::Unit;
use crate::models::{num_depots, Customer, Vehicle};

use super::destroy::StringRemoval;
use super::repair::{draw_order, BlinkInsertion};
use super::MixedFleetPlan;

/// No customer, no route.
const NONE: usize = usize::MAX;
/// How many vehicles there are of a kind without a count.
const ENDLESS: usize = usize::MAX / 2;
/// Two times are the same up to this much (relative, absolute below 1); the plan check allows a
/// link the same.
const TOLERANCE: f64 = 1e-9;

fn later(asked: f64, start: f64) -> bool {
    asked - start > TOLERANCE * start.abs().max(1.0)
}

/// Searches for a cheaper plan than `routes` driven by `kinds` (indices in `fleet`) in which every
/// link between two customers ([`Customer::with_link`]) is kept, no more vehicles of a kind drive
/// than there are and at most `max_routes` routes are used. Every route runs from its vehicle's
/// depot and costs what its vehicle does, lateness at soft windows included; a vehicle that waits
/// for another is late by its wait. Customers that `routes` leaves out are placed if they fit --
/// both may be empty, and the search then builds the plan -- and serving one more customer is worth
/// any cost. Linked customers are served all or none.
///
/// `config` gives the budget, the seed and the temperatures, which are in units of cost.
///
/// # Errors
/// When `config` is not valid.
///
/// # Panics
/// When `routes` and `kinds` differ in length or a kind is not in `fleet`, and for what the search
/// does not place: a pickup-delivery pair, or a vehicle with a break.
///
/// # Examples
///
/// ```
/// use u_metaheur::alns::AlnsConfig;
/// use u_routing::alns::linked_fleet;
/// use u_routing::assignment::VehicleType;
/// use u_routing::distance::DistanceMatrix;
/// use u_routing::models::{Customer, Vehicle};
///
/// // Two people lift together at the same house; each has another visit to make.
/// let customers = vec![
///     Customer::depot(0.0, 0.0),
///     Customer::new(1, 50.0, 0.0, 1, 5.0).with_link(2, 0.0, 0.0).unwrap(),
///     Customer::new(2, 50.0, 0.0, 1, 5.0),
///     Customer::new(3, 50.0, 10.0, 1, 5.0),
///     Customer::new(4, 50.0, -10.0, 1, 5.0),
/// ];
/// let dm = DistanceMatrix::from_customers(&customers);
/// let fleet = [VehicleType::new(Vehicle::new(0, 2), Some(2))];
/// let config = AlnsConfig::default().with_max_iterations(200).with_seed(1);
/// let plan = linked_fleet(&customers, &dm, &fleet, usize::MAX, &[], &[], &config).unwrap();
/// assert_eq!(plan.routes.len(), 2);
/// assert!(plan.unassigned.is_empty());
/// ```
pub fn linked_fleet(
    customers: &[Customer],
    distances: &DistanceMatrix,
    fleet: &[VehicleType],
    max_routes: usize,
    routes: &[Vec<usize>],
    kinds: &[usize],
    config: &AlnsConfig,
) -> Result<MixedFleetPlan, ConfigError> {
    assert_eq!(routes.len(), kinds.len(), "one kind per route");
    assert!(
        fleet.iter().all(|t| t.vehicle().rest().is_none()),
        "a vehicle with a break is not timed with links"
    );
    assert!(
        !crate::evaluation::has_pairs(customers),
        "pickup-delivery pairs are not placed with links"
    );
    let search = Search::new(customers, distances, fleet, max_routes, routes, kinds);
    let result = AlnsRunner::run(&search, &[Ruin(&search)], &[Fill(&search)], config)?;
    let (mut routes, mut kinds) = (Vec::new(), Vec::new());
    for route in result.best.routes {
        routes.push(route.stops);
        kinds.push(route.kind);
    }
    Ok(MixedFleetPlan {
        routes,
        kinds,
        unassigned: result.best.waiting,
        stop_reason: result.stop_reason,
    })
}

/// A route and the vehicle that drives it.
#[derive(Debug, Clone)]
struct Route {
    kind: usize,
    stops: Vec<usize>,
    load: i32,
    distance: f64,
}

#[derive(Debug, Clone)]
struct State {
    routes: Vec<Route>,
    waiting: Vec<usize>,
    /// What the routes cost, lateness included; infinite if the plan breaks a rule.
    cost: f64,
}

/// A bound of a start by another: `start(to) >= start(from) + gap`.
#[derive(Clone, Copy)]
struct Bound {
    to: usize,
    gap: f64,
}

struct Search<'a> {
    customers: &'a [Customer],
    distances: &'a DistanceMatrix,
    vehicles: Vec<&'a Vehicle>,
    counts: Vec<usize>,
    max_routes: usize,
    /// `after[c]`: what `c`'s start asks of others; `before[c]`: what others ask of `c`'s.
    after: Vec<Vec<Bound>>,
    before: Vec<Vec<Bound>>,
    /// The customers with a link, and the customers with a soft window.
    linked: Vec<usize>,
    soft: Vec<usize>,
    /// The customers each customer is served with, itself included.
    groups: Vec<Vec<usize>>,
    group_of: Vec<usize>,
    /// What a customer left out costs: more than any plan that serves everyone.
    left_out: f64,
    strings: StringRemoval,
    start: State,
}

impl<'a> Search<'a> {
    fn new(
        customers: &'a [Customer],
        distances: &'a DistanceMatrix,
        fleet: &'a [VehicleType],
        max_routes: usize,
        routes: &[Vec<usize>],
        kinds: &[usize],
    ) -> Self {
        let n = customers.len();
        let vehicles: Vec<&Vehicle> = fleet.iter().map(VehicleType::vehicle).collect();
        let (mut after, mut before) = (vec![Vec::new(); n], vec![Vec::new(); n]);
        let mut group_of: Vec<usize> = (0..n).collect();
        let mut gaps = 0.0;
        for (c, customer) in customers.iter().enumerate() {
            for link in customer.links() {
                for (from, to, gap) in [(c, link.to, link.min), (link.to, c, -link.max)] {
                    if gap.is_finite() {
                        after[from].push(Bound { to, gap });
                        before[to].push(Bound { to: from, gap });
                        gaps += gap.abs();
                    }
                }
                let (one, other) = (group_of[c], group_of[link.to]);
                for group in group_of.iter_mut().filter(|g| **g == other) {
                    *group = one;
                }
            }
        }
        let mut groups = vec![Vec::new(); n];
        for c in num_depots(customers)..n {
            groups[group_of[c]].push(c);
        }
        let most =
            |of: &dyn Fn(&Vehicle) -> f64| vehicles.iter().map(|v| of(v)).fold(0.0, f64::max);
        let (fixed, per_distance) = (most(&|v| v.fixed_cost()), most(&|v| v.cost_per_distance()));
        let alone =
            |c: usize| most(&|v| distances.get(v.depot_id(), c) + distances.get(c, v.depot_id()));
        let penalty = customers
            .iter()
            .filter_map(Customer::lateness_penalty)
            .fold(0.0, f64::max);
        let late = lateness_bound(customers, distances) + n as f64 * penalty * gaps;
        let left_out = 1.0
            + fixed * n as f64
            + per_distance * ((num_depots(customers)..n).map(alone).sum::<f64>() + late);
        let mut search = Self {
            customers,
            distances,
            counts: fleet.iter().map(|t| t.count().unwrap_or(ENDLESS)).collect(),
            vehicles,
            max_routes,
            linked: (0..n)
                .filter(|&c| !after[c].is_empty() || !before[c].is_empty())
                .collect(),
            soft: (0..n)
                .filter(|&c| {
                    customers[c].time_window().is_some()
                        && customers[c].lateness_penalty().is_some()
                })
                .collect(),
            after,
            before,
            groups,
            group_of,
            left_out,
            strings: StringRemoval::new(distances.clone()),
            start: State {
                routes: Vec::new(),
                waiting: Vec::new(),
                cost: 0.0,
            },
        };
        let mut served = vec![false; n];
        let given = routes.iter().zip(kinds).filter(|(r, _)| !r.is_empty());
        for (stops, &kind) in given {
            for &c in stops {
                served[c] = true;
            }
            let route = search.route(kind, stops.clone());
            search.start.routes.push(route);
        }
        search.start.waiting = (num_depots(customers)..n).filter(|&c| !served[c]).collect();
        search.start.cost = Clock::new(&search, &search.start.routes).cost(&search.start.routes);
        search
    }

    fn route(&self, kind: usize, stops: Vec<usize>) -> Route {
        let depot = self.vehicles[kind].depot_id();
        let (mut distance, mut prev) = (0.0, depot);
        for &c in &stops {
            distance += self.distances.get(prev, c);
            prev = c;
        }
        Route {
            kind,
            load: stops.iter().map(|&c| self.customers[c].demand()).sum(),
            distance: distance + self.distances.get(prev, depot),
            stops,
        }
    }

    /// What a route of `distance` costs when `kind` drives it, its lateness aside.
    fn price(&self, kind: usize, distance: f64) -> f64 {
        self.vehicles[kind].fixed_cost() + self.vehicles[kind].cost_per_distance() * distance
    }

    /// Whether `kind` may drive a route of this load and distance through `stops` and `also`.
    fn allowed(&self, kind: usize, load: i32, distance: f64, stops: &[usize], also: usize) -> bool {
        let vehicle = self.vehicles[kind];
        load <= vehicle.capacity()
            && vehicle.max_distance().is_none_or(|most| distance <= most)
            && vehicle.can_serve(&self.customers[also])
            && stops.iter().all(|&c| vehicle.can_serve(&self.customers[c]))
    }
}

/// A place for a customer: the route (`NONE` for one of its own), the position in it and the kind
/// the route then drives.
#[derive(Clone, Copy)]
struct Place {
    route: usize,
    pos: usize,
    kind: usize,
    /// What the plan costs more, as far as the clock of the route alone says.
    cost: f64,
    /// Whether that is all of it: the change reaches no link.
    whole: bool,
}

/// The starts of a plan that is being built.
struct Clock<'s, 'a> {
    search: &'s Search<'a>,
    /// By customer: its start on its route alone, its start in the plan, and its route.
    own: Vec<f64>,
    start: Vec<f64>,
    route_of: Vec<usize>,
    next: Vec<usize>,
    /// The time from a customer's start to the earliest start of the next.
    step: Vec<f64>,
    /// How many links the chain of bounds behind a start passes through.
    chain: Vec<u32>,
    queue: Vec<usize>,
    /// The starts of a plan that is only tried.
    tried: Vec<f64>,
}

impl<'s, 'a> Clock<'s, 'a> {
    /// The clock of `routes`; [`Clock::cost`] says whether they can be driven.
    fn new(search: &'s Search<'a>, routes: &[Route]) -> Self {
        let n = search.customers.len();
        let mut clock = Self {
            search,
            own: vec![0.0; n],
            start: vec![0.0; n],
            route_of: vec![NONE; n],
            next: vec![NONE; n],
            step: vec![0.0; n],
            chain: vec![0; n],
            queue: Vec::new(),
            tried: Vec::new(),
        };
        for (r, route) in routes.iter().enumerate() {
            clock.read(r, route);
        }
        if clock.settle(routes) {
            clock.start.clone_from(&clock.tried);
        }
        clock
    }

    /// Reads route `r` after its stops changed.
    fn read(&mut self, r: usize, route: &Route) {
        let (customers, distances) = (self.search.customers, self.search.distances);
        let mut prev = self.search.vehicles[route.kind].depot_id();
        let mut ready = 0.0;
        for (index, &c) in route.stops.iter().enumerate() {
            let travel = distances.travel_time(prev, c);
            let gap = if index == 0 {
                travel
            } else {
                customers[prev].service_duration() + travel
            };
            if index > 0 {
                self.step[prev] = gap;
                self.next[prev] = c;
            }
            ready = self.opened(c, ready + gap);
            self.own[c] = ready;
            self.route_of[c] = r;
            self.next[c] = NONE;
            prev = c;
        }
    }

    /// The start at `c` of a vehicle that could start at `ready`.
    fn opened(&self, c: usize, ready: f64) -> f64 {
        match self.search.customers[c].time_window() {
            Some(window) => window.ready().max(ready),
            None => ready,
        }
    }

    /// The latest start at `c` any plan may have: its hard window.
    fn closes(&self, c: usize) -> f64 {
        let customer = &self.search.customers[c];
        match customer.time_window() {
            Some(window) if customer.lateness_penalty().is_none() => window.due(),
            _ => f64::INFINITY,
        }
    }

    /// What starting `c` at `start` costs in lateness, in units of distance.
    fn lateness(&self, c: usize, start: f64) -> f64 {
        let customer = &self.search.customers[c];
        match (customer.time_window(), customer.lateness_penalty()) {
            (Some(window), Some(penalty)) => penalty * (start - window.due()).max(0.0),
            _ => 0.0,
        }
    }

    /// Works out the starts of the plan read, into `tried`: the routes' own clocks raised by the
    /// links. `false` if a link cannot be kept, a hard window closes or a route is back too late.
    fn settle(&mut self, routes: &[Route]) -> bool {
        let search = self.search;
        self.tried.clone_from(&self.own);
        self.queue.clear();
        for &c in &search.linked {
            self.chain[c] = 0;
            if self.route_of[c] != NONE {
                self.queue.push(c);
            }
        }
        // A chain of bounds that passes through more links than there are linked customers comes
        // back to one of them: it would raise its own start for ever.
        let longest = search.linked.len() as u32;
        let mut at = 0;
        while at < self.queue.len() {
            let c = self.queue[at];
            at += 1;
            for bound in &search.after[c] {
                if self.route_of[bound.to] == NONE {
                    continue;
                }
                let asked = self.tried[c] + bound.gap;
                if !later(asked, self.tried[bound.to]) {
                    continue;
                }
                let links = self.chain[c] + 1;
                if links > longest {
                    return false;
                }
                // Along the route from there, as far as the raise reaches.
                let (mut v, mut start) = (bound.to, asked);
                loop {
                    self.tried[v] = start;
                    if start > self.closes(v) {
                        return false;
                    }
                    if !search.after[v].is_empty() {
                        self.chain[v] = links;
                        self.queue.push(v);
                    }
                    let next = self.next[v];
                    if next == NONE {
                        break;
                    }
                    start += self.step[v];
                    if start <= self.tried[next] {
                        break;
                    }
                    v = next;
                }
            }
        }
        routes.iter().all(|route| {
            let Some(&last) = route.stops.last() else {
                return true;
            };
            let vehicle = search.vehicles[route.kind];
            vehicle.max_duration().is_none_or(|most| {
                let service = search.customers[last].service_duration();
                let back = search.distances.travel_time(last, vehicle.depot_id());
                self.tried[last] + service + back <= most
            })
        })
    }

    /// What the lateness of `tried` costs.
    fn lateness_of(&self, routes: &[Route]) -> f64 {
        self.search
            .soft
            .iter()
            .filter(|&&c| self.route_of[c] != NONE)
            .map(|&c| {
                let kind = routes[self.route_of[c]].kind;
                self.search.vehicles[kind].cost_per_distance() * self.lateness(c, self.tried[c])
            })
            .sum()
    }

    /// What `routes`, as read, cost: infinite if they break a rule.
    fn cost(&mut self, routes: &[Route]) -> f64 {
        let search = self.search;
        let own = routes.iter().all(|r| {
            let Some(&first) = r.stops.first() else {
                return true;
            };
            search.allowed(r.kind, r.load, r.distance, &r.stops, first)
                && r.stops.iter().all(|&c| self.own[c] <= self.closes(c))
        });
        if !own || !self.settle(routes) {
            return f64::INFINITY;
        }
        let driven: f64 = routes
            .iter()
            .filter(|r| !r.stops.is_empty())
            .map(|r| search.price(r.kind, r.distance))
            .sum();
        driven + self.lateness_of(routes)
    }

    /// The places for `c` in route `r` (`None`: a route of its own), priced by the clock as it
    /// stands, added to `places`.
    fn places(
        &self,
        r: usize,
        route: Option<&Route>,
        c: usize,
        free: &[usize],
        skip: &mut impl FnMut() -> bool,
        places: &mut Vec<Place>,
    ) {
        let search = self.search;
        let (customers, distances) = (search.customers, search.distances);
        let customer = &customers[c];
        let stops: &[usize] = route.map_or(&[], |r| &r.stops);
        let load = route.map_or(0, |r| r.load) + customer.demand();
        // No start before what the links ask, given the starts of the others.
        let floor = search.before[c]
            .iter()
            .filter(|b| self.route_of[b.to] != NONE)
            .map(|b| self.start[b.to] + b.gap)
            .fold(0.0, f64::max);
        let linked = !search.after[c].is_empty();
        for (kind, vehicle) in search.vehicles.iter().enumerate() {
            let depot = vehicle.depot_id();
            let own = route.is_some_and(|r| r.kind == kind);
            let usable = own
                || (free[kind] > 0
                    && route.is_none_or(|r| search.vehicles[r.kind].depot_id() == depot));
            let distance = route.map_or(0.0, |r| r.distance);
            let others: &[usize] = if own { &[] } else { stops };
            if !usable || !search.allowed(kind, load, 0.0, others, c) {
                continue;
            }
            let now = route.map_or(0.0, |r| search.price(r.kind, r.distance));
            for pos in 0..=stops.len() {
                if skip() {
                    continue;
                }
                let prev = if pos == 0 { depot } else { stops[pos - 1] };
                let next = stops.get(pos).copied();
                let to = next.unwrap_or(depot);
                let replaced = if stops.is_empty() {
                    0.0
                } else {
                    distances.get(prev, to)
                };
                let distance = distance + distances.get(prev, c) + distances.get(c, to) - replaced;
                if vehicle.max_distance().is_some_and(|most| distance > most) {
                    continue;
                }
                let left = if pos == 0 {
                    0.0
                } else {
                    self.start[prev] + customers[prev].service_duration()
                };
                let mut start = self
                    .opened(c, left + distances.travel_time(prev, c))
                    .max(floor);
                if start > self.closes(c) {
                    continue;
                }
                let mut whole = !linked;
                let mut late = self.lateness(c, start);
                let mut at = c;
                let mut back = true;
                for &v in &stops[pos..] {
                    let ready =
                        start + customers[at].service_duration() + distances.travel_time(at, v);
                    if ready <= self.start[v] {
                        back = false;
                        break;
                    }
                    (at, start) = (v, ready);
                    if start > self.closes(v) {
                        late = f64::INFINITY;
                        break;
                    }
                    late += self.lateness(v, start) - self.lateness(v, self.start[v]);
                    whole &= search.after[v].is_empty();
                }
                if late == f64::INFINITY {
                    continue;
                }
                if let (true, Some(most)) = (back, vehicle.max_duration()) {
                    let home = distances.travel_time(at, depot);
                    if start + customers[at].service_duration() + home > most {
                        continue;
                    }
                }
                let cost = search.price(kind, distance) - now + vehicle.cost_per_distance() * late;
                places.push(Place {
                    route: r,
                    pos,
                    kind,
                    cost,
                    // Another vehicle is asked about the whole route.
                    whole: whole && own,
                });
            }
        }
    }
}

impl AlnsProblem for Search<'_> {
    type Solution = State;

    fn initial_solution<R: Rng>(&self, rng: &mut R) -> State {
        if self.start.routes.is_empty() {
            return Fill(self).repair(&self.start, rng);
        }
        self.start.clone()
    }

    fn cost(&self, state: &State) -> f64 {
        state.cost + self.left_out * state.waiting.len() as f64
    }
}

/// Takes strings of customers out, and those linked to them.
struct Ruin<'s, 'a>(&'s Search<'a>);

impl DestroyOperator<State> for Ruin<'_, '_> {
    fn name(&self) -> &str {
        "strings"
    }

    fn destroy<R: Rng>(&self, state: &State, _degree: f64, rng: &mut R) -> State {
        let search = self.0;
        let mut stops: Vec<Vec<usize>> = state.routes.iter().map(|r| r.stops.clone()).collect();
        let mut out = search.strings.take_strings(&mut stops, rng);
        let mut taken = vec![false; search.customers.len()];
        for &c in &out {
            taken[c] = true;
        }
        for i in 0..out.len() {
            for &c in &search.groups[search.group_of[out[i]]] {
                if !std::mem::replace(&mut taken[c], true) {
                    out.push(c);
                }
            }
        }
        let routes = state
            .routes
            .iter()
            .zip(stops)
            .filter_map(|(before, mut left)| {
                left.retain(|&c| !taken[c]);
                if left.len() == before.stops.len() {
                    Some(before.clone())
                } else {
                    (!left.is_empty()).then(|| search.route(before.kind, left))
                }
            })
            .collect();
        // A group that waits waits whole, so none of it is in `out` already.
        out.extend(&state.waiting);
        State {
            routes,
            waiting: out,
            cost: f64::INFINITY,
        }
    }
}

/// Puts what waits back where it costs least, now and then not seeing a place.
struct Fill<'s, 'a>(&'s Search<'a>);

impl RepairOperator<State> for Fill<'_, '_> {
    fn name(&self) -> &str {
        "blinks"
    }

    fn repair<R: Rng>(&self, state: &State, rng: &mut R) -> State {
        self.repair_within(state, rng, &Deadline::start(None))
            .expect("a repair with no deadline completes")
    }

    fn repair_within<R: Rng>(
        &self,
        state: &State,
        rng: &mut R,
        deadline: &Deadline,
    ) -> Option<State> {
        let search = self.0;
        let mut routes = state.routes.clone();
        let mut free = search.counts.clone();
        for route in &routes {
            free[route.kind] = free[route.kind].saturating_sub(1);
        }
        let mut waiting = Vec::new();
        let mut seen = vec![false; search.customers.len()];
        let mut units: Vec<Unit> = Vec::new();
        for &c in &state.waiting {
            if !std::mem::replace(&mut seen[search.group_of[c]], true) {
                units.push(Unit::One(c));
            }
        }
        draw_order(&mut units, search.customers, search.distances, rng);

        let mut clock = Clock::new(search, &routes);
        let mut places = Vec::new();
        for unit in units {
            let (Unit::One(first) | Unit::Pair { pickup: first, .. }) = unit;
            let mut group = search.groups[search.group_of[first]].clone();
            for last in (1..group.len()).rev() {
                group.swap(last, rng.random_range(0..=last as u64) as usize);
            }
            // What to go back to if one of the group finds no place.
            let before = (group.len() > 1).then(|| (routes.clone(), free.clone()));
            for &c in &group {
                if deadline.passed() {
                    return None;
                }
                let placed = self.place(c, &mut routes, &mut free, &mut clock, &mut places, rng);
                if !placed {
                    if let Some((kept, left)) = before {
                        (routes, free) = (kept, left);
                        clock = Clock::new(search, &routes);
                    }
                    waiting.extend(&group);
                    break;
                }
            }
        }
        let cost = clock.cost(&routes);
        Some(State {
            routes,
            waiting,
            cost,
        })
    }
}

impl Fill<'_, '_> {
    /// Puts `c` at the cheapest place seen. `false`, with nothing changed, if it has none.
    fn place<R: Rng>(
        &self,
        c: usize,
        routes: &mut Vec<Route>,
        free: &mut [usize],
        clock: &mut Clock,
        places: &mut Vec<Place>,
        rng: &mut R,
    ) -> bool {
        let search = self.0;
        let mut skip = || rng.random_range(0.0..1.0) < BlinkInsertion::BLINK;
        places.clear();
        for (r, route) in routes.iter().enumerate() {
            clock.places(r, Some(route), c, free, &mut skip, places);
        }
        if routes.len() < search.max_routes {
            clock.places(routes.len(), None, c, free, &mut skip, places);
        }
        places.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
        let now = {
            clock.tried.clone_from(&clock.start);
            clock.lateness_of(routes)
        };
        let mut best: Option<(f64, Place)> = None;
        for &place in places.iter() {
            if best.is_some_and(|(cost, _)| cost <= place.cost) {
                break;
            }
            if place.whole {
                best = Some((place.cost, place));
                break;
            }
            let (kind, driven) = self.put(c, place, routes, clock);
            if clock.settle(routes) {
                let cost = driven + clock.lateness_of(routes) - now;
                if best.is_none_or(|(b, _)| cost < b) {
                    best = Some((cost, place));
                }
            }
            self.take(c, place, kind, routes, clock);
        }
        let Some((_, place)) = best else {
            return false;
        };
        if let Some(route) = routes.get(place.route) {
            free[route.kind] += 1;
        }
        free[place.kind] -= 1;
        self.put(c, place, routes, clock);
        let kept = clock.settle(routes);
        debug_assert!(kept, "the place was tried");
        clock.start.clone_from(&clock.tried);
        true
    }

    /// Puts `c` at `place`. Gives the kind the route drove before and what the change costs,
    /// lateness aside.
    fn put(
        &self,
        c: usize,
        place: Place,
        routes: &mut Vec<Route>,
        clock: &mut Clock,
    ) -> (usize, f64) {
        let search = self.0;
        if place.route == routes.len() {
            let route = search.route(place.kind, vec![c]);
            clock.read(place.route, &route);
            let cost = search.price(route.kind, route.distance);
            routes.push(route);
            return (place.kind, cost);
        }
        let route = &mut routes[place.route];
        let (kind, before) = (route.kind, search.price(route.kind, route.distance));
        let mut stops = std::mem::take(&mut route.stops);
        stops.insert(place.pos, c);
        *route = search.route(place.kind, stops);
        clock.read(place.route, route);
        (kind, search.price(route.kind, route.distance) - before)
    }

    /// Takes `c` out of `place` again, its route back to `kind`.
    fn take(
        &self,
        c: usize,
        place: Place,
        kind: usize,
        routes: &mut Vec<Route>,
        clock: &mut Clock,
    ) {
        clock.route_of[c] = NONE;
        let route = &mut routes[place.route];
        let mut stops = std::mem::take(&mut route.stops);
        stops.remove(place.pos);
        if stops.is_empty() {
            routes.pop();
            return;
        }
        *route = self.0.route(kind, stops);
        clock.read(place.route, route);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluation::links::linked_starts;
    use crate::evaluation::{check_solution, Fleet, RouteEvaluator};
    use crate::models::{Route as Driven, Solution, TimeWindow};

    /// A small generator (the tests need no better one).
    struct Draw(u64);
    impl Draw {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// The plan as its definition times and prices it: the cost, and the plan to check.
    fn judged(
        customers: &[Customer],
        dm: &DistanceMatrix,
        vehicles: &[Vehicle],
        routes: &[Vec<usize>],
        kinds: &[usize],
        unassigned: &[usize],
    ) -> (f64, Solution) {
        let stops: Vec<_> = routes
            .iter()
            .zip(kinds)
            .map(|(r, &k)| (vehicles[k].depot_id(), &r[..]))
            .collect();
        let starts = linked_starts(&stops, customers, dm).starts;
        let mut solution = Solution::new();
        let mut cost = 0.0;
        for ((route, &k), starts) in routes.iter().zip(kinds).zip(&starts) {
            let (built, _): (Driven, _) = RouteEvaluator::new(customers, dm, &vehicles[k])
                .build_route_not_before(route, Some(starts));
            cost += vehicles[k].route_cost(built.total_distance() + built.lateness_cost());
            solution.add_route(built);
        }
        for &c in unassigned {
            solution.add_unassigned(c);
        }
        (cost, solution)
    }

    struct Problem {
        customers: Vec<Customer>,
        dm: DistanceMatrix,
        vehicles: Vec<Vehicle>,
        counts: Vec<Option<usize>>,
        max_routes: usize,
    }

    impl Problem {
        fn fleet(&self) -> Vec<VehicleType> {
            self.vehicles
                .iter()
                .zip(&self.counts)
                .map(|(v, &n)| VehicleType::new(v.clone(), n))
                .collect()
        }

        fn is_kept_by(&self, plan: &Solution) -> bool {
            let fleet = Fleet {
                vehicles: &self.vehicles,
                counts: &self.counts,
                max_routes: Some(self.max_routes),
            };
            check_solution(&self.customers, &self.dm, &fleet, plan).is_empty()
        }

        fn solved(&self, iterations: usize, seed: u64) -> MixedFleetPlan {
            let config = AlnsConfig::default()
                .with_max_iterations(iterations)
                .with_temperature(10.0, 0.995, 0.01)
                .with_seed(seed);
            linked_fleet(
                &self.customers,
                &self.dm,
                &self.fleet(),
                self.max_routes,
                &[],
                &[],
                &config,
            )
            .expect("a valid configuration")
        }

        /// Customers `1 + depots..` with two kinds of vehicle, two links and windows.
        fn drawn(draw: &mut Draw, depots: usize, n: usize, links: usize) -> Self {
            let place = |draw: &mut Draw| (draw.below(60) as f64, draw.below(60) as f64);
            let mut customers = Vec::new();
            for d in 0..depots {
                let (x, y) = place(draw);
                customers.push(Customer::depot_at(d, x, y));
            }
            for c in depots..depots + n {
                let (x, y) = place(draw);
                let mut customer = Customer::new(c, x, y, 1 + draw.below(3) as i32, 5.0);
                if draw.below(3) > 0 {
                    let ready = draw.below(120) as f64;
                    let window = TimeWindow::new(ready, ready + 40.0 + draw.below(60) as f64);
                    customer = customer.with_time_window(window.expect("a window"));
                    if draw.below(2) == 0 {
                        customer = customer.with_lateness_penalty(1.5).expect("a penalty");
                    }
                }
                customers.push(customer);
            }
            for _ in 0..links {
                let from = depots + draw.below(n as u64) as usize;
                let to = depots + (from - depots + 1 + draw.below(n as u64 - 1) as usize) % n;
                let (min, max) = [
                    (0.0, 0.0),
                    (10.0, 30.0),
                    (-20.0, 20.0),
                    (15.0, f64::INFINITY),
                ][draw.below(4) as usize];
                let customer = customers[from].clone().with_link(to, min, max);
                customers[from] = customer.expect("a link");
            }
            let dm = DistanceMatrix::from_customers(&customers);
            let small = Vehicle::new(0, 4).with_fixed_cost(10.0);
            let large = Vehicle::new(1, 9)
                .with_fixed_cost(25.0)
                .with_cost_per_distance(1.2)
                .with_max_duration(400.0)
                .with_depot(depots - 1);
            Self {
                customers,
                dm,
                vehicles: vec![small, large],
                counts: vec![Some(2), None],
                max_routes: 3,
            }
        }
    }

    /// The cheapest plan among those serving the most, by trying every plan.
    fn by_trying(p: &Problem) -> (usize, f64) {
        fn go(
            p: &Problem,
            c: usize,
            routes: &mut Vec<Vec<usize>>,
            out: &mut Vec<usize>,
            best: &mut (usize, f64),
        ) {
            if c == p.customers.len() {
                if out.len() > best.0 {
                    return;
                }
                let all = 1usize << routes.len();
                for pick in 0..all {
                    let kinds: Vec<usize> = (0..routes.len()).map(|r| pick >> r & 1).collect();
                    let (cost, plan) =
                        judged(&p.customers, &p.dm, &p.vehicles, routes, &kinds, out);
                    if (out.len() < best.0 || cost < best.1) && p.is_kept_by(&plan) {
                        *best = (out.len(), cost);
                    }
                }
                return;
            }
            for r in 0..routes.len() {
                for pos in 0..=routes[r].len() {
                    routes[r].insert(pos, c);
                    go(p, c + 1, routes, out, best);
                    routes[r].remove(pos);
                }
            }
            if routes.len() < p.max_routes {
                routes.push(vec![c]);
                go(p, c + 1, routes, out, best);
                routes.pop();
            }
            out.push(c);
            go(p, c + 1, routes, out, best);
            out.pop();
        }
        let mut best = (usize::MAX, f64::INFINITY);
        let first = num_depots(&p.customers);
        go(p, first, &mut Vec::new(), &mut Vec::new(), &mut best);
        best
    }

    #[test]
    fn small_problems_are_solved_as_trying_every_plan_solves_them() {
        let mut draw = Draw(0x2545_F491_4F6C_DD1D);
        for round in 0..24 {
            let p = Problem::drawn(&mut draw, 1 + round % 2, 5, 1 + round % 3);
            let (left, best) = by_trying(&p);
            // One small problem in twenty ends in a local optimum: two seeds.
            let found = [0, 1].map(|seed| {
                let found = p.solved(2000, seed);
                let (r, k, u) = (&found.routes, &found.kinds, &found.unassigned);
                let (cost, plan) = judged(&p.customers, &p.dm, &p.vehicles, r, k, u);
                assert!(p.is_kept_by(&plan), "{found:?}");
                assert!(
                    (u.len(), cost + 1e-6) >= (left, best),
                    "{found:?} at {cost}, trying them all gives {left} left out at {best}"
                );
                u.len() == left && cost <= best + 1e-6
            });
            assert!(found.contains(&true), "round {round}: {left} {best}");
        }
    }

    #[test]
    fn larger_plans_keep_every_rule_and_cost_what_the_search_says() {
        let mut draw = Draw(0x9E37_79B9_7F4A_7C15);
        for round in 0..12 {
            let mut p = Problem::drawn(&mut draw, 1 + round % 2, 30, 8);
            p.max_routes = 12;
            let found = p.solved(150, round as u64);
            let (cost, plan) = judged(
                &p.customers,
                &p.dm,
                &p.vehicles,
                &found.routes,
                &found.kinds,
                &found.unassigned,
            );
            assert!(p.is_kept_by(&plan), "{found:?}");
            // The same plan as a start is read at the same cost.
            let fleet = p.fleet();
            let search = Search::new(
                &p.customers,
                &p.dm,
                &fleet,
                p.max_routes,
                &found.routes,
                &found.kinds,
            );
            assert!((search.start.cost - cost).abs() < 1e-6 * cost, "{cost}");
            assert_eq!(search.start.waiting.len(), found.unassigned.len());
        }
    }

    #[test]
    fn a_plan_given_is_never_made_dearer() {
        let mut draw = Draw(77);
        let p = Problem::drawn(&mut draw, 1, 20, 5);
        let first = p.solved(1, 1);
        let price = |plan: &MixedFleetPlan| {
            let (r, k, u) = (&plan.routes, &plan.kinds, &plan.unassigned);
            let cost = judged(&p.customers, &p.dm, &p.vehicles, r, k, u).0;
            (u.len(), cost)
        };
        let config = AlnsConfig::default().with_max_iterations(50).with_seed(2);
        let (fleet, most) = (p.fleet(), p.max_routes);
        let (routes, kinds) = (&first.routes, &first.kinds);
        let then = linked_fleet(&p.customers, &p.dm, &fleet, most, routes, kinds, &config)
            .expect("a valid configuration");
        assert!(price(&then) <= price(&first));
    }
}
