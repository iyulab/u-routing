//! The search over a fleet of several kinds of vehicle.
//!
//! Planning every route with one kind and then giving each the kind that carries it cheapest
//! settles the shape of the routes before the prices are known: a plan that mixes short routes of
//! small vehicles with long ones of large vehicles is never looked at. Here every route has its
//! kind all along, and every step is priced in what the routes cost -- the vehicle's fixed cost
//! plus its cost per distance. Whenever a route changes, its kind is chosen again among those the
//! fleet has left.
//!
//! # Reference
//!
//! - Christiaens, J. & Vanden Berghe, G. (2020). "Slack Induction by String Removals for Vehicle
//!   Routing Problems", *Transportation Science* 54(2), 417-433 (the removal and the insertion).
//! - Penna, P.H.V., Subramanian, A. & Ochi, L.S. (2013). "An Iterated Local Search heuristic for
//!   the Heterogeneous Fleet Vehicle Routing Problem", *Journal of Heuristics* 19(2), 201-232
//!   (moves between routes priced with the vehicle each route would then drive).

use rand::{Rng, RngExt};
use u_metaheur::alns::{AlnsConfig, AlnsProblem, AlnsRunner, DestroyOperator, RepairOperator};
use u_metaheur::{ConfigError, Deadline, StopReason};

use crate::assignment::VehicleType;
use crate::distance::DistanceMatrix;
use crate::evaluation::{
    effective_cost, has_pairs, has_soft_windows, lateness_bound, route_checks_needed,
    route_feasible, route_peak_load, RouteLimits,
};
use crate::fleet::{cheapest_pair_in_route, cheapest_position, units_of, InstanceKind, Unit};
use crate::local_search::{gain_floor, or_opt_improve_within, two_opt_improve_within};
use crate::models::Customer;

use super::destroy::StringRemoval;
use super::improve::nearest;
use super::repair::{draw_order, BlinkInsertion};

const DEPOT: usize = 0;
/// The route of a customer no route serves.
const NOWHERE: usize = usize::MAX;
/// How many vehicles there are of a kind without a count.
const ENDLESS: usize = usize::MAX / 2;

/// What [`mixed_fleet`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct MixedFleetPlan {
    /// Routes of customer indices (depot excluded), none empty.
    pub routes: Vec<Vec<usize>>,
    /// The kind of vehicle of each route: its index in the fleet.
    pub kinds: Vec<usize>,
    /// Customers no route serves.
    pub unassigned: Vec<usize>,
    /// Why the search stopped.
    pub stop_reason: StopReason,
}

/// Searches for a cheaper plan than `routes` driven by `kinds` (indices in `fleet`), where every
/// route is priced at what its own vehicle costs and no more vehicles of a kind drive than there
/// are, in at most `max_routes` routes. Customers that `routes` leaves out are placed if they fit;
/// serving one more customer is worth any cost. The plan returned never costs more than the one
/// given.
///
/// `config` gives the budget, the seed and the temperatures, which are in units of cost.
///
/// # Errors
/// When `config` is not valid.
///
/// # Panics
/// When `routes` and `kinds` differ in length, or a kind is not in `fleet`.
///
/// # Examples
///
/// ```
/// use u_metaheur::alns::AlnsConfig;
/// use u_routing::alns::mixed_fleet;
/// use u_routing::assignment::VehicleType;
/// use u_routing::distance::DistanceMatrix;
/// use u_routing::models::{Customer, Vehicle};
///
/// // Three customers together, far away, and one near the depot.
/// let customers = vec![
///     Customer::depot(0.0, 0.0),
///     Customer::new(1, 50.0, 0.0, 10, 0.0),
///     Customer::new(2, 51.0, 0.0, 10, 0.0),
///     Customer::new(3, 52.0, 0.0, 10, 0.0),
///     Customer::new(4, -5.0, 0.0, 10, 0.0),
/// ];
/// let dm = DistanceMatrix::from_customers(&customers);
/// let fleet = [
///     VehicleType::new(Vehicle::new(0, 10).with_fixed_cost(5.0), None),
///     VehicleType::new(Vehicle::new(1, 30).with_fixed_cost(20.0), None),
/// ];
/// let each_alone = vec![vec![1], vec![2], vec![3], vec![4]];
/// let config = AlnsConfig::default().with_max_iterations(200).with_seed(1);
/// let plan = mixed_fleet(
///     &customers, &dm, &fleet, usize::MAX, &each_alone, &[0; 4], &config,
/// ).unwrap();
/// let mut kinds = plan.kinds.clone();
/// kinds.sort_unstable();
/// assert_eq!(kinds, [0, 1]);
/// ```
pub fn mixed_fleet(
    customers: &[Customer],
    distances: &DistanceMatrix,
    fleet: &[VehicleType],
    max_routes: usize,
    routes: &[Vec<usize>],
    kinds: &[usize],
    config: &AlnsConfig,
) -> Result<MixedFleetPlan, ConfigError> {
    assert_eq!(routes.len(), kinds.len(), "one kind per route");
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
#[derive(Debug, Clone, PartialEq)]
struct Route {
    kind: usize,
    stops: Vec<usize>,
    /// The most it carries at any point.
    load: i32,
    /// Its distance, and what its lateness costs.
    length: f64,
}

#[derive(Debug, Clone)]
struct State {
    routes: Vec<Route>,
    waiting: Vec<usize>,
}

/// A kind of vehicle as the search reads it.
struct Kind {
    capacity: i32,
    fixed: f64,
    per_distance: f64,
    count: usize,
    /// Which of [`Search::rules`] its routes keep.
    rule: usize,
}

/// Limits that one or more kinds share, and how an insertion is checked under them.
struct Rule {
    limits: RouteLimits,
    checks: InstanceKind,
}

struct Search<'a> {
    customers: &'a [Customer],
    distances: &'a DistanceMatrix,
    kinds: Vec<Kind>,
    rules: Vec<Rule>,
    max_routes: usize,
    soft: bool,
    paired: bool,
    /// What a customer left out costs: more than any plan that serves everyone.
    left_out: f64,
    near: Vec<Vec<usize>>,
    strings: StringRemoval,
    start: State,
}

/// A place for a unit: the route (`None` for one of its own), the positions in it, the kind the
/// route then drives and what the plan costs more.
#[derive(Clone, Copy)]
struct Place {
    route: Option<usize>,
    pos: usize,
    delivery_pos: usize,
    kind: usize,
    cost: f64,
}

impl<'a> Search<'a> {
    fn new(
        customers: &'a [Customer],
        distances: &'a DistanceMatrix,
        fleet: &[VehicleType],
        max_routes: usize,
        routes: &[Vec<usize>],
        kinds: &[usize],
    ) -> Self {
        let paired = has_pairs(customers);
        let mut rules: Vec<Rule> = Vec::new();
        let kinds_read = fleet
            .iter()
            .map(|t| {
                let vehicle = t.vehicle();
                // Only a route with pairs carries less than the sum of its demands, and only
                // there do the limits have to know the capacity.
                let limits = RouteLimits {
                    capacity: paired.then(|| vehicle.capacity()),
                    ..RouteLimits::of(vehicle)
                };
                let rule = rules
                    .iter()
                    .position(|r| r.limits == limits)
                    .unwrap_or_else(|| {
                        let checks = InstanceKind::of(customers, &limits);
                        rules.push(Rule { limits, checks });
                        rules.len() - 1
                    });
                Kind {
                    capacity: vehicle.capacity(),
                    fixed: vehicle.fixed_cost(),
                    per_distance: vehicle.cost_per_distance(),
                    count: t.count().unwrap_or(ENDLESS),
                    rule,
                }
            })
            .collect::<Vec<_>>();
        let dearest = |of: fn(&Kind) -> f64| kinds_read.iter().map(of).fold(0.0, f64::max);
        let (fixed, per_distance) = (dearest(|k| k.fixed), dearest(|k| k.per_distance));
        let alone: f64 = (1..customers.len())
            .map(|c| distances.get(DEPOT, c) + distances.get(c, DEPOT))
            .sum();
        let left_out = 1.0
            + fixed * customers.len() as f64
            + per_distance * (alone + lateness_bound(customers, distances));
        let mut search = Self {
            customers,
            distances,
            kinds: kinds_read,
            rules,
            max_routes,
            soft: has_soft_windows(customers),
            paired,
            left_out,
            near: nearest(distances, customers.len()),
            strings: StringRemoval::new(distances.clone()),
            start: State {
                routes: Vec::new(),
                waiting: Vec::new(),
            },
        };
        let mut served = vec![false; customers.len()];
        for (stops, &kind) in routes.iter().zip(kinds).filter(|(r, _)| !r.is_empty()) {
            for &c in stops {
                served[c] = true;
            }
            let route = search.route(kind, stops.clone());
            search.start.routes.push(route);
        }
        search.start.waiting = (1..customers.len()).filter(|&c| !served[c]).collect();
        search
    }

    fn limits(&self, kind: usize) -> &RouteLimits {
        &self.rules[self.kinds[kind].rule].limits
    }

    /// The priced length of `stops` driven by `kind`.
    fn length(&self, stops: &[usize], limits: &RouteLimits) -> f64 {
        if self.soft {
            return effective_cost(stops, DEPOT, self.distances, self.customers, limits);
        }
        let mut length = 0.0;
        let mut at = DEPOT;
        for &c in stops {
            length += self.distances.get(at, c);
            at = c;
        }
        length + self.distances.get(at, DEPOT)
    }

    fn route(&self, kind: usize, stops: Vec<usize>) -> Route {
        Route {
            kind,
            load: route_peak_load(&stops, self.customers),
            length: self.length(&stops, self.limits(kind)),
            stops,
        }
    }

    /// What a route of `length` costs when `kind` drives it.
    fn price(&self, kind: usize, length: f64) -> f64 {
        self.kinds[kind].fixed + self.kinds[kind].per_distance * length
    }

    /// How many vehicles of each kind `routes` leave.
    fn free(&self, routes: &[Route]) -> Vec<usize> {
        let mut free: Vec<usize> = self.kinds.iter().map(|k| k.count).collect();
        for route in routes.iter().filter(|r| !r.stops.is_empty()) {
            free[route.kind] = free[route.kind].saturating_sub(1);
        }
        free
    }

    /// Whether `kind` may drive `stops`, its capacity aside.
    fn allowed(&self, kind: usize, stops: &[usize]) -> bool {
        route_feasible(
            stops,
            DEPOT,
            self.distances,
            self.customers,
            self.limits(kind),
        )
    }

    /// The cheapest way to put `unit` in `route` (`None`: a route of its own), which may change
    /// to any kind with a vehicle in `free`.
    fn best_place(
        &self,
        route: Option<(usize, &Route)>,
        unit: Unit,
        free: &[usize],
        skip: &mut impl FnMut() -> bool,
    ) -> Option<Place> {
        let own = route.map(|(_, r)| r.kind);
        let stops: &[usize] = route.map_or(&[], |(_, r)| &r.stops);
        let (load, now) = route.map_or((0, 0.0), |(_, r)| (r.load, self.price(r.kind, r.length)));
        // Beside pairs, what a customer adds to the peak is at most its demand.
        let carried = match unit {
            Unit::One(c) => load + self.customers[c].demand(),
            Unit::Pair { pickup, .. } => self.customers[pickup].demand(),
        };
        let mut best: Option<Place> = None;
        for (q, rule) in self.rules.iter().enumerate() {
            let usable = |k: &usize| {
                let kind = &self.kinds[*k];
                kind.rule == q && kind.capacity >= carried && (free[*k] > 0 || own == Some(*k))
            };
            // With pairs a rule is a capacity, so one kind's answer is that of all its kinds.
            let Some(first) = (0..self.kinds.len()).find(usable) else {
                continue;
            };
            let base = match route {
                None => 0.0,
                Some((_, r)) if self.kinds[r.kind].rule == q || !self.soft => r.length,
                Some((_, r)) => self.length(&r.stops, &rule.limits),
            };
            if !base.is_finite() {
                continue;
            }
            let (d, cs, far) = (self.distances, self.customers, f64::INFINITY);
            let slot = match unit {
                Unit::One(c) => {
                    cheapest_position(stops, &rule.limits, rule.checks, c, d, cs, far, &mut *skip)
                        .map(|(pos, more)| (pos, pos, more))
                }
                Unit::Pair { pickup, delivery } => cheapest_pair_in_route(
                    stops,
                    DEPOT,
                    self.kinds[first].capacity,
                    &rule.limits,
                    rule.checks.soft,
                    pickup,
                    delivery,
                    d,
                    cs,
                    far,
                    &mut *skip,
                ),
            };
            let Some((pos, delivery_pos, more)) = slot else {
                continue;
            };
            for kind in (first..self.kinds.len()).filter(usable) {
                let cost = self.price(kind, base + more) - now;
                if best.is_none_or(|b| cost < b.cost) {
                    best = Some(Place {
                        route: route.map(|(r, _)| r),
                        pos,
                        delivery_pos,
                        kind,
                        cost,
                    });
                }
            }
        }
        best
    }
}

impl AlnsProblem for Search<'_> {
    type Solution = State;

    fn initial_solution<R: Rng>(&self, _rng: &mut R) -> State {
        self.start.clone()
    }

    fn cost(&self, state: &State) -> f64 {
        let routes: f64 = state
            .routes
            .iter()
            .map(|r| self.price(r.kind, r.length))
            .sum();
        routes + self.left_out * state.waiting.len() as f64
    }

    fn improve(&self, candidate: State, previous: &State, deadline: &Deadline) -> State {
        Local::new(self, candidate, previous).run(deadline)
    }
}

/// Takes strings of customers out, a pair whole.
struct Ruin<'a>(&'a Search<'a>);

impl DestroyOperator<State> for Ruin<'_> {
    fn name(&self) -> &str {
        "strings"
    }

    fn destroy<R: Rng>(&self, state: &State, _degree: f64, rng: &mut R) -> State {
        let search = self.0;
        let mut stops: Vec<Vec<usize>> = state.routes.iter().map(|r| r.stops.clone()).collect();
        let mut out = search.strings.take_strings(&mut stops, rng);
        if search.paired {
            let mut taken = vec![false; search.customers.len()];
            for &c in &out {
                taken[c] = true;
            }
            for c in out.clone() {
                let customer = &search.customers[c];
                let partner = customer.delivery_index().or(customer.pickup_index());
                if let Some(p) = partner.filter(|&p| !std::mem::replace(&mut taken[p], true)) {
                    for route in &mut stops {
                        route.retain(|&v| v != p);
                    }
                    out.push(p);
                }
            }
        }
        let routes = state
            .routes
            .iter()
            .zip(stops)
            .filter(|(_, left)| !left.is_empty())
            .map(|(before, left)| {
                if before.stops.len() == left.len() {
                    before.clone()
                } else {
                    search.route(before.kind, left)
                }
            })
            .collect();
        out.extend(&state.waiting);
        State {
            routes,
            waiting: out,
        }
    }
}

/// Puts what waits back where it costs least, now and then not seeing a position.
struct Fill<'a>(&'a Search<'a>);

impl RepairOperator<State> for Fill<'_> {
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
        let mut waiting = Vec::new();
        let mut units = units_of(&state.waiting, search.customers);
        draw_order(&mut units, search.customers, search.distances, rng);
        let mut free = search.free(&routes);
        for unit in units {
            if deadline.passed() {
                return None;
            }
            let mut skip = || rng.random_range(0.0..1.0) < BlinkInsertion::BLINK;
            let mut best: Option<Place> = None;
            let own = (routes.len() < search.max_routes).then_some(None);
            for route in routes.iter().enumerate().map(Some).chain(own) {
                let place = search.best_place(route, unit, &free, &mut skip);
                if let Some(place) = place {
                    if best.is_none_or(|b| place.cost < b.cost) {
                        best = Some(place);
                    }
                }
            }
            let Some(place) = best else {
                waiting.extend(unit.customers());
                continue;
            };
            let mut stops = match place.route {
                Some(r) => {
                    free[routes[r].kind] += 1;
                    std::mem::take(&mut routes[r].stops)
                }
                None => Vec::new(),
            };
            match unit {
                Unit::One(c) => stops.insert(place.pos, c),
                Unit::Pair { pickup, delivery } => {
                    // The delivery first: its position counts the route as it stands.
                    stops.insert(place.delivery_pos.min(stops.len()), delivery);
                    stops.insert(place.pos, pickup);
                }
            }
            free[place.kind] -= 1;
            let route = search.route(place.kind, stops);
            match place.route {
                Some(r) => routes[r] = route,
                None => routes.push(route),
            }
        }
        Some(State { routes, waiting })
    }
}

/// A move of the customer at position `i` of its route `r`.
#[derive(Debug, Clone, Copy)]
enum Move {
    /// It goes to position `at` of `s`.
    Relocate { s: usize, at: usize },
    /// It and the customer at position `at` of `s` change places.
    Swap { s: usize, at: usize },
    /// `r` keeps its first `keep` customers and goes on with `s` from `from`; the rest of `r`
    /// follows the first `from` of `s`.
    Tails { s: usize, keep: usize, from: usize },
    /// It gets a route of its own.
    Alone,
    /// `r` ends before it; it and those after it get a route of their own.
    Cut,
}

/// Two routes as a move leaves them: the load and the length of each (`None`: empty).
type Two = [Option<(i32, f64)>; 2];

/// Local search on the routes one iteration changed: customers move, change places, routes change
/// tails and are cut, every move priced with the kinds the two routes would then drive.
struct Local<'s, 'a> {
    search: &'s Search<'a>,
    routes: Vec<Route>,
    waiting: Vec<usize>,
    changed: Vec<bool>,
    /// `at[c]`: the route and position of customer `c`.
    at: Vec<(usize, usize)>,
    /// `loads[r][k]`, `lengths[r][k]`: the demand of the first `k` customers of route `r`, and
    /// the way from the depot to the `k`-th.
    loads: Vec<Vec<i32>>,
    lengths: Vec<Vec<f64>>,
    free: Vec<usize>,
    /// Whether a route has more to keep than the capacity.
    checked: bool,
}

impl<'s, 'a> Local<'s, 'a> {
    fn new(search: &'s Search<'a>, state: State, previous: &State) -> Self {
        let mut started_by = vec![NOWHERE; search.customers.len()];
        for (r, route) in previous.routes.iter().enumerate() {
            started_by[route.stops[0]] = r;
        }
        let changed = state
            .routes
            .iter()
            .map(|route| {
                let r = started_by[route.stops[0]];
                r == NOWHERE || previous.routes[r] != *route
            })
            .collect();
        let checked = search
            .rules
            .iter()
            .any(|rule| route_checks_needed(search.customers, &rule.limits));
        let mut local = Self {
            search,
            changed,
            at: vec![(NOWHERE, 0); search.customers.len()],
            loads: vec![Vec::new(); state.routes.len()],
            lengths: vec![Vec::new(); state.routes.len()],
            free: search.free(&state.routes),
            routes: state.routes,
            waiting: state.waiting,
            checked,
        };
        for r in 0..local.routes.len() {
            local.index(r);
        }
        local
    }

    /// Reads route `r` again after it changed.
    fn index(&mut self, r: usize) {
        let (loads, lengths) = (&mut self.loads[r], &mut self.lengths[r]);
        loads.clear();
        lengths.clear();
        loads.push(0);
        lengths.push(0.0);
        let (mut load, mut length, mut prev) = (0, 0.0, DEPOT);
        for (pos, &c) in self.routes[r].stops.iter().enumerate() {
            self.at[c] = (r, pos);
            load += self.search.customers[c].demand();
            length += self.search.distances.get(prev, c);
            loads.push(load);
            lengths.push(length);
            prev = c;
        }
    }

    /// The stop at position `pos` of route `r`, counted from 1; the depot before and after.
    fn stop(&self, r: usize, pos: usize) -> usize {
        match pos {
            0 => DEPOT,
            _ => self.routes[r].stops.get(pos - 1).copied().unwrap_or(DEPOT),
        }
    }

    fn run(mut self, deadline: &Deadline) -> State {
        let search = self.search;
        // A move between routes is priced by distance, so soft windows leave only the order.
        if !search.soft {
            self.between(deadline);
        }
        for r in 0..self.routes.len() {
            let route = &self.routes[r];
            if !self.changed[r] || route.stops.is_empty() {
                continue;
            }
            let (d, cs, l) = (
                search.distances,
                search.customers,
                search.limits(route.kind),
            );
            let (turned, _) = two_opt_improve_within(&route.stops, DEPOT, d, cs, l, deadline);
            let stops = or_opt_improve_within(&turned, DEPOT, d, cs, l, deadline).0;
            if stops != route.stops {
                self.routes[r] = search.route(route.kind, stops);
            }
        }
        self.routes.retain(|r| !r.stops.is_empty());
        State {
            routes: self.routes,
            waiting: self.waiting,
        }
    }

    /// Takes the best move of each customer of the changed routes, and of every route a move
    /// changes in turn, until none has one.
    fn between(&mut self, deadline: &Deadline) {
        let dearest = self.search.kinds.iter().map(|k| k.per_distance);
        let floor = gain_floor(self.search.distances) * dearest.fold(1.0, f64::max);
        let mut waiting = vec![false; self.search.customers.len()];
        let mut queue = std::collections::VecDeque::new();
        for (route, _) in self.routes.iter().zip(&self.changed).filter(|(_, c)| **c) {
            for &c in &route.stops {
                waiting[c] = true;
                queue.push_back(c);
            }
        }
        while let Some(c) = queue.pop_front() {
            if deadline.passed() {
                break;
            }
            waiting[c] = false;
            let Some((mv, kinds)) = self.best_move(c, floor) else {
                continue;
            };
            let (r, i) = self.at[c];
            let (s, own, other) = self.after(r, i, mv);
            let s = s.unwrap_or_else(|| {
                self.routes.push(Route {
                    kind: kinds[1],
                    stops: Vec::new(),
                    load: 0,
                    length: 0.0,
                });
                self.loads.push(Vec::new());
                self.lengths.push(Vec::new());
                self.changed.push(true);
                self.routes.len() - 1
            });
            // Both vehicles are back before either route takes one: the two may trade.
            for route in [r, s] {
                if !self.routes[route].stops.is_empty() {
                    self.free[self.routes[route].kind] += 1;
                }
            }
            for (route, stops, kind) in [(r, own, kinds[0]), (s, other, kinds[1])] {
                if !stops.is_empty() {
                    self.free[kind] -= 1;
                }
                self.routes[route] = self.search.route(kind, stops);
                self.index(route);
                self.changed[route] = true;
                for &c in &self.routes[route].stops {
                    if !std::mem::replace(&mut waiting[c], true) {
                        queue.push_back(c);
                    }
                }
            }
        }
    }

    /// Route `r` and the other route of `mv` (`None`: a new one) as the move leaves them.
    fn after(&self, r: usize, i: usize, mv: Move) -> (Option<usize>, Vec<usize>, Vec<usize>) {
        let own = &self.routes[r].stops;
        match mv {
            Move::Relocate { s, at } => {
                let (mut own, mut other) = (own.clone(), self.routes[s].stops.clone());
                let c = own.remove(i);
                other.insert(at, c);
                (Some(s), own, other)
            }
            Move::Swap { s, at } => {
                let (mut own, mut other) = (own.clone(), self.routes[s].stops.clone());
                std::mem::swap(&mut own[i], &mut other[at]);
                (Some(s), own, other)
            }
            Move::Tails { s, keep, from } => {
                let other = &self.routes[s].stops;
                (
                    Some(s),
                    [&own[..keep], &other[from..]].concat(),
                    [&other[..from], &own[keep..]].concat(),
                )
            }
            Move::Alone => {
                let mut own = own.clone();
                let c = own.remove(i);
                (None, own, vec![c])
            }
            Move::Cut => (None, own[..i].to_vec(), own[i..].to_vec()),
        }
    }

    /// The cheapest kinds for the two routes of `two`, of those in `free` and the vehicles the
    /// routes drive now, and what the two then cost. `may` says which kinds may drive each.
    fn two_kinds(
        &self,
        r: usize,
        s: Option<usize>,
        two: Two,
        may: impl Fn(usize, usize) -> bool,
    ) -> Option<(f64, [usize; 2])> {
        let kinds = &self.search.kinds;
        let left = |k: usize| {
            self.free[k]
                + usize::from(self.routes[r].kind == k)
                + usize::from(s.is_some_and(|s| self.routes[s].kind == k))
        };
        // The two cheapest kinds of each route: they are enough when both want the last vehicle
        // of one kind.
        let none = (f64::INFINITY, NOWHERE);
        let mut leading = [[none; 2]; 2];
        for (which, route) in two.iter().enumerate() {
            let Some((load, length)) = *route else {
                leading[which][0] = (0.0, NOWHERE);
                continue;
            };
            for (k, kind) in kinds.iter().enumerate() {
                if kind.capacity < load || left(k) == 0 {
                    continue;
                }
                let cost = kind.fixed + kind.per_distance * length;
                let [first, second] = &mut leading[which];
                if cost < second.0 && may(which, k) {
                    *second = (cost, k);
                    if second.0 < first.0 {
                        std::mem::swap(first, second);
                    }
                }
            }
        }
        let [a, b] = leading;
        let clash = a[0].1 != NOWHERE && a[0].1 == b[0].1 && left(a[0].1) < 2;
        let (x, y) = if !clash {
            (a[0], b[0])
        } else if a[1].0 + b[0].0 < a[0].0 + b[1].0 {
            (a[1], b[0])
        } else {
            (a[0], b[1])
        };
        let cost = x.0 + y.0;
        let keep = |k: usize, r: usize| if k == NOWHERE { r } else { k };
        let own = self.routes[r].kind;
        cost.is_finite()
            .then_some((cost, [keep(x.1, own), keep(y.1, own)]))
    }

    /// The move that gains most of those that put `c` next to one of its neighbours in another
    /// route or start a route with it, and the kinds the two routes then drive.
    fn best_move(&self, c: usize, floor: f64) -> Option<(Move, [usize; 2])> {
        let search = self.search;
        let d = |a: usize, b: usize| search.distances.get(a, b);
        let demand = |c: usize| search.customers[c].demand();
        let (r, i) = self.at[c];
        let own = &self.routes[r];
        let size = own.stops.len();
        let load = self.loads[r][size];
        let (prev, next) = (self.stop(r, i), self.stop(r, i + 2));
        let around = d(prev, c) + d(c, next);
        let without = (size > 1).then(|| (load - demand(c), own.length + d(prev, next) - around));
        let own_cost = search.price(own.kind, own.length);

        let mut best = -floor;
        let mut found = None;
        let mut offer = |s: Option<usize>, two: Two, mv: Move| {
            let now = own_cost
                + s.map_or(0.0, |s| {
                    search.price(self.routes[s].kind, self.routes[s].length)
                });
            let Some((cost, kinds)) = self.two_kinds(r, s, two, |_, _| true) else {
                return;
            };
            if cost - now >= best {
                return;
            }
            let (cost, kinds) = if self.checked {
                let (_, own, other) = self.after(r, i, mv);
                let stops = [own, other];
                match self.two_kinds(r, s, two, |which, k| search.allowed(k, &stops[which])) {
                    Some(checked) => checked,
                    None => return,
                }
            } else {
                (cost, kinds)
            };
            if cost - now < best {
                best = cost - now;
                found = Some((mv, kinds));
            }
        };
        let used = self.routes.iter().filter(|r| !r.stops.is_empty()).count();
        if size > 1 && used < search.max_routes {
            offer(
                None,
                [without, Some((demand(c), d(DEPOT, c) + d(c, DEPOT)))],
                Move::Alone,
            );
            if i > 0 {
                let (head, way) = (self.loads[r][i], &self.lengths[r]);
                let front = way[i] + d(prev, DEPOT);
                let back = own.length - way[i + 1] + d(DEPOT, c);
                offer(
                    None,
                    [Some((head, front)), Some((load - head, back))],
                    Move::Cut,
                );
            }
        }
        for &v in &search.near[c] {
            let (s, j) = self.at[v];
            if s == NOWHERE || s == r {
                continue;
            }
            let other = &self.routes[s];
            let other_size = other.stops.len();
            let other_load = self.loads[s][other_size];
            let (before, after) = (self.stop(s, j), self.stop(s, j + 2));

            for (at, more) in [
                (j + 1, d(v, c) + d(c, after) - d(v, after)),
                (j, d(before, c) + d(c, v) - d(before, v)),
            ] {
                let with = Some((other_load + demand(c), other.length + more));
                offer(Some(s), [without, with], Move::Relocate { s, at });
            }

            // `c` takes the place of the customer behind `v`, or of the one ahead of it.
            let places = [
                (j + 1 < other_size).then_some(j + 1),
                (j > 0).then(|| j - 1),
            ];
            for at in places.into_iter().flatten() {
                let w = other.stops[at];
                let change = demand(w) - demand(c);
                let (p, q) = (self.stop(s, at), self.stop(s, at + 2));
                let two = [
                    Some((load + change, own.length + d(prev, w) + d(w, next) - around)),
                    Some((
                        other_load - change,
                        other.length + d(p, c) + d(c, q) - d(p, w) - d(w, q),
                    )),
                ];
                offer(Some(s), two, Move::Swap { s, at });
            }

            // `v` follows `c`, or `c` follows `v`.
            for (keep, from) in [(i + 1, j), (i, j + 1)] {
                // The way from the depot over the first `head` stops of `a` and on along `b`
                // from `tail`.
                let joined = |a: usize, head: usize, b: usize, tail: usize| {
                    let (size_b, length_b) = (self.routes[b].stops.len(), self.routes[b].length);
                    if head == 0 && tail == size_b {
                        return None;
                    }
                    let rest = if tail == size_b {
                        0.0
                    } else {
                        length_b - self.lengths[b][tail + 1]
                    };
                    let length = self.lengths[a][head]
                        + d(self.stop(a, head), self.stop(b, tail + 1))
                        + rest;
                    let load = self.loads[a][head] + self.loads[b][size_b] - self.loads[b][tail];
                    Some((load, length))
                };
                let two = [joined(r, keep, s, from), joined(s, from, r, keep)];
                offer(Some(s), two, Move::Tails { s, keep, from });
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Vehicle;

    fn instance(n: usize) -> (Vec<Customer>, DistanceMatrix) {
        let customers: Vec<Customer> = std::iter::once(Customer::depot(20.0, 20.0))
            .chain((1..=n).map(|i| {
                let (x, y) = ((i * 37 % 41) as f64, (i * 23 % 43) as f64);
                Customer::new(i, x, y, 1 + (i * 7 % 9) as i32, 0.0)
            }))
            .collect();
        let distances = DistanceMatrix::from_customers(&customers);
        (customers, distances)
    }

    fn cost(fleet: &[VehicleType], d: &DistanceMatrix, routes: &[Vec<usize>], k: &[usize]) -> f64 {
        routes
            .iter()
            .zip(k)
            .map(|(r, &k)| {
                let length = crate::local_search::route_distance(r, 0, d);
                fleet[k].vehicle().route_cost(length)
            })
            .sum()
    }

    fn config(seed: u64) -> AlnsConfig {
        AlnsConfig::default()
            .with_max_iterations(400)
            .with_temperature(10.0, 0.99, 0.1)
            .with_seed(seed)
    }

    /// Every customer once, no vehicle overloaded, no kind driven more often than there are, and
    /// never dearer than the start.
    #[test]
    fn keeps_the_fleet_and_never_costs_more() {
        let (customers, d) = instance(40);
        let fleet = [
            VehicleType::new(Vehicle::new(0, 12).with_fixed_cost(10.0), Some(9)),
            VehicleType::new(
                Vehicle::new(1, 30)
                    .with_fixed_cost(40.0)
                    .with_cost_per_distance(1.4),
                Some(4),
            ),
            VehicleType::new(
                Vehicle::new(2, 60)
                    .with_fixed_cost(90.0)
                    .with_cost_per_distance(1.9),
                Some(2),
            ),
        ];
        for seed in 0..4 {
            let plan = mixed_fleet(&customers, &d, &fleet, 14, &[], &[], &config(seed))
                .expect("valid settings");
            assert!(plan.unassigned.is_empty());
            assert!(plan.routes.len() <= 14);
            let mut seen: Vec<usize> = plan.routes.iter().flatten().copied().collect();
            seen.sort_unstable();
            assert_eq!(seen, (1..=40).collect::<Vec<_>>());
            for (k, kind) in fleet.iter().enumerate() {
                let used = plan.kinds.iter().filter(|&&x| x == k).count();
                assert!(used <= kind.count().expect("a count"));
            }
            for (route, &k) in plan.routes.iter().zip(&plan.kinds) {
                assert!(route_peak_load(route, &customers) <= fleet[k].vehicle().capacity());
            }
            let first = cost(&fleet, &d, &plan.routes, &plan.kinds);
            let again = mixed_fleet(
                &customers,
                &d,
                &fleet,
                14,
                &plan.routes,
                &plan.kinds,
                &config(seed + 10),
            )
            .expect("valid settings");
            assert!(cost(&fleet, &d, &again.routes, &again.kinds) <= first + 1e-9);
        }
    }

    /// A pair stays in one route with its pickup first, and no kind is ever loaded past its
    /// capacity on the way.
    #[test]
    fn keeps_pairs_together() {
        let (mut customers, d) = instance(24);
        for i in (1..=24).step_by(3) {
            customers[i] = customers[i].clone().pickup_of(i + 1);
            let (x, y) = (customers[i + 1].x(), customers[i + 1].y());
            customers[i + 1] = Customer::new(i + 1, x, y, 0, 0.0).delivery_of(i);
        }
        let fleet = [
            VehicleType::new(Vehicle::new(0, 10).with_fixed_cost(10.0), Some(5)),
            VehicleType::new(Vehicle::new(1, 25).with_fixed_cost(30.0), None),
        ];
        for seed in 0..4 {
            let plan = mixed_fleet(&customers, &d, &fleet, usize::MAX, &[], &[], &config(seed))
                .expect("valid settings");
            assert!(plan.unassigned.is_empty());
            assert_eq!(plan.routes.iter().map(Vec::len).sum::<usize>(), 24);
            for (route, &k) in plan.routes.iter().zip(&plan.kinds) {
                assert!(crate::evaluation::pairs_ordered(route, &customers));
                assert!(route_peak_load(route, &customers) <= fleet[k].vehicle().capacity());
            }
        }
    }

    /// The lengths, loads and prices the moves are chosen by are those of the routes they leave.
    #[test]
    fn a_move_costs_what_it_says() {
        let (customers, d) = instance(30);
        let fleet = [
            VehicleType::new(Vehicle::new(0, 20).with_fixed_cost(7.0), Some(4)),
            VehicleType::new(
                Vehicle::new(1, 45)
                    .with_fixed_cost(15.0)
                    .with_cost_per_distance(1.3),
                Some(5),
            ),
        ];
        let search = Search::new(&customers, &d, &fleet, usize::MAX, &[], &[]);
        let mut rng = u_numflow::random::create_rng(3);
        let state = Fill(&search).repair(&search.start, &mut rng);
        let empty = State {
            routes: vec![],
            waiting: vec![],
        };
        let mut local = Local::new(&search, state, &empty);
        let total = |routes: &[Route]| -> f64 {
            routes
                .iter()
                .filter(|r| !r.stops.is_empty())
                .map(|r| search.price(r.kind, search.length(&r.stops, search.limits(r.kind))))
                .sum()
        };
        let mut before = total(&local.routes);
        local.between(&Deadline::start(None));
        assert!(total(&local.routes) < before);
        before = total(&local.routes);
        for c in 1..customers.len() {
            assert!(local.best_move(c, 1e-6).is_none(), "customer {c}");
            // Any move at all, however bad: its price is the difference it makes.
            if let Some((mv, kinds)) = local.best_move(c, -1e6) {
                let (r, i) = local.at[c];
                let (s, own, other) = local.after(r, i, mv);
                let mut routes = local.routes.clone();
                routes[r] = search.route(kinds[0], own);
                match s {
                    Some(s) => routes[s] = search.route(kinds[1], other),
                    None => routes.push(search.route(kinds[1], other)),
                }
                assert!(total(&routes) - before > -1e-6, "customer {c}: {mv:?}");
            }
        }
    }
}
