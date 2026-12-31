//! Repair operators for ALNS-based VRP optimization.
//!
//! # Operators
//!
//! - [`GreedyInsertion`] — Inserts each customer at the cheapest position
//! - [`RegretInsertion`] — Inserts the customer with highest regret value first
//! - [`BlinkInsertion`] — Inserts in a drawn order, now and then not seeing a position
//!
//! # Pickup-delivery pairs
//!
//! Either half of a pair alone is not a route, so what a repair places is a unit: a customer, or
//! a pair with its pickup before its delivery. A half that a destroy operator left in a route is
//! taken out with its other half first, and a pair that fits nowhere stays unassigned whole.
//!
//! # Reference
//!
//! Ropke, S. & Pisinger, D. (2006). "An Adaptive Large Neighborhood Search
//! Heuristic for the Pickup and Delivery Problem with Time Windows",
//! *Transportation Science* 40(4), 455-472.

use rand::{Rng, RngExt};
use u_metaheur::alns::RepairOperator;
use u_metaheur::Deadline;

use crate::distance::DistanceMatrix;
use crate::evaluation::{effective_cost, has_pairs, route_feasible, route_peak_load, RouteLimits};
use crate::fleet::{cheapest_pair_in_route, cheapest_position, units_of, InstanceKind, Unit};
use crate::models::Customer;

use super::destroy::remove_customer;
use super::solution_repr::RoutingSolution;

/// What every insertion of one repair is judged by: the instance, the vehicle's capacity and
/// limits, the price of opening a route, and what the instance says about how a position is
/// checked (read once -- each is a scan of every customer).
struct Context<'a> {
    distances: &'a DistanceMatrix,
    customers: &'a [Customer],
    capacity: i32,
    limits: &'a RouteLimits,
    kind: InstanceKind,
    route_cost: f64,
}

impl Context<'_> {
    /// What the customers of `route` ask for together.
    fn load(&self, route: &[usize]) -> i32 {
        route.iter().map(|&c| self.customers[c].demand()).sum()
    }

    /// The cheapest position of `unit` in `route`, whose customers ask for `load` together, among
    /// those for which `skip` answers `false`.
    fn in_route(
        &self,
        route: &[usize],
        load: i32,
        unit: Unit,
        skip: impl FnMut() -> bool,
    ) -> Option<Slot> {
        match unit {
            Unit::One(customer_id) => {
                if load + self.customers[customer_id].demand() > self.capacity {
                    return None;
                }
                cheapest_position(
                    route,
                    self.limits,
                    self.kind,
                    customer_id,
                    self.distances,
                    self.customers,
                    f64::INFINITY,
                    skip,
                )
                .map(|(pos, cost)| Slot {
                    pos,
                    delivery_pos: pos,
                    cost,
                })
            }
            Unit::Pair { pickup, delivery } => cheapest_pair_in_route(
                route,
                0,
                self.capacity,
                self.limits,
                self.kind.soft,
                pickup,
                delivery,
                self.distances,
                self.customers,
                f64::INFINITY,
                skip,
            )
            .map(|(pos, delivery_pos, cost)| Slot {
                pos,
                delivery_pos,
                cost,
            }),
        }
    }

    /// Whether a route of this one customer reaches it on time and within the vehicle's limits.
    /// Always true with no window and no limit.
    fn open_route(&self, customer_id: usize) -> bool {
        !self.kind.constrained
            || route_feasible(
                &[customer_id],
                0,
                self.distances,
                self.customers,
                self.limits,
            )
    }

    /// What opening a route for `unit` alone costs, or `None` when that route is not allowed.
    fn new_route_cost(&self, unit: Unit) -> Option<f64> {
        match unit {
            Unit::One(customer_id) => self.customer_route_cost(customer_id),
            Unit::Pair { pickup, delivery } => {
                let route = [pickup, delivery];
                if route_peak_load(&route, self.customers) > self.capacity {
                    return None;
                }
                let cost = effective_cost(&route, 0, self.distances, self.customers, self.limits);
                cost.is_finite().then_some(self.route_cost + cost)
            }
        }
    }

    /// What opening a route for `customer_id` alone costs: `route_cost` (the vehicle's fixed cost
    /// in distance units) plus the round trip, or `None` when even that route breaks a time
    /// window or a limit.
    fn customer_route_cost(&self, customer_id: usize) -> Option<f64> {
        if self.kind.soft {
            // A route of its own is late where the customer cannot be reached in time, and that
            // costs.
            let alone = effective_cost(
                &[customer_id],
                0,
                self.distances,
                self.customers,
                self.limits,
            );
            return alone.is_finite().then_some(self.route_cost + alone);
        }
        self.open_route(customer_id).then(|| {
            self.route_cost
                + self.distances.get(0, customer_id)
                + self.distances.get(customer_id, 0)
        })
    }
}

/// The units (customers, or pickup-delivery pairs) a repair still has to place, each with its cheapest insertion into every route
/// and the cost of a route of its own.
///
/// Placing a unit changes one route, so only that route's column is computed again: a
/// repair that re-priced every route for every unit after each placement spent most of its
/// time on routes that had not changed (O(u²·n) for `u` units over `n` customers, now O(u·n + u²·L)
/// with `L` the length of a route). What each unit's `k` cheapest choices are is kept the same
/// way: reading them from the whole row before every placement costs more than the pricing itself
/// once a plan has many routes.
struct Pending {
    units: Vec<Unit>,
    /// `table[u][r]`: the cheapest place of `units[u]` in route `r`.
    table: Vec<Vec<Option<Slot>>>,
    /// `fresh[u]`: what a route of its own costs `units[u]`.
    fresh: Vec<Option<f64>>,
    /// `leading[u]`: the `k` cheapest choices of `units[u]` -- an existing route or
    /// [`NEW_ROUTE`] -- by cost, equal costs by route (a new route last).
    leading: Vec<Vec<Choice>>,
    /// How many choices `leading` keeps per customer.
    k: usize,
}

/// A place in a route: the position of a customer, or of a pickup and its delivery (both counted
/// in the route as it stands; a customer alone has them equal), and what it costs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Slot {
    pos: usize,
    delivery_pos: usize,
    cost: f64,
}

/// One way to place a unit: the route ([`NEW_ROUTE`] for one of its own), the place in it and
/// what it costs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choice {
    route: usize,
    pos: usize,
    delivery_pos: usize,
    cost: f64,
}

impl Choice {
    /// `slot` of route `route`.
    fn at(route: usize, slot: Slot) -> Self {
        Self {
            route,
            pos: slot.pos,
            delivery_pos: slot.delivery_pos,
            cost: slot.cost,
        }
    }

    /// A route of its own, at `cost`.
    fn new_route(cost: f64) -> Self {
        Self {
            route: NEW_ROUTE,
            pos: 0,
            delivery_pos: 0,
            cost,
        }
    }

    /// Whether this one ranks ahead of `other`: cheaper, or as cheap on an earlier route.
    fn before(&self, other: &Self) -> bool {
        self.cost < other.cost || (self.cost == other.cost && self.route < other.route)
    }
}

/// Puts `choice` in its place among `leading`, which holds at most `k` and stays in order.
fn rank(leading: &mut Vec<Choice>, choice: Choice, k: usize) {
    if leading.len() == k && leading.last().is_some_and(|last| !choice.before(last)) {
        return;
    }
    let at = leading.partition_point(|held| held.before(&choice));
    leading.insert(at, choice);
    leading.truncate(k);
}

/// The `k` cheapest choices of one unit, read from its whole row.
fn leading_choices(row: &[Option<Slot>], fresh: Option<f64>, k: usize) -> Vec<Choice> {
    let mut leading = Vec::new();
    for (route, entry) in row.iter().enumerate() {
        if let Some(slot) = *entry {
            rank(&mut leading, Choice::at(route, slot), k);
        }
    }
    if let Some(cost) = fresh {
        rank(&mut leading, Choice::new_route(cost), k);
    }
    leading
}

impl Pending {
    /// Prices every one of `units` against `routes`, keeping the `k` cheapest choices of each;
    /// `None` when `deadline` passes first.
    fn new(
        units: Vec<Unit>,
        k: usize,
        routes: &[Vec<usize>],
        cx: &Context<'_>,
        deadline: &Deadline,
    ) -> Option<Self> {
        let mut table = Vec::with_capacity(units.len());
        let mut fresh = Vec::with_capacity(units.len());
        let mut leading = Vec::with_capacity(units.len());
        let loads: Vec<i32> = routes.iter().map(|r| cx.load(r)).collect();
        for &unit in &units {
            if deadline.passed() {
                return None;
            }
            let row: Vec<_> = routes
                .iter()
                .zip(&loads)
                .map(|(r, &load)| cx.in_route(r, load, unit, || false))
                .collect();
            let alone = cx.new_route_cost(unit);
            leading.push(leading_choices(&row, alone, k));
            table.push(row);
            fresh.push(alone);
        }
        Some(Self {
            units,
            table,
            fresh,
            leading,
            k,
        })
    }

    fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// Takes unit `u` out (the others keep their order); returns it.
    fn remove(&mut self, u: usize) -> Unit {
        self.table.remove(u);
        self.fresh.remove(u);
        self.leading.remove(u);
        self.units.remove(u)
    }

    /// Prices every unit against route `r`, which has changed -- or is the new route after
    /// the last one. `false` when `deadline` passes first.
    fn refresh(
        &mut self,
        r: usize,
        route: &[usize],
        cx: &Context<'_>,
        deadline: &Deadline,
    ) -> bool {
        let load = cx.load(route);
        for u in 0..self.units.len() {
            if deadline.passed() {
                return false;
            }
            let entry = cx.in_route(route, load, self.units[u], || false);
            if r < self.table[u].len() {
                self.table[u][r] = entry;
            } else {
                self.table[u].push(entry);
            }
            if self.leading[u].iter().any(|held| held.route == r) {
                // A choice that led has changed: one that did not lead may now.
                self.leading[u] = leading_choices(&self.table[u], self.fresh[u], self.k);
            } else if let Some(slot) = entry {
                rank(&mut self.leading[u], Choice::at(r, slot), self.k);
            }
        }
        true
    }
}

/// What there is to place in `sol`, whose unassigned customers are taken out: every customer
/// alone when the instance has no pairs, and otherwise its pairs whole -- the other half of one
/// that a destroy operator split comes out of its route too.
fn take_units(sol: &mut RoutingSolution, customers: &[Customer]) -> Vec<Unit> {
    let mut unassigned = std::mem::take(sol.unassigned_mut());
    if has_pairs(customers) {
        for c in unassigned.clone() {
            let partner = customers[c]
                .delivery_index()
                .or(customers[c].pickup_index());
            if let Some(partner) = partner {
                if !unassigned.contains(&partner) && remove_customer(sol, partner) {
                    unassigned.push(partner);
                }
            }
        }
        sol.remove_empty_routes();
    }
    units_of(&unassigned, customers)
}

/// Places every unit of `sol`'s unassigned customers, the one `pick` chooses next from what is
/// pending, as `(unit, choice)`, at that choice. With nothing to choose, the first unit opens a
/// route when it may, or stays unassigned. `None` when `deadline` passes first.
fn place_all(
    solution: &RoutingSolution,
    cx: &Context<'_>,
    k: usize,
    deadline: &Deadline,
    pick: impl Fn(&Pending) -> Option<(usize, Choice)>,
) -> Option<RoutingSolution> {
    let mut sol = solution.clone();
    let units = take_units(&mut sol, cx.customers);
    let mut pending = Pending::new(units, k, sol.routes(), cx, deadline)?;

    while !pending.is_empty() {
        if deadline.passed() {
            return None;
        }
        let changed = match pick(&pending) {
            Some((u, choice)) => {
                let unit = pending.remove(u);
                Some(place(&mut sol, choice, unit))
            }
            None => match pending.remove(0) {
                Unit::One(cid) if cx.open_route(cid) => {
                    sol.routes_mut().push(vec![cid]);
                    Some(sol.routes().len() - 1)
                }
                // A pair that may have a route of its own had that choice.
                unit => {
                    sol.unassigned_mut().extend(unit.customers());
                    None
                }
            },
        };
        if let Some(r) = changed {
            if !pending.refresh(r, &sol.routes()[r], cx, deadline) {
                return None;
            }
        }
    }

    sol.recalculate(cx.distances, cx.customers);
    Some(sol)
}

/// The route index that stands for a new route in a candidate.
const NEW_ROUTE: usize = usize::MAX;

/// Puts `unit` where `choice` says, or on a new route of its own; returns the route it is on.
fn place(sol: &mut RoutingSolution, choice: Choice, unit: Unit) -> usize {
    if choice.route == NEW_ROUTE {
        sol.routes_mut().push(unit.customers().collect());
        return sol.routes().len() - 1;
    }
    let route = &mut sol.routes_mut()[choice.route];
    match unit {
        Unit::One(cid) => route.insert(choice.pos, cid),
        Unit::Pair { pickup, delivery } => {
            // The delivery first: its position counts the route as it stands.
            route.insert(choice.delivery_pos, delivery);
            route.insert(choice.pos, pickup);
        }
    }
    choice.route
}

/// Greedy insertion: inserts each unassigned customer at its cheapest position.
///
/// Iteratively selects the unassigned customer with the lowest insertion cost
/// and places it at the best position. Creates new routes when needed.
///
/// # Examples
///
/// ```
/// use u_routing::models::Customer;
/// use u_routing::distance::DistanceMatrix;
/// use u_routing::alns::{RoutingSolution, repair::GreedyInsertion};
/// use u_metaheur::alns::RepairOperator;
///
/// let cust = vec![
///     Customer::depot(0.0, 0.0),
///     Customer::new(1, 1.0, 0.0, 10, 0.0),
///     Customer::new(2, 2.0, 0.0, 10, 0.0),
/// ];
/// let dm = DistanceMatrix::from_customers(&cust);
/// let sol = RoutingSolution::new(vec![vec![1]], vec![2], &cust, &dm);
///
/// let op = GreedyInsertion::new(dm, cust, 100);
/// let mut rng = u_numflow::random::create_rng(42);
/// let repaired = op.repair(&sol, &mut rng);
/// assert!(repaired.unassigned().is_empty());
/// ```
pub struct GreedyInsertion {
    limits: RouteLimits,
    kind: InstanceKind,
    distances: DistanceMatrix,
    customers: Vec<Customer>,
    capacity: i32,
    route_cost: f64,
}

impl GreedyInsertion {
    /// Creates a new greedy insertion operator.
    pub fn new(distances: DistanceMatrix, customers: Vec<Customer>, capacity: i32) -> Self {
        let kind = InstanceKind::of(&customers, &RouteLimits::NONE);
        Self {
            distances,
            customers,
            capacity,
            limits: RouteLimits::NONE,
            kind,
            route_cost: 0.0,
        }
    }

    /// Inserts only where the route keeps the vehicle's distance and duration
    /// limits (none by default).
    pub fn with_limits(mut self, limits: RouteLimits) -> Self {
        self.kind = InstanceKind::of(&self.customers, &limits);
        self.limits = limits;
        self
    }

    /// The cost of opening a route, in distance units (a vehicle's
    /// [`fixed_cost_in_distance`](crate::models::Vehicle::fixed_cost_in_distance);
    /// 0 by default). A new route is a candidate like any insertion, priced
    /// at this plus its round trip.
    pub fn with_route_cost(mut self, route_cost: f64) -> Self {
        self.route_cost = route_cost;
        self
    }
}

impl RepairOperator<RoutingSolution> for GreedyInsertion {
    fn name(&self) -> &str {
        "greedy_insertion"
    }

    fn repair<R: Rng>(&self, solution: &RoutingSolution, rng: &mut R) -> RoutingSolution {
        self.repair_within(solution, rng, &Deadline::start(None))
            .expect("a repair with no deadline completes")
    }

    /// Stops as soon as `deadline` passes: one repair over a large instance takes longer than
    /// a short budget, and the runner can only look between iterations.
    fn repair_within<R: Rng>(
        &self,
        solution: &RoutingSolution,
        _rng: &mut R,
        deadline: &Deadline,
    ) -> Option<RoutingSolution> {
        let cx = Context {
            distances: &self.distances,
            customers: &self.customers,
            capacity: self.capacity,
            limits: &self.limits,
            kind: self.kind,
            route_cost: self.route_cost,
        };
        place_all(solution, &cx, 1, deadline, |pending| {
            // The cheapest choice of any unit (a route of its own is one, at its price); the
            // first unit among equals.
            let mut best: Option<(usize, Choice)> = None;
            for (u, choices) in pending.leading.iter().enumerate() {
                if let Some(&choice) = choices.first() {
                    if best.is_none_or(|(_, b)| choice.cost < b.cost) {
                        best = Some((u, choice));
                    }
                }
            }
            best
        })
    }
}

/// Regret-k insertion: prioritizes customers with the highest regret value.
///
/// Regret-k is defined as the difference between the k-th best and the best
/// insertion cost. Customers with high regret have fewer good alternatives
/// and should be inserted first.
///
/// Uses k=2 (regret-2) by default.
pub struct RegretInsertion {
    limits: RouteLimits,
    kind: InstanceKind,
    distances: DistanceMatrix,
    customers: Vec<Customer>,
    capacity: i32,
    k: usize,
    route_cost: f64,
}

impl RegretInsertion {
    /// Creates a new regret-k insertion operator with k=2.
    pub fn new(distances: DistanceMatrix, customers: Vec<Customer>, capacity: i32) -> Self {
        let kind = InstanceKind::of(&customers, &RouteLimits::NONE);
        Self {
            distances,
            customers,
            capacity,
            k: 2,
            limits: RouteLimits::NONE,
            kind,
            route_cost: 0.0,
        }
    }

    /// The cost of opening a route, as [`GreedyInsertion::with_route_cost`].
    pub fn with_route_cost(mut self, route_cost: f64) -> Self {
        self.route_cost = route_cost;
        self
    }

    /// Inserts only where the route keeps the vehicle's distance and duration
    /// limits (none by default).
    pub fn with_limits(mut self, limits: RouteLimits) -> Self {
        self.kind = InstanceKind::of(&self.customers, &limits);
        self.limits = limits;
        self
    }

    /// Creates a regret insertion operator with custom k.
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k.max(2);
        self
    }
}

impl RepairOperator<RoutingSolution> for RegretInsertion {
    fn name(&self) -> &str {
        "regret_insertion"
    }

    fn repair<R: Rng>(&self, solution: &RoutingSolution, rng: &mut R) -> RoutingSolution {
        self.repair_within(solution, rng, &Deadline::start(None))
            .expect("a repair with no deadline completes")
    }

    /// Stops as soon as `deadline` passes, as [`GreedyInsertion::repair_within`].
    fn repair_within<R: Rng>(
        &self,
        solution: &RoutingSolution,
        _rng: &mut R,
        deadline: &Deadline,
    ) -> Option<RoutingSolution> {
        let cx = Context {
            distances: &self.distances,
            customers: &self.customers,
            capacity: self.capacity,
            limits: &self.limits,
            kind: self.kind,
            route_cost: self.route_cost,
        };
        place_all(solution, &cx, self.k, deadline, |pending| {
            let mut best: Option<(usize, Choice)> = None;
            let mut best_regret = f64::NEG_INFINITY;
            for (u, choices) in pending.leading.iter().enumerate() {
                // The unit's cheapest choices, a route of its own among them at its price.
                let Some(&cheapest) = choices.first() else {
                    continue;
                };
                // Regret = sum of differences between k-th best and best
                let regret: f64 = choices
                    .iter()
                    .skip(1)
                    .take(self.k - 1)
                    .map(|c| c.cost - cheapest.cost)
                    .sum();
                // If fewer than k routes available, use large regret (prioritize)
                let regret = if choices.len() < self.k {
                    regret + f64::MAX / 2.0
                } else {
                    regret
                };
                if regret > best_regret {
                    best_regret = regret;
                    best = Some((u, cheapest));
                }
            }
            best
        })
    }
}

/// Insertion with blinks: places the customers one after another, each at its
/// cheapest position, now and then not seeing one (Christiaens & Vanden Berghe
/// 2020).
///
/// The order is drawn for each repair -- at random, by demand (largest first),
/// from the farthest from the depot or from the nearest -- and every position
/// is passed over with probability 0.01. The other two repairs always build
/// the same plan from the same gaps; this one usually takes the best position
/// too, but not always the same. A pickup-delivery pair is placed whole and
/// ordered by its pickup, and a blink passes over a position of the pickup. A
/// route opens only for a customer that fits in none.
///
/// # Complexity
///
/// O(u·n) positions for `u` customers over `n`: a customer is priced once, when
/// its turn comes.
///
/// # Reference
///
/// Christiaens, J. & Vanden Berghe, G. (2020). "Slack Induction by String
/// Removals for Vehicle Routing Problems", *Transportation Science* 54(2),
/// 417-433.
pub struct BlinkInsertion {
    limits: RouteLimits,
    kind: InstanceKind,
    distances: DistanceMatrix,
    customers: Vec<Customer>,
    capacity: i32,
    route_cost: f64,
    max_routes: usize,
}

impl BlinkInsertion {
    /// How often a position is not seen.
    pub(super) const BLINK: f64 = 0.01;

    /// Creates a new insertion operator with blinks.
    pub fn new(distances: DistanceMatrix, customers: Vec<Customer>, capacity: i32) -> Self {
        let kind = InstanceKind::of(&customers, &RouteLimits::NONE);
        Self {
            distances,
            customers,
            capacity,
            limits: RouteLimits::NONE,
            kind,
            route_cost: 0.0,
            max_routes: usize::MAX,
        }
    }

    /// Inserts only where the route keeps the vehicle's distance and duration
    /// limits (none by default).
    pub fn with_limits(mut self, limits: RouteLimits) -> Self {
        self.kind = InstanceKind::of(&self.customers, &limits);
        self.limits = limits;
        self
    }

    /// The cost of opening a route, as [`GreedyInsertion::with_route_cost`]. It is counted, but a route
    /// opens only for a customer that fits in none, whatever this is.
    pub fn with_route_cost(mut self, route_cost: f64) -> Self {
        self.route_cost = route_cost;
        self
    }

    /// Opens a route only while the plan has fewer than this many: then a customer that fits in
    /// none stays unassigned. No limit by default.
    pub fn with_max_routes(mut self, max_routes: usize) -> Self {
        self.max_routes = max_routes;
        self
    }
}

/// Puts `units` in the order they are placed in: at random 4 times in 11, by demand 4, from
/// the farthest 2, from the nearest 1.
pub(super) fn draw_order<R: Rng>(
    units: &mut [Unit],
    customers: &[Customer],
    distances: &DistanceMatrix,
    rng: &mut R,
) {
    let first = |unit: &Unit| match *unit {
        Unit::One(c) | Unit::Pair { pickup: c, .. } => c,
    };
    let demand = |unit: &Unit| customers[first(unit)].demand();
    let reach = |unit: &Unit| distances.get(0, first(unit));
    match rng.random_range(0..11u64) {
        0..4 => {
            for last in (1..units.len()).rev() {
                units.swap(last, rng.random_range(0..=last as u64) as usize);
            }
        }
        4..8 => units.sort_by_key(|unit| std::cmp::Reverse(demand(unit))),
        8..10 => units.sort_by(|a, b| reach(b).total_cmp(&reach(a))),
        _ => units.sort_by(|a, b| reach(a).total_cmp(&reach(b))),
    }
}

impl RepairOperator<RoutingSolution> for BlinkInsertion {
    fn name(&self) -> &str {
        "blink_insertion"
    }

    fn repair<R: Rng>(&self, solution: &RoutingSolution, rng: &mut R) -> RoutingSolution {
        self.repair_within(solution, rng, &Deadline::start(None))
            .expect("a repair with no deadline completes")
    }

    /// Stops as soon as `deadline` passes, as [`GreedyInsertion::repair_within`].
    fn repair_within<R: Rng>(
        &self,
        solution: &RoutingSolution,
        rng: &mut R,
        deadline: &Deadline,
    ) -> Option<RoutingSolution> {
        let cx = Context {
            distances: &self.distances,
            customers: &self.customers,
            capacity: self.capacity,
            limits: &self.limits,
            kind: self.kind,
            route_cost: self.route_cost,
        };
        let mut sol = solution.clone();
        let mut units = take_units(&mut sol, &self.customers);
        draw_order(&mut units, &self.customers, &self.distances, rng);
        sol.remove_empty_routes();
        let mut loads: Vec<i32> = sol.routes().iter().map(|r| cx.load(r)).collect();

        for unit in units {
            if deadline.passed() {
                return None;
            }
            let mut best: Option<Choice> = None;
            for (r, route) in sol.routes().iter().enumerate() {
                let slot = cx.in_route(route, loads[r], unit, || {
                    rng.random_range(0.0..1.0) < Self::BLINK
                });
                if let Some(choice) = slot.map(|slot| Choice::at(r, slot)) {
                    if best.is_none_or(|b| choice.before(&b)) {
                        best = Some(choice);
                    }
                }
            }
            if best.is_none() && loads.len() < self.max_routes {
                best = cx.new_route_cost(unit).map(Choice::new_route);
            }
            match best {
                Some(choice) => {
                    let r = place(&mut sol, choice, unit);
                    let load: i32 = unit.customers().map(|c| self.customers[c].demand()).sum();
                    if r < loads.len() {
                        loads[r] += load;
                    } else {
                        loads.push(load);
                    }
                }
                None => sol.unassigned_mut().extend(unit.customers()),
            }
        }

        sol.recalculate(&self.distances, &self.customers);
        Some(sol)
    }
}

/// The cheapest insertion of `customer_id` across `routes` of one capacity (what a repair tracks
/// per route, as one answer).
#[cfg(test)]
fn best_insertion(
    routes: &[Vec<usize>],
    customer_id: usize,
    distances: &DistanceMatrix,
    customers: &[Customer],
    capacity: i32,
    limits: &RouteLimits,
) -> Option<(usize, usize, f64)> {
    crate::fleet::cheapest_insertion(
        routes,
        |_| capacity,
        |_| *limits,
        customer_id,
        distances,
        customers,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (Vec<Customer>, DistanceMatrix) {
        let customers = vec![
            Customer::depot(0.0, 0.0),
            Customer::new(1, 1.0, 0.0, 10, 0.0),
            Customer::new(2, 2.0, 0.0, 10, 0.0),
            Customer::new(3, 3.0, 0.0, 10, 0.0),
            Customer::new(4, 4.0, 0.0, 10, 0.0),
        ];
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    /// Through a whole repair, the choices kept per customer are the first `k` of its row read
    /// and sorted afresh -- equal costs by route, a route of its own last -- whichever route
    /// changed and whatever its new price.
    #[test]
    fn the_leading_choices_are_the_first_of_the_sorted_row() {
        use rand::RngExt;
        let mut rng = u_numflow::random::create_rng(7);
        let mut ties = 0;
        for round in 0..60 {
            let n = 24;
            // A coarse grid, so that equal costs occur.
            let mut customers = vec![Customer::depot(0.0, 0.0)];
            for id in 1..=n {
                let (x, y) = (rng.random_range(0..5u32), rng.random_range(0..5u32));
                let demand = rng.random_range(1..9u32) as i32;
                customers.push(Customer::new(id, x as f64, y as f64, demand, 0.0));
            }
            let dm = DistanceMatrix::from_customers(&customers);
            let cx = Context {
                distances: &dm,
                customers: &customers,
                capacity: 20,
                limits: &RouteLimits::NONE,
                kind: InstanceKind::of(&customers, &RouteLimits::NONE),
                route_cost: if round % 2 == 0 { 0.0 } else { 3.0 },
            };
            let mut routes: Vec<Vec<usize>> = (0..6).map(|r| vec![2 * r + 1, 2 * r + 2]).collect();
            let k = 1 + round % 4;
            let deadline = Deadline::start(None);
            let mut pending = Pending::new(
                (13..=n).map(Unit::One).collect(),
                k,
                &routes,
                &cx,
                &deadline,
            )
            .expect("no deadline");
            while !pending.is_empty() {
                for u in 0..pending.units.len() {
                    let unit = pending.units[u];
                    let mut row: Vec<(f64, usize, usize)> = routes
                        .iter()
                        .enumerate()
                        .filter_map(|(r, route)| {
                            let slot = cx.in_route(route, cx.load(route), unit, || false)?;
                            Some((slot.cost, r, slot.pos))
                        })
                        .collect();
                    row.extend(cx.new_route_cost(unit).map(|cost| (cost, NEW_ROUTE, 0)));
                    row.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite costs"));
                    ties += row.windows(2).filter(|w| w[0].0 == w[1].0).count();
                    row.truncate(k);
                    let kept: Vec<_> = pending.leading[u]
                        .iter()
                        .map(|c| (c.cost, c.route, c.pos))
                        .collect();
                    assert_eq!(kept, row, "round {round}, {unit:?}");
                }
                // Any customer to any of its choices: a repair's own order is one of many.
                let u = rng.random_range(0..pending.units.len() as u64) as usize;
                let at = rng.random_range(0..pending.leading[u].len() as u64) as usize;
                let choice = pending.leading[u][at];
                let Unit::One(cid) = pending.remove(u) else {
                    unreachable!("no pairs in this instance");
                };
                let r = if choice.route == NEW_ROUTE {
                    routes.push(vec![cid]);
                    routes.len() - 1
                } else {
                    routes[choice.route].insert(choice.pos, cid);
                    choice.route
                };
                assert!(pending.refresh(r, &routes[r], &cx, &deadline));
            }
        }
        assert!(ties > 100, "the instances must produce equal costs: {ties}");
    }

    #[test]
    fn test_greedy_inserts_all() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1]], vec![2, 3, 4], &cust, &dm);
        let op = GreedyInsertion::new(dm.clone(), cust.clone(), 100);
        let mut rng = u_numflow::random::create_rng(42);
        let repaired = op.repair(&sol, &mut rng);
        assert!(repaired.unassigned().is_empty());
        let total: usize = repaired.routes().iter().map(|r| r.len()).sum();
        assert_eq!(total, 4);
    }

    #[test]
    fn test_greedy_creates_new_route_when_full() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1, 2]], vec![3, 4], &cust, &dm);
        let op = GreedyInsertion::new(dm.clone(), cust.clone(), 20); // cap 20, demand 10 each
        let mut rng = u_numflow::random::create_rng(42);
        let repaired = op.repair(&sol, &mut rng);
        assert!(repaired.unassigned().is_empty());
        assert!(repaired.num_routes() >= 2);
    }

    #[test]
    fn test_regret_inserts_all() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1]], vec![2, 3, 4], &cust, &dm);
        let op = RegretInsertion::new(dm.clone(), cust.clone(), 100);
        let mut rng = u_numflow::random::create_rng(42);
        let repaired = op.repair(&sol, &mut rng);
        assert!(repaired.unassigned().is_empty());
        let total: usize = repaired.routes().iter().map(|r| r.len()).sum();
        assert_eq!(total, 4);
    }

    #[test]
    fn test_regret_prioritizes_constrained_customers() {
        let (cust, dm) = setup();
        // Two routes, both nearly full — regret should prioritize customers
        // with fewer insertion options
        let sol = RoutingSolution::new(vec![vec![1], vec![2]], vec![3, 4], &cust, &dm);
        let op = RegretInsertion::new(dm.clone(), cust.clone(), 20);
        let mut rng = u_numflow::random::create_rng(42);
        let repaired = op.repair(&sol, &mut rng);
        assert!(repaired.unassigned().is_empty());
    }

    #[test]
    fn test_best_insertion_position() {
        let (cust, dm) = setup();
        // Route [1, 3], insert 2 — best position should be between 1 and 3
        let routes = vec![vec![1, 3]];
        let result = best_insertion(&routes, 2, &dm, &cust, 100, &RouteLimits::NONE);
        assert!(result.is_some());
        let (ri, pos, _cost) = result.expect("should find insertion");
        assert_eq!(ri, 0);
        assert_eq!(pos, 1); // between 1 and 3
    }

    /// A repair whose deadline has passed gives up (the runner drops the candidate); with no
    /// deadline it completes.
    #[test]
    fn a_spent_deadline_cuts_a_repair_short() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1]], vec![2, 3, 4], &cust, &dm);
        let mut rng = u_numflow::random::create_rng(42);
        let spent = Deadline::start(Some(0));
        let greedy = GreedyInsertion::new(dm.clone(), cust.clone(), 100);
        let regret = RegretInsertion::new(dm.clone(), cust.clone(), 100);
        let blink = BlinkInsertion::new(dm.clone(), cust.clone(), 100);
        assert!(blink.repair_within(&sol, &mut rng, &spent).is_none());
        assert!(greedy.repair_within(&sol, &mut rng, &spent).is_none());
        assert!(regret.repair_within(&sol, &mut rng, &spent).is_none());
        let open = Deadline::start(None);
        for repaired in [
            greedy.repair_within(&sol, &mut rng, &open),
            regret.repair_within(&sol, &mut rng, &open),
            blink.repair_within(&sol, &mut rng, &open),
        ] {
            assert!(repaired.expect("no deadline").unassigned().is_empty());
        }
    }

    /// The repair as it was written first: after every placement it prices every pending
    /// customer against every route again. The cached repair must place exactly the same.
    fn plain_repair(
        solution: &RoutingSolution,
        distances: &DistanceMatrix,
        customers: &[Customer],
        capacity: i32,
        limits: &RouteLimits,
        regret: bool,
    ) -> RoutingSolution {
        let mut sol = solution.clone();
        let mut units = take_units(&mut sol, customers);
        let cx = Context {
            distances,
            customers,
            capacity,
            limits,
            kind: InstanceKind::of(customers, limits),
            route_cost: 0.0,
        };
        while !units.is_empty() {
            let mut best: (f64, usize, Option<Choice>) = (f64::NEG_INFINITY, 0, None);
            let mut best_cost = f64::INFINITY;
            for (u, &unit) in units.iter().enumerate() {
                let mut costs: Vec<Choice> = Vec::new();
                for (ri, route) in sol.routes().iter().enumerate() {
                    if let Some(slot) = cx.in_route(route, cx.load(route), unit, || false) {
                        costs.push(Choice::at(ri, slot));
                    }
                }
                if let Some(cost) = cx.new_route_cost(unit) {
                    costs.push(Choice {
                        route: NEW_ROUTE,
                        pos: 0,
                        delivery_pos: 0,
                        cost,
                    });
                }
                if regret {
                    costs.sort_by(|a, b| a.cost.partial_cmp(&b.cost).expect("no NaN"));
                    if costs.is_empty() {
                        continue;
                    }
                    let first = costs[0].cost;
                    let mut score: f64 = costs.iter().skip(1).take(1).map(|c| c.cost - first).sum();
                    if costs.len() < 2 {
                        score += f64::MAX / 2.0;
                    }
                    if score > best.0 {
                        best = (score, u, Some(costs[0]));
                    }
                } else {
                    // Existing routes first (the first of equal cost), then a route of its own:
                    // the order they were collected in.
                    for &choice in &costs {
                        if choice.cost < best_cost {
                            best_cost = choice.cost;
                            best = (0.0, u, Some(choice));
                        }
                    }
                }
            }
            match best.2 {
                None => match units.remove(0) {
                    Unit::One(cid) if cx.open_route(cid) => sol.routes_mut().push(vec![cid]),
                    unit => sol.unassigned_mut().extend(unit.customers()),
                },
                Some(choice) => {
                    let unit = units.remove(best.1);
                    place(&mut sol, choice, unit);
                }
            }
        }
        sol.recalculate(distances, customers);
        sol
    }

    /// Customers on a plane with demands, and (in some instances) hard windows and a distance
    /// limit, from a fixed generator.
    fn random_instance(seed: u32, windows: bool) -> (Vec<Customer>, DistanceMatrix) {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(12345);
        let mut next = move || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(s >> 8) / f64::from(1u32 << 24)
        };
        let n = 8 + (next() * 24.0) as usize;
        let mut customers = vec![Customer::depot(50.0, 50.0)];
        for i in 1..=n {
            let (x, y) = (next() * 100.0, next() * 100.0);
            let demand = 1 + (next() * 6.0) as i32;
            let mut c = Customer::new(i, x, y, demand, 1.0);
            if windows {
                let open = next() * 200.0;
                c = c.with_time_window(
                    crate::models::TimeWindow::new(open, open + 20.0 + next() * 150.0)
                        .expect("a window"),
                );
            }
            customers.push(c);
        }
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    /// As [`random_instance`], with about two thirds of the customers in pickup-delivery pairs.
    fn random_pairs(seed: u32, windows: bool) -> (Vec<Customer>, DistanceMatrix) {
        let (mut customers, _) = random_instance(seed, windows);
        let paired = (customers.len() - 1) / 3;
        for k in 0..paired {
            let (pickup, delivery) = (1 + 3 * k, 2 + 3 * k);
            customers[pickup] = customers[pickup].clone().pickup_of(delivery);
            let (x, y) = (customers[delivery].x(), customers[delivery].y());
            let mut half = Customer::new(delivery, x, y, 0, 1.0).delivery_of(pickup);
            if windows {
                half = half.with_time_window(
                    crate::models::TimeWindow::new(0.0, 150.0 + x * 2.0).expect("a window"),
                );
            }
            customers[delivery] = half;
        }
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    /// The same on instances that mix pairs with single customers, from nothing built and from a
    /// repaired plan with every third customer taken out -- which splits pairs.
    #[test]
    fn the_cached_repairs_place_pairs_where_the_plain_scan_places_them() {
        let mut rng = u_numflow::random::create_rng(1);
        let (mut left_out, mut nested, mut split) = (0, 0, 0);
        for seed in 0..40u32 {
            let (customers, dm) = random_pairs(seed, seed % 3 != 0);
            let n = customers.len() - 1;
            let capacity = 8 + (seed % 5) as i32 * 4;
            let limits = if seed % 4 == 0 {
                RouteLimits {
                    max_distance: Some(260.0),
                    ..RouteLimits::NONE
                }
            } else {
                RouteLimits::NONE
            };
            let repair = |start: &RoutingSolution, regret: bool, rng: &mut _| {
                if regret {
                    RegretInsertion::new(dm.clone(), customers.clone(), capacity)
                        .with_limits(limits)
                        .repair(start, rng)
                } else {
                    GreedyInsertion::new(dm.clone(), customers.clone(), capacity)
                        .with_limits(limits)
                        .repair(start, rng)
                }
            };
            let empty = RoutingSolution::new(vec![], (1..=n).collect(), &customers, &dm);
            let mut broken = repair(&empty, false, &mut rng);
            for c in (1..=n).step_by(3) {
                if remove_customer(&mut broken, c) {
                    broken.unassigned_mut().push(c);
                    split += usize::from(customers[c].delivery_index().is_some());
                }
            }
            for start in [&empty, &broken] {
                for regret in [false, true] {
                    let cached = repair(start, regret, &mut rng);
                    let plain = plain_repair(start, &dm, &customers, capacity, &limits, regret);
                    assert_eq!(cached.routes(), plain.routes(), "{regret} seed {seed}");
                    assert_eq!(
                        cached.unassigned(),
                        plain.unassigned(),
                        "{regret} seed {seed}"
                    );
                    assert_pairs_kept(&cached, &customers, &dm, capacity);
                    let mut all: Vec<usize> = cached.routes().concat();
                    left_out += cached.unassigned().len();
                    all.extend(cached.unassigned());
                    all.sort_unstable();
                    assert_eq!(all, (1..=n).collect::<Vec<_>>(), "{regret} seed {seed}");
                    nested += cached
                        .routes()
                        .iter()
                        .flat_map(|r| r.windows(2))
                        .filter(|w| {
                            customers[w[0]].delivery_index().is_some()
                                && customers[w[1]].delivery_index().is_some()
                        })
                        .count();
                }
            }
        }
        assert!(
            left_out > 0 && nested > 0 && split > 0,
            "left out {left_out}, nested {nested}, split {split}"
        );
    }

    /// Both repairs place every customer where the repair priced against every route would, on
    /// instances with tight capacity, with windows, and with a distance limit -- from nothing
    /// built and from part of a solution.
    #[test]
    fn the_cached_repairs_place_what_the_plain_scan_places() {
        let mut rng = u_numflow::random::create_rng(1);
        let (mut left_out, mut several_routes) = (false, false);
        for seed in 0..60u32 {
            let windows = seed % 3 != 0;
            let (customers, dm) = random_instance(seed, windows);
            let n = customers.len() - 1;
            let capacity = 8 + (seed % 5) as i32 * 4;
            let limits = if seed % 4 == 0 {
                RouteLimits {
                    max_distance: Some(260.0),
                    ..RouteLimits::NONE
                }
            } else {
                RouteLimits::NONE
            };
            let all: Vec<usize> = (1..=n).collect();
            let half = n / 2;
            let starts = [
                RoutingSolution::new(vec![], all.clone(), &customers, &dm),
                RoutingSolution::new(
                    vec![all[..half].to_vec()],
                    all[half..].to_vec(),
                    &customers,
                    &dm,
                ),
            ];
            for start in &starts {
                let greedy = GreedyInsertion::new(dm.clone(), customers.clone(), capacity)
                    .with_limits(limits);
                let regret = RegretInsertion::new(dm.clone(), customers.clone(), capacity)
                    .with_limits(limits);
                for (name, regret_flag, cached) in [
                    ("greedy", false, greedy.repair(start, &mut rng)),
                    ("regret", true, regret.repair(start, &mut rng)),
                ] {
                    let plain =
                        plain_repair(start, &dm, &customers, capacity, &limits, regret_flag);
                    assert_eq!(cached.routes(), plain.routes(), "{name} seed {seed}");
                    assert_eq!(
                        cached.unassigned(),
                        plain.unassigned(),
                        "{name} seed {seed}"
                    );
                    left_out |= !cached.unassigned().is_empty();
                    several_routes |= cached.num_routes() > 2;
                }
            }
        }
        // The instances do exercise a customer no route can take and more than a couple of routes.
        assert!(left_out && several_routes, "{left_out} {several_routes}");
    }

    // -- pickup-delivery pairs ---------------------------------------------

    use crate::models::TimeWindow;

    /// Three pairs on a line (and one off it): 1 -> 2, 3 -> 4 nested inside it, 5 -> 6.
    fn pairs() -> (Vec<Customer>, DistanceMatrix) {
        let customers = vec![
            Customer::depot(0.0, 0.0),
            Customer::new(1, 1.0, 0.0, 5, 0.0).pickup_of(2),
            Customer::new(2, 3.0, 0.0, 0, 0.0).delivery_of(1),
            Customer::new(3, 1.5, 0.0, 5, 0.0).pickup_of(4),
            Customer::new(4, 2.5, 0.0, 0, 0.0).delivery_of(3),
            Customer::new(5, 0.0, 2.0, 5, 0.0).pickup_of(6),
            Customer::new(6, 0.0, 3.0, 0, 0.0).delivery_of(5),
        ];
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    /// Every route allowed, every pair whole in one route with the pickup first, and the vehicle
    /// within `capacity` along each route.
    fn assert_pairs_kept(
        sol: &RoutingSolution,
        customers: &[Customer],
        dm: &DistanceMatrix,
        capacity: i32,
    ) {
        for route in sol.routes() {
            assert!(
                route_feasible(route, 0, dm, customers, &RouteLimits::NONE),
                "{route:?}"
            );
            assert!(route_peak_load(route, customers) <= capacity, "{route:?}");
        }
        for pickup in (1..customers.len()).filter(|&c| customers[c].delivery_index().is_some()) {
            let delivery = customers[pickup].delivery_index().expect("a pickup");
            let in_route = |c: usize| sol.routes().iter().position(|r| r.contains(&c));
            let (a, b) = (in_route(pickup), in_route(delivery));
            assert_eq!(a.is_some(), b.is_some(), "a pair is served whole: {sol:?}");
            if let (Some(a), Some(b)) = (a, b) {
                assert_eq!(a, b, "{sol:?}");
            }
        }
    }

    #[test]
    fn pair_instances_place_a_whole_unassigned_pair() {
        let (cust, dm) = pairs();
        for greedy in [true, false] {
            let sol = RoutingSolution::new(vec![vec![1, 2]], vec![3, 4], &cust, &dm);
            let mut rng = u_numflow::random::create_rng(1);
            let repaired = if greedy {
                GreedyInsertion::new(dm.clone(), cust.clone(), 10).repair(&sol, &mut rng)
            } else {
                RegretInsertion::new(dm.clone(), cust.clone(), 10).repair(&sol, &mut rng)
            };
            assert!(repaired.unassigned().is_empty(), "{repaired:?}");
            let total: usize = repaired.routes().iter().map(Vec::len).sum();
            assert_eq!(total, 4);
            assert_pairs_kept(&repaired, &cust, &dm, 10);
        }
    }

    #[test]
    fn a_half_left_in_a_route_is_taken_out_with_its_partner_and_returns() {
        let (cust, dm) = pairs();
        // The pickup 3 was removed; its delivery 4 is still in the route.
        let sol = RoutingSolution::new(vec![vec![1, 4, 2, 5, 6]], vec![3], &cust, &dm);
        let mut rng = u_numflow::random::create_rng(1);
        for repaired in [
            GreedyInsertion::new(dm.clone(), cust.clone(), 10).repair(&sol, &mut rng),
            RegretInsertion::new(dm.clone(), cust.clone(), 10).repair(&sol, &mut rng),
        ] {
            assert!(repaired.unassigned().is_empty(), "{repaired:?}");
            let total: usize = repaired.routes().iter().map(Vec::len).sum();
            assert_eq!(total, 6);
            assert_pairs_kept(&repaired, &cust, &dm, 10);
        }
    }

    #[test]
    fn a_pair_is_not_nested_where_the_vehicle_cannot_carry_both() {
        let (cust, dm) = pairs();
        // Nested in 1 -> 2 is the cheapest placement of 3 -> 4, but it carries 10 on a vehicle
        // of 5; the pairs have to follow one another or take another route.
        let sol = RoutingSolution::new(vec![vec![1, 2]], vec![3, 4], &cust, &dm);
        let mut rng = u_numflow::random::create_rng(1);
        for repaired in [
            GreedyInsertion::new(dm.clone(), cust.clone(), 5).repair(&sol, &mut rng),
            RegretInsertion::new(dm.clone(), cust.clone(), 5).repair(&sol, &mut rng),
        ] {
            assert!(repaired.unassigned().is_empty(), "{repaired:?}");
            assert_pairs_kept(&repaired, &cust, &dm, 5);
        }
    }

    #[test]
    fn a_pair_no_route_can_serve_stays_unassigned_whole() {
        let (mut cust, _) = pairs();
        // The delivery of 5 -> 6 closes before the vehicle can get there.
        cust[6] = Customer::new(6, 0.0, 3.0, 0, 0.0)
            .delivery_of(5)
            .with_time_window(TimeWindow::new(0.0, 0.5).expect("window"));
        let dm = DistanceMatrix::from_customers(&cust);
        let sol = RoutingSolution::new(vec![vec![1, 2]], vec![5, 6], &cust, &dm);
        let mut rng = u_numflow::random::create_rng(1);
        let repaired = GreedyInsertion::new(dm.clone(), cust.clone(), 10).repair(&sol, &mut rng);
        let mut left = repaired.unassigned().to_vec();
        left.sort_unstable();
        assert_eq!(left, vec![5, 6]);
        assert_eq!(repaired.routes(), &[vec![1, 2]]);
    }

    #[test]
    fn a_pair_the_vehicle_cannot_carry_even_alone_stays_unassigned() {
        let (cust, dm) = pairs();
        // The pickup loads 5 on a vehicle of 4.
        let sol = RoutingSolution::new(vec![], vec![1, 2], &cust, &dm);
        let mut rng = u_numflow::random::create_rng(1);
        let repaired = GreedyInsertion::new(dm.clone(), cust.clone(), 4).repair(&sol, &mut rng);
        let mut left = repaired.unassigned().to_vec();
        left.sort_unstable();
        assert_eq!(left, vec![1, 2]);
        assert_eq!(repaired.num_routes(), 0);
    }

    #[test]
    fn a_new_route_is_priced_and_an_empty_one_is_no_way_round_the_price() {
        let (cust, dm) = pairs();
        // A route costs 1000 to open. Placing 1 -> 2 in the route of 5 -> 6 adds far less than
        // that, and the empty route left by a destroy operator is no cheaper way to open one.
        let sol = RoutingSolution::new(vec![vec![], vec![5, 6]], vec![1, 2], &cust, &dm);
        let mut rng = u_numflow::random::create_rng(1);
        for repaired in [
            GreedyInsertion::new(dm.clone(), cust.clone(), 10)
                .with_route_cost(1000.0)
                .repair(&sol, &mut rng),
            RegretInsertion::new(dm.clone(), cust.clone(), 10)
                .with_route_cost(1000.0)
                .repair(&sol, &mut rng),
        ] {
            assert_eq!(repaired.num_routes(), 1, "{repaired:?}");
            assert!(repaired.unassigned().is_empty());
            assert_pairs_kept(&repaired, &cust, &dm, 10);
        }
    }

    #[test]
    fn instances_without_pairs_repair_as_before() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1]], vec![2, 3, 4], &cust, &dm);
        let mut rng = u_numflow::random::create_rng(42);
        let repaired = GreedyInsertion::new(dm.clone(), cust.clone(), 100).repair(&sol, &mut rng);
        // One route along the line, in either direction: 0 -> 4 -> 0.
        assert_eq!(repaired.num_routes(), 1);
        assert!((repaired.total_distance() - 8.0).abs() < 1e-10);
    }

    /// Whatever the order drawn and the positions missed, a repair with blinks keeps every window,
    /// limit, load and pair, and leaves out exactly the units no route of their own can serve.
    #[test]
    fn a_repair_with_blinks_places_every_unit_that_can_be_served() {
        let mut rng = u_numflow::random::create_rng(3);
        let (mut left_out, mut several_routes) = (false, false);
        for seed in 0..120u32 {
            let windows = seed % 3 != 0;
            let (customers, dm) = if seed % 2 == 0 {
                random_instance(seed, windows)
            } else {
                random_pairs(seed, windows)
            };
            let capacity = 8 + (seed % 5) as i32 * 4;
            let limits = RouteLimits {
                max_distance: (seed % 4 == 0).then_some(260.0),
                ..RouteLimits::NONE
            };
            let all: Vec<usize> = (1..customers.len()).collect();
            let start = RoutingSolution::new(vec![], all.clone(), &customers, &dm);
            let repaired = BlinkInsertion::new(dm.clone(), customers.clone(), capacity)
                .with_limits(limits)
                .repair(&start, &mut rng);

            assert_pairs_kept(&repaired, &customers, &dm, capacity);
            for route in repaired.routes() {
                assert!(route_feasible(route, 0, &dm, &customers, &limits));
            }
            let mut seen: Vec<usize> = repaired.routes().concat();
            seen.extend(repaired.unassigned());
            seen.sort_unstable();
            assert_eq!(seen, all, "seed {seed}: every customer once");
            for unit in units_of(&all, &customers) {
                let alone: Vec<usize> = unit.customers().collect();
                let served = route_feasible(&alone, 0, &dm, &customers, &limits)
                    && route_peak_load(&alone, &customers) <= capacity;
                let out = repaired.unassigned().contains(&alone[0]);
                assert_eq!(out, !served, "seed {seed}: {alone:?}");
                left_out |= out;
            }
            several_routes |= repaired.num_routes() > 2;
        }
        assert!(left_out && several_routes, "{left_out} {several_routes}");
    }

    /// Routes open up to the limit and no further; who fits in none of them stays out.
    #[test]
    fn a_repair_with_blinks_opens_no_more_routes_than_allowed() {
        let (customers, dm) = random_instance(5, false);
        let all: Vec<usize> = (1..customers.len()).collect();
        let start = RoutingSolution::new(vec![], all.clone(), &customers, &dm);
        let mut rng = u_numflow::random::create_rng(2);
        let capacity = all
            .iter()
            .map(|&c| customers[c].demand())
            .max()
            .expect("customers");
        for most in 0..4 {
            let plan = BlinkInsertion::new(dm.clone(), customers.clone(), capacity)
                .with_max_routes(most)
                .repair(&start, &mut rng);
            assert_eq!(plan.num_routes(), most);
            assert!(!plan.unassigned().is_empty());
            let served = plan.routes().concat().len();
            assert_eq!(served + plan.unassigned().len(), all.len());
        }
    }

    /// The same gaps are not always filled the same way, and a price per route is counted.
    #[test]
    fn blinks_vary_the_plan_and_a_route_has_its_price() {
        let (customers, dm) = random_instance(5, false);
        let n = customers.len() - 1;
        let start = RoutingSolution::new(vec![], (1..=n).collect(), &customers, &dm);
        let op = BlinkInsertion::new(dm.clone(), customers.clone(), 1000);
        let mut rng = u_numflow::random::create_rng(11);
        let plans: std::collections::HashSet<Vec<Vec<usize>>> = (0..30)
            .map(|_| op.repair(&start, &mut rng).routes().to_vec())
            .collect();
        assert!(plans.len() > 4, "{} plans", plans.len());

        let priced = BlinkInsertion::new(dm.clone(), customers.clone(), 1000).with_route_cost(1e6);
        for _ in 0..30 {
            assert_eq!(priced.repair(&start, &mut rng).num_routes(), 1);
        }
    }
}
