//! Repair operators for ALNS-based VRP optimization.
//!
//! # Operators
//!
//! - [`GreedyInsertion`] — Inserts each customer at the cheapest position
//! - [`RegretInsertion`] — Inserts the customer with highest regret value first
//!
//! # Reference
//!
//! Ropke, S. & Pisinger, D. (2006). "An Adaptive Large Neighborhood Search
//! Heuristic for the Pickup and Delivery Problem with Time Windows",
//! *Transportation Science* 40(4), 455-472.

use rand::Rng;
use u_metaheur::alns::RepairOperator;
use u_metaheur::Deadline;

use crate::distance::DistanceMatrix;
use crate::evaluation::{effective_cost, route_feasible, RouteLimits};
use crate::fleet::{cheapest_position, InstanceKind};
use crate::models::Customer;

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

    /// The cheapest position of `customer_id` in `route`, which carries `load`, as
    /// `(position, cost_increase)`.
    fn in_route(&self, route: &[usize], load: i32, customer_id: usize) -> Option<(usize, f64)> {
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
        )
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

    /// What opening a route for `customer_id` alone costs: `route_cost` (the vehicle's fixed cost
    /// in distance units) plus the round trip, or `None` when even that route breaks a time
    /// window or a limit.
    fn new_route_cost(&self, customer_id: usize) -> Option<f64> {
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

/// The customers a repair still has to place, each with its cheapest insertion into every route
/// and the cost of a route of its own.
///
/// Placing a customer changes one route, so only that route's column is computed again: a
/// repair that re-priced every route for every customer after each placement spent most of its
/// time on routes that had not changed (O(u²·n) for `u` customers over `n`, now O(u·n + u²·L)
/// with `L` the length of a route). What each customer's `k` cheapest choices are is kept the same
/// way: reading them from the whole row before every placement costs more than the pricing itself
/// once a plan has many routes.
struct Pending {
    ids: Vec<usize>,
    /// `table[u][r]`: the cheapest `(position, cost_increase)` of `ids[u]` in route `r`.
    table: Vec<Vec<Option<(usize, f64)>>>,
    /// `fresh[u]`: what a route of its own costs `ids[u]`.
    fresh: Vec<Option<f64>>,
    /// `leading[u]`: the `k` cheapest choices of `ids[u]` -- an existing route or
    /// [`NEW_ROUTE`] -- by cost, equal costs by route (a new route last).
    leading: Vec<Vec<Choice>>,
    /// How many choices `leading` keeps per customer.
    k: usize,
}

/// One way to place a customer: the route ([`NEW_ROUTE`] for one of its own), the position in it
/// and what it costs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Choice {
    route: usize,
    pos: usize,
    cost: f64,
}

impl Choice {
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

/// The `k` cheapest choices of one customer, read from its whole row.
fn leading_choices(row: &[Option<(usize, f64)>], fresh: Option<f64>, k: usize) -> Vec<Choice> {
    let mut leading = Vec::new();
    for (route, entry) in row.iter().enumerate() {
        if let Some((pos, cost)) = *entry {
            rank(&mut leading, Choice { route, pos, cost }, k);
        }
    }
    if let Some(cost) = fresh {
        let choice = Choice {
            route: NEW_ROUTE,
            pos: 0,
            cost,
        };
        rank(&mut leading, choice, k);
    }
    leading
}

impl Pending {
    /// Prices every customer of `ids` against `routes`, keeping the `k` cheapest choices of each;
    /// `None` when `deadline` passes first.
    fn new(
        ids: Vec<usize>,
        k: usize,
        routes: &[Vec<usize>],
        cx: &Context<'_>,
        deadline: &Deadline,
    ) -> Option<Self> {
        let mut table = Vec::with_capacity(ids.len());
        let mut fresh = Vec::with_capacity(ids.len());
        let mut leading = Vec::with_capacity(ids.len());
        let loads: Vec<i32> = routes.iter().map(|r| cx.load(r)).collect();
        for &cid in &ids {
            if deadline.passed() {
                return None;
            }
            let row: Vec<_> = routes
                .iter()
                .zip(&loads)
                .map(|(r, &load)| cx.in_route(r, load, cid))
                .collect();
            let alone = cx.new_route_cost(cid);
            leading.push(leading_choices(&row, alone, k));
            table.push(row);
            fresh.push(alone);
        }
        Some(Self {
            ids,
            table,
            fresh,
            leading,
            k,
        })
    }

    fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Takes customer `u` out (the others keep their order); returns its id.
    fn remove(&mut self, u: usize) -> usize {
        self.table.remove(u);
        self.fresh.remove(u);
        self.leading.remove(u);
        self.ids.remove(u)
    }

    /// Prices every customer against route `r`, which has changed -- or is the new route after
    /// the last one. `false` when `deadline` passes first.
    fn refresh(
        &mut self,
        r: usize,
        route: &[usize],
        cx: &Context<'_>,
        deadline: &Deadline,
    ) -> bool {
        let load = cx.load(route);
        for u in 0..self.ids.len() {
            if deadline.passed() {
                return false;
            }
            let entry = cx.in_route(route, load, self.ids[u]);
            if r < self.table[u].len() {
                self.table[u][r] = entry;
            } else {
                self.table[u].push(entry);
            }
            if self.leading[u].iter().any(|held| held.route == r) {
                // A choice that led has changed: one that did not lead may now.
                self.leading[u] = leading_choices(&self.table[u], self.fresh[u], self.k);
            } else if let Some((pos, cost)) = entry {
                let choice = Choice {
                    route: r,
                    pos,
                    cost,
                };
                rank(&mut self.leading[u], choice, self.k);
            }
        }
        true
    }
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
        let mut sol = solution.clone();
        let unassigned = std::mem::take(sol.unassigned_mut());
        let cx = Context {
            distances: &self.distances,
            customers: &self.customers,
            capacity: self.capacity,
            limits: &self.limits,
            kind: self.kind,
            route_cost: self.route_cost,
        };
        let mut pending = Pending::new(unassigned, 1, sol.routes(), &cx, deadline)?;

        while !pending.is_empty() {
            if deadline.passed() {
                return None;
            }
            // Find the unassigned customer with the cheapest insertion
            let mut best_cust_idx = 0;
            let mut best_route = 0;
            let mut best_pos = 0;
            let mut best_cost = f64::INFINITY;
            let mut found = false;

            for (u, costs) in pending.leading.iter().enumerate() {
                // A route of its own is a candidate at its price.
                if let Some(choice) = costs.first() {
                    if choice.cost < best_cost {
                        best_cost = choice.cost;
                        best_cust_idx = u;
                        best_route = choice.route;
                        best_pos = choice.pos;
                        found = true;
                    }
                }
            }

            let changed = if !found {
                // No feasible insertion — open a route for the first unassigned
                // customer, or leave it unassigned if even that arrives late.
                let cid = pending.remove(0);
                if cx.open_route(cid) {
                    sol.routes_mut().push(vec![cid]);
                    Some(sol.routes().len() - 1)
                } else {
                    sol.unassigned_mut().push(cid);
                    None
                }
            } else {
                let cid = pending.remove(best_cust_idx);
                place(&mut sol, best_route, best_pos, cid);
                Some(if best_route == NEW_ROUTE {
                    sol.routes().len() - 1
                } else {
                    best_route
                })
            };
            if let Some(r) = changed {
                if !pending.refresh(r, &sol.routes()[r], &cx, deadline) {
                    return None;
                }
            }
        }

        sol.recalculate(&self.distances, &self.customers);
        Some(sol)
    }
}

/// The route index that stands for a new route in a candidate.
const NEW_ROUTE: usize = usize::MAX;

/// Puts `cid` at `pos` of route `route`, or on a new route of its own.
fn place(sol: &mut RoutingSolution, route: usize, pos: usize, cid: usize) {
    if route == NEW_ROUTE {
        sol.routes_mut().push(vec![cid]);
    } else {
        sol.routes_mut()[route].insert(pos, cid);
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
        let mut sol = solution.clone();
        let unassigned = std::mem::take(sol.unassigned_mut());
        let cx = Context {
            distances: &self.distances,
            customers: &self.customers,
            capacity: self.capacity,
            limits: &self.limits,
            kind: self.kind,
            route_cost: self.route_cost,
        };
        let mut pending = Pending::new(unassigned, self.k, sol.routes(), &cx, deadline)?;

        while !pending.is_empty() {
            if deadline.passed() {
                return None;
            }
            let mut best_regret = f64::NEG_INFINITY;
            let mut best_cust_idx = 0;
            let mut best_route = 0;
            let mut best_pos = 0;
            let mut found = false;

            for (u, costs) in pending.leading.iter().enumerate() {
                // The customer's cheapest choices, a route of its own among them at its price.
                if costs.is_empty() {
                    continue;
                }

                let best_cost = costs[0].cost;
                // Regret = sum of differences between k-th best and best
                let regret: f64 = costs
                    .iter()
                    .skip(1)
                    .take(self.k - 1)
                    .map(|c| c.cost - best_cost)
                    .sum();

                // If fewer than k routes available, use large regret (prioritize)
                let regret = if costs.len() < self.k {
                    regret + f64::MAX / 2.0
                } else {
                    regret
                };

                if regret > best_regret {
                    best_regret = regret;
                    best_cust_idx = u;
                    best_route = costs[0].route;
                    best_pos = costs[0].pos;
                    found = true;
                }
            }

            let changed = if !found {
                // Open a route for the first unassigned customer, or leave it
                // unassigned if even that arrives late.
                let cid = pending.remove(0);
                if cx.open_route(cid) {
                    sol.routes_mut().push(vec![cid]);
                    Some(sol.routes().len() - 1)
                } else {
                    sol.unassigned_mut().push(cid);
                    None
                }
            } else {
                let cid = pending.remove(best_cust_idx);
                place(&mut sol, best_route, best_pos, cid);
                Some(if best_route == NEW_ROUTE {
                    sol.routes().len() - 1
                } else {
                    best_route
                })
            };
            if let Some(r) = changed {
                if !pending.refresh(r, &sol.routes()[r], &cx, deadline) {
                    return None;
                }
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
            let mut pending =
                Pending::new((13..=n).collect(), k, &routes, &cx, &deadline).expect("no deadline");
            while !pending.is_empty() {
                for u in 0..pending.ids.len() {
                    let cid = pending.ids[u];
                    let mut row: Vec<(f64, usize, usize)> = routes
                        .iter()
                        .enumerate()
                        .filter_map(|(r, route)| {
                            let (pos, cost) = cx.in_route(route, cx.load(route), cid)?;
                            Some((cost, r, pos))
                        })
                        .collect();
                    row.extend(cx.new_route_cost(cid).map(|cost| (cost, NEW_ROUTE, 0)));
                    row.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite costs"));
                    ties += row.windows(2).filter(|w| w[0].0 == w[1].0).count();
                    row.truncate(k);
                    let kept: Vec<_> = pending.leading[u]
                        .iter()
                        .map(|c| (c.cost, c.route, c.pos))
                        .collect();
                    assert_eq!(kept, row, "round {round}, customer {cid}");
                }
                // Any customer to any of its choices: a repair's own order is one of many.
                let u = rng.random_range(0..pending.ids.len() as u64) as usize;
                let at = rng.random_range(0..pending.leading[u].len() as u64) as usize;
                let choice = pending.leading[u][at];
                let cid = pending.remove(u);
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
        assert!(greedy.repair_within(&sol, &mut rng, &spent).is_none());
        assert!(regret.repair_within(&sol, &mut rng, &spent).is_none());
        let open = Deadline::start(None);
        for repaired in [
            greedy.repair_within(&sol, &mut rng, &open),
            regret.repair_within(&sol, &mut rng, &open),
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
        let mut unassigned = std::mem::take(sol.unassigned_mut());
        let cx = Context {
            distances,
            customers,
            capacity,
            limits,
            kind: InstanceKind::of(customers, limits),
            route_cost: 0.0,
        };
        while !unassigned.is_empty() {
            let mut best = (f64::NEG_INFINITY, 0, 0, 0, false);
            let mut best_cost = f64::INFINITY;
            for (u, &cid) in unassigned.iter().enumerate() {
                let mut costs: Vec<(usize, usize, f64)> = Vec::new();
                for (ri, route) in sol.routes().iter().enumerate() {
                    if let Some((pos, cost)) = cx.in_route(route, cx.load(route), cid) {
                        costs.push((ri, pos, cost));
                    }
                }
                if let Some(cost) = cx.new_route_cost(cid) {
                    costs.push((NEW_ROUTE, 0, cost));
                }
                if regret {
                    costs.sort_by(|a, b| a.2.partial_cmp(&b.2).expect("no NaN"));
                    if costs.is_empty() {
                        continue;
                    }
                    let first = costs[0].2;
                    let mut score: f64 = costs.iter().skip(1).take(1).map(|c| c.2 - first).sum();
                    if costs.len() < 2 {
                        score += f64::MAX / 2.0;
                    }
                    if score > best.0 {
                        best = (score, u, costs[0].0, costs[0].1, true);
                    }
                } else {
                    // Existing routes first (the first of equal cost), then a route of its own.
                    let mut existing: Option<(usize, usize, f64)> = None;
                    for &(ri, pos, cost) in costs.iter().filter(|c| c.0 != NEW_ROUTE) {
                        if existing.is_none_or(|e| cost < e.2) {
                            existing = Some((ri, pos, cost));
                        }
                    }
                    if let Some((ri, pos, cost)) = existing {
                        if cost < best_cost {
                            best_cost = cost;
                            best = (0.0, u, ri, pos, true);
                        }
                    }
                    if let Some(&(_, _, cost)) = costs.iter().find(|c| c.0 == NEW_ROUTE) {
                        if cost < best_cost {
                            best_cost = cost;
                            best = (0.0, u, NEW_ROUTE, 0, true);
                        }
                    }
                }
            }
            if !best.4 {
                let cid = unassigned.remove(0);
                if cx.open_route(cid) {
                    sol.routes_mut().push(vec![cid]);
                } else {
                    sol.unassigned_mut().push(cid);
                }
            } else {
                let cid = unassigned.remove(best.1);
                place(&mut sol, best.2, best.3, cid);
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
}
