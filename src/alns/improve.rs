//! Local search on the routes one iteration rebuilt.
//!
//! A repair places customers one by one and never looks back, so the routes it changed are often a
//! move or two from a local optimum. The search here starts from those routes alone, which keeps
//! its cost that of the change and not of the instance.
//!
//! # Reference
//!
//! - Toth, P. & Vigo, D. (2003). "The Granular Tabu Search and Its Application to the
//!   Vehicle-Routing Problem", *INFORMS Journal on Computing* 15(4), 333-346 (moves that create an
//!   edge between near customers only).
//! - Potvin, J.-Y. & Rousseau, J.-M. (1995). "An Exchange Heuristic for Routeing Problems with Time
//!   Windows", *Journal of the Operational Research Society* 46(12), 1433-1446 (2-opt\*).

use u_metaheur::Deadline;

use crate::distance::DistanceMatrix;
use crate::evaluation::{has_soft_windows, route_checks_needed, route_feasible, RouteLimits};
use crate::local_search::{gain_floor, or_opt_improve_within, two_opt_improve_within};
use crate::models::Customer;

const DEPOT: usize = 0;
/// How many of a customer's nearest others a move may put it next to.
const NEIGHBOURS: usize = 10;
/// The route of a customer no route serves.
const NOWHERE: usize = usize::MAX;

/// The instance as the search between routes reads it.
pub(super) struct Improver<'a> {
    pub customers: &'a [Customer],
    pub distances: &'a DistanceMatrix,
    pub capacity: i32,
    pub limits: &'a RouteLimits,
    /// What a route costs beside its distance.
    pub route_cost: f64,
}

/// The nearest others of every customer, nearest first (the mean of the two ways; the depot has
/// none and is no one's).
pub(super) fn nearest(distances: &DistanceMatrix, customers: usize) -> Vec<Vec<usize>> {
    let mut lists = vec![Vec::new(); customers];
    let mut others: Vec<(f64, usize)> = Vec::with_capacity(customers);
    for (c, list) in lists.iter_mut().enumerate().skip(1) {
        others.clear();
        others.extend(
            (1..customers)
                .filter(|&v| v != c)
                .map(|v| (distances.get(c, v) + distances.get(v, c), v)),
        );
        let order = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if others.len() > NEIGHBOURS {
            others.select_nth_unstable_by(NEIGHBOURS, order);
            others.truncate(NEIGHBOURS);
        }
        others.sort_unstable_by(order);
        list.extend(others.iter().map(|&(_, v)| v));
    }
    lists
}

/// A move of customer `c` at position `i` of its route `r`, against route `s`.
#[derive(Debug, Clone, Copy)]
enum Move {
    /// `c` goes to position `at` of `s`.
    Relocate { s: usize, at: usize },
    /// `c` and the customer at position `at` of `s` change places.
    Swap { s: usize, at: usize },
    /// `r` keeps its first `keep` customers and goes on with `s` from `from`; the rest of `r`
    /// follows the first `from` of `s`.
    Tails { s: usize, keep: usize, from: usize },
}

/// The routes of a plan, with where every customer is and the load up to every stop.
struct Plan {
    routes: Vec<Vec<usize>>,
    /// `at[c]`: the route and position of customer `c`.
    at: Vec<(usize, usize)>,
    /// `heads[r][k]`: the demand of the first `k` customers of route `r`.
    heads: Vec<Vec<i32>>,
}

impl Plan {
    fn new(routes: Vec<Vec<usize>>, customers: &[Customer]) -> Self {
        let mut plan = Self {
            at: vec![(NOWHERE, 0); customers.len()],
            heads: vec![Vec::new(); routes.len()],
            routes,
        };
        for r in 0..plan.routes.len() {
            plan.index(r, customers);
        }
        plan
    }

    /// Reads route `r` again after it changed.
    fn index(&mut self, r: usize, customers: &[Customer]) {
        let heads = &mut self.heads[r];
        heads.clear();
        heads.push(0);
        let mut load = 0;
        for (pos, &c) in self.routes[r].iter().enumerate() {
            self.at[c] = (r, pos);
            load += customers[c].demand();
            heads.push(load);
        }
    }

    fn load(&self, r: usize) -> i32 {
        self.heads[r][self.routes[r].len()]
    }

    /// The stop at position `pos` of route `r`, counted from 1; the depot before and after.
    fn stop(&self, r: usize, pos: usize) -> usize {
        match pos {
            0 => DEPOT,
            _ => self.routes[r].get(pos - 1).copied().unwrap_or(DEPOT),
        }
    }

    /// Routes `r` and `s` as `mv` of the customer at position `i` of `r` leaves them.
    fn after(&self, r: usize, i: usize, mv: Move) -> (usize, Vec<usize>, Vec<usize>) {
        let own = &self.routes[r];
        match mv {
            Move::Relocate { s, at } => {
                let (mut own, mut other) = (own.clone(), self.routes[s].clone());
                let c = own.remove(i);
                other.insert(at, c);
                (s, own, other)
            }
            Move::Swap { s, at } => {
                let (mut own, mut other) = (own.clone(), self.routes[s].clone());
                std::mem::swap(&mut own[i], &mut other[at]);
                (s, own, other)
            }
            Move::Tails { s, keep, from } => {
                let other = &self.routes[s];
                (
                    s,
                    [&own[..keep], &other[from..]].concat(),
                    [&other[..from], &own[keep..]].concat(),
                )
            }
        }
    }
}

impl Improver<'_> {
    /// Improves the routes of `routes` that `before` does not have: between routes first, `near`
    /// listing each customer's neighbours, and then the order within each. A move between routes
    /// is priced by distance, so soft windows leave the order alone to improve. Every plan on the
    /// way keeps the rules, so the search stops where it stands when `deadline` passes.
    pub fn improve(
        &self,
        routes: Vec<Vec<usize>>,
        before: &[Vec<usize>],
        near: &[Vec<usize>],
        deadline: &Deadline,
    ) -> Vec<Vec<usize>> {
        let mut started_by = vec![NOWHERE; self.customers.len()];
        for (r, route) in before.iter().enumerate() {
            if let Some(&first) = route.first() {
                started_by[first] = r;
            }
        }
        let mut changed: Vec<bool> = routes
            .iter()
            .map(|route| {
                route.first().is_some_and(|&first| {
                    let r = started_by[first];
                    r == NOWHERE || before[r] != *route
                })
            })
            .collect();

        let mut routes = if has_soft_windows(self.customers) {
            routes
        } else {
            self.between(routes, &mut changed, near, deadline)
        };
        for (route, _) in routes.iter_mut().zip(changed).filter(|(_, c)| *c) {
            let (d, cs, l) = (self.distances, self.customers, self.limits);
            let (turned, _) = two_opt_improve_within(route, DEPOT, d, cs, l, deadline);
            *route = or_opt_improve_within(&turned, DEPOT, d, cs, l, deadline).0;
        }
        routes.retain(|route| !route.is_empty());
        routes
    }

    /// Takes the best move of each customer of the `changed` routes, and of every route a move
    /// changes in turn, until none has one.
    fn between(
        &self,
        routes: Vec<Vec<usize>>,
        changed: &mut [bool],
        near: &[Vec<usize>],
        deadline: &Deadline,
    ) -> Vec<Vec<usize>> {
        let checked = route_checks_needed(self.customers, self.limits);
        let floor = gain_floor(self.distances);
        let mut plan = Plan::new(routes, self.customers);
        let mut waiting = vec![false; self.customers.len()];
        let mut queue = std::collections::VecDeque::new();
        for (route, _) in plan.routes.iter().zip(&*changed).filter(|(_, c)| **c) {
            for &c in route {
                waiting[c] = true;
                queue.push_back(c);
            }
        }
        while let Some(c) = queue.pop_front() {
            if deadline.passed() {
                break;
            }
            waiting[c] = false;
            let Some(mv) = self.best_move(&plan, c, near, floor, checked) else {
                continue;
            };
            let (r, i) = plan.at[c];
            let (s, own, other) = plan.after(r, i, mv);
            for (route, customers) in [(r, own), (s, other)] {
                plan.routes[route] = customers;
                plan.index(route, self.customers);
                changed[route] = true;
                for &c in &plan.routes[route] {
                    if !std::mem::replace(&mut waiting[c], true) {
                        queue.push_back(c);
                    }
                }
            }
        }
        plan.routes
    }

    /// The move that gains most of those that put `c` next to one of its neighbours in another
    /// route: moving it there, changing places with the customer that is there, or joining the
    /// two routes at the pair.
    fn best_move(
        &self,
        plan: &Plan,
        c: usize,
        near: &[Vec<usize>],
        floor: f64,
        checked: bool,
    ) -> Option<Move> {
        let d = |a: usize, b: usize| self.distances.get(a, b);
        let demand = |c: usize| self.customers[c].demand();
        let (r, i) = plan.at[c];
        let (size, load) = (plan.routes[r].len(), plan.load(r));
        let (prev, next) = (plan.stop(r, i), plan.stop(r, i + 2));
        let around = d(prev, c) + d(c, next);
        let mut leaving = d(prev, next) - around;
        if size == 1 {
            leaving -= self.route_cost;
        }

        let mut best = -floor;
        let mut found = None;
        let mut offer = |delta: f64, mv: Move| {
            if delta < best && (!checked || self.allowed(plan, r, i, mv)) {
                best = delta;
                found = Some(mv);
            }
        };
        for &v in &near[c] {
            let (s, j) = plan.at[v];
            if s == NOWHERE || s == r {
                continue;
            }
            let (other_size, other_load) = (plan.routes[s].len(), plan.load(s));
            let (before, after) = (plan.stop(s, j), plan.stop(s, j + 2));

            if other_load + demand(c) <= self.capacity {
                let behind = leaving + d(v, c) + d(c, after) - d(v, after);
                offer(behind, Move::Relocate { s, at: j + 1 });
                let ahead = leaving + d(before, c) + d(c, v) - d(before, v);
                offer(ahead, Move::Relocate { s, at: j });
            }

            // `c` takes the place of the customer behind `v`, or of the one ahead of it.
            let places = [
                (j + 1 < other_size).then_some(j + 1),
                (j > 0).then(|| j - 1),
            ];
            for at in places.into_iter().flatten() {
                let w = plan.routes[s][at];
                let change = demand(w) - demand(c);
                if load + change > self.capacity || other_load - change > self.capacity {
                    continue;
                }
                let (p, q) = (plan.stop(s, at), plan.stop(s, at + 2));
                let delta =
                    d(prev, w) + d(w, next) - around + d(p, c) + d(c, q) - d(p, w) - d(w, q);
                offer(delta, Move::Swap { s, at });
            }

            // `v` follows `c`, or `c` follows `v`.
            for (keep, from, joined) in [
                (
                    i + 1,
                    j,
                    d(c, v) + d(before, next) - d(c, next) - d(before, v),
                ),
                (
                    i,
                    j + 1,
                    d(prev, after) + d(v, c) - d(prev, c) - d(v, after),
                ),
            ] {
                let (head, other_head) = (plan.heads[r][keep], plan.heads[s][from]);
                if head + other_load - other_head > self.capacity
                    || other_head + load - head > self.capacity
                {
                    continue;
                }
                let emptied = (keep == 0 && from == other_size) || (from == 0 && keep == size);
                let saved = if emptied { self.route_cost } else { 0.0 };
                offer(joined - saved, Move::Tails { s, keep, from });
            }
        }
        found
    }

    /// Whether both routes keep every window, limit and pair after `mv`.
    fn allowed(&self, plan: &Plan, r: usize, i: usize, mv: Move) -> bool {
        let (_, own, other) = plan.after(r, i, mv);
        [own, other].iter().all(|route| {
            route.is_empty()
                || route_feasible(route, DEPOT, self.distances, self.customers, self.limits)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TimeWindow;
    use proptest::prelude::*;

    #[derive(Debug, Clone)]
    struct Case {
        customers: Vec<Customer>,
        distances: DistanceMatrix,
        capacity: i32,
        limits: RouteLimits,
        route_cost: f64,
        routes: Vec<Vec<usize>>,
    }

    impl Case {
        fn improver(&self) -> Improver<'_> {
            Improver {
                customers: &self.customers,
                distances: &self.distances,
                capacity: self.capacity,
                limits: &self.limits,
                route_cost: self.route_cost,
            }
        }

        fn length(&self, route: &[usize]) -> f64 {
            let mut last = DEPOT;
            let mut sum = 0.0;
            for &c in route {
                sum += self.distances.get(last, c);
                last = c;
            }
            sum + self.distances.get(last, DEPOT)
        }

        fn cost(&self, routes: &[Vec<usize>]) -> f64 {
            routes
                .iter()
                .filter(|route| !route.is_empty())
                .map(|route| self.length(route) + self.route_cost)
                .sum()
        }

        fn keeps(&self, route: &[usize]) -> bool {
            route.is_empty()
                || route
                    .iter()
                    .map(|&c| self.customers[c].demand())
                    .sum::<i32>()
                    <= self.capacity
                    && route_feasible(route, DEPOT, &self.distances, &self.customers, &self.limits)
        }
    }

    /// Plans that keep their rules: a one-way distance matrix, and on half of them windows and a
    /// distance limit. A customer joins the open route when the route still keeps them.
    fn case() -> impl Strategy<Value = Case> {
        let n = 4usize..16;
        n.prop_flat_map(|n| {
            (
                proptest::collection::vec(
                    (0.0..100.0f64, 0.0..100.0f64, 1..10i32, 0.0..400.0f64),
                    n,
                ),
                proptest::collection::vec(0.0..20.0f64, (n + 1) * (n + 1)),
                10..40i32,
                any::<bool>(),
                prop_oneof![Just(0.0), Just(50.0)],
            )
        })
        .prop_map(|(stops, extra, capacity, bound, route_cost)| {
            let mut customers = vec![Customer::depot(50.0, 50.0)];
            for (k, &(x, y, demand, ready)) in stops.iter().enumerate() {
                let c = Customer::new(k + 1, x, y, demand, 5.0);
                customers.push(if bound {
                    c.with_time_window(TimeWindow::new(ready, ready + 200.0).expect("ordered"))
                } else {
                    c
                });
            }
            let n = customers.len();
            let data = (0..n * n)
                .map(|k| {
                    let (a, b) = (k / n, k % n);
                    if a == b {
                        0.0
                    } else {
                        customers[a].distance_to(&customers[b]) + extra[k]
                    }
                })
                .collect();
            let distances = DistanceMatrix::from_data(n, data).expect("square");
            let limits = RouteLimits {
                max_distance: bound.then_some(400.0),
                ..RouteLimits::default()
            };
            let mut case = Case {
                customers,
                distances,
                capacity,
                limits,
                route_cost,
                routes: vec![],
            };
            let mut open: Vec<usize> = vec![];
            for c in 1..n {
                open.push(c);
                if !case.keeps(&open) {
                    open.pop();
                    case.routes.push(std::mem::take(&mut open));
                    open.push(c);
                }
            }
            case.routes.push(open);
            case.routes.retain(|route| !route.is_empty());
            case
        })
        .prop_filter("every route keeps its rules", |case| {
            case.routes.iter().all(|route| case.keeps(route))
        })
    }

    fn served(routes: &[Vec<usize>]) -> Vec<usize> {
        let mut all: Vec<usize> = routes.iter().flatten().copied().collect();
        all.sort_unstable();
        all
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(400))]

        /// The chosen move is worth what the lengths of the two routes say, and no move of the
        /// neighbourhood, listed one by one, is worth more.
        #[test]
        fn best_move_is_the_best_of_the_neighbourhood(case in case()) {
            let improver = case.improver();
            let near = nearest(&case.distances, case.customers.len());
            let plan = Plan::new(case.routes.clone(), &case.customers);
            let checked = route_checks_needed(&case.customers, &case.limits);
            for c in served(&case.routes) {
                let (r, i) = plan.at[c];
                let worth = |mv: Move| {
                    let (s, own, other) = plan.after(r, i, mv);
                    let was = [plan.routes[r].clone(), plan.routes[s].clone()];
                    (case.keeps(&own) && case.keeps(&other))
                        .then(|| case.cost(&[own, other]) - case.cost(&was))
                };
                let mut best = 0.0f64;
                for &v in &near[c] {
                    let (s, j) = plan.at[v];
                    if s == NOWHERE || s == r {
                        continue;
                    }
                    let mut moves = vec![
                        Move::Relocate { s, at: j },
                        Move::Relocate { s, at: j + 1 },
                        Move::Tails { s, keep: i + 1, from: j },
                        Move::Tails { s, keep: i, from: j + 1 },
                    ];
                    if j > 0 {
                        moves.push(Move::Swap { s, at: j - 1 });
                    }
                    if j + 1 < plan.routes[s].len() {
                        moves.push(Move::Swap { s, at: j + 1 });
                    }
                    for mv in moves {
                        best = best.min(worth(mv).unwrap_or(0.0));
                    }
                }
                let found = improver.best_move(&plan, c, &near, 1e-9, checked);
                let got = found.map_or(0.0, |mv| worth(mv).expect("a move the rules allow"));
                prop_assert!((got - best).abs() < 1e-6, "{c}: {got} against {best}");
            }
        }

        /// The search keeps every customer and rule and never costs more.
        #[test]
        fn a_search_keeps_the_plan_and_never_costs_more(case in case(), kept in 0usize..4) {
            let near = nearest(&case.distances, case.customers.len());
            let before = &case.routes[..kept.min(case.routes.len())];
            let deadline = Deadline::start(None);
            let after = case.improver().improve(case.routes.clone(), before, &near, &deadline);
            prop_assert_eq!(served(&after), served(&case.routes));
            prop_assert!(after.iter().all(|route| !route.is_empty() && case.keeps(route)));
            prop_assert!(case.cost(&after) <= case.cost(&case.routes) + 1e-6);
        }

        /// A plan the iteration did not change is returned as it is.
        #[test]
        fn a_plan_that_did_not_change_is_left_alone(case in case()) {
            let near = nearest(&case.distances, case.customers.len());
            let deadline = Deadline::start(None);
            let routes = case.routes.clone();
            let after = case.improver().improve(routes, &case.routes, &near, &deadline);
            prop_assert_eq!(after, case.routes);
        }
    }
}
