//! Destroy operators for ALNS-based VRP optimization.
//!
//! # Operators
//!
//! - [`RandomRemoval`] — Removes random customers
//! - [`WorstRemoval`] — Removes customers with highest removal cost savings
//! - [`ShawRemoval`] — Removes customers near each other
//! - [`RouteRemoval`] — Removes every customer of one route
//! - [`StringRemoval`] — Removes strings of customers from routes near each other
//!
//! # Reference
//!
//! Ropke, S. & Pisinger, D. (2006). "An Adaptive Large Neighborhood Search
//! Heuristic for the Pickup and Delivery Problem with Time Windows",
//! *Transportation Science* 40(4), 455-472.

use rand::{Rng, RngExt};
use u_metaheur::alns::DestroyOperator;
use u_metaheur::Deadline;

use super::solution_repr::RoutingSolution;
use crate::distance::DistanceMatrix;

/// Removes random customers from the solution.
///
/// Simple but effective baseline operator that ensures diversity in the
/// search process.
///
/// # Examples
///
/// ```
/// use u_routing::models::Customer;
/// use u_routing::distance::DistanceMatrix;
/// use u_routing::alns::{RoutingSolution, destroy::RandomRemoval};
/// use u_metaheur::alns::DestroyOperator;
///
/// let cust = vec![
///     Customer::depot(0.0, 0.0),
///     Customer::new(1, 1.0, 0.0, 10, 0.0),
///     Customer::new(2, 2.0, 0.0, 10, 0.0),
/// ];
/// let dm = DistanceMatrix::from_customers(&cust);
/// let sol = RoutingSolution::new(vec![vec![1, 2]], vec![], &cust, &dm);
///
/// let mut rng = u_numflow::random::create_rng(42);
/// let destroyed = RandomRemoval.destroy(&sol, 0.5, &mut rng);
/// assert!(!destroyed.unassigned().is_empty());
/// ```
pub struct RandomRemoval;

impl DestroyOperator<RoutingSolution> for RandomRemoval {
    fn name(&self) -> &str {
        "random_removal"
    }

    fn destroy<R: Rng>(
        &self,
        solution: &RoutingSolution,
        degree: f64,
        rng: &mut R,
    ) -> RoutingSolution {
        let mut sol = solution.clone();
        let total_customers: usize = sol.routes().iter().map(|r| r.len()).sum();
        let num_remove = ((total_customers as f64 * degree).round() as usize).max(1);

        for _ in 0..num_remove {
            let assigned: usize = sol.routes().iter().map(|r| r.len()).sum();
            if assigned == 0 {
                break;
            }

            // Pick random assigned customer
            let target = rng.random_range(0..assigned as u64) as usize;
            let mut count = 0;
            let mut removed = false;
            for route in sol.routes_mut() {
                if count + route.len() > target {
                    let pos = target - count;
                    let cid = route.remove(pos);
                    sol.unassigned_mut().push(cid);
                    removed = true;
                    break;
                }
                count += route.len();
            }
            if !removed {
                break;
            }
        }

        sol.remove_empty_routes();
        sol
    }
}

/// Removes customers with highest distance cost (most expensive to serve).
///
/// Identifies customers whose removal yields the largest cost savings,
/// i.e., the "worst-positioned" customers.
pub struct WorstRemoval {
    distances: DistanceMatrix,
}

impl WorstRemoval {
    /// Creates a new worst removal operator.
    pub fn new(distances: DistanceMatrix) -> Self {
        Self { distances }
    }

    /// Computes the cost saving from removing a customer at a given position.
    fn removal_saving(&self, route: &[usize], pos: usize) -> f64 {
        let depot = 0;
        let cid = route[pos];
        let prev = if pos == 0 { depot } else { route[pos - 1] };
        let next = if pos == route.len() - 1 {
            depot
        } else {
            route[pos + 1]
        };

        // Old: prev → cid → next, New: prev → next
        // Saving = old - new (positive means removing saves distance)
        self.distances.get(prev, cid) + self.distances.get(cid, next)
            - self.distances.get(prev, next)
    }
}

impl DestroyOperator<RoutingSolution> for WorstRemoval {
    fn name(&self) -> &str {
        "worst_removal"
    }

    fn destroy<R: Rng>(
        &self,
        solution: &RoutingSolution,
        degree: f64,
        rng: &mut R,
    ) -> RoutingSolution {
        self.destroy_within(solution, degree, rng, &Deadline::start(None))
            .expect("a destroy with no deadline completes")
    }

    /// Stops as soon as `deadline` passes: each removal scans every assigned customer.
    fn destroy_within<R: Rng>(
        &self,
        solution: &RoutingSolution,
        degree: f64,
        rng: &mut R,
        deadline: &Deadline,
    ) -> Option<RoutingSolution> {
        let mut sol = solution.clone();
        let total_customers: usize = sol.routes().iter().map(|r| r.len()).sum();
        let num_remove = ((total_customers as f64 * degree).round() as usize).max(1);

        for _ in 0..num_remove {
            if deadline.passed() {
                return None;
            }
            // Find customer with highest removal saving
            let mut best_saving = f64::NEG_INFINITY;
            let mut best_route = 0;
            let mut best_pos = 0;

            for (ri, route) in sol.routes().iter().enumerate() {
                for pos in 0..route.len() {
                    let saving = self.removal_saving(route, pos);
                    // Add small randomness to break ties
                    let noise = rng.random_range(0.0..0.01f64);
                    if saving + noise > best_saving {
                        best_saving = saving + noise;
                        best_route = ri;
                        best_pos = pos;
                    }
                }
            }

            if best_saving == f64::NEG_INFINITY {
                break;
            }

            let cid = sol.routes_mut()[best_route].remove(best_pos);
            sol.unassigned_mut().push(cid);
        }

        sol.remove_empty_routes();
        Some(sol)
    }
}

/// Removes customers near each other (related removal, Shaw 1998, with the
/// distance between two customers as their relatedness).
///
/// Starts from a random customer and grows the set by one customer at a time,
/// most often one of the nearest to those already removed: the choice is rank
/// `⌊yᵖ·n⌋` of the `n` left, nearest first, with `y` uniform in `[0, 1)` and
/// `p` = 6 (Ropke & Pisinger 2006). Without that draw the same first customer
/// would always take the same set with it. Only the order of the distances is
/// read, so the unit they are in does not matter.
///
/// # Complexity
///
/// O(k·n) for `k` removals among `n` customers.
///
/// # Reference
///
/// Shaw, P. (1998). "Using Constraint Programming and Local Search Methods
/// to Solve Vehicle Routing Problems", *CP-98*, LNCS 1520, 417-431.
pub struct ShawRemoval {
    distances: DistanceMatrix,
}

impl ShawRemoval {
    /// How strongly the choice leans to the nearest: the exponent of the draw.
    const BIAS: i32 = 6;

    /// Creates a new Shaw removal operator.
    pub fn new(distances: DistanceMatrix) -> Self {
        Self { distances }
    }

    /// The distance between two customers: the mean of the two ways, so it does
    /// not depend on which one is asked about.
    fn apart(&self, a: usize, b: usize) -> f64 {
        (self.distances.get(a, b) + self.distances.get(b, a)) / 2.0
    }
}

impl DestroyOperator<RoutingSolution> for ShawRemoval {
    fn name(&self) -> &str {
        "shaw_removal"
    }

    fn destroy<R: Rng>(
        &self,
        solution: &RoutingSolution,
        degree: f64,
        rng: &mut R,
    ) -> RoutingSolution {
        self.destroy_within(solution, degree, rng, &Deadline::start(None))
            .expect("a destroy with no deadline completes")
    }

    /// Stops as soon as `deadline` passes: choosing each next customer scans every assigned
    /// customer against every removed one, so removing a quarter of a large instance outlasts
    /// a short budget.
    fn destroy_within<R: Rng>(
        &self,
        solution: &RoutingSolution,
        degree: f64,
        rng: &mut R,
        deadline: &Deadline,
    ) -> Option<RoutingSolution> {
        let mut sol = solution.clone();
        let total_customers: usize = sol.routes().iter().map(|r| r.len()).sum();
        let num_remove = ((total_customers as f64 * degree).round() as usize).max(1);

        if total_customers == 0 {
            return Some(sol);
        }

        // Collect all assigned customers
        let mut assigned: Vec<usize> = sol
            .routes()
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();

        // Pick random seed customer
        let seed_idx = rng.random_range(0..assigned.len() as u64) as usize;
        let seed = assigned.remove(seed_idx);

        let mut removed = vec![seed];

        // Remove from solution
        remove_customer(&mut sol, seed);

        // `nearest[i]`: how far `assigned[i]` is from the removed customer closest to it. A
        // removal lowers it only by its own distance, so each step reads one pass over the
        // assigned ones, O(k·n) for k removals instead of O(k²·n) for comparing every one
        // against every removed.
        let mut nearest: Vec<f64> = assigned.iter().map(|&cid| self.apart(seed, cid)).collect();
        let mut order: Vec<usize> = Vec::with_capacity(assigned.len());

        for _ in 1..num_remove {
            if assigned.is_empty() {
                break;
            }
            if deadline.passed() {
                return None;
            }

            let draw: f64 = rng.random_range(0.0..1.0);
            let rank = (draw.powi(Self::BIAS) * assigned.len() as f64) as usize;
            order.clear();
            order.extend(0..assigned.len());
            let (_, &mut chosen, _) = order.select_nth_unstable_by(rank, |&a, &b| {
                nearest[a].total_cmp(&nearest[b]).then(a.cmp(&b))
            });

            let next = assigned.remove(chosen);
            nearest.remove(chosen);
            removed.push(next);
            remove_customer(&mut sol, next);
            for (dist, &cid) in nearest.iter_mut().zip(&assigned) {
                *dist = dist.min(self.apart(next, cid));
            }
        }

        sol.unassigned_mut().extend(&removed);
        sol.remove_empty_routes();
        Some(sol)
    }
}

/// Removes a customer from the solution's routes, returning whether it was in one.
pub(super) fn remove_customer(sol: &mut RoutingSolution, customer_id: usize) -> bool {
    for route in sol.routes_mut() {
        if let Some(pos) = route.iter().position(|&c| c == customer_id) {
            route.remove(pos);
            return true;
        }
    }
    false
}

/// Removes every customer of one route, chosen uniformly among the routes
/// that serve any (route removal, Pisinger & Ropke 2007).
///
/// The other operators remove scattered customers, which repair puts back
/// into the routes they came from; emptying a whole route is the move that
/// lets the search close one -- the only way a plan loses a route, and what a
/// vehicle's fixed cost rewards. `degree` is not read: the route decides how
/// many customers go.
pub struct RouteRemoval;

impl DestroyOperator<RoutingSolution> for RouteRemoval {
    fn name(&self) -> &str {
        "route_removal"
    }

    fn destroy<R: Rng>(
        &self,
        solution: &RoutingSolution,
        _degree: f64,
        rng: &mut R,
    ) -> RoutingSolution {
        let mut sol = solution.clone();
        let served: Vec<usize> = (0..sol.routes().len())
            .filter(|&r| !sol.routes()[r].is_empty())
            .collect();
        if served.is_empty() {
            return sol;
        }
        let r = served[rng.random_range(0..served.len() as u64) as usize];
        let removed = std::mem::take(&mut sol.routes_mut()[r]);
        sol.unassigned_mut().extend(removed);
        sol
    }
}

/// Removes strings of consecutive customers from routes near each other
/// (adjacent string removal, Christiaens & Vanden Berghe 2020).
///
/// Around a random customer it takes the nearest routes, and out of each a
/// string that holds the customer it was reached by: neighbouring routes are
/// opened side by side, so repair can exchange whole stretches between them,
/// where scattered removals leave gaps only the same customers fit. Half the
/// strings keep a customer or more in their middle. About ten customers go,
/// however large the instance; `degree` is not read.
///
/// # Complexity
///
/// O(n log n) for the order of the neighbours.
///
/// # Reference
///
/// Christiaens, J. & Vanden Berghe, G. (2020). "Slack Induction by String
/// Removals for Vehicle Routing Problems", *Transportation Science* 54(2),
/// 417-433.
pub struct StringRemoval {
    distances: DistanceMatrix,
}

impl StringRemoval {
    /// Customers removed on average.
    const MEAN_REMOVED: f64 = 10.0;
    /// The longest string.
    const LONGEST: f64 = 10.0;
    /// How often a string keeps customers in its middle.
    const SPLIT: f64 = 0.5;
    /// How often the kept middle grows by one more customer.
    const GROW: f64 = 0.01;

    /// Creates a new string removal operator.
    pub fn new(distances: DistanceMatrix) -> Self {
        Self { distances }
    }
}

impl DestroyOperator<RoutingSolution> for StringRemoval {
    fn name(&self) -> &str {
        "string_removal"
    }

    fn destroy<R: Rng>(
        &self,
        solution: &RoutingSolution,
        _degree: f64,
        rng: &mut R,
    ) -> RoutingSolution {
        let mut sol = solution.clone();
        let removed = self.take_strings(sol.routes_mut(), rng);
        sol.unassigned_mut().extend(removed);
        sol.remove_empty_routes();
        sol
    }
}

impl StringRemoval {
    /// Takes strings of customers near one another out of `routes` and returns them. A route may
    /// be left empty.
    pub(super) fn take_strings<R: Rng>(
        &self,
        routes: &mut [Vec<usize>],
        rng: &mut R,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        let served: Vec<(usize, usize)> = routes
            .iter()
            .enumerate()
            .flat_map(|(r, route)| route.iter().map(move |&c| (c, r)))
            .collect();
        if served.is_empty() {
            return out;
        }
        let used = routes.iter().filter(|r| !r.is_empty()).count();
        let longest = Self::LONGEST.min(served.len() as f64 / used as f64);
        let most_strings = 4.0 * Self::MEAN_REMOVED / (1.0 + longest) - 1.0;
        let strings = rng.random_range(1.0..most_strings + 1.0) as usize;

        let seed = served[rng.random_range(0..served.len() as u64) as usize].0;
        let mut near: Vec<(f64, usize, usize)> = served
            .iter()
            .map(|&(c, r)| (self.distances.get(seed, c), c, r))
            .collect();
        near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut opened = vec![false; routes.len()];
        let mut left = strings;
        for (_, customer, r) in near {
            if left == 0 {
                break;
            }
            if std::mem::replace(&mut opened[r], true) {
                continue;
            }
            left -= 1;
            let route = &mut routes[r];
            let size = route.len();
            let length = rng.random_range(1.0..longest.min(size as f64) + 1.0) as usize;
            // A split string spans `kept` more customers and leaves them where they are.
            let mut kept = 0;
            if length > 1 && length < size && rng.random_range(0.0..1.0) < Self::SPLIT {
                kept = 1;
                while length + kept < size && rng.random_range(0.0..1.0) < Self::GROW {
                    kept += 1;
                }
            }
            let span = length + kept;
            let at = route
                .iter()
                .position(|&c| c == customer)
                .expect("the customer is served by this route");
            let first = (at + 1).saturating_sub(span);
            let last = at.min(size - span);
            let start = rng.random_range(first as u64..=last as u64) as usize;
            let mut removed: Vec<usize> = route.drain(start..start + span).collect();
            if kept > 0 {
                let from = rng.random_range(1..length as u64) as usize;
                let middle: Vec<usize> = removed.drain(from..from + kept).collect();
                route.splice(start..start, middle);
            }
            out.extend(removed);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Customer;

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

    #[test]
    fn test_random_removal() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1, 2, 3, 4]], vec![], &cust, &dm);
        let op = RandomRemoval;
        let mut rng = u_numflow::random::create_rng(42);
        let destroyed = op.destroy(&sol, 0.5, &mut rng);
        // Should remove ~2 customers
        let assigned: usize = destroyed.routes().iter().map(|r| r.len()).sum();
        assert_eq!(assigned + destroyed.unassigned().len(), 4);
        assert!(!destroyed.unassigned().is_empty());
    }

    #[test]
    fn test_worst_removal() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1, 2, 3, 4]], vec![], &cust, &dm);
        let op = WorstRemoval::new(dm.clone());
        let mut rng = u_numflow::random::create_rng(42);
        let destroyed = op.destroy(&sol, 0.25, &mut rng);
        // Should remove 1 customer (the worst-positioned)
        assert_eq!(destroyed.unassigned().len(), 1);
    }

    #[test]
    fn test_shaw_removal() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1, 2, 3, 4]], vec![], &cust, &dm);
        let op = ShawRemoval::new(dm.clone());
        let mut rng = u_numflow::random::create_rng(42);
        let destroyed = op.destroy(&sol, 0.5, &mut rng);
        assert_eq!(destroyed.unassigned().len(), 2);
    }

    #[test]
    fn test_removal_preserves_all_customers() {
        let (cust, dm) = setup();
        let sol = RoutingSolution::new(vec![vec![1, 2], vec![3, 4]], vec![], &cust, &dm);
        let op = RandomRemoval;
        let mut rng = u_numflow::random::create_rng(42);
        let destroyed = op.destroy(&sol, 0.5, &mut rng);
        let mut all: Vec<usize> = destroyed
            .routes()
            .iter()
            .flat_map(|r| r.iter().copied())
            .chain(destroyed.unassigned().iter().copied())
            .collect();
        all.sort();
        assert_eq!(all, vec![1, 2, 3, 4]);
    }

    /// A destroy whose deadline has passed gives up; the cheap operators ignore it.
    #[test]
    fn a_spent_deadline_cuts_a_scanning_destroy_short() {
        let customers: Vec<Customer> = std::iter::once(Customer::depot(0.0, 0.0))
            .chain((1..=12).map(|i| Customer::new(i, i as f64, (i % 3) as f64, 1, 0.0)))
            .collect();
        let dm = DistanceMatrix::from_customers(&customers);
        let sol = RoutingSolution::new(
            vec![(1..=6).collect(), (7..=12).collect()],
            vec![],
            &customers,
            &dm,
        );
        let mut rng = u_numflow::random::create_rng(1);
        let spent = Deadline::start(Some(0));
        let worst = WorstRemoval::new(dm.clone());
        let shaw = ShawRemoval::new(dm);
        assert!(worst.destroy_within(&sol, 0.5, &mut rng, &spent).is_none());
        assert!(shaw.destroy_within(&sol, 0.5, &mut rng, &spent).is_none());
        assert!(RandomRemoval
            .destroy_within(&sol, 0.5, &mut rng, &spent)
            .is_some());
        let open = Deadline::start(None);
        assert_eq!(
            worst
                .destroy_within(&sol, 0.5, &mut rng, &open)
                .expect("no deadline")
                .unassigned()
                .len(),
            6
        );
    }

    /// Forty customers on a ring with a different demand each fifth, eight routes of five.
    fn ring(scale: f64) -> (Vec<Customer>, DistanceMatrix, RoutingSolution) {
        let customers: Vec<Customer> = std::iter::once(Customer::depot(0.0, 0.0))
            .chain((1..=40).map(|i| {
                let a = i as f64 * 2.399;
                Customer::new(
                    i,
                    scale * (50.0 + 40.0 * a.cos()),
                    scale * (50.0 + 40.0 * a.sin()),
                    1 + (i % 5) as i32,
                    0.0,
                )
            }))
            .collect();
        let dm = DistanceMatrix::from_customers(&customers);
        let routes: Vec<Vec<usize>> = (1..=40usize)
            .collect::<Vec<_>>()
            .chunks(5)
            .map(<[usize]>::to_vec)
            .collect();
        let sol = RoutingSolution::new(routes, vec![], &customers, &dm);
        (customers, dm, sol)
    }

    /// Shaw removal reads each customer's distance to the removed ones incrementally; it
    /// removes the customers a full sort of the plain comparison ranks where the draw falls.
    #[test]
    fn shaw_removal_picks_what_comparing_every_pair_picks() {
        let (_, dm, sol) = ring(1.0);
        let shaw = ShawRemoval::new(dm);
        for seed in 0..20 {
            let mut rng = u_numflow::random::create_rng(seed);
            let got = shaw.destroy(&sol, 0.3, &mut rng);

            let mut rng = u_numflow::random::create_rng(seed);
            let mut assigned: Vec<usize> = (1..=40).collect();
            let num_remove = ((40.0_f64 * 0.3).round() as usize).max(1);
            let first = assigned.remove(rng.random_range(0..assigned.len() as u64) as usize);
            let mut removed = vec![first];
            for _ in 1..num_remove {
                let y: f64 = rng.random_range(0.0..1.0);
                let rank = (y.powi(6) * assigned.len() as f64) as usize;
                let mut ranked: Vec<(f64, usize)> = assigned
                    .iter()
                    .enumerate()
                    .map(|(idx, &cid)| {
                        let near = removed.iter().map(|&r| shaw.apart(r, cid));
                        (near.fold(f64::INFINITY, f64::min), idx)
                    })
                    .collect();
                ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                removed.push(assigned.remove(ranked[rank].1));
            }
            assert_eq!(got.unassigned(), removed.as_slice(), "seed {seed}");
        }
    }

    /// The unit of the distances does not decide who is related to whom.
    #[test]
    fn shaw_removal_does_not_depend_on_the_distance_unit() {
        let (_, near, sol) = ring(1.0);
        let (_, far, _) = ring(1024.0);
        for seed in 0..20 {
            let take = |dm: &DistanceMatrix| {
                let mut rng = u_numflow::random::create_rng(seed);
                let destroyed = ShawRemoval::new(dm.clone()).destroy(&sol, 0.3, &mut rng);
                destroyed.unassigned().to_vec()
            };
            assert_eq!(take(&near), take(&far), "seed {seed}");
        }
    }

    /// A close customer goes before a far one of the same demand.
    #[test]
    fn shaw_removal_takes_the_neighbour_not_the_equal_demand() {
        let mut customers = vec![Customer::depot(0.0, 0.0)];
        // Two clusters far apart; every demand in one has its equal in the other.
        for i in 1..=20 {
            let x = if i <= 10 { 0.0 } else { 1000.0 };
            customers.push(Customer::new(
                i,
                x + (i % 10) as f64,
                5.0,
                (i % 10) as i32,
                0.0,
            ));
        }
        let dm = DistanceMatrix::from_customers(&customers);
        let sol = RoutingSolution::new(
            vec![(1..=10).collect(), (11..=20).collect()],
            vec![],
            &customers,
            &dm,
        );
        let shaw = ShawRemoval::new(dm);
        let mut together = 0;
        for seed in 0..100 {
            let mut rng = u_numflow::random::create_rng(seed);
            let destroyed = shaw.destroy(&sol, 0.1, &mut rng);
            let [a, b] = destroyed.unassigned() else {
                panic!("two customers go");
            };
            together += usize::from((*a <= 10) == (*b <= 10));
        }
        // The draw reaches past the nine neighbours when y⁶ ≥ 9/19: about one time in nine.
        assert!(together >= 80, "{together} of 100 pairs from one cluster");
    }

    /// Strings leave every customer where it was or unassigned, and take one stretch -- or one
    /// with a kept middle -- from each route they open.
    #[test]
    fn string_removal_takes_one_stretch_a_route() {
        let customers: Vec<Customer> = std::iter::once(Customer::depot(0.0, 0.0))
            .chain((1..=120).map(|i| {
                let a = i as f64 * 0.7;
                Customer::new(i, a.cos() * i as f64, a.sin() * i as f64, 1, 0.0)
            }))
            .collect();
        let dm = DistanceMatrix::from_customers(&customers);
        let ids: Vec<usize> = (1..=120).collect();
        let routes: Vec<Vec<usize>> = ids.chunks(12).map(<[usize]>::to_vec).collect();
        let sol = RoutingSolution::new(routes.clone(), vec![], &customers, &dm);
        let strings = StringRemoval::new(dm);
        let (mut total, mut split) = (0, 0);
        for seed in 0..500 {
            let mut rng = u_numflow::random::create_rng(seed);
            let destroyed = strings.destroy(&sol, 0.1, &mut rng);
            total += destroyed.unassigned().len();
            for before in &routes {
                let gone: Vec<usize> = (0..before.len())
                    .filter(|&p| destroyed.unassigned().contains(&before[p]))
                    .collect();
                let gaps = gone.windows(2).filter(|w| w[1] > w[0] + 1).count();
                assert!(gone.len() <= 10 && gaps <= 1, "seed {seed}: {gone:?}");
                split += gaps;
                let kept: Vec<usize> = before
                    .iter()
                    .copied()
                    .filter(|c| !destroyed.unassigned().contains(c))
                    .collect();
                assert!(
                    kept.is_empty() || destroyed.routes().contains(&kept),
                    "seed {seed}: the rest keeps its order"
                );
            }
        }
        let mean = total as f64 / 500.0;
        assert!((7.0..13.0).contains(&mean), "{mean} customers on average");
        assert!(split > 0, "some strings keep their middle");
    }

    /// Nothing to take from an empty plan, and a plan of one customer gives it.
    #[test]
    fn string_removal_on_the_smallest_plans() {
        let (cust, dm) = setup();
        let mut rng = u_numflow::random::create_rng(1);
        let strings = StringRemoval::new(dm.clone());
        let empty = RoutingSolution::new(vec![], vec![1, 2, 3, 4], &cust, &dm);
        assert_eq!(strings.destroy(&empty, 0.5, &mut rng).unassigned().len(), 4);
        let one = RoutingSolution::new(vec![vec![3]], vec![], &cust, &dm);
        let destroyed = strings.destroy(&one, 0.5, &mut rng);
        assert_eq!(destroyed.unassigned(), [3]);
        assert!(destroyed.routes().is_empty());
    }
}
