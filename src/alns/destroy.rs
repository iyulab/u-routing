//! Destroy operators for ALNS-based VRP optimization.
//!
//! # Operators
//!
//! - [`RandomRemoval`] — Removes random customers
//! - [`WorstRemoval`] — Removes customers with highest removal cost savings
//! - [`ShawRemoval`] — Removes related (nearby) customers
//!
//! # Reference
//!
//! Ropke, S. & Pisinger, D. (2006). "An Adaptive Large Neighborhood Search
//! Heuristic for the Pickup and Delivery Problem with Time Windows",
//! *Transportation Science* 40(4), 455-472.

use rand::{Rng, RngExt};
use u_metaheur::alns::DestroyOperator;
use u_metaheur::Deadline;

use crate::distance::DistanceMatrix;
use crate::models::Customer;

use super::solution_repr::RoutingSolution;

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

/// Removes related (nearby) customers using Shaw (1998) relatedness measure.
///
/// Starts from a random customer and iteratively removes the most
/// related (closest) unremoved customer to those already removed.
///
/// # Reference
///
/// Shaw, P. (1998). "Using Constraint Programming and Local Search Methods
/// to Solve Vehicle Routing Problems", *CP-98*, LNCS 1520, 417-431.
pub struct ShawRemoval {
    distances: DistanceMatrix,
    customers: Vec<Customer>,
}

impl ShawRemoval {
    /// Creates a new Shaw removal operator.
    pub fn new(distances: DistanceMatrix, customers: Vec<Customer>) -> Self {
        Self {
            distances,
            customers,
        }
    }

    /// Relatedness: inverse distance (the mean of the two ways, so it does not
    /// depend on which customer is asked about) + demand similarity.
    fn relatedness(&self, a: usize, b: usize) -> f64 {
        let dist = (self.distances.get(a, b) + self.distances.get(b, a)) / 2.0;
        let demand_diff = (self.customers[a].demand() - self.customers[b].demand()).abs() as f64;
        // Higher relatedness = more similar
        1.0 / (dist + 0.1) + 1.0 / (demand_diff + 1.0)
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

        // `related[i]`: how related `assigned[i]` is to the removed customer it is closest to
        // (the maximum over the removed ones). A customer's removal raises it only by its own
        // relatedness, so each step reads one pass over the assigned ones, O(k·n) for k removals
        // instead of O(k²·n) for comparing every one against every removed.
        let mut related: Vec<f64> = assigned
            .iter()
            .map(|&cid| self.relatedness(seed, cid))
            .collect();

        for _ in 1..num_remove {
            if assigned.is_empty() {
                break;
            }
            if deadline.passed() {
                return None;
            }

            // Find most related unremoved customer to any removed customer
            let mut best_relatedness = f64::NEG_INFINITY;
            let mut best_idx = 0;
            for (idx, &rel) in related.iter().enumerate() {
                if rel > best_relatedness {
                    best_relatedness = rel;
                    best_idx = idx;
                }
            }

            let next = assigned.remove(best_idx);
            related.remove(best_idx);
            removed.push(next);
            remove_customer(&mut sol, next);
            for (rel, &cid) in related.iter_mut().zip(&assigned) {
                *rel = rel.max(self.relatedness(next, cid));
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
        let op = ShawRemoval::new(dm.clone(), cust.clone());
        let mut rng = u_numflow::random::create_rng(42);
        let destroyed = op.destroy(&sol, 0.5, &mut rng);
        // Should remove ~2 related customers
        assert_eq!(destroyed.unassigned().len(), 2);
        // Removed customers should be close to each other (on a line, consecutive IDs)
        let removed = destroyed.unassigned();
        assert!((removed[0] as i32 - removed[1] as i32).unsigned_abs() <= 2);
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
        let shaw = ShawRemoval::new(dm, customers);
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

    /// Shaw removal reads each customer's relatedness to the removed ones incrementally; it
    /// removes the customers the plain comparison of every one against every removed one picks.
    #[test]
    fn shaw_removal_picks_what_comparing_every_pair_picks() {
        let customers: Vec<Customer> = std::iter::once(Customer::depot(0.0, 0.0))
            .chain((1..=40).map(|i| {
                let a = i as f64 * 2.399;
                Customer::new(
                    i,
                    50.0 + 40.0 * a.cos(),
                    50.0 + 40.0 * a.sin(),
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
        let shaw = ShawRemoval::new(dm, customers);
        for seed in 0..20 {
            let mut rng = u_numflow::random::create_rng(seed);
            let got = shaw.destroy(&sol, 0.3, &mut rng);

            let mut rng = u_numflow::random::create_rng(seed);
            let mut assigned: Vec<usize> = (1..=40).collect();
            let num_remove = ((40.0_f64 * 0.3).round() as usize).max(1);
            let first = assigned.remove(rng.random_range(0..assigned.len() as u64) as usize);
            let mut removed = vec![first];
            for _ in 1..num_remove {
                let mut best = (f64::NEG_INFINITY, 0);
                for (idx, &cid) in assigned.iter().enumerate() {
                    let rel = removed
                        .iter()
                        .map(|&r| shaw.relatedness(r, cid))
                        .fold(f64::NEG_INFINITY, f64::max);
                    if rel > best.0 {
                        best = (rel, idx);
                    }
                }
                removed.push(assigned.remove(best.1));
            }
            assert_eq!(got.unassigned(), removed.as_slice(), "seed {seed}");
        }
    }
}
