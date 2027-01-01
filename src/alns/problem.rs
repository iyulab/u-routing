//! ALNS problem definition for vehicle routing.
//!
//! Implements the [`AlnsProblem`](u_metaheur::alns::AlnsProblem) trait
//! for capacitated VRP, enabling the ALNS runner to optimize routing solutions.

use rand::Rng;
use u_metaheur::alns::AlnsProblem;
use u_metaheur::Deadline;

use crate::constructive::clarke_wright_savings;
use crate::distance::DistanceMatrix;
use crate::evaluation::{lateness_bound, RouteLimits};
use crate::models::Customer;

use super::improve::{nearest, Improver};
use super::solution_repr::RoutingSolution;

/// ALNS problem for capacitated vehicle routing.
///
/// # Examples
///
/// ```
/// use u_routing::models::{Customer, Vehicle};
/// use u_routing::distance::DistanceMatrix;
/// use u_routing::alns::{RoutingAlnsProblem, RoutingSolution};
/// use u_routing::alns::destroy::RandomRemoval;
/// use u_routing::alns::repair::GreedyInsertion;
/// use u_metaheur::alns::{AlnsConfig, AlnsRunner, AlnsProblem};
///
/// let customers = vec![
///     Customer::depot(0.0, 0.0),
///     Customer::new(1, 1.0, 0.0, 10, 0.0),
///     Customer::new(2, 2.0, 0.0, 10, 0.0),
///     Customer::new(3, 3.0, 0.0, 10, 0.0),
/// ];
/// let dm = DistanceMatrix::from_customers(&customers);
/// let capacity = 30;
///
/// let problem = RoutingAlnsProblem::new(customers.clone(), dm.clone(), capacity);
/// let destroy_ops = vec![RandomRemoval];
/// let repair_ops = vec![GreedyInsertion::new(dm, customers, capacity)];
/// let config = AlnsConfig::default()
///     .with_max_iterations(100)
///     .with_seed(42);
///
/// let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
/// assert!(result.best_cost < f64::INFINITY);
/// ```
pub struct RoutingAlnsProblem {
    customers: Vec<Customer>,
    distances: DistanceMatrix,
    capacity: i32,
    limits: RouteLimits,
    route_cost: f64,
    /// The most the lateness of a complete solution can cost (0 with no soft window).
    lateness_bound: f64,
    /// Every customer's nearest others.
    near: Vec<Vec<usize>>,
    start: Option<RoutingSolution>,
}

impl RoutingAlnsProblem {
    /// Creates a new routing ALNS problem.
    pub fn new(customers: Vec<Customer>, distances: DistanceMatrix, capacity: i32) -> Self {
        let lateness_bound = lateness_bound(&customers, &distances);
        let near = nearest(&distances, customers.len());
        Self {
            customers,
            distances,
            capacity,
            limits: RouteLimits::NONE,
            route_cost: 0.0,
            lateness_bound,
            near,
            start: None,
        }
    }

    /// Adds `route_cost` (distance units — a vehicle's
    /// [`fixed_cost_in_distance`](crate::models::Vehicle::fixed_cost_in_distance))
    /// for every route that serves a customer: the search minimizes total
    /// distance plus this per route. 0 by default.
    pub fn with_route_cost(mut self, route_cost: f64) -> Self {
        self.route_cost = route_cost;
        self
    }

    /// Plans every route within these distance and duration limits (none by
    /// default). Give the repair operators the same limits.
    pub fn with_limits(mut self, limits: RouteLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Starts the search from this plan instead of the savings solution.
    pub fn with_start(mut self, start: RoutingSolution) -> Self {
        self.start = Some(start);
        self
    }

    pub(super) fn customers(&self) -> &[Customer] {
        &self.customers
    }

    pub(super) fn distances(&self) -> &DistanceMatrix {
        &self.distances
    }

    pub(super) fn capacity(&self) -> i32 {
        self.capacity
    }

    pub(super) fn limits(&self) -> RouteLimits {
        self.limits
    }

    /// No plan that serves every customer has fewer routes: the demand over the capacity. Pairs
    /// unload on the way, so theirs says nothing.
    pub(super) fn least_routes(&self) -> usize {
        if self.customers.iter().any(|c| c.delivery_index().is_some()) {
            return 1;
        }
        let demand: i64 = self.customers.iter().map(|c| i64::from(c.demand())).sum();
        let capacity = i64::from(self.capacity.max(1));
        usize::try_from((demand + capacity - 1) / capacity).map_or(1, |n| n.max(1))
    }
}

impl AlnsProblem for RoutingAlnsProblem {
    type Solution = RoutingSolution;

    fn initial_solution<R: Rng>(&self, _rng: &mut R) -> RoutingSolution {
        if let Some(start) = &self.start {
            return start.clone();
        }
        // Clarke-Wright savings: a good solution in a fraction of a second at any size, where a
        // nearest-neighbour tour is some 10 % worse on a map of a thousand customers and a search
        // too short to finish an iteration would hand it back as the answer. The routes keep
        // the time windows and the vehicle's limits (the repair operators only ever insert
        // feasibly, so a late or too-long seed would stay that way).
        let vehicle = self.limits.vehicle(self.capacity);
        let seed = clarke_wright_savings(&self.customers, &self.distances, &vehicle);

        let routes: Vec<Vec<usize>> = seed.routes().iter().map(|r| r.customer_ids()).collect();
        let unassigned: Vec<usize> = seed.unassigned().to_vec();

        RoutingSolution::new(routes, unassigned, &self.customers, &self.distances)
    }

    /// Local search on the routes the iteration changed: customers move, change places and routes
    /// change tails between them and the routes of near customers, and then each is reordered.
    fn improve(
        &self,
        mut candidate: RoutingSolution,
        previous: &RoutingSolution,
        deadline: &Deadline,
    ) -> RoutingSolution {
        // The order of a route with pairs decides its peak load, so the capacity is one of the
        // limits here whether or not the caller put it there.
        let limits = RouteLimits {
            capacity: Some(self.capacity),
            ..self.limits
        };
        let improver = Improver {
            customers: &self.customers,
            distances: &self.distances,
            capacity: self.capacity,
            limits: &limits,
            route_cost: self.route_cost,
        };
        let routes = std::mem::take(candidate.routes_mut());
        *candidate.routes_mut() = improver.improve(routes, previous.routes(), &self.near, deadline);
        candidate.recalculate(&self.distances, &self.customers);
        candidate
    }

    fn cost(&self, solution: &RoutingSolution) -> f64 {
        // Penalize unassigned customers heavily
        // (and more than any lateness can cost, with soft windows: leaving a customer out must not
        // beat serving it late)
        let unassigned_penalty =
            solution.unassigned().len() as f64 * (10_000.0 + self.lateness_bound);
        let routes = solution.routes().iter().filter(|r| !r.is_empty()).count();
        solution.total_distance()
            + solution.lateness_cost()
            + self.route_cost * routes as f64
            + unassigned_penalty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use u_metaheur::alns::{AlnsConfig, AlnsRunner};

    use super::super::destroy::{RandomRemoval, ShawRemoval, WorstRemoval};
    use super::super::repair::{GreedyInsertion, RegretInsertion};

    fn setup() -> (Vec<Customer>, DistanceMatrix) {
        let customers = vec![
            Customer::depot(0.0, 0.0),
            Customer::new(1, 1.0, 0.0, 10, 0.0),
            Customer::new(2, 2.0, 0.0, 10, 0.0),
            Customer::new(3, 3.0, 0.0, 10, 0.0),
        ];
        let dm = DistanceMatrix::from_customers(&customers);
        (customers, dm)
    }

    #[test]
    fn test_initial_solution() {
        let (cust, dm) = setup();
        let problem = RoutingAlnsProblem::new(cust, dm, 30);
        let mut rng = u_numflow::random::create_rng(42);
        let sol = problem.initial_solution(&mut rng);
        let total: usize = sol.routes().iter().map(|r| r.len()).sum();
        assert_eq!(total, 3);
        assert!(sol.unassigned().is_empty());
    }

    #[test]
    fn test_cost_penalizes_unassigned() {
        let (cust, dm) = setup();
        let problem = RoutingAlnsProblem::new(cust.clone(), dm.clone(), 30);
        let sol_full = RoutingSolution::new(vec![vec![1, 2, 3]], vec![], &cust, &dm);
        let sol_partial = RoutingSolution::new(vec![vec![1, 2]], vec![3], &cust, &dm);
        assert!(problem.cost(&sol_partial) > problem.cost(&sol_full));
    }

    #[test]
    fn test_alns_runner_basic() {
        let (cust, dm) = setup();
        let capacity = 30;
        let problem = RoutingAlnsProblem::new(cust.clone(), dm.clone(), capacity);
        let destroy_ops = vec![RandomRemoval];
        let repair_ops = vec![GreedyInsertion::new(dm, cust, capacity)];
        let config = AlnsConfig::default().with_max_iterations(200).with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
        assert!(result.best_cost < f64::INFINITY);
        assert!(result.best.unassigned().is_empty());
    }

    #[test]
    fn test_alns_runner_worst_removal() {
        let (cust, dm) = setup();
        let capacity = 30;
        let problem = RoutingAlnsProblem::new(cust.clone(), dm.clone(), capacity);
        let destroy_ops = vec![WorstRemoval::new(dm.clone())];
        let repair_ops = vec![GreedyInsertion::new(dm, cust, capacity)];
        let config = AlnsConfig::default().with_max_iterations(200).with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
        assert!(result.best_cost < f64::INFINITY);
        assert!(result.best.unassigned().is_empty());
    }

    #[test]
    fn test_alns_runner_shaw_regret() {
        let (cust, dm) = setup();
        let capacity = 30;
        let problem = RoutingAlnsProblem::new(cust.clone(), dm.clone(), capacity);
        let destroy_ops = vec![ShawRemoval::new(dm.clone())];
        let repair_ops = vec![RegretInsertion::new(dm, cust, capacity)];
        let config = AlnsConfig::default().with_max_iterations(200).with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
        assert!(result.best_cost < f64::INFINITY);
        assert!(result.best.unassigned().is_empty());
    }

    /// The seed solution keeps the driver's break: its routes are feasible with the break placed.
    #[test]
    fn the_initial_solution_keeps_the_drivers_break() {
        use crate::evaluation::route_feasible;
        use crate::models::{TimeWindow, VehicleBreak};
        let mut customers = vec![Customer::depot(0.0, 0.0)];
        for i in 1..=4 {
            customers.push(
                Customer::new(i, 10.0 * i as f64, 0.0, 1, 2.0)
                    .with_time_window(TimeWindow::new(0.0, 60.0).expect("window")),
            );
        }
        let dm = DistanceMatrix::from_customers(&customers);
        let limits = RouteLimits {
            rest: Some(VehicleBreak::new(5.0, 40.0, 20.0)),
            ..RouteLimits::NONE
        };
        let problem =
            RoutingAlnsProblem::new(customers.clone(), dm.clone(), 10).with_limits(limits);
        let mut rng = u_numflow::random::create_rng(3);
        let sol = problem.initial_solution(&mut rng);
        assert!(sol.routes().len() > 1, "{:?}", sol.routes());
        for route in sol.routes() {
            assert!(
                route_feasible(route, 0, &dm, &customers, &limits),
                "{route:?}"
            );
        }
    }
    /// A run on an instance of pickup-delivery pairs keeps every pair whole and in order, every
    /// route within the vehicle's load, and ends no worse than the seed.
    #[test]
    fn a_run_on_pairs_serves_them_whole_and_in_order() {
        use crate::alns::{Destroy, Repair};
        use crate::evaluation::{route_feasible, route_peak_load};
        let mut customers = vec![Customer::depot(0.0, 0.0)];
        for k in 0..8_usize {
            let a = std::f64::consts::TAU * k as f64 / 8.0;
            let (pickup, delivery) = (1 + 2 * k, 2 + 2 * k);
            customers.push(
                Customer::new(pickup, 10.0 * a.cos(), 10.0 * a.sin(), 4, 0.0).pickup_of(delivery),
            );
            customers.push(
                Customer::new(delivery, 20.0 * a.cos(), 20.0 * a.sin(), 0, 0.0).delivery_of(pickup),
            );
        }
        let dm = DistanceMatrix::from_customers(&customers);
        let capacity = 8;
        let problem = RoutingAlnsProblem::new(customers.clone(), dm.clone(), capacity);
        let destroy_ops = vec![
            Destroy::Random(RandomRemoval),
            Destroy::Worst(WorstRemoval::new(dm.clone())),
            Destroy::Shaw(ShawRemoval::new(dm.clone())),
            Destroy::Route(crate::alns::destroy::RouteRemoval),
        ];
        let repair_ops = vec![
            Repair::Greedy(GreedyInsertion::new(
                dm.clone(),
                customers.clone(),
                capacity,
            )),
            Repair::Regret(RegretInsertion::new(
                dm.clone(),
                customers.clone(),
                capacity,
            )),
        ];
        let config = AlnsConfig::default().with_max_iterations(300).with_seed(7);
        let seed = problem.initial_solution(&mut u_numflow::random::create_rng(7));
        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();

        assert!(result.best.unassigned().is_empty(), "{:?}", result.best);
        assert!(result.best_cost <= problem.cost(&seed) + 1e-9);
        let mut served = 0;
        for route in result.best.routes() {
            assert!(
                route_feasible(route, 0, &dm, &customers, &RouteLimits::NONE),
                "{route:?}"
            );
            assert!(route_peak_load(route, &customers) <= capacity, "{route:?}");
            served += route.len();
        }
        assert_eq!(served, 16);
    }

    #[test]
    fn the_start_is_planned_with_the_skills_of_the_vehicle() {
        use crate::models::SkillSet;
        let skill = SkillSet::from_bits(1);
        let mut customers = vec![Customer::depot(0.0, 0.0)];
        for i in 1..=8usize {
            customers.push(Customer::new(i, i as f64, 0.0, 1, 0.0).with_skills(skill));
        }
        let dm = DistanceMatrix::from_customers(&customers);
        let start = |has: SkillSet| {
            let limits = RouteLimits {
                skills: Some(has),
                ..RouteLimits::NONE
            };
            RoutingAlnsProblem::new(customers.clone(), dm.clone(), 4)
                .with_limits(limits)
                .initial_solution(&mut u_numflow::random::create_rng(1))
        };
        let able = start(skill);
        assert!(able.unassigned().is_empty(), "{able:?}");
        assert_eq!(able.routes().len(), 2, "{able:?}");
        assert_eq!(start(SkillSet::NONE).unassigned().len(), 8);
    }
}
