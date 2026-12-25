//! A phase before the search that serves the customers with fewer routes.

use rand::{Rng, RngExt};
use u_metaheur::alns::{AlnsProblem, DestroyOperator, RepairOperator};
use u_metaheur::Deadline;

use super::destroy::StringRemoval;
use super::problem::RoutingAlnsProblem;
use super::repair::BlinkInsertion;
use super::solution_repr::RoutingSolution;

/// Where the temperature starts, as a share of the mean distance between two stops of the start.
const WARM: f64 = 0.75;
/// The share of its start the temperature ends at.
const COOLING: f64 = 0.01;

/// Looks for a plan of `problem` with fewer routes than `start`, in at most `rounds` rounds and
/// until `deadline` passes; `start` itself when none is found that costs less (a route's price
/// included, [`RoutingAlnsProblem::with_route_cost`]) or `start` leaves customers out.
///
/// A search that prices a route rarely empties one: on the way every plan costs more. Here one
/// route is taken out whole and its customers wait. Each round removes strings of customers
/// ([`StringRemoval`]) and puts back all that fit, those that wait too, in no more routes than are
/// left ([`BlinkInsertion::with_max_routes`]). How often each customer was left out is counted, and
/// the round is kept when fewer wait, when those that wait were left out less often together --
/// trading a customer that rarely fits for one that does -- or, with as many waiting, when
/// simulated annealing takes the distance. Once nobody waits the plan is noted and the route whose
/// customers were left out least often goes next, down to what the demand needs.
///
/// The idea of counting absences is that of the fleet minimization of Christiaens & Vanden Berghe
/// (2020), "Slack Induction by String Removals for Vehicle Routing Problems", *Transportation
/// Science* 54(2), 417-433; the rules above are this crate's own.
///
/// # Complexity
///
/// O(n log n + u·n) a round, for `u` customers put back over `n`.
pub fn fewer_routes<R: Rng>(
    problem: &RoutingAlnsProblem,
    start: RoutingSolution,
    rounds: usize,
    deadline: &Deadline,
    rng: &mut R,
) -> RoutingSolution {
    let least = problem.least_routes();
    let mut best_count = driven(&start);
    if !start.unassigned().is_empty() || best_count <= least || rounds == 0 {
        return start;
    }
    let customers = problem.customers();
    let ruin = StringRemoval::new(problem.distances().clone());
    let mut fill = BlinkInsertion::new(
        problem.distances().clone(),
        customers.to_vec(),
        problem.capacity(),
    )
    .with_limits(problem.limits())
    .with_max_routes(best_count - 1);

    let legs = (customers.len() - 1 + best_count) as f64;
    let warm = WARM * start.total_distance() / legs;
    let mut absences = vec![0u64; customers.len()];
    let mut best: Option<RoutingSolution> = None;
    let mut current = without_a_route(problem, &start, &absences);

    for round in 0..rounds {
        let Some(ruined) = ruin.destroy_within(&current, 0.0, rng, deadline) else {
            break;
        };
        let Some(next) = fill.repair_within(&ruined, rng, deadline) else {
            break;
        };
        let spent = (round as f64 / rounds as f64).max(deadline.elapsed_fraction().unwrap_or(0.0));
        let temperature = warm * COOLING.powf(spent);
        let (waiting, waited) = (next.unassigned().len(), current.unassigned().len());
        let kept = waiting < waited
            || absent(&absences, next.unassigned()) < absent(&absences, current.unassigned())
            || (waiting == waited && {
                let worse = travel(&next) - travel(&current);
                worse < 0.0 || rng.random_range(0.0..1.0) < (-worse / temperature).exp()
            });
        for &customer in next.unassigned() {
            absences[customer] += 1;
        }
        if !kept {
            continue;
        }
        if waiting > 0 {
            current = next;
            continue;
        }
        best_count = driven(&next);
        fill = fill.with_max_routes(best_count - 1);
        current = without_a_route(problem, &next, &absences);
        best = Some(next);
        if best_count <= least {
            break;
        }
    }

    match best {
        Some(best) if problem.cost(&best) < problem.cost(&start) => best,
        _ => start,
    }
}

/// Routes that serve a customer.
fn driven(plan: &RoutingSolution) -> usize {
    plan.routes().iter().filter(|r| !r.is_empty()).count()
}

fn travel(plan: &RoutingSolution) -> f64 {
    plan.total_distance() + plan.lateness_cost()
}

/// How often `customers` were left out, together.
fn absent(absences: &[u64], customers: &[usize]) -> u64 {
    customers.iter().map(|&c| absences[c]).sum()
}

/// `plan` without the route whose customers were left out least often: they wait.
fn without_a_route(
    problem: &RoutingAlnsProblem,
    plan: &RoutingSolution,
    absences: &[u64],
) -> RoutingSolution {
    let mut routes: Vec<Vec<usize>> = plan
        .routes()
        .iter()
        .filter(|r| !r.is_empty())
        .cloned()
        .collect();
    let mut waiting = plan.unassigned().to_vec();
    if let Some(r) = (0..routes.len()).min_by_key(|&r| absent(absences, &routes[r])) {
        waiting.extend(routes.remove(r));
    }
    RoutingSolution::new(routes, waiting, problem.customers(), problem.distances())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::DistanceMatrix;
    use crate::evaluation::{route_feasible, RouteLimits};
    use crate::models::{Customer, TimeWindow};
    use u_numflow::random::create_rng;

    /// `n` customers on a grid, each of demand 10.
    fn grid(n: usize, window: Option<(f64, f64)>) -> (Vec<Customer>, DistanceMatrix) {
        let mut customers = vec![Customer::depot(0.0, 0.0)];
        for i in 1..=n {
            let c = Customer::new(i, (i % 7) as f64 * 3.0, (i / 7) as f64 * 4.0, 10, 0.0);
            customers.push(match window {
                Some((open, close)) if i % 2 == 0 => {
                    c.with_time_window(TimeWindow::new(open, close).expect("a window"))
                }
                _ => c,
            });
        }
        let distances = DistanceMatrix::from_customers(&customers);
        (customers, distances)
    }

    fn one_each(n: usize, customers: &[Customer], distances: &DistanceMatrix) -> RoutingSolution {
        RoutingSolution::new(
            (1..=n).map(|c| vec![c]).collect(),
            vec![],
            customers,
            distances,
        )
    }

    #[test]
    fn a_plan_of_one_route_each_comes_down_to_what_the_demand_needs() {
        let (customers, distances) = grid(24, None);
        let start = one_each(24, &customers, &distances);
        let problem = RoutingAlnsProblem::new(customers, distances, 60).with_route_cost(1000.0);
        let plan = fewer_routes(
            &problem,
            start,
            2000,
            &Deadline::start(None),
            &mut create_rng(1),
        );
        assert_eq!(driven(&plan), 4);
        let mut served = plan.routes().concat();
        served.sort_unstable();
        assert_eq!(served, (1..=24).collect::<Vec<_>>());
        assert!(plan.unassigned().is_empty());
    }

    #[test]
    fn every_plan_it_returns_keeps_the_windows_limits_and_load() {
        for seed in 0..12 {
            let (customers, distances) = grid(20, Some((5.0, 30.0)));
            let start = one_each(20, &customers, &distances);
            let limits = RouteLimits {
                max_distance: Some(80.0),
                ..RouteLimits::NONE
            };
            let problem = RoutingAlnsProblem::new(customers.clone(), distances.clone(), 70)
                .with_limits(limits)
                .with_route_cost(500.0);
            let plan = fewer_routes(
                &problem,
                start,
                300,
                &Deadline::start(None),
                &mut create_rng(seed),
            );
            assert!(driven(&plan) < 20 && plan.unassigned().is_empty());
            for route in plan.routes() {
                assert!(route.len() <= 7);
                assert!(route_feasible(route, 0, &distances, &customers, &limits));
            }
        }
    }

    /// A route that costs nothing is worth emptying only for a shorter plan, and no round is no
    /// change.
    #[test]
    fn the_start_is_given_back_when_nothing_costs_less() {
        let (customers, distances) = grid(24, None);
        let start = one_each(24, &customers, &distances);
        let spent = Deadline::start(Some(0));
        let problem = RoutingAlnsProblem::new(customers, distances, 60).with_route_cost(1000.0);
        let mut rng = create_rng(1);
        let same = fewer_routes(&problem, start.clone(), 0, &Deadline::start(None), &mut rng);
        assert_eq!(same.routes(), start.routes());
        let same = fewer_routes(&problem, start.clone(), 2000, &spent, &mut rng);
        assert_eq!(same.routes(), start.routes());
    }
}
