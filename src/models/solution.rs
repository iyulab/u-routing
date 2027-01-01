//! Solution and violation types.

use super::Route;

/// A type of constraint violation in a route or solution.
#[derive(Debug, Clone, PartialEq)]
pub enum ViolationType {
    /// Vehicle capacity exceeded.
    CapacityExceeded {
        /// Route index in the solution.
        route_index: usize,
        /// Load that exceeded capacity.
        load: i32,
        /// Vehicle capacity.
        capacity: i32,
    },
    /// Arrival after the customer's time window closes.
    TimeWindowViolated {
        /// Route index.
        route_index: usize,
        /// Customer ID where violation occurred.
        customer_id: usize,
        /// Actual arrival time.
        arrival: f64,
        /// Time window due date.
        due: f64,
    },
    /// Route distance exceeds vehicle's maximum.
    MaxDistanceExceeded {
        /// Route index.
        route_index: usize,
        /// Actual distance.
        distance: f64,
        /// Maximum allowed distance.
        max_distance: f64,
    },
    /// Route duration exceeds vehicle's maximum.
    MaxDurationExceeded {
        /// Route index.
        route_index: usize,
        /// Actual duration.
        duration: f64,
        /// Maximum allowed duration.
        max_duration: f64,
    },
    /// The driver's break ([`crate::models::VehicleBreak`]) cannot be placed: the vehicle is still
    /// out when the break is due and no stop of the route lets it start by its latest time without
    /// closing a hard window behind it.
    BreakNotPlaceable {
        /// Route index.
        route_index: usize,
    },
    /// The route visits a customer that asks for skills its vehicle does not have
    /// ([`Customer::skills`](crate::models::Customer::skills)).
    SkillMissing {
        /// Route index.
        route_index: usize,
        /// The customer.
        customer_id: usize,
        /// The route's vehicle.
        vehicle_id: usize,
    },
    /// A delivery is visited before its pickup on the same route.
    PairOrder {
        /// Route index.
        route_index: usize,
        /// The pickup's customer ID.
        pickup_id: usize,
        /// The delivery's customer ID.
        delivery_id: usize,
    },
    /// A pickup and its delivery are not on one route: on two routes, or one of them is on a
    /// route and the other is reported unassigned or missing.
    PairSplit {
        /// The pickup's customer ID.
        pickup_id: usize,
        /// The delivery's customer ID.
        delivery_id: usize,
    },
    /// No start times keep this link ([`Customer::with_link`](super::Customer::with_link)): the
    /// routes of its customers wait for each other, or their way there takes longer than it allows.
    LinkBroken {
        /// The customer that states the link.
        from_id: usize,
        /// The customer it names.
        to_id: usize,
    },
    /// One customer of a link is served and the other is not.
    LinkSplit {
        /// The customer that states the link.
        from_id: usize,
        /// The customer it names.
        to_id: usize,
    },
    /// A route visits something that is not a customer of the problem: an id
    /// past the last customer, or the depot.
    UnknownCustomer {
        /// Route index.
        route_index: usize,
        /// The id visited.
        customer_id: usize,
    },
    /// A customer is visited more than once -- on two routes, or twice on one.
    CustomerVisitedTwice {
        /// The customer.
        customer_id: usize,
        /// The route of the repeated visit.
        route_index: usize,
    },
    /// A customer is on no route and not reported unassigned.
    CustomerMissing {
        /// The customer.
        customer_id: usize,
    },
    /// A customer is reported unassigned but a route serves it, or is not a
    /// customer of the problem.
    WronglyUnassigned {
        /// The customer id reported.
        customer_id: usize,
    },
    /// A route's vehicle is not in the fleet.
    UnknownVehicle {
        /// Route index.
        route_index: usize,
        /// The vehicle index given.
        vehicle_id: usize,
    },
    /// A vehicle type drives more routes than there are vehicles of it
    /// ([`Fleet::counts`](crate::evaluation::Fleet)).
    FleetCountExceeded {
        /// Route index of the first route past the count.
        route_index: usize,
        /// The vehicle type.
        vehicle_id: usize,
        /// How many vehicles of the type there are.
        count: usize,
    },
    /// The plan uses more routes than the fleet allows.
    TooManyRoutes {
        /// Routes used.
        routes: usize,
        /// Routes allowed.
        max_routes: usize,
    },
    /// A route's reported distance differs from its own, depot to depot.
    DistanceMismatch {
        /// Route index.
        route_index: usize,
        /// The distance reported.
        reported: f64,
        /// The route's distance, depot to depot.
        actual: f64,
    },
    /// A route's reported lateness cost differs from its own.
    LatenessMismatch {
        /// Route index.
        route_index: usize,
        /// The lateness cost reported.
        reported: f64,
        /// The route's own: each soft window's lateness times its penalty, summed.
        actual: f64,
    },
}

/// A constraint violation in a solution.
#[derive(Debug, Clone, PartialEq)]
pub struct Violation {
    /// The type of violation.
    pub kind: ViolationType,
}

impl Violation {
    /// Creates a new violation.
    pub fn new(kind: ViolationType) -> Self {
        Self { kind }
    }
}

/// A complete solution to a routing problem.
///
/// Contains a set of routes and optionally unassigned customers.
///
/// # Examples
///
/// ```
/// use u_routing::models::{Solution, Route};
///
/// let mut sol = Solution::new();
/// sol.add_route(Route::new(0));
/// assert_eq!(sol.num_routes(), 1);
/// assert_eq!(sol.num_unassigned(), 0);
/// ```
#[derive(Debug, Clone)]
pub struct Solution {
    routes: Vec<Route>,
    unassigned: Vec<usize>,
    total_cost: f64,
}

impl Solution {
    /// Creates an empty solution.
    pub fn new() -> Self {
        Self {
            routes: Vec::new(),
            unassigned: Vec::new(),
            total_cost: 0.0,
        }
    }

    /// Adds a route to this solution.
    pub fn add_route(&mut self, route: Route) {
        self.routes.push(route);
    }

    /// Marks a customer as unassigned.
    pub fn add_unassigned(&mut self, customer_id: usize) {
        self.unassigned.push(customer_id);
    }

    /// Returns the routes in this solution.
    pub fn routes(&self) -> &[Route] {
        &self.routes
    }

    /// Returns a mutable reference to the routes.
    pub fn routes_mut(&mut self) -> &mut Vec<Route> {
        &mut self.routes
    }

    /// Returns the number of routes (vehicles used).
    pub fn num_routes(&self) -> usize {
        self.routes.len()
    }

    /// Returns the IDs of unassigned customers.
    pub fn unassigned(&self) -> &[usize] {
        &self.unassigned
    }

    /// Returns the number of unassigned customers.
    pub fn num_unassigned(&self) -> usize {
        self.unassigned.len()
    }

    /// Returns the total cost of this solution.
    pub fn total_cost(&self) -> f64 {
        self.total_cost
    }

    /// Sets the total cost.
    pub fn set_total_cost(&mut self, cost: f64) {
        self.total_cost = cost;
    }

    /// Sets the total cost to the sum of [`Vehicle::route_cost`] over the
    /// routes, each priced with the vehicle `vehicle_of` gives it. A route's
    /// lateness is priced like distance: its cost (each soft window's lateness
    /// times its penalty, in units of distance) is added to the distance.
    ///
    /// [`Vehicle::route_cost`]: crate::models::Vehicle::route_cost
    pub fn price<'v>(&mut self, vehicle_of: impl Fn(&Route) -> &'v crate::models::Vehicle) {
        self.total_cost = self
            .routes
            .iter()
            .map(|r| vehicle_of(r).route_cost(r.total_distance() + r.lateness_cost()))
            .sum();
    }

    /// Total distance across all routes.
    pub fn total_distance(&self) -> f64 {
        self.routes.iter().map(|r| r.total_distance()).sum()
    }

    /// Total number of customers served (across all routes).
    pub fn num_served(&self) -> usize {
        self.routes.iter().map(|r| r.len()).sum()
    }
}

impl Default for Solution {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Visit;

    #[test]
    fn test_solution_empty() {
        let sol = Solution::new();
        assert_eq!(sol.num_routes(), 0);
        assert_eq!(sol.num_unassigned(), 0);
        assert_eq!(sol.total_cost(), 0.0);
        assert_eq!(sol.num_served(), 0);
    }

    #[test]
    fn test_solution_with_routes() {
        let mut sol = Solution::new();

        let mut r1 = Route::new(0);
        r1.push_visit(Visit {
            customer_id: 1,
            arrival_time: 0.0,
            start_time: 0.0,
            departure_time: 0.0,
            load_after: 10,
        });
        r1.set_total_distance(50.0);

        let mut r2 = Route::new(1);
        r2.push_visit(Visit {
            customer_id: 2,
            arrival_time: 0.0,
            start_time: 0.0,
            departure_time: 0.0,
            load_after: 5,
        });
        r2.push_visit(Visit {
            customer_id: 3,
            arrival_time: 0.0,
            start_time: 0.0,
            departure_time: 0.0,
            load_after: 15,
        });
        r2.set_total_distance(80.0);

        sol.add_route(r1);
        sol.add_route(r2);
        sol.add_unassigned(4);

        assert_eq!(sol.num_routes(), 2);
        assert_eq!(sol.num_served(), 3);
        assert_eq!(sol.num_unassigned(), 1);
        assert!((sol.total_distance() - 130.0).abs() < 1e-10);
    }

    #[test]
    fn test_violation_types() {
        let v = Violation::new(ViolationType::CapacityExceeded {
            route_index: 0,
            load: 250,
            capacity: 200,
        });
        assert_eq!(
            v.kind,
            ViolationType::CapacityExceeded {
                route_index: 0,
                load: 250,
                capacity: 200,
            }
        );
    }

    #[test]
    fn test_solution_default() {
        let sol = Solution::default();
        assert_eq!(sol.num_routes(), 0);
    }
}
