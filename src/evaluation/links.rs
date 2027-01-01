//! The clock of a whole plan whose routes wait for each other ([`Customer::with_link`]).
//!
//! Without links a route's clock depends on that route alone. A link ties the starts of two
//! visits, `min <= start(to) - start(from) <= max`, and the two are usually on different routes:
//! a vehicle then waits for another, which may itself be waiting for a third.
//!
//! Given the order of every route, all that is asked of the start times are lower bounds of one
//! start by another:
//!
//! ```text
//! start(v)    >= ready(v),   start(v) >= travel(depot, v)   for the first visit of a route
//! start(next) >= start(v) + service(v) + travel(v, next)    along a route
//! start(to)   >= start(from) + min                          for each link
//! start(from) >= start(to) - max                            for each link
//! ```
//!
//! Such a system has one least solution -- every start as early as it can be, all at once -- or
//! none. Starting earlier never costs anything (lateness, the return to the depot and the
//! duration only grow with the starts), so the least solution is the best clock the plan has, and
//! the plan breaks a window or a limit only if the least solution does. It has no solution exactly
//! when some chain of bounds comes back to a visit asking it to start later than it does: two
//! routes each waiting for the other, or a link tighter than the way between its visits.

use crate::distance::DistanceMatrix;
use crate::models::Customer;

/// A bound is broken only past this much (relative to the times compared, absolute below 1): the
/// two sides of a link are sums of the same numbers in different orders.
const TOLERANCE: f64 = 1e-9;

/// The starts of a plan's visits, and the links it cannot keep.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LinkedStarts {
    /// The earliest service start of each visit, route by route in visiting order.
    pub starts: Vec<Vec<f64>>,
    /// The links `(from, to)` no start times keep together with the links before them, in table
    /// order. `starts` is the clock of the plan without them.
    pub broken: Vec<(usize, usize)>,
}

/// One route of a plan: the depot it leaves from and the customers it visits.
pub(crate) type Stops<'a> = (usize, &'a [usize]);

/// The earliest starts of `routes` under their customers' links.
///
/// Every id has to be a row of `customers`. A link counts when both its customers are visited;
/// a customer visited twice is timed at each visit and linked at its first. The ends of time
/// windows, the limits of the vehicles and their breaks are not looked at.
///
/// # Algorithm
/// The routes' own clocks first, then the links one at a time: a new link raises the start of one
/// of its visits, and the raise is passed on along the routes and the links already there. The
/// system was solvable before the link, so a chain of raises that never ends has to pass through
/// it -- the link is broken as soon as the raise it caused comes back and asks it for another.
///
/// # Complexity
/// O(n) for n visits without links. Each link costs the visits it raises, O(n + L) where no
/// visit is raised twice; O(n (n + L)) at worst, for L links.
pub(crate) fn linked_starts(
    routes: &[Stops],
    customers: &[Customer],
    distances: &DistanceMatrix,
) -> LinkedStarts {
    let mut clock = Clock::of_routes(routes, customers, distances);
    let mut first: Vec<Option<usize>> = vec![None; customers.len()];
    for (visit, &id) in routes.iter().flat_map(|(_, ids)| ids.iter()).enumerate() {
        first[id].get_or_insert(visit);
    }
    let mut broken = Vec::new();
    for (from, customer) in customers.iter().enumerate() {
        for link in customer.links() {
            let (Some(a), Some(b)) = (first[from], first.get(link.to).copied().flatten()) else {
                continue;
            };
            if !clock.add_link(a, b, link.min, link.max) {
                broken.push((from, link.to));
            }
        }
    }
    let mut rest = clock.starts.into_iter();
    LinkedStarts {
        starts: routes
            .iter()
            .map(|(_, ids)| rest.by_ref().take(ids.len()).collect())
            .collect(),
        broken,
    }
}

/// The starts of the visits, numbered through the routes, and the bounds between them.
struct Clock {
    starts: Vec<f64>,
    /// The time from a visit's start to the earliest start of the next visit of its route
    /// (service and travel); `None` at the end of a route.
    step: Vec<Option<f64>>,
    /// `(v, gap)` under `u`: `start(v) >= start(u) + gap`, from the links.
    bounds: Vec<Vec<(usize, f64)>>,
}

/// Whether `asked` is later than `start` by more than rounding.
fn later(asked: f64, start: f64) -> bool {
    asked - start > TOLERANCE * start.abs().max(1.0)
}

impl Clock {
    fn of_routes(routes: &[Stops], customers: &[Customer], distances: &DistanceMatrix) -> Self {
        let visits = routes.iter().map(|(_, ids)| ids.len()).sum();
        let mut starts = Vec::with_capacity(visits);
        let mut step = Vec::with_capacity(visits);
        for &(depot, ids) in routes {
            let mut ready = 0.0;
            let mut prev = depot;
            for (index, &id) in ids.iter().enumerate() {
                if index > 0 {
                    let gap = customers[prev].service_duration() + distances.travel_time(prev, id);
                    step.push(Some(gap));
                    ready += gap;
                } else {
                    ready += distances.travel_time(prev, id);
                }
                if let Some(window) = customers[id].time_window() {
                    ready = window.ready().max(ready);
                }
                starts.push(ready);
                prev = id;
            }
            if !ids.is_empty() {
                step.push(None);
            }
        }
        let bounds = vec![Vec::new(); starts.len()];
        Self {
            starts,
            step,
            bounds,
        }
    }

    /// Adds `min <= start(b) - start(a) <= max`. `false`, with nothing changed, if no start times
    /// keep it with the bounds already there.
    fn add_link(&mut self, a: usize, b: usize, min: f64, max: f64) -> bool {
        let mut before = Vec::new();
        let kept = self.add_bound(a, b, min, &mut before) && {
            let kept = self.add_bound(b, a, -max, &mut before);
            if !kept {
                self.bounds[a].pop();
            }
            kept
        };
        if !kept {
            // Latest first, so that a visit raised twice ends at its first value.
            for (visit, start) in before.into_iter().rev() {
                self.starts[visit] = start;
            }
        }
        kept
    }

    /// Adds `start(v) >= start(u) + gap` and raises what it raises, noting each start replaced in
    /// `before`. `false`, the bound not added, if the raise comes back to `u`.
    fn add_bound(&mut self, u: usize, v: usize, gap: f64, before: &mut Vec<(usize, f64)>) -> bool {
        let asked = self.starts[u] + gap;
        if later(asked, self.starts[v]) {
            if u == v {
                return false;
            }
            before.push((v, self.starts[v]));
            self.starts[v] = asked;
            let mut raised = std::collections::VecDeque::from([v]);
            while let Some(w) = raised.pop_front() {
                let start = self.starts[w];
                // `u` itself is raised: does it ask `v` for more in its turn?
                if w == u && later(start + gap, self.starts[v]) {
                    return false;
                }
                let next = self.step[w].map(|step| (w + 1, start + step));
                for (x, asked) in next
                    .into_iter()
                    .filter(|&(x, asked)| asked > self.starts[x])
                    .chain(
                        self.bounds[w]
                            .iter()
                            .map(|&(x, gap)| (x, start + gap))
                            .filter(|&(x, asked)| later(asked, self.starts[x])),
                    )
                    .collect::<Vec<_>>()
                {
                    if asked > self.starts[x] {
                        before.push((x, self.starts[x]));
                        self.starts[x] = asked;
                        raised.push_back(x);
                    }
                }
            }
        }
        self.bounds[u].push((v, gap));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TimeWindow;

    /// A depot at 0 and customers on a line at the given places, service 2.
    fn line(places: &[f64]) -> Vec<Customer> {
        let mut all = vec![Customer::depot(0.0, 0.0)];
        for (i, &x) in places.iter().enumerate() {
            all.push(Customer::new(i + 1, x, 0.0, 1, 2.0));
        }
        all
    }

    fn link(customers: &mut [Customer], from: usize, to: usize, min: f64, max: f64) {
        customers[from] = customers[from]
            .clone()
            .with_link(to, min, max)
            .expect("a valid link");
    }

    fn solve(customers: &[Customer], routes: &[&[usize]]) -> LinkedStarts {
        let dm = DistanceMatrix::from_customers(customers);
        let stops: Vec<Stops> = routes.iter().map(|&r| (0, r)).collect();
        linked_starts(&stops, customers, &dm)
    }

    #[test]
    fn two_vehicles_meet_when_the_later_one_arrives() {
        // 1 at 10 and 2 at 30, served together; then 3 at 20 after 1.
        let mut c = line(&[10.0, 30.0, 20.0]);
        link(&mut c, 1, 2, 0.0, 0.0);
        let s = solve(&c, &[&[1, 3], &[2]]);
        assert_eq!(s.starts, vec![vec![30.0, 42.0], vec![30.0]]);
        assert!(s.broken.is_empty());
    }

    #[test]
    fn a_visit_waits_so_that_the_next_one_is_not_too_late_after_it() {
        // 2 starts at the earliest at 30, at most 5 after 1: 1 waits until 25.
        let mut c = line(&[10.0, 30.0]);
        link(&mut c, 1, 2, 0.0, 5.0);
        let s = solve(&c, &[&[1], &[2]]);
        assert_eq!(s.starts, vec![vec![25.0], vec![30.0]]);
    }

    #[test]
    fn two_routes_that_wait_for_each_other_are_found() {
        // 1 with 4 and 2 with 3, but the routes visit them crosswise.
        let mut c = line(&[10.0, 20.0, 10.0, 20.0]);
        link(&mut c, 1, 4, 0.0, 0.0);
        link(&mut c, 2, 3, 0.0, 0.0);
        let s = solve(&c, &[&[1, 2], &[3, 4]]);
        assert_eq!(s.broken, vec![(2, 3)]);
        // The clock of the plan with the first link alone.
        assert_eq!(s.starts, vec![vec![22.0, 34.0], vec![10.0, 22.0]]);
        // The same links with the second route turned around can be kept.
        assert!(solve(&c, &[&[1, 2], &[4, 3]]).broken.is_empty());
    }

    #[test]
    fn a_link_on_one_route_is_held_to_the_way_between_its_visits() {
        let mut c = line(&[10.0, 20.1]);
        // Service 2 and 10.1 of travel: exactly the most the link allows.
        link(&mut c, 1, 2, 0.0, 2.0 + (20.1 - 10.0));
        assert!(solve(&c, &[&[1, 2]]).broken.is_empty());
        let mut c = line(&[10.0, 20.1]);
        link(&mut c, 1, 2, 0.0, 12.0);
        assert_eq!(solve(&c, &[&[1, 2]]).broken, vec![(1, 2)]);
    }

    #[test]
    fn a_link_to_a_customer_not_visited_is_left_out() {
        let mut c = line(&[10.0, 30.0]);
        link(&mut c, 1, 2, 0.0, 0.0);
        let s = solve(&c, &[&[1]]);
        assert_eq!(s.starts, vec![vec![10.0]]);
        assert!(s.broken.is_empty());
    }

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

    /// The earliest starts (whole numbers below `horizon`) that keep `links`, by trying them all
    /// in the order of the visits: the first found for each visit alone is its least start.
    fn by_trying(
        routes: &[&[usize]],
        c: &[Customer],
        dm: &DistanceMatrix,
        links: &[(usize, usize, f64, f64)],
        horizon: usize,
    ) -> Option<Vec<f64>> {
        let visits: Vec<(usize, Option<usize>)> = routes
            .iter()
            .flat_map(|r| {
                r.iter()
                    .enumerate()
                    .map(|(i, &id)| (id, i.checked_sub(1).map(|p| r[p])))
            })
            .collect();
        #[allow(clippy::too_many_arguments)]
        fn go(
            at: usize,
            start: &mut Vec<f64>,
            least: &mut Option<Vec<f64>>,
            visits: &[(usize, Option<usize>)],
            c: &[Customer],
            dm: &DistanceMatrix,
            links: &[(usize, usize, f64, f64)],
            horizon: usize,
        ) {
            if at == visits.len() {
                let found: Vec<f64> = visits.iter().map(|&(id, _)| start[id]).collect();
                *least = Some(match least.take() {
                    None => found,
                    Some(l) => l.iter().zip(&found).map(|(a, b)| a.min(*b)).collect(),
                });
                return;
            }
            let (id, prev) = visits[at];
            for t in 0..horizon {
                let t = t as f64;
                let reached = match prev {
                    Some(p) => start[p] + c[p].service_duration() + dm.travel_time(p, id),
                    None => dm.travel_time(0, id),
                };
                let open = c[id].time_window().is_none_or(|w| t >= w.ready());
                if t < reached || !open {
                    continue;
                }
                start[id] = t;
                let keeps = links.iter().all(|&(a, b, min, max)| {
                    start[a].is_nan() || start[b].is_nan() || {
                        let gap = start[b] - start[a];
                        min <= gap && gap <= max
                    }
                });
                if keeps {
                    go(at + 1, start, least, visits, c, dm, links, horizon);
                }
                start[id] = f64::NAN;
            }
        }
        let mut least = None;
        let mut start = vec![f64::NAN; c.len()];
        go(0, &mut start, &mut least, &visits, c, dm, links, horizon);
        least
    }

    #[test]
    fn the_starts_are_the_least_that_trying_every_start_finds() {
        let mut draw = Draw(0x9E37_79B9_7F4A_7C15);
        let (mut kept, mut lost) = (0, 0);
        for _ in 0..300 {
            let places: Vec<f64> = (0..4).map(|_| draw.below(4) as f64).collect();
            let mut c = line(&places);
            for customer in c.iter_mut().skip(1) {
                if draw.below(2) == 0 {
                    let ready = draw.below(7) as f64;
                    let window = TimeWindow::new(ready, 1000.0).expect("a window");
                    *customer = customer.clone().with_time_window(window);
                }
            }
            for _ in 0..1 + draw.below(3) {
                let from = 1 + draw.below(4) as usize;
                let to = 1 + (from + draw.below(3) as usize) % 4;
                let min = draw.below(9) as f64 - 4.0;
                let max = min + draw.below(4) as f64;
                link(&mut c, from, to, min, max);
            }
            let plans: [&[&[usize]]; 3] = [
                &[&[1, 2], &[3, 4]],
                &[&[3, 1, 4], &[2]],
                &[&[1], &[2], &[4, 3]],
            ];
            let routes = plans[draw.below(3) as usize];
            let dm = DistanceMatrix::from_customers(&c);
            let found = solve(&c, routes);

            let mut links = Vec::new();
            let mut broken = Vec::new();
            for (from, customer) in c.iter().enumerate() {
                for l in customer.links() {
                    links.push((from, l.to, l.min, l.max));
                    if by_trying(routes, &c, &dm, &links, 40).is_none() {
                        links.pop();
                        broken.push((from, l.to));
                    }
                }
            }
            let least = by_trying(routes, &c, &dm, &links, 40).expect("the links kept can be kept");
            assert_eq!(found.starts.concat(), least, "{routes:?} {c:?}");
            assert_eq!(found.broken, broken, "{routes:?} {c:?}");
            kept += links.len();
            lost += broken.len();
        }
        assert!(kept > 100 && lost > 50, "{kept} kept, {lost} broken");
    }
}
