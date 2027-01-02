# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Maintained from 0.2.4 onward; earlier entries list release dates only (see git history).

## [Unreleased]

### Changed

- `"alns"` over many kinds of vehicle takes about a twentieth of the time it took when every vehicle is a kind of its
  own (300 customers with soft windows, 30 vehicles, 200 iterations: 4.8 s to 0.2 s where the kinds differ in
  `fixed_cost`, 5.0 s to 0.4 s where they differ in `skills`), for plans that cost the same within 0.3 % on average. The plans that
  only start the search over the mixed fleet are fewer: kinds with the same capacity and limits start it as one, the
  starts share `max_iterations` among them, and with `skills` they are made with the soft windows kept as hard ones
  unless that leaves a customer out. With a time limit they take at most a tenth of it. A request with several kinds
  may return another plan than before for the same seed.
- Inserting a customer into a route with soft windows drives the beginning of the route once for every position, and
  bringing a plan down to `max_vehicles` prices again only the route that changed: the same plans, in about two thirds
  of the time on the instances above with one kind of vehicle.
- Requires u-metaheur 0.23.

### Fixed

- `"ga"` could run for minutes past `config.time_limit_ms` when a vehicle carries hundreds of customers with time
  windows: Solomon's insertion, one of the constructions the population starts from, now stops with the limit.
- Every binding: an array where an object belongs (`customers: [[1, 10, 0]]`) was read as the object's fields in order; it is refused
  (`malformed_input`, at its position).

## [0.32.0] - 2027-01-01

The .NET client is `URouting` 0.29.0.

### Added

- `customers[].links` (.NET `Customer.Links`, `StartLink`): the start of another visit at least `min` and at most `max`
  after the start of this one, on the same route or on another whose vehicle then waits -- `0` and `0` start the two
  together. Planned by `"alns"`, with several depots and kinds of vehicle; the other methods, a vehicle with a `break`, a
  `delivery` and `config.balance` are refused in a request with links. A plan check times the routes together and
  reports `link_broken` and `link_split` (`customer`, `linked`; .NET `PlanViolation.LinkBroken`, `LinkSplit`).
- `route_summaries[].starts` (.NET `RouteSummary.Starts`): when the service of each stop starts.
- Rust: `alns::linked_fleet`, `Customer::with_link`, `models::StartLink`, `evaluation::has_links` and the violations
  `LinkBroken` and `LinkSplit`.

### Changed

- **Breaking (Rust API)**: `Visit` has a field `start_time`, and `ViolationType` the variants `LinkBroken` and
  `LinkSplit`.
- **Breaking (.NET)**: `RouteSummary` has the positional member `Starts`, before `Workload`.

## [0.31.0] - 2027-01-01

The .NET client is `URouting` 0.28.0.

### Added

- `alns::mixed_fleet`: a search over a fleet of several kinds of vehicle in which every route has a kind of its own.
  Insertions, moves between routes, tail exchanges, cutting a route in two and giving a customer a route of its own are
  priced at `fixed_cost + cost_per_distance * distance` of the best vehicles left, within each kind's `count`. It
  starts from a plan of the caller's and never returns a dearer one.
- `customers[].skills` and `vehicles[].skills` (.NET `Customer.Skills`, `Vehicle.Skills`): names of what a visit asks for
  and of what a kind of vehicle can do. A route is driven only by a vehicle with every skill its customers ask for, by
  every method; a customer no vehicle can serve is `unassigned`. A plan check reports a visit by the wrong vehicle as
  `skill_missing` (`route`, `customer`, `vehicle`, `skills`; .NET `PlanViolation.SkillMissing`). A request without
  skills is planned as before.
- Rust: `models::SkillSet`, `Customer::with_skills`, `Vehicle::with_skills`, `Vehicle::can_serve`,
  `RouteLimits::may_visit` and `ViolationType::SkillMissing`.

### Changed

- **Breaking (Rust API)**: `RouteLimits` and `RouteDemand` have a field `skills`, and `ViolationType` the variant
  `SkillMissing`.
- `"alns"` over several kinds of vehicle runs that search after the plans with one kind each, so it returns other, cheaper
  plans than before for the same seed. On the 40 instances of Golden and Taillard (50 to 100 customers, 10 seconds) the
  cost falls by 6 % on average: 2 % where every kind is unlimited, 13 % where each has a count. With one kind of vehicle
  nothing changes. Without a time limit a run takes longer: one more search of `max_iterations`.

## [0.30.0] - 2026-12-28

The .NET client is `URouting` 0.27.0.

### Added

- The NuGet and npm packages carry `LICENSE` and `THIRD-PARTY-NOTICES`: the crates compiled into the native libraries
  and the WebAssembly module, with their licence texts, taken from the build being packed.
- `alns::destroy::StringRemoval` (and `Destroy::Strings`): adjacent string removal (Christiaens & Vanden Berghe 2020) --
  strings of consecutive customers out of routes near each other, about ten customers an iteration whatever the size of
  the instance.
- `alns::repair::BlinkInsertion` (and `Repair::Blink`): greedy insertion that now and then passes over the best place
  (same paper), with an optional limit on the number of routes.
- `alns::fewer_routes`: looks for a plan with fewer routes than a given one by taking out a route whole and fitting its
  customers into the rest; `RoutingAlnsProblem::with_start` starts the search from a plan of the caller's.
- `RoutingAlnsProblem` improves every candidate by a local search before it is accepted or not (`AlnsProblem::improve`):
  a customer of a route the iteration changed moves next to one of its ten nearest customers in another route, changes
  places with the customer there, or the two routes change tails (2-opt\*); then each route is reordered (2-opt, or-opt).
  Every move keeps the capacity, windows, limits and pairs. With soft windows only the order within routes is searched.
- `config.stagnation_limit` (.NET `VrpConfig.StagnationLimit`), read by `"ga"`: how many generations may pass without a
  better plan before the search stops (`stop_reason: "no_improvement"`). `0` never stops for a stall, so the search runs
  on to `max_generations` or `time_limit_ms`. Left out, it is 50, as before.

### Changed

- **Breaking (Rust API)**: `ShawRemoval::new` takes the distances alone, `Destroy` has the variant `Strings` and
  `Repair` the variant `Blink`.
- `ShawRemoval` removes customers near each other. It added the inverse of a distance to the similarity of two demands,
  so on coordinates in the tens or more it took customers of equal demand wherever they were, and which ones depended on
  the unit of the distances; the same first customer also always took the same others with it. Relatedness is now the
  distance, and the choice is drawn by rank, mostly among the nearest (Ropke & Pisinger 2006).
- `"alns"` is another search: string removal and insertion with blinks alone, with the local search on every candidate,
  started from a temperature that is a share of the plan's cost per leg. Where a vehicle has a fixed cost, a tenth of the
  budget first empties routes. **Every seeded run gives another plan than before.** Against 0.29.0 at equal time
  (seeds 1-3, every answer feasible):

  | Instances | Time each | 0.29.0 | Now |
  |---|---|---|---|
  | X, 302 to 1,000 customers (4) | 10 s | 3.1 % over the best known cost | 1.1 % |
  | Solomon (56) | 1 s | 8.75 routes, 1.9 % under the best known distance | 8.62 routes, 3.2 % under |
  | Solomon, fixed cost 1000 (56) | 1 s | 7.90 routes, cost 8,928 | 7.66 routes, cost 8,671 |
  | Li & Lim, 100 tasks (56) | 1 s | 7.42 routes, 1.9 % over the best known distance | 7.35 routes, 0.4 % over |
  | Cordeau, several depots (33) | 1 s | 3.8 % over the best known distance | 3.6 % over |
- `"alns"` makes 2,000 iterations by default instead of 500; each is shorter.
- WebAssembly refusals name one place one way, whatever the reason: a NaN or infinity in the problem is refused at
  `customers[0].x`, as a value of the wrong type there already was, instead of `problem.customers[0].x`; a value of
  the wrong type in the solution to check is refused at `solution.routes[0]`, instead of `routes[0]`.
- Requires u-metaheur 0.22.

### Fixed

- The TypeScript type of `available_methods().reads` names `"balance"`, which the list has carried since it was added.

## [0.29.0] - 2026-12-22

The .NET client is `URouting` 0.26.0.

### Added

- Pickup-delivery pairs, in the Rust API and in the request (`customers[].delivery`, below). `Customer::pickup_of(delivery)` and `Customer::delivery_of(pickup)` name the two rows of a pair: the pickup's `demand` is loaded at its stop and unloaded at the delivery's. A route's load is then a profile that rises and falls along it, and what a vehicle's capacity has to cover is its highest point (`evaluation::route_peak_load`; without pairs it is the sum of the demands, as before). `RouteEvaluator::build_route` reports the load after each stop and a delivery visited before its pickup, `check_solution` reports a pair that is not on one route, and `route_feasible` / `route_eval` keep every pair whole and in order (`evaluation::pairs_ordered`), so every search that asks them -- the intra- and inter-route moves, route limiting, balancing -- leaves a pair intact. A request without pairs is answered bit for bit as before.
- `nearest_neighbor`, `nearest_neighbor_tw`, `clarke_wright_savings` and `construct_by_depot` build routes of pairs (a pair goes to one depot), and `local_search::pair_relocate_improve` moves both stops of a pair together to the cheapest placement. On the Li & Lim pickup-and-delivery instances of 100 tasks (example `pdptw`), savings followed by pair relocation is on average 22 % above the best known distances and 3.6 vehicles over them, with no plan broken.
- `fleet::limit_routes` (the route limit of `max_vehicles`) empties a route's pickup-delivery pairs and reinserts each pair as one unit -- the pickup before its delivery, in the route and at the positions that keep every window, limit and the vehicle's load along the way -- or leaves it unserved whole; plans without pairs are unchanged.
- `GreedyInsertion` and `RegretInsertion` (the repair operators of the adaptive large neighbourhood search) place pickup-delivery pairs as units: a half a destroy operator left in a route comes out with its other half, and each pair goes, pickup first, at the cheapest position of any route (or a new route) that keeps the vehicle's load along the route, every window and every limit, or stays unassigned whole; instances without pairs repair exactly as before. On the Li & Lim instances of 100 tasks the search (300 iterations, a route worth 1000 in distance) ends on average 0.32 vehicles above the best known, against 3.61 for savings followed by pair relocation, with no unserved task and no violation. The `pdptw` example gained the method `alns`.
- The plan checker's codes `pair_order` (`route`, `pickup`, `delivery`) and `pair_split` (`pickup`, `delivery`), and the .NET records `PlanViolation.PairOrder` / `PairSplit`; a response carries them once the request can state pairs.
- The request takes pickup-delivery pairs: `customers[].delivery` on a pickup is the `id` of the customer that unloads it (the pickup's `demand` is what the pair carries; the delivery's own `demand` is 0). Every pair goes on one route, pickup first, within the vehicle's capacity at every stop; a route's `load` in `route_summaries` is its highest load along the way. `"nn"`, `"savings"` (which moves each pair to its cheapest place as part of the method) and `"alns"` plan pairs; `"ga"` refuses them, and `"savings"` and `"alns"` refuse a depot that lists several kinds of vehicle (`invalid_option`, `parameter` `method` / `vehicles`; `"nn"` takes any fleet). A `delivery` that names no customer, the customer itself, a customer with a `demand`, a customer that is a pickup too, or one that another pickup names already is refused (`invalid_option`; `duplicate_id` for the last); a pair whose pickup is too large for every vehicle is left out of the plan whole (`unassigned`). On the Li & Lim instances of 100 tasks through the request: `"savings"` +3.6 vehicles and +22.3 % distance over the best known, `"alns"` with `time_limit_ms: 3000` +0.2 and +0.8 %, every plan accepted by `check_vrp_solution`. The WebAssembly request types (`delivery?: number | null`), the C library and the .NET client (`Customer.Delivery`) carry the field.
- `local_search::relocate_improve_within`, `exchange_improve_within`, `two_opt_improve_within` and
  `or_opt_improve_within`: the descents with a `u_metaheur::Deadline`; they stop taking moves when it passes and return
  the (feasible) solution or route as it then stands. The functions without `_within` are these with no deadline.
- The ALNS destroy and repair operators (`ShawRemoval`, `WorstRemoval`, `GreedyInsertion`, `RegretInsertion`, and the
  `Destroy` / `Repair` enums) implement `destroy_within` / `repair_within`, which give up when the deadline passes.

### Changed

- **Breaking** (Rust API): `ViolationType` gains the variants `PairOrder` and `PairSplit`; an exhaustive `match` over it needs arms. In .NET `PlanViolation` gains the records `PairOrder` and `PairSplit`.
- **Breaking** (Rust API): `RouteLimits` gains the field `capacity` (`RouteLimits::of(vehicle)` fills it; a struct literal needs it or `..RouteLimits::NONE`). `route_feasible` and `route_eval` check it against the peak load of a route with pickup-delivery pairs -- changing the order of such a route can overload the vehicle although the demands add up the same -- and against nothing else, so a request without pairs plans exactly as before.
- Requires u-numflow 0.17 and u-metaheur 0.20.
- `"alns"` finishes about two to four times as many iterations in the same time on plans with many routes. A repair read and
  sorted every route's price for every pending customer before each placement, though a placement changes one route;
  `GreedyInsertion` and `RegretInsertion` now keep each customer's cheapest insertions up to date with that route's prices. They
  place exactly what they placed. 2,000 iterations, CVRPLIB X: 670 customers 12.8 s → 2.9 s, 819 customers 5.7 s → 2.7 s,
  1,001 customers 9.9 s → 5.9 s.
- **`"alns"` starts from the Clarke-Wright savings solution instead of the nearest-neighbour tour, and one iteration removes
  at most 100 customers.** On the CVRPLIB X instances of 800 and 1,001 customers the answer was the nearest-neighbour
  tour improved by local search (14.5 % above the best known at 1,001 customers, worse than `"savings"` itself at
  7.0 %); it is now 6.2 % at 10 s. An iteration removed 10–40 % of the customers and rebuilt them greedily, which on a
  thousand customers never gave back a better solution than the one it started from; the removed share is still 10–40 %
  up to 250 customers, and at most 100 customers beyond that (Ropke & Pisinger 2006). Solomon (56 instances, seeds
  1–3): mean gap to the best known distance +0.5 % → −1.1 % (more routes: 8.7 → 9.0; with `fixed_cost` 1000 8.0 routes at
  +1.2 %), 0.3 s per instance instead of 1.3 s; CVRPLIB X 303–801 customers at 10 s, 5,000 iterations, seeds 1–3: 1.0–4.1 %
  above the best known. The multi-depot Cordeau set (33 instances, seeds 1–3) goes from a mean gap of +4.8 % to +4.2 % (`pr` +8.7 % → +7.7 %), in
  8 s instead of 21 s. Answers change for a given seed.

### Fixed

- `config.time_limit_ms` did not bound `"alns"` and `"ga"` on a large input. The limit was looked at only between
  iterations (and generations), and one destroy-and-repair, or the education of one individual, takes seconds at a
  thousand customers or more: 2,000 customers with `time_limit_ms: 500` took about 32 s with `"alns"` and 2.4 s with
  `"ga"`. The deadline now reaches into the operators, the temperature calibration, the GA's seeding and the local
  search of an individual's education; the same runs return in about 0.6 s with `stop_reason: "time_limit"`. A run too
  short to finish an iteration returns its starting solution (a constructive route set improved by local search),
  not a worse one.
- `config.time_limit_ms` did not bound the last local search over the plan either: on a route of hundreds of stops with
  time windows, limits or pairs, where a move is checked against the whole route, 2-opt and Or-opt ran for seconds to
  minutes after the search had stopped. It now takes at most a tenth of the limit.
- `"alns"` on a large input was slow per iteration and then returned its starting solution however long it ran. An
  iteration priced every pending customer against every route again after each placement, and Shaw removal compared
  every assigned customer with every removed one; on 1,000 customers one iteration took about 0.6 s. The repairs now
  keep each customer's cheapest insertion per route and recompute only the route a placement changed (`GreedyInsertion`
  and `RegretInsertion` place exactly what they placed), `ShawRemoval` keeps each customer's relatedness to the removed
  set and updates it per removal, and the position scans read the instance's window and limit flags once instead of
  scanning every customer per position (about 0.05 s per iteration at 1,000 customers).

## [0.28.0] - 2026-11-13

The .NET client is `URouting` 0.25.0.

### Added

- Soft ends of time windows, in the Rust model (every method honours it, and the WebAssembly, C ABI and .NET requests carry it): `Customer::with_lateness_penalty(penalty)` lets a vehicle arrive after a customer's `due`, each unit
  of time late costing `penalty` (linear; without a penalty the window stays hard, and the opening of the window stays hard
  either way). `TimeWindow::lateness`, `evaluation::route_eval` (distance, duration, lateness and its cost of an allowed
  route, or `None` — the same allowed set as `route_feasible`, which now admits a late arrival at a soft window),
  `Route::total_lateness` / `Route::lateness_cost`, and `check_solution` compares a route's reported lateness cost with its own
  (`LatenessMismatch`). `two_opt_improve`, `or_opt_improve` and `three_opt_improve` weigh the lateness cost against the distance when a customer has a soft window (steepest descent over the whole route's distance plus lateness cost, `route_eval` per neighbour) and are unchanged without one; so do `relocate_improve` and `exchange_improve` (each move judged by the change in distance plus lateness cost of both routes it touches, evaluated whole). The penalty is in units of distance, and `Solution::price` prices a route's lateness like its distance (`route_cost(distance + lateness cost)`). `route_elimination` (internal) weighs the lateness a merge costs and the ejection pool, which plans against hard windows, leaves routes with a soft window as they are; `nearest_neighbor_tw` admits a late arrival at a soft window, picks the cheapest step (distance plus lateness cost) and stops carrying a route on to a customer a route of its own would reach for less, `clarke_wright_savings` merges two routes only if the merged route costs less than the two apart, and `solomon_i1` inserts a customer only where it costs less than a route of its own. The genetic algorithm's split cuts a tour by distance plus lateness cost, its fitness is that cost, and ALNS's insertions, its solution (`RoutingSolution::lateness_cost`) and its cost are in the same terms; a customer left out costs more than any lateness can. `fleet::cheapest_insertion` returns the change in distance plus lateness cost. In the requests, `customers[].lateness_penalty` (WebAssembly and C ABI) / `Customer.LatenessPenalty` (.NET) is that penalty, in units of distance per unit of time late (at least 0: a negative one is `parameter_out_of_range`); each `route_summaries[]` entry reports `lateness` and `lateness_cost` (`RouteSummary.Lateness`, `RouteSummary.LatenessCost` in .NET), and `cost` and `total_cost` price a route at `fixed_cost` + `cost_per_distance` × (`distance` + `lateness_cost`) -- `check_vrp_solution` compares a reported `total_cost` with that. The fleet assignment (`RouteDemand::priced_distance`) and the balancing (`RouteFigures::priced_distance`) price a route the same way. The one-pass methods (`"nn"`, `"savings"`) of the requests plan the problem as given and with every window hard and keep the cheaper plan (priced with the soft windows), so a soft problem never costs them more than the hard one; `Customer::without_lateness_penalty` makes a window hard again. With no penalty set every figure is what it was: a hard window is violated exactly when it was.

- A driver's break on a vehicle: `Vehicle::with_break(VehicleBreak::new(earliest, latest, duration))`, and `vehicles[].break` in the
  WebAssembly, C ABI and .NET requests (`VehicleBreak`). Every route of the vehicle contains a rest of `duration` that starts at some
  time in `[earliest, latest]` at the stop the vehicle has just reached, before that stop's service (so it can overlap the wait for
  a window to open), unless the vehicle is back at the depot by `earliest`; it costs nothing itself and lengthens the route, which
  `max_duration` and the windows after it feel. The route's clock keeps two labels (break still to take, taken), exact for this rule
  and O(n) like the plain pass; `route_feasible`, `route_eval` (`RouteEval::rest`), `RouteEvaluator::build_route` (`Route::rest`), the
  nearest-neighbour constructions and the giant-tour split use it, so every method keeps the break, and `check_solution` / the plan
  check report a route that cannot place it as `ViolationType::BreakNotPlaceable` / `break_not_placeable`. A fleet of several kinds
  has one break on every kind or none (`invalid_option`, `vehicles[].break`): a route is timed once and then given to the kind
  that carries it cheapest.

- Several depots, in the Rust model (the first piece): `Customer::depot_at(id, x, y)` makes a depot of a table's leading entries,
  `Customer::is_depot` and `models::num_depots(locations)` read them back (entry 0 is a depot however it was made), and
  `check_solution` takes the leading `D` entries as the depots -- they are no customers to visit, and none of them is reported
  missing -- and judges each route from its vehicle's depot (`Vehicle::with_depot`, which has to name one of them). The route
  measures (`RouteEvaluator::build_route`, `route_feasible`, `route_eval`) already ran out of the vehicle's depot. The
  searches and the requests still plan with one depot. `constructive::construct_by_depot(customers, distances, vehicles, construct)`
  builds a plan for several depots with any of the single-depot constructions: each customer goes to the nearest depot that has a
  vehicle, each depot's customers are routed from that depot by `construct` (run unchanged on the depot's own sub-problem, so one depot
  is answered exactly as the heuristic alone answers it), and a customer a depot cannot serve is offered to its next-nearest depot. `local_search::cross_depot_improve(solution, customers, distances, vehicles)` then lets
  customers change depots: best-improvement relocate, swap and tail exchange (2-opt*) between the routes of different depots, each route judged by its own
  vehicle (capacity, windows, limits, break) and priced with it (a route a move empties gives back its fixed cost).
  Requests carry several depots: `depots` (a list of points) and `vehicles[].depot` (an index into it, default 0) in the
  WebAssembly, C ABI and .NET requests (`VrpRequest.Depots`, `Vehicle.Depot`). Every method plans each depot alone -- a customer goes
  to the nearest depot that has a vehicle, and what that depot cannot take is offered to its next-nearest -- and the plans are then
  improved by moving customers between the routes of different depots; a route's depot is its vehicle's, and its figures and
  the plan check are measured from it. `config.max_vehicles` and `config.balance` span every route and are refused with several
  depots (`invalid_option`). `vehicles` left out is one unlimited kind at every depot.

### Changed

- **Breaking** (wire and .NET): the request names its depots as a list. The WebAssembly request's `depot: { x, y }` is `depots: [{ x, y }]`, the C ABI request's `depot_x` and `depot_y` are `depots: [{ "x": …, "y": … }]`, and `VrpRequest(DepotX, DepotY, Customers)` is `VrpRequest(Depots, Customers)` (`new VrpRequest([new(0, 0)], customers)`); a request with one depot answers as before. `distances` and `durations` have a row and a column for each depot first.
- **Breaking** (Rust API): `ViolationType` gains the variants `LatenessMismatch` and `BreakNotPlaceable`; an exhaustive `match` over it needs an arm. `RouteLimits` gains the field `rest`, `RouteEval` the field `rest` and `Vehicle` the field of `with_break` (a struct literal of the first two needs it).
- **Breaking** (Rust API): `RoutingSolution::recalculate_distance(distances)` is `recalculate(distances, customers)`: the solution carries its lateness cost as well as its distance, and the customers are what it is computed from.
- **Breaking** (wire and .NET): `route_summaries[]` entries gain `lateness` and `lateness_cost` (`RouteSummary` gains `Lateness` and `LatenessCost` before `Workload`, so a positional construction needs them); `RouteDemand` and `RouteFigures` (Rust) gain `lateness_cost`.

### Fixed

- A fleet of several kinds with a `count` on every kind left customers `unassigned` that the fleet has room for.
  `"savings"`, `"ga"` and `"alns"` shape their routes for one kind of vehicle and then give each route a vehicle;
  when the routes did not divide among the kinds there are, the customers of a route no vehicle could take went only
  into the routes that remained. On a day that is nearly full (38 customers, 89% of the fleet's capacity, five kinds)
  one to four customers were left out although loading by demand alone fits all of them, and a longer search left
  out more than a short one. When customers are left out, the fleet is now also loaded first -- the largest demand
  to the vehicle with the least room that still takes it (best-fit decreasing), at the cheapest place that keeps the
  vehicle's limits and every time window -- and that plan stands when it serves more customers. It is longer than a
  route-first plan would be; a plan that left nobody out is unchanged bit for bit. A fleet with a kind that has no
  `count` is not affected (it is never short of vehicles), and neither is `"nn"`.
- A fixed fleet of one kind (`count`, or `max_vehicles`) left out a customer that fits when the routes that remained
  had the room only in pieces: demands 6, 6, 4, 4, 5, 5 in three vehicles of 10 fit as (6, 4), (6, 4), (5, 5), but a
  plan that pairs the customers near each other and is then brought down to three routes had nowhere to put a 6.
  The same loading-first plan is now tried when a customer is left out, and stands when it serves more.

## [0.27.1] - 2026-11-02

The .NET client is `URouting` 0.24.1.

### Fixed

- `"nn"` with a vehicle kind of `count` > 1 reported the wrong vehicle for most routes. `route_vehicles` named kind 0
  wherever the route came from the first copies in the expanded list, so the plan's own `check_vrp_solution` found
  `capacity_exceeded` and `fleet_count_exceeded`. Each route now reports the kind that drove it. Fleets with at most
  one vehicle of each kind were not affected.

## [0.27.0] - 2026-11-02

Depends on u-metaheur 0.19 and u-numflow 0.16. The .NET client is `URouting` 0.24.0.

### Added

- Workload balance: `config.balance: { quantity: "load" | "distance" | "duration", weight }` makes every method
  minimise `total_cost` + `weight` × the largest workload of any route. The workload is the load as a share of the
  route's vehicle's capacity, the route's length, or its return time. The largest workload is used because it is
  monotone: lowering it never pays for lengthening a short route to look even, which the range and the variance
  reward (Matl, Hartl & Vidal 2018). Every method ends on the same objective. Customers are relocated and exchanged
  between routes while that lowers it, and every route keeps its vehicle's capacity, time windows and limits. When
  several plans are made (one per vehicle kind), the objective chooses among them. The output carries each route's
  `workload` and the plan's `equity` and `objective`, which are `null` without a balance. `check_vrp_solution`
  recomputes a reported `equity` / `objective` (new violations `equity_mismatch`, `objective_mismatch`). Refusals:
  an unknown `quantity` is `unknown_option`, a negative `weight` is `parameter_out_of_range` (`min: 0`), and
  `"duration"` on a problem without travel times, service times or time windows is `invalid_option`. Without a
  balance, or with weight 0, the plan is unchanged bit for bit. In Rust: `balance::{Balance, Quantity, improve}`.
  .NET: `VrpConfig.Balance`, `RouteSummary.Workload`, `VrpSolution.Equity` / `Objective`, `VrpPlan.Equity` /
  `Objective`. Measured on CVRPLIB X-n101 / X-n148 / X-n200 with `"distance"`: 0.4–2.4 % more cost for a 5–11 %
  shorter longest route (example `cvrplib_balance`).

## [0.26.0] - 2026-11-02

Depends on u-metaheur 0.19 and u-numflow 0.16. The .NET client is `URouting` 0.23.0.

### Added

- `assignment`: `VehicleType` (a vehicle and how many of it there are, or no limit), `RouteDemand`, `cheapest_type`
  and `assign_types` -- gives each route of a plan the vehicle type that carries it, serving the most customers and
  then costing least, with the type counts respected (an exact assignment, checked against exhaustive search). The
  base of mixed-fleet planning.
- The `cvrplib_mixed` example: a mixed fleet derived from a CVRPLIB X instance's capacity, planned against
  each of its kinds alone.

### Changed

- **Breaking** A fleet may mix kinds of vehicle -- different capacities, costs and limits -- and every method
  plans with all of them. `vehicles` lists *kinds*; the new `vehicles[].count` (a whole number >= 1) says how
  many there are, and a kind without `count` is as many as the plan needs. `"savings"`, `"ga"` and `"alns"` plan
  once with each kind that can carry the largest customer (a `time_limit_ms` is shared among those runs), give
  every route of each plan the kind that carries it cheapest within the counts (an exact assignment) and keep the
  cheapest plan; a route no vehicle left can carry is cut for the kinds still available, and what the fleet
  cannot take is reported in `unassigned`. `"nn"` fills the vehicles in the order of the list.
  - `mixed_fleet` is gone: no fleet is refused for mixing kinds.
  - `"nn"` no longer reads each list entry as one vehicle: an entry without `count` is unlimited. Write
    `count: 1` per vehicle (or `count: n` for n alike) to keep a fixed fleet.
  - `check_vrp_solution`: `vehicle_reused` is `fleet_count_exceeded` (`route`, `vehicle`, `count`), reported for
    every method when a kind drives more routes than its `count`. In Rust, `evaluation::Fleet` has `counts`
    where it had `usage`, and `VehicleUse` and `ViolationType::VehicleReused` are gone
    (`ViolationType::FleetCountExceeded`).
- `relocate_improve` skips a customer whose cheapest insertion into a route cannot improve on
  its removal, instead of scanning every position of that route again after every move. The
  cost of inserting a customer into a route does not depend on where the customer is, so it is
  remembered, and when a move changes a route it is brought up to date from the positions the
  move touched (two vanish, one or two appear) instead of forgotten. The moves taken are the
  same ones, in the same order (the answers of the usual instances are bit-identical: CVRPLIB
  X-n101 to X-n143 at 3 seeds 1.68 %, all 224 Solomon rows; a test checks every remembered
  value against a fresh scan after each move); on X-n401 a run takes 6.7 s instead of 8.7.

### Fixed

A map in small units (coordinates of 1e-9, say) was treated as if nothing could be gained on it:

- The local search (`relocate_improve`, `exchange_improve`, 2-opt, Or-opt, 3-opt, route
  elimination and minimisation, so `"ga"` and `"alns"` too) accepted a move only when it saved
  more than an absolute 1e-10 (1e-9 for the route removals), so on a map whose distances are
  that small it took none and returned its start. The least gain is now 1e-12 of the largest
  distance (the same 1e-10 on a map of order 100), and the answers on the usual maps are
  unchanged. `DistanceMatrix::scale` is that largest distance.
- `check_solution` and `check_vrp_solution` compared a reported distance or cost with the
  recomputed one by a relative 1e-6 with a floor of 1 on the distance, so on a map in small
  units a wrong figure passed. The tolerance is now a share of the figure itself.

## [0.25.0] - 2026-10-29

Depends on u-metaheur 0.19 and u-numflow 0.16. The .NET client is `URouting` 0.22.0.

### Changed

- `"ga"` with the same answers in less time on longer routes: the tail exchange (2-opt*) of its
  local search summed both new routes' loads for every pair of cuts, which made the scan of two
  routes cubic in their length; the loads now come from running sums. The relocation step no
  longer collects and sorts every improving move when no time window or route limit applies. On
  CVRPLIB X-n204 / X-n303 / X-n401 one run takes 1.7 / 4.7 / 8.6 s instead of 3.9 / 11.8 /
  22.6 s; on Solomon's instances, whose routes are short, the gain is a few percent.
  `exchange_improve` returns the same solutions as before.
- `"ga"` with a vehicle `fixed_cost` and time windows spends less time removing routes from its
  seed solutions, with the same answers: the ejection pool checks each insertion position against
  the latest arrival the rest of the route allows (Savelsbergh 1992) before building the route,
  instead of building and simulating it for every position. On Solomon's instances a run takes
  8–30 % less time.
- Behaviour change: with that time, `"ga"` with a `fixed_cost` gives the ejection pool four times
  the insertions per route (2,000 instead of 500), so it removes more routes from its seeds. On
  Solomon's 56 instances with a fixed cost of 1,000 it reaches 406 routes instead of 412 (best
  known: 405 — the R2 and RC1 classes now match it), at 58,927 instead of 58,249 in distance and
  5.3 instead of 4.1 s per instance. `config.time_limit_ms` still bounds the whole run.

## [0.24.0] - 2026-10-29

Depends on u-metaheur 0.18 and u-numflow 0.16. The .NET client is `URouting` 0.21.0.

### Fixed

- `config.time_limit_ms` on `"ga"` with a vehicle `fixed_cost` now covers the route minimisation
  of the seed solutions: it ran before the limit was looked at, so on 100 Solomon customers a
  1,000 ms limit ended after 1.1–2.2 s. It now ends within the limit (1.01–1.02 s on the same
  instances).

### Changed

- `examples/cvrplib.rs` measures through the C entry points (`urouting_solve_vrp` with the
  rounded distances as `distances`, then `urouting_check_solution`) instead of building the GA
  itself, so it measures what a consumer gets; it now needs `--features ffi`.
- `"ga"` runs in about half the time with the same answers: the relocation step of its local
  search keeps the best move between every two routes and searches again only the pairs a move
  changed (a move changes two routes), and both it and the route elimination check feasibility
  cheapest candidate first, stopping where no cheaper one could still pay. On Solomon's 56
  instances (seed 1) the mean time per instance falls from 4.6 s to 2.6 s, and from 5.4 s to
  3.7 s with a vehicle fixed cost; every route returned is the same.
- The ejection pool that removes routes from `"ga"`'s seed solutions (with a fixed cost) skips,
  before building the route, every insertion whose customer would be reached after its window
  closes (and every route already late), with the same answers in about two thirds of the
  time; its budget rises from 200 to 500 insertions per route tried. On Solomon's 56 instances
  with a fixed cost of 1000 (seeds 1–3) `"ga"` returns 7.36 routes per instance (7.45 before,
  best known 7.23) in 4.1 s (5.5 s).
- The ejection pool that removes routes from `"ga"`'s seed solutions (with a fixed cost)
  perturbs the routes after each ejection -- random exchanges of two customers and swaps of two
  routes' tails (2-opt*), each kept only when both routes stay feasible (the perturbation of
  Nagata & Bräysy 2009). The next insertion then meets a different arrangement of the same
  customers instead of the one it could not enter.

## [0.23.0] - 2026-10-28

Depends on u-numflow 0.15 and u-metaheur 0.17. The .NET client is `URouting` 0.20.0.

### Added

- `distances` on a request (WebAssembly `solve_vrp` / `check_vrp_solution`, the C entry points,
  .NET `VrpRequest.Distances`): the distance and travel time between every two points, the
  depot first and then the customers in the order given, in place of the Euclidean distance
  between the coordinates -- road distances, rounded benchmark distances. Every method and the
  checker read it. A matrix without one row per point or with a row of another length is
  refused as `dimension_mismatch` (`parameter` `"distances"` or `"distances[i]"`), a negative
  entry as `parameter_out_of_range`, a non-finite one as `value_not_finite`. The matrix may be
  asymmetric (see Fixed).
- `durations` on a request (and .NET `VrpRequest.Durations`), laid out as `distances`: travel
  times of their own. Time windows, `max_duration` and each route's `duration` are kept on it;
  lengths, `max_distance` and costs stay the distances. Refused as `distances` is (`parameter`
  `"durations"` / `"durations[i]"`). In Rust, `DistanceMatrix::with_travel_times` and
  `DistanceMatrix::travel_time`, which every method's clock reads.

- `examples/cvrplib.rs`: measures `ga` on CVRPLIB instances (`.vrp` with rounded Euclidean
  distances, best known costs from `.sol`), checking every answer serves each customer once
  within capacity.
- `VERSION`: the crate's own version (`CARGO_PKG_VERSION`) as a constant at the
  crate root, so a consumer can report what it was built against without
  reading a lock file -- which names the wrong version once the crate is linked
  from another package.

### Changed

- `ga` keeps each generation's offspring apart in cost (u-metaheur's `distinct_fitness`, Prins
  2004's spacing rule): an offspring that costs the same as one already in the generation is
  mutated -- and so educated -- once more. Clones of the best used to fill the population and
  end the search at its stagnation limit early, so more generations bought nothing (CVRPLIB
  X-n101 … X-n143: 2.09 % at 200 generations, 1.95 % at 1000). Now the mean gap there drops
  from 2.2 % to 1.7 % (seeds 1-3), and on Solomon's 56 instances from 9.0 routes at -2.6 % to
  8.9 routes at -2.9 %. **A run takes about 3.5 times as long** at the default 200 generations
  (Solomon 1.2 s to 4.5 s on average) -- set `config.time_limit_ms` to cap it.
- `ga`'s local search removes whole routes: a route goes when the other routes take its
  customers (the largest demand first, each at its cheapest feasible position) for less than
  the route costs -- its distance plus the vehicle's fixed cost. Relocating one customer at a
  time could not empty a route, since each move but the last lengthens the others. On Solomon's
  56 instances (seeds 1-3) the mean goes from 9.6 routes at -1.2 % distance to 9.0 routes at
  -2.6 % with no fixed cost (a route goes only when the distance falls), and to 7.7 routes at
  +0.1 % with `fixed_cost` 1000 (R1 12.9 and RC1 12.8 routes against best known 11.9 and 11.5).
  Answers are as feasible as before; a run takes up to a fifth longer.
- With a vehicle `fixed_cost`, `ga` starts from fewer routes: its seed solutions (savings, sweep,
  Solomon's I1) first go through an ejection pool (Nagata & Bräysy 2009) -- a route is removed
  and its customers inserted into the others, a customer that fits nowhere going in by ejecting
  one or two customers of a route, the ones that have failed least often, which then look for
  a place in turn; the route is gone if the pool empties within 200 insertions and the plan
  costs less. The local search's own route removal gave up at the first customer that fit
  nowhere directly. On Solomon's 56 instances with `fixed_cost` 1000 (seeds 1-3) the mean goes
  from 7.7 routes at -0.5 % distance to 7.5 routes at +0.7 % (RC1 12.8 to 12.1 against best
  known 11.5, RC2 3.6 to 3.25 -- the best known count), every answer feasible, a run about a
  quarter longer. Without a fixed cost nothing changes.
- Depends on u-metaheur 0.17.

### Fixed

- An asymmetric `DistanceMatrix` (`from_data`, `set`) is planned in the direction it is short:
  2-opt and 3-opt price the edges of the segment they reverse (2-opt used to count only the two
  edges at its ends, so on a matrix whose way back differs it could take moves that lengthen the
  route and never stop), and Clarke-Wright savings rates every ordered pair `d(i,0) + d(0,j) -
  d(i,j)` and merges only end to start, without reversing a route. A symmetric matrix plans as
  before.
- `split_tw`'s `total_distance` is the routes' distance, as `split`'s is; it included the route
  cost, which the GA's fitness then added again for a tour with unserved customers.

## [0.22.1] - 2026-10-20

Depends on u-numflow 0.14 and u-metaheur 0.14. The .NET client is `URouting` 0.19.1.

### Fixed

- A vehicle given no `capacity` was limited to 1,000,000,000 units while the
  request's "no vehicles" default, and every demand, may run to 2,147,483,647: a
  customer asking for more than a billion units was left unassigned by a vehicle
  documented as unlimited. A vehicle without a capacity now has the most the model
  stores.
- Route loads are added in 32 bits, so demands adding up past 2,147,483,647 could
  overflow: a panic in a debug build, and in a release build a wrapped, negative
  load that every capacity check accepts, so a plan could be reported feasible while
  carrying more than the vehicle holds. Customers whose demands (those a vehicle can
  carry) add up past that are refused: `parameter_out_of_range`,
  `parameter: "total_demand"`, `min: 0`, `max: 2147483647`, `got` the sum. Use a
  larger unit (kilograms for grams).

## [0.22.0] - 2026-10-18

Depends on u-numflow 0.14 and u-metaheur 0.14. The .NET client is `URouting` 0.19.0.

### Changed

- The `"alns"` method cools to the end of its iteration budget. Its acceptance
  temperature was an absolute 100 falling by 0.05 % an iteration, which a 500-iteration
  run never cooled: the search accepted nearly every candidate to the last iteration and
  kept only the best layout seen. The temperatures are now multiples of the typical
  worsening of a candidate, measured on a few before the run, so the unit of the
  instance's distances does not matter; the start accepts a typical worsening one time
  in three and the schedule reaches a hundredth of that at the last iteration. On
  Solomon's 56 instances the mean distance over three seeds falls from 1025.1 to 1015.7
  (every seed below every seed before), with no violation and nothing unassigned.

## [0.21.0] - 2026-10-17

Depends on u-numflow 0.14 and u-metaheur 0.13. The .NET client is `URouting` 0.18.0.

### Added

- `solve_vrp` returns `route_summaries`: for each route, in the order of
  `routes`, its `distance`, `load`, `cost` and `duration` (back at the depot,
  counting waiting and service times). `total_distance` and `total_cost` are
  their sums, so a plan view no longer re-adds loads from the customers or
  rebuilds the distance metric to show a route's length or cost. .NET:
  `VrpSolution.RouteSummaries` (`RouteSummary`).
- `"alns"` removes whole routes (`RouteRemoval`, Pisinger & Ropke 2007) beside
  random, worst and Shaw removal, and its greedy and regret insertions price a
  new route — the vehicle's fixed cost plus the round trip — against every
  insertion; a route used to open only when no insertion fit. With
  `fixed_cost: 1000` on Solomon's 56 instances (three seeds) the mean route
  count falls to 7.9 (best known 7.2; R2 3.3, RC2 3.9), every answer feasible;
  with the default costs it is 8.7 routes at +0.5 % distance. Rust:
  `GreedyInsertion::with_route_cost`, `RegretInsertion::with_route_cost`,
  `alns::Destroy::Route`.

### Changed

- **Breaking** `VrpSolution` (.NET) has a `RouteSummaries` constructor
  parameter.
- **Breaking** `alns::Destroy` has a `Route` variant (a `match` over it must
  handle it).

### Fixed

- `config.time_limit_ms` bounds `"ga"` within a generation, not only between
  generations (u-metaheur's GA runner now counts its first population and its
  breeding against the budget): a 1.5 s limit on 300 customers ended near 2.7 s
  and now ends near 1.6 s; 500 ms ended near 1.1 s and now near 0.6 s.
- A customer whose demand exceeds every vehicle's capacity is reported in
  `unassigned` by every method. `"savings"` and `"alns"` used to give it a route
  of its own, and `"ga"` folded the whole tour into one overloaded route, so
  `check_vrp_solution` flagged `capacity_exceeded` on the solver's own plan.
- `ga::split` leaves a customer no vehicle can carry out of the routes instead
  of returning one route holding the whole tour, and `ga::split_tw` leaves out a
  customer that cannot be served even alone instead of dropping every customer
  after it in the tour. Rust callers of either function get the same behaviour.

## [0.20.0] - 2026-10-16

Depends on u-numflow 0.14. The .NET client is `URouting` 0.17.0.

### Added

- Vehicle costs: `fixed_cost` (default 0) and `cost_per_distance` (default 1)
  on each vehicle — a route costs `fixed_cost + cost_per_distance × distance`.
  `"savings"`, `"ga"` and `"alns"` minimize the total (the savings gain a
  route's fixed cost, the split and the GA fitness add it per route, ALNS
  counts it per route that serves a customer, relocate saves it when a move
  empties a route); with the default costs the objective is total distance as
  before. A large fixed cost approximates the routes-first ranking of the
  Solomon benchmarks. The solution reports `total_cost`, and
  `check_vrp_solution` compares a reported `total_cost` (`cost_mismatch`).
  Rust: `Vehicle::route_cost`, `Vehicle::fixed_cost_in_distance`,
  `Solution::price`, `RoutingGaProblem::with_route_cost`,
  `RoutingAlnsProblem::with_route_cost`. .NET: `Vehicle.FixedCost`,
  `Vehicle.CostPerDistance`, `VrpSolution.TotalCost`, `VrpPlan.TotalCost`,
  `PlanViolation.CostMismatch`.


### Changed

- `"alns"` adapts among the operators of Ropke & Pisinger (2006) — random,
  worst and related (Shaw) removal, greedy and regret-2 insertion — where it
  had one of each (random removal, greedy insertion), so there was nothing to
  adapt between. On Solomon's 56 instances (three seeds) the mean distance gap
  to the best known solutions falls from +5.7 % to +0.3 % and the mean route
  count from 10.0 to 8.8; a run takes about twice as long (1.1–1.6 s on
  100 customers). Rust: `alns::Destroy` / `alns::Repair` carry the operators
  as one type each for `AlnsRunner`.
- The README's *Benchmarks* section measures all 56 Solomon instances with
  three seeds, summarised by class.
- **Breaking** `split` and `split_tw` take a `route_cost` (0 for the old
  behaviour). `Vehicle::fixed_cost` and `cost_per_distance` were stored but
  read by nothing; `Solution::total_cost` was the total distance. Every
  constructor and improver now prices its solution with its vehicles.
- `mixed_fleet` also names `fixed_cost` and `cost_per_distance`.
- The README and docs name the inter-route tail exchange 2-opt* (it was
  called cross-exchange, a different operator), and the README's
  architecture tree lists the modules as they are.

## [0.19.0] - 2026-10-16

Depends on u-metaheur 0.12 and u-numflow 0.13. The .NET client is `URouting` 0.16.0.

### Changed

- `"ga"` is now a hybrid GA in the manner of Prins (2004): the initial
  population is seeded with the savings, sweep and (with time windows) Solomon
  I1 solutions, and each mutation is followed by local search on the split
  routes (relocate, cross-exchange, 2-opt, or-opt) written back into the
  tour. The permutation GA it replaces used every vehicle of the fleet on
  Solomon's instances and ended further from the best known distance than
  `"savings"` (+21 to +338 %); the hybrid reaches the best known solutions of
  c101 and c201 and is ahead of `"savings"` on all six measured instances.
  A run takes longer (0.7–2.7 s against 0.1–0.5 s on 100 customers with the
  default settings).

### Added

- `config.time_limit_ms` for `"ga"` and `"alns"` (.NET `VrpConfig.TimeLimitMs`):
  a wall-clock budget in milliseconds, a whole number of at least 1. A run that
  spends it returns the best plan found by then with `stop_reason:
  "time_limit"`. The other methods refuse it (`invalid_option`); 0 is
  `parameter_out_of_range` (`min: 1`).

- `examples/solomon.rs`: measures every method on Solomon's VRPTW instances
  through the C entry points and checks each answer with
  `urouting_check_solution`; the README's *Benchmarks* section has the first
  measurement. The instances are downloaded, not shipped. An optional JSON
  argument is merged into the `ga` / `alns` settings.

### Fixed

- A result the package fails to hand back to JavaScript is refused as
  `internal`, not as `malformed_input` with `parameter: "result"` — the fault
  is the package's, not the caller's input.

## [0.18.0] - 2026-10-16

Depends on u-metaheur 0.11 and u-numflow 0.13. The .NET client is `URouting` 0.15.0.

### Added

- `codes()` (WebAssembly): every refusal `code` the package throws (with the
  fields that can come with it) and every `check_vrp_solution` violation
  `code`, as data — `{ refusals: [{ code, fields }], violations: [{ code,
  fields, checkers }] }` — built from the tables the refusals and violations are
  built from, so a caller that translates codes can check its list against the
  package's rather than parse the README.
- The same catalog over the C ABI (`urouting_codes()`) and in .NET
  (`RoutingClient.GetCodes()` → `Codes(Refusals, Violations)`).

### Fixed

- The README's refusal table lists `dimension_mismatch` (from
  `check_vrp_solution`) and `internal`, which the package throws; a test keeps
  the tables and `codes()` equal.

## [0.17.0] - 2026-10-15

### Added

- **A plan says why its method stopped**: `stop_reason` on every `solve_vrp`
  output (WASM, C ABI, .NET `VrpSolution.StopReason`) — `"completed"` for `"nn"`
  and `"savings"`, which build the plan in one pass; `"iteration_limit"` when
  `"ga"` or `"alns"` spent its budget; `"no_improvement"` when `"ga"` stalled. The
  vocabulary is `u-metaheur`'s `StopReason`, the one every search in this family
  reports.

- **A plan checker**: `evaluation::check_solution(customers, distances, &Fleet, &Solution)`
  reports every way a plan breaks its problem — each customer served once or
  reported unassigned, each route's vehicle in the fleet (`Fleet::usage`: one
  route per vehicle, or any number), at most `Fleet::max_routes` routes, each
  route within its own vehicle's capacity, time windows, distance and duration
  limits, and each route's reported distance equal to its own. On the wire:
  WASM `check_vrp_solution(problem, solution)`, C ABI `urouting_check_solution`
  and .NET `RoutingClient.CheckSolution(request, plan)` (typed `PlanViolation`
  records) take the `solve_vrp` request unchanged and a plan in the shape it
  returns, and answer `{feasible, violations: [{code, ...}]}`.
- `solve_vrp` reports `route_vehicles`: the vehicle that drives each route, as
  its index in the request's `vehicles` (.NET `VrpSolution.RouteVehicles`).

### Changed

- **Breaking (Rust API):** `fleet::limit_routes` takes each route's vehicle
  (`vehicles: Vec<usize>` and the `fleet: &[Vehicle]` they index) instead of
  parallel capacity and limit lists, and `LimitedPlan` carries `vehicles` in
  place of `capacities` / `limits`. `ViolationType::TimeWindowViolated` carries
  `route_index`, and the type gains the plan-level violations above.
- **Breaking (Rust API):** `RouteEvaluator::evaluate_solution` is removed. It
  judged every route with the evaluator's one vehicle whatever the route's own,
  so a mixed fleet was checked against the wrong capacities; use
  `check_solution`.

## [0.16.0] - 2026-10-14

### Added

- **Which settings each method reads, as data**: `available_methods()` (WASM,
  typed `MethodInfo[]`), `urouting_methods()` (C ABI, JSON — free with
  `urouting_free_string`) and `RoutingClient.GetMethods()` (.NET, `MethodInfo`
  records with a `RoutingSetting` enum): `[{"name": "nn", "reads":
  ["max_vehicles"]}, ...]`. It is made from the same table as the refusal of a
  setting the method does not read, so a form can show only the fields that change
  the run without restating it.

### Changed

- **Breaking (.NET `URouting`):** `RoutingException` names its members the way the other
  .NET bindings' exceptions do — `Status` is the native status (was `Code`),
  `ErrorCode` the error body's `code` (was `Reason`), and `Parameter` / `Index`
  now say which value the refusal is about without reading `Details`. Migrate: `ex.Code` → `ex.Status`, `ex.Reason` → `ex.ErrorCode`.

## [0.15.0] - 2026-10-13

### Changed

- **Breaking:** a `config` setting the request's `method` does not read is
  refused as `invalid_option` (`parameter` = the setting, `method`), with the
  methods that read it in the message: `population_size`, `max_generations`,
  `mutation_rate` and `elite_ratio` are read by `ga`, `max_iterations` by
  `alns`, `seed` by both. They used to be accepted and ignored -- a `"nn"`
  request with a population size ran exactly as one without.

### Added

- `src/ffi/request_keys.json` lists the keys and option names `urouting_solve_vrp`
  reads, the keys of each customer, vehicle and `config` included. The crate's tests
  measure it from the entry point itself -- a request with a key no request has, and a
  value with a name no option has, at every level -- and fail when the file and the
  entry point differ.
- .NET: every request the client writes is tested against that list in both
  directions -- each key and name it writes is one the engine reads, and each one the
  engine reads can be written -- and a request with every setting given is solved under
  each method against the native library.

## [0.14.0] - 2026-10-13

Depends on u-numflow 0.11 and u-metaheur 0.8. The .NET client is `URouting` 0.11.0.

### Changed

- **Breaking:** a `parameter_out_of_range` refusal — WebAssembly `Error` fields and
  the C error body alike — carries an open (excluded) bound as `exclusive_min` /
  `exclusive_max` instead of `min` / `max`. A vehicle's `max_distance` or
  `max_duration` of 0 or less is refused with `{ min: null, max: null,
  exclusive_min: 0 }`, a GA `mutation_rate` or `elite_ratio` outside (0, 1] with
  `{ min: null, max: 1, exclusive_min: 0 }`; both used to say `min: 0`, as if 0
  were accepted. `min` and `max` are still always present and now hold closed
  bounds only; the `exclusive_*` fields appear only on an open end, so refusals
  with closed bounds (`config.population_size` below 2) keep their shape.
- A setting the method's runner refuses forwards the runner's `exclusive_min` /
  `exclusive_max` beside `min` / `max`.
- .NET: `RoutingException.Details` documents the four bound fields.
- **Breaking:** `config.population_size`, `max_generations`, `max_iterations`,
  `max_vehicles`, `seed` and a customer's `id` are read as whole numbers rather
  than unsigned integers — WebAssembly and the C ABI alike — so a negative value
  is refused by the range check like a too-small one instead of as
  `malformed_input` ("invalid value: integer `-1`, expected usize"). A count the
  method's runner checks carries the runner's bounds: `population_size: -1` is
  `parameter_out_of_range` `{ parameter: "config.population_size", method: "ga",
  min: 2, max: null, got: -1 }`, as `1` is. A negative `seed` is `{ min: 0 }`, a
  negative `id` `{ parameter: "id", index, min: 0 }`. A value with a fractional
  part (`2.5`) stays `malformed_input`, naming the field and saying it must be a
  whole number.
- **Breaking:** a `config.max_vehicles` below 1 is `parameter_out_of_range`
  `{ parameter: "config.max_vehicles", min: 1, max: null, got }` — 0 used to be
  `invalid_option` with `value: 0`, and a negative value `malformed_input`.
- **Breaking:** a whole demand or capacity outside 0 to 2147483647 is
  `parameter_out_of_range` `{ parameter: "demand" | "capacity", index, id, min: 0,
  max: 2147483647, got }` — WebAssembly and the C ABI alike. It was
  `not_whole_units`, which now means only a fractional amount.
- **Breaking:** a GA `config.elite_ratio` of 1 — every individual an elite — is
  refused as `parameter_out_of_range` with `exclusive_min: 0` and
  `exclusive_max: 1`; the accepted range is (0, 1), previously stated as (0, 1]
  with 1 refused as `invalid_option`.
- C ABI: a request that does not deserialize names the field it stopped at —
  `parameter` (`customers[1].id`, `config.population_size`) and, inside an array,
  `index` — as the WebAssembly binding does, instead of `request` for every
  shape error. Text that is not JSON at all is still `request`.

## [0.13.0] - 2026-10-07

Depends on u-numflow 0.10 and u-metaheur 0.7. The .NET client is `URouting` 0.10.0.

### Added

- `URouting` carries the native library for `linux-arm64` (glibc 2.39 or later).

### Changed

- Solver settings a method's runner refuses name their field: a value outside its
  range is `parameter_out_of_range` with `parameter` (`config.population_size`,
  `config.max_iterations`), `method`, `min`, `max` and `got`; a setting wrong only
  beside the others is `invalid_option` on that field. Both were `invalid_option` on
  `config` with the runner's text. A `max_vehicles` of 0 is reported on
  `config.max_vehicles`, like every other setting (it was `max_vehicles`).
- **Breaking (`URouting`):** `RoutingClient.SolveVrp` takes a `VrpRequest` (depot,
  `Customer`s with an optional `TimeWindow`, `Vehicle`s with `MaxDistance` /
  `MaxDuration`, a `RoutingMethod` and a `VrpConfig`) and returns a `VrpSolution`,
  instead of an `object` serialized by reflection and a `JsonElement`.
- `URouting` no longer uses reflection, so it works in trimmed and NativeAOT
  applications (it threw `InvalidOperationException` there); the package is marked
  `IsAotCompatible`. A NaN or infinity in the request is refused as
  `value_not_finite` with the path to it, as the WebAssembly binding does.

### Fixed

- The `URouting` README listed arm64 Linux, which the package does not carry; it now
  lists the runtimes it ships and the glibc floor.

## [0.12.0] - 2026-10-07

The .NET client is `URouting` 0.9.0.

### Added

- `vehicles[i].max_distance` and `vehicles[i].max_duration` in the request
  (WebAssembly, C ABI, URouting): every method keeps them in construction, in
  every search move and when a fixed fleet's routes are emptied, and lists a
  customer no route can reach within them in `unassigned`. A limit of 0 or less is
  `parameter_out_of_range` at the vehicle's `index`. `"savings"`, `"ga"` and
  `"alns"` refuse a fleet that differs in its limits as `mixed_fleet`, which now
  names the differing field as `parameter` with both `values`.
- `RoutingGaProblem::with_limits`, `RoutingAlnsProblem::with_limits`,
  `GreedyInsertion::with_limits`, `RegretInsertion::with_limits`.

### Changed

- **Breaking:** a vehicle's `max_distance` and `max_duration` bound every route the
  heuristics build and every move the searches take, the way time windows do --
  they were only reported by `RouteEvaluator` after the fact. `evaluation::RouteLimits`
  carries them and `evaluation::route_feasible(route, depot, distances, customers,
  &limits)` replaces `time_windows_respected` (windows, distance and duration in one
  pass). `two_opt_improve`, `or_opt_improve` and `three_opt_improve` take the limits
  as a fifth argument (`&RouteLimits::NONE` for none); the heuristics and
  inter-route searches that take a `Vehicle` read them from it. A customer no route
  can reach within the limits is unassigned.
  `split_tw` takes the limits as a fifth argument; `fleet::cheapest_insertion`
  takes a per-route `limits_of` beside `capacity_of`, and `fleet::limit_routes` a
  `Vec<RouteLimits>` beside the capacities (returned in `LimitedPlan::limits`).

### Fixed

- `sweep` ignored time windows: it now starts a new route when the next customer
  would be late (or break the vehicle's limits), and leaves a customer no route can
  reach on time unassigned.
- `solomon_i1` opened a route with any seed, even one over capacity or unreachable
  in its window on its own; such a seed is now unassigned.
- WebAssembly: a value of the wrong type inside an argument -- a `null` or a
  string where a number belongs (`customers[1].x`), or a missing field -- is refused as
  `malformed_input` with `parameter` naming the field and `index` its position in
  its array. It named only the argument ("invalid type: null, expected f64"),
  so a caller could not say which row was wrong.

## [0.11.1] - 2026-10-07

Depends on u-numflow 0.9. No other change.

## [0.11.0] - 2026-10-04

Depends on u-numflow 0.8. The .NET client is `URouting` 0.8.0.

### Changed

- **Breaking:** `config.max_vehicles` is kept, not only checked. A plan that
  needs more routes has its lightest routes emptied into the others (cheapest
  insertion, within capacity and time windows), and the customers that fit
  nowhere are reported in `unassigned` -- every method, `"nn"` included. It
  used to be refused with `routes_exceed_max_vehicles`; that code no longer
  occurs. A fixed fleet now gets a plan it can run instead of an error.

### Added

- `fleet::limit_routes` and `fleet::cheapest_insertion`: bring any plan within
  a route limit, keeping each route's own capacity and every time window.

## [0.10.0] - 2026-10-03

### Changed

- Depends on u-metaheur 0.6.

C# `URouting` NuGet 0.6.0 → **0.7.0** (binding only): rebuilt on this release so the
refusal of a GA rate outside (0, 1] reaches .NET. The C# surface is unchanged.

### Fixed

- **Breaking:** a GA `config.mutation_rate` or `config.elite_ratio` outside
  (0, 1] is refused with `parameter_out_of_range` (`parameter`, `min`, `max`,
  `got`). A mutation rate above 1 used to be clamped to 1 without a word,
  although the documented range was (0, 1].

## [0.9.1] - 2026-10-03

### Fixed

- WASM: a NaN or ±Infinity anywhere in an argument is refused with
  `value_not_finite`, with `parameter` the path to it and `index` its position
  in that array. JSON has no such numbers, so it used to reach the wire schema
  as `null` and be refused as `malformed_input` ("invalid type: null, expected
  f64") — the wrong reason, and the library's own non-finite checks behind the
  binding could not be reached.

## [0.9.0] - 2026-09-30

### Changed

- C# `URouting` NuGet 0.5.1 → **0.6.0**: `RoutingException.Reason` and
  `Details` (below).
- Depends on u-numflow 0.7 and u-metaheur 0.5.

- **Breaking:** every refusal now carries a stable `code` and the values behind
  it (`duplicate_id` with `id`, `first`, `second`; `not_whole_units` with
  `parameter`, `index`, `id`, `value`; ...). The WebAssembly binding throws an
  `Error` with these as properties instead of a bare string — `err.message`
  reads as before, but `String(err)` now starts with `Error: ` and
  `typeof err` is `"object"`. The C library writes them next to `"error"` in its
  error body. The README lists every code and its fields.
- C# `RoutingException` takes its `Message` from the error body's text instead
  of the whole JSON body, and exposes `Reason` (the code) and `Details` (the
  body with its fields).

- The README says a browser without a bundler is not supported (the package
  loads its `.wasm` through an ES module import, which browsers refuse), instead
  of listing only the environments that work.

## [0.8.0] - 2026-09-30

C# `URouting` NuGet 0.5.0 → **0.5.1** (binding only): rebuilt on this release so the
refusal of a repeated customer `id` reaches .NET. The C# surface is unchanged.

### Changed

- The publishing workflow runs the README's JavaScript examples against the
  built package before it publishes, so an example that throws is caught
  before a reader copies it.

### Fixed

- The README's JavaScript example imported a default `init` and called
  `await init()`. This package has no default export -- it initialises when it
  is imported, in Node and in bundlers alike -- so the example threw
  `init is not a function` on its first line. It now imports the functions
  directly.
- The README said rejected inputs come back as rejected promises. `solve_vrp`
  is synchronous and throws the message string; the README now says so.
- **A customer `id` given to two customers is refused**, naming the id and both
  positions. The output names customers by id alone, so such a plan came back
  as `routes: [[1, 1]]` with no way to tell which point was visited when.
  Input that used to be accepted is now refused.
- The README's GA and ALNS examples did not compile: both runners return a
  `Result`, which the examples read fields from directly.
  The README's Rust examples are now compiled and run with the doc-tests,
  so an example that stops matching the API fails CI.

## [0.7.0] - 2026-09-29

### Changed

- **`solve_vrp` declares its parameter type.** The problem was typed `any`; it
  is `VrpInput`, declared from the structs the binding deserialises, with
  `method` as `"nn" | "savings" | "ga" | "alns"`. **TypeScript code that passed
  a wrong shape or an unknown method now fails to compile**; the runtime path
  is unchanged.
- The publishing workflow now also fails if an exported function takes a
  parameter typed `any` (`check-typed-dts.sh`).

## [0.6.1] - 2026-09-20

C# `URouting` NuGet 0.4.0 → **0.5.0** (2026-09-25, binding only): rebuilt on
this release. 0.4.0 shipped the 0.5.0 engine, so `config.max_vehicles` (0.6.0)
did not reach .NET; a `SolveVrp` request may now state it. The C# surface is
unchanged.

### Added

- **Every exported WASM function declares its return type.** They were typed
  `(...) => any`, with the output's field *names* in the doc comment and the
  element types only in the README -- so a consumer's wrong assumption about a
  result's shape compiled and shipped. `as` is the only thing that can be
  written against `any`, and it is exactly the construct that silences this.

  The declarations are derived from the structs the binding already
  serialises, so there is no second copy to drift: `tsify` emits the interface
  and `unchecked_return_type` names it in the signature. The runtime path is
  unchanged -- same serializer, same bytes. An optional field is declared
  `T | undefined`, which is what the binding sends.

  A publish-path check (`scripts/check-typed-dts.sh`) fails the release if any
  exported function returns `any`, or if a declaration names a type the file
  does not declare. It runs before publishing rather than beside it in CI,
  because the two run on the same push.

  Inputs remain `any`; they are validated at the boundary.

## [0.6.0] - 2026-09-16

### Added

- **`config.max_vehicles` -- a plan may be told how many routes it may use.**
  `"savings"`, `"ga"` and `"alns"` open as many routes as the demand needs, and
  nothing in the result said whether that exceeded the caller's own fleet, so a
  caller with a fixed fleet received a plan it could not run. Stating
  `max_vehicles` makes the solver refuse such a plan, naming both the number of
  routes needed and the limit. Read by every method: `"nn"` cannot exceed its
  vehicle list, but it can exceed a smaller `max_vehicles`. A `max_vehicles` of
  0 is refused where it is stated.

  The refusal is checked against the same number the result reports as
  `num_vehicles`, so a caller comparing that field to its own fleet and the
  crate refusing can never disagree.

  This is additive: the length of `vehicles` keeps its meaning (for the three
  methods above, a single entry states one capacity for an unbounded fleet),
  and a request without `max_vehicles` behaves exactly as before.

### Changed

- `u-numflow` pin moves to 0.6 (tail-precise normal functions). No change in
  this crate's own code or output.

## [0.5.0] - 2026-09-13

### Added

- **Every method keeps time windows.** `evaluation::has_time_windows` and
  `evaluation::time_windows_respected` -- the O(n), allocation-free check of
  a route against the windows, with the same clock as `RouteEvaluator` --
  now gate every place a route is built or changed: the Clarke-Wright merge,
  the ALNS greedy and regret insertions (a customer that cannot be placed on
  time, not even on a route of its own, is left unassigned rather than
  served late), and the five local-search moves. The service therefore no
  longer refuses `"savings"` and `"alns"` for a problem with windows, and
  the GA polishes its time-window split with 2-opt and or-opt instead of
  skipping them. `URouting` NuGet 0.3.0 → **0.4.0**: the C# surface is unchanged,
  but the bundled engine now keeps time windows in every method.

### Changed

- **Breaking:** `two_opt_improve`, `or_opt_improve` and `three_opt_improve`
  take the customers as a fourth argument, so that the moves can see the
  windows. `relocate_improve` and `exchange_improve` already did.

## [0.4.0] - 2026-09-12

### Fixed

- **Breaking (C FFI):** `urouting_solve_vrp` returns its failure status for a
  rejected request (`-2` malformed JSON, `-3` rejected input). It returned `0`
  with an `{"error": ...}` body, so a caller that branches on the status -- the
  C# client does -- received the error as a successful result.
- The C FFI solver was a separate, older copy of the WebAssembly one. It knew
  only `"nn"` and `"savings"`, solved any other method name with nearest
  neighbour while reporting the requested name as `method_used`, and ignored
  `config`. Both bindings now call the same solver: all four methods and their
  settings are available over the C FFI, and an unknown method is rejected.
- **Breaking (C FFI):** request objects reject unknown keys, as the
  WebAssembly binding's already do. An unrecognised key used to be dropped
  without notice -- which is how `config` itself was being ignored.
- **Breaking:** a customer `time_window` with `ready > due` is rejected, naming
  the customer. It used to be dropped, so the problem was solved without the
  constraint and reported as solved.
- **Breaking:** a customer `demand` or vehicle `capacity` that is not a whole
  number from 0 to 2147483647 is rejected, naming the customer or vehicle. The
  wire takes JSON numbers but the model counts load in `i32`, and a value like
  `2.4` was rounded to `2` -- a fractional demand in kilograms or cubic metres
  was solved as a different problem and reported as solved. Negative values and
  values beyond the range were rounded or clamped the same way.
- **Breaking:** customer time windows are kept. Every method used to solve as
  if there were none -- the crate's time-window algorithms were never called
  -- while the documentation said windows were honoured. `"nn"` now uses the
  time-window nearest neighbour, and `"ga"` splits with time windows both when
  scoring a tour and for the final routes, without the 2-opt pass that would
  reorder them. A customer no feasible route reaches is reported in
  `unassigned`. `"savings"` and `"alns"` have no time model and reject a
  problem whose customers carry windows.
- `RoutingGaProblem` keeps customers' time windows: it splits with `split_tw`
  and skips 2-opt when any customer has one, and ranks a tour that leaves
  customers unserved behind every tour that serves them all. The time-window
  split's partial cost used to make dropping a customer look cheaper than
  serving it.
- **Breaking:** `"savings"`, `"ga"` and `"alns"` reject a fleet whose vehicles
  differ in capacity. They plan every route with one capacity and took the
  first vehicle's for the whole fleet, so vehicles of 10 and 100 were solved as
  two of 10. `"nn"`, which assigns routes to particular vehicles, takes a mixed
  fleet as before. The README now states how each method reads `vehicles`.
- JSON inputs parse to the nearest `f64` (`serde_json` `float_roundtrip`).
- Both bindings report `unassigned`: the customers no route serves. When a
  fixed fleet could not carry every customer, the ones left out were simply
  missing from `routes`, so a partial plan read as a complete one.

### Changed

- The C FFI response carries `computation_time_ms`, like the WebAssembly one.
- An unknown method is reported even when the problem has no customers.

## [0.3.3] - 2026-09-07

### Changed

- **`rand` is now 0.10** and **`getrandom` 0.4** on WebAssembly targets. This
  crate does not name `rand` types in its public signatures, so the change is
  internal and the API is unaffected; the sequences produced for a given seed are
  unchanged. The `RUSTFLAGS --cfg getrandom_backend="wasm_js"` that `getrandom`
  0.3 required is no longer needed.
- **`u-metaheur` is now required at 0.4 and `u-numflow` at 0.4** (previously 0.3
  for both), following those crates' own `rand` 0.10 breaks.
- **The minimum supported Rust version is now declared as 1.87** and is verified
  by building on that exact toolchain; 1.86 and below fail. The requirement comes
  from this crate's own use of `unsigned_is_multiple_of`, stabilised in 1.87.

## [0.3.2] - 2026-07-05

### Fixed

- npm: expose the `./package.json` subpath in the `exports` map so tools
  that `require('<pkg>/package.json')` (license scanners, version
  reporters) keep working alongside the conditional exports introduced in
  the previous release (`ERR_PACKAGE_PATH_NOT_EXPORTED`).

## [0.3.1] - 2026-07-05

### Fixed

- **npm packaging — Node-compatible entry.** The npm package previously
  shipped only the wasm-bindgen *bundler*-target output, whose static
  `.wasm` import fails on Node's CJS path (`tsx`/`ts-node` in non-ESM
  packages) with an opaque `SyntaxError: Invalid or unexpected token`.
  The package now additionally ships the *nodejs*-target CJS glue under
  `node/` and routes Node consumers to it via a conditional `exports`
  map (`node` → CJS with filesystem wasm loading, `default` → bundler
  ESM). `require()`, native ESM `import`, and CJS TS runners all work
  without loader hooks. A pre-publish smoke test (CJS `require` + ESM
  `import`) now guards this path in CI. Rust API unchanged.

### Changed

- `u-numflow` dependency `^0.2` → `^0.3` (compatible; 0.3.0 publishes the
  previously-unreleased `wasm` feature and input-validation hardening —
  no API used by this crate changed).


## [0.3.0] - 2026-06-12

### Changed — BREAKING (WASM)

- WASM input objects (`solve_vrp` — including nested customer, vehicle, depot,
  and `config` objects) now **reject unknown keys** with an explicit
  `unknown field` error instead of silently ignoring them
  (`serde(deny_unknown_fields)`).
- Known consumer pitfall this surfaces: GA options must be sent under
  `config` (not `ga_config`) — previously a misnamed key was silently
  dropped and the solver ran with default GA parameters.

### Changed

- Dependency: `u-metaheur` `^0.2` → `^0.3`.

## [0.2.4] - 2026-06-10

### Changed

- WASM: dropped legacy `*_json` parameter-name suffixes — exported functions
  take native JS objects/arrays, and JSON-string arguments are now rejected
  early with a descriptive error.

## Earlier releases

- 0.2.3 — 2026-06-10
- 0.2.2 — 2026-03-09
- 0.2.1 — 2026-03-08
- 0.2.0 — 2026-03-08
- 0.1.0 — 2026-02-09
