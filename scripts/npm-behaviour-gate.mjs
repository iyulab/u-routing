// Binding behaviour gate: `config.max_vehicles` is kept, never ignored.
//
//   PKG_NAME=<package-name> node scripts/npm-behaviour-gate.mjs
//
// Run it from a directory where the package is installed -- the publish
// workflow's smoke directory, or any directory with a local build under
// node_modules. The package is resolved from the working directory, not from
// this file. The publish workflow runs it after the README examples and before
// `npm publish`; keeping the assertions in a file rather than in the workflow
// means the same checks can run against a local build before the push that
// publishes, so an assertion the engine no longer satisfies is found there.

import { createRequire } from 'node:module'
import { join } from 'node:path'

const pkg = process.env.PKG_NAME
if (!pkg) {
  console.error('usage: PKG_NAME=<package-name> node npm-behaviour-gate.mjs')
  process.exit(2)
}
const requireFromCwd = createRequire(join(process.cwd(), 'noop.js'))
const m = requireFromCwd(pkg)
let checks = 0
const ok = (c, msg) => { checks++; if (!c) throw new Error(msg) }

const depot = { x: 0, y: 0 }
// The settings each method reads -- one it does not read is refused.
const settings = {
  ga: { population_size: 10, max_generations: 5, seed: 1 },
  alns: { max_iterations: 20, seed: 1 },
}
const base = (method) => settings[method] || {}
// Six customers of demand 10, two vehicles of 20: one route's worth
// cannot be carried.
const customers = []
for (let i = 1; i <= 6; i++) {
  const a = 2 * Math.PI * i / 6
  customers.push({ id: i, x: Math.cos(a) * 10, y: Math.sin(a) * 10, demand: 10 })
}
const two = [{ capacity: 20 }, { capacity: 20 }]
for (const method of ['nn', 'savings', 'ga', 'alns']) {
  const out = m.solve_vrp({ depots: [depot], customers, vehicles: two, method,
                            config: Object.assign({}, base(method), { max_vehicles: 2 }) })
  ok(out.num_vehicles <= 2, method + ': ' + out.num_vehicles + ' routes')
  const served = out.routes.reduce((n, r) => n + r.length, 0)
  ok(out.unassigned.length !== 0 && served + out.unassigned.length === 6,
    method + ': unassigned ' + JSON.stringify(out.unassigned))
}
// Without the limit the same request needs a third route, so the
// check above measures the limit.
for (const method of ['savings', 'ga', 'alns']) {
  const out = m.solve_vrp({ depots: [depot], customers, vehicles: two, method, config: base(method) })
  ok(out.num_vehicles === 3, method + ': unlimited gave ' + out.num_vehicles)
}

// The length of vehicles is not a limit: a single entry states one
// capacity, and savings/ga/alns still open as many routes as needed.
for (const method of ['savings', 'ga', 'alns']) {
  const out = m.solve_vrp({ depots: [depot], customers, vehicles: [{ capacity: 20 }],
                            method, config: base(method) })
  ok(out.num_vehicles > 1, method + ': a single capacity entry became a fleet cap')
  ok(out.unassigned.length === 0, method + ': unexpected unassigned ' + JSON.stringify(out.unassigned))
}
// A setting the method does not read is refused, not ignored.
let refused = null
try {
  m.solve_vrp({ depots: [depot], customers, vehicles: two, method: 'nn', config: { population_size: 10 } })
} catch (e) { refused = e }
ok(refused && refused.code === 'invalid_option' && refused.parameter === 'config.population_size',
   'nn with population_size: ' + (refused ? refused.code + ' ' + refused.parameter : 'accepted'))
// One place has one name, whatever the reason: a NaN and a string at the same
// coordinate, in the problem and in the solution to check.
{
  const at = (call) => { try { call(); return 'accepted' } catch (e) { return e.code + ' ' + e.parameter } }
  const place = (x) => at(() => m.solve_vrp({
    depots: [depot], customers: [{ ...customers[0], x }], vehicles: two, method: 'nn' }))
  ok(place(NaN) === 'value_not_finite customers[0].x', 'a NaN coordinate: ' + place(NaN))
  ok(place('far') === 'malformed_input customers[0].x', 'a string coordinate: ' + place('far'))
  const routes = (entry) => at(() => m.check_vrp_solution(
    { depots: [depot], customers, vehicles: two, method: 'nn' }, { routes: [[entry]] }))
  // An array is not read as an object whose fields come in order.
  const listed = at(() => m.solve_vrp({ depots: [depot], customers: [[1, 10, 0]], vehicles: two, method: 'nn' }))
  ok(listed.startsWith('malformed_input customers'), 'an array as a customer: ' + listed)
  ok(routes(NaN) === 'value_not_finite solution.routes[0]', 'a NaN visit: ' + routes(NaN))
  ok(routes('a') === 'malformed_input solution.routes[0]', 'a string visit: ' + routes('a'))
}
// The time limit holds in WebAssembly too: a budget far longer than the
// limit ends on the clock (performance.now()), not on the budget -- on
// sixty customers, which neither search finishes within a millisecond.
const sixty = []
for (let i = 1; i <= 60; i++) {
  sixty.push({ id: i, x: Math.cos(i) * 10 * (1 + i % 3), y: Math.sin(i) * 10, demand: 1 })
}
for (const [method, budget] of [['ga', { max_generations: 1000000, stagnation_limit: 0 }], ['alns', { max_iterations: 100000000 }]]) {
  const started = Date.now()
  const out = m.solve_vrp({ depots: [depot], customers: sixty, vehicles: [{ capacity: 20 }], method,
                            config: Object.assign({ seed: 1, time_limit_ms: 1 }, budget) })
  ok(out.stop_reason === 'time_limit', method + ': stop_reason ' + out.stop_reason)
  ok(Date.now() - started < 5000, method + ': ran ' + (Date.now() - started) + ' ms past a 1 ms limit')
}
// A fleet of several kinds: every method plans with all of them, each route is
// on a kind that carries it, and `count` bounds the vehicles of a kind.
const kinds = [{ capacity: 20, fixed_cost: 1 }, { capacity: 60, fixed_cost: 30 }]
for (const method of ['nn', 'savings', 'ga', 'alns']) {
  const out = m.solve_vrp({ depots: [depot], customers, vehicles: kinds, method, config: base(method) })
  ok(out.unassigned.length === 0, method + ': mixed fleet left out ' + JSON.stringify(out.unassigned))
  out.routes.forEach((route, i) => {
    ok(out.route_summaries[i].load <= kinds[out.route_vehicles[i]].capacity,
      method + ': route ' + i + ' of load ' + out.route_summaries[i].load + ' on kind ' + out.route_vehicles[i])
  })
  const counted = m.solve_vrp({ depots: [depot], customers, vehicles: [{ capacity: 20, count: 1 }], method,
                                config: base(method) })
  ok(counted.routes.length === 1 && counted.unassigned.length === 4,
    method + ': one vehicle of 20 gave ' + counted.routes.length + ' routes, left out ' + counted.unassigned.length)
}
// Several depots: each route runs out of its vehicle's depot, the plan measures it from there, the
// plan check agrees, and what cannot be said with several depots is refused by name.
const places = [{ x: 0, y: 0 }, { x: 100, y: 0 }]
const beside = [
  { id: 1, x: 10, y: 0, demand: 1 }, { id: 2, x: 20, y: 0, demand: 1 },
  { id: 3, x: 90, y: 0, demand: 1 }, { id: 4, x: 80, y: 0, demand: 1 },
]
const atBoth = [{ capacity: 5 }, { capacity: 5, depot: 1 }]
for (const method of ['nn', 'savings', 'ga', 'alns']) {
  const problem = { depots: places, customers: beside, vehicles: atBoth, method, config: base(method) }
  const out = m.solve_vrp(problem)
  ok(out.unassigned.length === 0 && out.routes.length === 2, method + ': two depots left out ' + JSON.stringify(out.unassigned))
  // 0 -> 10 -> 20 -> 0 and 100 -> 90 -> 80 -> 100: 40 each.
  ok(Math.abs(out.total_distance - 80) < 1e-9, method + ': two depots ' + out.total_distance)
  out.routes.forEach((route, i) => {
    const from = atBoth[out.route_vehicles[i]].depot || 0
    ok(route.every((id) => (id <= 2) === (from === 0)), method + ': route ' + JSON.stringify(route) + ' from depot ' + from)
  })
  const verdict = m.check_vrp_solution(problem, {
    routes: out.routes, route_vehicles: out.route_vehicles, unassigned: out.unassigned,
    total_distance: out.total_distance, total_cost: out.total_cost,
  })
  ok(verdict.feasible, method + ': two depots checked ' + JSON.stringify(verdict.violations))
}
let spanned = null
try {
  m.solve_vrp({ depots: places, customers: beside, vehicles: atBoth, method: 'savings', config: { max_vehicles: 2 } })
} catch (e) { spanned = e }
ok(spanned && spanned.code === 'invalid_option' && spanned.parameter === 'config.max_vehicles',
   'a fixed fleet with two depots: ' + (spanned ? spanned.code + ' ' + spanned.parameter : 'accepted'))
let none = null
try {
  m.solve_vrp({ depots: places, customers: beside, vehicles: [{ capacity: 5, depot: 2 }], method: 'nn' })
} catch (e) { none = e }
ok(none && none.code === 'parameter_out_of_range' && none.parameter === 'depot' && none.index === 0,
   'a depot that is none: ' + (none ? none.code + ' ' + none.parameter : 'accepted'))

// Pickups and deliveries: a pair rides one route, pickup first, and the vehicle's capacity is
// measured along the route -- two pairs of 3 do not fit a vehicle of 4 together (6) but go one after
// the other (3). The plan check agrees, names a split or reversed pair, and what cannot plan pairs
// is refused by name.
const pairs = [
  { id: 1, x: 10, y: 0, demand: 3, delivery: 11 }, { id: 2, x: 20, y: 0, demand: 3, delivery: 12 },
  { id: 11, x: 12, y: 0 }, { id: 12, x: 22, y: 0 },
]
const pairProblem = (method, vehicles) => ({ depots: [depot], customers: pairs, vehicles, method, config: base(method) })
for (const method of ['nn', 'savings', 'alns']) {
  const problem = pairProblem(method, [{ capacity: 4 }])
  const out = m.solve_vrp(problem)
  ok(out.unassigned.length === 0, method + ': pairs left out ' + JSON.stringify(out.unassigned))
  out.routes.forEach((route, i) => {
    for (const [pickup, delivery] of [[1, 11], [2, 12]]) {
      const at = route.indexOf(pickup)
      ok((at === -1 && route.indexOf(delivery) === -1) || (at !== -1 && route.indexOf(delivery) > at),
        method + ': pair ' + pickup + '->' + delivery + ' on ' + JSON.stringify(route))
    }
    ok(out.route_summaries[i].load <= 4, method + ': route ' + i + ' of load ' + out.route_summaries[i].load)
  })
  const verdict = m.check_vrp_solution(problem, { routes: out.routes, unassigned: out.unassigned })
  ok(verdict.feasible, method + ': pairs checked ' + JSON.stringify(verdict.violations))
}
// "nn" drives one route per vehicle of the list, so it takes two entries of one depot; the others want one kind per depot.
const twoVehicles = [{ capacity: 8 }, { capacity: 8 }]
const parted = m.check_vrp_solution(pairProblem('nn', twoVehicles),
  { routes: [[1, 2, 12], [11]], route_vehicles: [0, 1], unassigned: [] })
ok(parted.violations.some((v) => v.code === 'pair_split' && v.pickup === 1 && v.delivery === 11),
  'a pair on two routes: ' + JSON.stringify(parted.violations))
const reversed = m.check_vrp_solution(pairProblem('nn', twoVehicles),
  { routes: [[11, 1, 2, 12]], unassigned: [] })
ok(reversed.violations.some((v) => v.code === 'pair_order' && v.pickup === 1 && v.delivery === 11),
  'a delivery before its pickup: ' + JSON.stringify(reversed.violations))
let unpaired = null
try { m.solve_vrp(pairProblem('ga', [{ capacity: 4 }])) } catch (e) { unpaired = e }
ok(unpaired && unpaired.code === 'invalid_option' && unpaired.parameter === 'method',
  'pairs with ga: ' + (unpaired ? unpaired.code + ' ' + unpaired.parameter : 'accepted'))
let ghost = null
try {
  m.solve_vrp({ depots: [depot], customers: [{ id: 1, x: 1, y: 0, demand: 1, delivery: 9 }], vehicles: [{ capacity: 4 }], method: 'nn' })
} catch (e) { ghost = e }
ok(ghost && ghost.code === 'invalid_option' && ghost.parameter === 'customers[0].delivery',
  'a delivery that is none: ' + (ghost ? ghost.code + ' ' + ghost.parameter : 'accepted'))

// Skills: customers side by side go on different routes when different vehicles can serve them,
// one nobody can serve is unassigned, and the plan check names what a vehicle lacks.
for (const method of ['nn', 'savings', 'ga', 'alns']) {
  const problem = {
    depots: [depot], method, config: base(method),
    customers: [
      { id: 1, x: 10, y: 0, skills: ['gas'] }, { id: 2, x: 11, y: 0, skills: ['lift'] },
      { id: 3, x: -10, y: 0, skills: ['gas'] }, { id: 4, x: -11, y: 0, skills: ['lift'] },
      { id: 5, x: 5, y: 0, skills: ['gas', 'lift'] },
    ],
    vehicles: [{ count: 1, skills: ['gas'] }, { count: 1, skills: ['lift'] }],
  }
  const out = m.solve_vrp(problem)
  const byVehicle = [0, 1].map((v) => out.routes.filter((_, i) => out.route_vehicles[i] === v).flat().sort())
  ok(JSON.stringify(byVehicle) === '[[1,3],[2,4]]', method + ': skills ' + JSON.stringify(byVehicle))
  ok(JSON.stringify(out.unassigned) === '[5]', method + ': nobody can do 5 ' + JSON.stringify(out.unassigned))
  const wrong = m.check_vrp_solution(problem, { routes: [[1, 2]], route_vehicles: [0], unassigned: [3, 4, 5] })
  ok(wrong.violations.length === 1 && wrong.violations[0].code === 'skill_missing' &&
    wrong.violations[0].customer === 2 && wrong.violations[0].vehicle === 0 &&
    JSON.stringify(wrong.violations[0].skills) === '["lift"]',
    method + ': the wrong vehicle ' + JSON.stringify(wrong.violations))
}

// Links: two vehicles start a visit together, the starts say so, and the plan check names a link
// that is broken or half served.
{
  const problem = {
    depots: [depot], method: 'alns', config: { seed: 1, max_iterations: 100 },
    customers: [
      { id: 1, x: 50, y: 0, service_time: 5, links: [{ customer: 2, min: 0, max: 0 }] },
      { id: 2, x: 50, y: 0, service_time: 5 }, { id: 3, x: 50, y: 20, service_time: 5 },
    ],
    vehicles: [{ count: 2 }],
  }
  const out = m.solve_vrp(problem)
  const start = Object.fromEntries(out.routes.flatMap((r, i) => r.map((id, k) => [id, out.route_summaries[i].starts[k]])))
  ok(out.unassigned.length === 0 && Math.abs(start[1] - start[2]) < 1e-9, 'links: starts ' + JSON.stringify(start))
  const broken = m.check_vrp_solution(problem, { routes: [[1, 2], [3]] }).violations
  ok(JSON.stringify(broken) === '[{"code":"link_broken","customer":1,"linked":2}]', 'links: ' + JSON.stringify(broken))
  const half = m.check_vrp_solution(problem, { routes: [[1, 3]], unassigned: [2] }).violations
  ok(JSON.stringify(half) === '[{"code":"link_split","customer":1,"linked":2}]', 'links: ' + JSON.stringify(half))
  let refused
  try { m.solve_vrp({ ...problem, method: 'savings', config: {} }) } catch (e) { refused = e }
  ok(refused && refused.code === 'invalid_option' && refused.parameter === 'method',
    'links under savings: ' + (refused ? refused.code + ' ' + refused.parameter : 'accepted'))
}

console.log(`behaviour gate: ok (${checks} checks)`)
