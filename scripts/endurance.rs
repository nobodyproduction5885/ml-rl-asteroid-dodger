//! Streaming Endurance physics and planner for scripts/qualify.py.
//! The Python parent owns the seeded spawn stream and recurrent CUDA inference.
//! No hidden scene information is passed to decisions.
use std::io::{self, Read, Write};
mod predictive;
const BLOCK: usize = 512;
const LANES: usize = 79;
const ALL: u128 = (1 << LANES) - 1;
const H: usize = 26;
// The slowest rock takes at most floor(297 / 7) ticks to pass the ship.
const FULL: usize = 42;
type Masks = [u128; H];

fn expand(x: u128) -> u128 {
    (x | x << 1 | x >> 1) & ALL
}
fn bit(x: usize) -> u128 {
    1 << x
}
fn targets(x: usize) -> [usize; 3] {
    [x, x.saturating_sub(1), (x + 1).min(78)]
}
fn reflect(x: i32) -> i32 {
    428 - ((x - 12).rem_euclid(832) - 416).abs()
}
fn blocked(x: i32) -> u128 {
    let lo = ((x - 50).div_euclid(5) + 1).max(0);
    let hi = ((x - 1) / 5 + 1).min(79);
    (1 << hi) - (1 << lo)
}

#[derive(Default, Clone, Copy, PartialEq)]
struct Rock {
    x: i32,
    y: i32,
    vx: i32,
    vy: i32,
}
impl Rock {
    fn advance(&mut self) {
        self.x += self.vx;
        self.y += self.vy;
        if self.x < 12 || self.x > 428 {
            self.x = reflect(self.x);
            self.vx = -self.vx;
        }
    }
    fn forecast(self, masks: &mut [u128]) {
        let gap = 258 - self.y;
        for dt in (gap.div_euclid(self.vy) + 1).max(1)
            ..=((gap + 39).div_euclid(self.vy)).min(masks.len() as i32)
        {
            masks[dt as usize - 1] |= blocked(reflect(self.x + dt * self.vx));
        }
    }
}

#[derive(Default)]
struct Arena {
    rocks: [Rock; 12],
    seen: [Option<usize>; 12],
    tracks: Vec<Rock>,
}
struct Frame {
    masks: Masks,
    extended: [u128; FULL],
    left: i32,
    risk: [f32; 79],
    delta: [f32; 79],
    impacts: Vec<(u128, usize)>,
}
impl Frame {
    fn hit(&self, x: usize) -> Option<usize> {
        self.impacts
            .iter()
            .filter(|(mask, _)| mask & bit(x) != 0)
            .map(|p| p.1)
            .min()
    }
}
impl Arena {
    fn step(
        &mut self,
        t: usize,
        draws: &mut impl Iterator<Item = Rock>,
        inputs: &mut Vec<f32>,
    ) -> Frame {
        if t == 0 {
            for r in &mut self.rocks {
                *r = draws.next().unwrap();
            }
        }
        let left = 240 - ((t as i32 * 3) % 480 - 240).abs();
        let fog = |r: &Rock| r.x >= left && r.x < left + 200 && r.y < 180;
        // Match predicted contacts by value, as in memory_lab. Only the
        // post-step warning measurement needs per-spawn identities.
        for r in &mut self.tracks {
            r.advance();
        }
        let mut known = Vec::with_capacity(12);
        for r in self.tracks.iter().filter(|r| fog(r)) {
            if !known.contains(r) {
                known.push(*r);
            }
        }
        let hidden = known.len();
        let (mut visible, mut fresh, mut upper) = (0, 0, 0);
        for (i, r) in self.rocks.iter().enumerate() {
            if (0..320).contains(&r.y) && !fog(r) {
                self.seen[i].get_or_insert(t);
                visible += 1;
                if r.y < 180 {
                    upper += 1;
                }
                if !known.contains(r) {
                    if !self.tracks.contains(r) {
                        fresh += 1;
                    }
                    known.push(*r);
                }
            }
        }
        self.tracks = known;
        let pos = left as f64 / 240.;
        inputs.extend([
            pos as f32,
            visible as f32 / 12.,
            hidden as f32 / 12.,
            fresh as f32 / 12.,
            upper as f32 / 12.,
        ]);
        for i in 0..9 {
            inputs.push((1. - (8. * pos - i as f64).abs()).max(0.) as f32);
        }
        let mut extended = [0; FULL];
        for r in &self.tracks {
            r.forecast(&mut extended);
        }
        let mut impacts = vec![];
        for (i, r) in self.rocks.iter_mut().enumerate() {
            r.advance();
            if r.y > 332 {
                *r = draws.next().unwrap();
                self.seen[i] = None;
            }
            if (259..298).contains(&r.y) {
                impacts.push((blocked(r.x), t + 1 - self.seen[i].unwrap()));
            }
        }
        Frame {
            masks: extended[..H].try_into().unwrap(),
            extended,
            left,
            impacts,
            risk: [0.; 79],
            delta: [0.; 79],
        }
    }
}

fn straight(x: usize, m: &Masks) -> usize {
    let free = ALL ^ m.iter().fold(0, |a, b| a | b);
    let l = free & (bit(x + 1) - 1);
    let r = free >> x;
    let dl = if l == 0 {
        79
    } else {
        x + 1 - (128 - l.leading_zeros() as usize)
    };
    let dr = if r == 0 {
        79
    } else {
        r.trailing_zeros() as usize
    };
    let distances = [0, dl, dr];
    (0..3)
        .min_by_key(|&a| {
            let mut lane = x;
            for (t, mask) in m.iter().enumerate() {
                if t < distances[a] {
                    lane = targets(lane)[a];
                }
                if mask & bit(lane) != 0 {
                    return (H - t, distances[a]);
                }
            }
            (0, distances[a])
        })
        .unwrap()
}

fn route(x: usize, f: &Frame, scale: f32) -> usize {
    let m = &f.masks;
    let mut viable = ALL;
    for &b in m[12..].iter().rev() {
        viable = expand(viable) & !b;
    }
    let mut reach = bit(x);
    for &b in &m[..12] {
        reach = expand(reach) & !b;
    }
    let mut options = reach & expand(viable);
    if options == 0 {
        return straight(x, m);
    }
    let obs = m[..20].iter().fold(bit(79), |a, b| a | b);
    let (mut best, mut goal) = (f64::INFINITY, x);
    while options != 0 {
        let i = options.trailing_zeros() as usize;
        options &= options - 1;
        let left = 128 - (obs & (bit(i) - 1)).leading_zeros() as i32;
        let right = (obs >> i).trailing_zeros() as i32;
        let clearance = (i as i32 - left).min(right - 1).min(6);
        let wall = 9usize.saturating_sub(i.min(78 - i));
        let cost = (scale * f.risk[i]) as f64 + 0.012 * wall as f64 + 0.002 * x.abs_diff(i) as f64
            - 0.018 * clearance as f64;
        if cost < best {
            best = cost;
            goal = i;
        }
    }
    let mut safe = bit(goal);
    for &b in m[..11].iter().rev() {
        safe = expand(safe) & !b;
    }
    let lanes = targets(x);
    (0..3)
        .filter(|&i| safe & bit(lanes[i]) != 0)
        .min_by_key(|&i| lanes[i].abs_diff(goal))
        .unwrap()
}

fn weight(x: usize, f: &Frame, gain: f64, cap: f64) -> f32 {
    let lo = x.saturating_sub(12);
    let hi = (x + 13).min(79);
    let local = &f.risk[lo..hi];
    let spread = (local.iter().copied().fold(0., f32::max)
        - local.iter().copied().fold(1., f32::min)) as f64;
    if spread <= 0.01 {
        return 0.;
    }
    let mut reach = bit(x);
    for &mask in &f.masks[..6] {
        reach = expand(reach) & !mask;
    }
    let delta = f.delta[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
    let conf = spread / (spread + 0.04 + 2. * delta as f64);
    ((gain * conf).min(cap / spread) * (reach.count_ones() as f64 / 13.)) as f32
}

fn exits(x: usize, m: &Masks, base: usize) -> ([(usize, u32); 3], usize) {
    let scores = targets(x).map(|lane| {
        let mut reach = bit(lane);
        let mut room = 0;
        for (i, &mask) in m.iter().enumerate() {
            if i != 0 {
                reach = expand(reach);
            }
            reach &= !mask;
            if reach == 0 {
                return (i, room);
            }
            if i < 8 {
                room += reach.count_ones();
            }
        }
        (H, room)
    });
    let best = (0..3)
        .min_by_key(|&i| (H - scores[i].0, 64 - scores[i].1, i != base))
        .unwrap();
    (scores, best)
}

struct Choice {
    actions: [usize; 3],
    input: [f32; 24],
}
fn options(x: usize, f: &Frame, profile: (f64, f64)) -> Choice {
    let scale = weight(x, f, profile.0, profile.1);
    let base = route(x, f, 0.);
    let (scores, best) = exits(x, &f.masks, base);
    let mut actions = [base, route(x, f, scale), best];
    let mut input = [0.; 24];
    input[0] = x as f32 / 78.;
    input[1] = scale;
    for (i, a) in actions.iter_mut().enumerate() {
        if scores[*a].0 < scores[best].0 {
            *a = best;
        }
        let j = 2 + i * 4;
        input[j..j + 4].copy_from_slice(&[
            (*a == 1) as u8 as f32,
            (*a == 2) as u8 as f32,
            scores[*a].0 as f32 / 26.,
            scores[*a].1 as f32 / 64.,
        ]);
    }
    for i in 0..5 {
        let lane = (x + 6 * i).saturating_sub(12).min(78);
        input[14 + 2 * i] = f.risk[lane];
        input[15 + 2 * i] = f.delta[lane];
    }
    Choice { actions, input }
}

fn select(c: &Choice, weights: &[f32]) -> usize {
    let [base, adaptive, urgent] = c.actions;
    if base == adaptive && base == urgent {
        return base;
    }
    // Flat nn.Linear(24,64), SiLU, nn.Linear(64,2) in state_dict order.
    let mut gains = [weights[1728], weights[1729]];
    for i in 0..64 {
        let mut z = weights[1536 + i];
        for j in 0..24 {
            z += c.input[j] * weights[i * 24 + j];
        }
        let hidden = z / (1. + (-z).exp());
        gains[0] += hidden * weights[1600 + i];
        gains[1] += hidden * weights[1664 + i];
    }
    let k = usize::from(gains[1] > gains[0]);
    if gains[k] > 0.05 {
        c.actions[k + 1]
    } else {
        base
    }
}

fn rollout(mut x: usize, frames: &[Frame], policy: usize, p: (f64, f64)) -> usize {
    for (i, f) in frames.iter().enumerate() {
        let a = match policy {
            0 => route(x, f, 0.),
            1 => route(x, f, weight(x, f, p.0, p.1)),
            _ => exits(x, &f.masks, route(x, f, 0.)).1,
        };
        x = targets(x)[a];
        if f.hit(x).is_some() {
            return i;
        }
    }
    frames.len()
}

// A short warning is a retrospective sampling criterion only. Include
// earlier control decisions to price the cost of abandoning safe paths.
fn examples(frames: &[Frame], p: (f64, f64), recorded: &[u8]) -> (usize, Vec<f32>) {
    let mut path = vec![39];
    let mut warning = 0;
    for f in &frames[..frames.len() - 96] {
        let x = *path.last().unwrap();
        let next = if recorded.is_empty() {
            targets(x)[route(x, f, 0.)]
        } else {
            let lane = recorded[path.len() - 1] as usize;
            assert!(targets(x).contains(&lane));
            lane
        };
        path.push(next);
        if let Some(t) = f.hit(next) {
            warning = t;
            break;
        }
    }
    let end = path.len() - 1;
    if !recorded.is_empty() {
        assert_eq!(end, recorded.len());
        assert!(warning > 0);
    }
    let mut rows = vec![];
    for i in 0..end {
        let depth = end - i;
        let stride = if depth > 96 || warning == 0 {
            12
        } else if warning <= 8 {
            1
        } else {
            3
        };
        if depth % stride != 0 {
            continue;
        }
        let c = options(path[i], &frames[i], p);
        if c.actions[0] == c.actions[1] && c.actions[0] == c.actions[2] {
            continue;
        }
        let horizon = &frames[i..i + 96];
        let base = rollout(path[i], horizon, 0, p);
        rows.extend(c.input);
        for policy in 1..3 {
            let ticks = rollout(path[i], horizon, policy, p);
            rows.push((ticks as f32 - base as f32) / 96.);
        }
    }
    (warning, rows)
}

struct Flight {
    arena: Arena,
    lanes: Vec<usize>,
    warnings: Vec<usize>,
    history: Vec<Frame>,
}

fn read_bytes(n: usize) -> Vec<u8> {
    let mut buf = vec![0; n];
    io::stdin().lock().read_exact(&mut buf).unwrap();
    buf
}
fn floats(n: usize) -> Vec<f32> {
    read_bytes(4 * n)
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}
fn send_floats(out: &mut impl Write, values: &[f32]) {
    let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    out.write_all(&bytes).unwrap();
}
fn send_int(out: &mut impl Write, n: usize) {
    out.write_all(&(n as u32).to_le_bytes()).unwrap();
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let blocks: usize = args[2].parse().unwrap();
    let selectors: usize = args[3].parse().unwrap();
    let incumbent = (args.get(6).map(String::as_str) == Some("--incumbent")).then(|| {
        assert_eq!(selectors, 1);
        predictive::Profile::parse(&args[7])
    });
    let start = if incumbent.is_some() { 8 } else { 6 };
    let strategies: Vec<_> = args[start..]
        .iter()
        .map(|s| predictive::Profile::parse(s))
        .collect();
    let count = selectors + strategies.len();
    let fields = if incumbent.is_some() {
        assert!(!strategies.is_empty());
        316
    } else if strategies.is_empty() {
        158
    } else {
        237
    };
    let profile = (args[4].parse().unwrap(), args[5].parse().unwrap());
    let training = count == 0;
    let weights = floats(selectors * 1730);
    let mut histories = vec![];
    if training {
        for _ in 0..n {
            let len = u32::from_le_bytes(read_bytes(4).try_into().unwrap()) as usize;
            assert!(len <= blocks * BLOCK - 96);
            histories.push(read_bytes(len));
        }
    }
    let mut live: Vec<_> = (0..n)
        .map(|_| Flight {
            arena: Arena::default(),
            lanes: vec![39; count + 1],
            warnings: vec![0; count + 1],
            history: vec![],
        })
        .collect();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for b in 0..blocks {
        let mut inputs = Vec::new();
        let mut scenes = vec![];
        // Each rock lasts at least 23 steps. 288 draws cover the initial
        // twelve and every possible respawn in a 512-step block.
        let raw = read_bytes(live.len() * 288 * 6);
        for (game, buffer) in live.iter_mut().zip(raw.chunks_exact(288 * 6)) {
            let mut draws = buffer.chunks_exact(6).map(|r| Rock {
                x: i16::from_le_bytes([r[0], r[1]]) as i32,
                y: i16::from_le_bytes([r[2], r[3]]) as i32,
                vx: r[4] as i8 as i32,
                vy: r[5] as i32,
            });
            let frames: Vec<_> = (0..BLOCK)
                .map(|i| game.arena.step(b * BLOCK + i, &mut draws, &mut inputs))
                .collect();
            send_int(&mut out, 288 - draws.len());
            scenes.push(frames);
        }
        send_floats(&mut out, &inputs);
        out.flush().unwrap();
        let values = floats(live.len() * BLOCK * fields);
        let mut risks = values.chunks_exact(fields);
        for (game, mut frames) in live.iter_mut().zip(scenes) {
            let mut predictions = Vec::new();
            for f in &mut frames {
                let row = risks.next().unwrap();
                f.risk.copy_from_slice(&row[..79]);
                f.delta.copy_from_slice(&row[79..158]);
                if fields > 158 {
                    predictions.push(&row[158..]);
                }
            }
            if training {
                game.history.extend(frames);
                continue;
            }
            let mut paths = vec![255u8; BLOCK * (count + 1)];
            for (i, f) in frames.iter().enumerate() {
                for k in 0..=count {
                    if game.warnings[k] != 0 {
                        continue;
                    }
                    let x = game.lanes[k];
                    let mut delegated = false;
                    // A handoff always starts at this pilot's current lane.
                    // The incumbent's own trajectory cannot influence the challenger.
                    let reference = || {
                        if let Some(prior) = &incumbent {
                            let risk = &predictions[i][LANES..];
                            if !prior.use_incumbent(x, risk) {
                                return prior.choose(x, &f.masks, risk);
                            }
                        }
                        select(&options(x, f, profile), &weights[..1730])
                    };
                    let a = if k == 0 {
                        route(x, f, 0.)
                    } else if k > selectors {
                        let pilot = &strategies[k - selectors - 1];
                        let risk = &predictions[i][..LANES];
                        if pilot.extended {
                            // The high bit now records the ordinary forecast.
                            let prior = &predictions[i][LANES..];
                            delegated = !pilot.fog(x, prior, f.left);
                            if delegated {
                                pilot.choose(x, &f.extended, prior)
                            } else {
                                pilot
                                    .fog_profile
                                    .as_ref()
                                    .unwrap()
                                    .choose(x, &f.extended, risk)
                            }
                        } else if pilot.use_incumbent(x, risk) {
                            delegated = true;
                            reference()
                        } else {
                            pilot.choose(x, &f.masks, risk)
                        }
                    } else if incumbent.is_some() {
                        reference()
                    } else {
                        select(&options(x, f, profile), &weights[(k - 1) * 1730..k * 1730])
                    };
                    let next = targets(x)[a];
                    game.lanes[k] = next;
                    // Lanes are 0..78. The high bit records delegation and
                    // cannot turn any valid lane into the 255 padding byte.
                    paths[k * BLOCK + i] = next as u8 | ((delegated as u8) << 7);
                    if let Some(lead) = f.hit(next) {
                        game.warnings[k] = lead;
                    }
                }
            }
            for &warning in &game.warnings {
                send_int(&mut out, warning);
            }
            out.write_all(&paths).unwrap();
        }
        out.flush().unwrap();
        if !training {
            live.retain(|g| g.warnings.contains(&0));
        }
        if live.is_empty() {
            break;
        }
    }
    if training {
        for (game, path) in live.into_iter().zip(histories) {
            let (warning, rows) = examples(&game.history, profile, &path);
            send_int(&mut out, warning);
            send_int(&mut out, rows.len() / 26);
            send_floats(&mut out, &rows);
        }
    }
}
