//! Predict escapes from tracked masks and forecasts alone.
use super::{bit, expand, targets, Masks, ALL, H, LANES};

pub(super) struct Profile {
    depth: usize,
    exposure: i32,
    margin: usize,
    window: usize,
    wall: i32,
    cap: i32,
    min_spread: Option<u32>,
}

impl Profile {
    pub(super) fn parse(s: &str) -> Self {
        let (s, min_spread) = match s.split_once('@') {
            Some((profile, threshold)) => (profile, Some(threshold.parse().unwrap())),
            None => (s, None),
        };
        let fields: Vec<_> = s.split(',').map(|v| v.parse::<usize>().unwrap()).collect();
        let [depth, exposure, margin, window, wall, cap] = fields[..] else {
            panic!("Invalid strategy")
        };
        assert!(
            (6..=H).contains(&depth)
                && exposure <= 1000
                && (1..=25).contains(&margin)
                && window <= H
                && wall <= 1000
                && cap <= 100000
        );
        Self {
            depth,
            exposure: exposure as i32,
            margin,
            window,
            wall: wall as i32,
            cap: cap as i32,
            min_spread,
        }
    }

    // In flat risk fields no lane has a meaningful advantage. The
    // incumbent still plans from this ship's own lane and visible tracks.
    pub(super) fn use_incumbent(&self, x: usize, risk: &[f32]) -> bool {
        let Some(threshold) = self.min_spread else {
            return false;
        };
        let local = &risk[x.saturating_sub(self.depth)..=(x + self.depth).min(LANES - 1)];
        let lo = local.iter().copied().fold(1., f32::min);
        let hi = local.iter().copied().fold(0., f32::max);
        (hi - lo) * 10000. < threshold as f32
    }

    pub(super) fn choose(&self, x: usize, masks: &Masks, risk: &[f32]) -> usize {
        // Keep paths that can attain the longest known survival even when
        // no escape lasts all 26 ticks. Score a destination on that path.
        let mut reach = bit(x);
        let mut horizon = 0;
        let mut options = 0;
        for &blocked in masks {
            reach = expand(reach) & !blocked;
            if reach == 0 {
                break;
            }
            horizon += 1;
            if horizon <= self.depth {
                options = reach;
            }
        }
        if horizon == 0 {
            return 0;
        }
        let depth = horizon.min(self.depth);
        let mut viable = ALL;
        for &mask in masks[depth..horizon].iter().rev() {
            viable = expand(viable) & !mask;
        }
        options &= expand(viable);
        // A crossing just before or after arrival can close a future turn.
        // Include both in the clearance cost, but only exact hits forbid moves.
        let obs = masks[depth.saturating_sub(self.window + 1)..(depth + self.window).min(H)]
            .iter()
            .fold(bit(LANES), |a, b| a | b);
        let mut best = i32::MAX;
        let mut goal = x;
        while options != 0 {
            let j = options.trailing_zeros() as usize;
            options &= options - 1;
            let left = j - (128 - (obs & (bit(j) - 1)).leading_zeros() as usize);
            let right = (obs >> j).trailing_zeros() as i32 - 1;
            let clearance = (left.min(self.margin) as i32).min(right);
            let wall = 10usize.saturating_sub(j.min(78 - j)) as i32;
            let exposure = ((risk[j] * self.exposure as f32 * 100.).round() as i32).min(self.cap);
            let cost = exposure + self.wall * wall + 10 * x.abs_diff(j) as i32 - 100 * clearance;
            if cost < best {
                best = cost;
                goal = j;
            }
        }
        let mut safe = bit(goal);
        for &b in masks[..depth - 1].iter().rev() {
            safe = expand(safe) & !b;
        }
        let lanes = targets(x);
        (0..3)
            .filter(|&a| safe & bit(lanes[a]) != 0)
            .min_by_key(|&a| lanes[a].abs_diff(goal))
            .unwrap()
    }
}
