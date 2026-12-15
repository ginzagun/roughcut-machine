//! Time interval algebra: merge, subtract, bad_runs, orphan pruning.

pub type Interval = (f64, f64);

pub fn merge(iv: &[Interval], gap: f64) -> Vec<Interval> {
    if iv.is_empty() {
        return Vec::new();
    }
    let mut sorted = iv.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut out: Vec<Interval> = Vec::with_capacity(sorted.len());
    for (a, b) in sorted {
        if let Some(last) = out.last_mut() {
            if a <= last.1 + gap {
                if b > last.1 {
                    last.1 = b;
                }
                continue;
            }
        }
        out.push((a, b));
    }
    out
}

pub fn subtract(keep: &[Interval], cut: &[Interval]) -> Vec<Interval> {
    let mut res = Vec::new();
    for &(a, b) in keep {
        let mut pieces = vec![(a, b)];
        for &(c, d) in cut {
            let mut nxt = Vec::new();
            for (x, y) in pieces {
                if d <= x || c >= y {
                    nxt.push((x, y));
                    continue;
                }
                if c > x {
                    nxt.push((x, c));
                }
                if d < y {
                    nxt.push((d, y));
                }
            }
            pieces = nxt;
        }
        res.extend(pieces);
    }
    res
}

/// Convert window flags to merged intervals; widens qualifying runs across neighboring
/// `unsettled` windows (e.g., camera wobbling before/after a swing).
pub fn bad_runs(
    times: &[f64],
    bad: &[bool],
    win: f64,
    dur: f64,
    min_len: f64,
    fill_gap: f64,
    unsettled: Option<&[bool]>,
) -> Vec<Interval> {
    let raw: Vec<Interval> = times
        .iter()
        .zip(bad.iter())
        .filter_map(|(&t, &b)| if b { Some((t, (t + win).min(dur))) } else { None })
        .collect();
    let mut iv: Vec<Interval> = merge(&raw, fill_gap)
        .into_iter()
        .filter(|&(a, b)| b - a >= min_len)
        .collect();

    if let Some(unset) = unsettled {
        if !times.is_empty() && unset.len() == times.len() {
            let mut out = Vec::with_capacity(iv.len());
            for (a, b) in iv {
                let mut k = times.iter().position(|&t| t >= a - 1e-6).unwrap_or(0);
                while k > 0 && unset[k - 1] {
                    k -= 1;
                }
                let new_a = times[k];
                let mut j = times
                    .iter()
                    .rposition(|&t| t < b - 1e-6)
                    .unwrap_or(times.len() - 1);
                while j + 1 < times.len() && unset[j + 1] {
                    j += 1;
                }
                let new_b = dur.min(times[j] + win);
                out.push((new_a, new_b));
            }
            iv = merge(&out, 0.0);
        }
    }
    iv
}

/// Remove tiny b-roll leftovers adjacent to junk cuts (and longer tail leftovers right
/// before pressing stop at the end of the clip).
pub fn prune_orphans(
    keep: Vec<Interval>,
    junk: &[Interval],
    dur: f64,
    broll_trim: f64,
    orphan_len: f64,
    tail_orphan_len: f64,
) -> Vec<Interval> {
    if junk.is_empty() {
        return keep;
    }
    keep.into_iter()
        .filter(|&(a, b)| {
            let after_junk = junk.iter().any(|&(_, y)| (a - y).abs() < 0.05);
            let before_junk = junk.iter().any(|&(x, _)| (b - x).abs() < 0.05);
            let tail = after_junk && b >= dur - broll_trim - 0.05;
            let limit = if tail { tail_orphan_len } else { orphan_len };
            !((after_junk || before_junk) && (b - a) < limit)
        })
        .collect()
}
