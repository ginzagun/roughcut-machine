//! Exact rational arithmetic for frame rates and FCPXML timestamps.

use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 { 1 } else { a }
}

impl Rational {
    pub const fn new_unchecked(num: i64, den: i64) -> Self {
        Self { num, den }
    }

    pub fn new(num: i64, den: i64) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let sign = if den < 0 { -1 } else { 1 };
        let g = gcd(num, den);
        Some(Self {
            num: (num * sign) / g,
            den: (den * sign) / g,
        })
    }

    pub fn from_int(n: i64) -> Self {
        Self { num: n, den: 1 }
    }

    pub fn from_str_ratio(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.is_empty() {
            return None;
        }
        if let Some((a, b)) = s.split_once('/') {
            let num: i64 = a.trim().parse().ok()?;
            let den: i64 = b.trim().parse().ok()?;
            let r = Self::new(num, den)?;
            if r.num > 0 { Some(r) } else { None }
        } else if let Ok(v) = s.parse::<i64>() {
            if v > 0 { Some(Self::from_int(v)) } else { None }
        } else if let Ok(v) = s.parse::<f64>() {
            if v > 0.0 && v.is_finite() {
                Self::from_f64_approx(v)
            } else {
                None
            }
        } else {
            None
        }
    }

    pub fn from_f64_approx(v: f64) -> Option<Self> {
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        // Check against common broadcast/NTSC rates first
        let best = STANDARD_FPS
            .iter()
            .copied()
            .min_by(|a, b| {
                (a.as_f64() - v)
                    .abs()
                    .partial_cmp(&(b.as_f64() - v).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if (best.as_f64() - v).abs() / best.as_f64() < 0.002 {
            return Some(best);
        }
        let scale = 1000i64;
        Self::new((v * scale as f64).round() as i64, scale)
    }

    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    pub fn inv(self) -> Self {
        Self::new(self.den, self.num).expect("nonzero numerator for inv")
    }

    pub fn mul_int(self, k: i64) -> Self {
        Self::new(self.num * k, self.den).expect("valid den")
    }

    pub fn div_rational(self, rhs: Self) -> Self {
        Self::new(self.num * rhs.den, self.den * rhs.num).expect("valid den")
    }

    pub fn mul_rational(self, rhs: Self) -> Self {
        Self::new(self.num * rhs.num, self.den * rhs.den).expect("valid den")
    }

    /// round(seconds * self)
    pub fn mul_round(self, seconds: f64) -> i64 {
        (seconds * self.as_f64()).round() as i64
    }

    /// ceil(seconds * self)
    pub fn mul_ceil(self, seconds: f64) -> i64 {
        (seconds * self.as_f64()).ceil() as i64
    }

    /// Format frame count at this fps as FCPXML time string ("0s" or "num/dens").
    pub fn fcpxml_time(self, frames: i64) -> String {
        if frames == 0 {
            return "0s".to_string();
        }
        let t = Rational::new(frames * self.den, self.num).expect("valid fps");
        format!("{}/{}s", t.num, t.den)
    }

    /// Format frameDuration for FCPXML ("den/nums").
    pub fn fcpxml_frame_duration(self) -> String {
        let fd = self.inv();
        format!("{}/{}s", fd.num, fd.den)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

pub const STANDARD_FPS: [Rational; 12] = [
    Rational::new_unchecked(24000, 1001),
    Rational::new_unchecked(24, 1),
    Rational::new_unchecked(25, 1),
    Rational::new_unchecked(30000, 1001),
    Rational::new_unchecked(30, 1),
    Rational::new_unchecked(48, 1),
    Rational::new_unchecked(50, 1),
    Rational::new_unchecked(60000, 1001),
    Rational::new_unchecked(60, 1),
    Rational::new_unchecked(100, 1),
    Rational::new_unchecked(120000, 1001),
    Rational::new_unchecked(120, 1),
];

pub fn snap_fps(f: Option<Rational>) -> Rational {
    let Some(f) = f else {
        return Rational::new_unchecked(30, 1);
    };
    let fv = f.as_f64();
    let best = STANDARD_FPS
        .iter()
        .copied()
        .min_by(|a, b| {
            (a.as_f64() - fv)
                .abs()
                .partial_cmp(&(b.as_f64() - fv).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();
    if (best.as_f64() - fv).abs() / best.as_f64() < 0.02 {
        best
    } else {
        Rational::from_int((fv.round() as i64).max(1))
    }
}
