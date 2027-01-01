//! What a visit asks of its vehicle beyond room and time.

/// A set of up to 128 skills, each a number below 128: what a customer asks for
/// ([`Customer::with_skills`](super::Customer::with_skills)) or a vehicle has
/// ([`Vehicle::with_skills`](super::Vehicle::with_skills)). Which skill a number stands for is the
/// caller's; only the comparison of the two sets means anything here.
///
/// # Examples
///
/// ```
/// use u_routing::models::SkillSet;
///
/// let crane = SkillSet::from_bits(0b01);
/// let cold = SkillSet::from_bits(0b10);
/// let both = crane.union(cold);
/// assert!(both.covers(crane));
/// assert!(!crane.covers(both));
/// assert!(crane.covers(SkillSet::NONE));
/// ```
// Two words rather than a `u128`, whose alignment of 16 would pad every customer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SkillSet([u64; 2]);

impl SkillSet {
    /// No skill.
    pub const NONE: SkillSet = SkillSet([0; 2]);

    /// The set of the skills whose bits are set in `bits`.
    pub const fn from_bits(bits: u128) -> Self {
        SkillSet([bits as u64, (bits >> 64) as u64])
    }

    /// The set as bits: skill `k` is bit `k`.
    pub const fn bits(self) -> u128 {
        self.0[0] as u128 | (self.0[1] as u128) << 64
    }

    /// The skills in either set.
    #[must_use]
    pub const fn union(self, other: SkillSet) -> SkillSet {
        SkillSet([self.0[0] | other.0[0], self.0[1] | other.0[1]])
    }

    /// Whether every skill of `asked` is in this set.
    #[inline]
    pub const fn covers(self, asked: SkillSet) -> bool {
        (asked.0[0] & !self.0[0]) | (asked.0[1] & !self.0[1]) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_is_its_bits_on_both_words() {
        let (low, high) = (1u128 << 3, 1u128 << 127);
        let both = SkillSet::from_bits(low).union(SkillSet::from_bits(high));
        assert_eq!(both.bits(), low | high);
        for one in [low, high] {
            assert!(both.covers(SkillSet::from_bits(one)));
            assert!(!SkillSet::from_bits(one).covers(both));
        }
        assert!(SkillSet::NONE.covers(SkillSet::NONE));
    }
}
