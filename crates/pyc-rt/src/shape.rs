//! Phase 13 Hidden-Class Object Shapes (`ShapeTable`).
//!
//! Assigns every [`crate::heap::PyInstance`] a compact `shape_id: u32` describing the exact
//! attribute-name -> fixed-offset slot mapping inside `PyInstance.slots`. Instances initialized
//! in the same order share identical shape transition chains, turning repeated `self.x` lookups
//! into fixed-offset slot loads guarded by a single `u32` shape ID check.

use rustc_hash::FxHashMap;

/// Immutable hidden-class layout descriptor for a set of instance attribute names.
#[derive(Clone, Debug)]
pub struct Shape {
    pub id: u32,
    pub names: Vec<String>,
    pub offsets: FxHashMap<String, usize>,
    pub transitions: FxHashMap<String, u32>,
}

/// Process-wide transition tree of hidden-class object shapes.
#[derive(Debug)]
pub struct ShapeTable {
    shapes: Vec<Shape>,
}

impl Default for ShapeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeTable {
    /// Creates a new [`ShapeTable`] seeded with empty root shape `0`.
    pub fn new() -> Self {
        Self {
            shapes: vec![Shape {
                id: 0,
                names: Vec::new(),
                offsets: FxHashMap::default(),
                transitions: FxHashMap::default(),
            }],
        }
    }

    /// Returns the fixed slot index of `attr` in `shape_id`, if present.
    #[inline]
    pub fn lookup(&self, shape_id: u32, attr: &str) -> Option<usize> {
        self.shapes
            .get(shape_id as usize)
            .and_then(|s| s.offsets.get(attr).copied())
    }

    /// Returns the ordered slice of attribute names belonging to `shape_id`.
    #[inline]
    pub fn names(&self, shape_id: u32) -> &[String] {
        self.shapes
            .get(shape_id as usize)
            .map_or(&[], |s| s.names.as_slice())
    }

    /// Read-only variant of [`ShapeTable::transition`]: returns the cached `(shape, slot)` when the
    /// attribute already exists or a transition edge was previously created, else `None`.
    #[inline]
    pub fn peek_transition(&self, from_shape: u32, attr: &str) -> Option<(u32, usize)> {
        let s = self.shapes.get(from_shape as usize)?;
        if let Some(&slot) = s.offsets.get(attr) {
            return Some((from_shape, slot));
        }
        let &next_id = s.transitions.get(attr)?;
        let slot = self
            .shapes
            .get(next_id as usize)
            .and_then(|ns| ns.offsets.get(attr).copied())
            .unwrap_or(0);
        Some((next_id, slot))
    }

    /// Transitions from `from_shape` by adding a new attribute `attr`.
    /// Returns `(new_shape_id, slot_index)`. If `attr` already exists, returns `(from_shape, slot)`.
    pub fn transition(&mut self, from_shape: u32, attr: &str) -> (u32, usize) {
        let idx = from_shape as usize;
        if let Some(s) = self.shapes.get(idx) {
            if let Some(&slot) = s.offsets.get(attr) {
                return (from_shape, slot);
            }
            if let Some(&next_id) = s.transitions.get(attr) {
                let slot = self
                    .shapes
                    .get(next_id as usize)
                    .and_then(|ns| ns.offsets.get(attr).copied())
                    .unwrap_or(0);
                return (next_id, slot);
            }
        }

        let new_id = u32::try_from(self.shapes.len()).unwrap_or(u32::MAX);
        let mut names = self
            .shapes
            .get(idx)
            .map_or_else(Vec::new, |s| s.names.clone());
        let mut offsets = self
            .shapes
            .get(idx)
            .map_or_else(FxHashMap::default, |s| s.offsets.clone());
        let slot = names.len();
        names.push(attr.to_owned());
        offsets.insert(attr.to_owned(), slot);

        self.shapes.push(Shape {
            id: new_id,
            names,
            offsets,
            transitions: FxHashMap::default(),
        });
        if let Some(parent) = self.shapes.get_mut(idx) {
            parent.transitions.insert(attr.to_owned(), new_id);
        }
        (new_id, slot)
    }

    /// Computes a new shape with `attr` removed (`del obj.attr`), returning `(new_shape_id, removed_slot)`.
    pub fn remove_attr(&mut self, from_shape: u32, attr: &str) -> Option<(u32, usize)> {
        let idx = from_shape as usize;
        let removed_slot = self.shapes.get(idx)?.offsets.get(attr).copied()?;
        let remaining: Vec<String> = self.shapes[idx]
            .names
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != removed_slot)
            .map(|(_, n)| n.clone())
            .collect();
        let mut cur = 0u32;
        for name in &remaining {
            let (next, _) = self.transition(cur, name);
            cur = next;
        }
        Some((cur, removed_slot))
    }

    /// Returns total number of distinct shapes allocated (useful for diagnostics & tests).
    #[inline]
    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }
}
