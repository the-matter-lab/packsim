use crate::lattice;
use crate::linalg::V3;
use crate::score::Environment;
use std::cmp::Ordering;

#[derive(Clone)]
pub struct ShellMol {
    pub template: usize,
    // The lattice vector, in the environment's cell, that moves the template onto this molecule.
    pub shift: [i64; 3],
    pub coords: Vec<V3>,
    pub centroid: V3,
    pub n: usize,
}

/// One value per subset of a shell's slots, keyed by a mask whose bit i marks slot i. The mask
/// holds slots 0 to 127, so for a shell of more than 128 molecules the cache computes each value
/// afresh.
pub(crate) struct SubsetCache<T> {
    entries: Vec<(u128, T)>,
    latest: Option<T>,
}

impl<T> Default for SubsetCache<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            latest: None,
        }
    }
}

impl<T> SubsetCache<T> {
    pub(crate) fn get_or_insert_with(
        &mut self,
        shell_len: usize,
        subset: u128,
        build: impl FnOnce() -> T,
    ) -> &T {
        if shell_len > 128 {
            return self.latest.insert(build());
        }
        let position = match self.entries.iter().position(|(seen, _)| *seen == subset) {
            Some(position) => position,
            None => {
                self.entries.push((subset, build()));
                self.entries.len() - 1
            }
        };
        &self.entries[position].1
    }
}

pub(crate) fn subset_bit(i: usize) -> u128 {
    if i < 128 { 1u128 << i } else { 0 }
}

pub(crate) struct Neighbour {
    pub(crate) distance: f64,
    pub(crate) template: usize,
    pub(crate) shift: [i64; 3],
    pub(crate) centroid: V3,
}

impl Neighbour {
    fn order(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.template.cmp(&other.template))
            .then(self.shift.cmp(&other.shift))
    }
}

pub(crate) fn tiling_neighbors(
    env: &Environment,
    center: &V3,
    radius: f64,
) -> Result<Vec<Neighbour>, String> {
    let grid = lattice::image_grid(&env.linv, radius)?;
    let mut out = Vec::new();
    for (j, template) in env.templates.iter().enumerate() {
        let base = env.linv * (center - template.centroid);
        let z0 = [
            base[0].round() as i64,
            base[1].round() as i64,
            base[2].round() as i64,
        ];
        for dz in grid.clone() {
            let z = lattice::add3(z0, dz);
            let centroid = template.centroid + lattice::shift(&env.l, z);
            let distance = (centroid - center).norm();
            if distance <= radius {
                out.push(Neighbour {
                    distance,
                    template: j,
                    shift: z,
                    centroid,
                });
            }
        }
    }
    Ok(out)
}

/// Return the anchor first, then the m - 1 molecules with the smallest mean atom distance
/// to the anchor centroid.
pub fn build_shell(anchor: usize, env: &Environment, m: usize) -> Result<Vec<ShellMol>, String> {
    Ok(build_shell_with_gap(anchor, env, m)?.0)
}

/// Return build_shell's shell, a lower bound on how much farther, by mean atom distance to the
/// anchor's centroid, the nearest molecule left out is than the farthest kept, and the farthest
/// kept molecule's mean distance. The gap is infinite for m = 1, whose shell is the anchor alone.
pub fn build_shell_with_gap(
    anchor: usize,
    env: &Environment,
    m: usize,
) -> Result<(Vec<ShellMol>, f64, f64), String> {
    debug_assert!(m >= 1, "a shell needs at least one molecule");
    let home = &env.templates[anchor];
    let anchor_mol = || ShellMol {
        template: anchor,
        shift: [0, 0, 0],
        coords: home.coords.clone(),
        centroid: home.centroid,
        n: home.n_atoms(),
    };
    if m == 1 {
        return Ok((vec![anchor_mol()], f64::INFINITY, 0.0));
    }
    let c0 = home.centroid;
    let longest = 2.0
        * (0..3)
            .map(|k| env.l.column(k).norm())
            .fold(0.0f64, f64::max);
    // Estimate a starting radius from the density of centroids. Pad it by the largest
    // atom-to-centroid distance, since the mean atom distance can exceed the centroid distance.
    // Limit the initial radius to longest, then grow it until the shell is complete.
    let extent = env
        .templates
        .iter()
        .map(|t| {
            t.coords
                .iter()
                .map(|p| (p - t.centroid).norm())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max);
    let density_radius = (3.0 * m as f64 * env.l.determinant().abs()
        / (4.0 * std::f64::consts::PI * env.templates.len() as f64))
        .cbrt();
    let mut radius = (1.25 * density_radius + extent).min(longest);
    let keep = m - 1;
    let (neighbors, nearest_out) = loop {
        let mut found: Vec<Neighbour> = Vec::new();
        // A lower bound on the mean distance of every molecule left out: those beyond the radius
        // have centroids, and so mean distances, farther than it.
        let margin = if radius < longest {
            1e-9 * (1.0 + 2.0 * radius + 2.0 * c0.norm())
        } else {
            0.0
        };
        let mut nearest_out = radius - margin;
        let mut nearby = tiling_neighbors(env, &c0, radius)?;
        nearby.retain(|image| image.template != anchor || image.shift != [0; 3]);
        // By Jensen's inequality, centroid distance bounds the mean atom distance from below.
        // Evaluate the closest m - 1 centroids first to bound the shell's farthest member.
        if nearby.len() > keep {
            nearby.select_nth_unstable_by(keep - 1, Neighbour::order);
        }
        let mut upper: f64 = 0.0;
        for (position, image) in nearby.into_iter().enumerate() {
            let lower = image.distance;
            let slack = 1e-9 * (1.0 + lower + c0.norm() + image.centroid.norm());
            if position >= keep && lower > upper + slack {
                nearest_out = nearest_out.min(lower - slack);
                continue;
            }
            let offset = lattice::shift(&env.l, image.shift);
            let template = &env.templates[image.template];
            let mean = template
                .coords
                .iter()
                .map(|p| (p + offset - c0).norm())
                .sum::<f64>()
                / template.n_atoms() as f64;
            if position < keep {
                upper = upper.max(mean);
            }
            // Shell membership uses mean atom distance. Centroid distance only prunes candidates.
            found.push(Neighbour {
                distance: mean,
                ..image
            });
        }
        // Template and shift break ties, so selecting then sorting gives the same prefix as a full
        // sort.
        if found.len() > keep {
            found.select_nth_unstable_by(keep - 1, Neighbour::order);
            nearest_out = found[keep..]
                .iter()
                .map(|image| image.distance)
                .fold(nearest_out, f64::min);
            found.truncate(keep);
        }
        found.sort_by(Neighbour::order);
        // Below longest, leave room for rounding in the centroid bound before excluding molecules
        // outside the radius. At or above longest, use the unpadded bound.
        if found.len() >= keep && found[keep - 1].distance <= radius - margin {
            break (found, nearest_out);
        }
        radius = if radius < longest {
            (radius * 1.6).min(longest)
        } else {
            radius * 1.6
        };
    };

    let farthest = neighbors[keep - 1].distance;
    let gap = nearest_out - farthest;
    let mut shell = vec![anchor_mol()];
    for image in neighbors {
        let offset = lattice::shift(&env.l, image.shift);
        let template = &env.templates[image.template];
        shell.push(ShellMol {
            template: image.template,
            shift: image.shift,
            coords: template.coords.iter().map(|p| p + offset).collect(),
            centroid: image.centroid,
            n: template.n_atoms(),
        });
    }
    Ok((shell, gap, farthest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn shell_search_radius_preserves_exhaustive_atom_order() {
        let (src, _) = fixtures::four_atom_pair();
        for m in [4, 15, 129] {
            let anchor = src.anchors[0];
            let center = src.templates[anchor].centroid;
            let mut radius = 2.0
                * (0..3)
                    .map(|k| src.l.column(k).norm())
                    .fold(0.0f64, f64::max);
            let expected = loop {
                let mut all: Vec<_> = tiling_neighbors(&src, &center, radius)
                    .unwrap()
                    .into_iter()
                    .filter(|image| image.template != anchor || image.shift != [0; 3])
                    .map(|image| {
                        let offset = lattice::shift(&src.l, image.shift);
                        let t = &src.templates[image.template];
                        let mean = t
                            .coords
                            .iter()
                            .map(|p| (p + offset - center).norm())
                            .sum::<f64>()
                            / t.n_atoms() as f64;
                        (mean, image.template, image.shift)
                    })
                    .collect();
                all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                if all.len() >= m - 1 && all[m - 2].0 <= radius {
                    break all;
                }
                radius *= 1.6;
            };
            let actual = build_shell(anchor, &src, m).unwrap();
            for (mol, &(_, j, z)) in actual[1..].iter().zip(&expected) {
                assert_eq!(mol.template, j);
                let offset = lattice::shift(&src.l, z);
                let coords: Vec<_> = src.templates[j].coords.iter().map(|p| p + offset).collect();
                assert_eq!(mol.coords, coords);
            }
        }
    }
}
