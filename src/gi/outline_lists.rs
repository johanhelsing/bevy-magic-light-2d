//! A shape's outline, handed out to its fills before upload.
//!
//! A shape built of parts (`OccluderPart`) is its fills' distance outside
//! and its outline's inside. The SDF pass measures a texel inside a fill
//! against that fill's own list of outline stretches, never against every
//! stretch: a pass that walked every stretch for every tile of the screen
//! cost as much again as one without them. A fill's list holds each
//! stretch near enough to it to be nearest inside it within the stretch's
//! reach ([`outline_reach`]); deeper than that the light has faded to
//! nothing, and the pass reads the texel as that deep, its depth no less
//! than the reach. A bound, not a sentinel: whatever else reads the field
//! (a spark bounced off rock) gets a sane distance.

use bevy::prelude::*;

use crate::gi::occluder_merge::OccluderBox;
use crate::gi::types::OccluderPart;

/// How many `lit_depth`s deep the light fades below 1/256, the least
/// `interior_fade` (`gi_raymarch.wesl`) lets through: a little past ln 256,
/// so a texel read at the reach is dark.
const DEPTHS_TO_LEAST_FADE: f32 = 5.6;

/// The reach the pass is given for a shape lit at any depth: as far as a
/// half float holds, and further than any screen.
const REACH_ANY: f32 = 6e4;

/// How deep inside its shape a stretch is measured: as deep as the shape's
/// light shows. A shape lit with a floor or through itself is lit at any
/// depth.
fn outline_reach(stretch: &OccluderBox) -> f32
{
    if stretch.lit_floor > 0.0 || stretch.lit_through > 0.5 {
        return f32::INFINITY;
    }
    stretch.lit_depth.max(0.0) * DEPTHS_TO_LEAST_FADE
}

/// The box's axis-aligned bounds, as center and half size.
fn bounds(b: &OccluderBox) -> (Vec2, Vec2)
{
    let x = (b.rotation * Vec3::X).truncate().abs();
    let y = (b.rotation * Vec3::Y).truncate().abs();
    (b.center, x * b.h_extent.x + y * b.h_extent.y)
}

/// The boxes in the order the SDF pass reads them, and how many it walks:
/// every box but the outline stretches first, then each fill's stretches as
/// a list of its own, its start and length in the fill's first two params
/// and its shape's reach in the third. A stretch near two fills is in both
/// lists.
pub(crate) fn lay_out(boxes: &[OccluderBox]) -> (Vec<OccluderBox>, u32)
{
    let (mut stretches, mut out): (Vec<OccluderBox>, Vec<OccluderBox>) =
        boxes.iter().partition(|b| b.part == OccluderPart::Outline);
    let walked = out.len() as u32;
    if stretches.is_empty() {
        return (out, walked);
    }

    // Swept along x: the stretches' left edges, sorted, bound the ones a
    // fill can reach to a slice.
    let left = |s: &OccluderBox| {
        let (c, h) = bounds(s);
        c.x - h.x
    };
    let reach_most = stretches.iter().map(outline_reach).fold(0.0, f32::max);
    let widest = stretches.iter().map(|s| bounds(s).1.x).fold(0.0, f32::max);
    stretches.sort_by(|a, b| left(a).total_cmp(&left(b)));
    let lefts: Vec<f32> = stretches.iter().map(left).collect();

    let mut lists = Vec::new();
    for fill in out.iter_mut().filter(|b| b.part == OccluderPart::Fill) {
        let (fc, fh) = bounds(fill);
        let from = lefts.partition_point(|&l| l < fc.x - fh.x - reach_most - 2.0 * widest);
        let to = lefts.partition_point(|&l| l <= fc.x + fh.x + reach_most);
        let start = lists.len();
        for stretch in &stretches[from..to] {
            let (sc, sh) = bounds(stretch);
            let gap = ((sc - fc).abs() - (sh + fh)).max(Vec2::ZERO);
            if gap.length() <= outline_reach(stretch) {
                lists.push(*stretch);
            }
        }
        fill.params[0] = (walked as usize + start) as f32;
        fill.params[1] = (lists.len() - start) as f32;
        fill.params[2] = outline_reach(fill).min(REACH_ANY);
    }
    out.extend(lists);
    (out, walked)
}

/// The last frame's boxes and their layout, so a frame where no occluder
/// moved, came or went reuses it.
#[derive(Default)]
pub(crate) struct OutlineLists
{
    input:  Vec<OccluderBox>,
    output: Vec<OccluderBox>,
    walked: u32,
}

impl OutlineLists
{
    pub(crate) fn lay_out(&mut self, boxes: &[OccluderBox]) -> (&[OccluderBox], u32)
    {
        if boxes != self.input {
            (self.output, self.walked) = lay_out(boxes);
            self.input = boxes.to_vec();
        }
        (&self.output, self.walked)
    }
}

#[cfg(test)]
mod tests
{
    use super::*;

    fn part(part: OccluderPart, center: Vec2, h_extent: Vec2) -> OccluderBox
    {
        OccluderBox {
            center,
            rotation: Quat::IDENTITY,
            h_extent,
            radius: 0.0,
            kind: 0,
            params: [0.0; 8],
            lit_depth: 0.1,
            lit_floor: 0.0,
            lit_through: 0.0,
            part,
        }
    }

    /// A fill's list is the stretches within reach of it, after every box
    /// the pass walks; a far stretch is in no list.
    #[test]
    fn a_fill_lists_the_stretches_within_its_reach()
    {
        let fill = part(OccluderPart::Fill, Vec2::ZERO, Vec2::new(2.0, 0.25));
        let near = part(
            OccluderPart::Outline,
            Vec2::new(0.0, 0.25),
            Vec2::new(2.0, 0.0),
        );
        let far = part(
            OccluderPart::Outline,
            Vec2::new(10.0, 0.0),
            Vec2::new(0.0, 1.0),
        );
        let whole = part(OccluderPart::Whole, Vec2::new(5.0, 5.0), Vec2::ONE);
        let (laid, walked) = lay_out(&[far, fill, near, whole]);
        assert_eq!(walked, 2);
        assert_eq!(laid.len(), 3);
        let fill = laid.iter().find(|b| b.part == OccluderPart::Fill).unwrap();
        assert_eq!((fill.params[0], fill.params[1]), (2.0, 1.0));
        assert_eq!(fill.params[2], 0.1 * DEPTHS_TO_LEAST_FADE);
        assert_eq!(laid[2].center, near.center);
    }

    /// A shape lit with a floor is lit at any depth, so its fill lists
    /// every stretch.
    #[test]
    fn a_floor_reaches_every_stretch()
    {
        let mut fill = part(OccluderPart::Fill, Vec2::ZERO, Vec2::splat(0.25));
        let mut far = part(
            OccluderPart::Outline,
            Vec2::new(10.0, 0.0),
            Vec2::new(0.0, 1.0),
        );
        fill.lit_floor = 1.0;
        far.lit_floor = 1.0;
        let (laid, walked) = lay_out(&[fill, far]);
        assert_eq!((walked, laid.len()), (1, 2));
        assert_eq!((laid[0].params[1], laid[0].params[2]), (1.0, REACH_ANY));
    }
}
