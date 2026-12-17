import super::gi_math::{fast_normalize_2d, distance_squared, hash};
import super::gi_camera::{CameraParams, sdf_uv_to_world, world_to_sdf_uv, bilinear_sample_r};

// How close to an occluder a march may pass before it counts as blocked.
// A march that starts nearer than this fails on its first step, so a caller
// starting on a boundary moves its origin out past it first.
fn min_march_sdf(camera_params: CameraParams) -> f32 {
    return camera_params.pixel_world_size.x * 0.6;
}

// Where `lit_from` puts a point, and the distance there, which the first
// step of a march from it reads.
struct Lit {
    at:  vec2<f32>,
    sdf: f32,
}

// Where a point inside an occluder, or nearer its boundary than the march's
// minimum distance, gathers its light: itself pushed out along the SDF
// gradient to that distance. A point already clear of every boundary is
// its own. Inside a shape the distance is only an estimate (a union's is
// exact outside, not in), so the push is taken again from where it lands,
// a few times, until the point is clear.
fn lit_from(
    p:             vec2<f32>,
    sdf_at_p:      f32,
    sdf:           texture_2d<f32>,
    sdf_sampler:   sampler,
    camera_params: CameraParams,
) -> Lit {
    let min_sdf = min_march_sdf(camera_params);
    let h = camera_params.pixel_world_size.x;
    var at = p;
    var d = sdf_at_p;
    for (var i = 0; i < 4; i++) {
        if d >= min_sdf {
            return Lit(at, d);
        }
        let dx = bilinear_sample_r(sdf, sdf_sampler,
            world_to_sdf_uv(at + vec2<f32>(h, 0.0), camera_params.view_proj, camera_params.inv_sdf_scale)) - d;
        let dy = bilinear_sample_r(sdf, sdf_sampler,
            world_to_sdf_uv(at + vec2<f32>(0.0, h), camera_params.view_proj, camera_params.inv_sdf_scale)) - d;
        let grad = vec2<f32>(dx, dy);
        let len = length(grad);
        if len <= 0.0 {
            return Lit(at, d);
        }
        at += grad / len * (min_sdf - d + h * 0.5);
        d = bilinear_sample_r(sdf, sdf_sampler,
            world_to_sdf_uv(at, camera_params.view_proj, camera_params.inv_sdf_scale));
    }
    return Lit(at, d);
}

// Where a point inside an occluder leaves it on its way to `toward`, and how
// far it travelled inside: xy the first point clear of the boundary by the
// march's minimum distance, z the distance inside. Inside, the distance to the
// nearest surface is never more than the distance to where the ray leaves, so
// stepping by it never steps out past the exit (sphere tracing, from inside).
// A point `toward` inside the same occluder ends the walk there.
fn exit_toward(
    p:             vec2<f32>,
    toward:        vec2<f32>,
    sdf:           texture_2d<f32>,
    sdf_sampler:   sampler,
    camera_params: CameraParams,
) -> vec3<f32> {
    let min_sdf = min_march_sdf(camera_params);
    let px      = camera_params.pixel_world_size.x;
    let reach   = distance(p, toward);
    let dir     = (toward - p) / max(reach, 1e-6);
    var walked  = 0.0;
    var inside  = 0.0;
    for (var i = 0; i < 24; i++) {
        let at = p + dir * walked;
        let d = bilinear_sample_r(sdf, sdf_sampler,
            world_to_sdf_uv(at, camera_params.view_proj, camera_params.inv_sdf_scale));
        if !(d < min_sdf) || walked >= reach {
            break;
        }
        let step = max(abs(d), px);
        if d < 0.0 {
            inside += step;
        }
        walked += step;
    }
    return vec3<f32>(p + dir * min(walked, reach), inside);
}

// A fade below this lights nothing a screen shows (under one step of 8 bits),
// so a probe that deep is a cave's and skips its marches.
const LEAST_FADE: f32 = 1.0 / 256.0;

// How much of its surface's light a point `sdf_at_p` into an occluder gets:
// faded by depth over the occluder's `lit_depth`, never below its
// `lit_floor`; 1 outside. An occluder with no depth gives its floor alone.
fn interior_fade(sdf_at_p: f32, interior: vec2<f32>) -> f32 {
    // Written so a NaN distance counts as outside, never as a cave.
    if !(sdf_at_p < 0.0) {
        return 1.0;
    }
    let floor = clamp(interior.y, 0.0, 1.0);
    if interior.x <= 0.0 {
        return floor;
    }
    let faded = exp(sdf_at_p / interior.x);
    return max(floor, select(faded, 0.0, faded < LEAST_FADE));
}

struct RayMarchResult {
    success:  i32,      //
    step: i32,          // steps
    pose: vec2<f32>,    // curr spot
}

fn raymarch(
    in_ray_origin:      vec2<f32>,
    in_ray_target:      vec2<f32>,
    max_steps:          i32,
    sdf:                texture_2d<f32>,
    sdf_sampler:        sampler,
    camera_params:      CameraParams,
    rm_jitter_contrib:  f32,
) -> RayMarchResult {

    var ray_target  = in_ray_target;
    var ray_origin  = in_ray_origin;
    let target_uv   = world_to_sdf_uv(ray_target, camera_params.view_proj, camera_params.inv_sdf_scale);
    let target_dist = bilinear_sample_r(sdf, sdf_sampler, target_uv);

    if (target_dist < 0.0) {
        let t = ray_target;
        ray_target = ray_origin;
        ray_origin = t;
    }

    let ray_direction          = fast_normalize_2d(ray_target - ray_origin);
    let stop_at                = distance_squared(ray_origin, ray_target);

    var ray_progress:   f32    = 0.0;
    var h                      = vec2<f32>(0.0);
    var h_prev                 = h;
    let min_sdf                = min_march_sdf(camera_params);
    var inside                 = true;
    let max_inside_dist        = 20.0;
    let max_inside_dist_sq     = max_inside_dist * max_inside_dist;

    for (var i: i32 = 0; i < max_steps; i++) {

        h_prev = h;
        h = ray_origin + ray_progress * ray_direction;

        if ((ray_progress * ray_progress >= stop_at) || (inside && (ray_progress * ray_progress > max_inside_dist))) {
            return RayMarchResult(1, i, h_prev);
        }


        let uv = world_to_sdf_uv(h, camera_params.view_proj, camera_params.inv_sdf_scale);
        if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
            return RayMarchResult(0, i, h_prev);
        }

        let scene_dist = bilinear_sample_r(sdf, sdf_sampler, uv);
        if ((scene_dist <= min_sdf && !inside)) {
            return RayMarchResult(0, i, h);
        }
        if (scene_dist > 0.0) {
            inside = false;
        }
        let ray_travel = max(abs(scene_dist), camera_params.pixel_world_size.x);

        if (rm_jitter_contrib > 0.0) {
            // Jitter step.
            let jitter = hash(h);
            ray_progress += ray_travel * (1.0 - rm_jitter_contrib) + rm_jitter_contrib * ray_travel * jitter;
        } else {
            ray_progress += ray_travel;
        }
    }

    return RayMarchResult(0, max_steps, h);
}

// How a march goes from where it starts: its first step, taken already,
// and the rule for every step after. A pixel marches toward each of its
// filter's taps from the same point, and a probe casts each of its bounce
// rays from the same point, so each takes the first step once and every
// march goes on from it.
struct FirstStep {
    // How far it goes; 0 when the march fails where it starts.
    travel:     f32,
    // The shortest step the march takes.
    min_travel: f32,
    // How much of each step is jittered by a hash of where it is.
    jitter:     f32,
}

fn first_step(
    start:         Lit,
    min_travel:    f32,
    jitter:        f32,
    camera_params: CameraParams,
) -> FirstStep {
    let uv = world_to_sdf_uv(start.at, camera_params.view_proj, camera_params.inv_sdf_scale);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || start.sdf <= min_march_sdf(camera_params) {
        return FirstStep(0.0, min_travel, jitter);
    }
    let ray_travel = max(abs(start.sdf), min_travel);
    return FirstStep(ray_travel * (1.0 - jitter) + jitter * ray_travel * hash(start.at), min_travel, jitter);
}

// A march toward a lamp or a filter tap: steps of any length.
fn first_primary_step(start: Lit, jitter: f32, camera_params: CameraParams) -> FirstStep {
    return first_step(start, 0.0, jitter, camera_params);
}

// A bounce ray: steps of at least a pixel, so a ray grazing an occluder
// still gets somewhere in its 32 steps.
fn first_bounce_step(start: Lit, jitter: f32, camera_params: CameraParams) -> FirstStep {
    return first_step(start, camera_params.pixel_world_size.x, jitter, camera_params);
}

// Where a march from `p` starts, for a caller with no `Lit` of its own.
fn start_at(
    p:             vec2<f32>,
    sdf:           texture_2d<f32>,
    sdf_sampler:   sampler,
    camera_params: CameraParams,
) -> Lit {
    return Lit(p, bilinear_sample_r(sdf, sdf_sampler,
        world_to_sdf_uv(p, camera_params.view_proj, camera_params.inv_sdf_scale)));
}

// The march from `start` along `direction` until it has gone the root of
// `stop_at` (success) or meets an occluder, leaves the distance texture or
// runs out of steps.
fn march_on(
    start:         Lit,
    first:         FirstStep,
    direction:     vec2<f32>,
    stop_at:       f32,
    max_steps:     i32,
    sdf:           texture_2d<f32>,
    sdf_sampler:   sampler,
    camera_params: CameraParams,
) -> RayMarchResult {
    if stop_at <= 0.0 {
        return RayMarchResult(1, 0, vec2<f32>(0.0));
    }
    if first.travel <= 0.0 {
        return RayMarchResult(0, 0, start.at);
    }
    let leg = march_leg(
        sdf,
        Field(camera_params, min_march_sdf(camera_params), 0.0, vec2<f32>(0.0)),
        sdf_sampler,
        Leg(start.at, direction, first.travel, 1, start.at),
        first,
        stop_at,
        max_steps,
    );
    return RayMarchResult(max(leg.success, 0), leg.step, leg.pose);
}

// How a march reads one distance texture: the camera that maps to it, how
// near a surface a sample blocks, how near its target a march has arrived
// (0: only at it), and how far inside the texture's edge, in uv, it reads.
struct Field {
    camera_params: CameraParams,
    blocked_at:    f32,
    arrived_at:    f32,
    edge:          vec2<f32>,
}

// Where a march is: its origin and direction, how far it has gone, its
// next step's number and the last point it reached.
struct Leg {
    origin:    vec2<f32>,
    direction: vec2<f32>,
    progress:  f32,
    step:      i32,
    pose:      vec2<f32>,
}

// How a leg ended: success 1 at the target, 0 blocked or out of steps, -1
// where it left the field, with `leg` where it stood then.
struct LegResult {
    success:  i32,
    step:     i32,
    pose:     vec2<f32>,
    progress: f32,
}

// The march loop every march runs, in one distance texture: on from `leg`
// until it has gone the root of `stop_at`, comes within `arrived_at` of
// that, meets an occluder, leaves the texture or runs out of steps.
fn march_leg(
    sdf:         texture_2d<f32>,
    field:       Field,
    sdf_sampler: sampler,
    leg:         Leg,
    first:       FirstStep,
    stop_at:     f32,
    max_steps:   i32,
) -> LegResult {
    var ray_progress = leg.progress;
    var h            = leg.pose;
    var h_prev       = h;
    let reach        = sqrt(stop_at);

    for (var i: i32 = leg.step; i < max_steps; i++) {

        h_prev = h;
        h = leg.origin + ray_progress * leg.direction;

        if ray_progress * ray_progress >= stop_at {
            return LegResult(1, i, h_prev, ray_progress);
        }

        let uv = world_to_sdf_uv(h, field.camera_params.view_proj, field.camera_params.inv_sdf_scale);
        if any(uv < field.edge) || any(uv > 1.0 - field.edge) {
            return LegResult(-1, i, h_prev, ray_progress);
        }

        if field.arrived_at > 0.0 && reach - ray_progress <= field.arrived_at {
            return LegResult(1, i, h, ray_progress);
        }

        let scene_dist = bilinear_sample_r(sdf, sdf_sampler, uv);
        if scene_dist <= field.blocked_at {
            return LegResult(0, i, h, ray_progress);
        }

        let ray_travel = max(abs(scene_dist), first.min_travel);

        ray_progress += ray_travel * (1.0 - first.jitter) + first.jitter * ray_travel * hash(h);
    }

    return LegResult(0, max_steps, h, ray_progress);
}

// Whether a lamp at `in_ray_target` is in sight from `start.at`: marched in
// the fine SDF while it lasts, then on in the coarse one, which covers more
// of the world at a lower resolution. A wall thinner than a coarse texel
// can sample above zero there, so a coarse sample blocks within half a
// texel of a surface, and a march that close to its lamp has arrived: a
// lamp a hand's width from a wall would otherwise go dark as its march
// moved into the coarse SDF. The fine SDF hands over a texel inside its
// edge, where a bilinear sample still reads only its own texels, not the
// zero border past them. The extraction drops a lamp past the coarse SDF,
// so a march leaving it fails.
fn raymarch_light(
    start:         Lit,
    first:         FirstStep,
    in_ray_target: vec2<f32>,
    max_steps:     i32,
    sdf:           texture_2d<f32>,
    coarse_sdf:    texture_2d<f32>,
    sdf_sampler:   sampler,
    camera_params: CameraParams,
    coarse_params: CameraParams,
) -> RayMarchResult {
    let stop_at = distance_squared(start.at, in_ray_target);
    if stop_at <= 0.0 {
        return RayMarchResult(1, 0, vec2<f32>(0.0));
    }
    if first.travel <= 0.0 {
        return RayMarchResult(0, 0, start.at);
    }
    let direction = normalize(in_ray_target - start.at);
    let fine_edge = 1.0 / vec2<f32>(textureDimensions(sdf));
    let fine = march_leg(
        sdf,
        Field(camera_params, min_march_sdf(camera_params), 0.0, fine_edge),
        sdf_sampler,
        Leg(start.at, direction, first.travel, 1, start.at),
        first,
        stop_at,
        max_steps,
    );
    if fine.success >= 0 {
        return RayMarchResult(fine.success, fine.step, fine.pose);
    }
    let coarse_texel = camera_params.pixel_world_size.x * camera_params.screen_size.x
                     * coarse_params.sdf_scale.x / f32(textureDimensions(coarse_sdf).x);
    let coarse_min   = max(min_march_sdf(camera_params), coarse_texel * 0.5);
    let coarse = march_leg(
        coarse_sdf,
        Field(coarse_params, coarse_min, coarse_min, vec2<f32>(0.0)),
        sdf_sampler,
        Leg(start.at, direction, fine.progress, fine.step, fine.pose),
        first,
        stop_at,
        max_steps,
    );
    return RayMarchResult(max(coarse.success, 0), coarse.step, coarse.pose);
}

// Whether `in_ray_target` is in sight from `start.at`, marched from there
// with its first step taken already (`first_primary_step`).
fn raymarch_primary_from(
    start:         Lit,
    first:         FirstStep,
    in_ray_target: vec2<f32>,
    max_steps:     i32,
    sdf:           texture_2d<f32>,
    sdf_sampler:   sampler,
    camera_params: CameraParams,
) -> RayMarchResult {
    return march_on(
        start,
        first,
        normalize(in_ray_target - start.at),
        distance_squared(start.at, in_ray_target),
        max_steps,
        sdf,
        sdf_sampler,
        camera_params,
    );
}

fn raymarch_primary(
    in_ray_origin:     vec2<f32>,
    in_ray_target:     vec2<f32>,
    max_steps:         i32,
    sdf:               texture_2d<f32>,
    sdf_sampler:       sampler,
    camera_params:     CameraParams,
    rm_jitter_contrib: f32,
) -> RayMarchResult {
    let start = start_at(in_ray_origin, sdf, sdf_sampler, camera_params);
    return raymarch_primary_from(
        start,
        first_primary_step(start, rm_jitter_contrib, camera_params),
        in_ray_target,
        max_steps,
        sdf,
        sdf_sampler,
        camera_params,
    );
}

// A bounce ray from `start.at` to `in_ray_target`, marched with its first
// step taken already (`first_bounce_step`). A ray toward a point inside an
// occluder is blocked: that point is where the march would start back from,
// and a march fails where its start is inside.
fn raymarch_bounce_from(
    start:         Lit,
    first:         FirstStep,
    in_ray_target: vec2<f32>,
    max_steps:     i32,
    sdf:           texture_2d<f32>,
    sdf_sampler:   sampler,
    camera_params: CameraParams,
) -> RayMarchResult {
    let target_uv   = world_to_sdf_uv(in_ray_target, camera_params.view_proj, camera_params.inv_sdf_scale);
    let target_dist = bilinear_sample_r(sdf, sdf_sampler, target_uv);
    if (target_dist < 0.0) {
        return RayMarchResult(0, 0, in_ray_target);
    }
    return march_on(
        start,
        first,
        fast_normalize_2d(in_ray_target - start.at),
        distance_squared(start.at, in_ray_target),
        max_steps,
        sdf,
        sdf_sampler,
        camera_params,
    );
}
