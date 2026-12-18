// The share of its brightness a light keeps `d` from the lamp: all of it at
// the lamp, none at its reach or past it. The rim `(1 - x^power)²` brings
// it to nothing with no edge; the tail pulls the middle down, into a hot
// center and a long faint tail. The two numbers come from where the light
// is at half (`OmniLightSource2D::curve`, which is this function on the
// CPU).
fn light_falloff(d: f32, reach: f32, power: f32, tail: f32) -> f32 {
    if (d >= reach) {
        return 0.0;
    }
    let x  = d / reach;
    let x2 = x * x;
    // A power of 2 is every light with a tail, which is most of them: no
    // `pow` for those.
    var edge = x2;
    if (power != 2.0) {
        edge = pow(x, power);
    }
    let rim = 1.0 - edge;
    return rim * rim / (1.0 + tail * x2);
}
