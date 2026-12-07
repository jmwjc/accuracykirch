//=============================================================================
//  Figure : clamped circular plate under a uniform transverse load
//
//      Omega = { (x,y) | x^2+y^2 <= R^2 } ,  Gamma = { x^2+y^2 = R^2 }
//      q(x,y) = qbar = const
//      w = qbar/(64 Dbar) (R^2 - r^2)^2 ,  w = 0 , theta_n(w) = 0 on Gamma
//
//  Content
//    * the plate as a thin translucent cylinder, so that its mid-surface --
//      the surface the Kirchhoff theory lives on -- stays visible inside it;
//    * the mid-surface itself, a light grey disc with a heavy dark blue
//      border, so that it reads through the translucent body;
//    * the uniform load as a flat translucent sheet at z = t + hq (the graph
//      of the constant q-bar), together with one arrow per grid point, all of
//      the same length, running from that sheet down to the plate -- the
//      constant length is what makes the load look uniform.  The head of
//      these arrows is the solid cone that Arrow3 puts at the end of a path3.
//      They stand on nring rings about the centre plus one at the centre,
//      spaced dload apart and evenly spread along each projected ellipse;
//      dload alone sets their density;
//    * the clamped edge: no hatch (the manuscript states the clamp in words),
//      only the heavy dark blue circle of Gamma, drawn thicker than the rest
//      of the line work so that it reads as the clamped boundary;
//    * the radius R, dimensioned outside the plate, its dimension line
//      parallel to the y axis at the lower left of the figure;
//    * the coordinate triad, sitting on the centre of the mid-surface, with
//      the polar radius r drawn in the plane of the plate next to x and y.
//      lax sets the length of x, y and z, lr that of r, thr its azimuth.
//
//  Projection
//    The same pure orthographic map (x,y,z) -> pair as in
//    sinusoidal_plate.asy, so both figures of the manuscript share one view.
//
//  Compile :   asy -f pdf circle_plate.asy        -> circle_plate.pdf
//  Needs   :   asymptote, latex (STIX, as used by the manuscript)
//=============================================================================
settings.outformat = "pdf";
settings.prc      = false;
settings.render   = 0;              // nothing 3-D is handed to a renderer

real fs = 18;                      // global font size of every label [bp]

unitsize(4.8cm);                    // 1 model unit (R = 1) on paper
defaultpen(fontsize(fs));
texpreamble("\usepackage[notext]{stix}");   // LaTeX math, class font

//----------------------------------------------------------- projection -----
real el = 24;                       // elevation of the view [deg]
real az = 230;                      // azimuth   of the view [deg]
pair U = (-sin(radians(az)), -sin(radians(el))*cos(radians(az)));   // x axis
pair V = ( cos(radians(az)), -sin(radians(el))*sin(radians(az)));   // y axis
pair W = (0, cos(radians(el)));                                     // z axis
pair prj(real x, real y, real z=0) { return x*U + y*V + z*W; }
pair p3(triple v) { return prj(v.x, v.y, v.z); }

//------------------------------------------------------------- geometry -----
real R    = 1;                      // plate radius
real t    = 0.08;                   // plate thickness
real h    = t/2;                    // height of the mid-surface
real hq   = 0.20;                   // height of the uniform load sheet
int  nseg = 96;                     // samples per full circle
int  nring = 3;                     // load arrows: rings about the centre,
                                    // plus one arrow exactly at the centre
real dload = 0.34;                  // mean spacing of the arrows, in R: this
                                    // alone sets their density
real rcover = 0.93;                 // radius of the outermost ring, in R
real lax  = 1.5;                   // length of the x, y, z axes of the triad
real lr   = 0.50;                   // length of the polar radius r, in R
real thr  = 40;                     // its azimuth: into the first
                                    // quadrant of x and y
real ahsize = 6.0;                  // load arrowhead, as Arrow3(size=...)[bp]
real ahang  = 25;                   // ... and as Arrow3(angle=...) [deg]

//----------------------------------------------------------------- pens -----
pen pload  = rgb(0.78,0.06,0.06);                       // load arrows
pen ploadt = rgb(0.78,0.06,0.06) + fontsize(fs);        // its label
pen pline  = rgb(0.12,0.12,0.14);                       // line work
pen pglass = white + opacity(0.16);                     // plate faces
pen phid   = rgb(0.55,0.58,0.63) + linewidth(0.35) + dashed;
pen pmid   = rgb(0.90,0.91,0.92);                       // mid-surface, light grey
pen pmidl  = rgb(0.08,0.20,0.48) + linewidth(1.8);      // its border, dark blue
pen psh    = rgb(0.97,0.80,0.78) + opacity(0.40);       // the load sheet
pen pdim   = rgb(0.35,0.35,0.38);                       // dimension lines
pen pdimt  = rgb(0.20,0.20,0.23) + fontsize(fs);
pen ppoint = rgb(1.00,0.24,0.60);                       // the point of the polar
pen ppointl = rgb(0.72,0.04,0.38) + linewidth(0.3);     // radius, and its edge

//--------------------------------------------------------- circle helpers ---
pair ringpt(real z, real th) {
  return prj(R*cos(radians(th)), R*sin(radians(th)), z);
}

path ringarc(real z, real th0, real th1) {
  path p = ringpt(z, th0);
  for (int k = 1; k <= nseg; ++k)
    p = p -- ringpt(z, th0 + (th1-th0)*k/nseg);
  return p;
}

path disc(real z) { return ringarc(z, 0, 360) & cycle; }

// The two angles where the projected circle has a vertical tangent: there the
// silhouette of the cylinder is a straight vertical, and the part of the rim
// between them (the one with the smaller projected height) is the near half.
real thx  = degrees(atan2(V.x, U.x));
real thA  = thx + 180;              // near half: [thA, thB], seen from above
real thB  = thx + 360;

//=========================================== the plate and its mid-surface ===
fill(disc(h), pmid);                                     // the mid-surface

// the hidden half of the bottom rim, seen through the plate
draw(ringarc(0, thB, thA+360), phid);

// the lateral surface of the cylinder, over its visible (near) half only
path lat = ringarc(0, thA, thB) -- reverse(ringarc(t, thA, thB)) -- cycle;
fill(lat, pglass);

// the top face, translucent
fill(disc(t), pglass);

// the visible edges
draw(disc(t), pline + linewidth(0.6));                   // the top rim
draw(ringarc(0, thA, thB), pline + linewidth(0.5));      // near part of the
                                                        // bottom rim

//============================================================ the load sheet
// z = t + hq: the graph of the constant q-bar is a flat sheet of the same
// radius as the plate.  It is filled (translucent) but left without any rim,
// so that it reads as the surface of the load rather than as a second plate.

fill(disc(t+hq), psh);

// the border of the mid-surface, re-drawn so that the translucent body and
// the load sheet do not wash it out
draw(disc(h), pmidl);

//=============================================================== the arrows
// The head is drawn the way Arrow3 draws it: a solid cone on the last part of
// the path (apex on the plate, base circle at ahsize above it, base radius
// ahsize*tan(ahang)), built in 3-D and projected with the rest of the scene --
// a flat 2-D head would always turn its face to the reader.  The picture is a
// hand-made 2-D projection, so the cone is assembled here instead of calling
// Arrow3 itself (that needs a path3 in a 3-D picture).
real u2bp = 4.8cm/1bp;                       // model unit in PostScript points
real hs = ahsize/u2bp;                       // cone length  [model units]
real hr = hs*Tan(ahang);                     // base radius  [model units]

void forceArrow(triple tip, triple tail) {
  int n = 24;
  triple c = tip + hs*(0,0,1);                   // centre of the cone base

  path rim;                                      // the base circle
  for (int k = 0; k <= n; ++k) {
    pair b = p3(c + hr*(cos(2pi*k/n),sin(2pi*k/n),0));
    rim = k == 0 ? b : rim -- b;
  }

  // the silhouette of the cone: apex + the half of the rim that faces away
  // from it (the half whose projected height is above the base centre)
  real th0 = degrees(atan2(V.y,U.y));            // where the rim is highest
  path cone = p3(tip);
  for (int k = 0; k <= n; ++k)
    cone = cone -- p3(c + hr*(cos(radians(th0-90+180.0*k/n)),
                              sin(radians(th0-90+180.0*k/n)),0));
  cone = cone -- p3(tip) -- cycle;

  fill(cone, pload);                             // Arrow3's solid cone head
  draw(rim & cycle, rgb(0.55,0.03,0.03) + linewidth(0.25));
  draw(p3(tail) -- p3(c), pload + linewidth(0.9));      // the shaft
}

// the grid points of the load: one arrow at the centre and nring rings about
// it, so that the load is laid out in polar fashion and covers the whole plate
// with a constant number of arrows per unit area (the count of a ring grows
// with its radius, spacing them dload apart).
//
// The arrows of a ring are *not* put at equal steps of the polar angle: the
// view compresses y by |V| and x by |U| (a factor 2.1 apart at this elevation),
// and equal steps of theta would then crowd the arrows where the projected
// ellipse is steep.  They are put at equal steps of the arc length of the
// projected ellipse instead, so that neighbouring arrows are about equally far
// apart on paper along both x and y.
real[] ax, ay, ak;

pair ering(real r, real th) {                // a ring seen on paper
  return r*(cos(radians(th))*U + sin(radians(th))*V);
}

real[] arcangles(real r, int n) {            // equal arc length on that ellipse
  int ns = 720;
  real[] cum = {0};
  for (int k = 1; k <= ns; ++k)
    cum.push(cum[k-1] + abs(ering(r, 360.0*k/ns) - ering(r, 360.0*(k-1)/ns)));
  real[] th;
  int j = 0;
  for (int a = 0; a < n; ++a) {
    real target = cum[ns]*a/n;
    while (j < ns-1 && cum[j+1] < target) ++j;
    real f = (cum[j+1]-cum[j]) > 0 ? (target-cum[j])/(cum[j+1]-cum[j]) : 0;
    th.push(360.0*(j+f)/ns);
  }
  return th;
}

ax.push(0);  ay.push(0);  ak.push(prj(0,0,t).y);        // the arrow at the centre

for (int m = 1; m <= nring; ++m) {
  real rm = R*rcover*m/nring;                           // ring radii
  int  nm = max(3, round(2*pi*rm/dload));                // arrows on the ring
  real[] th = arcangles(rm, nm);
  for (int k = 0; k < nm; ++k) {
    real x = rm*cos(radians(th[k])), y = rm*sin(radians(th[k]));
    ax.push(x);  ay.push(y);  ak.push(prj(x,y,t).y);
  }
}

// far rows first, so that a near arrow covers a far one and not the reverse
for (int a = 1; a < ax.length; ++a) {
  int b = a;
  while (b > 0 && ak[b-1] < ak[b]) {
    real sx = ax[b-1]; ax[b-1] = ax[b]; ax[b] = sx;
    real sy = ay[b-1]; ay[b-1] = ay[b]; ay[b] = sy;
    real sk = ak[b-1]; ak[b-1] = ak[b]; ak[b] = sk;
    --b;
  }
}

for (int a = 0; a < ax.length; ++a)
  forceArrow((ax[a],ay[a],t), (ax[a],ay[a],t+hq));

//======================================================= the radius R ======
// the radius is dimensioned the way the square plate of sinusoidal_plate.asy
// dimensions its side L: the dimension line stands outside the plate, parallel
// to the y axis, and its two extension lines run out from the centre O and
// from the point (0,-R) of the rim; the dimension line is offset by d along
// the direction n, which puts it, and the label with it, in the free paper at
// the lower left of the figure.  The measured length is the distance between
// the two extension lines, that is R.
void raddim(triple n, real d, string s) {
  triple a  = (0,0,h);                        // the centre of the plate
  triple b  = (0,-R,h);                       // the rim, in the -y direction
  triple a2 = a + d*n, b2 = b + d*n;          // the two ends of the line
  triple u  = unit(b2 - a2);                  // along the line
  triple w  = unit(n);                        // in the plane, pointing outwards
  real   al = 0.055, aw = 0.020;              // arrow length and half width
  real   dlab = 0.012;                        // ... and the offset of its label

  draw(p3(a + 0.05*n) -- p3(a + (d+0.05)*n), pdim + linewidth(0.4));
  draw(p3(b + 0.05*n) -- p3(b + (d+0.05)*n), pdim + linewidth(0.4));

  draw(p3(a2 + al*u) -- p3(b2 - al*u), pdim + linewidth(0.5));
  fill(p3(a2) -- p3(a2 + al*u + aw*w) -- p3(a2 + al*u - aw*w) -- cycle, pdim);
  fill(p3(b2) -- p3(b2 - al*u + aw*w) -- p3(b2 - al*u - aw*w) -- cycle, pdim);

  // white backing, so that the label can sit on the dimension line
  label(currentpicture, Label(s, filltype=Fill(white)),
        p3((a2+b2)/2 + dlab*w), NoAlign, pdimt);
}

raddim((-1,0,0), 1.25, "$R$");                // line parallel to y, at the
                                              // lower left of the plate

//====================================================== coordinate triad ====
// on the centre of the mid-surface, marked O: x, y in the plane of the plate,
// and the polar radius r, also in the plane, into the first quadrant of x, y,
// with a dot on the point it measures to.
pair ao = p3((0,0,h));              // the origin, at the centre of the plate
pen pax = pline + linewidth(0.9);
draw(ao -- ao+lax*U, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
draw(ao -- ao+lax*V, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
real rp = 0.019;                            // radius of the dot on paper
pair ar = p3((lr*cos(radians(thr)), lr*sin(radians(thr)), h)) - ao;   // in the plane
pair au = unit(ar);                         // along the radius

// the arrow stops on the circle, so that its head only touches the dot
draw(ao -- ao + ar - rp*au, pax, arrow=Arrow(DefaultHead, size=6, angle=20));

// the point that r measures to: a dot in bright pink, edged so that it still
// reads on the pale load sheet
fill(circle(ao+ar, rp), ppoint);
draw(circle(ao+ar, rp), ppointl);
label("$x$", ao+lax*U, pax, align=NE);
label("$y$", ao+lax*V, pax, align=N);
label("$r$", ao+ar+(0.02,0.02), pax, align=E);
label("$O$", ao+(0.095,-0.062), NoAlign, pax);       // the origin of the triad,
// set to the right of it, where neither the axes nor the load arrows are

//=========================================================== the load label =
label("$\bar q$", prj(0,0,t+hq) + (0.10,0.34), ploadt, align=W);

shipout(bbox(1.5mm));                // uniform white margin around the drawing
