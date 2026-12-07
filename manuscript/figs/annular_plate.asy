//=============================================================================
//  Figure : simply supported annular plate, loaded along the inner edge
//
//      Omega   = { (x,y) | Ri^2 <= x^2+y^2 <= Ro^2 } ,  Ri = 1 , Ro = 2
//      Gamma_o = { x^2+y^2 = Ro^2 } ,  Gamma_i = { x^2+y^2 = Ri^2 }
//      w = 0 , M_n(w) = 0  on Gamma_o   (simple support)
//      M_n(w) = 0 , V(w) = Vbar on Gamma_i  (free edge, line load)
//
//      Omega_q = Omega cap { x >= 0 , y >= 0 }   (the quarter analysed)
//
//  Content
//    * the plate as a thin translucent ring, so that its mid-surface -- the
//      surface the Kirchhoff theory lives on -- stays visible inside it;
//    * the mid-surface itself, a light grey annulus, with the quarter Omega_q
//      that is actually discretized -- the first quadrant of x and y, the part
//      the evenness of the exact solution reduces the problem to -- filled in
//      orange and bounded by the two symmetry edges Gamma_s^x and Gamma_s^y,
//      so that it reads through the translucent body as the modelled domain;
//    * the line load as one arrow per point of Gamma_i, all of the same length,
//      running from the height z = t + hq down to the inner edge -- the
//      constant length is what makes the load look distributed, and the arrows
//      sit on the projected ellipse of Gamma_i at equal arc length, so that
//      neighbouring arrows are equally far apart on paper.  The head of these
//      arrows is the solid cone that Arrow3 puts at the end of a path3;
//    * the two edges of the plate: the simply supported edge Gamma_o carries
//      the heavy dark blue circle, thicker than the rest of the line work (no
//      hatch, as in circle_plate.asy -- the manuscript states the support in
//      words), while Gamma_i is free of bending moment and is therefore drawn
//      with the ordinary line work only, like any other edge of the ring;
//    * the two radii Ri and Ro, dimensioned outside the plate, both dimension
//      lines parallel to the y axis and nested in the free paper at the lower
//      left of the figure, the larger radius on the outside;
//    * the coordinate triad, sitting on the centre of the mid-surface -- the
//      centre of the hole -- with the polar radius r drawn in the plane of the
//      plate next to x and y.  lax sets the length of x, y and z, lr that of r,
//      thr its azimuth.
//
//  Projection
//    The same pure orthographic map (x,y,z) -> pair as in circle_plate.asy and
//    sinusoidal_plate.asy, so all figures of the manuscript share one view.
//
//  Compile :   asy -f pdf annular_plate.asy      -> annular_plate.pdf
//  Needs   :   asymptote, latex (STIX, as used by the manuscript)
//=============================================================================
settings.outformat = "pdf";
settings.prc      = false;
settings.render   = 0;              // nothing 3-D is handed to a renderer

real fs = 18;                      // global font size of every label [bp]

unitsize(2.4cm);                    // 1 model unit on paper: Ro = 2 gives the
                                    // same paper size as R = 1 in
                                    // circle_plate.asy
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
real Ri   = 1;                      // inner radius, the loaded edge
real Ro   = 2;                      // outer radius, the simple support
real t    = 0.12;                   // plate thickness
real h    = t/2;                    // height of the mid-surface
real hq   = 0.30;                   // height of the tails of the load arrows
int  nseg = 96;                     // samples per full circle
real dload = 0.34;                  // mean spacing of the arrows along Gamma_i,
                                    // in model units: this alone sets their
                                    // density
real lax  = 2.6;                    // length of the x, y, z axes of the triad
real lr   = 1.6;                    // length of the polar radius r: into the
                                    // outer half of the annulus
real thr  = 54;                     // its azimuth: into the first quadrant of
                                    // x and y, midway between the two arrows
                                    // of Gamma_i that straddle it, so that the
                                    // dot does not fall on the load
real ahsize = 6.0;                  // load arrowhead, as Arrow3(size=...)[bp]
real ahang  = 25;                   // ... and as Arrow3(angle=...) [deg]

//----------------------------------------------------------------- pens -----
pen pload  = rgb(0.78,0.06,0.06);                       // load arrows
pen ploadt = rgb(0.78,0.06,0.06) + fontsize(fs);        // its label
pen pline  = rgb(0.12,0.12,0.14);                       // line work
pen pglass = white + opacity(0.16);                     // plate faces
pen phid   = rgb(0.55,0.58,0.63) + linewidth(0.35) + dashed;
pen pmid   = rgb(0.90,0.91,0.92);                       // mid-surface, light grey
pen pqmid  = rgb(0.99,0.72,0.40) + opacity(0.50);      // the quarter Omega_q
pen pmidl  = rgb(0.08,0.20,0.48) + linewidth(1.8);      // border of Gamma_o
pen pdim   = rgb(0.35,0.35,0.38);                       // dimension lines
pen pdimt  = rgb(0.20,0.20,0.23) + fontsize(fs);
pen ppoint = rgb(1.00,0.24,0.60);                       // the point of the polar
pen ppointl = rgb(0.72,0.04,0.38) + linewidth(0.3);     // radius, and its edge

//------------------------------------------------------- annular helpers ----
pair ringpt(real r, real z, real th) {
  return prj(r*cos(radians(th)), r*sin(radians(th)), z);
}

path ringarc(real r, real z, real th0, real th1) {
  path p = ringpt(r, z, th0);
  for (int k = 1; k <= nseg; ++k)
    p = p -- ringpt(r, z, th0 + (th1-th0)*k/nseg);
  return p;
}

path disc(real r, real z) { return ringarc(r, z, 0, 360) & cycle; }

// the annulus traced as two disjoint circles: the outer one and the inner one
// traversed the other way round, so that the hole is a hole and not a face
path[] annulus(real z) { return disc(Ro, z) ^^ reverse(disc(Ri, z)); }

// the quarter of the annulus in the first quadrant of x and y: the outer arc
// from theta = 0 to 90, the symmetry edge Gamma_s^x, the inner arc back, and
// the symmetry edge Gamma_s^y along theta = 0
path quarter(real z) {
  path p = ringarc(Ro, z, 0, 90);
  p = p -- ringpt(Ri, z, 90);
  p = p -- reverse(ringarc(Ri, z, 0, 90));
  return p -- cycle;
}

// The two angles where the projected circle has a vertical tangent: there the
// silhouette of the cylinder is a straight vertical, and the part of the rim
// between them (the one with the smaller projected height) is the near half.
real thx  = degrees(atan2(V.x, U.x));
real thA  = thx + 180;              // near half: [thA, thB], seen from above
real thB  = thx + 360;

//=========================================== the plate and its mid-surface ===
fill(annulus(h), pmid);                                  // the mid-surface
fill(quarter(h), pqmid);                                 // the quarter
                                                         // analysed, orange                                  // the mid-surface

// the hidden half of the outer bottom rim, seen through the plate, and the
// hidden half of the inner bottom rim, seen through the material of the ring
draw(ringarc(Ro, 0, thB, thA+360), phid);
draw(ringarc(Ri, 0, thA, thB), phid);

// the outer lateral surface of the ring, over its visible (near) half only
path latout = ringarc(Ro, 0, thA, thB) -- reverse(ringarc(Ro, t, thA, thB))
              -- cycle;
fill(latout, pglass);

// the inner lateral surface -- the wall of the hole -- faces the centre, so the
// half that is turned towards the reader is the *far* one
path latin = ringarc(Ri, 0, thB, thA+360) -- reverse(ringarc(Ri, t, thB, thA+360))
             -- cycle;
fill(latin, pglass);

// the top face, translucent
fill(annulus(t), pglass);
// the visible edges
draw(disc(Ro, t), pline + linewidth(0.6));               // the outer top rim
draw(disc(Ri, t), pline + linewidth(0.6));               // the inner top rim
draw(ringarc(Ro, 0, thA, thB), pline + linewidth(0.5));  // near part of the
                                                         // outer bottom rim
draw(ringarc(Ri, 0, thB, thA+360), pline + linewidth(0.5));  // far part of the
                                                         // inner bottom rim,
                                                         // seen through the
                                                         // hole

// the border of the mid-surface on Gamma_o, re-drawn so that the translucent
// body does not wash it out: this is the simply supported edge, and the only
// edge of the plate drawn heavy.  Gamma_i is free of bending moment and keeps
// the ordinary line work of the rims above.
draw(disc(Ro, h), pmidl);

// the two symmetry edges Gamma_s^x and Gamma_s^y, the straight sides of the
// quarter analysed: they lie along the positive y and x axes, which the triad
// draws as well, and they cut the orange part off the grey rest of the
// mid-surface, so they are drawn after the fills like the border above
path symx = ringpt(Ri, h, 0) -- ringpt(Ro, h, 0);
path symy = ringpt(Ri, h, 90) -- ringpt(Ro, h, 90);
draw(symx, pline + linewidth(0.7));
draw(symy, pline + linewidth(0.7));

//=============================================================== the arrows
// The head is drawn the way Arrow3 draws it: a solid cone on the last part of
// the path (apex on the plate, base circle at ahsize above it, base radius
// ahsize*tan(ahang)), built in 3-D and projected with the rest of the scene --
// a flat 2-D head would always turn its face to the reader.  The picture is a
// hand-made 2-D projection, so the cone is assembled here instead of calling
// Arrow3 itself (that needs a path3 in a 3-D picture).
real u2bp = 2.4cm/1bp;                       // model unit in PostScript points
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

// the points of the load: the line load acts on Gamma_i only, so the arrows
// stand on the inner edge alone -- one per point of the projected ellipse,
// spaced at equal arc length so that the view compresses the near and the far
// side of the ring equally and no two arrows crowd together on paper.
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

int nload = max(6, round(2*pi*Ri/dload));    // arrows along Gamma_i

real[] ax, ay, ak;
real[] thl = arcangles(Ri, nload);
for (int k = 0; k < nload; ++k) {
  real x = Ri*cos(radians(thl[k])), y = Ri*sin(radians(thl[k]));
  ax.push(x);  ay.push(y);  ak.push(prj(x,y,t).y);
}

// far arrows first, so that a near arrow covers a far one and not the reverse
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

//=================================================== the radii Ri and Ro ===
// Both radii are dimensioned the way the radius of circle_plate.asy is: the
// dimension line stands outside the plate, parallel to the y axis, and its
// extension lines run out from the centre O and from the point (0,-r0) of the
// rim; the line is offset by d along the direction n, which puts it, and the
// label with it, in the free paper at the lower left of the figure.  The
// measured length is the distance between the two extension lines, that is r0.
// The two lines are nested -- the inner radius closer to the plate -- so that
// the shared extension line through O carries both of them.
void raddim(real r0, triple n, real d, string s) {
  triple a  = (0,0,h);                        // the centre of the plate
  triple b  = (0,-r0,h);                      // the rim, in the -y direction
  triple a2 = a + d*n, b2 = b + d*n;          // the two ends of the line
  triple u  = unit(b2 - a2);                  // along the line
  triple w  = unit(n);                        // in the plane, pointing outwards
  real   al = 0.11, aw = 0.040;               // arrow length and half width
  real   dlab = 0.024;                        // ... and the offset of its label

  draw(p3(a + 0.10*n) -- p3(a + (d+0.10)*n), pdim + linewidth(0.4));
  draw(p3(b + 0.10*n) -- p3(b + (d+0.10)*n), pdim + linewidth(0.4));

  draw(p3(a2 + al*u) -- p3(b2 - al*u), pdim + linewidth(0.5));
  fill(p3(a2) -- p3(a2 + al*u + aw*w) -- p3(a2 + al*u - aw*w) -- cycle, pdim);
  fill(p3(b2) -- p3(b2 - al*u + aw*w) -- p3(b2 - al*u - aw*w) -- cycle, pdim);

  // white backing, so that the label can sit on the dimension line
  label(currentpicture, Label(s, filltype=Fill(white)),
        p3((a2+b2)/2 + dlab*w), NoAlign, pdimt);
}

raddim(Ri, (-1,0,0), 2.45, "$R_i$");           // the inner radius, the nearer
                                               // of the two lines
raddim(Ro, (-1,0,0), 3.55, "$R_o$");           // the outer radius

//====================================================== coordinate triad ====
// on the centre of the mid-surface, marked O: x, y in the plane of the plate,
// and the polar radius r, also in the plane, into the first quadrant of x, y,
// with a dot on the point it measures to.  The centre lies in the hole, so the
// triad stands on the empty plane the mid-surface is continued into, and the
// axes run through the hole and out over the ring.
pair ao = p3((0,0,h));              // the origin, at the centre of the plate
pen pax = pline + linewidth(0.9);
draw(ao -- ao+lax*U, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
draw(ao -- ao+lax*V, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
real rp = 0.038;                            // radius of the dot on paper
pair ar = p3((lr*cos(radians(thr)), lr*sin(radians(thr)), h)) - ao;   // in the plane
pair au = unit(ar);                         // along the radius

// the arrow stops on the circle, so that its head only touches the dot
draw(ao -- ao + ar - rp*au, pax, arrow=Arrow(DefaultHead, size=6, angle=20));

// the point that r measures to: a dot in bright pink, edged so that it still
// reads on the pale top face
fill(circle(ao+ar, rp), ppoint);
draw(circle(ao+ar, rp), ppointl);
label("$x$", ao+lax*U, pax, align=NE);
label("$y$", ao+lax*V, pax, align=N);
label("$r$", ao+ar+(0.08,-0.10), pax, align=E);
label("$O$", ao+(0.12,-0.1), NoAlign, pax);         // the origin of the triad,
// set to the right of it, where neither the axes nor the load arrows are

//=========================================================== the load label =
// the load label sits at the leftmost arrow of Gamma_i -- the point of the
// projected ellipse where the paper x reaches its minimum, theta = 140 deg at
// this view -- and is written to its left, clear of the ring
label("$\bar V$", prj(Ri*cos(radians(140)), Ri*sin(radians(140)), t+hq) + (-0.30,-0.06),
      ploadt, align=E);

shipout(bbox(1.5mm));                // uniform white margin around the drawing
