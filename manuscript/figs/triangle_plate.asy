//=============================================================================
//  Figure : simply supported equilateral triangular plate under a uniform
//           transverse load
//
//      a = 1 (model),  inradius a/3 ,  circumradius 2a/3 ,  altitude a
//      corners  (2a/3, 0) , (-a/3, a/sqrt3) , (-a/3, -a/sqrt3)
//      Gamma_1 : 3x + a = 0
//      Gamma_2 : 3x - 3 sqrt3 y - 2a = 0
//      Gamma_3 : 3x + 3 sqrt3 y - 2a = 0
//      w = 0 , M_n(w) = 0 on Gamma_1, Gamma_2 and Gamma_3
//      q = qbar = const
//
//  Content
//    * the plate as a thin translucent slab, so that its mid-surface -- the
//      surface the Kirchhoff theory lives on -- stays visible inside it.  Of
//      the three lateral faces only those of Gamma_1 and Gamma_2 turn towards
//      the reader; the one of Gamma_3 faces away, so its bottom rim is the
//      only hidden edge of the plate and is drawn dashed;
//    * the mid-surface itself, a light grey triangle with a dark blue border,
//      so that it reads through the translucent slab;
//    * the simple support of all three edges, marked the way
//      sinusoidal_plate.asy marks it: a dashed line running inside the
//      mid-surface, parallel to the edges, that is, the mid-surface triangle
//      scaled about the centroid -- which is also the origin of the x and y
//      axes of the manuscript -- by (1 - 3 dsup/a);
//    * the uniform load as its surface z = t + hq -- the graph of the constant
//      q-bar, a flat translucent sheet of the shape of the plate, left without
//      any rim -- together with one arrow per point of a barycentric lattice of
//      the triangle, all of the same length and running from that sheet down to
//      the plate: the constant length is what makes the load look uniform.  The
//      head of these arrows is the solid cone that Arrow3 puts at the end of a
//      path3.  The lattice is cut one ring inside each edge, so that no arrow
//      stands on the border, and a small disk about the origin is left free for
//      the coordinate triad;
//    * the side 2a/sqrt3 of Gamma_1, dimensioned outside the plate: the
//      dimension line is parallel to that edge and close to it, its extension
//      lines leave the two corners vB and vC outward in the -x direction, and
//      the label sits on the line, which the white backing of the label breaks
//      for what is a tall fraction;
//    * the circumradius 2a/3, that is the distance from the origin O of the
//      coordinates to the far corner A, dimensioned the same way on the other
//      side of the plate: A lies on the x axis, so this line is parallel to x,
//      and the offset along -y carries it out of the triangle.  The altitude of
//      the triangle, which is the parameter a of the manuscript, is left to the
//      text;
//    * the coordinate triad lying in the plane of the mid-surface, at the
//      origin of the coordinates -- the centroid of the triangle, which is the
//      point x = y = 0 of both the mesh and the exact solution -- drawing x and
//      y only: the plate and its load are two-dimensional, so a z axis would
//      carry no information.
//
//  Projection
//    The same pure orthographic map (x,y,z) -> pair as in circle_plate.asy,
//    annular_plate.asy and sinusoidal_plate.asy, at the same azimuth az = 230,
//    so the axes read the same way in all four figures.  The azimuth alone is
//    not enough here: the triangle is 2a/sqrt3 wide but only a tall, and the
//    elevation el = 24 contracts y by sin(24) = 0.41, which would squash it
//    into a sliver.  el is therefore raised to 34, where y is contracted by
//    0.56 and the plate still reads as an equilateral triangle.
//
//  Compile :   asy -f pdf triangle_plate.asy      -> triangle_plate.pdf
//  Needs   :   asymptote, latex (STIX, as used by the manuscript)
//=============================================================================
settings.outformat = "pdf";
settings.prc      = false;
settings.render   = 0;              // nothing 3-D is handed to a renderer

real fs = 18;                      // global font size of every label [bp]

unitsize(8cm);                      // 1 model unit on paper: the plate is then
                                    // as wide as in the other three figures
defaultpen(fontsize(fs));
texpreamble("\usepackage[notext]{stix}");   // LaTeX math, class font

//----------------------------------------------------------- projection -----
real el = 34;                       // elevation of the view [deg]: higher
                                    // than the 24 of the three plates that
                                    // are round or square, because this
                                    // triangle is wide and flat, and at 24
                                    // it would collapse into a sliver
real az = 230;                      // azimuth   of the view [deg]
pair U = (-sin(radians(az)), -sin(radians(el))*cos(radians(az)));   // x axis
pair V = ( cos(radians(az)), -sin(radians(el))*sin(radians(az)));   // y axis
pair W = (0, cos(radians(el)));                                     // z axis
pair prj(real x, real y, real z=0) { return x*U + y*V + z*W; }
pair p3(triple v) { return prj(v.x, v.y, v.z); }

//------------------------------------------------------------- geometry -----
real a    = 1;                      // the parameter a of the manuscript
real t    = 0.06;                   // plate thickness
real h    = t/2;                    // height of the mid-surface
real hq   = 0.12;                   // height of the tails of the load arrows
int  ntri = 8;                      // divisions per side of the barycentric
                                    // lattice of the load arrows: this alone
                                    // sets their density
real dL   = 0.16;                   // dimension lines: distance from the edge
                                    // of the mid-surface, measured in its plane
real dR   = 0.45;                   // ... the same for the circumradius, which
                                    // has to clear Gamma_2, i.e. to exceed
                                    // 2a/(3 sqrt3) = 0.385 below the x axis
real dlab = 0.0;                    // ... and the offset of their label: 0
                                    // puts it on the line, which the white
                                    // backing then breaks for the tall
                                    // fractions, instead of pushing the whole
                                    // dimension further out of the plate
real dsup = 0.030;                  // dashed support line: inset from the edges
real rclear = 0.13;                 // radius of the disk about the origin that
                                    // the load arrows leave free, so that the
                                    // triad and the mark of O stay readable
real lax  = 0.78;                   // length of the x axis of the triad: just
                                    // past the corner vA on +x, so that the
                                    // axis leaves the plate through the apex
real lay  = 0.55;                   // length of its y axis: y leaves the plate
                                    // through Gamma_2 and Gamma_3 already at
                                    // a/sqrt3, so it is drawn shorter
real ahsize = 6.0;                  // load arrowhead, as Arrow3(size=...)[bp]
real ahang  = 25;                   // ... and as Arrow3(angle=...) [deg]

real h3 = sqrt(3);
real rin = a/3;                     // inradius, i.e. the distance from the
                                    // centroid -- the origin of x and y -- to
                                    // each of the three edges

// the three corners of the triangle
triple vA = ( 2a/3,     0, 0);      // right corner,  opposite to Gamma_1
triple vB = (-a/3,  a/h3, 0);       // upper left,   on Gamma_1 and Gamma_3
triple vC = (-a/3, -a/h3, 0);       // lower left,   on Gamma_1 and Gamma_2

//----------------------------------------------------------------- pens -----
pen pload  = rgb(0.78,0.06,0.06);                       // load arrows
pen ploadt = rgb(0.78,0.06,0.06) + fontsize(fs);        // its label
pen pline  = rgb(0.12,0.12,0.14);                       // line work
pen pglass = white + opacity(0.16);                     // plate faces
pen phid   = rgb(0.55,0.58,0.63) + linewidth(0.35) + dashed;
pen pmid   = rgb(0.90,0.91,0.92);                       // mid-surface, light grey
pen pmidl  = rgb(0.08,0.20,0.48) + linewidth(1.1);      // its border, dark blue
pen psh    = rgb(0.97,0.80,0.78) + opacity(0.40);       // the load sheet
pen pdim   = rgb(0.35,0.35,0.38);                       // dimension lines
pen pdimt  = rgb(0.20,0.20,0.23) + fontsize(fs);
pen psup   = rgb(0.10,0.24,0.55) + linewidth(0.7) + dashed;   // supports

//------------------------------------------------------- triangle helpers ---
// the triangle of the plate, traced at the height z
path tri(real z) {
  return prj(vA.x, vA.y, z) -- prj(vB.x, vB.y, z) --
         prj(vC.x, vC.y, z) -- cycle;
}

// the same triangle scaled about the centroid (0,0), which is an inset by the
// distance d from each edge because the centroid is at the inradius
path trin(real z, real d) {
  real s = 1 - d/rin;
  return prj(s*vA.x, s*vA.y, z) -- prj(s*vB.x, s*vB.y, z) --
         prj(s*vC.x, s*vC.y, z) -- cycle;
}

//================================================= the plate and its mid-surface
fill(tri(h), pmid);                                      // the mid-surface

// the hidden edge: the bottom rim of Gamma_3, seen through the slab
draw(prj(vA.x, vA.y, 0) -- prj(vB.x, vB.y, 0), phid);

// the two lateral faces turned towards the reader, translucent
fill(prj(vB.x,vB.y,0) -- prj(vC.x,vC.y,0) --
     prj(vC.x,vC.y,t) -- prj(vB.x,vB.y,t) -- cycle, pglass);   // on Gamma_1
fill(prj(vA.x,vA.y,0) -- prj(vC.x,vC.y,0) --
     prj(vC.x,vC.y,t) -- prj(vA.x,vA.y,t) -- cycle, pglass);   // on Gamma_2

// the top face, translucent
fill(tri(t), pglass);

//============================================================ dimensions =====
// The dimensions are drawn here, before the edge line work of the plate: the
// white backing that lets a label sit on its dimension line is a rectangle of
// paper, and drawn last it would cut into an edge wherever it happens to reach
// one.  Drawn first, every edge is laid over it and stays unbroken.
// the dimension line lies in the plane of the mid-surface
void dim(triple a0, triple b0, triple n, real d, string s) {
  triple a2 = a0 + d*n, b2 = b0 + d*n;    // the two ends of the dimension line
  triple u  = unit(b2 - a2);              // along the line
  triple w  = unit(n);                    // in the plane, pointing outwards
  real al = 0.030, aw = 0.0115;           // arrow length and half width

  draw(p3(a0 + 0.04*n) -- p3(a0 + (d+0.03)*n), pdim + linewidth(0.4));
  draw(p3(b0 + 0.04*n) -- p3(b0 + (d+0.03)*n), pdim + linewidth(0.4));

  draw(p3(a2 + al*u) -- p3(b2 - al*u), pdim + linewidth(0.5));
  fill(p3(a2) -- p3(a2 + al*u + aw*w) -- p3(a2 + al*u - aw*w) -- cycle, pdim);
  fill(p3(b2) -- p3(b2 - al*u + aw*w) -- p3(b2 - al*u - aw*w) -- cycle, pdim);

  // white backing, so that the label can sit on the dimension line
  label(currentpicture, Label(s, filltype=Fill(white)),
        p3((a2+b2)/2 + dlab*w), NoAlign, pdimt);
}

// the side of Gamma_1, pushed out of the plate in the -x direction: the two
// extension lines leave the corners vB and vC outward, so they cross nothing
dim((vB.x,vB.y,h), (vC.x,vC.y,h), (-1,0,0), dL, "$\frac{2}{\sqrt{3}} a$");

// the circumradius, from the origin O to the far corner vA: vA lies on the x
// axis, so the line is parallel to x by construction, and dR carries it out of
// the triangle past Gamma_2.  On the circle and the annulus the same distance
// was measured from O with the radius dimension of circle_plate.asy; here the
// origin is interior, so its extension line crosses the plate, as the one of
// the radius does in that figure.
dim((0,0,h), (vA.x,vA.y,h), (0,-1,0), dR, "$\frac{2}{3} a$");

// the visible edges: the two near bottom rims, the three verticals at the
// corners -- of which none is hidden, since no two hidden faces are adjacent --
// and the whole top rim
draw(prj(vB.x,vB.y,0) -- prj(vC.x,vC.y,0) -- prj(vA.x,vA.y,0),
     pline + linewidth(0.5));
draw(prj(vA.x,vA.y,0) -- prj(vA.x,vA.y,t), pline + linewidth(0.5));
draw(prj(vB.x,vB.y,0) -- prj(vB.x,vB.y,t), pline + linewidth(0.5));
draw(prj(vC.x,vC.y,0) -- prj(vC.x,vC.y,t), pline + linewidth(0.5));
draw(tri(t), pline + linewidth(0.6));

//============================================================ the load sheet
// z = t + hq: the graph of the constant q-bar is a flat sheet of the shape of
// the plate.  It is filled (translucent) but left without any rim, so that it
// reads as the surface of the load rather than as a second plate.
fill(tri(t+hq), psh);

// the border of the mid-surface, re-drawn so that the translucent slab does
// not wash it out
draw(tri(h), pmidl);

// all three edges are simply supported: this is marked by a dashed triangle
// running inside the mid-surface, parallel to the edges
draw(trin(h, dsup), psup);

//=============================================================== the arrows
// The head is drawn the way Arrow3 draws it: a solid cone on the last part of
// the path (apex on the plate, base circle at ahsize above it, base radius
// ahsize*tan(ahang)), built in 3-D and projected with the rest of the scene --
// a flat 2-D head would always turn its face to the reader.  The picture is a
// hand-made 2-D projection, so the cone is assembled here instead of calling
// Arrow3 itself (that needs a path3 in a 3-D picture).
real u2bp = 8cm/1bp;                         // model unit in PostScript points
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

// the points of the load: the barycentric lattice of the triangle, cut one
// ring inside each edge so that no arrow stands on the border, and with the
// disk of radius rclear about the origin left free for the triad.  A point is
// (i vA + j vB + k vC)/ntri with i + j + k = ntri and i, j, k >= 1.
real[] ax, ay, ak;
for (int i = 1; i < ntri; ++i)
  for (int j = 1; i + j < ntri; ++j) {
    int k = ntri - i - j;
    real x = (i*vA.x + j*vB.x + k*vC.x)/ntri;
    real y = (i*vA.y + j*vB.y + k*vC.y)/ntri;
    if (hypot(x, y) > rclear) {
      ax.push(x);  ay.push(y);  ak.push(prj(x,y,t).y);
    }
  }

// far arrows first, so that a near arrow covers a far one and not the reverse
for (int e = 1; e < ax.length; ++e) {
  int b = e;
  while (b > 0 && ak[b-1] < ak[b]) {
    real sx = ax[b-1]; ax[b-1] = ax[b]; ax[b] = sx;
    real sy = ay[b-1]; ay[b-1] = ay[b]; ay[b] = sy;
    real sk = ak[b-1]; ak[b-1] = ak[b]; ak[b] = sk;
    --b;
  }
}

for (int e = 0; e < ax.length; ++e)
  forceArrow((ax[e],ay[e],t), (ax[e],ay[e],t+hq));

//====================================================== coordinate triad ====
// at the origin of the coordinates -- the centroid of the triangle, the point
// x = y = 0 of Eqs. (triangle_edges) and of the mesh -- lying in the plane of
// the mid-surface, with x and y only: no z axis, since nothing of the plate or
// its load depends on z
pair ao = p3((0,0,h));
pen pax = pline + linewidth(0.9);
draw(ao -- ao+lax*U, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
draw(ao -- ao+lay*V, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
label("$x$", ao+lax*U, pax, align=NE);
label("$y$", ao+lay*V, pax, align=N);
// set just above the origin, in the wedge between the two axes, where the load
// arrows leave some paper free
label("$O$", ao+(-0.02,0.085), NoAlign, pax);

//=========================================================== the load label =
// next to the sheet, above the far edge of the plate
label("$\bar q$", prj(-0.02,0.30,t+hq) + (0.06,0.10), ploadt, align=W);

shipout(bbox(1.5mm));                // uniform white margin around the drawing
