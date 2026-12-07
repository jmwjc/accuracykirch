//=============================================================================
//  Figure : simply supported square plate under a sinusoidal transverse load
//
//      Omega = (0,1)^2 ,  q(x,y) = sin(pi x) sin(pi y)
//      w(x,y) = 4 pi^-4 sin(pi x) sin(pi y)
//
//  Content
//    * the plate as a thin translucent slab, so that its mid-surface -- the
//      surface the Kirchhoff theory lives on -- stays visible inside it;
//    * the mid-surface itself, a light grey plane with a heavy dark blue
//      border, so that it reads through the translucent slab;
//    * the transverse load as its surface z = t + hq*q(x,y) -- the graph of
//      q-bar over the plate, shaded (Lambert) and left without any mesh line --
//      together with one arrow per cell, running from that surface down to the
//      plate, so that the arrow length follows q at its foot (the tails stand
//      hg above the surface, so that they are not swallowed by it).  The head
//      of these arrows is the solid cone that Arrow3 puts at the end of a
//      path3;
//    * the plate side L on both near edges; line and arrowheads of the
//      dimension are built inside the plane of the mid-surface;
//    * the coordinate triad, parked in the free upper-left corner so that it
//      does not enlarge the frame.
//
//  Projection
//    A pure orthographic map (x,y,z) -> pair, so the whole figure is 2-D line
//    work and stays a clean vector PDF.  The azimuth is not 225 deg: at that
//    symmetric view two load arrows of the square grid project onto the same
//    vertical, which makes the load field unreadable.
//
//  Compile :   asy -f pdf sinusoidal_plate.asy        -> sinusoidal_plate.pdf
//  Needs   :   asymptote, latex (STIX, as used by the manuscript)
//=============================================================================
settings.outformat = "pdf";
settings.prc      = false;
settings.render   = 0;              // nothing 3-D is handed to a renderer

real fs = 18;                      // global font size of every label [bp]

unitsize(9.6cm);                    // 1 model unit (L = 1) on paper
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
real t    = 0.05;                   // plate thickness
real h    = t/2;                    // height of the mid-surface
real hq   = 0.35;                   // peak height of the load surface
real hg   = 0.0;                   // how far the arrow tails stand above it
int  nq   = 6;                      // load arrows per side of the plate
real dL   = 0.18;                   // dimension lines: distance from the edge
                                    // of the mid-surface, measured in its plane
real dlab = 0.01;                   // ... and the offset of their label
real dsup = 0.02;                   // dashed support line: inset from the edges
real lax  = 0.21;                   // length of the coordinate triad
real ahsize = 6.0;                  // load arrowhead, as Arrow3(size=...)[bp]
real ahang  = 25;                   // ... and as Arrow3(angle=...) [deg]

real q(real x, real y) { return sin(pi*x)*sin(pi*y); }

//----------------------------------------------------------------- pens -----
pen pload  = rgb(0.78,0.06,0.06);                       // load arrows
pen ploadf = rgb(0.87,0.24,0.20);                       // base of the cone head
pen pline  = rgb(0.12,0.12,0.14);                       // line work
pen pglass = white + opacity(0.16);                     // plate faces
pen phid   = rgb(0.55,0.58,0.63) + linewidth(0.35) + dashed;
pen pmid   = rgb(0.90,0.91,0.92);                       // mid-surface, light grey
pen pmidl  = rgb(0.08,0.20,0.48) + linewidth(1.1);      // its border, dark blue
pen pdim   = rgb(0.35,0.35,0.38);                       // dimension lines
pen pdimt  = rgb(0.20,0.20,0.23) + fontsize(fs);
pen psup   = rgb(0.10,0.24,0.55) + linewidth(0.7) + dashed;   // supports

//================================================= the plate and its mid-surface
path mids = prj(0,0,h) -- prj(1,0,h) -- prj(1,1,h) -- prj(0,1,h) -- cycle;

fill(mids, pmid);                                        // the mid-surface

// hidden edges of the slab, seen through it
draw(prj(1,0,0) -- prj(1,1,0) -- prj(0,1,0), phid);
draw(prj(1,1,0) -- prj(1,1,t), phid);

// the three visible faces, translucent
fill(prj(0,0,0)--prj(1,0,0)--prj(1,0,t)--prj(0,0,t)--cycle, pglass);   // y = 0
fill(prj(0,0,0)--prj(0,1,0)--prj(0,1,t)--prj(0,0,t)--cycle, pglass);   // x = 0
fill(prj(0,0,t)--prj(1,0,t)--prj(1,1,t)--prj(0,1,t)--cycle, pglass);   // z = t

// the visible edges
draw(prj(0,0,0)--prj(1,0,0)--prj(1,0,t), pline + linewidth(0.5));
draw(prj(0,0,0)--prj(0,1,0)--prj(0,1,t), pline + linewidth(0.5));
draw(prj(0,0,0)--prj(0,0,t),            pline + linewidth(0.5));
draw(prj(0,0,t)--prj(1,0,t)--prj(1,1,t)--prj(0,1,t)--cycle, pline + linewidth(0.6));
// the border of the mid-surface, re-drawn so that the translucent slab does
// not wash it out
draw(mids, pmidl);

// all four edges are simply supported: this is marked by a dashed line running
// inside the mid-surface, parallel to its edges
draw(prj(dsup,dsup,h) -- prj(1-dsup,dsup,h) -- prj(1-dsup,1-dsup,h) --
     prj(dsup,1-dsup,h) -- cycle, psup);

//============================================================ the load surface
// z = t + hq*q(x,y): the height field over the plate, filled cell by cell with
// Lambert shading (one single opacity, which keeps the fill free of seams) and
// left without any mesh line, so that it reads as a smooth surface.
int ns = 40;
triple light = unit((-0.35,-0.45,0.82));  // light from above, viewer's left
for (int i = 0; i < ns; ++i)
  for (int j = 0; j < ns; ++j) {
    real x0 = i/ns, x1 = (i+1)/ns, y0 = j/ns, y1 = (j+1)/ns;
    real xm = (i+0.5)/ns, ym = (j+0.5)/ns;
    triple nrm = unit((-hq*pi*cos(pi*xm)*sin(pi*ym),
                       -hq*pi*sin(pi*xm)*cos(pi*ym), 1));
    real sh = max(0.0, dot(nrm, light));       // Lambert term
    fill(prj(x0,y0,t+hq*q(x0,y0)) -- prj(x1,y0,t+hq*q(x1,y0)) --
         prj(x1,y1,t+hq*q(x1,y1)) -- prj(x0,y1,t+hq*q(x0,y1)) -- cycle,
         rgb(0.99-0.06*(1-sh), 0.86-0.30*(1-sh), 0.84-0.32*(1-sh))
         + opacity(0.38));
  }

// The head is drawn the way Arrow3 draws it: a solid cone on the last part of
// the path (apex on the plate, base circle at ahsize above it, base radius
// ahsize*tan(ahang)), built in 3-D and projected with the rest of the scene --
// a flat 2-D head would always turn its face to the reader.  The picture is a
// hand-made 2-D projection, so the cone is assembled here instead of calling
// Arrow3 itself (that needs a path3 in a 3-D picture).
real u2bp = 9.6cm/1bp;                       // model unit in PostScript points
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

// one arrow per cell, from the load surface down to the plate, far row first
for (int s = 2*(nq-1); s >= 0; --s)
  for (int i = 0; i < nq; ++i)
    for (int j = 0; j < nq; ++j)
      if (i + j == s) {
        real x = (i+0.5)/nq, y = (j+0.5)/nq;
        forceArrow((x,y,t), (x,y,t+hq*q(x,y)+hg));
      }


//============================================================ dimensions =====
// both dimension lines lie in the plane of the mid-surface
void dim(triple a, triple b, triple n, real d, string s) {
  triple a2 = a + d*n, b2 = b + d*n;      // the two ends of the dimension line
  triple u  = unit(b2 - a2);              // along the line
  triple w  = unit(n);                    // in the plane, pointing outwards
  real al = 0.030, aw = 0.0115;           // arrow length and half width

  draw(p3(a + 0.04*n) -- p3(a + (d+0.03)*n), pdim + linewidth(0.4));
  draw(p3(b + 0.04*n) -- p3(b + (d+0.03)*n), pdim + linewidth(0.4));

  draw(p3(a2 + al*u) -- p3(b2 - al*u), pdim + linewidth(0.5));
  fill(p3(a2) -- p3(a2 + al*u + aw*w) -- p3(a2 + al*u - aw*w) -- cycle, pdim);
  fill(p3(b2) -- p3(b2 - al*u + aw*w) -- p3(b2 - al*u - aw*w) -- cycle, pdim);

  // white backing, so that the label can sit on the dimension line
  label(currentpicture, Label(s, filltype=Fill(white)),
        p3((a2+b2)/2 + dlab*w), NoAlign, pdimt);
}

dim((0,0,h), (1,0,h), (0,-1,0), dL, "$L$");   // edge y = 0
dim((0,0,h), (0,1,h), (-1,0,0), dL, "$L$");   // edge x = 0

//====================================================== coordinate triad ====
pair ao = (-0.55,0.46);
pen pax = pline + linewidth(0.9);
draw(ao -- ao+lax*U, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
draw(ao -- ao+lax*V, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
draw(ao -- ao+lax*W, pax, arrow=Arrow(DefaultHead, size=6, angle=20));
label("$x$", ao+lax*U, pax, align=NE);
label("$y$", ao+lax*V, pax, align=SW);
label("$z$", ao+lax*W, pax, align=W);

shipout(bbox(1.5mm));                // uniform white margin around the drawing
