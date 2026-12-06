# ---------------------------------------------------------------------------
# annular_rkgsi.jl
#
# Mixed Hellinger--Reissner RKGSI convergence test for the simply supported
# annular plate described in manuscript/sections/annular.tex.
#
# The computation uses one quarter of the annulus, with symmetry conditions on
# the two straight edges.  The mesh is structured in the polar directions:
# nr divisions along the radius (the refinement parameter `ndiv`) and nθ along
# the quarter angle, every transfinite cell being split into two triangles.
# The radial lines are graded with the geometric progression ratio
# g = (R_o/R_i)^(1/nr), so the radial spacing Δr = r (g-1) is small near the
# inner circle and grows outwards, and nθ is chosen so that the angular
# spacing r Δθ equals it, nθ = (π/2)/ln g ≈ 2.27 nr.  The mesh spacing is
# therefore (approximately) isotropic, and the RK support radius follows it
# node by node.
#
# Exact solution in annular.tex (r = √(x² + y²), β = ln(Rᵢ/Rₒ)):
#
#     w = V̄ Rₒ² Rᵢ/(4D̄) { (1 - r²/Rₒ²)(A) + (r²/Rₒ²)ln(r/Rₒ) + B β ln(r/Rₒ) }
#     A = (3 + ν)/(2(1 + ν)) - Rᵢ²/(Rₒ² - Rᵢ²) β
#     B = 2Rᵢ²/(Rₒ² - Rᵢ²) (1 + ν)/(1 - ν)
#
# Boundary conditions of the quarter model (see annular.tex):
#
#     Γᵒ  (outer arc)   : w = 0,   Mₙ = 0            (simply supported)
#     Γⁱ  (inner arc)   : Mₙ = 0,  V = V̄             (free, line load V̄)
#     Γˢˣ (x = 0)       : θₙ = 0,  V = 0            (symmetry)
#     Γˢʸ (y = 0)       : θₙ = 0,  V = 0            (symmetry)
#     c   (four corners): P = 0                     (no corner force)
#
# The natural boundary conditions of the mixed (HR) formulation are added with
# the values of the exact solution, see Eqs. (hr_variation_M) and
# (hr_variation_w) of the manuscript:
#
#     -∫Γ_M θ(δw) M̄ dΓ   with M̄ = Mₙ(w)   on both Γᵒ and Γⁱ
#     +∫Γ_V δw V̄ dΓ      with V̄ = V(w)    on Γⁱ
#
# Γᵒ belongs to Γ_w (w = 0 essential) and to Γ_M; Γⁱ belongs to Γ_V and Γ_M.
# For this problem M̄ = Mₙ(w) ≡ 0 on both circles, and on Γⁱ V(w) = V̄ Rᵢ/r = V̄,
# which is exactly the line load.  The natural conditions V = 0 on the symmetry
# edges, a free w there, and P = 0 at the corners need no operator.
#
# The manuscript leaves D̄ and V̄ open.  The values below fix
# V̄ Rₒ² Rᵢ/(4D̄) = 1, so that the inner edge deflects by w(Rᵢ) = 1.5468.  The
# problem is linear in V̄/D̄, hence the convergence rates do not depend on them.
#
# Run from the project root:
#
#     julia program/annular_rkgsi.jl [p] [q] [ndiv]
#     julia program/annular_rkgsi.jl sweep [p] [tag]
#     julia program/annular_rkgsi.jl mesh
#
# The CSV results always go to program/results/ and follow the naming rule of
# circle_rkgsi.jl, `annular_rkgsi_<yyyymmdd_HHMMSS>[_<tag>]`:
#
#     annular_rkgsi_<stamp>[_<tag>].csv          raw errors
#     annular_rkgsi_<stamp>[_<tag>]_rates.csv    convergence rates
#     annular_rkgsi_<stamp>[_<tag>]_config.csv   run configuration
#
# `tag` is an optional label appended to the stamp; it never changes the
# directory or the prefix.
# ---------------------------------------------------------------------------

ENV["KMP_DUPLICATE_LIB_OK"] = "TRUE"

using ApproxOperator
import ApproxOperator: get𝑛𝑝
import ApproxOperator.GmshImport:
    getPhysicalGroups, get𝑿ᵢ, getElements,
    getPiecewiseElements, getPiecewiseBoundaryElements
import ApproxOperator.KirchhoffPlate:
    ∫MC⁻¹MdΩ, ∫∇²MwdΩ,
    ∫VwdΓ, ∫VgdΓ, ∫MθdΓ, wP, ∫wVdΓ, ∫θₙMₙₙdΓ, ∫wqdΩ, wΔMₙₛ,
    L₂, H₁, Hₑ
import BenchmarkExample
import Gmsh: gmsh

using LinearAlgebra
using SparseArrays
using Printf
using Dates

# Dictionary-backed sparse accumulator, as in circle_rkgsi.jl.
struct COO <: AbstractMatrix{Float64}
    nrow::Int
    ncol::Int
    vals::Dict{Tuple{Int,Int},Float64}
end
COO(nrow::Int, ncol::Int) = COO(nrow, ncol, Dict{Tuple{Int,Int},Float64}())
Base.size(A::COO) = (A.nrow, A.ncol)
Base.getindex(A::COO, i::Int, j::Int) = get(A.vals, (i, j), 0.0)
Base.setindex!(A::COO, v::Float64, i::Int, j::Int) = (A.vals[(i, j)] = v)

function to_sparse(A::COO)
    n = length(A.vals)
    I = Vector{Int}(undef, n)
    J = Vector{Int}(undef, n)
    V = Vector{Float64}(undef, n)
    k = 0
    for ((i, j), v) in A.vals
        k += 1
        I[k] = i
        J[k] = j
        V[k] = v
    end
    return sparse(I, J, V, A.nrow, A.ncol)
end

# ---------------------------------------------------------------------------
# Problem parameters
# ---------------------------------------------------------------------------
const Rᵢ  = 1.0
const Rₒ  = 2.0
const D   = 1.0
const ν   = 0.3
const V̄   = 1.0
const post_order = 12

# Coefficients of the exact solution, Eq. (annular_exact) of annular.tex.
const β      = log(Rᵢ/Rₒ)
const Ccoef  = V̄*Rₒ^2*Rᵢ/(4.0*D)
const Acoef  = (3.0 + ν)/(2.0*(1.0 + ν)) - Rᵢ^2/(Rₒ^2 - Rᵢ^2)*β
const Bcoef  = 2.0*Rᵢ^2/(Rₒ^2 - Rᵢ^2)*(1.0 + ν)/(1.0 - ν)

r²(x, y) = x^2 + y^2
ρ(x, y)  = sqrt(r²(x, y))

# f = w/Ccoef and its first two derivatives with respect to r.
f(r)  = (1.0 - r^2/Rₒ^2)*Acoef + (r^2/Rₒ^2)*log(r/Rₒ) + Bcoef*β*log(r/Rₒ)
f₁(r) = r/Rₒ^2*(1.0 - 2.0*Acoef + 2.0*log(r/Rₒ)) + Bcoef*β/r
f₂(r) = (3.0 - 2.0*Acoef + 2.0*log(r/Rₒ))/Rₒ^2 - Bcoef*β/r^2

# Exact deflection and its Cartesian derivatives.
w(x, y, z)   = Ccoef*f(ρ(x, y))
w₁(x, y)  = Ccoef*f₁(ρ(x, y))*x/ρ(x, y)
w₂(x, y)  = Ccoef*f₁(ρ(x, y))*y/ρ(x, y)
w₁₁(x, y) = Ccoef*(f₂(ρ(x, y))*x^2/r²(x, y) + f₁(ρ(x, y))*y^2/ρ(x, y)^3)
w₂₂(x, y) = Ccoef*(f₂(ρ(x, y))*y^2/r²(x, y) + f₁(ρ(x, y))*x^2/ρ(x, y)^3)
w₁₂(x, y) = Ccoef*(f₂(ρ(x, y))*x*y/r²(x, y) - f₁(ρ(x, y))*x*y/ρ(x, y)^3)

Aᵣ(r)  = Ccoef*(f₂(r) - f₁(r)/r)                       # A
Aᵣ₁(r) = Ccoef*4.0*Bcoef*β/r^3                         # A'
Bᵣ(r)  = Ccoef*f₁(r)/r                                 # B
Bᵣ₁(r) = Ccoef*(2.0/(Rₒ^2*r) - 2.0*Bcoef*β/r^3)        # B'

function w₁₁₁(x, y)
    r = ρ(x, y)
    t₁ = x/r
    return Aᵣ₁(r)*t₁^3 + Aᵣ(r)/r*(2.0*t₁ - 2.0*t₁^3) + Bᵣ₁(r)*t₁
end

function w₁₁₂(x, y)
    r = ρ(x, y)
    t₁ = x/r
    t₂ = y/r
    return Aᵣ₁(r)*t₁^2*t₂ + Aᵣ(r)/r*(-2.0*t₁^2*t₂) + Bᵣ₁(r)*t₂
end

function w₁₂₂(x, y)
    r = ρ(x, y)
    t₁ = x/r
    t₂ = y/r
    return Aᵣ₁(r)*t₁*t₂^2 + Aᵣ(r)/r*(t₁ - 2.0*t₁*t₂^2)
end

function w₂₂₂(x, y)
    r = ρ(x, y)
    t₂ = y/r
    return Aᵣ₁(r)*t₂^3 + Aᵣ(r)/r*(2.0*t₂ - 2.0*t₂^3) + Bᵣ₁(r)*t₂
end

# Second derivatives of A = w'' - w'/r and B = w'/r.
Aᵣ₂(r) = -12.0*Ccoef*Bcoef*β/r^4                        # A''
Bᵣ₂(r) = Ccoef*(-2.0/(Rₒ^2*r^2) + 6.0*Bcoef*β/r^4)      # B''

# Fourth Cartesian derivatives, obtained by differentiating the third ones with
# ∂_k t_i = (δ_ik - t_i t_k)/r and ∂_k A = A' t_k, ∂_k A' = A'' t_k (same for B).
function w₁₁₁₁(x, y)
    r = ρ(x, y)
    t₁ = x/r
    s = t₁^2
    return Aᵣ₂(r)*t₁^4 + 3.0*Aᵣ₁(r)*s*(1.0 - s)/r +
           (Aᵣ₁(r)/r - Aᵣ(r)/r^2)*t₁*(2.0*t₁ - 2.0*t₁^3) +
           Aᵣ(r)/r^2*(2.0 - 6.0*s)*(1.0 - s) +
           Bᵣ₂(r)*s + Bᵣ₁(r)*(1.0 - s)/r
end

function w₂₂₂₂(x, y)
    r = ρ(x, y)
    t₂ = y/r
    s = t₂^2
    return Aᵣ₂(r)*t₂^4 + 3.0*Aᵣ₁(r)*s*(1.0 - s)/r +
           (Aᵣ₁(r)/r - Aᵣ(r)/r^2)*t₂*(2.0*t₂ - 2.0*t₂^3) +
           Aᵣ(r)/r^2*(2.0 - 6.0*s)*(1.0 - s) +
           Bᵣ₂(r)*s + Bᵣ₁(r)*(1.0 - s)/r
end

function w₁₁₂₂(x, y)
    r = ρ(x, y)
    t₁ = x/r
    t₂ = y/r
    P = t₁^2*t₂^2
    Q = t₁^2*(1.0 - t₂^2)
    return Aᵣ₂(r)*P + Aᵣ₁(r)*(-2.0*P + Q)/r -
           2.0*(Aᵣ₁(r)/r - Aᵣ(r)/r^2)*P +
           2.0*Aᵣ(r)*(2.0*P - Q)/r^2 +
           Bᵣ₂(r)*t₂^2 + Bᵣ₁(r)*(1.0 - t₂^2)/r
end

# n = 4
# w(x, y, z)   = (x+y)^n
# w₁(x, y)  = n*(x+y)^abs(n-1)
# w₂(x, y)  = n*(x+y)^abs(n-1)
# w₁₁(x, y) = n*(n-1)*(x+y)^abs(n-2)
# w₂₂(x, y) = n*(n-1)*(x+y)^abs(n-2)
# w₁₂(x, y) = n*(n-1)*(x+y)^abs(n-2)
# w₁₁₁(x, y) = n*(n-1)*(n-2)*(x+y)^abs(n-3)
# w₁₁₂(x, y) = n*(n-1)*(n-2)*(x+y)^abs(n-3)
# w₁₂₂(x, y) = n*(n-1)*(n-2)*(x+y)^abs(n-3)
# w₂₂₂(x, y) = n*(n-1)*(n-2)*(x+y)^abs(n-3)
# w₁₁₁₁(x, y) = n*(n-1)*(n-2)*(n-3)*(x+y)^abs(n-4)
# w₁₁₂₂(x, y) = n*(n-1)*(n-2)*(n-3)*(x+y)^abs(n-4)
# w₂₂₂₂(x, y) = n*(n-1)*(n-2)*(n-3)*(x+y)^abs(n-4)

# Exact bending moments, used for the natural boundary value M̄ of the mixed
# formulation.  Both Γᵒ and Γⁱ of this problem turn out to be moment-free, so
# M̄ vanishes identically, but it is the exact value that is prescribed.
M₁₁(x, y) = -D*(w₁₁(x, y) + ν*w₂₂(x, y))
M₂₂(x, y) = -D*(ν*w₁₁(x, y) + w₂₂(x, y))
M₁₂(x, y) = -D*(1.0 - ν)*w₁₂(x, y)

Mₙₙ(x, y, z, n₁, n₂) = M₁₁(x, y)*n₁^2 + M₂₂(x, y)*n₂^2 +
                     2.0*M₁₂(x, y)*n₁*n₂

# Normal rotation; it vanishes on the symmetry edges Γˢˣ and Γˢʸ.
θ(x, y, z, n₁, n₂) = w₁(x, y)*n₁ + w₂(x, y)*n₂

# Exact equivalent shear force V(w) = -D̄[w,_{iin} + (1-ν)(w_{,ns})_{,s}] with
#     w,_{iin}      = (w,₁₁₁ + w,₁₂₂) n₁ + (w,₁₁₂ + w,₂₂₂) n₂
#     (w_{,ns})_{,s} = w,₁₁₁ n₁ s₁² + w,₂₂₂ n₂ s₂²
#                      + w,₁₁₂ (2 n₁ s₁ s₂ + n₂ s₁²) + w,₁₂₂ (n₁ s₂² + 2 n₂ s₁ s₂)
# so that the boundary data follow from the third derivatives of w only.
function Vₙ(x, y, z, n₁, n₂)
    s₁ = -n₂
    s₂ = n₁
    return -D*((w₁₁₁(x, y) + w₁₂₂(x, y))*n₁ +
               (w₁₁₂(x, y) + w₂₂₂(x, y))*n₂ +
               (1.0 - ν)*(w₁₁₁(x, y)*n₁*s₁^2 + w₂₂₂(x, y)*n₂*s₂^2 +
                          w₁₁₂(x, y)*(2.0*n₁*s₁*s₂ + n₂*s₁^2) +
                          w₁₂₂(x, y)*(n₁*s₂^2 + 2.0*n₂*s₁*s₂)))
end

function Mₙₛ(x, y, z, n₁, n₂)
    s₁ = -n₂
    s₂ = n₁
    return M₁₁(x, y)*n₁*s₁ + M₂₂(x, y)*n₂*s₂ +
           M₁₂(x, y)*(n₁*s₂ + n₂*s₁)
end

ΔMₙₛ(x, y, z, n₁, n₂) = Mₙₛ(x, y, z, n₁, n₂)
q̄(x, y, z) = D*(w₁₁₁₁(x,y) + 2*w₁₁₂₂(x,y) + w₂₂₂₂(x,y))

# 5-point Gauss-Lobatto, including endpoints for corner terms.
const wq = [1.0/10.0, 49.0/90.0, 32.0/45.0, 49.0/90.0, 1.0/10.0]
const GL5 = (Float64[
    -1.0, 0.0, 0.0,
    -sqrt(3.0/7.0), 0.0, 0.0,
     0.0, 0.0, 0.0,
     sqrt(3.0/7.0), 0.0, 0.0,
     1.0, 0.0, 0.0,
], wq)

# ---------------------------------------------------------------------------
# Mesh: structured quad mesh of the quarter annulus, nθ = 2 nr
# ---------------------------------------------------------------------------
const mshdir = joinpath(@__DIR__, "msh")

# `ndiv` is the number of divisions along the radius and the quarter angle is
# divided into nθ = 2 ndiv parts, so the mesh files are r4_t8, r8_t16, r16_t32
# and r32_t64.  The radial lines are graded with the progression ratio
# g = (Rₒ/Rᵢ)^(1/nr), so the radial spacing Δr(r) = r (g-1) ≈ r ln g is small
# near the inner circle and grows with r, while the angular spacing is
# r Δθ = r (π/2)/nθ = r (π/4)/nr.  The two are equal up to the factor
# ln g / Δθ = (ln 2)/(π/4) = 0.88, i.e. the element lengths in the r and θ
# directions differ by 12 per cent only.
ngr(ndiv::Int) = (Rₒ/Rᵢ)^(1/ndiv)
nθ(ndiv::Int) = 2*ndiv

function meshfile(ndiv::Int)
    # `tri` marks the triangular mesh and `graded` the radial grading: the name
    # keeps the file from colliding with the earlier uniform meshes.
    return joinpath(mshdir, "annular_quarter_tri_r$(ndiv)_t$(nθ(ndiv)).msh")
end

const BASE_NDIV = 4

function refine_level(ndiv::Int)
    n = round(Int, log2(ndiv/BASE_NDIV))
    ndiv == BASE_NDIV*2^n || error("ndiv must be BASE_NDIV * 2^n")
    0 <= n <= 3 || error("only 0 to 3 refinements are supported")
    return n
end

# Quarter annulus, built with the OCC kernel so that no geometrical point is
# left at the center of the circles: an unowned point would still receive a
# mesh node, and that node would contribute a zero row to the system.
# The transfinite surface gives the structured nr × nθ grid whose boundary
# nodes lie on the exact circles; without recombine Gmsh splits every cell of
# that grid into two triangles, i.e. the mesh is triangular.
function generate_annular_mesh(file::String, ndiv::Int)
    refine_level(ndiv)   # ndiv = BASE_NDIV * 2^n with 0 <= n <= 3
    nr, nt = ndiv, nθ(ndiv)

    gmsh.initialize()
    gmsh.model.add("Annular quarter")

    occ = gmsh.model.occ
    Ωout = occ.addDisk(0.0, 0.0, 0.0, Rₒ, Rₒ)
    Ωinn = occ.addDisk(0.0, 0.0, 0.0, Rᵢ, Rᵢ)
    annulus, _ = occ.cut([(2, Ωout)], [(2, Ωinn)])
    box = occ.addRectangle(0.0, 0.0, 0.0, 4.0*Rₒ, 4.0*Rₒ)
    quarter, _ = occ.intersect(annulus, [(2, box)])
    occ.synchronize()

    surf = quarter[1][2]

    # Classify the four boundary curves: two arcs (Γᵒ, Γⁱ) and two straight
    # symmetry edges (x = 0 and y = 0).
    outer = inner = xedge = yedge = -1
    for (dim, tag) in gmsh.model.getBoundary([(2, surf)], true)
        dim == 1 || continue
        if gmsh.model.getType(dim, tag) == "Line"
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
            if xmax - xmin < ymax - ymin
                xedge = tag
            else
                yedge = tag
            end
        else
            rad = 2.0*gmsh.model.occ.getMass(1, tag)/π   # arc length = π/2 * R
            if rad > 0.5*(Rᵢ + Rₒ)
                outer = tag
            else
                inner = tag
            end
        end
    end
    min(outer, inner, xedge, yedge) > 0 ||
        error("failed to identify the four boundary curves of the quarter annulus")

    gmsh.model.mesh.setTransfiniteCurve(outer, nt + 1)
    gmsh.model.mesh.setTransfiniteCurve(inner, nt + 1)
    # Radial grading: gmsh's "Progression" grows the element size by `coef`
    # from the start point of the curve, so the coefficient depends on which
    # end of the radial line is the inner one.
    g = ngr(nr)
    for tag in (xedge, yedge)
        tb = gmsh.model.getParametrizationBounds(1, tag)
        p₀ = gmsh.model.getValue(1, tag, [tb[1][1]])
        r₀ = hypot(p₀[1], p₀[2])
        coef = r₀ < 0.5*(Rᵢ + Rₒ) ? g : 1.0/g
        gmsh.model.mesh.setTransfiniteCurve(tag, nr + 1, "Progression", coef)
    end
    gmsh.model.mesh.setTransfiniteSurface(surf)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(1)

    # Make every boundary curve run counter-clockwise around the quarter
    # annulus.  fill_normal! then returns the domain outward normal, and the
    # curve elements are ordered like the cell edges they coincide with, so
    # that getElements(1 => [tag], entities["Γ"], elements_Γ_m) matches them.
    # OCC arcs coming from disk.intersect run with increasing θ, which is
    # already correct on Γᵒ but opposite on Γⁱ.
    for (tag, nrm) in ((outer, (x, y) -> (x, y)),
                       (inner, (x, y) -> (-x, -y)),
                       (xedge, (x, y) -> (-1.0, 0.0)),
                       (yedge, (x, y) -> (0.0, -1.0)))
        nodeTags = gmsh.model.mesh.getElements(1, tag)[3][1]
        p1 = gmsh.model.mesh.getNode(nodeTags[1])[1]
        p2 = gmsh.model.mesh.getNode(nodeTags[2])[1]
        dx = p2[1] - p1[1]
        dy = p2[2] - p1[2]
        mx, my = nrm(0.5*(p1[1] + p2[1]), 0.5*(p1[2] + p2[2]))
        dy*mx - dx*my < 0.0 && gmsh.model.mesh.reverse([(1, Int(tag))])
    end

    gmsh.model.addPhysicalGroup(1, [outer], -1, "Γᵒ")
    gmsh.model.addPhysicalGroup(1, [inner], -1, "Γⁱ")
    gmsh.model.addPhysicalGroup(1, [xedge], -1, "Γˢˣ")
    gmsh.model.addPhysicalGroup(1, [yedge], -1, "Γˢʸ")
    gmsh.model.addPhysicalGroup(2, [surf], -1, "Ω")

    # Γ: all cell edges, used for the cell-boundary (Γ_C) terms.
    tag = BenchmarkExample.addEdgeElements((2, Int(surf)), 1)
    gmsh.model.addPhysicalGroup(1, [tag], -1, "Γ")

    gmsh.write(file)
    gmsh.finalize()
end

function ensure_mesh(ndiv::Int)
    mkpath(mshdir)
    file = meshfile(ndiv)
    if !isfile(file)
        generate_annular_mesh(file, ndiv)
    end
    return file
end

function wtype(p::Int)
    return p == 2 ? ReproducingKernel{:Quadratic2D,:○,:QuinticSpline} :
           p == 3 ? ReproducingKernel{:Cubic2D,:○,:QuinticSpline} :
                    ReproducingKernel{:Quartic2D,:○,:QuinticSpline}
end

function mtype(q::Int)
    return q == 0 ? PiecewisePolynomial{:Constant} :
           q == 1 ? PiecewisePolynomial{:Linear2D} :
           q == 2 ? PiecewisePolynomial{:Quadratic2D} :
                    error("q must be 0, 1 or 2")
end

# Support radius = support_ratio(p) * (local nodal spacing).  The ratios are
# larger than the 2.5, 3.5 and 4.5 of circle_rkgsi.jl because the support is
# local: at the four corners only a quarter of the disk is covered by nodes, so
# a ratio c leaves about π c²/4 of them, and the RK moment matrix needs well
# over n_p = 6, 10 and 15 of them for p = 2, 3 and 4.
function support_ratio(p::Int)
    # return p == 2 ? 3.5 : p == 3 ? 4.5 : 5.5
    return p == 2 ? 2.5 : p == 3 ? 3.2 : 4.5
end

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
function run_case(p::Int, q::Int, ndiv::Int)
    p in (2, 3, 4) || error("p must be 2, 3 or 4")
    # q == p - 2     || error("only q = p - 2 is tested")
    ndiv > 1       || error("ndiv must be larger than one")

    file = meshfile(ndiv)
    isfile(file) || error("mesh not found: $file; call ensure_mesh($ndiv) first")

    gmsh.initialize()
    gmsh.open(file)
    entities = getPhysicalGroups()
    nodes = get𝑿ᵢ()

    x, y, z = nodes.x, nodes.y, nodes.z
    nʷ = length(nodes)

    sp = RegularGrid(x, y, z; n = 3, γ = 5)
    order = p == 2 ? 4 : p == 3 ? 4 : 6

    # Equivalent element size: the two triangles of one transfinite cell fill
    # its area A_total/(nr nθ), so h = √(2 A_total/nₑ) is the side of that cell
    # and does not depend on the quad/triangle choice.  The area is that of the
    # quarter annulus, since only a quarter is discretized.
    elements_m = getPiecewiseElements(entities["Ω"], mtype(q), order)
    nₑ = length(elements_m)
    A_total = π*(Rₒ^2 - Rᵢ^2)/4.0
    # h = sqrt(2.0*A_total/nₑ)
    h = sqrt(4.0*A_total/(sqrt(3.0)*nₑ))

    # Support radius of the reproducing kernel.  The graded mesh has the local
    # spacing d(r) = r Δθ (= Δr(r) by construction), so the support follows the
    # local spacing node by node, support = support_ratio(p) * d(r), instead of
    # one global value.
    Δθ = 0.5*π/nθ(ndiv)
    support(r) = support_ratio(p)*r*Δθ
    # support(r) = support_ratio(p)*h
    αw = 1.0e3 * D / h^3
    # push!(nodes, :s₁ => fill(support, nʷ),
    #              :s₂ => fill(support, nʷ),
    #              :s₃ => fill(support, nʷ))
    push!(nodes, :s => [support(hypot(x[i], y[i])) for i in 1:nʷ])

    # --- domain -----------------------------------------------------------
    # No distributed load in the annulus: q̄ = 0.
    elements_w = getElements(nodes, entities["Ω"], wtype(p), order, sp)
    prescribe!(elements_w, :q => q̄)
    set∇²𝝭!(elements_w)

    if q <= 1
        set∇𝝭!(elements_m)
        push!(elements_m, :∂²𝝭∂x², :∂²𝝭∂y², :∂²𝝭∂x∂y)
    else
        set∇²𝝭!(elements_m)
    end

    nM = get𝑛𝑝(elements_m[1])
    nᵐ = nₑ*nM

    kᵐᵐ = COO(3*nᵐ, 3*nᵐ)
    kᵐʷ = COO(3*nᵐ, nʷ)
    fʷ  = zeros(nʷ)
    fᵐ  = zeros(3*nᵐ)

    (∫MC⁻¹MdΩ => elements_m)(kᵐᵐ; D = D, ν = ν)
    (∫∇²MwdΩ  => (elements_m, elements_w))(kᵐʷ)
    (∫wqdΩ    => elements_w)(fʷ)

    # --- cell-boundary Γ_C terms -----------------------------------------
    elements_Γ_w = getElements(nodes, entities["Γ"], wtype(p), GL5, sp;
                               normal = true)
    elements_Γ_m = getPiecewiseBoundaryElements(entities["Γ"], entities["Ω"],
                                                mtype(q), GL5)
    set∇𝝭!(elements_Γ_w)
    q <= 1 ? set∇𝝭!(elements_Γ_m) : set∇²𝝭!(elements_Γ_m)
    for op in (∫VwdΓ  => (elements_Γ_m, elements_Γ_w),
               ∫MθdΓ => (elements_Γ_m, elements_Γ_w),
               wP    => (elements_Γ_m, elements_Γ_w))
        op(kᵐʷ)
    end

    # --- simply supported outer edge Γᵒ: w = 0 ----------------------------
    # Only w is essential on Γᵒ; the rotation is free and Mₙ = 0 is natural.
    Γ_w_elems = Any[]

    # --- natural boundary Γ_M of the outer edge Γᵒ: Mₙ = M̄ -----------------
    # Γᵒ belongs to Γ_w (w = 0 essential) and to Γ_M, so the natural data term
    # -∫ δθ M̄ dΓ of the w-equation is added with the exact normal moment.
    for tag in entities["Γᵒ"].second
        Γw = getElements(nodes, 1 => [tag], wtype(p), GL5, sp; normal = true)
        Γm = getElements(1 => [tag], entities["Γ"], elements_Γ_m)
        prescribe!(Γw, :w => w, :g => w, :M => Mₙₙ)
        set∇𝝭!(Γw)
        (∫VwdΓ => (Γm, Γw))(kᵐʷ, fᵐ)
        (wP    => (Γm, Γw))(kᵐʷ, fᵐ)
        (∫θₙMₙₙdΓ => Γw)(fʷ)
        push!(Γ_w_elems, Γw)
    end

    # --- symmetry edges Γˢˣ and Γˢʸ: θₙ = θ̄ and V = V̄ ----------------------
    # θ̄ = 0 and V̄ = 0 for this solution, but both are prescribed through the
    # same operators as in patchtest_annular_rkgsi.jl, together with the corner
    # jump ΔMₙₛ = [Mₙₛ]: each corner needs the one-sided values of *both*
    # segments that meet there, so that the ξ.Δ-weighted sum is the full jump.
    for name in ("Γˢˣ", "Γˢʸ")
        for tag in entities[name].second
            Γθ = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                             normal = true, delta = true)
            Γm = getElements(1 => [tag], entities["Γ"], elements_Γ_m)
            prescribe!(Γθ, :θ => θ, :V => Vₙ)
            set∇𝝭!(Γθ)
            (∫MθdΓ => (Γm, Γθ))(kᵐʷ, fᵐ)
            (∫wVdΓ => Γθ)(fʷ)
            prescribe!(Γθ, :M => ΔMₙₛ)     # `wΔMₙₛ` reads ξ.M
            (wΔMₙₛ => Γθ)(fʷ)
        end
    end

    # --- natural boundary of the inner edge Γⁱ: V̄, M̄ and the corner jump ----
    # The data are V̄ = V(w) and M̄ = Mₙ(w), both evaluated with the normal of
    # the edge element (the chord), plus the corner jump ΔMₙₛ = [Mₙₛ], exactly
    # as in patchtest_annular_rkgsi.jl.  For this problem M̄ = 0 and
    # V(w) = V̄ Rᵢ/r on Γⁱ, i.e. the line load.
    for tag in entities["Γⁱ"].second
        Γv = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                         normal = true, delta = true)
        prescribe!(Γv, :V => Vₙ, :M => Mₙₙ)
        set∇𝝭!(Γv)
        (∫wVdΓ  => Γv)(fʷ)
        (∫θₙMₙₙdΓ => Γv)(fʷ)
        prescribe!(Γv, :M => ΔMₙₛ)     # corner-jump data of the same corners
        (wΔMₙₛ => Γv)(fʷ)
    end

    # --- penalty for the constant moment field (q = 0) -------------------
    kʷʷ = COO(nʷ, nʷ)
    if q == 0
        for Γw in Γ_w_elems
            set∇̂³𝝭!(Γw)
            (∫VgdΓ => Γw)(kʷʷ, fʷ; ν = ν, D = D, α = αw)
        end
    end

    kmm = to_sparse(kᵐᵐ)
    kmw = to_sparse(kᵐʷ)
    kww = to_sparse(kʷʷ)
    K = [kmm kmw; kmw' kww]
    d = K \ [fᵐ; fʷ]
    w_sol = d[3*nᵐ+1:3*nᵐ+nʷ]

    # --- errors -----------------------------------------------------------
    push!(nodes, :d => w_sol)
    Ωp = getElements(nodes, entities["Ω"], wtype(p), post_order, sp)
    set∇²𝝭!(Ωp)
    prescribe!(Ωp,
               :w        => w,
               :∂w∂x     => w₁,
               :∂w∂y     => w₂,
               :∂²w∂x²   => w₁₁,
               :∂²w∂x∂y  => w₁₂,
               :∂²w∂y²   => w₂₂)
    L2 = L₂(Ωp)
    H1, _ = H₁(Ωp)
    He = Hₑ(Ωp; D = D, ν = ν)

    gmsh.finalize()

    return (; p, q, ndiv, nt = nθ(ndiv), h, nʷ, nₑ, nM,
            n_moment_dofs = 3*nᵐ,
            L2, H1, H2 = He, He)
end

# ---------------------------------------------------------------------------
# Sweep / CSV output (timestamped, refuses to overwrite)
# ---------------------------------------------------------------------------
const SWEEP_PS = (2, 3, 4)
# Only q = p - 2 is tested, as required for the RKGSI moment field; see
# `run_sweep`.
# Four nested meshes, r : θ = 1 : 2 on each of them.
const SWEEP_NDIVS = (BASE_NDIV*2^0, BASE_NDIV*2^1,
                     BASE_NDIV*2^2, BASE_NDIV*2^3)

function timestamp()
    return Dates.format(now(), "yyyymmdd_HHMMSS")
end

function default_outbase()
    return joinpath(@__DIR__, "results", "annular_rkgsi_" * timestamp())
end

# Optional run label, e.g. `sweep 3 p3`, appended to the timestamped name.
function tagged_outbase(tag::AbstractString)
    occursin(r"[\\/]", tag) &&
        error("the run tag must not contain a path separator: $tag")
    return default_outbase() * "_" * tag
end

# Every result file is forced into program/results/ and carries the
# `annular_rkgsi_` prefix, so that a command-line argument can never drop a CSV
# somewhere else (e.g. `program/0.csv`) nor break the naming rule of
# circle_rkgsi.jl.
function normalise_outbase(outbase::AbstractString)
    name = basename(outbase)
    startswith(name, "annular_rkgsi_") || (name = "annular_rkgsi_" * name)
    return joinpath(@__DIR__, "results", name)
end

function ensure_new_output(outbase)
    for suffix in ("", "_rates", "_config")
        f = outbase * suffix * ".csv"
        isfile(f) && error("refusing to overwrite existing result: $f")
    end
end

function csv_cell(x)
    s = ismissing(x) ? "" : string(x)
    (occursin(',', s) || occursin('"', s) || occursin('\n', s)) &&
        return "\"" * replace(s, "\"" => "\"\"") * "\""
    return s
end

function write_csv(file, header, cols)
    mkpath(dirname(file))
    open(file, "w") do io
        println(io, join(header, ","))
        for i in eachindex(cols[1])
            println(io, join([csv_cell(cols[j][i]) for j in eachindex(cols)], ","))
        end
    end
    return file
end

function write_results(rows, outbase = default_outbase())
    outbase = normalise_outbase(outbase)
    ensure_new_output(outbase)

    # A failed run is stored with strings instead of numbers, so the flags must
    # not assume every entry is a Real.
    finite(x) = x isa Real && isfinite(x)
    _finished(r) = finite(r.L2) && finite(r.H1) && finite(r.He)

    raw = (
        p = Int[r.p for r in rows], q = Int[r.q for r in rows],
        q_int = Int[r.q + 2 for r in rows],
        ndiv = Int[r.ndiv for r in rows],
        ntheta = Int[r.nt for r in rows],
        nodes = Int[r.nʷ for r in rows],
        cells = Int[r.nₑ for r in rows],
        h = Any[r.h for r in rows],
        L2 = Any[r.L2 for r in rows], H1 = Any[r.H1 for r in rows],
        H2 = Any[r.H2 for r in rows], He = Any[r.He for r in rows],
        valid = String[_finished(r) ? "yes" : "no" for r in rows],
    )

    rate_p = Int[]; rate_q = Int[]; rate_norm = String[]
    r1 = Any[]; r2 = Any[]; r3 = Any[]; ra = Any[]
    for p in unique(r.p for r in rows), q in unique(r.q for r in rows)
        sub = sort([r for r in rows if r.p == p && r.q == q], by = r -> r.ndiv)
        length(sub) == 4 || continue
        ok = all(r -> r.L2 isa Real && r.H1 isa Real && r.He isa Real &&
                       r.h isa Real && r.h > 0 &&
                       isfinite(r.L2) && isfinite(r.H1) && isfinite(r.He) &&
                       r.L2 > 0 && r.H1 > 0 && r.He > 0, sub)
        for (name, key) in (("L2", :L2), ("H1", :H1), ("H2", :H2))
            push!(rate_p, p); push!(rate_q, q); push!(rate_norm, name)
            if ok
                vals = [getproperty(r, key) for r in sub]
                hs = [r.h for r in sub]
                push!(r1, log(vals[1]/vals[2])/log(hs[1]/hs[2]))
                push!(r2, log(vals[2]/vals[3])/log(hs[2]/hs[3]))
                push!(r3, log(vals[3]/vals[4])/log(hs[3]/hs[4]))
                push!(ra, log(vals[1]/vals[4])/log(hs[1]/hs[4]))
            else
                for v in (r1, r2, r3, ra); push!(v, ""); end
            end
        end
    end

    rates = (; p = rate_p, q = rate_q, norm = rate_norm,
               rate_4_8 = r1, rate_8_16 = r2, rate_16_32 = r3, rate_all = ra)

    config = (
        item = ["method", "domain", "mesh", "boundary conditions",
                "mesh spacing", "R_i", "R_o", "D", "nu", "V",
                "exact solution", "q definition", "error norm", "support"],
        value = ["RKGSI (mixed HR), quarter model",
                 "quarter annulus, symmetry on x=0 and y=0",
                 "graded structured triangles (2 per polar cell), " *
                 "nθ = (π/2)/ln g ≈ 2.27 nr, h = sqrt(2 area/cells)",
                 "Γᵒ: w=0 essential, M̄=Mₙ(w) natural; Γⁱ: V̄=V(w) and " *
                 "M̄=Mₙ(w) natural; Γˢˣ,Γˢʸ: θₙ=0 essential, V̄=V(w) natural; " *
                 "corner jump ΔMₙₛ=[Mₙₛ] on Γⁱ, Γˢˣ, Γˢʸ (ξ.Δ weighted)",
                 "isotropic, Δr(r) = r Δθ; radial progression " *
                 "g = (R_o/R_i)^(1/nr)",
                 string(Rᵢ), string(Rₒ), string(D), string(ν),
                 string(V̄),
                 "w = Ccoef[(1-r²/Rₒ²)A + (r²/Rₒ²)ln(r/Rₒ) + B β ln(r/Rₒ)]",
                 "q = p - 2 = piecewise moment degree; integration order = order(p)",
                 "H2 = He = relative energy norm of w - w^h",
                 "p=2: 4.0 d(r); p=3: 5.0 d(r); p=4: 6.5 d(r); " *
                 "d(r) = r Δθ = local nodal spacing, node by node"],
    )

    write_csv(outbase * ".csv", String.(keys(raw)),
              [Any[x for x in getproperty(raw, k)] for k in keys(raw)])
    write_csv(outbase * "_rates.csv", String.(keys(rates)),
              [Any[x for x in getproperty(rates, k)] for k in keys(rates)])
    write_csv(outbase * "_config.csv", String.(keys(config)),
              [Any[x for x in getproperty(config, k)] for k in keys(config)])
    @printf("written: %s.csv\n", outbase)
    return outbase
end

function run_sweep(ps = SWEEP_PS, outbase = default_outbase())
    for n in SWEEP_NDIVS; ensure_mesh(n); end
    rows = NamedTuple[]
    for p in ps, ndiv in SWEEP_NDIVS
        q = p - 2
        @printf("running p = %d, q = %d, ndiv = %d (nr x nθ = %d x %d) ...\n",
                p, q, ndiv, ndiv, nθ(ndiv))
        flush(stdout)
        r = try
            run_case(p, q, ndiv)
        catch err
            @warn "run failed" p q ndiv exception = err
            nothing
        end
        if r === nothing
            push!(rows, (; p, q, ndiv, nt = nθ(ndiv), h = "", nʷ = 0, nₑ = 0,
                            L2 = "", H1 = "", H2 = "", He = ""))
        else
            push!(rows, r)
        end
    end
    write_results(rows, outbase)
    return rows
end

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
function main()
    if get(ARGS, 1, "") == "mesh"
        for n in SWEEP_NDIVS; ensure_mesh(n); end
        return
    end

    if get(ARGS, 1, "") == "sweep"
        arg_p = get(ARGS, 2, "all")
        ps = arg_p == "all" ? SWEEP_PS : (parse(Int, arg_p),)
        tag = get(ARGS, 3, nothing)
        outbase = tag === nothing ? default_outbase() : tagged_outbase(tag)
        run_sweep(ps, outbase)
        return
    end

    p = parse(Int, get(ARGS, 1, "3"))
    q = parse(Int, get(ARGS, 2, string(p - 2)))
    ndiv = parse(Int, get(ARGS, 3, "8"))
    ensure_mesh(ndiv)
    r = run_case(p, q, ndiv)
    @printf("Quarter annular plate (simply supported outer edge, line load V̄ on the inner edge):\n")
    @printf("  p = %d, q = %d, nr x nθ = %d x %d\n", r.p, r.q, r.ndiv, r.nt)
    @printf("  nodes = %d, cells = %d, M dofs = %d\n", r.nʷ, r.nₑ, r.n_moment_dofs)
    @printf("  L2 = %.6e\n", r.L2)
    @printf("  H1 = %.6e\n", r.H1)
    @printf("  H2 = %.6e   (He)\n", r.He)
end

main()
