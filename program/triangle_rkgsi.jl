# ---------------------------------------------------------------------------
# triangle_rkgsi.jl
#
# Mixed Hellinger--Reissner RKGSI convergence test for the simply supported
# equilateral triangular plate described in manuscript/sections/triangle.tex.
#
# The computation uses the full triangle, so no artificial symmetry edge and no
# extra corner is present in the model.
#
# Geometry (triangle.tex, Eqs. (triangle_edges)--(triangle_corners)):
#
#     Γ₁ : 3x + a = 0                  (between  B and C)
#     Γ₂ : 3x - 3√3 y - 2a = 0         (between  C and A)
#     Γ₃ : 3x + 3√3 y - 2a = 0         (between  A and B)
#
#     A = ( 2a/3, 0 ),  B = ( -a/3, a/√3 ),  C = ( -a/3, -a/√3 )
#     inradius a/3, circumradius 2a/3, area a²/√3, side 2a/√3
#
# and the outward normals of the three edges are
#
#     n = ( -1, 0 ) on Γ₁,  n = ( 1/2, -√3/2 ) on Γ₂,  n = ( 1/2, √3/2 ) on Γ₃
#
# Exact solution (Eq. (triangle_exact)):
#
#     w = q̄/(64 a D̄) ( x³ - 3xy² - a(x² + y²) + 4a³/27 )( 4a²/9 - x² - y² )
#
# It is a polynomial of degree five, so every derivative, the load
# q̄ = D̄ (w,₁₁₁₁ + 2w,₁₁₂₂ + w,₂₂₂₂) and the moment field M_ij(w) are
# polynomials; they are all generated from the coefficients of w (see
# `exact_coefficients`), which keeps the data free of hand-derived formulae.
#
# Boundary conditions (Eqs. (triangle_bc)--(triangle_shear_corner) of
# triangle.tex): the plate is simply supported on all three edges, so
#
#     Γ_w = Γ_M = Γ (all three edges),   Γ_θ = Γ_V = ∅,
#     c_w = c (the three corners),       c_P = ∅,
#
# with w = 0 and Mₙ(w) = 0 on the edges, θₙ(w) ≠ 0 in the interior of the
# edges, and the corner force P(w) = -[Mₙₛ(w)] = 0 at the three corners.
#
# The essential and natural conditions are imposed with the operators that
# carry the corresponding terms of the mixed formulation, see
# Eqs. (hr_variation_M) and (hr_variation_w) of the manuscript.  On every edge,
# therefore,
#
#     w      : -∫Γw V(δM) w dΓ + ∫Γw V(δM) w̄ dΓ   ->  ∫VwdΓ(aᵐ, aʷ, k, f)
#     w      : -P(δM) w|_{c_w} + P(δM) w̄|_{c_w}    ->  wP(aᵐ, aʷ, k, f)
#     M      : -∫ΓM θ(δw) M̄ dΓ                    ->  ∫θₙMₙₙdΓ(aʷ, f)
#
# and the penalty ∫VgdΓ closes the constant-moment mode for q = 0, exactly as
# in circle_rkgsi.jl and annular_rkgsi.jl.  Nothing is imposed on Γ_θ = ∅,
# Γ_V = ∅ and c_P = ∅.
#
# Mesh: regular (equilateral) triangular lattice, written directly as a Gmsh
# 2.2 file (`write_triangle_mesh`, no Gmsh meshing involved).  Every side is
# divided into `ndiv` parts and the three families of lines parallel to the
# sides are drawn, i.e. the integer barycentric lattice
# λ = (p,q,r)/ndiv with p+q+r = ndiv.  This gives (ndiv+1)(ndiv+2)/2 nodes and
# ndiv² equilateral cells of side h = 2a/(√3 ndiv), every cell counter-clockwise,
# so the mesh normals returned by `fill_normal!` are the outward normals listed
# above.  The three sides are one physical group "Γˢ" (three entities, one per
# side), and all cell edges are written again into "Γ" in cell order, which is
# what the Γ_C terms and getPiecewiseBoundaryElements expect.  Gmsh's
# transfinite mesh of a three-sided surface is *not* used: it gives a
# non-uniform triangulation, not the regular lattice.
#
# Run from the project root:
#
#     julia program/triangle_rkgsi.jl [p] [q] [ndiv]
#     julia program/triangle_rkgsi.jl sweep [p] [tag]
#     julia program/triangle_rkgsi.jl mesh
#     julia program/triangle_rkgsi.jl check
#
# The CSV results always go to program/results/ and follow the naming rule of
# circle_rkgsi.jl, `triangle_rkgsi_<yyyymmdd_HHMMSS>[_<tag>]`:
#
#     triangle_rkgsi_<stamp>[_<tag>].csv          raw errors
#     triangle_rkgsi_<stamp>[_<tag>]_rates.csv    convergence rates
#     triangle_rkgsi_<stamp>[_<tag>]_config.csv   run configuration
# ---------------------------------------------------------------------------

ENV["KMP_DUPLICATE_LIB_OK"] = "TRUE"

using ApproxOperator
import ApproxOperator: get𝑛𝑝
import ApproxOperator.GmshImport:
    getPhysicalGroups, get𝑿ᵢ, getElements,
    getPiecewiseElements, getPiecewiseBoundaryElements
import ApproxOperator.KirchhoffPlate:
    ∫MC⁻¹MdΩ, ∫∇²MwdΩ,
    ∫VwdΓ, ∫VgdΓ, ∫MθdΓ, wP, ∫θₙMₙₙdΓ, ∫wqdΩ,
    L₂, H₁, Hₑ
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
# Problem parameters (triangle.tex)
# ---------------------------------------------------------------------------
const a        = 10.0        # geometrical parameter of the exact solution
const D        = 1.0         # bending rigidity D̄
const ν        = 0.3         # Poisson ratio
const q̄₀      = 1.0         # uniform transverse load q̄
const post_order = 12

# Vertices and outward normals of the three edges, as listed in the header.
const A_vertex = ( 2.0*a/3.0,  0.0 )
const B_vertex = ( -a/3.0,     a/sqrt(3.0) )
const C_vertex = ( -a/3.0,    -a/sqrt(3.0) )
const n_Γ₁ = ( -1.0, 0.0 )
const n_Γ₂ = ( 0.5, -0.5*sqrt(3.0) )
const n_Γ₃ = ( 0.5,  0.5*sqrt(3.0) )

const n_edges = ((:Γ₁, B_vertex, C_vertex, n_Γ₁),
                 (:Γ₂, C_vertex, A_vertex, n_Γ₂),
                 (:Γ₃, A_vertex, B_vertex, n_Γ₃))

# ---------------------------------------------------------------------------
# Exact solution, generated from the coefficients of the polynomial
# ---------------------------------------------------------------------------
# Coefficients C[i+1,j+1] of xⁱ yʲ.
function polymul(P::AbstractMatrix{Float64}, Q::AbstractMatrix{Float64})
    R = zeros(Float64, size(P, 1) + size(Q, 1) - 1,
                      size(P, 2) + size(Q, 2) - 1)
    for i in axes(P, 1), j in axes(P, 2)
        P[i, j] == 0.0 && continue
        for k in axes(Q, 1), l in axes(Q, 2)
            R[i + k - 1, j + l - 1] += P[i, j]*Q[k, l]
        end
    end
    return R
end

# w = q̄/(64 a D̄) w₁ w₂ with
#     w₁ = x³ - 3xy² - a(x² + y²) + 4a³/27,   w₂ = 4a²/9 - x² - y²
function exact_coefficients()
    w₁ = zeros(Float64, 4, 3)
    w₁[4, 1] =  1.0             # x³
    w₁[2, 3] = -3.0             # -3xy²
    w₁[3, 1] = -a               # -a x²
    w₁[1, 3] = -a               # -a y²
    w₁[1, 1] =  4.0*a^3/27.0    # 4a³/27
    w₂ = zeros(Float64, 3, 3)
    w₂[1, 1] =  4.0*a^2/9.0     # 4a²/9
    w₂[3, 1] = -1.0             # -x²
    w₂[1, 3] = -1.0             # -y²
    return (q̄₀/(64.0*a*D))*polymul(w₁, w₂)
end

const Cw = exact_coefficients()

# ∂^{p+q}w/∂x^p∂y^q of the polynomial with coefficient matrix C.
function ∂w(C, x, y, p::Int, q::Int)
    s = 0.0
    for i in p:size(C, 1)-1, j in q:size(C, 2)-1
        c = C[i+1, j+1]
        c == 0.0 && continue
        s += c*prod((i - p + 1):i; init = 1.0)*prod((j - q + 1):j; init = 1.0)*
             x^(i - p)*y^(j - q)
    end
    return s
end

w(x, y, z)   = ∂w(Cw, x, y, 0, 0)
w₁(x, y, z)  = ∂w(Cw, x, y, 1, 0)
w₂(x, y, z)  = ∂w(Cw, x, y, 0, 1)
w₁₁(x, y, z) = ∂w(Cw, x, y, 2, 0)
w₁₂(x, y, z) = ∂w(Cw, x, y, 1, 1)
w₂₂(x, y, z) = ∂w(Cw, x, y, 0, 2)

# Third and fourth derivatives; the load follows from D̄ w,_{iijj} = q̄.
w₁₁₁(x, y) = ∂w(Cw, x, y, 3, 0)
w₁₁₂(x, y) = ∂w(Cw, x, y, 2, 1)
w₁₂₂(x, y) = ∂w(Cw, x, y, 1, 2)
w₂₂₂(x, y) = ∂w(Cw, x, y, 0, 3)
w₁₁₁₁(x, y) = ∂w(Cw, x, y, 4, 0)
w₁₁₂₂(x, y) = ∂w(Cw, x, y, 2, 2)
w₂₂₂₂(x, y) = ∂w(Cw, x, y, 0, 4)

q̄(x, y, z) = D*(w₁₁₁₁(x, y) + 2.0*w₁₁₂₂(x, y) + w₂₂₂₂(x, y))

# Exact bending moments and the normal bending moment M̄ = Mₙ(w) of the
# natural boundary Γ_M.  For this solution M̄ ≡ 0 on the three edges (see
# Eq. (triangle_edge1) of triangle.tex), but the exact value is prescribed.
M₁₁(x, y, z) = -D*(w₁₁(x, y, z) + ν*w₂₂(x, y, z))
M₂₂(x, y, z) = -D*(ν*w₁₁(x, y, z) + w₂₂(x, y, z))
M₁₂(x, y, z) = -D*(1.0 - ν)*w₁₂(x, y, z)

M̄(x, y, z, n₁, n₂) = M₁₁(x, y, z)*n₁^2 + M₂₂(x, y, z)*n₂^2 +
                      2.0*M₁₂(x, y, z)*n₁*n₂

# 5-point Gauss-Lobatto, including endpoints for the corner terms.
const wq = [1.0/10.0, 49.0/90.0, 32.0/45.0, 49.0/90.0, 1.0/10.0]
const GL5 = (Float64[
    -1.0, 0.0, 0.0,
    -sqrt(3.0/7.0), 0.0, 0.0,
     0.0, 0.0, 0.0,
     sqrt(3.0/7.0), 0.0, 0.0,
     1.0, 0.0, 0.0,
], wq)

# ---------------------------------------------------------------------------
# Consistency check of the exact-solution data, no mesh needed
# ---------------------------------------------------------------------------
# The load must come back as the constant q̄₀, and w and M̄ must vanish on the
# three edges.  `julia program/triangle_rkgsi.jl check` runs this alone.
function check_exact_solution(verbose::Bool = true)
    pts = ((0.0, 0.0), (0.4*a, 0.0), (-0.25*a, 0.2*a),
           (0.3*a, -0.15*a), (-0.3*a, 0.05*a))
    e_q = maximum(abs(q̄(x, y, 0.0) - q̄₀)/abs(q̄₀) for (x, y) in pts)

    e_w = 0.0
    e_M = 0.0
    for (_, pstart, pend, nn) in n_edges, t in range(0.0, 1.0; length = 7)
        x = (1.0 - t)*pstart[1] + t*pend[1]
        y = (1.0 - t)*pstart[2] + t*pend[2]
        e_w = max(e_w, abs(w(x, y, 0.0)))
        e_M = max(e_M, abs(M̄(x, y, 0.0, nn[1], nn[2])))
    end
    e_w /= max(abs(q̄₀*a^4/D), 1.0)
    e_M /= max(abs(q̄₀*a^2), 1.0)

    if verbose
        @printf("exact-solution check (a = %g, D = %g, nu = %g, q = %g):\n",
                a, D, ν, q̄₀)
        @printf("  |q̄(x,y) - q̄₀| / q̄₀                       = %.3e\n", e_q)
        @printf("  max |w| / (q̄₀ a⁴/D̄) on Γ                  = %.3e\n", e_w)
        @printf("  max |Mₙ(w)| / (q̄₀ a²) on Γ                = %.3e\n", e_M)
        @printf("  corner force P(w) = -[Mₙₛ(w)]              = 0 (exact)\n")
        pass = e_q < 1.0e-12 && e_w < 1.0e-12 && e_M < 1.0e-12
        @printf("  %s\n", pass ? "PASS" : "FAIL")
    end
    return (; e_q, e_w, e_M)
end

# ---------------------------------------------------------------------------
# Mesh: regular (equilateral) triangular lattice
# ---------------------------------------------------------------------------
const mshdir = joinpath(@__DIR__, "msh")

const BASE_NDIV = 5

# The lattice is written directly for any ndiv >= 2; the sweep uses the four
# nested values ndiv = 5, 10, 20, 40.  The name carries `lattice` so that a mesh
# written by an earlier generator (the non-uniform transfinite triangulation)
# can never be picked up again.
meshfile(ndiv::Int) = joinpath(mshdir, "triangle_lattice_n$(ndiv).msh")

# Barycentric integer coordinates (p,q,r), p + q + r = ndiv, of the lattice:
# node(p,q,r) = (p A + q B + r C)/ndiv.  The three sides are therefore
#
#     Γ₁ : 3x + a = 0            B -> C,   p = 0
#     Γ₂ : 3x - 3√3 y - 2a = 0   C -> A,   q = 0
#     Γ₃ : 3x + 3√3 y - 2a = 0   A -> B,   r = 0
#
# and the counter-clockwise triangle A -> B -> C -> A is the outermost layer of
# "up" triangles, so the whole lattice is oriented counter-clockwise.
#
# Elements of the Gmsh 2.2 file:
#     1 (line)     : Γˢ, physical 1, elementary 1/2/3 (one per side)
#     1 (line)     : Γ, physical 2, elementary 4 (all cell edges, cell order)
#     2 (triangle) : Ω, physical 3, elementary 5
function write_triangle_mesh(file::String, ndiv::Int)
    ndiv >= 2 || error("ndiv must be at least 2")

    # --- nodes ------------------------------------------------------------
    xyz  = NTuple{3,Float64}[]
    bary = NTuple{3,Int}[]
    id   = Dict{NTuple{3,Int},Int}()
    for p in ndiv:-1:0, q in (ndiv - p):-1:0
        r = ndiv - p - q
        x = (p*A_vertex[1] + q*B_vertex[1] + r*C_vertex[1])/ndiv
        y = (p*A_vertex[2] + q*B_vertex[2] + r*C_vertex[2])/ndiv
        push!(xyz, (x, y, 0.0))
        push!(bary, (p, q, r))
        id[(p, q, r)] = length(xyz)
    end

    # --- triangles, all counter-clockwise ---------------------------------
    # up   : (p+1,q,r), (p,q+1,r), (p,q,r+1)    p+q+r = ndiv-1
    # down : (p+1,q+1,r), (p,q+1,r+1), (p+1,q,r+1)  p+q+r = ndiv-2
    tris = NTuple{3,Int}[]
    for p in (ndiv - 1):-1:0, q in (ndiv - 1 - p):-1:0
        r = ndiv - 1 - p - q
        push!(tris, (id[(p + 1, q, r)], id[(p, q + 1, r)], id[(p, q, r + 1)]))
    end
    for p in (ndiv - 2):-1:0, q in (ndiv - 2 - p):-1:0
        r = ndiv - 2 - p - q
        push!(tris, (id[(p + 1, q + 1, r)], id[(p, q + 1, r + 1)],
                     id[(p + 1, q, r + 1)]))
    end

    # --- cell edges and the three sides -----------------------------------
    # Every edge is taken from the counter-clockwise cell that owns it, so the
    # cell edges of Γ and the edges of Γˢ have identical node ordering; the
    # cell-boundary data are matched by that ordering in `getElements`.
    edges = NTuple{2,Int}[]
    sides = (NTuple{2,Int}[], NTuple{2,Int}[], NTuple{2,Int}[])
    area  = (flat = 0.0, min = Inf)
    for (v₁, v₂, v₃) in tris
        for (u, v) in ((v₁, v₂), (v₂, v₃), (v₃, v₁))
            push!(edges, (u, v))
            pᵤ, qᵤ, rᵤ = bary[u]
            pᵥ, qᵥ, rᵥ = bary[v]
            if pᵤ == 0 && pᵥ == 0
                push!(sides[1], (u, v))
            elseif qᵤ == 0 && qᵥ == 0
                push!(sides[2], (u, v))
            elseif rᵤ == 0 && rᵥ == 0
                push!(sides[3], (u, v))
            end
        end
        x₁, y₁, _ = xyz[v₁]
        x₂, y₂, _ = xyz[v₂]
        x₃, y₃, _ = xyz[v₃]
        s = 0.5*((x₂ - x₁)*(y₃ - y₁) - (x₃ - x₁)*(y₂ - y₁))
        area = (flat = area.flat + s, min = min(area.min, s))
    end
    length(tris) == ndiv^2 || error("expected ndiv² cells, got $(length(tris))")
    all(length(sd) == ndiv for sd in sides) ||
        error("expected ndiv boundary edges per side")
    # Every cell is equilateral and counter-clockwise: the same positive area.
    area.min > 0.0 || error("a cell is not counter-clockwise")
    abs(area.flat - a^2/sqrt(3.0)) <= 1.0e-10*a^2/sqrt(3.0) ||
        error("the cells do not cover the triangle exactly")

    # --- Gmsh 2.2 file ----------------------------------------------------
    nlines = 3*ndiv + length(edges)
    open(file, "w") do io
        println(io, "\$MeshFormat")
        println(io, "2.2 0 8")
        println(io, "\$EndMeshFormat")
        println(io, "\$PhysicalNames")
        println(io, 3)
        println(io, "1 1 \"Γˢ\"")
        println(io, "1 2 \"Γ\"")
        println(io, "2 3 \"Ω\"")
        println(io, "\$EndPhysicalNames")
        println(io, "\$Nodes")
        println(io, length(xyz))
        for (i, (x, y, z)) in enumerate(xyz)
            println(io, string(i, " ", x, " ", y, " ", z))
        end
        println(io, "\$EndNodes")
        println(io, "\$Elements")
        println(io, nlines + length(tris))
        k = 0
        for (s, tag) in enumerate((1, 2, 3)), (u, v) in sides[s]
            k += 1
            println(io, string(k, " 1 2 1 ", tag, " ", u, " ", v))
        end
        for (u, v) in edges
            k += 1
            println(io, string(k, " 1 2 2 4 ", u, " ", v))
        end
        for (v₁, v₂, v₃) in tris
            k += 1
            println(io, string(k, " 2 2 3 5 ", v₁, " ", v₂, " ", v₃))
        end
        println(io, "\$EndElements")
    end
    return file
end

function ensure_mesh(ndiv::Int)
    mkpath(mshdir)
    file = meshfile(ndiv)
    # The file must be a lattice file written by `write_triangle_mesh`; anything
    # else (a file left over by another generator) is rewritten.
    ok = isfile(file) &&
         startswith(read(file, String), "\$MeshFormat\n2.2 0 8")
    ok || write_triangle_mesh(file, ndiv)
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

# Support radius = support_ratio(p) * h, isotropic (`:○` kernel, `:s` data).
# The ratios 2.5, 3.5 and 4.5 are the ones chosen for this benchmark and are
# shared with triangle_gauss.jl; note that only 1/6 of the support disk lies
# inside a 60-degree corner, i.e. a ratio c leaves about (π/6) c² = 0.52 c²
# nodes there.  Enlarge them if the RK moment matrix turns out to be singular
# at the corner nodes.
function support_ratio(p::Int)
    return p == 2 ? 2.5 : p == 3 ? 3.5 : 4.5
end

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
function run_case(p::Int, q::Int, ndiv::Int)
    p in (2, 3, 4) || error("p must be 2, 3 or 4")
    q in (0, 1, 2) || error("q must be 0, 1 or 2")
    ndiv > 1        || error("ndiv must be larger than one")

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

    # Equivalent element size: the ndiv² lattice cells are equilateral with
    # side 2a/(√3 ndiv), so h = √(4 A_total/(√3 nₑ)) is that side length.
    elements_m = getPiecewiseElements(entities["Ω"], mtype(q), order)
    nₑ = length(elements_m)
    A_total = a^2/sqrt(3.0)
    h = sqrt(4.0*A_total/(sqrt(3.0)*nₑ))

    support = support_ratio(p)*h
    αw = 1.0e3 * D / h^3
    push!(nodes, :s => fill(support, nʷ))

    # --- domain -----------------------------------------------------------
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

    # --- simply supported edges Γˢ: Γ_w ∩ Γ_M -----------------------------
    # w = w̄ is the natural condition of the mixed formulation on Γ_w, M̄ = Mₙ(w)
    # the natural condition of the w-equation on Γ_M, and the corner term at
    # c_w carries w̄.  The rotation is free (Γ_θ = ∅), and no corner force is
    # prescribed (c_P = ∅).
    Γ_w_elems = Any[]
    for tag in entities["Γˢ"].second
        Γw = getElements(nodes, 1 => [tag], wtype(p), GL5, sp; normal = true)
        Γm = getElements(1 => [tag], entities["Γ"], elements_Γ_m)
        # `getElements(dimTag1, dimTag2, elms)` matches the curve elements with
        # the cell edges by identical node ordering, so a mismatch would drop
        # the boundary data silently.
        length(Γm) == length(Γw) ||
            error("the edge $tag does not match the cell edges of Γ")
        prescribe!(Γw, :w => w, :g => w, :M => M̄)
        set∇𝝭!(Γw)
        (∫VwdΓ => (Γm, Γw))(kᵐʷ, fᵐ)
        (wP    => (Γm, Γw))(kᵐʷ, fᵐ)
        (∫θₙMₙₙdΓ => Γw)(fʷ)
        push!(Γ_w_elems, Γw)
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

    return (; p, q, ndiv, h, nʷ, nₑ, nM,
            n_moment_dofs = 3*nᵐ,
            L2, H1, H2 = He, He)
end

# ---------------------------------------------------------------------------
# Sweep / CSV output (timestamped, refuses to overwrite)
# ---------------------------------------------------------------------------
const SWEEP_PS = (2, 3, 4)
# Only q = p - 2 is tested, as required for the RKGSI moment field; see
# `run_sweep`.
# Four nested meshes, ndiv = 5, 10, 20 and 40 divisions per side.  The ratio of
# two consecutive meshes is exactly 2, so h = 2a/(√3 ndiv) is halved at every
# refinement and the points are equally spaced on the log10 h axis.
const SWEEP_NDIVS = (BASE_NDIV*2^0, BASE_NDIV*2^1,
                     BASE_NDIV*2^2, BASE_NDIV*2^3)

function timestamp()
    return Dates.format(now(), "yyyymmdd_HHMMSS")
end

function default_outbase()
    return joinpath(@__DIR__, "results", "triangle_rkgsi_" * timestamp())
end

# Optional run label, e.g. `sweep 3 p3`, appended to the timestamped name.
function tagged_outbase(tag::AbstractString)
    occursin(r"[\\/]", tag) &&
        error("the run tag must not contain a path separator: $tag")
    return default_outbase() * "_" * tag
end

# Every result file is forced into program/results/ and carries the
# `triangle_rkgsi_` prefix, so that a command-line argument can never drop a CSV
# somewhere else (e.g. `program/0.csv`) nor break the naming rule of
# circle_rkgsi.jl.
function normalise_outbase(outbase::AbstractString)
    name = basename(outbase)
    startswith(name, "triangle_rkgsi_") || (name = "triangle_rkgsi_" * name)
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
               rate_1_2 = r1, rate_2_3 = r2, rate_3_4 = r3, rate_all = ra)

    config = (
        item = ["method", "domain", "mesh", "boundary conditions",
                "mesh spacing", "a", "inradius", "D", "nu", "q0",
                "exact solution", "q definition", "error norm", "support"],
        value = ["RKGSI (mixed HR), full triangle",
                 "equilateral triangle, Γ₁: 3x+a=0, Γ₂: 3x-3√3y-2a=0, " *
                 "Γ₃: 3x+3√3y-2a=0",
                 "regular (equilateral) triangular lattice, ndiv divisions " *
                 "per side, ndiv² cells of side h = 2a/(√3 ndiv)",
                 "simply supported: Γ_w = Γ_M = Γ, Γ_θ = Γ_V = empty, " *
                 "c_w = c, c_P = empty; w=0 and M̄=Mₙ(w) prescribed, " *
                 "θₙ free, P(w) = -[Mₙₛ] = 0 at the corners",
                 "uniform, equilateral cells of side h",
                 string(a), string(a/3.0), string(D), string(ν),
                 string(q̄₀),
                 "w = q̄/(64aD̄)(x³-3xy²-a(x²+y²)+4a³/27)(4a²/9-x²-y²)",
                 "q = piecewise moment degree; integration order = order(p)",
                 "H2 = He = relative energy norm of w - w^h",
                 "p=2: 2.5 h; p=3: 3.5 h; p=4: 4.5 h"],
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
        @printf("running p = %d, q = %d, ndiv = %d (ndiv² = %d cells) ...\n",
                p, q, ndiv, ndiv^2)
        flush(stdout)
        r = try
            run_case(p, q, ndiv)
        catch err
            @warn "run failed" p q ndiv exception = err
            nothing
        end
        if r === nothing
            push!(rows, (; p, q, ndiv, h = "", nʷ = 0, nₑ = 0,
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

    if get(ARGS, 1, "") == "check"
        check_exact_solution()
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
    check_exact_solution(false)
    r = run_case(p, q, ndiv)
    @printf("Simply supported equilateral triangular plate (uniform load q̄):\n")
    @printf("  p = %d, q = %d, ndiv = %d (ndiv² = %d cells)\n",
            r.p, r.q, r.ndiv, r.nₑ)
    @printf("  nodes = %d, cells = %d, M dofs = %d\n", r.nʷ, r.nₑ, r.n_moment_dofs)
    @printf("  L2 = %.6e\n", r.L2)
    @printf("  H1 = %.6e\n", r.H1)
    @printf("  H2 = %.6e   (He)\n", r.He)
end

main()
