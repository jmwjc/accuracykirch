# ---------------------------------------------------------------------------
# triangle_gauss.jl
#
# Simply supported equilateral triangular plate under a uniform transverse
# load, solved with the standard Galerkin meshfree formulation using Gauss
# integration and Nitsche's method for the essential condition w = 0.
#
# This is the Gauss-integration counterpart of triangle_rkgsi.jl:
#   * same geometry, material, exact solution and mesh;
#   * same RK approximation (`:○` kernel, `:s` data) and support sizes;
#   * no independent moment field and no mixed system;
#   * w = 0 on Γ is enforced by Nitsche's method, while Mₙ = 0 is the natural
#     condition of the Galerkin weak form and needs no operator.
#
# Geometry (triangle.tex, Eqs. (triangle_edges)--(triangle_corners)):
#
#     Γ₁ : 3x + a = 0                 (between B and C),  n = ( -1, 0 )
#     Γ₂ : 3x - 3√3 y - 2a = 0        (between C and A),  n = ( 1/2, -√3/2 )
#     Γ₃ : 3x + 3√3 y - 2a = 0        (between A and B),  n = ( 1/2,  √3/2 )
#
#     A = ( 2a/3, 0 ),  B = ( -a/3, a/√3 ),  C = ( -a/3, -a/√3 )
#     inradius a/3, circumradius 2a/3, area a²/√3, side 2a/√3
#
# Exact solution (Eq. (triangle_exact)):
#
#     w = q̄/(64 a D̄) ( x³ - 3xy² - a(x² + y²) + 4a³/27 )( 4a²/9 - x² - y² )
#
# Boundary conditions (Eq. (triangle_bc) of triangle.tex): the plate is simply
# supported on all three edges, so Γ_w = Γ_M = Γ, Γ_θ = Γ_V = ∅, c_w = c and
# c_P = ∅.  The w = 0 essential condition is imposed weakly, in the symmetric
# Nitsche form
#
#     -∫Γ V(δw) w dΓ + ∫Γ V(δw) w̄ dΓ + α ∫Γ δw w dΓ - ∫Γ δw w̄ dΓ  ->  ∫VgdΓ
#     -[Mₙₛ(δw)] w + [Mₙₛ(δw)] w̄ + βc w δw - βc w̄ δw |_{c}        ->  ΔMₙₛg
#
# with V(w) = -D̄[w,_{iin} + (1-ν)(w_{,ns})_{,s}], α = β1 = 1e3 D̄/h³ and
# βc = 1e3 D̄/h², exactly as in sinusoidal_gauss.jl.  M̄ = Mₙ(w) ≡ 0 for this
# solution, and Mₙ = 0 is natural, so no M̄ data are needed.
#
# Mesh: the regular (equilateral) triangular lattice of triangle_rkgsi.jl, with
# the same file name: ndiv divisions per side, ndiv² equilateral cells of side
# h = 2a/(√3 ndiv), and the same physical groups "Γˢ" (three sides), "Γ" (all
# cell edges) and "Ω".
#
# Run from the project root:
#
#     julia program/triangle_gauss.jl [p] [ndiv] [order]
#     julia program/triangle_gauss.jl sweep [p] [tag]
#     julia program/triangle_gauss.jl mesh
#     julia program/triangle_gauss.jl check
#
# `order` is the Gmsh quadrature order of the domain integration (default
# p = 2, 3, 4 -> 2, 3, 4); it is the knob of the integration-consistency study,
# the boundary and corner terms always use the same rules as
# sinusoidal_gauss.jl.
#
# The CSV results always go to program/results/ and follow the naming rule of
# circle_rkgsi.jl, `triangle_gauss_<yyyymmdd_HHMMSS>[_<tag>]`:
#
#     triangle_gauss_<stamp>[_<tag>].csv          raw errors
#     triangle_gauss_<stamp>[_<tag>]_rates.csv    convergence rates
#     triangle_gauss_<stamp>[_<tag>]_config.csv   run configuration
#
# The raw CSV carries a `method` column, so program/plot_triangle.py labels the
# curves of this file with "Gauss" instead of "RKGSI".
# ---------------------------------------------------------------------------

ENV["KMP_DUPLICATE_LIB_OK"] = "TRUE"

using ApproxOperator
import ApproxOperator.GmshImport:
    getPhysicalGroups, get𝑿ᵢ, getElements
import ApproxOperator.KirchhoffPlate:
    ∫κᵢⱼMᵢⱼdΩ, ∫wqdΩ,
    ∫VgdΓ, ΔMₙₛg,
    L₂, H₁, Hₑ
import Gmsh: gmsh

using LinearAlgebra
using Printf
using Dates

# ---------------------------------------------------------------------------
# Problem parameters (triangle.tex)
# ---------------------------------------------------------------------------
const a        = 10.0        # geometrical parameter of the exact solution
const D        = 1.0         # bending rigidity D̄
const ν        = 0.3         # Poisson ratio
const q̄₀      = 1.0         # uniform transverse load q̄
const post_order = 12

const β1factor = 1.0e3       # β1 = factor * D / h^3
const βcfactor = 1.0e3       # βc = factor * D / h^2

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
# (identical to triangle_rkgsi.jl)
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

w₁₁₁₁(x, y) = ∂w(Cw, x, y, 4, 0)
w₁₁₂₂(x, y) = ∂w(Cw, x, y, 2, 2)
w₂₂₂₂(x, y) = ∂w(Cw, x, y, 0, 4)

q̄(x, y, z) = D*(w₁₁₁₁(x, y) + 2.0*w₁₁₂₂(x, y) + w₂₂₂₂(x, y))

# Exact bending moments; M̄ = Mₙ(w) ≡ 0 on the three edges, which is the natural
# condition of the Galerkin weak form here.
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
        @printf("  |q̄(x,y) - q̄₀| / q̄₀                        = %.3e\n", e_q)
        @printf("  max |w| / (q̄₀ a⁴/D̄) on Γ                  = %.3e\n", e_w)
        @printf("  max |Mₙ(w)| / (q̄₀ a²) on Γ                = %.3e\n", e_M)
        pass = e_q < 1.0e-12 && e_w < 1.0e-12 && e_M < 1.0e-12
        @printf("  %s\n", pass ? "PASS" : "FAIL")
    end
    return (; e_q, e_w, e_M)
end

# ---------------------------------------------------------------------------
# Mesh: regular (equilateral) triangular lattice
# ---------------------------------------------------------------------------
# Identical to write_triangle_mesh of triangle_rkgsi.jl (same file name, same
# physical groups); keep the two in sync.
const mshdir = joinpath(@__DIR__, "msh")

const BASE_NDIV = 5

meshfile(ndiv::Int) = joinpath(mshdir, "triangle_lattice_n$(ndiv).msh")

function write_triangle_mesh(file::String, ndiv::Int)
    ndiv >= 2 || error("ndiv must be at least 2")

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

    edges = NTuple{2,Int}[]
    sides = (NTuple{2,Int}[], NTuple{2,Int}[], NTuple{2,Int}[])
    for (v₁, v₂, v₃) in tris, (u, v) in ((v₁, v₂), (v₂, v₃), (v₃, v₁))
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
    length(tris) == ndiv^2 || error("expected ndiv² cells, got $(length(tris))")
    all(length(sd) == ndiv for sd in sides) ||
        error("expected ndiv boundary edges per side")

    mkpath(dirname(file))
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
        println(io, 3*ndiv + length(edges) + length(tris))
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
    ok = isfile(file) &&
         startswith(read(file, String), "\$MeshFormat\n2.2 0 8")
    ok || write_triangle_mesh(file, ndiv)
    return file
end

# ---------------------------------------------------------------------------
# Approximation and boundary data
# ---------------------------------------------------------------------------
function wtype(p::Int)
    return p == 2 ? ReproducingKernel{:Quadratic2D,:○,:QuinticSpline} :
           p == 3 ? ReproducingKernel{:Cubic2D,:○,:QuinticSpline} :
                    ReproducingKernel{:Quartic2D,:○,:QuinticSpline}
end

# Same support sizes as triangle_rkgsi.jl (see the comment there: only 1/6 of
# the support disk lies inside a 60-degree corner).
function support_ratio(p::Int)
    return p == 2 ? 2.5 : p == 3 ? 3.5 : 4.5
end

# Gmsh quadrature order of the domain integration.
function default_order(p::Int)
    return p
end

# Fill the corner-jump coefficients expected by KirchhoffPlate.ΔMₙₛg, as in
# sinusoidal_gauss.jl (getElements with delta = true provides ξ.Δ only).
function add_corner_delta!(Γ)
    isempty(Γ) && return Γ
    data = getfield(Γ[1].𝓖[1], :data)
    data[:Δn₁s₁] = (1, Float64[])
    data[:Δn₁s₂n₂s₁] = (1, Float64[])
    data[:Δn₂s₂] = (1, Float64[])
    for ξ in Γ[1].𝓖
        Δ = ξ.Δ
        n₁ = ξ.n₁; n₂ = ξ.n₂
        s₁ = -n₂; s₂ = n₁
        push!(data[:Δn₁s₁][2], Δ*n₁*s₁)
        push!(data[:Δn₁s₂n₂s₁][2], Δ*(n₁*s₂ + n₂*s₁))
        push!(data[:Δn₂s₂][2], Δ*n₂*s₂)
    end
    return Γ
end

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
function run_case(p::Int, ndiv::Int, order::Int = default_order(p))
    p in (2, 3, 4) || error("p must be 2, 3 or 4")
    ndiv > 1       || error("ndiv must be larger than one")
    order > 0      || error("order must be positive")

    file = meshfile(ndiv)
    isfile(file) || error("mesh not found: $file; call ensure_mesh($ndiv) first")

    gmsh.initialize()
    gmsh.open(file)
    entities = getPhysicalGroups()
    nodes = get𝑿ᵢ()

    x, y, z = nodes.x, nodes.y, nodes.z
    nʷ = length(nodes)

    # Equilateral cells of side h.
    h = 2.0*a/sqrt(3.0)/ndiv
    support = support_ratio(p)*h
    push!(nodes, :s => fill(support, nʷ))

    sp = RegularGrid(x, y, z; n = 3, γ = 5)

    # --- domain: Gauss integration ---------------------------------------
    elements = getElements(nodes, entities["Ω"], wtype(p), order, sp)
    prescribe!(elements, :q => q̄)
    set∇²𝝭!(elements)

    k = zeros(nʷ, nʷ)
    f = zeros(nʷ)

    (∫κᵢⱼMᵢⱼdΩ => elements)(k; D = D, ν = ν)
    (∫wqdΩ       => elements)(f)

    # --- simply supported edges Γˢ: Nitsche for w = 0 ---------------------
    # Mₙ = M̄ = 0 is the natural condition of the Galerkin weak form, so only the
    # essential condition w = w̄ = 0 is imposed, weakly.
    β1 = β1factor * D / h^3
    βc = βcfactor * D / h^2

    for tag in entities["Γˢ"].second
        Γ = getElements(nodes, 1 => [tag], wtype(p), order, sp; normal = true)
        prescribe!(Γ, :g => w)
        set∇̂³𝝭!(Γ)
        (∫VgdΓ => Γ)(k, f; D = D, ν = ν, α = β1)

        # corner (point) term of the Nitsche form, weighted by ξ.Δ so that the
        # two edges meeting at a corner give the jump [Mₙₛ] once.
        Γc = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                         normal = true, delta = true)
        add_corner_delta!(Γc)
        prescribe!(Γc, :g => w)
        set∇²𝝭!(Γc)
        (ΔMₙₛg => Γc)(k, f; D = D, ν = ν, α = βc)
    end

    d = k \ f

    # --- errors -----------------------------------------------------------
    push!(nodes, :d => d)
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

    return (; p, ndiv, order, h, nʷ, L2, H1, H2 = He, He)
end

# ---------------------------------------------------------------------------
# Sweep / CSV output (timestamped, refuses to overwrite)
# ---------------------------------------------------------------------------
const SWEEP_PS = (2, 3, 4)
# Four nested meshes, ndiv = 5, 10, 20 and 40 divisions per side, the same
# ladder as triangle_rkgsi.jl, so the two lead to comparable rates.
const SWEEP_NDIVS = (BASE_NDIV*2^0, BASE_NDIV*2^1,
                     BASE_NDIV*2^2, BASE_NDIV*2^3)

const METHOD = "Gauss"

function timestamp()
    return Dates.format(now(), "yyyymmdd_HHMMSS")
end

function default_outbase()
    return joinpath(@__DIR__, "results", "triangle_gauss_" * timestamp())
end

function tagged_outbase(tag::AbstractString)
    occursin(r"[\\/]", tag) &&
        error("the run tag must not contain a path separator: $tag")
    return default_outbase() * "_" * tag
end

function normalise_outbase(outbase::AbstractString)
    name = basename(outbase)
    startswith(name, "triangle_gauss_") || (name = "triangle_gauss_" * name)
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

    finite(x) = x isa Real && isfinite(x)
    _finished(r) = finite(r.L2) && finite(r.H1) && finite(r.He)

    raw = (
        method = String[METHOD for r in rows],
        p = Int[r.p for r in rows],
        ndiv = Int[r.ndiv for r in rows],
        order = Int[r.order for r in rows],
        nodes = Int[r.nʷ for r in rows],
        cells = Int[r.ndiv^2 for r in rows],
        h = Any[r.h for r in rows],
        L2 = Any[r.L2 for r in rows], H1 = Any[r.H1 for r in rows],
        H2 = Any[r.H2 for r in rows], He = Any[r.He for r in rows],
        valid = String[_finished(r) ? "yes" : "no" for r in rows],
    )

    rate_p = Int[]; rate_norm = String[]
    r1 = Any[]; r2 = Any[]; r3 = Any[]; ra = Any[]
    for p in unique(r.p for r in rows)
        sub = sort([r for r in rows if r.p == p], by = r -> r.ndiv)
        length(sub) == 4 || continue
        ok = all(r -> r.L2 isa Real && r.H1 isa Real && r.He isa Real &&
                       r.h isa Real && r.h > 0 &&
                       isfinite(r.L2) && isfinite(r.H1) && isfinite(r.He) &&
                       r.L2 > 0 && r.H1 > 0 && r.He > 0, sub)
        for (name, key) in (("L2", :L2), ("H1", :H1), ("H2", :H2))
            push!(rate_p, p); push!(rate_norm, name)
            if ok
                vals = [getproperty(r, key) for r in sub]
                push!(r1, log(vals[1]/vals[2])/log(2.0))
                push!(r2, log(vals[2]/vals[3])/log(2.0))
                push!(r3, log(vals[3]/vals[4])/log(2.0))
                push!(ra, log(vals[1]/vals[4])/log(8.0))
            else
                for v in (r1, r2, r3, ra); push!(v, ""); end
            end
        end
    end

    rates = (; method = String[METHOD for _ in rate_p],
               p = rate_p, norm = rate_norm,
               rate_1_2 = r1, rate_2_3 = r2, rate_3_4 = r3, rate_all = ra)

    config = (
        item = ["method", "domain", "mesh", "boundary conditions",
                "mesh spacing", "a", "inradius", "D", "nu", "q0",
                "exact solution", "integration", "error norm", "support"],
        value = ["Gauss integration + Nitsche",
                 "equilateral triangle, Γ₁: 3x+a=0, Γ₂: 3x-3√3y-2a=0, " *
                 "Γ₃: 3x+3√3y-2a=0",
                 "regular (equilateral) triangular lattice, ndiv divisions " *
                 "per side, ndiv² cells of side h = 2a/(√3 ndiv)",
                 "simply supported: w = 0 enforced by Nitsche on Γ, " *
                 "Mₙ = 0 natural; θₙ free; c_P = empty",
                 "uniform, equilateral cells of side h",
                 string(a), string(a/3.0), string(D), string(ν),
                 string(q̄₀),
                 "w = q̄/(64aD̄)(x³-3xy²-a(x²+y²)+4a³/27)(4a²/9-x²-y²)",
                 "domain: Gmsh order = p (CLI override); boundary: order p; " *
                 "corner: Gauss-Lobatto 5",
                 "H2 = He = relative energy norm of w - w^h",
                 "p=2: 2.5 h; p=3: 3.5 h; p=4: 4.5 h (same as triangle_rkgsi.jl)"],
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
        @printf("running p = %d, ndiv = %d (ndiv² = %d cells, order = %d) ...\n",
                p, ndiv, ndiv^2, default_order(p))
        flush(stdout)
        r = try
            run_case(p, ndiv)
        catch err
            @warn "run failed" p ndiv exception = err
            nothing
        end
        if r === nothing
            push!(rows, (; p, ndiv, order = default_order(p), h = "", nʷ = 0,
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
    ndiv = parse(Int, get(ARGS, 2, "10"))
    order = parse(Int, get(ARGS, 3, string(default_order(p))))
    ensure_mesh(ndiv)
    check_exact_solution(false)
    r = run_case(p, ndiv, order)
    @printf("Simply supported equilateral triangular plate (Gauss + Nitsche):\n")
    @printf("  p = %d, ndiv = %d (ndiv² = %d cells), order = %d\n",
            r.p, r.ndiv, r.ndiv^2, r.order)
    @printf("  nodes = %d, h = %.6e, support = %.2f h\n",
            r.nʷ, r.h, support_ratio(r.p))
    @printf("  L2 = %.6e\n", r.L2)
    @printf("  H1 = %.6e\n", r.H1)
    @printf("  H2 = %.6e   (He, relative energy norm of w - wʰ)\n", r.He)
end

main()
