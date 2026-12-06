# ---------------------------------------------------------------------------
# annular_gauss.jl
#
# Quarter annular plate (annular_rkgsi.jl) solved with the standard Galerkin
# meshfree formulation, Gauss integration and Nitsche's method for the
# essential conditions.  This is the Gauss-integration counterpart of
# annular_rkgsi.jl, in the same spirit as sinusoidal_gauss.jl versus
# sinusoidal_rkgsi.jl:
#
#   * same mesh (program/msh/annular_quarter_tri_r<nr>_t<2nr>.msh), same RK
#     approximation and same node-by-node support sizes;
#   * no independent moment field and no mixed system;
#   * every boundary value is taken from the exact solution and evaluated with
#     the normal of the edge element (the chord), exactly as in annular_rkgsi.jl.
#
# Boundary conditions (Eq. (annular_quarter_bc) of annular.tex):
#
#   Γᵒ  (outer arc) : w = w̄ essential   -> Nitsche (∫VgdΓ, ΔMₙₛg)
#                     M̄ = Mₙ(w) natural -> nothing (it vanishes here)
#   Γˢˣ, Γˢʸ        : θₙ = θ̄ essential  -> Nitsche (∫MₙₙθdΓ)
#                     V̄ = V(w) natural  -> ∫wVdΓ  (it vanishes here)
#                     P̄ = -[Mₙₛ] at c_P -> wΔMₙₛ
#   Γⁱ  (inner arc) : V̄ = V(w) natural  -> ∫wVdΓ  (the line load)
#                     M̄ = Mₙ(w) natural -> nothing (it vanishes here)
#                     P̄ = -[Mₙₛ] at c_P -> wΔMₙₛ
#
# The corner force is a load of the Galerkin form, +δw P̄ at c_P, and is applied
# on every edge whose endpoint is a c_P corner, with the one-sided value taken
# from the exact solution and weighted by ξ.Δ, exactly as in annular_rkgsi.jl.
#
# The exact solution is the annular closed form of annular.tex, the load inside
# the annulus is q̄ ≡ 0, so ∫wqdΩ is not assembled.
#
# Usage:
#
#     julia program/annular_gauss.jl [p] [ndiv]
#     julia program/annular_gauss.jl sweep [p] [outbase]
#
#     p      RK degree 2, 3 or 4 (default 3)
#     ndiv   radial divisions 4, 8, 16 or 32 (default 8), nθ = 2 ndiv
#
# The mesh files are the ones written by `julia program/annular_rkgsi.jl mesh`.
# ---------------------------------------------------------------------------

ENV["KMP_DUPLICATE_LIB_OK"] = "TRUE"

using ApproxOperator
import ApproxOperator: AbstractElement
import ApproxOperator.GmshImport:
    getPhysicalGroups, get𝑿ᵢ, getElements
import ApproxOperator.KirchhoffPlate:
    ∫κᵢⱼMᵢⱼdΩ, ∫wVdΓ, ∫VgdΓ, ∫MₙₙθdΓ, ΔMₙₛg, wΔMₙₛ,
    L₂, H₁, Hₑ
import Gmsh: gmsh

using LinearAlgebra
using Printf
using Dates

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
const Rᵢ         = 1.0
const Rₒ         = 2.0
const D          = 1.0
const ν          = 0.3
const V̄          = 1.0
const post_order = 12

const β1factor = 1.0e3      # α_w on Γᵒ : β1 = factor D / h³
const β2factor = 1.0e3      # α_θ on Γˢ : β2 = factor D / h²
const βcfactor = 1.0e3      # corner penalty : βc = factor D / h²

# ---------------------------------------------------------------------------
# Exact solution (identical to annular_rkgsi.jl)
# ---------------------------------------------------------------------------
const βc     = log(Rᵢ/Rₒ)
const Ccoef  = V̄*Rₒ^2*Rᵢ/(4.0*D)
const Acoef  = (3.0 + ν)/(2.0*(1.0 + ν)) - Rᵢ^2/(Rₒ^2 - Rᵢ^2)*βc
const Bcoef  = 2.0*Rᵢ^2/(Rₒ^2 - Rᵢ^2)*(1.0 + ν)/(1.0 - ν)

r²(x, y) = x^2 + y^2
ρ(x, y)  = sqrt(r²(x, y))

f(r)  = (1.0 - r^2/Rₒ^2)*Acoef + (r^2/Rₒ^2)*log(r/Rₒ) + Bcoef*βc*log(r/Rₒ)
f₁(r) = r/Rₒ^2*(1.0 - 2.0*Acoef + 2.0*log(r/Rₒ)) + Bcoef*βc/r
f₂(r) = (3.0 - 2.0*Acoef + 2.0*log(r/Rₒ))/Rₒ^2 - Bcoef*βc/r^2

w(x, y)   = Ccoef*f(ρ(x, y))
w₁(x, y)  = Ccoef*f₁(ρ(x, y))*x/ρ(x, y)
w₂(x, y)  = Ccoef*f₁(ρ(x, y))*y/ρ(x, y)
w₁₁(x, y) = Ccoef*(f₂(ρ(x, y))*x^2/r²(x, y) + f₁(ρ(x, y))*y^2/ρ(x, y)^3)
w₂₂(x, y) = Ccoef*(f₂(ρ(x, y))*y^2/r²(x, y) + f₁(ρ(x, y))*x^2/ρ(x, y)^3)
w₁₂(x, y) = Ccoef*(f₂(ρ(x, y))*x*y/r²(x, y) - f₁(ρ(x, y))*x*y/ρ(x, y)^3)

# Third derivatives, needed by the equivalent shear force V(w).
Aᵣ(r)  = Ccoef*(f₂(r) - f₁(r)/r)
Aᵣ₁(r) = Ccoef*4.0*Bcoef*βc/r^3
Bᵣ(r)  = Ccoef*f₁(r)/r
Bᵣ₁(r) = Ccoef*(2.0/(Rₒ^2*r) - 2.0*Bcoef*βc/r^3)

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

# Normal rotation and equivalent shear force, with the normal of the edge
# element (the chord), as in annular_rkgsi.jl.
θ(x, y, z, n₁, n₂) = w₁(x, y)*n₁ + w₂(x, y)*n₂

function Vₙ(x, y, z, n₁, n₂)
    s₁ = -n₂
    s₂ = n₁
    return -D*((w₁₁₁(x, y) + w₁₂₂(x, y))*n₁ +
               (w₁₁₂(x, y) + w₂₂₂(x, y))*n₂ +
               (1.0 - ν)*(w₁₁₁(x, y)*n₁*s₁^2 + w₂₂₂(x, y)*n₂*s₂^2 +
                          w₁₁₂(x, y)*(2.0*n₁*s₁*s₂ + n₂*s₁^2) +
                          w₁₂₂(x, y)*(n₁*s₂^2 + 2.0*n₂*s₁*s₂)))
end

# Twisting moment Mₙₛ(w) = M_ij nᵢ sⱼ and its corner jump [Mₙₛ], i.e. the corner
# force P(w) = -[Mₙₛ], one-sided with the normal of the edge element that owns
# the corner; the sum over the two edges meeting there is the jump.  Used as the
# prescribed corner load P̄ = -[Mₙₛ] of the corners c_P.
M₁₁(x, y) = -D*(w₁₁(x, y) + ν*w₂₂(x, y))
M₂₂(x, y) = -D*(ν*w₁₁(x, y) + w₂₂(x, y))
M₁₂(x, y) = -D*(1.0 - ν)*w₁₂(x, y)

function Mₙₛ(x, y, z, n₁, n₂)
    s₁ = -n₂
    s₂ = n₁
    return M₁₁(x, y)*n₁*s₁ + M₂₂(x, y)*n₂*s₂ +
           M₁₂(x, y)*(n₁*s₂ + n₂*s₁)
end

ΔMₙₛ = Mₙₛ

# The natural data are prescribed with Vₙ, θ and ΔMₙₛ above, i.e. the exact
# solution evaluated with the normal of the edge element (the chord), exactly as
# in annular_rkgsi.jl.  No separate value is used on the two circular edges, so
# the two schemes apply the same boundary data.

# 5-point Gauss-Lobatto rule for the corner point term.
const wq = [1.0/10.0, 49.0/90.0, 32.0/45.0, 49.0/90.0, 1.0/10.0]
const GL5 = (Float64[
    -1.0, 0.0, 0.0,
    -sqrt(3.0/7.0), 0.0, 0.0,
     0.0, 0.0, 0.0,
     sqrt(3.0/7.0), 0.0, 0.0,
     1.0, 0.0, 0.0,
], wq)

# ---------------------------------------------------------------------------
# Mesh: the one written by annular_rkgsi.jl, file by file and cell by cell --
# the same .msh (annular_quarter_tri_r<nr>_t<2nr>.msh), the same nθ = 2 nr, the
# same cells, and the same equivalent element size h = √(4 A/(√3 nₑ)) with
# A = π(Rₒ² - Rᵢ²)/4 and nₑ the number of cells of Ω, so that the two schemes
# differ only in the integration scheme.
# ---------------------------------------------------------------------------
const mshdir = joinpath(@__DIR__, "msh")

nθ(ndiv::Int) = 2*ndiv

meshfile(ndiv::Int) =
    joinpath(mshdir, "annular_quarter_tri_r$(ndiv)_t$(nθ(ndiv)).msh")

function check_mesh(ndiv::Int)
    file = meshfile(ndiv)
    isfile(file) || error("mesh not found: $file\n" *
                          "run `julia program/annular_rkgsi.jl mesh` first")
    return file
end

# ---------------------------------------------------------------------------
# Approximation
# ---------------------------------------------------------------------------
function wtype(p::Int)
    return p == 2 ? ReproducingKernel{:Quadratic2D,:○,:QuinticSpline} :
           p == 3 ? ReproducingKernel{:Cubic2D,:○,:QuinticSpline} :
                    ReproducingKernel{:Quartic2D,:○,:QuinticSpline}
end

function support_ratio(p::Int)
    # Identical to annular_rkgsi.jl: the two schemes must use the same support
    # so that only the integration scheme differs.
    # return p == 2 ? 3.5 : p == 3 ? 4.5 : 5.5
    return p == 2 ? 2.5 : p == 3 ? 3.2 : 4.5
end

# Corner-jump coefficients expected by KirchhoffPlate.ΔMₙₛg.
function add_corner_delta!(Γ)
    isempty(Γ) && return Γ
    data = getfield(Γ[1].𝓖[1], :data)
    data[:Δn₁s₁] = (1, Float64[])
    data[:Δn₁s₂n₂s₁] = (1, Float64[])
    data[:Δn₂s₂] = (1, Float64[])
    for ξ in Γ[1].𝓖
        Δ = ξ.Δ
        n₁ = ξ.n₁
        n₂ = ξ.n₂
        s₁ = -n₂
        s₂ = n₁
        push!(data[:Δn₁s₁][2], Δ*n₁*s₁)
        push!(data[:Δn₁s₂n₂s₁][2], Δ*(n₁*s₂ + n₂*s₁))
        push!(data[:Δn₂s₂][2], Δ*n₂*s₂)
    end
    return Γ
end

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
function run_case(p::Int, ndiv::Int)
    p in (2, 3, 4) || error("p must be 2, 3 or 4")
    ndiv in (4, 8, 16, 32) || error("ndiv must be 4, 8, 16 or 32")

    file = check_mesh(ndiv)

    gmsh.initialize()
    gmsh.open(file)
    entities = getPhysicalGroups()
    nodes = get𝑿ᵢ()

    x, y, z = nodes.x, nodes.y, nodes.z
    nʷ = length(nodes)

    # Same support as annular_rkgsi.jl: node by node, following the local
    # nodal spacing d(r) = r Δθ of the graded mesh.
    Δθ = 0.5*π/nθ(ndiv)
    support(r) = support_ratio(p)*r*Δθ
    push!(nodes, :s => [support(hypot(x[i], y[i])) for i in 1:nʷ])

    sp = RegularGrid(x, y, z; n = 3, γ = 5)
    order = p == 2 ? 2 : p == 3 ? 3 : 4      # Gauss order, as in sinusoidal_gauss.jl

    # --- domain: Gauss integration (q̄ ≡ 0, no load term) ------------------
    elements = getElements(nodes, entities["Ω"], wtype(p), order, sp)
    set∇²𝝭!(elements)

    k = zeros(nʷ, nʷ)
    f = zeros(nʷ)

    (∫κᵢⱼMᵢⱼdΩ => elements)(k; D = D, ν = ν)

    # Equivalent element size, computed exactly as in annular_rkgsi.jl and from
    # the same mesh: nₑ triangular cells in the quarter annulus, so
    # h = √(4 A/(√3 nₑ)) is the side of an equilateral triangle of that area.
    nₑ = length(elements)
    A_total = π*(Rₒ^2 - Rᵢ^2)/4.0
    h = sqrt(4.0*A_total/(sqrt(3.0)*nₑ))

    β1 = β1factor * D / h^3
    β2 = β2factor * D / h^2
    βc = βcfactor * D / h^2

    # --- Γᵒ: w = w̄ essential (Nitsche), M̄ natural ------------------------
    for tag in entities["Γᵒ"].second
        Γw = getElements(nodes, 1 => [tag], wtype(p), order, sp; normal = true)
        prescribe!(Γw, :g => w)
        set∇̂³𝝭!(Γw)
        (∫VgdΓ => Γw)(k, f; D = D, ν = ν, α = β1)

        Γc = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                         normal = true, delta = true)
        add_corner_delta!(Γc)
        prescribe!(Γc, :g => w)
        set∇²𝝭!(Γc)
        (ΔMₙₛg => Γc)(k, f; D = D, ν = ν, α = βc)
    end

    # --- Γˢˣ, Γˢʸ: θₙ = θ̄ essential (Nitsche), V̄ natural ----------------
    for name in ("Γˢˣ", "Γˢʸ")
        for tag in entities[name].second
            Γθ = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                             normal = true, delta = true)
            prescribe!(Γθ, :θ => θ)
            set∇²𝝭!(Γθ)
            (∫MₙₙθdΓ => Γθ)(k, f; D = D, ν = ν, α = β2)
            prescribe!(Γθ, :V => Vₙ)
            set𝝭!(Γθ)
            (∫wVdΓ => Γθ)(f)
            prescribe!(Γθ, :M => ΔMₙₛ)      # `wΔMₙₛ` reads ξ.M
            (wΔMₙₛ => Γθ)(f)
        end
    end

    # --- Γⁱ: V̄ = V(w) natural (the line load), M̄ natural ------------------
    for tag in entities["Γⁱ"].second
        Γv = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                         normal = true, delta = true)
        prescribe!(Γv, :V => Vₙ)
        set𝝭!(Γv)
        (∫wVdΓ => Γv)(f)
        prescribe!(Γv, :M => ΔMₙₛ)          # `wΔMₙₛ` reads ξ.M
        (wΔMₙₛ => Γv)(f)
    end

    d = k \ f

    # --- errors ------------------------------------------------------------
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

    return (; p, ndiv, nθ = 2*ndiv, h, nʷ, L2, H1, H2 = He, He)
end

# ---------------------------------------------------------------------------
# CSV output (timestamped, refuses to overwrite)
# ---------------------------------------------------------------------------
const SWEEP_PS    = (2, 3, 4)
const SWEEP_NDIVS = (4, 8, 16, 32)

function timestamp()
    return Dates.format(now(), "yyyymmdd_HHMMSS")
end

function default_outbase()
    return joinpath(@__DIR__, "results", "annular_gauss_" * timestamp())
end

function ensure_new_output(outbase)
    for suffix in ("", "_rates", "_config")
        file = outbase * suffix * ".csv"
        isfile(file) &&
            error("refusing to overwrite existing result: $file; choose a new prefix")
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
    ensure_new_output(outbase)

    finite(x) = x isa Real && isfinite(x)
    done(r) = finite(r.L2) && finite(r.H1) && finite(r.He)

    raw = (
        p = Int[r.p for r in rows],
        ndiv = Int[r.ndiv for r in rows],
        ntheta = Int[r.nθ for r in rows],
        nodes = Int[r.nʷ for r in rows],
        h = Any[r.h for r in rows],
        L2 = Any[r.L2 for r in rows], H1 = Any[r.H1 for r in rows],
        H2 = Any[r.H2 for r in rows], He = Any[r.He for r in rows],
        valid = String[done(r) ? "yes" : "no" for r in rows],
    )

    rate_p = Int[]; rate_norm = String[]
    r1 = Any[]; r2 = Any[]; r3 = Any[]; ra = Any[]
    for p in unique(r.p for r in rows)
        sub = sort([r for r in rows if r.p == p], by = r -> r.ndiv)
        length(sub) == 4 || continue
        ok = all(r -> done(r) && r.L2 > 0 && r.H1 > 0 && r.He > 0, sub)
        for (name, key) in (("L2", :L2), ("H1", :H1), ("H2", :H2))
            push!(rate_p, p); push!(rate_norm, name)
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

    rates = (; p = rate_p, norm = rate_norm,
               rate_4_8 = r1, rate_8_16 = r2, rate_16_32 = r3, rate_all = ra)

    config = (
        item = ["method", "domain", "mesh", "boundary conditions",
                "integration", "R_i", "R_o", "D", "nu", "V",
                "exact solution", "q", "error norm", "support", "Nitsche"],
        value = ["Galerkin, Gauss integration + Nitsche (no moment field)",
                 "quarter annulus, symmetry on x=0 and y=0",
                 "the mesh of annular_rkgsi.jl (graded structured triangles, " *
                 "nθ = 2 nr), h = sqrt(4 A/(sqrt(3) cells))",
                 "Γᵒ: w=w̄ Nitsche; Γˢ: θₙ=θ̄ Nitsche, V̄=V(w); " *
                 "Γⁱ: V̄=V(w) natural (the line load); corner force " *
                 "P̄=-[Mₙₛ] as a load (wΔMₙₛ) on Γˢˣ, Γˢʸ and Γⁱ; all data " *
                 "from the exact solution with the chord normal of the " *
                 "edge elements",
                 "Gauss order = p", string(Rᵢ), string(Rₒ), string(D), string(ν),
                 string(V̄),
                 "annular closed form of annular.tex",
                 "q̄ = 0 (no domain load), only the line load V̄ on Γⁱ",
                 "H2 = He = relative energy norm of w - w^h",
                 "p=2: 2.5 d(r); p=3: 3.2 d(r); p=4: 4.5 d(r); " *
                 "d(r) = r Δθ (same as annular_rkgsi.jl)",
                 "β1 = 1e3 D/h³, β2 = βc = 1e3 D/h²"],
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
    rows = NamedTuple[]
    for p in ps, ndiv in SWEEP_NDIVS
        @printf("running p = %d, ndiv = %d (nr x nθ = %d x %d) ...\n",
                p, ndiv, ndiv, nθ(ndiv))
        flush(stdout)
        r = try
            run_case(p, ndiv)
        catch err
            @warn "run failed" p ndiv exception = err
            nothing
        end
        if r === nothing
            push!(rows, (; p, ndiv, nθ = nθ(ndiv), h = "", nʷ = 0,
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
    if get(ARGS, 1, "") == "sweep"
        arg_p = get(ARGS, 2, "all")
        ps = arg_p == "all" ? SWEEP_PS : (parse(Int, arg_p),)
        outbase = length(ARGS) >= 3 ? ARGS[3] : default_outbase()
        run_sweep(ps, outbase)
        return
    end

    p = parse(Int, get(ARGS, 1, "3"))
    ndiv = parse(Int, get(ARGS, 2, "8"))
    r = run_case(p, ndiv)
    @printf("Quarter annular plate, Gauss integration + Nitsche:\n")
    @printf("  p = %d, nr x nθ = %d x %d, nodes = %d\n", r.p, r.ndiv, r.nθ, r.nʷ)
    @printf("  h = %.17e, support = %.2f d(r)\n", r.h, support_ratio(r.p))
    @printf("  L2 = %.6e\n", r.L2)
    @printf("  H1 = %.6e\n", r.H1)
    @printf("  H2 = %.6e   (He)\n", r.He)
end

main()
