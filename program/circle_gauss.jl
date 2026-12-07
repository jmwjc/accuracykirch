# ---------------------------------------------------------------------------
# circle_gauss.jl
#
# Clamped circular plate (circle_rkgsi.jl) solved with the standard Galerkin
# meshfree formulation, Gauss integration and Nitsche's method for the two
# essential conditions.  This is the Gauss-integration counterpart of
# circle_rkgsi.jl, in the same spirit as sinusoidal_gauss.jl versus
# sinusoidal_rkgsi.jl and annular_gauss.jl versus annular_rkgsi.jl:
#
#   * same mesh (program/msh/circle_full_ref_<ndiv>.msh, written by
#     `julia program/circle_rkgsi.jl mesh`), same RK approximation, same
#     support sizes, same equivalent element size h;
#   * no independent moment field and no mixed system;
#   * the load q̄ and every boundary value are taken from the exact solution.
#
# Exact solution in circle.tex:
#
#     w = q̄ (R² - r²)² / (64 D)
#
# Boundary condition (Eq. (circle_outer_bc) of circle.tex), both essential on
# the whole circle Γ:
#
#     w = 0,  θₙ = 0   on Γ
#
#   w = 0   -> Nitsche (∫VgdΓ,   β1 = factor D/h³)
#   θₙ = 0  -> Nitsche (∫MₙₙθdΓ, β2 = factor D/h )
#
# The two scalings are those of Eq. (nitsche_functional) of formulation.tex
# (α_w ∝ D̄/h³, α_θ ∝ D̄/h) and of program/patchtest_gauss.jl, the patch test
# that imposes both w and θₙ weakly.
#
# The boundary is applied along the chords of the mesh, i.e. on the polygonal
# boundary of the discrete domain: the Gauss points of a boundary element sit on
# the segment between its two nodes (r < R), not on the circular arc.  Every
# boundary node is therefore a corner of that polygon, where the twisting moment
# jumps by [Mₙₛ]; the concentrated corner force P̄ = -[Mₙₛ] is added with
# ∫ΔMₙₛg on a 5-point Gauss-Lobatto rule, whose endpoints carry ξ.Δ = ±1, in the
# same way as sinusoidal_gauss.jl and triangle_gauss.jl.
# Because both w and θₙ are essential, no natural (V̄, M̄) term survives.
#
# Usage:
#
#     julia program/circle_gauss.jl [p] [ndiv]
#     julia program/circle_gauss.jl sweep [p] [outbase]
#
#     p      RK degree 2, 3 or 4 (default 3)
#     ndiv   4, 8, 16 or 32 (default 8), the refinement level of the disk mesh
#
# The mesh files are the ones written by `julia program/circle_rkgsi.jl mesh`.
# ---------------------------------------------------------------------------

ENV["KMP_DUPLICATE_LIB_OK"] = "TRUE"

using ApproxOperator
import ApproxOperator.GmshImport:
    getPhysicalGroups, get𝑿ᵢ, getElements, getPiecewiseElements
import ApproxOperator.KirchhoffPlate:
    ∫κᵢⱼMᵢⱼdΩ, ∫wqdΩ,
    ∫VgdΓ, ∫MₙₙθdΓ, ΔMₙₛg,
    L₂, H₁, Hₑ
import Gmsh: gmsh

using LinearAlgebra
using Printf
using Dates

# ---------------------------------------------------------------------------
# Problem parameters (identical to circle_rkgsi.jl)
# ---------------------------------------------------------------------------
const R          = 5.0
const D          = 2.0e4
const ν          = 0.3
const q̄₀        = 1.28e6
const post_order = 12

const β1factor = 1.0e3      # α_w on Γ : β1 = factor D / h³
const β2factor = 1.0e3      # α_θ on Γ : β2 = factor D / h
const βcfactor = 1.0e3      # α_c at the corners : βc = factor D / h²

const Ccoef = q̄₀/(64.0*D)

# ---------------------------------------------------------------------------
# Exact fields (identical to circle_rkgsi.jl)
# ---------------------------------------------------------------------------
r²(x, y) = x^2 + y^2

w(x, y)      = Ccoef*(R^2 - r²(x, y))^2
w₁(x, y)     = 4.0*Ccoef*x*(r²(x, y) - R^2)
w₂(x, y)     = 4.0*Ccoef*y*(r²(x, y) - R^2)
w₁₁(x, y)    = 4.0*Ccoef*(r²(x, y) - R^2 + 2.0*x^2)
w₁₂(x, y)    = 8.0*Ccoef*x*y
w₂₂(x, y)    = 4.0*Ccoef*(r²(x, y) - R^2 + 2.0*y^2)

q̄(x, y) = q̄₀
θ(x, y, z, n₁, n₂) = w₁(x, y)*n₁ + w₂(x, y)*n₂

# 5-point Gauss-Lobatto rule: the endpoints carry ξ.Δ = ±1, so the rule
# contributes the corner force of the polygonal boundary.
const wq = [1.0/10.0, 49.0/90.0, 32.0/45.0, 49.0/90.0, 1.0/10.0]
const GL5 = (Float64[
    -1.0, 0.0, 0.0,
    -sqrt(3.0/7.0), 0.0, 0.0,
     0.0, 0.0, 0.0,
     sqrt(3.0/7.0), 0.0, 0.0,
     1.0, 0.0, 0.0,
], wq)

# ---------------------------------------------------------------------------
# Mesh: the one written by circle_rkgsi.jl, so that the two schemes differ
# only in the integration scheme.
# ---------------------------------------------------------------------------
const mshdir = joinpath(@__DIR__, "msh")

meshfile(ndiv::Int) = joinpath(mshdir, "circle_full_ref_$(ndiv).msh")

function check_mesh(ndiv::Int)
    file = meshfile(ndiv)
    isfile(file) || error("mesh not found: $file\n" *
                          "run `julia program/circle_rkgsi.jl mesh` first")
    return file
end

# ---------------------------------------------------------------------------
# Approximation
# ---------------------------------------------------------------------------
function wtype(p::Int)
    return p == 2 ? ReproducingKernel{:Quadratic2D,:□,:QuinticSpline} :
           p == 3 ? ReproducingKernel{:Cubic2D,:□,:QuinticSpline} :
                    ReproducingKernel{:Quartic2D,:□,:QuinticSpline}
end

function support_ratio(p::Int)
    # Identical to circle_rkgsi.jl: the two schemes must use the same support
    # so that only the integration scheme differs.
    return p == 2 ? 2.5 : p == 3 ? 3.5 : 4.5
end

# Corner-jump coefficients expected by KirchhoffPlate.ΔMₙₛg; the same helper
# as in sinusoidal_gauss.jl and annular_gauss.jl.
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
function run_case(p::Int, ndiv::Int)
    p in (2, 3, 4) || error("p must be 2, 3 or 4")
    ndiv in (4, 8, 16, 32) || error("ndiv must be 4, 8, 16 or 32")

    file = check_mesh(ndiv)

    gmsh.initialize()
    try
        gmsh.open(file)
        entities = getPhysicalGroups()
        nodes = get𝑿ᵢ()

        x, y, z = nodes.x, nodes.y, nodes.z
        nʷ = length(nodes)

        # Equivalent element size, computed exactly as in circle_rkgsi.jl and
        # from the same mesh: nₑ triangular cells in the disk, so
        # h = √(4 A/(√3 nₑ)) is the side of an equilateral triangle of area A/nₑ.
        # Only the cell count is needed here, hence the constant piecewise
        # generator with the lowest quadrature order.
        nₑ = length(getPiecewiseElements(entities["Ω"],
                                         PiecewisePolynomial{:Constant}, 1))
        A_total = π*R^2
        h = sqrt(4.0*A_total/(sqrt(3.0)*nₑ))

        support = support_ratio(p)*h
        push!(nodes, :s₁ => fill(support, nʷ),
                     :s₂ => fill(support, nʷ),
                     :s₃ => fill(support, nʷ))

        sp = RegularGrid(x, y, z; n = 3, γ = 5)
        order = p == 2 ? 2 : p == 3 ? 3 : 4      # Gauss order, as in sinusoidal_gauss.jl

        # --- domain: Gauss integration ---------------------------------------
        elements = getElements(nodes, entities["Ω"], wtype(p), order, sp)
        prescribe!(elements, :q => q̄)
        set∇²𝝭!(elements)

        k = zeros(nʷ, nʷ)
        f = zeros(nʷ)

        (∫κᵢⱼMᵢⱼdΩ => elements)(k; D = D, ν = ν)
        (∫wqdΩ       => elements)(f)

        # --- clamped circle Γ: w = 0 and θₙ = 0, both by Nitsche -------------
        β1 = β1factor * D / h^3
        β2 = β2factor * D / h
        βc = βcfactor * D / h^2

        for tag in entities["Γᵒ"].second
            # w = 0 : Kirchhoff-shear term ∫ (Vₙ(w) + β1 w) ḡ dΓ
            Γw = getElements(nodes, 1 => [tag], wtype(p), order, sp;
                             normal = true)
            prescribe!(Γw, :g => w)
            set∇̂³𝝭!(Γw)
            (∫VgdΓ => Γw)(k, f; D = D, ν = ν, α = β1)

            # θₙ = 0 : normal-moment term ∫ (Mₙₙ(w) + β2 θₙ) θ̄ dΓ
            Γθ = getElements(nodes, 1 => [tag], wtype(p), order, sp;
                             normal = true)
            prescribe!(Γθ, :θ => θ)
            set∇²𝝭!(Γθ)
            (∫MₙₙθdΓ => Γθ)(k, f; D = D, ν = ν, α = β2)

            # corner force of the polygonal boundary: P̄ = -[Mₙₛ] at every
            # boundary node, where the normal of the two adjacent chords jumps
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

        return (; p, ndiv, h, nʷ, nₑ, L2, H1, H2 = He, He)
    finally
        # A failed case must not leave gmsh initialized, otherwise every later
        # case in the sweep dies with "Gmsh has aleady been initialized".
        gmsh.finalize()
    end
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
    return joinpath(@__DIR__, "results", "circle_gauss_" * timestamp())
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
        cells = Int[r.nₑ for r in rows],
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
        item = ["method", "BC", "R", "D", "nu", "q0",
                "integration", "error norm", "support", "Nitsche"],
        value = ["Galerkin, Gauss integration + Nitsche (no moment field)",
                 "Γ (along the chords): w=0 Nitsche, θₙ=0 Nitsche (clamped), " *
                 "corner force P̄=-[Mₙₛ] at every boundary node (ΔMₙₛg)",
                 string(R), string(D), string(ν), string(q̄₀),
                 "Gauss order = p",
                 "H2 = He = relative energy norm of w - w^h",
                 "p=2: 2.5h; p=3: 3.5h; p=4: 4.5h (same as circle_rkgsi.jl)",
                 "β1 = 1e3 D/h³, β2 = 1e3 D/h, βc = 1e3 D/h²"],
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
        @printf("running p = %d, ndiv = %d ...\n", p, ndiv)
        flush(stdout)
        r = try
            run_case(p, ndiv)
        catch err
            @warn "run failed" p ndiv exception = err
            nothing
        end
        if r === nothing
            push!(rows, (; p, ndiv, h = "", nʷ = 0, nₑ = 0,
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
    @printf("Full circular plate (clamped), Gauss integration + Nitsche:\n")
    @printf("  p = %d, ndiv = %d, nodes = %d, cells = %d\n", r.p, r.ndiv, r.nʷ, r.nₑ)
    @printf("  h = %.17e, support = %.2f h\n", r.h, support_ratio(r.p))
    @printf("  L2 = %.6e\n", r.L2)
    @printf("  H1 = %.6e\n", r.H1)
    @printf("  H2 = %.6e   (He)\n", r.He)
end

main()
