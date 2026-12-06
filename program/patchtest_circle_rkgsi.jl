# ---------------------------------------------------------------------------
# patchtest_circle_rkgsi.jl
#
# Mixed Hellinger-Reissner RKGSI patch test on the circular plate mesh
# program/msh/circle_full_ref_4.msh.
#
# The mesh is the full disk used by circle_rkgsi.jl (91 nodes, 152 triangles):
#   Ω   : the whole disk, discretised by triangular cells
#   Γ   : every cell edge (three per triangle), i.e. the cell boundary Γ_C;
#         an interior edge therefore appears twice with opposite normals,
#         which is intended because M is discontinuous between cells
#   Γᵒ  : the physical outer circle, four arcs
#
# Manufactured solution (a polynomial, so the biharmonic equation holds
# exactly on every cell):
#
#     w(x,y) = (x + y + 1)^n,   n <= p
#
# Two exact solutions are available through the switch `EXACT`:
#
#     :polynomial  exact_solution(n),   w = (x + y + 1)^n,  any n <= p
#     :circle      exact_solution_1(),  the clamped circular plate
#                  w = q̄₀ (R² - r²)² / (64 D), a quartic, run with
#                  p = 4, n = 4, q = 2
#
# The exact deflection w̄ and the exact normal rotation θ̄ are prescribed on
# Γᵒ, so a consistent method must reproduce the polynomial solution exactly.
#
# The essential data are used for the whole circle on purpose: without any
# Γ_w or Γ_θ the Kirchhoff plate keeps the three rigid-body modes
# w = a + b x + c y, which satisfy the homogeneous natural conditions and
# leave the pure-natural (Neumann) problem singular.
#
# Unknowns
#   w : RK scalar, one DOF per mesh node
#   M : independent piecewise polynomial per integration cell,
#       three DOFs per M node (M11, M22, M12)
#
# The full saddle-point system is assembled and solved directly.
#
# Expected behaviour: L2, H1 and He at round-off level (about 1e-13), because
# the polynomial solution is reproduced exactly on the circular mesh.
#
# Run from the project root:
#
#     julia program/patchtest_circle_rkgsi.jl
#     julia program/patchtest_circle_rkgsi.jl p n q      (EXACT = :polynomial)
# ---------------------------------------------------------------------------

# macOS: Homebrew Julia, Gmsh and UMFPACK may each bundle libomp.
# Allow the duplicate runtime; see OMP Error #15.
ENV["KMP_DUPLICATE_LIB_OK"] = "TRUE"

using ApproxOperator
import ApproxOperator: AbstractElement, get𝑛𝑝
import ApproxOperator.GmshImport:
    getPhysicalGroups, get𝑿ᵢ, getElements,
    getPiecewiseElements, getPiecewiseBoundaryElements
import ApproxOperator.KirchhoffPlate:
    ∫MC⁻¹MdΩ, ∫∇²MwdΩ,
    ∫VwdΓ, ∫MθdΓ, wP,
    ∫wqdΩ, L₂, H₁, Hₑ
import ApproxOperator.MindlinPlate: ∫αwwdΓ
import Gmsh: gmsh

using LinearAlgebra
using Printf

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
const meshfile   = joinpath(@__DIR__, "msh", "circle_full_ref_4.msh")
const D          = 1.0
const ν          = 0.3
const post_order = 10
const R          = 5.0   # radius of the disk in circle_full_ref_4.msh

# Exact solution used by the patch test:
#   :polynomial -> exact_solution(n), w = (x + y + 1)^n, quartic for n = 4
#   :circle     -> exact_solution_1(), clamped circular plate under q̄₀,
#                  which is the quartic w = q̄₀ (R² - r²)² / (64 D)
const EXACT = :circle

# Cases run when no command-line arguments are given: (p, n, q).
# Only n >= 2 is listed because the relative bending-energy error Hₑ needs a
# non-zero exact curvature (n <= 1 has Δ²w = 0 and w,ij = 0).
const CASES = ((2, 2, 0), (3, 2, 0), (3, 3, 1),
               (4, 2, 0), (4, 3, 1), (4, 4, 2))

# ---------------------------------------------------------------------------
# Manufactured solution of order n
# ---------------------------------------------------------------------------
function exact_solution(n::Int)
    g(x, y) = x + y + 1.0

    w(x, y, z) = g(x, y)^n
    w₁(x, y, z) = n*g(x, y)^abs(n-1)
    w₂(x, y, z) = n*g(x, y)^abs(n-1)
    w₁₁(x, y, z) = n*(n-1)*g(x, y)^abs(n-2)
    w₁₂(x, y, z) = n*(n-1)*g(x, y)^abs(n-2)
    w₂₂(x, y, z) = n*(n-1)*g(x, y)^abs(n-2)

    w₁₁₁₁(x, y, z) = n*(n-1)*(n-2)*(n-3)*g(x, y)^abs(n-4)
    w₁₁₂₂(x, y, z) = n*(n-1)*(n-2)*(n-3)*g(x, y)^abs(n-4)
    w₂₂₂₂(x, y, z) = n*(n-1)*(n-2)*(n-3)*g(x, y)^abs(n-4)

    M₁₁₁₁(x, y, z) = -D*(w₁₁₁₁(x, y, z) + ν*w₁₁₂₂(x, y, z))
    M₂₂₂₂(x, y, z) = -D*(ν*w₁₁₂₂(x, y, z) + w₂₂₂₂(x, y, z))
    M₁₂₁₂(x, y, z) = -D*(1.0 - ν)*w₁₁₂₂(x, y, z)

    q̄(x, y, z) = -(M₁₁₁₁(x, y, z) + 2M₁₂₁₂(x, y, z) + M₂₂₂₂(x, y, z))
    θ(x, y, z, n₁, n₂) = w₁(x, y, z)*n₁ + w₂(x, y, z)*n₂

    return (; w, w₁, w₂, w₁₁, w₁₂, w₂₂, q̄, θ)
end

const q̄₀     = 1.28e6
const Ccoef = q̄₀/(64.0*D)
r²(x, y) = x^2 + y^2

"""
    exact_solution_1()

The clamped circular plate of circle_rkgsi.jl under the uniform load q̄₀,

    w(x,y) = q̄₀ (R² - r²)² / (64 D),   r² = x² + y²

with w = θ = 0 on r = R.  It is a quartic polynomial in x and y, so
p = 4, q = 2 reproduce it exactly.
"""
function exact_solution_1()
    w(x, y, z) = Ccoef*(R^2 - r²(x, y))^2
    w₁(x, y, z) = 4.0*Ccoef*x*(r²(x, y) - R^2)
    w₂(x, y, z) = 4.0*Ccoef*y*(r²(x, y) - R^2)
    w₁₁(x, y, z) = 4.0*Ccoef*(r²(x, y) - R^2 + 2.0*x^2)
    w₁₂(x, y, z) = 8.0*Ccoef*x*y
    w₂₂(x, y, z) = 4.0*Ccoef*(r²(x, y) - R^2 + 2.0*y^2)

    # w = Ccoef (R⁴ - 2 R² r² + r⁴) has constant fourth derivatives
    w₁₁₁₁(x, y, z) = 24.0*Ccoef
    w₁₁₂₂(x, y, z) = 8.0*Ccoef
    w₂₂₂₂(x, y, z) = 24.0*Ccoef

    M₁₁₁₁(x, y, z) = -D*(w₁₁₁₁(x, y, z) + ν*w₁₁₂₂(x, y, z))
    M₂₂₂₂(x, y, z) = -D*(ν*w₁₁₂₂(x, y, z) + w₂₂₂₂(x, y, z))
    M₁₂₁₂(x, y, z) = -D*(1.0 - ν)*w₁₁₂₂(x, y, z)

    q̄(x, y, z) = -(M₁₁₁₁(x, y, z) + 2M₁₂₁₂(x, y, z) + M₂₂₂₂(x, y, z))
    θ(x, y, z, n₁, n₂) = w₁(x, y, z)*n₁ + w₂(x, y, z)*n₂

    return (; w, w₁, w₂, w₁₁, w₁₂, w₂₂, q̄, θ)
end

# Exact solution and its label for one run
function choose_solution(n::Int)
    EXACT === :circle && return exact_solution_1(), :circle
    return exact_solution(n), :polynomial
end

const ξq = [-1.0, -sqrt(3.0/7.0), 0.0, sqrt(3.0/7.0), 1.0]
const wq = [1.0/10.0, 49.0/90.0, 32.0/45.0, 49.0/90.0, 1.0/10.0]
const GL5 = (Float64[
    -1.0, 0.0, 0.0,
    -sqrt(3.0/7.0), 0.0, 0.0,
     0.0, 0.0, 0.0,
     sqrt(3.0/7.0), 0.0, 0.0,
     1.0, 0.0, 0.0,
], wq)

# ---------------------------------------------------------------------------
# One patch test
# ---------------------------------------------------------------------------
function run_case(p::Int, n::Int, q::Int)
    p in (2, 3, 4) || error("p must be 2, 3 or 4")
    q in (0, 1, 2) || error("q must be 0, 1 or 2")
    0 <= n <= p || error("the exact solution order must satisfy 0 <= n <= p")
    q >= max(0, n - 2) || error("the M basis degree must satisfy q >= n - 2")
    if EXACT === :circle
        (p, n, q) == (4, 4, 2) ||
            error("the clamped circular solution is quartic: use p = 4, n = 4, q = 2")
    end

    ex, label = choose_solution(n)
    order = p == 2 ? 4 : p == 3 ? 6 : 8

    gmsh.initialize()
    gmsh.open(meshfile)
    entities = getPhysicalGroups()
    nodes = get𝑿ᵢ()

    x, y, z = nodes.x, nodes.y, nodes.z
    nʷ = length(nodes)

    wtype = p == 2 ? ReproducingKernel{:Quadratic2D,:□,:QuinticSpline} :
            p == 3 ? ReproducingKernel{:Cubic2D,:□,:QuinticSpline} :
                     ReproducingKernel{:Quartic2D,:□,:QuinticSpline}
    mtype = q == 0 ? PiecewisePolynomial{:Constant} :
            q == 1 ? PiecewisePolynomial{:Linear2D} :
                     PiecewisePolynomial{:Quadratic2D}

    # --- independent piecewise M field on the domain ---------------------
    # (created first: the equivalent element size h needs the cell count)
    elements_m = getPiecewiseElements(entities["Ω"], mtype, order)
    nₑ = length(elements_m)
    h = sqrt(4.0*π*R^2/(sqrt(3.0)*nₑ))

    support = (p == 2 ? 3.0 : p == 3 ? 4.0 : 5.0) * h
    αw = 1.0e3 * D / h^3
    push!(nodes, :s₁ => fill(support, nʷ),
                 :s₂ => fill(support, nʷ),
                 :s₃ => fill(support, nʷ))

    sp = RegularGrid(x, y, z; n = 3, γ = 5)

    # --- RK w field -------------------------------------------------------
    elements_w = getElements(nodes, entities["Ω"], wtype, order, sp)
    prescribe!(elements_w, :q => ex.q̄)
    set∇²𝝭!(elements_w)

    if q <= 1
        set∇𝝭!(elements_m)
        push!(elements_m, :∂²𝝭∂x², :∂²𝝭∂y², :∂²𝝭∂x∂y)
    else
        set∇²𝝭!(elements_m)
    end

    nM = get𝑛𝑝(elements_m[1])
    nᵐ = nₑ * nM

    kᵐᵐ = zeros(3*nᵐ, 3*nᵐ)
    kᵐʷ = zeros(3*nᵐ, nʷ)
    fʷ = zeros(nʷ)
    fᵐ = zeros(3*nᵐ)

    (∫MC⁻¹MdΩ => elements_m)(kᵐᵐ; D = D, ν = ν)
    (∫∇²MwdΩ  => (elements_m, elements_w))(kᵐʷ)
    (∫wqdΩ    => elements_w)(fʷ)

    # --- cell-boundary Γ_C terms -----------------------------------------
    elements_Γ_w = getElements(nodes, entities["Γ"], wtype, GL5, sp;
                               normal = true)
    elements_Γ_m = getPiecewiseBoundaryElements(entities["Γ"], entities["Ω"],
                                                mtype, GL5)
    set∇𝝭!(elements_Γ_w)
    q <= 1 ? set∇𝝭!(elements_Γ_m) : set∇²𝝭!(elements_Γ_m)
    for op in (∫VwdΓ  => (elements_Γ_m, elements_Γ_w),
               ∫MθdΓ => (elements_Γ_m, elements_Γ_w),
               wP    => (elements_Γ_m, elements_Γ_w))
        op(kᵐʷ)
    end

    # --- essential data w̄, θ̄ on the outer circle Γᵒ ----------------------
    # Γᵒ consists of the four circle arcs.  The meshfree boundary elements are
    # generated one Gmsh entity at a time: a physical group with several
    # entities would reuse the shared quadrature buffer of the whole group.
    # The matching piecewise M elements are filtered out of elements_Γ_m.
    elements_Γᵒ_w = Vector{Any}()
    elements_Γᵒ_m = Vector{Any}()
    for tag in entities["Γᵒ"].second
        wᵉ = getElements(nodes, 1 => [tag], wtype, GL5, sp; normal = true)
        mᵉ = getElements(1 => [tag], entities["Γ"], elements_Γ_m)
        set∇𝝭!(wᵉ)
        push!(elements_Γᵒ_w, wᵉ)
        push!(elements_Γᵒ_m, mᵉ)
    end

    kʷʷ = zeros(nʷ, nʷ)
    for (mᵉ, wᵉ) in zip(elements_Γᵒ_m, elements_Γᵒ_w)
        prescribe!(wᵉ, :w => ex.w, :θ => ex.θ, :g => ex.w)
        (∫VwdΓ  => (mᵉ, wᵉ))(kᵐʷ, fᵐ)
        (∫MθdΓ => (mᵉ, wᵉ))(kᵐʷ, fᵐ)
        (wP    => (mᵉ, wᵉ))(kᵐʷ, fᵐ)
        # A constant moment field (q = 0) leaves the w block singular.
        if q == 0
            (∫αwwdΓ => wᵉ)(kʷʷ, fʷ; α = αw)
        end
    end

    # --- solve the full saddle-point system ------------------------------
    d = [kᵐᵐ kᵐʷ; kᵐʷ' kʷʷ] \ [fᵐ; fʷ]
    w_sol = d[3*nᵐ+1:3*nᵐ+nʷ]

    # --- error norms ------------------------------------------------------
    push!(nodes, :d => w_sol)
    Ωp = getElements(nodes, entities["Ω"], wtype, post_order, sp)
    set∇²𝝭!(Ωp)
    prescribe!(Ωp,
               :w       => ex.w,
               :∂w∂x    => ex.w₁,
               :∂w∂y    => ex.w₂,
               :∂²w∂x²  => ex.w₁₁,
               :∂²w∂x∂y => ex.w₁₂,
               :∂²w∂y²  => ex.w₂₂)
    L2 = L₂(Ωp)
    H1, _ = H₁(Ωp)
    He = Hₑ(Ωp; D = D, ν = ν)

    gmsh.finalize()

    return (; label, p, n, q, nʷ, nₑ, nM, h, support, L2, H1, He)
end

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
function print_case(r)
    @printf("  p = %d, n = %d, q = %d  cells = %4d  L2 = %.3e  H1 = %.3e  He = %.3e  (%s)\n",
            r.p, r.n, r.q, r.nₑ, r.L2, r.H1, r.He, string(r.label))
end

if abspath(PROGRAM_FILE) == @__FILE__
    @printf("Mixed HR-RKGSI circular patch test (circle_full_ref_4.msh)\n")
    if length(ARGS) == 3
        print_case(run_case(parse(Int, ARGS[1]), parse(Int, ARGS[2]),
                            parse(Int, ARGS[3])))
    elseif EXACT === :circle
        print_case(run_case(4, 4, 2))
    else
        for (p, n, q) in CASES
            print_case(run_case(p, n, q))
        end
    end
end
