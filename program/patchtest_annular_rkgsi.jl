# ---------------------------------------------------------------------------
# patchtest_annular_rkgsi.jl
#
# Mixed Hellinger--Reissner RKGSI patch test on the quarter-annulus mesh of
# annular_rkgsi.jl.
#
# Mesh: program/msh/annular_quarter_tri_r<nr>_t<nθ>.msh, i.e. the same
# structured triangular mesh as annular_rkgsi.jl: nr graded radial divisions
# and nθ = 2 nr angular divisions chosen so that the local radial and angular
# spacings nearly coincide, each transfinite cell split in two triangles.
# The file is generated here if it is missing.
#
# Exact solution, a general polynomial in x and y of degree n, written with
# the monomials of the RK basis and the coefficients 1, 2, 3, ... in that order:
#
#     n = 1 :  w = 1 + 2x + 3y
#     n = 2 :  w = 1 + 2x + 3y + 4x² + 5xy + 6y²
#     n = 3 :  w = ... + 7x³ + 8x²y + 9xy² + 10y³
#     n = 4 :  w = ... + 11x⁴ + 12x³y + 13x²y² + 14xy³ + 15y⁴
#
# (any other coefficients would do: the patch test only requires a polynomial
# of degree n <= p).  Every derivative, the load q̄ = D̄ w,_{iijj} and the
# moment field M_ij(w) (degree n-2) are polynomials, so the RK field
# reproduces w exactly for n <= p and the piecewise moment field reproduces
# M_ij(w) for q >= n - 2.  No radial dependence r^n is used and there is no
# parity restriction; n >= 2 is required only because the relative energy
# error needs a non-zero exact curvature.
#
# The boundary conditions are those of annular_rkgsi.jl, with every value
# taken from the exact solution (see Eq. (annular_quarter_bc) of annular.tex):
#
#     Γᵒ  (outer arc) : w = w̄ essential,   M̄ = Mₙ(w) natural
#     Γˢˣ, Γˢʸ        : θₙ = θ̄ essential,  V = V̄(w) natural
#     Γⁱ  (inner arc) : natural, in the traction form (see below)
#     c_w             : w = w̄
#
# and the same operator set as annular_rkgsi.jl is used for each of them, so
# the patch test checks exactly the scheme of the convergence study.
#
# Unknowns
#   w : RK scalar, one DOF per mesh node
#   M : independent piecewise polynomial per triangle, three DOFs per M node
#       (M11, M22, M12)
#
# Run from the project root:
#
#     julia program/patchtest_annular_rkgsi.jl
#     julia program/patchtest_annular_rkgsi.jl p n q [nr]
#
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
    ∫VwdΓ, ∫VgdΓ, ∫MθdΓ, wP,
    ∫wVdΓ, ∫θₙMₙₙdΓ, ∫∇wMdΓ, wΔMₙₛ, ∫wqdΩ,
    L₂, H₁, Hₑ
import BenchmarkExample
import Gmsh: gmsh

using LinearAlgebra
using SparseArrays
using Printf

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
const Rᵢ  = 1.0
const Rₒ  = 2.0
const D   = 2.0e4
const ν   = 0.3
const ndiv_default = 8
const post_order = 12

# Cases run when no command-line argument is given: (p, n, q).
# All of them are reproduced to round-off level; from n = 3 on the boundary
# data and the corner jump [Mₙₛ] are non-zero.
const CASES = ((2, 2, 0), (3, 2, 0), (3, 3, 1), (4, 2, 0), (4, 3, 1), (4, 4, 2))

# Tolerance of the pass/fail verdict: a consistent scheme reproduces these
# solutions to round-off, so every norm must be far below this.
const TOL = 1.0e-6

# ---------------------------------------------------------------------------
# Exact solution: a general polynomial of degree n in x and y
# ---------------------------------------------------------------------------
# Coefficients of w = Σ_{i+j<=n} c_{ij} x^i y^j: c = 1, 2, 3, ... in the order
# 1, x, y, x², xy, y², x³, x²y, xy², y³, x⁴, ...
function polynomial_coefficients(n::Int)
    C = zeros(Float64, 5, 5)
    k = 0
    for d in 0:n, i in d:-1:0
        k += 1
        C[i + 1, d - i + 1] = k
    end
    return C
end

# ∂^{p+q} w / ∂x^p ∂y^q  of the polynomial with the coefficient matrix C
function ∂w(C, x, y, p::Int, q::Int)
    s = 0.0
    for i in p:4, j in q:4
        c = C[i + 1, j + 1]
        c == 0.0 && continue
        s += c*prod((i - p + 1):i; init = 1.0)*prod((j - q + 1):j; init = 1.0)*
             x^(i - p)*y^(j - q)
    end
    return s
end

function exact_solution(n::Int)
    C = polynomial_coefficients(n)

    w(x, y, z)   = ∂w(C, x, y, 0, 0)
    w₁(x, y, z)  = ∂w(C, x, y, 1, 0)
    w₂(x, y, z)  = ∂w(C, x, y, 0, 1)
    w₁₁(x, y, z) = ∂w(C, x, y, 2, 0)
    w₁₂(x, y, z) = ∂w(C, x, y, 1, 1)
    w₂₂(x, y, z) = ∂w(C, x, y, 0, 2)

    # Third and fourth derivatives, the Laplacian gradient and the load
    # q̄ = D̄ (w,₁₁₁₁ + 2w,₁₁₂₂ + w,₂₂₂₂) of D̄ w,_{iijj} = q̄.
    w₁₁₁(x, y) = ∂w(C, x, y, 3, 0)
    w₁₁₂(x, y) = ∂w(C, x, y, 2, 1)
    w₁₂₂(x, y) = ∂w(C, x, y, 1, 2)
    w₂₂₂(x, y) = ∂w(C, x, y, 0, 3)
    q̄(x, y, z) = D*(∂w(C, x, y, 4, 0) + 2.0*∂w(C, x, y, 2, 2) +
                    ∂w(C, x, y, 0, 4))

    M₁₁(x, y, z) = -D*(w₁₁(x, y, z) + ν*w₂₂(x, y, z))
    M₂₂(x, y, z) = -D*(ν*w₁₁(x, y, z) + w₂₂(x, y, z))
    M₁₂(x, y, z) = -D*(1.0 - ν)*w₁₂(x, y, z)

    # Normal bending moment Mₙ = M_ij n_i n_j and normal rotation θₙ.
    M̄(x, y, z, n₁, n₂) = M₁₁(x, y, z)*n₁^2 + M₂₂(x, y, z)*n₂^2 +
                          2.0*M₁₂(x, y, z)*n₁*n₂
    θ(x, y, z, n₁, n₂) = w₁(x, y, z)*n₁ + w₂(x, y, z)*n₂

    # Traction form of the natural data: Tᵢ = M_ij n_j and
    # Qₙ = M_ij,j n_i = -D̄ (∇²w)_{,i} n_i with (∇²w)_{,1} = w,₁₁₁ + w,₁₂₂ etc.
    T₁(x, y, z, n₁, n₂) = M₁₁(x, y, z)*n₁ + M₁₂(x, y, z)*n₂
    T₂(x, y, z, n₁, n₂) = M₁₂(x, y, z)*n₁ + M₂₂(x, y, z)*n₂
    Qₙ(x, y, z, n₁, n₂) = -D*((w₁₁₁(x, y) + w₁₂₂(x, y))*n₁ +
                              (w₁₁₂(x, y) + w₂₂₂(x, y))*n₂)

    # Equivalent shear force V(w) = -D̄[w,_{iin} + (1-ν)(w_{,ns})_{,s}], with
    # w,_{iin} = (∇²w)_{,i} n_i and, for a straight edge (s constant),
    # (w_{,ns})_{,s} = w,_{ijk} n_i s_j s_k
    #   = w,₁₁₁ n₁ s₁² + w,₂₂₂ n₂ s₂² + w,₁₁₂ (2 n₁ s₁ s₂ + n₂ s₁²)
    #     + w,₁₂₂ (n₁ s₂² + 2 n₂ s₁ s₂).
    V̄(x, y, z, n₁, n₂) = begin
        s₁ = -n₂
        s₂ = n₁
        -D*((w₁₁₁(x, y) + w₁₂₂(x, y))*n₁ + (w₁₁₂(x, y) + w₂₂₂(x, y))*n₂ +
            (1.0 - ν)*(w₁₁₁(x, y)*n₁*s₁^2 + w₂₂₂(x, y)*n₂*s₂^2 +
                       w₁₁₂(x, y)*(2.0*n₁*s₁*s₂ + n₂*s₁^2) +
                       w₁₂₂(x, y)*(n₁*s₂^2 + 2.0*n₂*s₁*s₂)))
    end

    # Twisting moment Mₙₛ = M_ij n_i s_j and the corner-jump data
    # ΔMₙₛ = [Mₙₛ] = -P(w), one-sided with the *true* boundary normal (radial on
    # the circular edge, the element normal on the straight symmetry edges).
    function Mₙₛ(x, y, z, n₁, n₂)
        s₁ = -n₂
        s₂ = n₁
        return M₁₁(x, y, z)*n₁*s₁ + M₂₂(x, y, z)*n₂*s₂ +
               M₁₂(x, y, z)*(n₁*s₂ + n₂*s₁)
    end

    ΔMₙₛ = Mₙₛ

    return (; w, w₁, w₂, w₁₁, w₁₂, w₂₂, q̄, M̄, T₁, T₂, Qₙ, V̄, θ, ΔMₙₛ)
end

# ---------------------------------------------------------------------------
# Mesh: the quarter annulus of annular_rkgsi.jl (structured triangles)
# ---------------------------------------------------------------------------
const mshdir = joinpath(@__DIR__, "msh")

# Radial grading, as in annular_rkgsi.jl: the progression ratio g gives the
# local radial spacing Δr = r (g-1) ≈ r ln g, and nθ = 2 nr gives the angular
# spacing r Δθ = r (π/4)/nr; the two differ by 12 per cent only.
ngr(nr::Int) = (Rₒ/Rᵢ)^(1/nr)
nθ(nr::Int) = 2*nr

meshfile(nr::Int) =
    joinpath(mshdir, "annular_quarter_tri_r$(nr)_t$(nθ(nr)).msh")

function generate_annular_mesh(file::String, nr::Int)
    nt = nθ(nr)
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
            rad = 2.0*gmsh.model.occ.getMass(1, tag)/π
            if rad > 0.5*(Rᵢ + Rₒ)
                outer = tag
            else
                inner = tag
            end
        end
    end

    gmsh.model.mesh.setTransfiniteCurve(outer, nt + 1)
    gmsh.model.mesh.setTransfiniteCurve(inner, nt + 1)
    # Radial grading; the coefficient depends on which end of the radial line
    # is the inner one, because "Progression" grows from the start point.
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
    tag = BenchmarkExample.addEdgeElements((2, Int(surf)), 1)
    gmsh.model.addPhysicalGroup(1, [tag], -1, "Γ")

    gmsh.write(file)
    gmsh.finalize()
end

function ensure_mesh(nr::Int)
    mkpath(mshdir)
    file = meshfile(nr)
    isfile(file) || generate_annular_mesh(file, nr)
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
    return p == 2 ? 2.5 : p == 3 ? 3.5 : 4.5
end

# ---------------------------------------------------------------------------
# Dictionary-backed sparse accumulator, as in annular_rkgsi.jl
# ---------------------------------------------------------------------------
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
# One patch test
# ---------------------------------------------------------------------------
function run_case(p::Int, n::Int, q::Int, ndiv::Int = ndiv_default)
    p in (2, 3, 4) || error("p must be 2, 3 or 4")
    q in (0, 1, 2) || error("q must be 0, 1 or 2")
    n >= 2 || error("n must be at least 2: the relative energy error needs a " *
                    "non-zero exact curvature")
    n <= p || error("a polynomial of degree n is reproduced only for n <= p")
    q >= max(0, n - 2) || error("the piecewise moment of degree q must " *
                                "contain M_ij(w): q >= n - 2 is required")

    ex = exact_solution(n)
    order = p == 2 ? 4 : p == 3 ? 6 : 8

    file = ensure_mesh(ndiv)
    gmsh.initialize()
    gmsh.open(file)
    entities = getPhysicalGroups()
    nodes = get𝑿ᵢ()

    x, y, z = nodes.x, nodes.y, nodes.z
    nʷ = length(nodes)

    sp = RegularGrid(x, y, z; n = 3, γ = 5)

    # Same cell size and support radius as annular_rkgsi.jl.
    elements_m = getPiecewiseElements(entities["Ω"], mtype(q), order)
    nₑ = length(elements_m)
    A_total = π*(Rₒ^2 - Rᵢ^2)/4.0
    h = sqrt(2.0*A_total/nₑ)
    # Support radius: support_ratio(p) times the local nodal spacing d(r)=rΔθ
    # of the graded mesh, node by node (as in annular_rkgsi.jl).
    Δθ = 0.5*π/nθ(ndiv)
    support(r) = support_ratio(p)*r*Δθ
    αw = 1.0e3 * D / h^3
    push!(nodes, :s => [support(hypot(x[i], y[i])) for i in 1:nʷ])

    # --- domain -----------------------------------------------------------
    elements_w = getElements(nodes, entities["Ω"], wtype(p), order, sp)
    prescribe!(elements_w, :q => ex.q̄)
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
    kʷʷ = COO(nʷ, nʷ)
    fʷ  = zeros(nʷ)
    fᵐ  = zeros(3*nᵐ)

    (∫MC⁻¹MdΩ => elements_m)(kᵐᵐ; D = D, ν = ν)
    (∫∇²MwdΩ  => (elements_m, elements_w))(kᵐʷ)
    (∫wqdΩ    => elements_w)(fʷ)

    # --- cell-boundary Γ_C terms (same operator set as annular_rkgsi.jl) ---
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

    # --- simply supported outer edge Γᵒ: w = w̄ and M̄ = Mₙ(w) ---------------
    Γ_w_elems = Any[]
    for tag in entities["Γᵒ"].second
        Γw = getElements(nodes, 1 => [tag], wtype(p), GL5, sp; normal = true)
        Γm = getElements(1 => [tag], entities["Γ"], elements_Γ_m)
        prescribe!(Γw, :w => ex.w, :g => ex.w, :M => ex.M̄)
        set∇𝝭!(Γw)
        (∫VwdΓ => (Γm, Γw))(kᵐʷ, fᵐ)
        (wP    => (Γm, Γw))(kᵐʷ, fᵐ)
        (∫θₙMₙₙdΓ => Γw)(fʷ)
        push!(Γ_w_elems, Γw)
    end

    # --- symmetry edges Γˢˣ and Γˢʸ: θₙ = θ̄ -------------------------------
    # The corner-jump data is added here as well: the corners of Γˢ are the
    # corners of the quarter model, and each of them needs the one-sided values
    # of both segments that meet there.
    for name in ("Γˢˣ", "Γˢʸ")
        for tag in entities[name].second
            Γθ = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                             normal = true, delta = true)
            Γm = getElements(1 => [tag], entities["Γ"], elements_Γ_m)
            prescribe!(Γθ, :θ => ex.θ, :V => ex.V̄)
            set∇𝝭!(Γθ)
            (∫MθdΓ => (Γm, Γθ))(kᵐʷ, fᵐ)
            (∫wVdΓ => Γθ)(fʷ)
            prescribe!(Γθ, :M => ex.ΔMₙₛ)     # `wΔMₙₛ` reads ξ.M
            (wΔMₙₛ => Γθ)(fʷ)
        end
    end

    # --- natural inner edge Γⁱ, in the traction form (as in annular_rkgsi.jl) --
    # Q̄ₙ = Qₙ(w) and T̄ᵢ = Tᵢ(w), both pointwise, so the twisting moment is
    # carried by the tangential part of Tᵢ on every chord; the corner jump is
    # still supplied through ΔMₙₛ.
    for tag in entities["Γⁱ"].second
        Γv = getElements(nodes, 1 => [tag], wtype(p), GL5, sp;
                         normal = true, delta = true)
        prescribe!(Γv, :V => ex.V̄, :M => ex.M̄)
        set∇𝝭!(Γv)
        (∫wVdΓ  => Γv)(fʷ)
        (∫θₙMₙₙdΓ => Γv)(fʷ)
        prescribe!(Γv, :M => ex.ΔMₙₛ)     # corner-jump data of the same corners
        (wΔMₙₛ => Γv)(fʷ)
    end

    # --- stabilization of the w block for a constant moment field ----------
    if q == 0
        for Γw in Γ_w_elems
            set∇̂³𝝭!(Γw)
            (∫VgdΓ => Γw)(kʷʷ, fʷ; ν = ν, D = D, α = αw)
        end
    end

    kmm = to_sparse(kᵐᵐ)
    kmw = to_sparse(kᵐʷ)
    kww = to_sparse(kʷʷ)
    d = [kmm kmw; kmw' kww] \ [fᵐ; fʷ]
    w_sol = d[3*nᵐ+1:3*nᵐ+nʷ]

    # --- error norms -------------------------------------------------------
    push!(nodes, :d => w_sol)
    Ωp = getElements(nodes, entities["Ω"], wtype(p), post_order, sp)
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

    return (; p, n, q, ndiv, nʷ, nₑ, nᵐ, h, support, L2, H1, He)
end

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
function print_case(r)
    pass = r.L2 < TOL && r.H1 < TOL && r.He < TOL
    @printf("  p = %d, n = %d, q = %d  cells = %4d  M DOFs = %5d  L2 = %.2e  H1 = %.2e  He = %.2e  %s\n",
            r.p, r.n, r.q, r.nₑ, 3*r.nᵐ, r.L2, r.H1, r.He,
            pass ? "PASS" : "FAIL")
    flush(stdout)
    return pass
end

function main()
    nr = length(ARGS) == 4 ? parse(Int, ARGS[4]) : ndiv_default
    results = if length(ARGS) >= 3
        (run_case(parse(Int, ARGS[1]), parse(Int, ARGS[2]),
                  parse(Int, ARGS[3]), nr),)
    else
        ntuple(i -> run_case(CASES[i]..., nr), length(CASES))
    end
    @printf("Mixed HR-RKGSI annular patch test, polynomial exact solution, mesh %s\n",
            basename(meshfile(nr)))
    @printf("  quarter annulus, graded structured triangles, nr = %d, nθ = %d\n",
            nr, nθ(nr))
    all_pass = true
    for r in results
        all_pass &= print_case(r)
    end
    @printf("  %s\n", all_pass ? "all cases PASS" : "some cases FAIL")
    return all_pass
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
