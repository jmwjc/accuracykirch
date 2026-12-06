# ---------------------------------------------------------------------------
# plot_annular_mesh.jl
#
# Draw the structured quarter-annulus mesh used by annular_rkgsi.jl.
#
# The mesh is the same one, with the same file name, as the one built by
# `generate_annular_mesh` in annular_rkgsi.jl: nr graded radial divisions and
# nθ ≈ 2.27 nr angular divisions chosen so that the local radial and angular
# spacings coincide, the OCC transfinite surface splitting every cell of that
# grid into two triangles.  If the file is missing it is generated here, so
# this script stays usable on its own; keep the two generators in sync if the
# mesh is changed.
#
# Run from the project root:
#
#     julia program/plot_annular_mesh.jl [nr]
#
# Output:
#     program/figures/annular_mesh.png
#     program/figures/annular_mesh_<nr>.png
#     manuscript/figs/annular_mesh.png
#     manuscript/figs/annular_mesh_<nr>.png
# ---------------------------------------------------------------------------

using CairoMakie
import BenchmarkExample
import Gmsh: gmsh

const Rᵢ = 1.0
const Rₒ = 2.0

const BASE_NDIV = 4

# Radial grading, as in annular_rkgsi.jl: the progression ratio g gives the
# local radial spacing Δr = r (g-1), and nθ is chosen so that the angular
# spacing r Δθ equals it, i.e. the spacing is (approximately) isotropic.
ngr(nr::Int) = (Rₒ/Rᵢ)^(1/nr)
nθ(nr::Int) = max(3, round(Int, 0.5*π/log(ngr(nr))))

meshfile(nr::Int) =
    joinpath(@__DIR__, "msh", "annular_quarter_tri_graded_r$(nr)_t$(nθ(nr)).msh")

function generate_quarter_annulus(file::String, nr::Int)
    mkpath(dirname(file))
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

    # Two arcs (Γᵒ, Γⁱ) and the two straight symmetry edges (x = 0, y = 0).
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

    gmsh.model.mesh.setTransfiniteCurve(outer, nt + 1)
    gmsh.model.mesh.setTransfiniteCurve(inner, nt + 1)
    # Radial grading; the coefficient depends on which end of the radial line
    # is the inner one, because "Progression" grows from the start point.
    g = ngr(nr)
    for tag in (xedge, yedge)
        tb = gmsh.model.getParametrizationBounds(1, tag)
        p₀ = gmsh.model.getValue(1, tag, [tb[1][1]])
        coef = hypot(p₀[1], p₀[2]) < 0.5*(Rᵢ + Rₒ) ? g : 1.0/g
        gmsh.model.mesh.setTransfiniteCurve(tag, nr + 1, "Progression", coef)
    end
    gmsh.model.mesh.setTransfiniteSurface(surf)

    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(1)

    # Outward normals on all four boundary curves, as in annular_rkgsi.jl.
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

function check_ndiv(nr::Int)
    n = round(Int, log2(nr/BASE_NDIV))
    nr == BASE_NDIV*2^n || error("nr must be BASE_NDIV * 2^n")
    0 <= n <= 3 || error("only nr = 4, 8, 16 and 32 are supported")
    return nr
end

nr = check_ndiv(parse(Int, get(ARGS, 1, "8")))
file = meshfile(nr)
isfile(file) || generate_quarter_annulus(file, nr)

gmsh.initialize()
gmsh.open(file)

nodeTags, coords, _ = gmsh.model.mesh.getNodes()
n = length(nodeTags)
xy = reshape(coords, 3, n)
points = [CairoMakie.Point2f(xy[1, i], xy[2, i]) for i in 1:n]
index = Dict(nodeTags[i] => i for i in 1:n)

elementTypes, _, elementNodeTags = gmsh.model.mesh.getElements(2)
faces = Vector{Vector{CairoMakie.Point2f}}()
for (etype, ntags) in zip(elementTypes, elementNodeTags)
    ni = etype == 3 ? 4 :               # 4-node quad
         etype == 2 ? 3 :               # 3-node triangle
         0
    ni == 0 && continue
    for k in 1:ni:length(ntags)
        push!(faces, [points[index[ntags[k + j]]] for j in 0:ni-1])
    end
end

gmsh.finalize()

fig = Figure(size = (700, 700))
ax = Axis(fig[1, 1], aspect = DataAspect())
line_strokewidth = nr == 4 ? 2.5 : nr == 8 ? 1.5 : nr == 16 ? 1.0 : 0.5
for f in faces
    poly!(ax, f; color = :white, strokecolor = :black, strokewidth = line_strokewidth)
end

# Mesh nodes: filled black circles, smaller on finer meshes.
node_markersize = nr == 4 ? 32 : nr == 8 ? 20 : nr == 16 ? 12 : 8
node_mask = [Rᵢ - 1e-8 < hypot(p[1], p[2]) < Rₒ + 1e-8 for p in points]
scatter!(ax, points[node_mask];
         color = :black,
         marker = :circle,
         markersize = node_markersize,
         strokewidth = 0)
hidedecorations!(ax)
hidespines!(ax)
limits!(ax, -0.08, Rₒ + 0.08, -0.08, Rₒ + 0.08)

for dir in (joinpath(@__DIR__, "figures"),
            joinpath(@__DIR__, "..", "manuscript", "figs"))
    mkpath(dir)
    for name in ("annular_mesh.png", "annular_mesh_$(nr).png")
        save(joinpath(dir, name), fig; px_per_unit = 3)
        println("written: ", joinpath(dir, name))
    end
end
