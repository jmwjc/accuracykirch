# ---------------------------------------------------------------------------
# plot_triangle_mesh.jl
#
# Draw the regular (equilateral) triangular lattice used by triangle_rkgsi.jl.
#
# The mesh is the same one, with the same file name, as the one written by
# `write_triangle_mesh` in triangle_rkgsi.jl: every side of the equilateral
# triangle is divided into `ndiv` parts and the three families of lines parallel
# to the sides are drawn, i.e. the integer barycentric lattice
# λ = (p,q,r)/ndiv with p+q+r = ndiv.  This gives (ndiv+1)(ndiv+2)/2 nodes and
# ndiv² equilateral cells of side h = 2a/(√3 ndiv).  If the file is missing it
# is written here, so this script stays usable on its own; keep the two
# generators in sync if the mesh is changed.
#
# Run from the project root:
#
#     julia program/plot_triangle_mesh.jl [ndiv]
#
# Output:
#     program/figures/triangle_mesh.png
#     program/figures/triangle_mesh_<ndiv>.png
#     manuscript/figs/triangle_mesh.png
#     manuscript/figs/triangle_mesh_<ndiv>.png
# ---------------------------------------------------------------------------

using CairoMakie
import Gmsh: gmsh

# Geometrical parameter and vertices of the exact solution of triangle.tex.
const a = 10.0
const A_vertex = ( 2.0*a/3.0,  0.0 )
const B_vertex = ( -a/3.0,     a/sqrt(3.0) )
const C_vertex = ( -a/3.0,    -a/sqrt(3.0) )

const BASE_NDIV = 5

meshfile(ndiv::Int) =
    joinpath(@__DIR__, "msh", "triangle_lattice_n$(ndiv).msh")

# Regular triangular lattice -- identical to write_triangle_mesh of
# triangle_rkgsi.jl (Gmsh 2.2 file, no Gmsh meshing involved):
#
#     node(p,q,r) = (p A + q B + r C)/ndiv,   p + q + r = ndiv
#     up   : (p+1,q,r), (p,q+1,r), (p,q,r+1)        p+q+r = ndiv-1
#     down : (p+1,q+1,r), (p,q+1,r+1), (p+1,q,r+1)  p+q+r = ndiv-2
#
# both counter-clockwise, so every cell has a positive Jacobian, and every cell
# edge is written again into "Γ" in cell order for the Γ_C terms.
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

function check_ndiv(ndiv::Int)
    n = round(Int, log2(ndiv/BASE_NDIV))
    ndiv == BASE_NDIV*2^n || error("ndiv must be BASE_NDIV * 2^n")
    0 <= n <= 3 || error("only ndiv = 5, 10, 20 and 40 are supported")
    return ndiv
end

ndiv = check_ndiv(parse(Int, get(ARGS, 1, "10")))
file = meshfile(ndiv)
isfile(file) || write_triangle_mesh(file, ndiv)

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
line_strokewidth = ndiv == 5 ? 2.5 : ndiv == 10 ? 1.5 : ndiv == 20 ? 1.0 : 0.5
for f in faces
    poly!(ax, f; color = :white, strokecolor = :black, strokewidth = line_strokewidth)
end

# Mesh nodes: filled black circles, smaller on finer meshes.
node_markersize = ndiv == 5 ? 32 : ndiv == 10 ? 20 : ndiv == 20 ? 12 : 7
scatter!(ax, points;
         color = :black,
         marker = :circle,
         markersize = node_markersize,
         strokewidth = 0)
hidedecorations!(ax)
hidespines!(ax)

# The equilateral triangle itself, with a margin proportional to its size.
xs = [A_vertex[1], B_vertex[1], C_vertex[1]]
ys = [A_vertex[2], B_vertex[2], C_vertex[2]]
margin = 0.06*maximum([maximum(xs) - minimum(xs), maximum(ys) - minimum(ys)])
limits!(ax, minimum(xs) - margin, maximum(xs) + margin,
        minimum(ys) - margin, maximum(ys) + margin)

for dir in (joinpath(@__DIR__, "figures"),
            joinpath(@__DIR__, "..", "manuscript", "figs"))
    mkpath(dir)
    for name in ("triangle_mesh.png", "triangle_mesh_$(ndiv).png")
        save(joinpath(dir, name), fig; px_per_unit = 3)
        println("written: ", joinpath(dir, name))
    end
end
