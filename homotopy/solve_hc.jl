# Homotopy-continuation baseline: every root of the steady-state polynomial system of each case of a
# composition dataset, by polyhedral homotopy (HomotopyContinuation.jl), on one thread per process.
#
#   TMPDIR=$REPO/tools/tmp JULIA_DEPOT_PATH=$REPO/tools/julia_depot \
#   tools/julia-1.10.13/bin/julia --project=homotopy --threads=1 homotopy/solve_hc.jl \
#       mv|solve <composition dataset dir> <out dir> <max cases> <max paths> [<shard> <n shards>]
#
# System. With integer Hill coefficients, multiplying dx_i/dt = 0 by prod_{j->i} (r_ji + 1) > 0 gives
#   P_i prod_j (F_ji r_ji + 1) - K_i x_i prod_j (r_ji + 1) = 0,   r_ji = (x_j / T_ji)^n_ji,
# whose positive real roots are exactly the fixed points of the ODE. Variables are scaled,
# x_j = c_j z_j with c_j the invariant-box bound 1.05 P_j / K_j prod_{s->j} max(1, F_sj), and
# equation i is divided by P_i.
#
# Number of paths: the mixed volume of the supports (support_coefficients), which is the number of
# paths of the polyhedral start system for roots in the torus (only_torus = true).
#
# mv     mixed volume of every case -> mixed_volume.npz, quantiles printed.
# solve  every case of this shard ((case - 1) mod n shards == shard) whose mixed volume is at most
#        max paths: solve(start_system = :polyhedral, only_torus = true, threading = false,
#        tracker_options = TrackerOptions(parameters = :conservative)). Output case_XXXX.npz (0-based):
#          x [m, n]        positive real roots, imaginary part below 1e-6 relative, x coordinates
#          x_loose [m, n]  the same with imaginary part below 1e-3 relative (diagnostic)
#          seconds         wall time of solve (start system and path tracking), NaN if not solved
#          mixed_volume, paths, success, diverged (at infinity, at zero, excess), failed (any other
#          return code), singular, solved (0 when the mixed volume exceeds max paths)
#        Return codes of failed paths are counted over the shard and printed at the end. An existing
#        case file is skipped, so a rerun resumes.
# Both modes first check on case 0 that the ground-truth points are roots of the ODE and of the
# polynomial system built here, then solve a two-gene system through solve_case (compiles the
# machinery before any timed case and checks the solve and result API).

using HomotopyContinuation, NPZ, LinearAlgebra, Printf

BLAS.set_num_threads(1)

const KEYS = ("adj", "P", "K", "T", "nh", "F", "n_fp", "fp_ptr", "fp_state")
const DIVERGED = (:at_infinity, :at_zero, :excess_solution)
const FAILED_CODES = Dict{Symbol,Int}()

load_set(dir) = Dict(k => npzread(joinpath(dir, k * ".npy")) for k in KEYS)

function case_params(d, c)
    (Float64.(d["adj"][c, :, :]), Float64.(d["P"][c, :]), Float64.(d["K"][c, :]),
     Float64.(d["T"][c, :, :]), Float64.(d["nh"][c, :, :]), Float64.(d["F"][c, :, :]))
end

function box_bound(adj, P, K, F)
    n = length(P)
    gain = [prod(adj[s, t] != 0 ? max(F[s, t], 1.0) : 1.0 for s in 1:n) for t in 1:n]
    1.05 .* P ./ K .* gain
end

function hill_exponent(v)
    m = round(Int, v)
    abs(v - m) < 1e-9 || error("non-integer Hill coefficient $v")
    m
end

function build_system(adj, P, K, T, nh, F)
    n = length(P)
    c = box_bound(adj, P, K, F)
    @var z[1:n]
    eqs = Expression[]
    for i in 1:n
        prod_f = Expression(1)
        prod_r = Expression(1)
        for j in 1:n
            adj[j, i] == 0 && continue
            m = hill_exponent(nh[j, i])
            rho = (c[j] / T[j, i])^m * z[j]^m
            prod_f *= F[j, i] * rho + 1
            prod_r *= rho + 1
        end
        push!(eqs, prod_f - (K[i] * c[i] / P[i]) * z[i] * prod_r)
    end
    System(eqs; variables = z), c
end

# Mixed volume of the supports: the number of polyhedral paths for roots in the torus.
function path_count(G)
    supports, _ = support_coefficients(G)
    Int64(mixed_volume(supports))
end

# The two terms of equation i at z, numerically: A_i = prod (F rho + 1), B_i = K c / P z prod (rho + 1).
function equation_terms(z, adj, P, K, T, nh, F, c)
    n = length(P)
    A, B = ones(n), zeros(n)
    for i in 1:n
        pr = 1.0
        for j in 1:n
            adj[j, i] == 0 && continue
            rho = (c[j] * z[j] / T[j, i])^nh[j, i]
            A[i] *= F[j, i] * rho + 1
            pr *= rho + 1
        end
        B[i] = K[i] * c[i] / P[i] * z[i] * pr
    end
    A, B
end

function ode_residual(x, adj, P, K, T, nh, F)
    n = length(P)
    worst = 0.0
    for i in 1:n
        h = 1.0
        for j in 1:n
            adj[j, i] == 0 && continue
            r = (x[j] / T[j, i])^nh[j, i]
            h *= (F[j, i] * r + 1) / (r + 1)
        end
        worst = max(worst, abs(P[i] * h - K[i] * x[i]) / (P[i] * h + K[i] * x[i]))
    end
    worst
end

function check_layout(d)
    par = case_params(d, 1)
    G, c = build_system(par...)
    p0, k = d["fp_ptr"][1], d["n_fp"][1]
    X = Float64.(d["fp_state"][p0 + 1:p0 + k, :])
    worst_ode, worst_poly = 0.0, 0.0
    for r in 1:k
        x = X[r, :]
        worst_ode = max(worst_ode, ode_residual(x, par...))
        z = x ./ c
        A, B = equation_terms(z, par..., c)
        worst_poly = max(worst_poly, maximum(abs.(real.(G(z)) .- (A .- B)) ./ (A .+ B)),
                         maximum(abs.(A .- B) ./ (A .+ B)))
    end
    @printf("layout check on case 0 (%d labelled points): ODE residual %.2e, polynomial %.2e\n",
            k, worst_ode, worst_poly)
    (worst_ode < 1e-6 && worst_poly < 1e-6) || error("labelled points are not roots: array layout or system is wrong")
end

as_matrix(pts, n) = isempty(pts) ? zeros(0, n) : permutedims(reduce(hcat, pts))

function solve_case(G, c)
    t0 = time()
    res = solve(G; start_system = :polyhedral, only_torus = true, threading = false, show_progress = false,
                tracker_options = TrackerOptions(parameters = :conservative))
    sec = time() - t0
    prs = path_results(res)
    strict, loose = Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    n_success = n_diverged = n_failed = n_singular = 0
    for r in prs
        code = r.return_code
        if code == :success
            n_success += 1
            is_singular(r) && (n_singular += 1)
            s = solution(r)
            all(real.(s) .> 0) || continue
            rel = maximum(abs.(imag.(s)) ./ max.(abs.(s), 1e-300))
            rel < 1e-3 || continue
            push!(loose, real.(s) .* c)
            rel < 1e-6 && push!(strict, real.(s) .* c)
        elseif code in DIVERGED
            n_diverged += 1
        else
            n_failed += 1
            FAILED_CODES[code] = get(FAILED_CODES, code, 0) + 1
        end
    end
    n = length(c)
    (as_matrix(strict, n), as_matrix(loose, n), sec, length(prs), n_success, n_diverged, n_failed, n_singular)
end

# Two-gene system w1 (1 + w2^2) = 2, w2 (1 + w1^2) = 2 (positive root (1, 1)): compiles the solve
# machinery and checks the solve and result API.
function warmup()
    @var w[1:2]
    G = System([w[1] * (1 + w[2]^2) - 2, w[2] * (1 + w[1]^2) - 2]; variables = w)
    X, _, _, paths, n_success, n_diverged, n_failed, _ = solve_case(G, [1.0, 1.0])
    any(all(abs.(X[r, :] .- 1.0) .< 1e-8) for r in 1:size(X, 1)) ||
        error("two-gene check: the root (1, 1) was not found")
    @printf("two-gene check: mixed volume %d, %d paths (%d success, %d diverged, %d failed), %d positive roots\n",
            path_count(G), paths, n_success, n_diverged, n_failed, size(X, 1))
    empty!(FAILED_CODES)
end

function quantile_sorted(s, p)
    s[clamp(ceil(Int, p * length(s)), 1, length(s))]
end

function main(args)
    length(args) in (5, 7) ||
        error("usage: solve_hc.jl mv|solve <dataset dir> <out dir> <max cases> <max paths> [<shard> <n shards>]")
    mode, dir, out = args[1], args[2], args[3]
    max_cases, max_paths = parse(Int, args[4]), parse(Int, args[5])
    shard, n_shards = length(args) == 7 ? (parse(Int, args[6]), parse(Int, args[7])) : (0, 1)
    mode in ("mv", "solve") || error("mode must be mv or solve")
    0 <= shard < n_shards || error("shard must be in 0 .. n shards - 1")
    mkpath(out)
    d = load_set(dir)
    N = min(size(d["P"], 1), max_cases)
    name = basename(normpath(dir))
    println("$name: $N cases, mode $mode, max paths $max_paths, shard $shard of $n_shards, threads $(Threads.nthreads())")
    flush(stdout)
    check_layout(d)
    warmup()
    flush(stdout)

    if mode == "mv"
        mvols = Int64[]
        t0 = time()
        for c in 1:N
            push!(mvols, path_count(build_system(case_params(d, c)...)[1]))
        end
        npzwrite(joinpath(out, "mixed_volume.npz"), Dict("mixed_volume" => mvols))
        s = sort(mvols)
        @printf("%s: mixed volume median %d  p90 %d  p99 %d  max %d | above 1e4: %d  1e5: %d  1e6: %d | %.0f s\n",
                name, quantile_sorted(s, 0.5), quantile_sorted(s, 0.9), quantile_sorted(s, 0.99), s[end],
                count(>(10^4), s), count(>(10^5), s), count(>(10^6), s), time() - t0)
        return
    end

    n_solved, n_done = 0, 0
    for c in 1:N
        (c - 1) % n_shards == shard || continue
        f = joinpath(out, @sprintf("case_%04d.npz", c - 1))
        isfile(f) && continue
        G, cs = build_system(case_params(d, c)...)
        mvol = path_count(G)
        n = length(cs)
        if mvol > max_paths
            X, XL, sec, paths, n_success, n_diverged, n_failed, n_singular, solved =
                zeros(0, n), zeros(0, n), NaN, 0, 0, 0, 0, 0, 0
        else
            X, XL, sec, paths, n_success, n_diverged, n_failed, n_singular = solve_case(G, cs)
            solved = 1
            n_solved += 1
        end
        tmp = joinpath(out, @sprintf("case_%04d.part", c - 1))
        npzwrite(tmp, Dict("x" => X, "x_loose" => XL, "seconds" => [sec], "mixed_volume" => [mvol],
                           "paths" => [Int64(paths)], "success" => [Int64(n_success)],
                           "diverged" => [Int64(n_diverged)], "failed" => [Int64(n_failed)],
                           "singular" => [Int64(n_singular)], "solved" => [Int64(solved)]))
        mv(tmp, f; force = true)
        n_done += 1
        if n_done % 5 == 0
            @printf("%s shard %d: %d cases written (case %d of %d)\n", name, shard, n_done, c, N)
            flush(stdout)
        end
    end
    println("$name shard $shard: done, $n_solved solved in this run")
    println("$name shard $shard: return codes of failed paths: ",
            isempty(FAILED_CODES) ? "none" : join(["$k $v" for (k, v) in FAILED_CODES], ", "))
end

main(ARGS)