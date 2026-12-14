# The value-based rater: a rating is the run's cost under the rater's own values, against the best the rater
# imagines the robot could have done.
#
#   cost of a path   C_r = c T + lambda_r [w W + (1 - w) S] / sd_H + G N
#                    T time lost (over its training sd), W worst moment and S total discomfort it caused,
#                    N = 1 if it did not arrive (plans: 0, raters presume the task was feasible); c the stated urgency (context; 1 without it), lambda_r the
#                    rater's exchange rate, w the worst-moment weight, G the penalty for not arriving
#   the rater's best = (1 - m) min C_r(limited plans, robot) + m min(min C_r(hindsight plans, robot), the limited best)
#                    limited plans: one per exchange rate x, planned knowing only what the robot could see
#                    (model/limited_knowledge.py); hindsight plans: knowing everyone's future; m the hindsight share
#   judged cost      J = C_r(robot) - rel best              (rel 0: absolute cost, 1: cost relative to the best)
#   robot's mind     (split) J += (e - 1) [C_r(robot) - sum_x P(x | robot's moves) C_r(plan at x)]:
#                    what it did vs what it meant to do, weighted by e (e < 1: accidents judged less harshly;
#                    Cushman 2008)
#   rating           mu = logistic(a + u_r - b_r J + b_c crowd);  y ~ Beta(mu kappa, (1 - mu) kappa)
#
# Sampled on standardized scales (T over sd_T, discomfort over sd_H), so the parameters are not products of each
# other. Partial pooling as Wu et al. 2023: log lambda_r ~ Normal(m_lambda, sd_lambda); each rater's leniency u_r
# and log sensitivity e_r around their group's. Every population value is per survey round (rater_group).

const HINDSIGHT_SD = 1.5            # prior sd of logit m, the hindsight share: Normal(0, 1.5)

"Per-row inputs of the rater (time columns over sdT; discomfort raw, divided by sdH inside the cost)."
struct ValueData
    T::Vector{Float64}                # the robot's time lost
    c::Vector{Float64}                # stated urgency (ones without context)
    sdT::Float64                      # training-set scale of the robot's time
    sdH::Float64                      # training-set scale of discomfort
    wgroup::Vector{Int}               # each rater's survey round (rater_group), as an index
    Cr::Vector{Float64}               # crowd column, centred and scaled on the training rows (zeros without it)
    # every limited plan (one column per x) and the robot's own run as the last column
    PT::Matrix{Float64}               # time lost
    PW::Matrix{Float64}               # worst moment
    PS::Matrix{Float64}               # total discomfort
    PN::Matrix{Float64}               # not arrived
    rW::Vector{Float64}               # the robot's worst moment
    rS::Vector{Float64}               # the robot's total discomfort
    rN::Vector{Float64}               # the robot did not arrive
    # hindsight plans, same columns (empty without hindsight)
    FT::Matrix{Float64}
    FW::Matrix{Float64}
    FS::Matrix{Float64}
    FN::Matrix{Float64}
    RX::Matrix{Float64}               # robot's-mind posterior over its own x, same grid as the plans (split)
end

"Rows `rows` of df; scales from rows `train`."
function value_data(df::DataFrame, spec, rows, train)
    col(n) = Float64.(df[rows, n])
    sdT, sdH = std(df[train, :regret_time]), std(df[train, :regret_D])
    xs = [n[length("runT@")+1:end] for n in filter(n -> startswith(n, "runT@"), names(df))]
    rcols = spec.split ? filter(n -> startswith(n, "rx@"), names(df)) : String[]
    spec.split && @assert xs == [n[length("rx@")+1:end] for n in rcols] "run and rx@ columns must share the x grid"
    pm(p, sc=1.0) = Matrix{Float64}(df[rows, [p * x for x in xs]]) ./ sc
    hm(p, sc=1.0) = spec.hindsight ? pm(p, sc) : zeros(length(rows), 0)
    pt, pw, ps = pm("runT@", sdT), pm("runW@"), pm("runS@")
    ft, fw, fs = hm("fullT@", sdT), hm("fullW@"), hm("fullS@")
    # raters presume the task was feasible, so plans pay no not-arrived penalty
    pn = zeros(size(pt))
    fn = zeros(size(ft))
    rob = (col(:regret_time) ./ sdT, col(:robot_worst), col(:robot_total), 1.0 .- col(:reached))
    # the robot's own run is one more option in both planners' sets
    pt, pw, ps, pn = (hcat(m, r) for (m, r) in zip((pt, pw, ps, pn), rob))
    if spec.hindsight
        ft, fw, fs, fn = (hcat(m, r) for (m, r) in zip((ft, fw, fs, fn), rob))
    end
    raters = sort(unique(df.rater))   # same order as rater_ids
    gs = sort(unique(df.rater_group))
    wgroup = [findfirst(==(df.rater_group[findfirst(==(r), df.rater)]), gs) for r in raters]
    crowd = spec.crowd == "none" ? zeros(length(rows)) : (col(Symbol(spec.crowd)) .- mean(df[train, spec.crowd])) ./ std(df[train, spec.crowd])
    ValueData(rob[1], spec.context ? col(:ctx_urgency) : ones(length(rows)), sdT, sdH, wgroup, crowd,
              pt, pw, ps, pn, rob[2], rob[3], rob[4], ft, fw, fs, fn,
              isempty(rcols) ? zeros(length(rows), 0) : Matrix{Float64}(df[rows, rcols]))
end

"Mean rating per row (standardized parameters); lam and u (leniency plus group level) per rater, b per row."
function value_mu(b, lam, u, d::ValueData, rater; rel, e_exec, bc, wpk, gpen, mfull)
    l = lam[rater]
    pg(v) = v isa AbstractVector ? v[d.wgroup[rater]] : v   # the row's group value
    w, G = pg(wpk), pg(gpen)
    cost_of(T, W, S, N) = d.c .* T .+ l .* (w .* W .+ (1 .- w) .* S) ./ d.sdH .+ G .* N
    cost = cost_of(d.T, d.rW, d.rS, d.rN)
    C = cost_of(d.PT, d.PW, d.PS, d.PN)                                  # [rows, plans]
    best = vec(minimum(C, dims=2))
    if !isempty(d.FT)   # hindsight: the best mixes what the robot could know and what happened
        CF = cost_of(d.FT, d.FW, d.FS, d.FN)
        # with hindsight one could at least do what the limited driver did (the hindsight plans are scored on the
        # lattice, so their pick can come out a frame worse)
        best = (1 .- pg(mfull)) .* best .+ pg(mfull) .* min.(vec(minimum(CF, dims=2)), best)
    end
    # robot's mind: its ideal is the plan at its own x; the last column (the robot's own run) is not a plan
    if !isempty(d.RX)
        meant = vec(sum(d.RX .* C[:, 1:size(d.RX, 2)], dims=2))   # cost of what the robot meant to do
        cost = cost .+ (pg(e_exec) .- 1) .* (cost .- meant)
    end
    cost = cost .- pg(rel) .* best
    eta = .-b .* cost .+ bc .* d.Cr
    # clamped so extreme costs cannot round the Beta mean to exactly 0 or 1 (numerical guard only)
    clamp.(logistic.(u[rater] .+ eta), 1e-6, 1 - 1e-6)
end

@gen function value_rater(d::ValueData, rater::Vector{Int}, n_raters::Int, pr::ValuePriors, spec)
    # every value is per survey round: rating level, time scale, exchange-rate population, spreads, precision, weights
    ng = maximum(d.wgroup)
    byr(v, r) = v[d.wgroup[r]]          # a rater's group's value
    pergroup(addr, dist, args...) = [{(addr, k)} ~ dist(args...) for k in 1:ng]
    a = pergroup(:a_g, normal, 0.0, pr.a_sd)
    log_b = pergroup(:log_b_g, normal, pr.log_b_time_mean, pr.log_b_time_sd)
    # exchange rates: each rater's around their group's mean (per_rater), else the group mean itself
    m_lam = pergroup(:m_lam_g, normal, pr.m_lambda_mean, pr.m_lambda_sd)
    if spec.per_rater
        log_sd_lam = pergroup(:log_sd_lam_g, normal, pr.log_sd_lambda_mean, pr.log_sd_lambda_sd)
        lam = [exp({(:log_lam, r)} ~ normal(byr(m_lam, r), exp(byr(log_sd_lam, r)))) for r in 1:n_raters]
    else
        lam = [exp(byr(m_lam, r)) for r in 1:n_raters]
    end
    rel = !isnan(spec.rel_fixed) ? spec.rel_fixed : logistic.(pergroup(:logit_rel, normal, 0.0, pr.logit_alpha_sd))
    e_exec = !spec.split ? 1.0 : exp.(pergroup(:log_e_exec, normal, 0.0, pr.logit_alpha_sd))
    bc = spec.crowd == "none" ? 0.0 : ({:b_crowd} ~ normal(0.0, pr.b_crowd_sd))   # crowd: leniency for busy scenes
    # worst-moment weight (prior centred on the planner's w) and not-arrived penalty (log-normal, so it is a cost)
    wpk = logistic.(pergroup(:logit_w, normal, logit(pr.w_worst_mean), pr.logit_alpha_sd))
    gpen = exp.(pergroup(:log_gpen, normal, 0.0, pr.m_lambda_sd))
    # hindsight share m: logit m ~ Normal(0, 1.5), roughly flat on (0, 1)
    mfull = !spec.hindsight ? 0.0 : logistic.(pergroup(:logit_m, normal, 0.0, HINDSIGHT_SD))
    # rater_scale: how strongly each rater reacts to costs at all, so an inattentive rater is not read as one
    # who doesn't care about pedestrians (lambda alone sets the trade-off, not the overall sensitivity)
    if spec.rater_scale
        log_sd_e = pergroup(:log_sd_e_g, normal, pr.log_tau_mean, pr.log_tau_sd)
        e = [{(:e, r)} ~ normal(0.0, exp(byr(log_sd_e, r))) for r in 1:n_raters]
    else
        e = zeros(n_raters)
    end
    if spec.rater_leniency
        log_tau = pergroup(:log_tau_g, normal, pr.log_tau_mean, pr.log_tau_sd)
        u = [{(:u, r)} ~ normal(0.0, exp(byr(log_tau, r))) for r in 1:n_raters]
    else
        u = zeros(n_raters)
    end
    log_kappa = pergroup(:log_kappa_g, normal, pr.log_kappa_mean, pr.log_kappa_sd)
    lb = [byr(log_b, r) for r in rater] .+ Float64.(e)[rater]        # each row: its rater's log time scale
    ua = Float64.(u) .+ [byr(a, r) for r in 1:n_raters]              # the group level rides on the rater's leniency
    kap = [exp(byr(log_kappa, r)) for r in rater]
    y ~ beta_vector(value_mu(exp.(lb), lam, ua, d, rater; rel, e_exec, bc, wpk, gpen, mfull), kap)
end

# addresses of one value per rater group: population values (suffix _g) and the judgment weights
group_addrs(a::Symbol, nw::Int) = [(Symbol(a, :_g), k) for k in 1:nw]
weight_addrs(a::Symbol, nw::Int) = [(a, k) for k in 1:nw]

"Every sampled address, in the order MH visits them."
function value_addrs(n_raters::Int, spec, nw::Int)
    GA(a) = group_addrs(a, nw)
    GR(a) = weight_addrs(a, nw)
    Any[GA(:a)..., GA(:log_b)..., GA(:m_lam)...,
        (spec.per_rater ? [GA(:log_sd_lam); [(:log_lam, r) for r in 1:n_raters]] : [])...,
        (isnan(spec.rel_fixed) ? GR(:logit_rel) : [])...,
        (spec.split ? GR(:log_e_exec) : [])...,
        (spec.crowd == "none" ? [] : [:b_crowd])...,
        GR(:logit_w)..., GR(:log_gpen)...,
        (spec.hindsight ? GR(:logit_m) : [])...,
        (spec.rater_scale ? [GA(:log_sd_e); [(:e, r) for r in 1:n_raters]] : [])...,
        (spec.rater_leniency ? [GA(:log_tau); [(:u, r) for r in 1:n_raters]] : [])...,
        GA(:log_kappa)...]
end

"""Posterior samples of the rater. Per draw [S]: :a, :b, :s (time-cost scale per step), :rel, :e_exec, :m_lam (log,
planner units), :sd_lam, :tau, :kappa, :b_crowd; per group [S, groups]: :ag, :logbg, :relg, :eg, :wg, :gpg (s), :mg, ...;
per rater [S, R]: :lamz (standardized), :lam (planner units), :u, :e."""
function fit_value(d::ValueData, rater, n_raters, y, pr::ValuePriors, mc::MCMCConfig, spec; rng_seed::Int=0)
    Random.seed!(rng_seed)
    nw = maximum(d.wgroup)
    GA(a) = group_addrs(a, nw)
    GR(a) = weight_addrs(a, nw)
    # start at the prior centres / zero, with the observed ratings constrained
    init = choicemap(:y => y)
    for (a, v) in ((:a, 0.0), (:log_b, pr.log_b_time_mean), (:m_lam, pr.m_lambda_mean), (:log_tau, pr.log_tau_mean), (:log_kappa, pr.log_kappa_mean))
        a == :log_tau && !spec.rater_leniency && continue
        foreach(ad -> init[ad] = v, GA(a))
    end
    if isnan(spec.rel_fixed)
        foreach(a -> init[a] = 0.0, GR(:logit_rel))
    end
    if spec.split
        foreach(a -> init[a] = 0.0, GR(:log_e_exec))
    end
    if spec.crowd != "none"
        init[:b_crowd] = 0.0
    end
    foreach(a -> init[a] = logit(pr.w_worst_mean), GR(:logit_w))
    foreach(a -> init[a] = 0.0, GR(:log_gpen))
    if spec.hindsight
        foreach(a -> init[a] = 0.0, GR(:logit_m))
    end
    if spec.rater_scale
        foreach(ad -> init[ad] = pr.log_tau_mean, GA(:log_sd_e))
        for r in 1:n_raters
            init[(:e, r)] = 0.0
        end
    end
    if spec.per_rater
        foreach(ad -> init[ad] = pr.log_sd_lambda_mean, GA(:log_sd_lam))
        for r in 1:n_raters
            init[(:log_lam, r)] = pr.m_lambda_mean
        end
    end
    if spec.rater_leniency
        for r in 1:n_raters
            init[(:u, r)] = 0.0
        end
    end
    trace, _ = generate(value_rater, (d, rater, n_raters, pr, spec), init)
    isfinite(get_score(trace)) || error("initial trace has non-finite score")

    S = (mc.n_iters - mc.burn_in) ÷ mc.thin
    out = Dict{Symbol,Any}(k => zeros(S) for k in (:a, :b, :s, :rel, :e_exec, :m_lam, :sd_lam, :tau, :kappa, :b_crowd, :m_lamz, :sd_e))
    # per group
    for k in (:ag, :logbg, :m_lamzg, :sd_lamg, :sd_eg, :taug, :kappag, :relg, :eg, :wg, :gpg, :mg)
        out[k] = zeros(S, nw)
    end
    for k in (:lamz, :lam, :u, :e)
        out[k] = zeros(S, n_raters)
    end
    to_planner = d.sdT / d.sdH        # lambda (planner units) = lambda' sd_T / sd_H
    record(tr, s) = begin
        tv(a, k) = tr[(Symbol(a, :_g), k)]   # group k's population value
        gv(a, k) = tr[(a, k)]                # group k's judgment weight
        for k in 1:nw
            out[:ag][s, k], out[:logbg][s, k], out[:m_lamzg][s, k] = tv(:a, k), tv(:log_b, k), tv(:m_lam, k)
            out[:sd_lamg][s, k] = spec.per_rater ? exp(tv(:log_sd_lam, k)) : 0.0
            out[:sd_eg][s, k] = spec.rater_scale ? exp(tv(:log_sd_e, k)) : 0.0
            out[:taug][s, k], out[:kappag][s, k] = spec.rater_leniency ? exp(tv(:log_tau, k)) : 0.0, exp(tv(:log_kappa, k))
            out[:relg][s, k] = !isnan(spec.rel_fixed) ? spec.rel_fixed : logistic(gv(:logit_rel, k))
            out[:eg][s, k] = !spec.split ? 1.0 : exp(gv(:log_e_exec, k))
            out[:wg][s, k] = logistic(gv(:logit_w, k))
            out[:gpg][s, k] = exp(gv(:log_gpen, k)) * d.sdT   # seconds
            if spec.hindsight
                out[:mg][s, k] = logistic(gv(:logit_m, k))
            end
        end
        out[:a][s], out[:b][s] = out[:ag][s, 1], exp(out[:logbg][s, 1])   # group 1
        out[:b_crowd][s] = spec.crowd == "none" ? 0.0 : tr[:b_crowd]
        out[:s][s] = out[:b][s] / d.sdT   # time-cost scale per step
        out[:rel][s], out[:e_exec][s] = out[:relg][s, 1], out[:eg][s, 1]
        out[:m_lam][s] = out[:m_lamzg][s, 1] + log(to_planner)
        out[:sd_lam][s], out[:m_lamz][s], out[:sd_e][s] = out[:sd_lamg][s, 1], out[:m_lamzg][s, 1], out[:sd_eg][s, 1]
        out[:tau][s], out[:kappa][s] = out[:taug][s, 1], out[:kappag][s, 1]
        for r in 1:n_raters
            out[:lamz][s, r] = spec.per_rater ? exp(tr[(:log_lam, r)]) : exp(out[:m_lamzg][s, d.wgroup[r]])
            out[:lam][s, r] = out[:lamz][s, r] * to_planner
            out[:u][s, r] = spec.rater_leniency ? tr[(:u, r)] : 0.0
            out[:e][s, r] = spec.rater_scale ? tr[(:e, r)] : 0.0
        end
    end
    out[:accept] = run_mh!(trace, value_addrs(n_raters, spec, nw), mc, record)
    out
end

"""Posterior predictive mean rating and log density of each row of d.
rater_free: every rating as if from an unknown rater (each draw takes leniency, sensitivity and exchange rate from
the fitted population), the prediction a rater-blind model like the GRU makes."""
function value_predictive(post, d::ValueData, rater, y; rater_free=false, seed=1)
    S, R = length(post[:a]), size(post[:u], 2)
    rng = MersenneTwister(seed)   # the new raters' draws (rater_free); seed = the config's cv.seed
    gcol = d.wgroup                                         # each rater's column of the per-group values
    pv(m, s) = post[m][s, gcol]                             # [R]: a population-level value for each rater
    E, LZ, U = if rater_free
        z() = fill(randn(rng), R)
        (reduce(vcat, (pv(:sd_eg, s) .* z())' for s in 1:S), reduce(vcat, exp.(pv(:m_lamzg, s) .+ pv(:sd_lamg, s) .* z())' for s in 1:S),
         reduce(vcat, (pv(:taug, s) .* z())' for s in 1:S))
    else
        post[:e], post[:lamz], post[:u]
    end
    MU = reduce(vcat, (value_mu(exp.(pv(:logbg, s) .+ E[s, :])[rater], LZ[s, :], U[s, :] .+ pv(:ag, s), d, rater;
                                rel=post[:relg][s, :], e_exec=post[:eg][s, :], bc=post[:b_crowd][s],
                                wpk=post[:wg][s, :], gpen=post[:gpg][s, :] ./ d.sdT, mfull=post[:mg][s, :])' for s in 1:S))
    kp(s, i) = post[:kappag][s, d.wgroup[rater[i]]]
    LP = [Distributions.logpdf(Beta(MU[s, i] * kp(s, i), (1 - MU[s, i]) * kp(s, i)), y[i]) for s in 1:S, i in eachindex(y)]
    vec(mean(MU; dims=1)), vec(logsumexp(LP; dims=1)) .- log(S)
end
