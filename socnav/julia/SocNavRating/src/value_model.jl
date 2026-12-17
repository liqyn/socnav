# Our rating model: a rating is the robot's cost under the rater's own values, against the best the
# rater imagines the robot could have done.
#
#   path cost        C_r(p) = c_u T_p + lambda_r [w Dmax_p + (1 - w) Dsum_p] + G not_arrived_p
#                    T_p time lost, Dmax_p worst moment and Dsum_p total discomfort it caused, c_u the stated urgency
#                    (1 without context), lambda_r the rater's exchange rate, w the worst-moment weight, G the
#                    not-arrived penalty (the robot only: raters presume the task was feasible, so paths pay none)
#   best available   B_r = (1 - m) min C_r(limited paths, robot) + m min C_r(hindsight paths, limited paths, robot)
#                    limited paths: one per planner exchange rate x, knowing only what the robot could see
#                    (model/limited_knowledge.py); hindsight paths: knowing everyone's future; m the hindsight share
#   judged cost      J_r = C_r(robot) - rho B_r              (rho 0: cost alone, 1: cost above the best)
#   robot's goals    (spec.split) J_r += (epsilon - 1) [C_r(robot) - I_r],  I_r = sum_x P(x | moves) C_r(path at x),
#                    the cost the robot appeared to intend (epsilon < 1: unintended costs judged less harshly)
#   rating           mu = logistic(a + u_r - b_r J_r + b_crowd crowd),  b_r = exp(log b + e_r)
#                    y ~ Beta(mu kappa, (1 - mu) kappa)
#   raters           log lambda_r ~ N(mu_lambda, sigma_lambda),  u_r ~ N(0, tau),  e_r ~ N(0, sigma_e)
#
# u_r is the rater's leniency (shifts all their ratings), e_r their sensitivity (scales how far cost moves them).
# Every other value is fitted per survey round (rater_group); "round" below is that index. Time is divided by sd_T
# and discomfort by sd_D (training-set sds), so lambda is sampled unitless and converted back with sd_T / sd_D.

const HINDSIGHT_SD = 1.5            # prior sd of logit m: Normal(0, 1.5), close to flat on (0, 1)

"Per-row inputs: one row per rating (time over sd_T; discomfort raw, divided by sd_D inside the cost)."
struct ValueData
    T::Vector{Float64}                # the robot's time lost T
    c_u::Vector{Float64}              # stated urgency (ones without context)
    sd_T::Float64                     # training-set sd of the robot's time lost
    sd_D::Float64                     # training-set sd of the robot's discomfort
    round_of::Vector{Int}             # each rater's survey round, as an index
    crowd::Vector{Float64}            # crowd column, standardized on the training rows (zeros without it)
    # limited paths, one column per x, with the robot's own run as the last column
    lim_T::Matrix{Float64}
    lim_Dmax::Matrix{Float64}
    lim_Dsum::Matrix{Float64}
    lim_not_arrived::Matrix{Float64}
    robot_Dmax::Vector{Float64}
    robot_Dsum::Vector{Float64}
    robot_not_arrived::Vector{Float64}
    # hindsight paths, same columns (no columns without hindsight)
    hind_T::Matrix{Float64}
    hind_Dmax::Matrix{Float64}
    hind_Dsum::Matrix{Float64}
    hind_not_arrived::Matrix{Float64}
    P_x::Matrix{Float64}              # P(x | moves), same x grid as the paths (no columns without spec.split)
end

"Rows `rows` of df; sd_T and sd_D from rows `train`."
function value_data(df::DataFrame, spec, rows, train)
    col(n) = Float64.(df[rows, n])
    sd_T, sd_D = std(df[train, :regret_time]), std(df[train, :regret_D])
    xs = [n[length("runT@")+1:end] for n in filter(n -> startswith(n, "runT@"), names(df))]   # the x grid, as text
    px_cols = spec.split ? filter(n -> startswith(n, "rx@"), names(df)) : String[]
    spec.split && @assert xs == [n[length("rx@")+1:end] for n in px_cols] "run and rx@ columns must share the x grid"
    # the columns prefix@x for every x ("runT@" * "0.01" is "runT@0.01"), as a [rows, x] matrix over `scale`
    paths(prefix, scale=1.0) = Matrix{Float64}(df[rows, [prefix * x for x in xs]]) ./ scale
    hind(prefix, scale=1.0) = spec.hindsight ? paths(prefix, scale) : zeros(length(rows), 0)
    lT, lDmax, lDsum = paths("runT@", sd_T), paths("runW@"), paths("runS@")
    hT, hDmax, hDsum = hind("fullT@", sd_T), hind("fullW@"), hind("fullS@")
    # raters presume the task was feasible, so paths pay no not-arrived penalty
    lN = zeros(size(lT))
    hN = zeros(size(hT))
    robot = (col(:regret_time) ./ sd_T, col(:robot_worst), col(:robot_total), 1.0 .- col(:reached))
    # the robot's own run is one more option in both sets
    lT, lDmax, lDsum, lN = (hcat(m, r) for (m, r) in zip((lT, lDmax, lDsum, lN), robot))
    if spec.hindsight
        hT, hDmax, hDsum, hN = (hcat(m, r) for (m, r) in zip((hT, hDmax, hDsum, hN), robot))
    end
    raters = sort(unique(df.rater))   # same order as rater_ids
    rounds = sort(unique(df.rater_group))
    round_of = [findfirst(==(df.rater_group[findfirst(==(r), df.rater)]), rounds) for r in raters]
    crowd = spec.crowd == "none" ? zeros(length(rows)) : (col(Symbol(spec.crowd)) .- mean(df[train, spec.crowd])) ./ std(df[train, spec.crowd])
    ValueData(robot[1], spec.context ? col(:ctx_urgency) : ones(length(rows)), sd_T, sd_D, round_of, crowd,
              lT, lDmax, lDsum, lN, robot[2], robot[3], robot[4], hT, hDmax, hDsum, hN,
              isempty(px_cols) ? zeros(length(rows), 0) : Matrix{Float64}(df[rows, px_cols]))
end

"""Mean rating mu of each row. b: b_r of each row's rater (exp(log b + e_r)); lambda: each rater's exchange rate
(over sd_T / sd_D); a_u: each rater's a + u_r. The keywords are one value per round, or one value for all."""
function value_mu(b, lambda, a_u, d::ValueData, rater; rho, epsilon, b_crowd, w, G, m)
    lambda_row = lambda[rater]
    by_round(v) = v isa AbstractVector ? v[d.round_of[rater]] : v   # each row's round's value
    w_row, G_row = by_round(w), by_round(G)
    cost(T, Dmax, Dsum, not_arrived) = d.c_u .* T .+ lambda_row .* (w_row .* Dmax .+ (1 .- w_row) .* Dsum) ./ d.sd_D .+ G_row .* not_arrived
    C_robot = cost(d.T, d.robot_Dmax, d.robot_Dsum, d.robot_not_arrived)
    C_lim = cost(d.lim_T, d.lim_Dmax, d.lim_Dsum, d.lim_not_arrived)             # [rows, paths]
    B = vec(minimum(C_lim, dims=2))
    if !isempty(d.hind_T)
        C_hind = cost(d.hind_T, d.hind_Dmax, d.hind_Dsum, d.hind_not_arrived)
        # with hindsight one could at least do what the limited planner did (the hindsight paths are scored on the
        # lattice, so their pick can come out a frame worse)
        B = (1 .- by_round(m)) .* B .+ by_round(m) .* min.(vec(minimum(C_hind, dims=2)), B)
    end
    # robot's goals: what it appeared to intend is the path at its own x; the last column (its own run) is not a path
    if !isempty(d.P_x)
        I = vec(sum(d.P_x .* C_lim[:, 1:size(d.P_x, 2)], dims=2))
        C_robot = C_robot .+ (by_round(epsilon) .- 1) .* (C_robot .- I)
    end
    J = C_robot .- by_round(rho) .* B
    eta = .-b .* J .+ b_crowd .* d.crowd
    # clamped so extreme costs cannot round the Beta mean to exactly 0 or 1 (numerical guard only)
    clamp.(logistic.(a_u[rater] .+ eta), 1e-6, 1 - 1e-6)
end

@gen function value_rater(d::ValueData, rater::Vector{Int}, n_raters::Int, pr::ValuePriors, spec)
    n_rounds = maximum(d.round_of)
    of_rater(v, r) = v[d.round_of[r]]   # rater r's round's value
    per_round(name, dist, args...) = [{(name, k)} ~ dist(args...) for k in 1:n_rounds]
    a = per_round(:a, normal, 0.0, pr.a_sd)
    log_b = per_round(:log_b, normal, pr.log_b_time_mean, pr.log_b_time_sd)
    # exchange rates: each rater's around their round's mean (per_rater), else the round's mean itself
    mu_lambda = per_round(:mu_lambda, normal, pr.m_lambda_mean, pr.m_lambda_sd)
    if spec.per_rater
        log_sigma_lambda = per_round(:log_sigma_lambda, normal, pr.log_sd_lambda_mean, pr.log_sd_lambda_sd)
        lambda = [exp({(:log_lambda, r)} ~ normal(of_rater(mu_lambda, r), exp(of_rater(log_sigma_lambda, r)))) for r in 1:n_raters]
    else
        lambda = [exp(of_rater(mu_lambda, r)) for r in 1:n_raters]
    end
    rho = !isnan(spec.rel_fixed) ? spec.rel_fixed : logistic.(per_round(:logit_rho, normal, 0.0, pr.logit_alpha_sd))
    epsilon = !spec.split ? 1.0 : exp.(per_round(:log_epsilon, normal, 0.0, pr.logit_alpha_sd))
    b_crowd = spec.crowd == "none" ? 0.0 : ({:b_crowd} ~ normal(0.0, pr.b_crowd_sd))   # leniency for busy scenes
    # worst-moment weight (prior centred on the planner's w) and not-arrived penalty (log-normal, so it is a cost)
    w = logistic.(per_round(:logit_w, normal, logit(pr.w_worst_mean), pr.logit_alpha_sd))
    G = exp.(per_round(:log_G, normal, 0.0, pr.m_lambda_sd))
    m = !spec.hindsight ? 0.0 : logistic.(per_round(:logit_m, normal, 0.0, HINDSIGHT_SD))
    # e_r (rater_scale): how strongly each rater reacts to cost at all, so a rater who barely reacts is not read as
    # one who doesn't care about pedestrians (lambda_r sets only the trade-off)
    if spec.rater_scale
        log_sigma_e = per_round(:log_sigma_e, normal, pr.log_tau_mean, pr.log_tau_sd)
        e = [{(:e, r)} ~ normal(0.0, exp(of_rater(log_sigma_e, r))) for r in 1:n_raters]
    else
        e = zeros(n_raters)
    end
    # u_r (rater_leniency): how high each rater rates overall
    if spec.rater_leniency
        log_tau = per_round(:log_tau, normal, pr.log_tau_mean, pr.log_tau_sd)
        u = [{(:u, r)} ~ normal(0.0, exp(of_rater(log_tau, r))) for r in 1:n_raters]
    else
        u = zeros(n_raters)
    end
    log_kappa = per_round(:log_kappa, normal, pr.log_kappa_mean, pr.log_kappa_sd)
    log_b_row = [of_rater(log_b, r) for r in rater] .+ Float64.(e)[rater]   # log b_r = log b + e_r, per row
    a_u = Float64.(u) .+ [of_rater(a, r) for r in 1:n_raters]              # a + u_r, per rater
    kappa_row = [exp(of_rater(log_kappa, r)) for r in rater]
    y ~ beta_vector(value_mu(exp.(log_b_row), lambda, a_u, d, rater; rho, epsilon, b_crowd, w, G, m), kappa_row)
end

"Every sampled address, in the order MH visits them."
function value_addrs(n_raters::Int, spec, n_rounds::Int)
    R(name) = [(name, k) for k in 1:n_rounds]
    Any[R(:a)..., R(:log_b)..., R(:mu_lambda)...,
        (spec.per_rater ? [R(:log_sigma_lambda); [(:log_lambda, r) for r in 1:n_raters]] : [])...,
        (isnan(spec.rel_fixed) ? R(:logit_rho) : [])...,
        (spec.split ? R(:log_epsilon) : [])...,
        (spec.crowd == "none" ? [] : [:b_crowd])...,
        R(:logit_w)..., R(:log_G)...,
        (spec.hindsight ? R(:logit_m) : [])...,
        (spec.rater_scale ? [R(:log_sigma_e); [(:e, r) for r in 1:n_raters]] : [])...,
        (spec.rater_leniency ? [R(:log_tau); [(:u, r) for r in 1:n_raters]] : [])...,
        R(:log_kappa)...]
end

"""Posterior draws of the rating model, S of them. Per round [S, rounds]: :a, :log_b, :mu_lambda (log, over
sd_T / sd_D), :sigma_lambda, :sigma_e, :tau, :kappa, :rho, :epsilon, :w, :G (seconds), :m. Per rater [S, raters]:
:lambda_z (over sd_T / sd_D), :lambda (seconds per unit of discomfort), :u, :e. Per draw [S]: :b_crowd. Also :sd_T,
:sd_D and the acceptance rates (:accept). Values a model leaves out are held at their fixed value (0, or 1 for
epsilon)."""
function fit_value(d::ValueData, rater, n_raters, y, pr::ValuePriors, mc::MCMCConfig, spec; rng_seed::Int=0)
    Random.seed!(rng_seed)
    n_rounds = maximum(d.round_of)
    R(name) = [(name, k) for k in 1:n_rounds]
    # start at the prior centres / zero, with the observed ratings constrained
    init = choicemap(:y => y)
    for (name, v) in ((:a, 0.0), (:log_b, pr.log_b_time_mean), (:mu_lambda, pr.m_lambda_mean), (:log_tau, pr.log_tau_mean), (:log_kappa, pr.log_kappa_mean))
        name == :log_tau && !spec.rater_leniency && continue
        foreach(ad -> init[ad] = v, R(name))
    end
    if isnan(spec.rel_fixed)
        foreach(ad -> init[ad] = 0.0, R(:logit_rho))
    end
    if spec.split
        foreach(ad -> init[ad] = 0.0, R(:log_epsilon))
    end
    if spec.crowd != "none"
        init[:b_crowd] = 0.0
    end
    foreach(ad -> init[ad] = logit(pr.w_worst_mean), R(:logit_w))
    foreach(ad -> init[ad] = 0.0, R(:log_G))
    if spec.hindsight
        foreach(ad -> init[ad] = 0.0, R(:logit_m))
    end
    if spec.rater_scale
        foreach(ad -> init[ad] = pr.log_tau_mean, R(:log_sigma_e))
        for r in 1:n_raters
            init[(:e, r)] = 0.0
        end
    end
    if spec.per_rater
        foreach(ad -> init[ad] = pr.log_sd_lambda_mean, R(:log_sigma_lambda))
        for r in 1:n_raters
            init[(:log_lambda, r)] = pr.m_lambda_mean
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
    post = Dict{Symbol,Any}(:sd_T => d.sd_T, :sd_D => d.sd_D, :b_crowd => zeros(S))
    for k in (:a, :log_b, :mu_lambda, :sigma_lambda, :sigma_e, :tau, :kappa, :rho, :epsilon, :w, :G, :m)
        post[k] = zeros(S, n_rounds)
    end
    for k in (:lambda_z, :lambda, :u, :e)
        post[k] = zeros(S, n_raters)
    end
    to_seconds = d.sd_T / d.sd_D        # lambda = lambda_z sd_T / sd_D
    # saves draw s of the trace tr, each value on its own scale
    record(tr, s) = begin
        for k in 1:n_rounds
            post[:a][s, k], post[:log_b][s, k], post[:mu_lambda][s, k] = tr[(:a, k)], tr[(:log_b, k)], tr[(:mu_lambda, k)]
            post[:sigma_lambda][s, k] = spec.per_rater ? exp(tr[(:log_sigma_lambda, k)]) : 0.0
            post[:sigma_e][s, k] = spec.rater_scale ? exp(tr[(:log_sigma_e, k)]) : 0.0
            post[:tau][s, k] = spec.rater_leniency ? exp(tr[(:log_tau, k)]) : 0.0
            post[:kappa][s, k] = exp(tr[(:log_kappa, k)])
            post[:rho][s, k] = !isnan(spec.rel_fixed) ? spec.rel_fixed : logistic(tr[(:logit_rho, k)])
            post[:epsilon][s, k] = !spec.split ? 1.0 : exp(tr[(:log_epsilon, k)])
            post[:w][s, k] = logistic(tr[(:logit_w, k)])
            post[:G][s, k] = exp(tr[(:log_G, k)]) * d.sd_T
            if spec.hindsight
                post[:m][s, k] = logistic(tr[(:logit_m, k)])
            end
        end
        post[:b_crowd][s] = spec.crowd == "none" ? 0.0 : tr[:b_crowd]
        for r in 1:n_raters
            post[:lambda_z][s, r] = spec.per_rater ? exp(tr[(:log_lambda, r)]) : exp(post[:mu_lambda][s, d.round_of[r]])
            post[:lambda][s, r] = post[:lambda_z][s, r] * to_seconds
            post[:u][s, r] = spec.rater_leniency ? tr[(:u, r)] : 0.0
            post[:e][s, r] = spec.rater_scale ? tr[(:e, r)] : 0.0
        end
    end
    post[:accept] = run_mh!(trace, value_addrs(n_raters, spec, n_rounds), mc, record)
    post
end

"""Posterior predictive mean rating and log density of each row of d.
rater_free: every rating as if from an unknown rater (each draw takes e_r, lambda_r and u_r from the fitted round's
population), the prediction a rater-blind model like the GRU makes."""
function value_predictive(post, d::ValueData, rater, y; rater_free=false, seed=1)
    S, n_raters = size(post[:a], 1), size(post[:u], 2)
    rng = MersenneTwister(seed)   # the unknown raters' draws (rater_free); seed = the config's cv.seed
    by_rater(k, s) = post[k][s, d.round_of]                 # [raters]: each rater's round's value in draw s
    e, lambda_z, u = if rater_free
        z() = fill(randn(rng), n_raters)
        (reduce(vcat, (by_rater(:sigma_e, s) .* z())' for s in 1:S),
         reduce(vcat, exp.(by_rater(:mu_lambda, s) .+ by_rater(:sigma_lambda, s) .* z())' for s in 1:S),
         reduce(vcat, (by_rater(:tau, s) .* z())' for s in 1:S))
    else
        post[:e], post[:lambda_z], post[:u]
    end
    MU = reduce(vcat, (value_mu(exp.(by_rater(:log_b, s) .+ e[s, :])[rater], lambda_z[s, :], u[s, :] .+ by_rater(:a, s), d, rater;
                                rho=post[:rho][s, :], epsilon=post[:epsilon][s, :], b_crowd=post[:b_crowd][s],
                                w=post[:w][s, :], G=post[:G][s, :] ./ d.sd_T, m=post[:m][s, :])' for s in 1:S))
    kappa(s, i) = post[:kappa][s, d.round_of[rater[i]]]
    LP = [Distributions.logpdf(Beta(MU[s, i] * kappa(s, i), (1 - MU[s, i]) * kappa(s, i)), y[i]) for s in 1:S, i in eachindex(y)]
    vec(mean(MU; dims=1)), vec(logsumexp(LP; dims=1)) .- log(S)
end
