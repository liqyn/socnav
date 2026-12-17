# Fitting, held-out prediction and posterior summaries of a model spec (used by scripts/heldout.jl).

"""
Posterior predictive on rows (X, rater, y) from samples `post`:
mean predicted rating per row, and per-row log predictive density log mean_s Beta(y | mu_s, kappa_s).
"""
function predictive(post, X, rater, y)
    S = length(post[:w0])
    MU = reduce(vcat, (predict_mu(post[:w0][s], post[:w][s, :], post[:u][s, :], post[:D][s, :, :], X, rater)' for s in 1:S))  # [S,n]
    LP = [Distributions.logpdf(Beta(MU[s, i] * post[:kappa][s], (1 - MU[s, i]) * post[:kappa][s]), y[i]) for s in 1:S, i in 1:length(y)]
    vec(mean(MU; dims=1)), vec(logsumexp(LP; dims=1)) .- log(S)
end

"""Rater-blind prediction of the linear model: each posterior draw takes one new rater (intercept and, with rater
slopes, slope deviations) from the fitted population, as value_predictive(...; rater_free=true) does."""
function predictive_free(post, X; seed=1)
    S, p = length(post[:w0]), size(X, 2)
    rng = MersenneTwister(seed)   # seed = the config's cv.seed
    MU = reduce(vcat, (logistic.(post[:w0][s] .+ X * (post[:w][s, :] .+ post[:sigma][s, :] .* randn(rng, p)) .+
                                 post[:tau][s] * randn(rng))' for s in 1:S))
    vec(mean(MU; dims=1))
end

function rater_ids(df)
    raters = sort(unique(df.rater))
    idx = Dict(r => i for (i, r) in enumerate(raters))
    [idx[r] for r in df.rater], length(raters)
end

"Posterior mean and 95% interval of a fitted model's fixed effects, tau and kappa."
function param_summary(name, spec::ModelSpec, post)
    if spec.kind == "value"
        # the names in params.csv are kept as published; the unsuffixed ones are round 1 (long raters)
        r1(k) = post[k][:, 1]
        shared = [("a", r1(:a)), ("s", exp.(r1(:log_b)) ./ post[:sd_T]), ("rel", r1(:rho)), ("e_exec", r1(:epsilon)),
                  ("m_lam", r1(:mu_lambda) .+ log(post[:sd_T] / post[:sd_D])), ("sd_lam", r1(:sigma_lambda)),
                  ("b_crowd", post[:b_crowd])]
        GROUP = (("rel", :rho), ("e_exec", :epsilon), ("w_worst", :w), ("arrive_penalty_s", :G), ("hindsight_m", :m),
                 ("level_a", :a), ("log_time_scale", :log_b), ("care_mean_logz", :mu_lambda), ("care_sd", :sigma_lambda),
                 ("tau", :tau), ("kappa", :kappa))
        pergroup = [("$(k)_group$(j)", post[m][:, j]) for (k, m) in GROUP for j in 1:size(post[m], 2)]
        params = [shared; pergroup]
    else
        params = [("w0", post[:w0]); [(f, post[:w][:, j]) for (j, f) in enumerate(spec.features)]; ("tau", post[:tau]); ("kappa", post[:kappa])]
    end
    DataFrame(model=name, param=first.(params), mean=[mean(v) for (_, v) in params],
              q025=[quantile(v, 0.025) for (_, v) in params], q975=[quantile(v, 0.975) for (_, v) in params])
end

"Fit one model spec on rows `train`."
function fit_spec(cfg::Config, spec::ModelSpec, df, rater, R, train; rng_seed)
    if spec.kind == "value"
        cfg.value_priors === nothing && error("value models need a value_priors section")
        return fit_value(value_data(df, spec, findall(train), train), rater[train], R, df.y[train], cfg.value_priors,
                         cfg.mcmc, spec; rng_seed)
    end
    X = design(df, spec.features, train)
    fit_mcmc(X[train, :], rater[train], R, df.y[train], cfg.priors, cfg.mcmc; slopes=spec.rater_slopes, inter=spec.rater_leniency, rng_seed)
end

"Posterior predictive (mean rating, log density) of a fitted spec on rows `test`."
function predict_spec(spec::ModelSpec, post, df, rater, train, test)
    spec.kind == "value" && return value_predictive(post, value_data(df, spec, findall(test), train), rater[test], df.y[test])
    X = design(df, spec.features, train)
    predictive(post, X[test, :], rater[test], df.y[test])
end
