# MCMC: component-wise Gaussian random-walk Metropolis-Hastings, with per-parameter step sizes
# adapted toward a target acceptance rate during burn-in (frozen afterwards, so the chain is valid).

@gen function drift(trace, addr, step::Float64)
    {addr} ~ normal(trace[addr], step)
end

"""
Fit the rating model to rows (X, rater, y). Returns a Dict with posterior sample matrices
`:w0`[S], `:w`[S,p], `:u`[S,R], `:D`[S,R,p], `:sigma`[S,p] (rater-slope sds), `:tau`[S], `:kappa`[S], and the post-burn-in acceptance rates.
"""
function fit_mcmc(X::Matrix{Float64}, rater::Vector{Int}, n_raters::Int, y::Vector{Float64},
             pr::Priors, mc::MCMCConfig; slopes::Bool=false, inter::Bool=true, rng_seed::Int=0)
    Random.seed!(rng_seed)
    p = size(X, 2)
    addrs = latent_addrs(p, n_raters, slopes, inter)
    # start at the prior means / zero, with the observed ratings constrained
    init = choicemap(:y => y, :w0 => 0.0, :log_kappa => pr.log_kappa_mean)
    if inter
        init[:log_tau] = pr.log_tau_mean
    end
    for j in 1:p
        init[(:w, j)] = 0.0
    end
    if inter
        for r in 1:n_raters
            init[(:u, r)] = 0.0
        end
    end
    if slopes
        for j in 1:p
            init[(:log_sigma, j)] = pr.log_sigma_mean
            for r in 1:n_raters
                init[(:d, r, j)] = 0.0
            end
        end
    end
    all(0 .< y .< 1) || error("ratings must be strictly inside (0, 1); squeeze them first")
    trace, _ = generate(rating_model, (X, rater, n_raters, pr, slopes, inter), init)
    isfinite(get_score(trace)) || error("initial trace has non-finite score")

    S = (mc.n_iters - mc.burn_in) ÷ mc.thin
    out = Dict{Symbol,Any}(:w0 => zeros(S), :w => zeros(S, p), :u => zeros(S, n_raters), :D => zeros(S, n_raters, p), :tau => zeros(S), :kappa => zeros(S),
                           :sigma => zeros(S, p))   # rater-slope sds (zeros without rater slopes)
    record(trace, s) = begin
        out[:w0][s] = trace[:w0]
        for j in 1:p
            out[:w][s, j] = trace[(:w, j)]
        end
        if inter
            for r in 1:n_raters
                out[:u][s, r] = trace[(:u, r)]
            end
        end
        if slopes
            for j in 1:p, r in 1:n_raters
                out[:D][s, r, j] = trace[(:d, r, j)]
            end
            for j in 1:p
                out[:sigma][s, j] = exp(trace[(:log_sigma, j)])
            end
        end
        out[:tau][s] = inter ? exp(trace[:log_tau]) : 0.0
        out[:kappa][s] = exp(trace[:log_kappa])
    end
    out[:accept] = run_mh!(trace, addrs, mc, record)
    out
end

"""Component-wise adaptive random-walk MH over `addrs`; calls record(trace, s) for each kept sample.
Returns post-burn-in acceptance rates."""
function run_mh!(trace, addrs, mc::MCMCConfig, record)
    step = Dict(a => mc.init_step for a in addrs)
    acc = Dict(a => 0 for a in addrs)
    acc_post = Dict(a => 0 for a in addrs)
    s = 0
    for it in 1:mc.n_iters
        for a in addrs
            trace, ok = mh(trace, drift, (a, step[a]))
            acc[a] += ok
            if it > mc.burn_in
                acc_post[a] += ok
            end
        end
        if it <= mc.burn_in && it % mc.adapt_every == 0
            for a in addrs
                rate = acc[a] / mc.adapt_every
                step[a] *= exp(rate - mc.target_accept)   # widen if accepting too often, shrink if too rarely
                acc[a] = 0
            end
        end
        if it > mc.burn_in && (it - mc.burn_in) % mc.thin == 0
            s += 1
            record(trace, s)
        end
    end
    n_post = mc.n_iters - mc.burn_in
    Dict(string(a) => acc_post[a] / n_post for a in addrs)
end
