# Ratings table (scripts/inputs/paths_ratings.py) and the linear models' design matrix.

"""
Ratings table with columns used here: rater, label, and every feature column.
Adds `y`: labels squeezed into (0, 1) as (y(n-1) + 0.5)/n (Smithson & Verkuilen 2006),
since the Beta likelihood is undefined at exactly 0 and 1.
"""
function load_ratings(cfg::Config)
    df = CSV.read(cfg.ratings, DataFrame)
    n = nrow(df)
    df.y = (df.label .* (n - 1) .+ 0.5) ./ n
    df
end

"Design matrix for `features`, z-scored with the statistics of rows `train`."
function design(df::DataFrame, features::Vector{String}, train::AbstractVector{Bool})
    X = isempty(features) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, features])
    mu = mean(X[train, :]; dims=1)
    sd = std(X[train, :]; dims=1)
    sd[sd .== 0] .= 1.0
    (X .- mu) ./ sd
end

# Generative rating model.
#
#   w0 ~ Normal(0, w0_sd);  w_j ~ Normal(0, w_sd)
#   log tau ~ Normal(.);    u_r ~ Normal(0, tau)          rater intercepts
#   log kappa ~ Normal(.)                                 Beta concentration
#   optional rater slopes (partial pooling of each weight across raters):
#   log sigma_j ~ Normal(.);  d_rj ~ Normal(0, sigma_j)
#   y_i ~ Beta(mu_i kappa, (1 - mu_i) kappa),  mu_i = logistic(w0 + x_i'(w + d_rater(i)) + u_rater(i))

"Independent Beta observations as one vector-valued choice, so each MH step scores all ratings in one call."
struct BetaVector <: Gen.Distribution{Vector{Float64}} end
const beta_vector = BetaVector()

function Gen.logpdf(::BetaVector, y::AbstractVector, mu::AbstractVector, kappa::Real)
    s = 0.0
    @inbounds for i in eachindex(y)
        s += Distributions.logpdf(Beta(mu[i] * kappa, (1 - mu[i]) * kappa), y[i])
    end
    s
end
Gen.random(::BetaVector, mu::AbstractVector, kappa::Real) = [rand(Beta(m * kappa, (1 - m) * kappa)) for m in mu]
# a precision per row (the value model: its rater group's)
function Gen.logpdf(::BetaVector, y::AbstractVector, mu::AbstractVector, kappa::AbstractVector)
    s = 0.0
    @inbounds for i in eachindex(y)
        s += Distributions.logpdf(Beta(mu[i] * kappa[i], (1 - mu[i]) * kappa[i]), y[i])
    end
    s
end
Gen.random(::BetaVector, mu::AbstractVector, kappa::AbstractVector) = [rand(Beta(m * k, (1 - m) * k)) for (m, k) in zip(mu, kappa)]
Gen.is_discrete(::BetaVector) = false
Gen.has_output_grad(::BetaVector) = false
Gen.has_argument_grads(::BetaVector) = (false, false)
(d::BetaVector)(mu, kappa) = Gen.random(d, mu, kappa)

"""Linear predictor mu for rows of X; `rater` holds integer rater ids; D[R,p] rater slope deviations
(zeros without rater slopes)."""
predict_mu(w0, w, u, D, X, rater) = logistic.(w0 .+ X * w .+ vec(sum(X .* D[rater, :]; dims=2)) .+ u[rater])

@gen function rating_model(X::Matrix{Float64}, rater::Vector{Int}, n_raters::Int, pr::Priors, slopes::Bool, inter::Bool)
    p = size(X, 2)
    w0 ~ normal(0.0, pr.w0_sd)
    w = [{(:w, j)} ~ normal(0.0, pr.w_sd) for j in 1:p]
    if inter
        log_tau = {:log_tau} ~ normal(pr.log_tau_mean, pr.log_tau_sd)
        u = [{(:u, r)} ~ normal(0.0, exp(log_tau)) for r in 1:n_raters]
    else
        u = zeros(n_raters)   # no rater intercepts (rater_leniency: false)
    end
    D = zeros(n_raters, p)
    if slopes
        for j in 1:p
            ls = {(:log_sigma, j)} ~ normal(pr.log_sigma_mean, pr.log_sigma_sd)
            for r in 1:n_raters
                D[r, j] = {(:d, r, j)} ~ normal(0.0, exp(ls))
            end
        end
    end
    log_kappa ~ normal(pr.log_kappa_mean, pr.log_kappa_sd)
    y ~ beta_vector(predict_mu(w0, Float64.(w), Float64.(u), D, X, rater), exp(log_kappa))
end

"All scalar latent addresses of the model, in a fixed order."
latent_addrs(p::Int, n_raters::Int, slopes::Bool, inter::Bool=true) =
    Any[:w0; [(:w, j) for j in 1:p]; (inter ? [:log_tau; [(:u, r) for r in 1:n_raters]] : [])...; :log_kappa;
        (slopes ? [[(:log_sigma, j) for j in 1:p]; [(:d, r, j) for j in 1:p for r in 1:n_raters]] : [])]
