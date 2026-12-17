# YAML config with strict ${VAR} expansion (undefined variables raise) and strict keys.

const ENV_RE = r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}"

expand_env(x) = x
expand_env(d::AbstractDict) = Dict(String(k) => expand_env(v) for (k, v) in d)
expand_env(v::AbstractVector) = [expand_env(x) for x in v]
function expand_env(s::AbstractString)
    missing_vars = [m.captures[1] for m in eachmatch(ENV_RE, s) if !haskey(ENV, m.captures[1])]
    isempty(missing_vars) || error("undefined in \"$s\": $(join(missing_vars, ", ")) (see README)")
    replace(s, ENV_RE => m -> ENV[match(ENV_RE, m).captures[1]])
end

struct Priors
    w0_sd::Float64
    w_sd::Float64
    log_tau_mean::Float64
    log_tau_sd::Float64
    log_kappa_mean::Float64
    log_kappa_sd::Float64
    log_sigma_mean::Float64
    log_sigma_sd::Float64
end

"""A compared model. kind "linear": a Beta regression on `features` (the metrics baselines). kind "value": the
rater of value_model.jl, with its switches."""
struct ModelSpec
    kind::String
    features::Vector{String}  # linear
    rater_slopes::Bool        # linear: each weight gets partially pooled rater deviations
    context::Bool             # value: time cost scaled by the stated urgency
    per_rater::Bool           # value: each rater has their own exchange rate lambda_r
    rater_scale::Bool         # value: each rater also has their own sensitivity e_r
    split::Bool               # value: the robot's goals: what it did vs what it appeared to intend (weight epsilon)
    rel_fixed::Float64        # value: NaN fits rho, the comparison weight; a number fixes it (0: no comparison)
    crowd::String             # value: none | a column (e.g. crowd_direct) entering the rating with its own weight
    hindsight::Bool           # value: the best mixes in the plans of a planner that knows everyone's future (share m)
    rater_leniency::Bool      # each rater's own leniency (value: u_r; linear: intercept u_r)
end

linear_spec(features, slopes, leniency) =
    ModelSpec("linear", features, slopes, false, false, false, false, NaN, "none", false, leniency)

"Priors of our rating model (value_model.jl); names are the yaml keys, the comments give the math symbols."
struct ValuePriors
    a_sd::Float64            # a ~ N(0, a_sd)
    log_b_time_mean::Float64 # log b ~ N(log_b_time_mean, log_b_time_sd)
    log_b_time_sd::Float64
    b_crowd_sd::Float64      # b_crowd ~ N(0, b_crowd_sd) (crowding tests only)
    logit_alpha_sd::Float64  # sd of logit rho, logit w and log epsilon
    m_lambda_mean::Float64   # mu_lambda ~ N(m_lambda_mean, m_lambda_sd); m_lambda_sd is also the sd of log G
    m_lambda_sd::Float64
    log_sd_lambda_mean::Float64  # log sigma_lambda ~ N(log_sd_lambda_mean, log_sd_lambda_sd)
    log_sd_lambda_sd::Float64
    log_tau_mean::Float64    # log tau and log sigma_e ~ N(log_tau_mean, log_tau_sd)
    log_tau_sd::Float64
    log_kappa_mean::Float64  # log kappa ~ N(log_kappa_mean, log_kappa_sd)
    log_kappa_sd::Float64
    w_worst_mean::Float64    # prior centre of w, the planner's w
end

struct MCMCConfig
    n_iters::Int
    burn_in::Int
    thin::Int
    init_step::Float64
    adapt_every::Int
    target_accept::Float64
end

struct Config
    ratings::String
    results::String
    models::Vector{Pair{String,ModelSpec}}   # ordered as in the YAML
    priors::Priors
    value_priors::Union{ValuePriors,Nothing}
    mcmc::MCMCConfig
    seed::Int          # MCMC seed (cv.seed)
    name::String
end

"Construct struct `T` from dict `d`, requiring exactly its field names."
function strict(::Type{T}, d::AbstractDict) where {T}
    names = String.(fieldnames(T))
    extra, absent = setdiff(keys(d), names), setdiff(names, keys(d))
    isempty(extra) && isempty(absent) || error("$T: unknown keys $extra, missing keys $absent")
    T((convert(fieldtype(T, Symbol(n)), d[n]) for n in names)...)
end

"""Load the rating config; `overrides` are "section.key=value" strings (value parsed as YAML), e.g.
"run.name=my_fit" "mcmc.n_iters=500"."""
function load_config(path::AbstractString, overrides::AbstractVector{<:AbstractString}=String[])
    d = expand_env(YAML.load_file(path; dicttype=Dict{String,Any}))
    for o in overrides
        key, val = split(o, "="; limit=2)
        sec, name = split(key, "."; limit=2)
        haskey(d, sec) && sec != "models" || error("cannot override $key")
        d[sec][String(name)] = YAML.load(val)
    end
    setdiff(keys(d), ["paths", "models", "priors", "value_priors", "mcmc", "cv", "run"]) |> k -> isempty(k) || error("unknown sections $k")
    raw = YAML.load_file(path; dicttype=OrderedDict{String,Any})   # keep model order
    # a model is a feature list, {features: [...], rater_slopes: true}, or {kind: value, context: ..., per_rater: ..., ...}
    spec(v::AbstractVector) = linear_spec(String.(v), false, true)
    spec(::Nothing) = spec(String[])
    function spec(v::AbstractDict)
        kind = get(v, "kind", "linear")
        if kind != "value"
            bad = setdiff(keys(v), ["kind", "features", "rater_slopes", "rater_leniency"])
            isempty(bad) || error("model keys $bad for kind $kind")
            return linear_spec(String.(v["features"]), Bool(get(v, "rater_slopes", false)), Bool(get(v, "rater_leniency", true)))
        end
        allowed = ["kind", "context", "per_rater", "rater_scale", "split", "rel_fixed", "crowd", "hindsight", "rater_leniency"]
        setdiff(keys(v), allowed) |> k -> isempty(k) || error("model keys $k for kind value")
        b(k, default=false) = Bool(get(v, k, default))
        num(k) = Float64(something(get(v, k, nothing), NaN))
        ModelSpec(kind, String[], false, Bool(v["context"]), Bool(v["per_rater"]), b("rater_scale"), b("split"), num("rel_fixed"),
                  String(get(v, "crowd", "none")), b("hindsight"), b("rater_leniency", true))
    end
    models = [String(k) => spec(v) for (k, v) in raw["models"]]
    Config(d["paths"]["ratings"], d["paths"]["results"], models,
           strict(Priors, d["priors"]), haskey(d, "value_priors") ? strict(ValuePriors, d["value_priors"]) : nothing,
           strict(MCMCConfig, d["mcmc"]),
           d["cv"]["seed"], d["run"]["name"])
end

results_dir(cfg::Config) = joinpath(cfg.results, cfg.name)
