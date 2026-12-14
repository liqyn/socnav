# The hand-crafted scenes' effects as the rater's values change. Fits a rating model on the modelled
# ratings, then predicts every scene variant for a made-up typical rater of one group (no leniency, average
# sensitivity), changing one value at a time with the rest at their fitted posterior:
#   care   the exchange rate lambda (how much discomfort to people weighs against the robot's lost time), at the
#          population's z = -2 .. 2 rater sd
#   rel    how much the rater judges the robot against the best path it could have taken (0: outcome only)
#   w      worst moment vs total discomfort
#   m      hindsight share (models with hindsight: true)
#   rel1_care_z  rel = 1 together with care at z: the rater who shows the scenes most
#   rel1_m0_care_z  the same, judging by what the robot could know (hindsight m = 0; hindsight models)
# Also writes each real rater of the group's prediction (the average real rater = their mean).
# SCENE_POST=<file>: load the fitted posterior from it if it exists, else fit and save it there. The scene rows are not
# in the fit (train mask), so one fit serves any redesigned scenes with the same raters.
#   julia --project=julia/SocNavRating ../paper/replay/scene_sweep.jl <config.yaml> <scenes csv> <model> [group]
using SocNavRating, CSV, DataFrames, Statistics, Serialization
using SocNavRating: fit_spec, value_data, value_predictive, rater_ids, results_dir

length(ARGS) >= 3 || error("usage: scene_sweep.jl <config.yaml> <scenes csv> <model> [group]")
cfg = load_config(ARGS[1], String[])
spec = Dict(cfg.models)[ARGS[3]]
group = length(ARGS) >= 4 ? ARGS[4] : "long"
train_df = load_ratings(cfg)
test_df = CSV.read(ARGS[2], DataFrame)
n = nrow(train_df)
test_df.y = (test_df.label .* (n - 1) .+ 0.5) ./ n
all_df = vcat(train_df, test_df; cols=:intersect)
rater, R = rater_ids(all_df)
train = [trues(nrow(train_df)); falses(nrow(test_df))]
pf = get(ENV, "SCENE_POST", "")
if !isempty(pf) && isfile(pf)
    saved = deserialize(pf)
    saved.n_train == nrow(train_df) && saved.R == R || error("$pf was fitted on other ratings or raters")
    post = saved.post
else
    post = fit_spec(cfg, spec, all_df, rater, R, train; rng_seed=cfg.seed)
    isempty(pf) || serialize(pf, (post=post, n_train=nrow(train_df), R=R))
end

# one rater of the group stands in for the made-up rater: its rows are the scene variants
ri = rater[nrow(train_df) + findfirst(==(group), test_df.rater_group)]
rows = findall(i -> !train[i] && rater[i] == ri, eachindex(rater))
d = value_data(all_df, spec, rows, train)
k = d.wgroup[ri]
S = length(post[:a])
# the made-up rater's group's care population
ML = post[:m_lamzg][:, k]
SL = post[:sd_lamg][:, k]

"Mean predicted rating of each scene variant with the made-up rater's values set by `set!` on a copy of post."
function predict(set!)
    p = Dict{Symbol,Any}(key => (v isa AbstractArray ? copy(v) : v) for (key, v) in post)
    p[:e][:, ri] .= 0.0
    p[:u][:, ri] .= 0.0
    p[:lamz][:, ri] .= exp.(ML)
    set!(p)
    mu, _ = value_predictive(p, d, rater[rows], all_df.y[rows])
    mu
end

out = DataFrame[]
add(latent, value, mu) = push!(out, DataFrame(latent=latent, value=value, context=all_df.context[rows], pred=mu))
for z in -2.0:1.0:2.0
    add("care_z", z, predict(p -> (p[:lamz][:, ri] .= exp.(ML .+ z .* SL))))
end
for r in (0.0, 0.25, 0.5, 0.75, 1.0)
    add("rel", r, predict(p -> (p[:relg][:, k] .= r)))
end
for w in (0.0, 0.5, 0.9, 1.0)
    add("w_worst", w, predict(p -> (p[:wg][:, k] .= w)))
end
for z in 0.0:1.0:2.0          # the rater who shows the scenes most: judges fully against the best path, and cares
    function judge_fully!(p)
        p[:relg][:, k] .= 1.0
        p[:lamz][:, ri] .= exp.(ML .+ z .* SL)
    end
    add("rel1_care_z", z, predict(judge_fully!))
end
if spec.hindsight
    for m in (0.0, 0.5, 1.0)
        add("hindsight_m", m, predict(p -> (p[:mg][:, k] .= m)))
    end
    for z in 0.0:1.0:2.0      # as rel1_care_z, and judging by what the robot could know (no hindsight)
        function judge_fully_no_hindsight!(p)
            p[:relg][:, k] .= 1.0
            p[:mg][:, k] .= 0.0
            p[:lamz][:, ri] .= exp.(ML .+ z .* SL)
        end
        add("rel1_m0_care_z", z, predict(judge_fully_no_hindsight!))
    end
end
add("fitted", NaN, predict(p -> nothing))
real = findall(i -> !train[i] && all_df.rater_group[i] == group, eachindex(rater))
dr = value_data(all_df, spec, real, train)
mur, _ = value_predictive(post, dr, rater[real], all_df.y[real])
push!(out, DataFrame(latent="real_rater", value=float.(rater[real]), context=all_df.context[real], pred=mur))
o = mkpath(joinpath(results_dir(cfg), "scene_sweep"))
CSV.write(joinpath(o, "$(ARGS[3])_$(group).csv"), reduce(vcat, out))
fitted = Dict(:care_z => 0.0, :rel => mean(post[:relg][:, k]), :w_worst => mean(post[:wg][:, k]),
              :hindsight_m => mean(post[:mg][:, k]), :m_lamz => mean(ML), :sd_lam => mean(SL))
CSV.write(joinpath(o, "$(ARGS[3])_$(group)_fitted.csv"), DataFrame(param=string.(keys(fitted)), mean=collect(values(fitted))))
println("wrote $o")
