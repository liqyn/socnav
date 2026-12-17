# Fit each rating model on the modelled ratings, then predict a held-out ratings table (e.g. one held-out
# environment). Reports, per model: correlation and mean log predictive density, and the
# within-item correlation (predicted vs actual across raters of the same trajectory and context), which
# measures how well the model explains individual differences rather than item differences.
#   julia --project=julia/SocNavRating julia/SocNavRating/scripts/heldout.jl <config.yaml> <heldout ratings.csv> [section.key=value ...]
using SocNavRating, CSV, DataFrames, Statistics
using SocNavRating: fit_spec, predict_spec, rater_ids, results_dir, value_predictive, value_data, predictive_free, design

length(ARGS) >= 2 || error("usage: heldout.jl <config.yaml> <heldout ratings.csv> [section.key=value ...]")
cfg = load_config(ARGS[1], ARGS[3:end])
train_df = load_ratings(cfg)
test_df = CSV.read(ARGS[2], DataFrame)
if eltype(train_df.rater) != eltype(test_df.rater)   # one file's ids read as numbers, the other's as text
    train_df.rater = string.(train_df.rater)
    test_df.rater = string.(test_df.rater)
end
n = nrow(train_df)
test_df.y = (test_df.label .* (n - 1) .+ 0.5) ./ n            # same squeeze as the training labels
all_df = vcat(train_df, test_df; cols=:intersect)
rater, R = rater_ids(all_df)
train = [trues(nrow(train_df)); falses(nrow(test_df))]
test = .!train
item = string.(test_df.idx, "|", test_df.context)

"Correlation of predicted and actual after removing each item's mean from both (items with >= 3 raters)."
function within_item_r(pred, label, item)
    d = DataFrame(p=pred, l=label, i=item)
    transform!(groupby(d, :i), :p => (x -> x .- mean(x)) => :pc, :l => (x -> x .- mean(x)) => :lc, nrow => :k)
    d = d[d.k .>= 3, :]
    nrow(d) == 0 ? (NaN, 0) : (cor(d.pc, d.lc), nrow(d))     # NaN when every item has a single rater
end

rows, preds, pars = DataFrame[], DataFrame[], DataFrame[]
for (name, spec) in cfg.models
    t = @elapsed post = fit_spec(cfg, spec, all_df, rater, R, train; rng_seed=cfg.seed)
    mu, lpd = predict_spec(spec, post, all_df, rater, train, test)
    # rater-blind: each draw takes a new rater from their group's fitted population (as for a rater never seen)
    free = spec.kind == "value" ?
           first(value_predictive(post, value_data(all_df, spec, findall(test), train), rater[test], all_df.y[test]; rater_free=true, seed=cfg.seed)) :
           predictive_free(post, design(all_df, spec.features, train)[test, :]; seed=cfg.seed)
    push!(pars, SocNavRating.param_summary(name, spec, post))
    if get(ENV, "HELDOUT_DRAWS", "") == "1"   # every draw of the shared values, for convergence checks across seeds
        S = size(post[:kappa], 1)
        D = DataFrame(model=fill(name, S), draw=1:S)
        for (k, v) in post
            if v isa AbstractVector{<:Real} && length(v) == S
                D[!, string(k)] = v
            elseif v isa AbstractMatrix{<:Real} && size(v, 1) == S && size(v, 2) <= 4
                foreach(j -> D[!, "$(k)_$j"] = v[:, j], 1:size(v, 2))
            end
        end
        mkpath(joinpath(results_dir(cfg), "heldout")); CSV.write(joinpath(results_dir(cfg), "heldout", "draws_$name.csv"), D)
    end
    wr, nw = within_item_r(mu, test_df.label, item)
    println(rpad(name, 26), " r=", round(cor(mu, test_df.label); digits=3), "  lpd=", round(mean(lpd); digits=3),
            "  within-item r=", round(wr; digits=3), " (n=$nw)  rater-blind r=", round(cor(free, test_df.label); digits=3), "  ", round(t; digits=1), "s")
    push!(preds, DataFrame(model=name, rater=test_df.rater, idx=test_df.idx, context=test_df.context,
                           label=test_df.label, pred=mu, lpd=lpd, pred_free=free))
    push!(rows, DataFrame(model=name, r=cor(mu, test_df.label), mean_lpd=mean(lpd), within_item_r=wr, r_free=cor(free, test_df.label), n=length(mu)))
end
out = mkpath(joinpath(results_dir(cfg), "heldout"))
CSV.write(joinpath(out, "summary.csv"), reduce(vcat, rows))
CSV.write(joinpath(out, "predictions.csv"), reduce(vcat, preds))
CSV.write(joinpath(out, "params.csv"), reduce(vcat, pars; cols=:union))   # fitted values (posterior mean, 95%)
println("wrote $out")
