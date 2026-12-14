"""
The rating model: the rater model of value_model.jl and the metric regression of model.jl, fit by MCMC in Gen
and scored on held-out ratings by scripts/heldout.jl.
"""
module SocNavRating

using CSV, DataFrames, Distributions, Gen, LinearAlgebra, OrderedCollections, Printf, Random, Statistics, YAML
using LogExpFunctions: logistic, logit, logsumexp   # explicit: Gen also exports logsumexp

include("config.jl")
include("model.jl")
include("inference.jl")
include("value_model.jl")
include("evaluate.jl")

export load_config, load_ratings, fit_mcmc

end
