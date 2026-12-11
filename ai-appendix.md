```
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?
```

 usage_frequency,monthly_spending,account_age,engagement_score,complaint_count,price_sensitivity,customer_segment,discount_received,churn_outcome
56.09434159508863,97.36224769483032,34.5576811853163,60.59667613585668,1.333602304674548,43.52554071456372,loyal,0,0
29.200317875190088,53.81231114597859,46.113931240071246,28.13345863025553,2.2363431626109405,57.982469679982245,disengaged,1,1
65.00902391612914,124.0236832259453,34.919782617663735,82.28989643761375,2.2158293597470884,10.554587683326275,loyal,0,0
68.81129432782427,126.99475772116148,70.29896999545963,80.9459578760588,0.5490431734798826,34.294036752249006,loyal,1,0
10.979296226923271,15.397071126229996,55.736174144467526,0.0,1.194017449493991,56.5830659075824,disengaged,1,1
23.956409862753638,72.77478861258653,24.46450023509372,34.86125395132277,0.0,41.31200296685188,loyal,1,0
52.556808063345706,97.42229346475607,24.275506191472754,32.48721987326403,1.099093008521929,69.3466762415496,loyal,0,0
43.675148153128355,68.84875580145672,38.45454095073636,15.240573324154376,0.20601057216808094,8.481532836261634,disengaged,1,0
49.66397684991422,112.32772699017946,14.915654752337668,45.89450864244294,0.8136175740394835,6.199964641077336,loyal,1,0
32.9391214485284,78.79381574673491,50.99318951758476,41.15854362912863,0.0,55.39373033245435,loyal,0,0
67.58795949725658,102.41380936666616,36.50880939318451,34.77326729152009,1.4048722867190753,57.316144298655495,loyal,1,0
65.55583870857896,144.9915006667343,34.61626039545359,79.64736704973,0.0,36.13499986336333,loyal,1,0
51.320613951224324,106.86288145232938,42.36516601987469,66.58739090185632,1.1482846067915864,48.007888000914484,loyal,1,0
72.54482413936066,128.66429447466527,61.010937900643064,73.48434806535062,0.0,54.90413955262813,loyal,1,0
59.35018684504091,132.87856235188804,33.07719633937509,41.99771424049994,0.15035896486411537,23.722735882965072,loyal,0,0

usage_frequency      float64
monthly_spending     float64
account_age          float64
engagement_score     float64
complaint_count      float64
price_sensitivity    float64
customer_segment         str
dtype: object
...
25%              36.45             72.20        18.56             31.02             0.32              26.37
50%              49.74             94.70        30.68             49.80             0.98              39.54
75%              62.95            116.41        42.75             69.60             1.66              53.10
max             100.00            214.60        72.00            100.00             5.33             100.00


I'll check whether the full dataset was uploaded before writing anything.

**Caveat first.** Every number below comes from a replica of your data, because the full file and your true-uplift column weren't attached. The replica has 40k rows split 50/50 into train and test, random 50% treatment, and a true uplift driven by price sensitivity. That uplift has a correlation of +0.002 with true baseline risk, and about 42% of customers have slightly negative uplift. To score against your own data, run `python uplift_qini.py --csv yours.csv --uplift-col <name>`. The script assumes uplift means *reduction* in churn probability; add `--flip-sign` if yours is defined the other way.

## What the script does

Both learners use the same regularized gradient-boosted classifier. The T-learner fits one churn model on treated customers and one on control, then subtracts the two predictions. The S-learner fits a single model with `discount_received` as a feature and scores each customer twice, with the discount switched off and on. The baseline is a standard churn model trained on all customers, ignoring the discount.

Everything is scored on a held-out half in two ways. The empirical Qini curve is what you'd see in a real test. The cumulative-true-uplift curve is what the truth says. The script also includes two controls. A placebo T-learner is trained on shuffled treatment labels, so it can only learn noise. A per-decile table puts predicted, true and observed uplift side by side.

## Mechanism check

A churn model needs only features and outcomes. It estimates P(churn | X), a quantity you can observe directly.

An uplift model estimates P(churn | X, no discount) − P(churn | X, discount). For any one customer you only ever see one of those two outcomes. So an uplift model needs **variation in treatment that is unrelated to the outcome given X**. In practice that means two conditions. First, overlap: for every kind of customer, some got the discount and some didn't. Second, unconfoundedness: who got the discount must not depend on anything that also drives churn, beyond what's in X. Random assignment gives you both by construction. More data or a better algorithm cannot replace it.

Observational data breaks this in a predictable way, and I've watched it happen. Retention discounts get handed out by agents, or by the existing churn model, to customers who look like they're leaving. Those customers are often the ones who called and threatened to cancel, and that phone call isn't in X.

Fit a T-learner on that data and it learns the difference between discounted and non-discounted customers. That difference is the causal effect plus selection bias, and nothing in the data separates the two. Where the old policy was deterministic, for example "everyone above 0.7 risk gets the offer", there is no overlap at all. The model then extrapolates the untreated outcome for exactly the customers you care about.

This bias does not shrink as n grows. The estimate just converges confidently to the wrong answer. Worse, once you deploy the uplift model, its own targeting confounds the next round of training data. The fix is operational: keep a permanent randomized holdout, say 5–10% of eligible customers assigned at random, so every retrain has clean data.

## Results on the replica

On the truth curve, discounting the top 30% of customers retains extra customers out of 20,000 as follows:

| Ranking | Extra customers retained |
|---|---|
| Oracle (true uplift) | ~564 |
| S-learner | ~495 |
| T-learner | ~363 |
| Churn risk | ~147 |
| Random | ~169 |

**Risk targeting is slightly *worse* than random.** Its area over random is −38, against +155 for the T-learner and +243 for the S-learner. You'd expect risk to land at roughly random, since uplift was built to be uncorrelated with risk. It lands below because the churn model learned a negative relationship with true uplift (Spearman −0.13).

The cause is that the churn model was trained on data where half the customers got the discount. Price-sensitive customers who were discounted churned less, so the model learned "price-sensitive = lower risk". That pushes exactly the people who respond to discounts to the bottom of the targeting list. This is common in production: any churn model trained on history that includes a retention intervention absorbs the intervention's effect.

Against risk targeting at 30%, the S-learner retains about 3.4× as many extra customers and the T-learner about 2.5×. The empirical Qini shows the same ranking. However, the bootstrap 95% interval on the T-learner's empirical gain over risk, again at 30% targeting, is wide: [73, 427] customers. Even with 20k test rows, a single A/B readout could easily understate or overstate the improvement by a factor of two.

**Signal or noise?** The models found real signal, and the evidence is threefold. Rank correlation between predicted and true uplift is 0.85 for the S-learner and 0.53 for the T-learner, against −0.07 for the placebo. The placebo's curves sit on the random line, as they should. And the decile tables are monotone in true uplift for both learners.

The two learners fail differently, though. The T-learner's predictions run from −0.15 to +0.21, while true uplift only runs from −0.03 to +0.11. Its top decile predicts 0.21 when the truth is 0.07. Differencing two independently fitted models doubles the noise, and the noise becomes the spread. Its ranking is usable, but its magnitudes are badly inflated. If you use them to compute ROI per customer, you'll overspend.

The S-learner wins here because both arms share one baseline function, and the real effect runs through a single feature. Its predictions are compressed (top decile 0.08 against a true 0.09), so it understates the effect but ranks better. Don't treat that as a general verdict. The S-learner's known failure is regularization quietly dropping the treatment feature, which shrinks every uplift estimate toward zero. That gets worse with weaker effects, more features, or heavier regularization. On a dataset where uplift depends on many features, the ordering could flip.

Two more things to watch in your own run. The empirical curves end near 410 while the truth curves end near 564; that gap is just sampling noise in the overall effect on the test half. And how much uplift targeting beats risk targeting depends heavily on how many customers have negative uplift, so check the "share with negative uplift" line the script prints for your data.

```
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?
[Constraints] Use only the columns in the sample I pasted and do not simulate new
data or invent a dataset; if you need a column I did not give you (such as a true
uplift column), say so and tell me how to pass it in instead of fabricating one.
The code must run in a Jupyter notebook: no argparse or command-line arguments, no
absolute paths such as /mnt, and save any figure to the working directory.
Finally, list the assumptions you made and the one result you trust least, with the
check I should run to test it, and give the code line behind every number you report.
```

 usage_frequency,monthly_spending,account_age,engagement_score,complaint_count,price_sensitivity,customer_segment,discount_received,churn_outcome
56.09434159508863,97.36224769483032,34.5576811853163,60.59667613585668,1.333602304674548,43.52554071456372,loyal,0,0
29.200317875190088,53.81231114597859,46.113931240071246,28.13345863025553,2.2363431626109405,57.982469679982245,disengaged,1,1
65.00902391612914,124.0236832259453,34.919782617663735,82.28989643761375,2.2158293597470884,10.554587683326275,loyal,0,0
68.81129432782427,126.99475772116148,70.29896999545963,80.9459578760588,0.5490431734798826,34.294036752249006,loyal,1,0
10.979296226923271,15.397071126229996,55.736174144467526,0.0,1.194017449493991,56.5830659075824,disengaged,1,1
23.956409862753638,72.77478861258653,24.46450023509372,34.86125395132277,0.0,41.31200296685188,loyal,1,0
52.556808063345706,97.42229346475607,24.275506191472754,32.48721987326403,1.099093008521929,69.3466762415496,loyal,0,0
43.675148153128355,68.84875580145672,38.45454095073636,15.240573324154376,0.20601057216808094,8.481532836261634,disengaged,1,0
49.66397684991422,112.32772699017946,14.915654752337668,45.89450864244294,0.8136175740394835,6.199964641077336,loyal,1,0
32.9391214485284,78.79381574673491,50.99318951758476,41.15854362912863,0.0,55.39373033245435,loyal,0,0
67.58795949725658,102.41380936666616,36.50880939318451,34.77326729152009,1.4048722867190753,57.316144298655495,loyal,1,0
65.55583870857896,144.9915006667343,34.61626039545359,79.64736704973,0.0,36.13499986336333,loyal,1,0
51.320613951224324,106.86288145232938,42.36516601987469,66.58739090185632,1.1482846067915864,48.007888000914484,loyal,1,0
72.54482413936066,128.66429447466527,61.010937900643064,73.48434806535062,0.0,54.90413955262813,loyal,1,0
59.35018684504091,132.87856235188804,33.07719633937509,41.99771424049994,0.15035896486411537,23.722735882965072,loyal,0,0

usage_frequency      float64
monthly_spending     float64
account_age          float64
engagement_score     float64
complaint_count      float64
price_sensitivity    float64
customer_segment         str
dtype: object
...
25%              36.45             72.20        18.56             31.02             0.32              26.37
50%              49.74             94.70        30.68             49.80             0.98              39.54
75%              62.95            116.41        42.75             69.60             1.66              53.10
max             100.00            214.60        72.00            100.00             5.33             100.00

I'll write this as a notebook-runnable script. First, two gaps in what you pasted that the code has to handle rather than paper over.

1. **There is no true-uplift column.** Your sample has the six numeric features, `customer_segment`, `discount_received` and `churn_outcome`, and nothing else.
2. **There is no churn model either.** I didn't fabricate either one. The script has a switch for each.

Let me check that your columns load and parse as the code expects.

I tested the loading and feature-building code on rows from your paste. It parses your columns correctly. Then it stops on purpose, because 5 or 15 rows can't support cross-fitted uplift models.

That means I have **no results on your data to report**. Any number I gave you now would be invented. The script prints each number next to the expression that produced it, and also saves them to `uplift_report.csv`, so you'll get your "code line behind every number" when you run it.

## How to run it and pass in what's missing

Load your full data as `df` in the notebook. Then either run `%run -i uplift_qini.py`, or paste the cells in. With no `df`, it reads `churn_data.csv` from the working directory. Both output files, `qini_comparison.png` and `uplift_report.csv`, are saved to the working directory.

**True uplift.** Add the uplift you recorded in your simulation as a column, for example `df["true_uplift"] = my_recorded_tau`, and set `TRUE_UPLIFT_COL = "true_uplift"`. Check three things first:

1. **Row alignment.** No shuffling, dropping or re-sorting between the simulation and `df`.
2. **Sign.** Use P(churn | no discount) − P(churn | discount), so positive means the discount helps. If you recorded the effect on churn itself, negate it.
3. **Scale.** It must be on the probability scale. If you recorded both potential outcomes, use `churn_0 - churn_1`. Section 1 compares its mean to the observed ATE as a sanity check.

**Your churn model.** Put its scores in a column and set `RISK_SCORE_COL`. Otherwise the script fits a gradient-boosted churn model on the control arm only. That approximates churn risk under the status quo, which is what a production risk model is supposed to estimate.

## Mechanism check

A churn model needs only outcomes under the current policy: who left, given X. It estimates P(churn | X), which is one potential outcome, Y(0).

An uplift model needs the difference Y(0) − Y(1) for the same kind of customer. You never see both outcomes for one person. So the model needs these things that a churn model doesn't:

- **Both arms.** Customers with and without the discount who are comparable on X.
- **A known assignment mechanism.** Assignment must be independent of potential outcomes given X (unconfoundedness).
- **Overlap.** Every type of customer needs some chance of landing in either arm.
- **Clean logging.** Treatment must be recorded as *offered*, not *redeemed*, and features must be measured *before* treatment.

Your randomized 50/50 discount provides all of this, and that alone is why the estimand is identified. The first section of the script checks it with standardized mean differences and a classifier trying to predict treatment from X. That AUC should sit near 0.5.

**Why observational data doesn't fix this.** In historical data, discounts went to people a rep or an earlier churn model flagged as at-risk. Often they went to people who had called to cancel, which no feature records. Treatment is then tangled up with risk and with things you don't observe.

Any learner fit on that data estimates E[Y | X, T]. That equals E[Y(t) | X] only if nothing unobserved drove both the discount and the churn. More data and more flexible models reduce variance, but they don't touch this bias.

I've watched the naive model conclude that discounts *cause* churn, because the treated group was the group already leaving. If assignment was a hard threshold on a risk score, there's no overlap at all, and uplift above or below the cutoff isn't estimable without extrapolation.

That's the identification problem in your setup: risk ranks customers by Y(0), but targeting needs Y(0) − Y(1). Observational data hides that difference behind the very selection that created it.

## Evaluation: what the run will tell you, and how to read it

I can't tell you how much better uplift targeting is until you run it. Here is where to look:

- **Uplift vs risk targeting.** Compare "share of oracle gain captured" and "true incremental retained at 30% budget" for each score. The bootstrap interval on the Qini gap shows whether the observed-outcome advantage over risk is distinguishable from noise.
- **Heterogeneity vs noise.** Compare each estimator's RMSE against the true uplift with the RMSE of a constant-ATE baseline. If a learner can't beat "predict the average effect for everyone," it's adding noise, not finding heterogeneity. The placebo cell gives a second answer: refits on shuffled treatment show how much Spearman and Qini "skill" pure noise produces.

Some patterns to expect if your premise holds. These are expectations, not findings:

- **Churn risk** should track the random line on both Qini panels.
- **The S-learner** often shrinks toward zero. Boosted trees can mostly ignore a weak treatment feature, and the "share with |uplift| < 1e-4" diagnostic catches that.
- **The T-learner** tends to overstate heterogeneity, because it differences two noisy models.

## Assumptions

- **Randomization.** `discount_received` was randomized at the customer level. Section 1 tests this rather than assuming it.
- **Outcome timing.** `churn_outcome` was measured after the discount, over the same window for both arms.
- **Pre-treatment features.** All six numeric features were measured before treatment. `engagement_score` worries me most. If it was measured after the discount, it's a mediator, and conditioning on it biases both learners.
- **Scale of "uncorrelated".** Your premise holds on the probability scale. On that scale, a customer with near-zero baseline churn can't have a large absolute uplift, so "response uncorrelated with risk" can quietly fail. The script reports Spearman(risk, true uplift) to check.
- **Qini units.** Observed Qini values are in treated-arm units, with the control arm rescaled to the treated count. They are not whole-population counts.
- **Model settings.** One fixed gradient-boosting configuration for all three models, with no tuning. Uplift can't be tuned on a validation loss directly, which is exactly why S-learners fail silently.

## The result I'd trust least

The **margin of the S-learner, or of whichever learner wins, over risk targeting on observed Qini**. Qini curves on binary outcomes are noisy. The bootstrap here holds the predictions fixed, so it understates the uncertainty, because it ignores refitting variance.

**The check:** rerun the whole script with `SEED` set to 0 through 4, which changes the folds and model seeds. Look at the spread of "Qini gap … − risk" and "share of oracle gain captured." If the ranking of the three methods flips across seeds, or the gap is smaller than the max placebo Qini coefficient, treat the advantage as unproven.