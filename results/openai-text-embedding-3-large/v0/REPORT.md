# Residual adapter on OpenAI embeddings — NFCorpus results

Embeddings: `text-embedding-3-large` (3072 dims, created 2026-12-12T19:27:26). Profile: full. Total runtime 29.9 min.

Data: 3633 abstracts; 2590 train / 324 dev / 323 test queries; 38.2 relevant papers per test query on average.

![headline](figures/headline.png)

## Success criteria (fixed before running)

| Criterion | Result | Evidence |
|---|---|---|
| Significant nDCG@10 gain over raw (CI excludes 0, p<0.05) | ❌ not met | Δ +0.0137, 95% CI [-0.0039, +0.0309], p=0.11 |
| Shuffled-label control shows no gain | ✅ met | Δ -0.2745, Δ -0.2387, Δ -0.2700 |
| Rhyme control stays near raw on unseen groups | ❌ not met | Δ +0.0134, Δ +0.0034, Δ +0.0116 |
| No substantial out-of-domain drop (<0.02 nDCG on SciFact, λ=0) | ❌ not met | SciFact 0.7719 → 0.7507 |

## Main result (test set)

Selected on dev: residual adapter, bottleneck r=256, τ=0.05, lr=0.0001, dropout=0.1. 1,582,336 parameters. Adapter numbers are seed 0; across 5 seeds nDCG@10 = 0.4358 ± 0.0050.

| Metric | BM25 | Raw 3-large | + Adapter | Δ vs raw | 95% CI | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| ndcg@10 | 0.3117 | 0.4215 | **0.4352** | +0.0137 (+3.2%) | [-0.0039, +0.0309] | 0.11 |
| recall@10 | 0.1529 | 0.2122 | **0.2134** | +0.0011 (+0.5%) | [-0.0140, +0.0167] | 0.38 |
| recall@100 | 0.2454 | 0.3907 | **0.4413** | +0.0506 (+12.9%) | [+0.0331, +0.0691] | 1.6e-07 |
| mrr@10 | 0.5218 | 0.6270 | **0.6544** | +0.0274 (+4.4%) | [-0.0033, +0.0585] | 0.059 |
| map@100 | 0.1417 | 0.2090 | **0.2282** | +0.0192 (+9.2%) | [+0.0062, +0.0328] | 7.8e-06 |

Per query (nDCG@10): **121 better, 98 unchanged, 104 worse** out of 323.

![per-query deltas](figures/per_query_deltas.png)

## Adapter variants (test, mean over seeds; each tuned on dev)

| Variant | Params | nDCG@10 | ± | Δ vs raw (seed 0) | p |
|---|---|---|---|---|---|
| residual (query-only) | 1,582,336 | 0.4352 | 0.0050 | +0.0137 | 0.11 |
| linear residual (no GELU) | 1,582,336 | 0.4257 | 0.0049 | +0.0109 | 0.29 |
| full linear (d x d) | 9,440,256 | 0.4682 | 0.0055 | +0.0545 | 1.3e-06 |
| residual symmetric | 1,582,336 | 0.4541 | 0.0114 | +0.0441 | 4.5e-05 |

## Where it helps

![breakdowns](figures/breakdowns.png)

**Word overlap between query and its relevant papers**

| Bucket | n | Raw | Adapter | Δ | % better | % worse |
|---|---|---|---|---|---|---|
| low overlap (<0.08) | 106 | 0.2485 | 0.2684 | +0.0199 | 30% | 27% |
| mid (0.08-0.24) | 109 | 0.4744 | 0.4864 | +0.0120 | 42% | 40% |
| high (>=0.24) | 108 | 0.5378 | 0.5471 | +0.0092 | 40% | 29% |

**Query length**

| Bucket | n | Raw | Adapter | Δ | % better | % worse |
|---|---|---|---|---|---|---|
| 1 word | 103 | 0.4556 | 0.4572 | +0.0016 | 24% | 30% |
| 2-3 words | 89 | 0.3889 | 0.4166 | +0.0276 | 39% | 30% |
| 4+ words | 131 | 0.4168 | 0.4305 | +0.0137 | 47% | 35% |

## Data efficiency

![data efficiency](figures/data_efficiency.png)

| Training queries | nDCG@10 (mean ± sd) |
|---|---|
| 259 (10%) | 0.4203 ± 0.0021 |
| 647 (25%) | 0.4159 ± 0.0066 |
| 1295 (50%) | 0.4195 ± 0.0010 |
| 2590 (100%) | 0.4352 ± 0.0050 |
| raw (no training) | 0.4215 |

## Shorter vectors

Prefix-truncated and re-normalized vectors (how text-embedding-3 `dimensions` works).

![dims](figures/dims.png)

| Dims | Raw | Adapter |
|---|---|---|
| 256 | 0.3802 | 0.3821 |
| 1024 | 0.4081 | 0.4218 |
| 3072 | 0.4215 | 0.4358 |

## Out-of-domain check (SciFact) and the stay-close penalty

The NFCorpus-trained query adapter applied unchanged to SciFact claims. λ penalizes how far the adapted query moves from the original.

![stay close](figures/stay_close.png)

| λ | NFCorpus test | SciFact (raw 0.7719) | SciFact Δ | mean cos(q′, q) |
|---|---|---|---|---|
| 0.0 | 0.4352 | 0.7507 | -0.0212 | 0.647 |
| 1.0 | 0.4494 | 0.7460 | -0.0259 | 0.751 |
| 5.0 | 0.4434 | 0.7701 | -0.0017 | 0.935 |
| 20.0 | 0.4371 | 0.7742 | +0.0024 | 0.989 |

## Negative controls

![controls](figures/controls.png)

**Shuffled labels.** Same pipeline and hyperparameters, queries paired with another query's papers, trained a fixed 10 epochs (no early stopping on real labels).

| Seed | Fit on its (shuffled) training labels | Test nDCG@10 | Δ vs raw | 95% CI |
|---|---|---|---|---|
| 0 | 0.0251 → 0.2101 | 0.1470 | -0.2745 | [-0.3062, -0.2426] |
| 1 | 0.0216 → 0.2469 | 0.1828 | -0.2387 | [-0.2675, -0.2101] |
| 2 | 0.0102 → 0.2163 | 0.1515 | -0.2700 | [-0.3007, -0.2399] |

**Rhyme (information not there).** 6000 words; queries train/dev/test = 785/162/211, split by rhyme group. Positives rhyme but end in different letters. Chance recall@10 ≈ 0.0099. Example test items: *abattoir* → ahr, are, bar, car; *acquisition* → clinician, dietitian, physician; *addition* → clinician, dietitian, physician

| | Seen groups (train) nDCG@10 | Unseen groups (test) nDCG@10 | Test recall@10 |
|---|---|---|---|
| Raw | 0.0355 | 0.0249 | 0.0257 |
| Adapter seed 0 | 0.9357 | 0.0383 | 0.0522 |
| Adapter seed 1 | 0.9274 | 0.0283 | 0.0438 |
| Adapter seed 2 | 0.9299 | 0.0365 | 0.0438 |

## Leakage check

4 test queries are exact text duplicates of training queries; 5 have a training query with cosine ≥ 0.95 (6 flagged in total). Excluding them: Δ nDCG@10 = +0.0118 (CI [-0.0058, +0.0294], p=0.18, n=317).

## Cost

- Parameters: 1,582,336 (~6.3 MB float32)
- Training time (CPU, seed 0, incl. per-epoch dev evaluation): 14 s
- Added latency per query (CPU, batch of 1): 298 µs
- Corpus re-embedding needed: none (query-only adapter)

## Before / after examples

Grade: 2 = directly cited, 1 = indirectly relevant, · = not labeled relevant.

### top gain: “chanterelle mushrooms”

1 relevant papers. nDCG@10 0.000 → 1.000

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Vitamin D and sterol composition of 10 types of mushrooms from retail suppliers in the Uni | · | Phytochemicals for breast cancer prevention by targeting aromatase. | 1 |
| 2 | Influence of storage and household processing on the agaritine content of the cultivated A | · | The immunobiology of mushrooms. | · |
| 3 | Chemical composition and nutritional value of the most widely appreciated cultivated mushr | · | Mushrooms, tumors, and immunity: an update. | · |
| 4 | Fatal fulminant hepatitis associated with Ganoderma lucidum (Lingzhi) mushroom powder. | · | Influence of storage and household processing on the agaritine content of the cultivated A | · |
| 5 | Ergocalciferol from mushrooms or supplements consumed with a standard meal increases 25-hy | · | Dietary intakes of mushrooms and green tea combine to reduce the risk of breast cancer in  | · |

### top gain: “Vitamin C-Enriched Bacon”

1 relevant papers. nDCG@10 0.301 → 1.000

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Survey of naturally and conventionally cured commercial frankfurters, ham, and bacon for p | · | Effects of vitamins C and E on N-nitroso compound formation, carcinogenesis, and cancer. | 2 |
| 2 | Flaxseed fed pork: n-3 fatty acid enrichment and contribution to dietary recommendations. | · | Effect of vitamin C supplements on urinary oxalate and pH in calcium stone-forming patient | · |
| 3 | Effect of vitamin C supplements on physical performance. | · | Survey of naturally and conventionally cured commercial frankfurters, ham, and bacon for p | · |
| 4 | Beyond celery and starter culture: advances in natural/organic curing processes in the Uni | · | Nutritional composition of dry-cured ham and its role in a healthy diet. | · |
| 5 | High-dose ascorbic acid increases intercourse frequency and improves mood: a randomized co | · | Effect of vitamin C supplements on physical performance. | · |

### top gain: “rickets”

3 relevant papers. nDCG@10 0.296 → 0.852

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Cretinism revisited. | · | Vitamin D: extraskeletal health. | 1 |
| 2 | Vitamin D: extraskeletal health. | 1 | Treatment of Hypovitaminosis D in Infants and Toddlers | · |
| 3 | VITAMIN D: A D-LIGHTFUL SOLUTION FOR HEALTH | · | Low Vitamin D Status: Definition, Prevalence, Consequences and Correction | 1 |
| 4 | Treatment of Hypovitaminosis D in Infants and Toddlers | · | VITAMIN D: A D-LIGHTFUL SOLUTION FOR HEALTH | · |
| 5 | Skeletal health in adult patients with classic galactosemia. | · | West syndrome in an infant with vitamin B12 deficiency in the absence of macrocytic anaemi | · |

### top gain: “cocaine”

32 relevant papers. nDCG@10 0.293 → 0.801

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Cue-induced cocaine craving: neuroanatomical specificity for drug users and drug stimuli. | 1 | Cue-induced cocaine craving: neuroanatomical specificity for drug users and drug stimuli. | 1 |
| 2 | Atrial fibrillation associated with chocolate intake abuse and chronic salbutamol inhalati | · | Obesity and addiction: neurobiological overlaps. | 1 |
| 3 | The spermicidal potency of Coca-Cola and Pepsi-Cola. | · | Food and drug reward: overlapping circuits in human obesity and addiction. | 1 |
| 4 | Christmas gingerbread (Lebkuchen) and Christmas cheer--review of the potential role of moo | · | Changes in brain activation associated with reward processing in smokers and nonsmokers. A | 1 |
| 5 | Flavanols, the Kuna, Cocoa Consumption, and Nitric Oxide | · | Does food addiction exist? A phenomenological discussion based on the psychiatric classifi | 1 |

### top loss: “shelf life”

1 relevant papers. nDCG@10 1.000 → 0.000

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Oxidative stability and shelf-life evaluation of selected culinary oils. | 1 | Longevity. The allostatic load of dietary restriction. | · |
| 2 | Protein methionine content and MDA-lysine adducts are inversely related to maximum life sp | · | The long lifespan and low turnover of human islet beta cells estimated by mathematical mod | · |
| 3 | Jam processing and storage effects on blueberry polyphenolics and antioxidant capacity. | · | Macronutrient balance and lifespan | · |
| 4 | The effect of blood removal on oxidation and shelf life of broiler breast meat. | · | Longevity and diet. Myth or pragmatism? | · |
| 5 | The long lifespan and low turnover of human islet beta cells estimated by mathematical mod | · | Why human lifespan is rapidly increasing: solving "longevity riddle" with "revealed-slow-a | · |

### top loss: “chlorophyll”

4 relevant papers. nDCG@10 0.586 → 0.113

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Effects of chlorophyll and chlorophyllin on low-dose aflatoxin B(1) pharmacokinetics in hu | 1 | Iris color and macular pigment optical density. | · |
| 2 | Disseminated chlorellosis in a dog. | · | The influence of dietary lutein and zeaxanthin on visual performance. | · |
| 3 | Natural compounds in the human diet and their ability to bind mutagens prevents DNA-mutage | 1 | Vitamin B12 sources and bioavailability. | · |
| 4 | Assessment of vitamin and carotenoid concentrations of emerging food products: edible micr | · | gamma-Irradiation dose: effects on baby-leaf spinach ascorbic acid, carotenoids, folate, a | · |
| 5 | High Accumulation and Subcellular Distribution of Thallium in Green Cabbage (Brassica Oler | · | Dietary modification of human macular pigment density. | · |

### random: “okra”

1 relevant papers. nDCG@10 0.387 → 0.356

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Roselle (Hibiscus sabdariffa L.) and soybean oil effects on quality characteristics of por | · | Efficacy of purslane in the treatment of oral lichen planus. | · |
| 2 | Hibiscus sabdariffa extract inhibits obesity and fat accumulation, and improves liver stea | · | The Association of Consumption of Fruits/Vegetables with Decreased Risk of Glaucoma among  | · |
| 3 | Glucoraphanin and 4-hydroxyglucobrassicin contents in seeds of 59 cultivars of broccoli, r | · | Microstructure and in vitro beta carotene bioaccessibility of heat processed orange fleshe | · |
| 4 | Hibiscus sabdariffa L. extracts inhibit the mutagenicity in microsuspension assay and the  | · | Stability of carotenoids, total phenolics and in vitro antioxidant capacity in the thermal | · |
| 5 | Steam cooking significantly improves in vitro bile acid binding of collard greens, kale, m | 1 | Citrus limonoids: analysis, bioactivity, and biomedical prospects. | · |

### random: “Can antioxidant-rich spices counteract the effects of a high-fat meal?”

2 relevant papers. nDCG@10 0.613 → 0.613

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | A High Antioxidant Spice Blend Attenuates Postprandial Insulin and Triglyceride Responses  | 2 | A High Antioxidant Spice Blend Attenuates Postprandial Insulin and Triglyceride Responses  | 2 |
| 2 | Effect of dietary antioxidants on postprandial endothelial dysfunction induced by a high-f | · | Effect of dietary antioxidants on postprandial endothelial dysfunction induced by a high-f | · |
| 3 | Bioavailability of herbs and spices in humans as determined by ex vivo inflammatory suppre | · | Effect of spiced food on metabolic rate. | · |
| 4 | Effect of spiced food on metabolic rate. | · | Postprandial plasma adiponectin decreases after glucose and high fat meal and is independe | · |
| 5 | Postprandial anti-inflammatory and antioxidant effects of extra virgin olive oil. | · | Total and soluble oxalate content of some Indian spices. | · |

### random: “deafness”

5 relevant papers. nDCG@10 0.000 → 0.000

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | Cretinism revisited. | · | Total visual blindness is protective against breast cancer. | · |
| 2 | Total visual blindness is protective against breast cancer. | · | Maternal and neonatal vitamin B12 deficiency detected through expanded newborn screening-- | · |
| 3 | Irreversible subacute sclerotic combined degeneration of the spinal cord in a vegan subjec | · | Cretinism revisited. | · |
| 4 | Cow's milk allergy is associated with recurrent otitis media during childhood. | · | Iodine-induced neonatal hypothyroidism secondary to maternal seaweed consumption: a common | · |
| 5 | Good riddance: Thymocyte clonal deletion prevents autoimmunity. | · | Iodine toxicity from soy milk and seaweed ingestion is associated with serious thyroid dys | · |

### random: “Benefits of Fenugreek Seeds”

17 relevant papers. nDCG@10 0.000 → 0.000

| # | Raw 3-large | | + Adapter | |
|---|---|---|---|---|
| 1 | An open-label study on the effect of flax seed powder (Linum usitatissimum) supplementatio | · | Effect of flax seed ingestion on the menstrual cycle. | · |
| 2 | Flaxseed - a miraculous defense against some critical maladies. | · | Effects of dietary flaxseed lignan extract on symptoms of benign prostatic hyperplasia. | · |
| 3 | Whole sesame seed is as rich a source of mammalian lignan precursors as whole flaxseed. | · | An open-label study on the effect of flax seed powder (Linum usitatissimum) supplementatio | · |
| 4 | Effect of flax seed ingestion on the menstrual cycle. | · | Whole sesame seed is as rich a source of mammalian lignan precursors as whole flaxseed. | · |
| 5 | Daily flaxseed consumption improves glycemic control in obese men and women with pre-diabe | · | Pilot evaluation of flaxseed for the management of hot flashes. | · |

## Limitations

- One dataset; relevance labels come from citations, so some 'wrong' results are actually relevant (this caps measurable gains and affects both systems equally).
- Test set has a few hundred queries; see confidence intervals.
- Research benchmark only; not validated for clinical use.
