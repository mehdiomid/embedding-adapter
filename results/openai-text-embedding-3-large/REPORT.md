# Residual adapter on text-embedding-3-large: final results

Pure adapter only: no BM25, reranker, query expansion or other components. Same frozen `text-embedding-3-large` embeddings and the same NFCorpus splits as the first attempt (v0, see [v0/REPORT.md](v0/REPORT.md)).

![headline](figures/headline.png)

## Result (test, scored once)

| System | nDCG@10 | Δ vs raw | 95% CI | p |
|---|---|---|---|---|
| Raw 3-large | 0.4215 | | | |
| v0 main (pre-registered residual, query-only) | 0.4358 | +0.0143 | seed 0: [-0.0039, +0.0309] | 0.11 |
| v0 best variant (full linear (d x d)) | 0.4682 | +0.0467 | | |
| **Final single model** (mean ± sd over 5 seeds) | **0.5066** ± 0.0020 | +0.0851 | seed 0: [+0.0654, +0.1077] | 5.8e-15 |
| **Final ensemble** (5 adapters, outputs averaged) | **0.5108** | +0.0893 (+21.2%) | [+0.0687, +0.1105] | 1.9e-16 |

Per query (ensemble): 180 better, 83 unchanged, 60 worse.

| Metric | Raw | Final ensemble | Δ | p |
|---|---|---|---|---|
| ndcg@10 | 0.4215 | 0.5108 | +0.0893 (+21.2%) | 1.9e-16 |
| recall@10 | 0.2122 | 0.2754 | +0.0632 (+29.8%) | 4e-13 |
| recall@100 | 0.3907 | 0.5408 | +0.1501 (+38.4%) | 7.1e-30 |
| mrr@10 | 0.6270 | 0.6767 | +0.0496 (+7.9%) | 0.0011 |
| map@100 | 0.2090 | 0.3109 | +0.1019 (+48.8%) | 2.1e-28 |

## Selected adapter

full linear (symmetric), lr=0.0002, τ=0.05, wd=0.1, λ=5.0, n_pos=8, noise=0.05; blend α = 0.9 (q″ = normalize(0.9·adapter(q) + 0.1·q)). 9,440,256 parameters.

Selected by: random search on dev → top configs re-scored by 5-fold cross-validation over train+dev with fixed epochs → test scored once.

| Config (top by dev) | dev (α=1) | dev (best α) | 5-fold CV | CV raw | CV α |
|---|---|---|---|---|---|
| full linear (symmetric), lr=0.0002, τ=0.05, wd=0.1, λ=5.0, n_pos=8, noise=0.05 | 0.4824 | 0.4834 | **0.4966** | 0.3987 | 0.9 |
| residual (symmetric), r=512, dropout=0.3, lr=0.0002, τ=0.02, wd=0.01, λ=0.5, n_pos=8, noise=0.0 | 0.4708 | 0.4810 | **0.4897** | 0.3987 | 0.8 |
| residual (symmetric), r=512, dropout=0.3, lr=0.0001, τ=0.02, wd=0.01, λ=1.0, n_pos=8, noise=0.05 | 0.4774 | 0.4807 | **0.4820** | 0.3987 | 0.9 |
| residual (symmetric), r=512, dropout=0.3, lr=5e-05, τ=0.05, wd=0.5, λ=0.0, n_pos=16, noise=0.2 | 0.4751 | 0.4799 | **0.4849** | 0.3987 | 0.7 |

![search](figures/search.png)

40 configurations searched; raw dev = 0.3911.

## Overfitting

Score on training queries vs dev queries during training (α = 1).

![overfitting](figures/overfitting.png)

| | Train (start → at best epoch) | Dev (start → best) | Gap at best epoch |
|---|---|---|---|
| v0 | 0.405 → 0.549 | 0.391 → 0.410 | +0.139 |
| final | 0.405 → 0.920 | 0.391 → 0.482 | +0.438 |

## Where it helps (ensemble vs raw)

**Word overlap with relevant papers**

| Bucket | n | Raw | Final | Δ | % better | % worse |
|---|---|---|---|---|---|---|
| low (<0.08) | 106 | 0.2485 | 0.3584 | +0.1099 | 48% | 15% |
| mid (0.08-0.24) | 109 | 0.4744 | 0.5382 | +0.0638 | 60% | 26% |
| high (>=0.24) | 108 | 0.5378 | 0.6328 | +0.0950 | 59% | 15% |

**Query length**

| Bucket | n | Raw | Final | Δ | % better | % worse |
|---|---|---|---|---|---|---|
| 1 word | 103 | 0.4556 | 0.5307 | +0.0751 | 47% | 16% |
| 2-3 words | 89 | 0.3889 | 0.5142 | +0.1252 | 57% | 16% |
| 4+ words | 131 | 0.4168 | 0.4929 | +0.0761 | 62% | 23% |

## Data efficiency (single model)

| Training queries | nDCG@10 |
|---|---|
| 259 (10%) | 0.4310 ± 0.0061 |
| 647 (25%) | 0.4499 ± 0.0047 |
| 1295 (50%) | 0.4787 ± 0.0053 |
| 2590 (100%) | 0.5066 ± 0.0020 |
| raw | 0.4215 |

## Out-of-domain (SciFact)

Raw 0.7719 → 0.7627 (Δ -0.0092, CI [-0.0255, +0.0071], p=0.25); single model, seed 4, alpha 0.9.

## Negative controls

**Shuffled labels** (fixed 37 epochs):

| Seed | Fit on shuffled train labels | Test (α=1) | Test (α=0.9) | Δ vs raw (α=0.9) |
|---|---|---|---|---|
| 0 | 0.025 → 0.713 | 0.3259 | 0.3534 | -0.0681 |
| 1 | 0.022 → 0.723 | 0.3212 | 0.3463 | -0.0752 |
| 2 | 0.010 → 0.706 | 0.3246 | 0.3462 | -0.0753 |

**Rhyme** (unseen rhyme groups at test):

| | Train groups | Test (α=1) | Test (α=0.9) |
|---|---|---|---|
| Raw | 0.0355 | 0.0249 | 0.0249 |
| Seed 0 | 0.9759 | 0.0457 | 0.0456 |
| Seed 1 | 0.9757 | 0.0474 | 0.0456 |
| Seed 2 | 0.9725 | 0.0473 | 0.0462 |

## Leakage check

6 near-duplicate test queries removed: Δ +0.0844 (CI [+0.0641, +0.1050], p=2e-15).

## Examples (ensemble)

**top gain: “More Than an Apple a Day: Combating Common Diseases”** (21 relevant): 0.00 → 1.00

| # | Raw | | Final | |
|---|---|---|---|---|
| 1 | Towards a new system of health: the challenge of Western disease. | · | Dietary patterns and depressive symptoms among Japanese men and women. | 1 |
| 2 | Cancer chemopreventive potential of apples, apple juice, and apple components. | · | Quantification of butyryl CoA:acetate CoA-transferase genes reveals different bu | 1 |
| 3 | From beans to berries and beyond: teamwork between plant chemicals for protectio | · | Rapid reduction of serum cholesterol and blood pressure by a twelve-day, very lo | 1 |
| 4 | Facing the facelessness of public health: what's the public got to do with it? | · | Vegetarian diets and blood pressure among white subjects: results from the Adven | 1 |
| 5 | Daily apple versus dried plum: impact on cardiovascular disease risk factors in  | · | Influencing public nutrition for non-communicable disease prevention: from commu | 1 |

**top gain: “Dietary Guidelines: From Dairies to Berries”** (1 relevant): 0.00 → 1.00

| # | Raw | | Final | |
|---|---|---|---|---|
| 1 | Position of the academy of nutrition and dietetics: total diet approach to healt | · | Influencing public nutrition for non-communicable disease prevention: from commu | 2 |
| 2 | Developing actionable dietary guidance messages: dietary fat as a case study. | · | The association between dietary patterns and mental health in early adolescence. | · |
| 3 | Essentials of Healthy Eating: A Guide | · | Quantification of butyryl CoA:acetate CoA-transferase genes reveals different bu | · |
| 4 | "Towards an even healthier Mediterranean diet". | · | Vegetarian diets and incidence of diabetes in the Adventist Health Study-2 | · |
| 5 | The effect of strawberries in a cholesterol-lowering dietary portfolio. | · | Vegetarian diet affects genes of oxidative metabolism and collagen synthesis. | · |

**top gain: “chanterelle mushrooms”** (1 relevant): 0.00 → 1.00

| # | Raw | | Final | |
|---|---|---|---|---|
| 1 | Vitamin D and sterol composition of 10 types of mushrooms from retail suppliers  | · | Phytochemicals for breast cancer prevention by targeting aromatase. | 1 |
| 2 | Influence of storage and household processing on the agaritine content of the cu | · | Vitamin D and sterol composition of 10 types of mushrooms from retail suppliers  | · |
| 3 | Chemical composition and nutritional value of the most widely appreciated cultiv | · | Influence of storage and household processing on the agaritine content of the cu | · |
| 4 | Fatal fulminant hepatitis associated with Ganoderma lucidum (Lingzhi) mushroom p | · | Chemical composition and nutritional value of the most widely appreciated cultiv | · |
| 5 | Ergocalciferol from mushrooms or supplements consumed with a standard meal incre | · | The immunobiology of mushrooms. | · |

**top gain: “oxen meat”** (2 relevant): 0.00 → 0.85

| # | Raw | | Final | |
|---|---|---|---|---|
| 1 | The effect of meat consumption on body odor attractiveness. | · | The total antioxidant content of more than 3100 foods, beverages, spices, herbs  | · |
| 2 | Pork, beef and chicken have similar effects on acute satiety and hormonal marker | · | The total antioxidant content of more than 3100 foods, beverages, spices, herbs  | 1 |
| 3 | Dioxins (PCDD/Fs) and PCBs in offal: occurrence and dietary exposure. | · | Oxidative processes in meat and meat products: Quality implications. | · |
| 4 | The effect of blood removal on oxidation and shelf life of broiler breast meat. | · | The Okinawan diet: health implications of a low-calorie, nutrient-dense, antioxi | · |
| 5 | Protein oxidation in emulsified cooked burger patties with added fruit extracts: | · | Vegetarian diets and public health: biomarker and redox connections. | 1 |

**top loss: “American Dental Association”** (6 relevant): 0.50 → 0.10

| # | Raw | | Final | |
|---|---|---|---|---|
| 1 | The use of dental radiographs: update and recommendations. | 1 | Diet, nutrition and the prevention of dental diseases. | · |
| 2 | Dietary advice in dental practice. | · | Dietary advice in dental practice. | · |
| 3 | Diet, nutrition and the prevention of dental diseases. | · | One-to-one dietary interventions undertaken in a dental setting to change dietar | · |
| 4 | Mercury exposure and risks from dental amalgam in the US population, post-2000. | · | Brushing abrasion of softened and remineralised dentin: an in situ study. | · |
| 5 | Chlorhexidine (CHX) in dentistry: state of the art. | · | Oral implications of the vegan diet: observational study. | · |

**top loss: “viral infections”** (97 relevant): 0.68 → 0.30

| # | Raw | | Final | |
|---|---|---|---|---|
| 1 | Viral obesity: fact or fiction? | 1 | Viral obesity: fact or fiction? | 1 |
| 2 | The economic burden of non-influenza-related viral respiratory tract infection i | · | The economic burden of non-influenza-related viral respiratory tract infection i | · |
| 3 | Editorial: From the acute infection to the chronic disorder "Don't worry it's ju | · | Vitamin A, carotenoids, and risk of persistent oncogenic human papillomavirus in | · |
| 4 | Adenovirus 36 infection and obesity. | 1 | HPV-mediated cervical carcinogenesis: concepts and clinical implications. | · |
| 5 | Effect of adenovirus infection on adiposity in chicken. | 1 | The sexually transmitted disease model for cervical cancer: incoherent epidemiol | · |

