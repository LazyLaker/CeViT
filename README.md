# CeViT research code

The package covers the four-response estimators, the Gaussian score experiment, the paired synthetic image experiment with a shared CNN, and the PAPILA vCDR and glaucoma study. It contains source and synthetic design parameters only. Run commands from this directory.

## Setup

Use Python 3.11 in a new environment. The image simulator supports CPU and CUDA training. PAPILA training requires a CUDA-enabled PyTorch installation.

~~~sh
python -m pip install -r requirements.txt
python smoke_test.py
~~~

The smoke test uses generated data to check both comparison methods, PaEM, image construction, loss gradients and conformal scoring. To run only the estimators, install NumPy and SciPy and use the following command.

~~~sh
python smoke_test.py --estimators-only
~~~

## Estimators

The toy and CNN simulations call the same two comparison methods. Each takes a dictionary with three arrays of shape (n, 2) in left-eye, right-eye order. The entries are standardized continuous residuals in `x`, fitted Gaussian scores in `h` and binary labels in `y`. A positive label requires the latent error to exceed the negative fitted score. Both methods start with the normalized second moment of the residuals in the first diagonal block and an identity matrix in the second.

| Entry point | Update |
| --- | --- |
| `estimators.em.fit_em` | Compute the conditional second moment of the complete latent vector and apply `cov2cor` at each M-step. |
| `estimators.gibbs.fit_gibbs` | Draw both binary latent errors sequentially, draw the covariance from the inverse-Wishart distribution and apply `cov2cor` before the next sweep. |

EM uses a Frobenius tolerance of 1e-5 and a maximum of 3,000 iterations. If numerical integration requires Monte Carlo fallback, that iteration cannot trigger convergence. Gibbs uses three latent sweeps per update. For a completed n by 4 matrix U, the covariance draw has n + 5 degrees of freedom and scale I + U' U. We discard 400 iterations and average 200 normalized draws at iterations 404, 408, ..., 1200. We calculate the minimum eigenvalue of the resulting mean matrix.

The main method lives in `cevit/paem.py`. The toy experiment calls `fit_paem_batched`. The CNN and PAPILA experiments call `paem_gamma`. Shared Gaussian calculations live in `cevit/moments.py`.

## Gaussian score experiment

~~~sh
python -m simulation.toy --quick --output runs/quick.csv
python -m simulation.toy --methods EM Gibbs --limit 3 --output runs/comparators.csv
python -m simulation.toy --workers 4 --output runs/toy.csv
~~~

The first command checks one case with short iteration limits. The second runs the two comparators for three cases with the full iteration settings. The last runs EM, Gibbs and PaEM across three generating correlation matrices, three concordance targets, three distortion settings, two sample sizes and 20 replicates. The toy inputs use root-mean-square scaling for the continuous residuals. Gibbs uses the data seed plus 100,000 for latent draws and the data seed plus 200,000 for covariance draws.

The CSV contains one row per method and case. Check the error and convergence columns before aggregation. Gibbs runs for a fixed number of iterations and leaves the convergence field blank. Use a new CSV name for each run.

## Paired synthetic images

~~~sh
python -m simulation.run --reps 110 --output runs/example
python -m simulation.run --output runs/images
Rscript simulation/report.R runs/images
~~~

The first command runs a single replicate. The second runs replicates 110 through 124. Each contains 15,000 pairs of 81 by 81 images with 9,000 training, 3,000 validation and 3,000 test pairs. The CNN trains for 15 empirical epochs. PaEM and Oracle start from the selected empirical checkpoint and fine-tune for 20 epochs with the estimated and generating correlation matrices, respectively. The two comparison estimators use the empirical training predictions only. They do not train additional networks.

Use `--stage data`, `--stage train`, `--stage estimate` and `--stage evaluate` for separate stages. The default runs all stages. Existing data and finished training stages are reused. Use a separate output directory for different settings. For existing empirical training predictions, the following commands refresh the two comparison methods and then rebuild the tables from the full set of saved predictions.

~~~sh
python -m simulation.run --stage estimate --output runs/images
python -m simulation.run --stage evaluate --output runs/images
~~~

The estimation stage reads `rep*/empirical_train.npz`, centers the residuals and divides by their sample standard deviations. It clips the predicted probabilities to [1e-6, 1 - 1e-6] before computing the Gaussian scores. In replicate r, Gibbs uses 100000 + r for latent draws and 79000 + r - 110 for covariance draws. The reference CNN chains use NumPy 2.2.6 and SciPy 1.15.3. Keep the same numerical environment to reproduce individual draws. The training dependencies in `requirements.txt` use NumPy 1.26.4 for PyTorch compatibility.

Each replicate writes `estimators.json`, `em_path.csv` and `gibbs_chain.npz`. The latter contains every normalized draw and the zero-based indices of the retained draws. The evaluation stage checks the method names before using saved estimates. It writes `performance.csv`, `distortion.csv` and `estimates.csv` for the requested replicates. Use the marginal rows for Empirical and the Bayes rows for PaEM and Oracle in the main comparison. Pair_ACC requires both labels to be correct.

The optional R report requires all 15 replicates, ggplot2, ggtext, scales and Cairo PDF support. It saves the prediction, correlation and minimum-eigenvalue figures and the paired comparisons under figures in the output directory.

## PAPILA

Obtain PAPILA (PapilaDB/PAPILA) from its authors and a local Transformers-format RETFound-DINOv2 MEH checkpoint with config.json and model.safetensors. The data directory should contain ClinicalData, FundusImages and ExpertsSegmentations/Contours. Replace the two example paths below.

~~~sh
python -m papila.prepare --data data/PAPILA
python -m papila.train --data data/PAPILA --weights weights/RETFound_dinov2_meh
python -m papila.evaluate
~~~

The default output is runs/papila. Pass the same --output directory to every command if changing it. To run a single split, append --seeds 0 --folds 0 to both training and evaluation.

The script pairs OS with OD and excludes the 34 bilateral suspects, leaving 210 patients. For each eye it averages the two experts' vertical cup-to-disc diameter ratios. Each ratio uses the vertical spans of the cup and disc contours in original image coordinates. The manifest contains relative paths and ten patient-level five-fold splits. The regression standardization uses the training fold only.

A shared backbone uses rank-four LoRA on the query and value layers and trainable regression and classification heads. The empirical warm-up lasts ten epochs. CeCNN, Uncertainty, IMTL and CeViT each start from that checkpoint and train for five more epochs. The fixed-correlation bivariate loss uses the SciPy Gaussian CDF and analytic gradients with respect to its limits. The code loads pretrained weights locally.

Evaluation writes performance.csv for the default rule and the pooled-eye accuracy threshold selected on training predictions. CeViT uses the joint Bayes labels and log ratios of maxima for ROC analysis. The other methods use their marginal logits. The OOF rows pool held-out predictions across all five folds. Specificity is read from the empirical ROC at sensitivity of at least 90% and 95%.

The conformal analysis randomly splits each held-out fold into two halves by patient, swaps calibration and evaluation roles and uses the finite-sample order statistic in each direction. CeViT uses joint probabilities and the fitted regression correlation. Comparators use product probabilities and an identity regression correlation. The results appear in conformal_halves.csv and conformal.csv. Coverage, specificity, sensitivity, accuracy, MAPE and singleton rates in the PAPILA summaries are percentages.

Keep all generated manifests, patient-level outputs, raw images and model weights outside any public release. Respect the original data and model access conditions.
