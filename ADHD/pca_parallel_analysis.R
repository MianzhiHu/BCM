library(psych)

# ======================================================================================================================
# Load the same accelerometry measures and finite hourly rows as the Python PCA
# ======================================================================================================================
data <- read.csv("D:/PycharmProjects/BCM/ADHD/Data/data_combined.csv", check.names = FALSE)
activity_columns <- c(
  "%BoutsTime", "%BoutsCount", "%VM", "%Steps", "%Sedentary",
  "%Light", "%Moderate", "%Vigorous"
)
activity <- as.matrix(data[activity_columns])
usable <- rowSums(!is.finite(activity)) == 0
activity <- activity[usable, , drop = FALSE]
n_hours <- nrow(activity)
n_measures <- ncol(activity)
components <- seq_len(n_measures)

# PCA on the correlation matrix gives each activity measure unit variance.
activity_cor <- cor(activity)
pca <- eigen(activity_cor, symmetric = TRUE)
observed <- pca$values

# ======================================================================================================================
# Simulate the eigenvalues expected from independent Gaussian data
# ======================================================================================================================
set.seed(42)
n_simulations <- 1000
percentile <- 0.95

# Supplying the correlation matrix and sample size uses the Gaussian reference.
pa <- fa.parallel(
  activity_cor, n.obs = n_hours, fa = "pc", n.iter = n_simulations,
  quant = percentile, sim = TRUE, plot = FALSE
)

# The exported plot uses the retention cutoffs from the simulated trials.
reference <- apply(pa$values[, components, drop = FALSE], 2, quantile, probs = percentile)

n_components <- pa$ncomp
results <- data.frame(
  PC = components,
  observed_eigenvalue = observed,
  null_95th_percentile = reference,
  retained = components <= n_components
)

# Correlation loadings show how each activity measure relates to a retained PC.
loadings <- data.frame(measure = activity_columns)
for (pc in seq_len(n_components)) {
  weights <- pca$vectors[, pc]
  # Set the sign so the strongest loading on each PC is positive.
  weights <- weights * sign(weights[which.max(abs(weights))])
  loadings[[paste0("PC", pc)]] <- weights * sqrt(observed[pc])
}

# ======================================================================================================================
# Save the component tables and parallel-analysis scree plot
# ======================================================================================================================
output_dir <- "D:/PycharmProjects/BCM/ADHD/outputs_time_series"
dir.create(output_dir, showWarnings = FALSE)
write.csv(results, file.path(output_dir, "pca_parallel_analysis.csv"), row.names = FALSE)
write.csv(loadings, file.path(output_dir, "pca_component_loadings.csv"), row.names = FALSE)
print(results, digits = 4, row.names = FALSE)
cat(sprintf("Parallel analysis retained %d PCs from %d measures and %s complete hourly rows.\n",
            n_components, n_measures, format(n_hours, big.mark = ",")))
cat("\nCorrelation loadings for the retained PCs\n")
print(loadings, digits = 3, row.names = FALSE)

png(file.path(output_dir, "pca_parallel_analysis.png"), width = 5.2, height = 3.5, units = "in", res = 300)
par(mar = c(4, 4, 3, 1), las = 1, bty = "l", family = "sans")
plot(components, observed, type = "o", pch = 19, col = "#326A8A", lwd = 2,
     ylim = range(0, observed, reference), xaxt = "n",
     xlab = "Principal component", ylab = "Eigenvalue",
     main = sprintf("Parallel analysis retains %d PCs", n_components))
axis(1, at = components)
lines(components, reference, type = "o", pch = 15, lty = 2, col = "#A5532C", lwd = 2)
legend("topright", c("Observed", "95th percentile of random eigenvalues"), bty = "n",
       col = c("#326A8A", "#A5532C"), lty = 1:2, pch = c(19, 15), lwd = 2, cex = 0.85)
invisible(dev.off())
