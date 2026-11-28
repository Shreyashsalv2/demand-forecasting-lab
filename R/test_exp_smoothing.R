# Base-R tests (no packages): Rscript R/test_exp_smoothing.R
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "exp_smoothing.R"))

# a constant series forecasts the constant
stopifnot(all(abs(forecast_one(rep(10, 30), 4) - 10) < 1e-9))
# a straight line is extrapolated (Holt's trend)
f <- forecast_one(seq(1, 60), 3)
stopifnot(all(abs(f - c(61, 62, 63)) < 0.5))
# short series fall back to the recent mean
stopifnot(all(forecast_one(c(2, 4), 2) == 3))
# end-to-end: JSON in, CSV out, one row per product x origin x horizon
tmp_in <- tempfile(fileext = ".json"); tmp_out <- tempfile(fileext = ".csv")
writeLines('{"units": [[1,2,3,4,5,6,7,8,9,10], [5,5,5,5,5,5,5,5,5,5]], "origins": [8, 10], "horizon": 2}', tmp_in)
main(c(tmp_in, tmp_out))
res <- read.csv(tmp_out)
stopifnot(nrow(res) == 2 * 2 * 2, all(res$forecast >= 0), all(names(res) == c("product", "origin", "horizon", "forecast")))
stopifnot(abs(res$forecast[res$product == 1 & res$origin == 10][1] - 5) < 1e-9)
cat("R tests passed\n")
