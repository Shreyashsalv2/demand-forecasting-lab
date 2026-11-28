# Exponential smoothing forecasts in base R (stats::HoltWinters, level + trend, no seasonal term).
# Usage: Rscript R/exp_smoothing.R in.json out.csv
# in.json: {"units": [[...], ...] (products x weeks), "origins": [...], "horizon": H}
# A forecast at origin o uses weeks 1..o (R is 1-based; Python's week o-1 is R's week o).

read_input <- function(path) {
  txt <- paste(readLines(path, warn = FALSE), collapse = "")
  # minimal JSON reader for this fixed shape, so the script needs no packages
  units_txt <- sub('.*"units": *\\[\\[(.*)\\]\\].*', "\\1", txt)
  rows <- strsplit(units_txt, "\\] *, *\\[")[[1]]
  units <- t(sapply(rows, function(r) as.numeric(strsplit(r, ",")[[1]]), USE.NAMES = FALSE))
  if (length(rows) == 1) units <- matrix(units, nrow = 1)
  origins <- as.integer(strsplit(sub('.*"origins": *\\[([^]]*)\\].*', "\\1", txt), ",")[[1]])
  horizon <- as.integer(sub('.*"horizon": *([0-9]+).*', "\\1", txt))
  list(units = units, origins = origins, horizon = horizon)
}

forecast_one <- function(y, h) {
  if (length(y) < 6 || sd(y) == 0) return(rep(mean(tail(y, 4)), h))
  fit <- tryCatch(suppressWarnings(HoltWinters(ts(y), gamma = FALSE)), error = function(e) NULL)
  if (is.null(fit)) {
    fit <- tryCatch(suppressWarnings(HoltWinters(ts(y), beta = FALSE, gamma = FALSE)), error = function(e) NULL)
  }
  if (is.null(fit)) return(rep(mean(tail(y, 4)), h))
  as.numeric(predict(fit, n.ahead = h))
}

main <- function(args) {
  inp <- read_input(args[1])
  out <- list()
  for (o in inp$origins) {
    for (p in seq_len(nrow(inp$units))) {
      f <- forecast_one(inp$units[p, 1:o], inp$horizon)
      out[[length(out) + 1]] <- data.frame(product = p - 1, origin = o, horizon = seq_len(inp$horizon),
                                           forecast = pmax(f, 0))
    }
  }
  write.csv(do.call(rbind, out), args[2], row.names = FALSE)
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))   # run only when called as a script, not when sourced
