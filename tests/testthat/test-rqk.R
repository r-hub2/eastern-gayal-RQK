test_that("RQK returns expected structure and predict dispatch works", {
  set.seed(1)
  X <- matrix(runif(120), ncol = 4)
  y <- sin(X[, 1]) + X[, 2]^2

  fit <- RQK(X, y, theta_fit = FALSE, theta = 0.3, noise = FALSE)

  expect_s3_class(fit, "RQK")
  expect_true(all(c("w", "theta", "scores", "X_train", "y_train", "p") %in% names(fit)))
  expect_equal(length(fit$w), ncol(X))

  pred <- predict(fit, X[1:5, , drop = FALSE], alpha = 0.1)

  expect_true(all(c("mean", "lower", "upper") %in% names(pred)))
  expect_equal(length(pred$mean), 5)
  expect_equal(length(pred$lower), 5)
  expect_equal(length(pred$upper), 5)
  expect_true(all(is.finite(pred$mean)))
})

test_that("input validation errors", {
  X <- matrix(runif(20), ncol = 2)
  y <- runif(10)

  expect_error(RQK(X, y, theta_fit = FALSE), "theta must be provided")
  expect_error(RQK(X, y[-1]), "nrow\\(X\\) must equal length\\(y\\)")
  expect_error(RQK(X, y, theta_bound = c(1, 0.5)), "theta_bound\\[1\\] <= theta_bound\\[2\\]")
  expect_error(RQK(X, y, theta_bound = c(0.1, NA_real_)), "two finite positive values")

  fit <- RQK(X, y, theta_fit = FALSE, theta = 0.2)
  expect_error(predict(fit, X, alpha = 1), "alpha")
})

test_that("theta_bound is respected when fitting theta", {
  set.seed(2)
  X <- matrix(runif(160), ncol = 4)
  y <- cos(X[, 1]) + X[, 2]

  fit <- RQK(X, y, theta_fit = TRUE, theta_bound = c(0.05, 0.2), noise = FALSE)
  expect_gte(fit$theta, 0.05 - 1e-12)
  expect_lte(fit$theta, 0.2 + 1e-12)

  expect_error(
    RQK(X, y, theta = 0.5, theta_fit = TRUE, theta_bound = c(0.05, 0.2), noise = FALSE),
    "theta must lie within theta_bound"
  )
})

test_that("noisy RQK clamps oversized kNN requests to available rows", {
  set.seed(3)
  X <- matrix(runif(32), ncol = 4)
  y <- sin(X[, 1]) + X[, 2]^2

  fit <- RQK(X, y, theta_fit = FALSE, theta = 0.2, noise = TRUE, nugget = 1e-4)
  pred <- predict(fit, X[1:3, , drop = FALSE])

  expect_s3_class(fit, "RQK")
  expect_equal(length(fit$w), ncol(X))
  expect_equal(length(pred$mean), 3)
  expect_true(all(is.finite(pred$mean)))
})

test_that("nugget defaults and fixed values behave as expected", {
  set.seed(4)
  X <- matrix(runif(80), ncol = 4)
  y <- sin(X[, 1]) + X[, 2]^2

  fit_default_noiseless <- RQK(X, y, theta_fit = FALSE, theta = 0.2, noise = FALSE)
  expect_equal(fit_default_noiseless$nugget, 1e-8)

  fit_fixed_noisy <- RQK(X, y, theta_fit = TRUE, noise = TRUE, nugget = 1e-4)
  expect_equal(fit_fixed_noisy$nugget, 1e-4, tolerance = 1e-12)

  fit_estimated_noisy <- RQK(X, y, theta_fit = TRUE, noise = TRUE, nugget = NULL)
  expect_true(is.finite(fit_estimated_noisy$nugget))
  expect_gt(fit_estimated_noisy$nugget, 0)
})

test_that("theta fitting tolerates roundoff-limited local optimization", {
  func <- function(x) {
    as.numeric(
      2 * sin(0.9 * x) +
        0.15 * (x - 5)^2 -
        1 +
        (x > 2.5 & x < 3.5) * 0.5 * sin(20 * x)
    )
  }

  X <- matrix(
    c(0.6, 1.5, 4, 5, 6.5, seq(2.5, 3.6, length.out = 10)),
    ncol = 1
  )
  y <- func(X)

  fit <- RQK(X, y, theta_fit = TRUE, noise = FALSE)
  pred <- predict(fit, X)

  expect_s3_class(fit, "RQK")
  expect_true(is.finite(fit$theta))
  expect_true(all(is.finite(pred$mean)))
  expect_equal(length(pred$mean), nrow(X))
})
