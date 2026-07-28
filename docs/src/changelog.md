# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Guidelines for updating this changelog

When making changes to this project, please update the "Unreleased" section with your changes under the appropriate category:

- **Added** for new features.
- **Changed** for changes in existing functionality.
- **Deprecated** for soon-to-be removed features.
- **Removed** for now removed features.
- **Fixed** for any bug fixes.
- **Performance** for performance improvements.

When releasing a new version, move the "Unreleased" changes to a new version section with the release date.

## [Unreleased](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.15...HEAD)

### Added

- New matrix functions `squareroot`, `logarithm` and `power` (with both integer and fractional exponents), supporting the `MatrixFunctionViaLA`, `MatrixFunctionViaEig`, `MatrixFunctionViaEigh` and `DiagonalAlgorithm` algorithms ([#261](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/261)).
- The scalar type of the output of these matrix functions matches that of the input, and out-of-domain eigenvalues (e.g. on the negative real axis for a real input) throw a `DomainError`; eigenvalues that violate the domain within a tolerance `domain_atol` (defaulting to `default_domain_atol`) are treated as rounding artifacts and clamped to the domain boundary ([#261](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/261)).
- `MatrixFunctionViaEig` and `MatrixFunctionViaEigh` accept a `domain_atol` keyword argument to control this tolerance ([#261](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/261)).

### Changed

### Deprecated

### Removed

### Fixed

- `exponential` of a complex hermitian matrix via `MatrixFunctionViaEigh` is now hermitian to the last bit, rather than only up to rounding errors, matching the guarantee the real case already provided ([#261](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/261)).

### Performance

## [0.6.15](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.14...v0.6.15) - 2026-11-24

### Added

- `eigh` functions accept a `check_hermiticity = false` algorithm keyword to skip the Hermiticity check on the input ([#321](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/321)).

### Changed

- CUSOLVER QR library calls are wrapped directly in the CUDA extension ([#320](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/320)).
- JET code-quality tests are restored ([#327](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/327), [#332](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/332)).

### Deprecated

### Removed

### Fixed

- ChainRules pullbacks for QR, LQ, and eigendecompositions preserve tuple cotangent types ([#329](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/329)).
- Batched CUDA SVD allocates `V` correctly ([#325](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/325)).
- CUDA Jacobi `svd_vals` uses economy mode and allocates smaller workspace ([#330](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/330)).

### Performance

- Fewer allocations in LQ and QR pushforwards ([#326](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/326)).

## [0.6.14](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.13...v0.6.14) - 2026-10-31

### Added

- QR/LQ decompositions and QR/LQ-based `left_orth!`/`right_orth!` accept empty outputs to skip unneeded factors ([#316](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/316)).

### Changed

- CI tests macOS and Windows after Ubuntu passes, cancels closed-PR runs, and enables previously excluded AD tests ([#315](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/315)).

### Deprecated

### Removed

### Fixed

### Performance

- Faster GPU Hermitian and anti-Hermitian projections, with shared GPU code in a `GPUArrays` extension ([#318](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/318)).

## [0.6.13](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.12...v0.6.13) - 2026-10-29

### Added

- New truncation strategy `truncmultiplets`, which wraps another strategy and makes sure groups of
  (near-)degenerate values are kept or discarded as a whole ([#312](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/312)).

### Changed

### Deprecated

### Removed

### Fixed

- `right_null` with `alg = :svd` now respects the `svd` keyword argument for choosing the SVD
  algorithm, as `left_null` already did ([#311](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/311)).
- The workspace for `U` and `Vᴴ` allocated by the CUDA `Jacobi` SVD now has the correct size when
  singular vectors are not requested ([#314](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/314)).

### Performance

- `uppertriangular!` on `CuArray` and `ROCArray` now zeroes the lower triangle in a single kernel
  instead of one kernel per column ([#313](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/313)).

## [0.6.12](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.11...v0.6.12) - 2026-10-16

### Added

### Changed

- The default SVD algorithm for `ROCArray` inputs (single matrices, 3D arrays and vectors of
  matrices) is `QRIteration` again, instead of `Bisection` ([#308](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/308)).
- `default_svd_algorithm` for a vector of matrices now falls back to the default for its element
  type; for vectors of `CuMatrix` it uses `Jacobi`, the only algorithm CUSOLVER batches ([#300](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/300)).

### Deprecated

### Removed

### Fixed

- `DiagonalAlgorithm` no longer reports that it supports pointer or ragged batches with the
  rocSOLVER driver ([#305](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/305)).

### Performance

- Gauge fixing for `svd_full`, `eig_full`, `eigh_full` and `gen_eig_full` is now vectorized, so it
  no longer loops over columns and works efficiently on GPU arrays ([#307](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/307)).

## [0.6.11](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.10...v0.6.11) - 2026-10-09

### Added

### Changed

### Deprecated

### Removed

### Fixed

- Bug in `select_indices` that lead to correctness errors for SVD pullbacks for some truncation schemes.

### Performance

## [0.6.10](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.9...v0.6.10) - 2026-10-08

### Added

- Batched SVD functions `batched_svd_compact`, `batched_svd_full` and `batched_svd_vals` (and their
  `!` variants), accepting either a 3D array or a (possibly ragged) vector of matrices, with
  batched drivers for CUSOLVER and rocSOLVER ([#275](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/275)). Whether a driver accepts ragged batches is
  controlled by `supports_ragged_batch`, which is `false` by default ([#297](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/297)).
- Forward-mode (pushforward) rules for the QR and LQ decompositions, through the Enzyme and Mooncake
  extensions.
- Enzyme forward rule for `truncate` ([#288](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/288)).
- `MatrixAlgebraKit.CHECK_LIBRARY_CALLS[] = false` disables the post-call info checks in the CUSOLVER
  and rocSOLVER drivers, which otherwise force device synchronization through an `@allowscalar`
  read ([#270](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/270)).
- The `Bisection` SVD algorithm is now supported by the rocSOLVER driver, and by both LAPACK and
  rocSOLVER for `svd_full` ([#281](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/281)).

### Changed

- `qr_compact!`, `qr_full!`, `lq_compact!` and `lq_full!` now extract `R` (or `L`) before
  constructing `Q`, so that an inplace `Q` (supplying `A` itself as output for `Q`) can be combined
  with computing `R` (or `L`) and with `positive = true` ([#267](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/267)).
- The CUSOLVER driver constructs `Q` with `ungqr!` instead of `unmqr!`, which is both faster and
  avoids the large workspace of `ormqr`, whose 32-bit size query fails altogether for large
  matrices ([#267](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/267)).

### Deprecated

- `schur_vals` and `schur_vals!` in favour of `eig_vals` and `eig_vals!`. LAPACK's `gees` balances
  without scaling, so the eigenvalues it returns are those of `eig_vals(A; scale = false)`, which is
  considerably less accurate for badly scaled matrices and no faster. Note that `eig_vals` does not
  accept the `expert` keyword argument ([#277](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/277)).

### Fixed

- `schur_full` now supports `Diagonal` inputs through `DiagonalAlgorithm` ([#276](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/issues/276), [#277](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/277)).
- LQ decompositions no longer gauge fix `Q` when `positive = false` and `L` is not computed ([#267](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/267)).
- `remove_svd_gauge_dependence!` now handles rank-deficient SVDs correctly ([#286](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/286)).
- The `eig` pushforward now keeps the eigenvector tangents consistent with the unit-norm normalization of `V` ([#290](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/290)).
- Fixed overflow in the Sylvester iterations of `eigh_trunc_pullback!` ([#282](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/282)) and
  `eig_trunc_pullback!` ([#294](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/294)).
- rocSOLVER's `gesvdx` returning no singular values when `min(m, n) == 1` is now worked around ([#284](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/284)).
- The `svd_trunc`, `eig` / `eigh` and LQ pullbacks now work on GPU arrays ([#258](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/258), [#271](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/271), [#272](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/272), [#273](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/273), [#280](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/280)).
- The `svd`, `eig` and `eigh` pullbacks now instantiate their broadcasts, avoiding `axes` errors for
  some wrapped array types ([#266](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/266)).
- Enzyme rules no longer store `nothing` in their caches ([#256](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/256), [#259](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/259)).

### Performance

- `svd_pullback!` and `eigh_pullback!` now cost proportional to the number of cotangent columns
  supplied, rather than the full size of the decomposition ([#292](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/292)).
- `svd_trunc_pullback!` sums only one Neumann series, and the truncated pullbacks share a doubling
  (accelerative Smith) iteration for their Sylvester equations ([#287](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/287), [#294](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/294)).

## [0.6.9](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.8...v0.6.9) - 2026-07-10

### Added

- Matrix `exponential` / `exponential!` function with selectable algorithms: `MatrixFunctionViaLA` (Padé via `LinearAlgebra`), `MatrixFunctionViaEig` / `MatrixFunctionViaEigh` (via eigendecomposition), and `DiagonalAlgorithm` for `Diagonal` inputs; supports the scaled `exponential((τ, A))` form ([#94](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/94), [#251](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/251), [#252](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/252), [#253](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/253)).
- Native, LAPACK-free scaling-and-squaring Taylor algorithm `MatrixFunctionViaTaylor`, outperforming LinearAlgebra.jl and the default for dense matrices and the only path covering arbitrary-precision element types such as `BigFloat` ([#243](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/243)).
- Forward-mode (pushforward) automatic-differentiation rules for the polar, `eig` / `eigh`, and SVD decompositions and the projection / `orth`–`null` functions, available through the Enzyme and Mooncake extensions ([#242](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/242), [#244](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/244), [#245](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/245), [#246](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/246), [#247](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/247)).

## [0.6.8](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.7...v0.6.8) - 2026-05-20

### Added

- Add a MatrixAlgebraKit logo ([#230](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/230)).

### Changed

- Extended AD test coverage to CUDA arrays for the polar decomposition ([#237](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/237)) and the Mooncake projection rules ([#240](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/240)).

### Fixed

- Pullbacks of `eig_trunc`, `eigh_trunc`, and `svd_trunc` no longer error when the truncation strategy keeps no values; `svd_pullback!` also handles the zero-rank case where every singular value falls below `rank_atol` ([#233](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/233)).
- `svd_pullback!` is now GPU-compatible ([#232](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/232)).
- LQ pullback no longer modifies input cotangents ([#226](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/226)).
- `eigh` pullback now works on CUDA arrays ([#235](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/235)).
- `eig` pullback now works on CUDA arrays ([#236](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/236)).
- Corrected the Enzyme rule's check for when the cached output argument must be copied ([#239](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/239)).

### Performance

- Improved `svd` gauge-fixing performance ([#238](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/238)).

## [0.6.7](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.6...v0.6.7) - 2026-05-06

### Changed

- Test infrastructure: use a test setup matrix like TensorKit ([#215](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/215)).

### Fixed

- Improved consistency of gauge fixing in eigenvalue pullback functions ([#221](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/221)).
- Ensure no sharing of data in LQ decomposition output ([#219](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/219)).
- Mooncake and Enzyme AD rules for `Diagonal` inputs ([#179](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/179)).

### Performance

- Added a rudimentary precompile workload to reduce time-to-first-execution ([#217](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/217)).

## [0.6.6](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.5...v0.6.6) - 2026-04-24

### Added

- Add equality comparison (`==`) for `TruncationStrategy` types ([#211](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/211)).

### Changed

- Reorganized pullback implementations and fixed pullback correctness for rank-degenerate SVD cases ([#208](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/208)).
- Centralized QR/LQ gauge-fixing logic ([#203](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/203)).
- Bumped CUDA compat to v6, dropping support for older versions ([#209](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/209)).
- Replaced `CompatHelper` with `dependabot` for dependency updates ([#212](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/212)).

## [0.6.5](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.4...v0.6.5) - 2026-03-24

### Added

- Add AD (ChainRules/Mooncake/Enzyme) pullback rules for (anti-)hermitian projection ([#174](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/174)).
- Add `TruncationUnion` to support combining multiple truncation schemes by supplying minimal ranks ([#183](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/183)).
- Add `SafeDivideAndConquer` algorithm variant for more robust singular value decompositions ([#185](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/185)).
- Add `DefaultAlgorithm` type for explicit dispatch to the default algorithm ([#195](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/195)).

### Changed

- The default behavior of SVD-based nullspaces now includes some small tolerance ([#172](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/170)).
- The Mooncake rules for truncated decompositions with `TruncatedAlgorithm` now use the pullbacks that make use of the full decomposition. ([#171](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/171))
- Default algorithms now defined for `SubArray` and `ReshapedArray` ([#182](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/182)).
- Separated `Algorithm` and `Driver` concepts for QR/LQ, SVD, and Schur/Eig decompositions ([#178](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/178), [#189](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/189), [#194](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/194), [#196](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/196)).

### Fixed

- QR and LQ decompositions were supposed to default to `positive = true` ([#170](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/170)).

## [0.6.4](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.3...v0.6.4) - 2026-01-29

### Added

- Tests for randomized SVD algorithms ([#159](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/159)).

### Changed

- Bumped Mooncake to v0.5 ([#164](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/164)).
- Test infrastructure: migrated AD tests to `TestSuite` ([#126](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/126)).

### Deprecated

### Removed

### Fixed

- Mooncake AD rules now correctly set/reset in and outputs ([#158](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/158)).
- Storage type is now retained in `_ind_intersect` for GPU arrays ([#161](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/161)).

## [0.6.3](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.2...v0.6.3) - 2026-01-23

### Added

- Reverse-mode automatic differentiation rules for Enzyme ([#86](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/86)).
- Native algorithm implementations for QR and LQ decompositions ([#90](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/90)).
- Pullbacks for `Diagonal` input matrices in eigenvalue and singular value decompositions ([#156](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/156)).

### Changed

- Test infrastructure: migrated to `ParallelTestRunner` for improved test execution ([#155](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/155)).

### Deprecated

### Removed

### Fixed

- Eigenvalue decompositions of diagonal inputs are sorted and have the same type as non-diagonal inputs ([#151](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/151)).
- Consistent `checksquare` usage across codebase ([#154](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/154)).
- Typos in error messages ([#153](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/153)).

## [0.6.2](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.1...v0.6.2) - 2026-01-08

### Added

### Changed

- Improved test infrastructure: migrated additional tests to the common `TestSuite` and added GPU/truncated-methods tests for SVD and related functionality ([#137](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/137), [#142](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/142), [#146](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/146), [#128](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/128)).
- Eigenvalue decompositions of diagonal inputs have the same sorting as non-diagonal inputs ([#143](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/142)

### Deprecated

### Removed

### Fixed

- Polar decompositions return exact hermitian factors ([#143](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/143)).
- Fixed a small typo in `TruncationByValue` and related docstrings ([#136](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/136)).
- YALAPACK fixes and test adjustments ([#135](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/135)).
- Various truncation schemes are now supported on the GPU.

## [0.6.1](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/compare/v0.6.0...v0.6.1) - 2025-12-28

### Added

- Support for null-space computation via Householder QR in the `GenericLinearAlgebra` extension ([#132](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/132)).
- New truncated-eigensolver variants: `eig_trunc_no_error` and `eigh_trunc_no_error` ([#117](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/117)).
- New truncated-singular value variant: `svd_trunc_no_error` to improve GPU synchronization and AD support ([#116](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/116)).
- AD: ChainRules support for `svd_vals`, `eig_vals`, `eigh_vals`, and `diagonal` ([#107](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/107)).

### Changed

- Improved GPU compatibility for some wrapper arrays ([#100](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/100)).
- Test infrastructure migrated to a common `TestSuite` to reduce duplication ([#119](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/119), [#130](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/130), [#131](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/131), [#127](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/127), [#125](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/125), [#123](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/123), [#124](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/124)).

### Deprecated

### Removed

### Fixed

- `ishermitian` now correctly handles all-zero matrices ([#121](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/121)).

## [0.6.0](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/releases/tag/v0.6.0) - 2025-11-14

### Added
- New `project_isometric` function for projecting matrices onto isometric manifold ([#67](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/67))
- New `PolarNewton` algorithm for polar decomposition ([#67](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/67))
- New matrix property functions: `ishermitian`, `isantihermitian`, `hermitianpart!`, `hermitianpart`, `antihermitianpart!`, and `antihermitianpart` ([#64](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/64))
- Support for `BigFloat` via new `GenericLinearAlgebra` extension ([#87](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/87))
- Mooncake reverse-mode AD rules ([#85](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/85))
- GPU support for image and null space computations ([#82](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/82))
- GPU support for polar decomposition ([#83](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/83))
- GPU support for new projection operations ([#81](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/81))
- Output truncation error for truncated decompositions ([#75](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/75))
- Documentation for truncated decomposition keyword arguments ([#71](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/71))
- Default algorithm implementations for GPU wrapper array types ([#49](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/49))

### Changed

- Made `gaugefix!` optional ([#95](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/95))
- Renamed `isisometry` to `isisometric` for consistency with `project_isometric` ([#73](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/73))
- Refactored `left_orth`, `right_orth`, `left_null` and `right_null` interface ([#79](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/79))
- Improved GPU support for SVD operations ([#80](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/80))
- Loosened strictness on hermitian checks ([#78](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/78))
- Updated pullback tolerances ([#92](https://github.com/QuantumKitHub/MatrixAlgebraKit.jl/pull/92))

### Removed

### Fixed
