# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Changed

- `compute_e_distance` now uses Euclidean distances by default, so it computes the energy distance
  proper and is sensitive to differences in spread and shape, not only in location. The previous
  squared-Euclidean behaviour, which reduces to twice the squared distance between sample means, is
  available with `metric="sqeuclidean"`. Values computed with earlier versions are not comparable.

## [0.0.1]

### Added

- Initial release: conditional flow matching (`FlowMatching`, `FlowMatchingWithScore`, `FlowMap`), inverse
  modelling (`InverseModel`, guided sampling in `labcompass.inverse`) and `TargetPredictionModel`.
