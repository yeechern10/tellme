# Changelog

## [3.1.0] - 2026-12-12

### Added

- Judge the agent's `locations` and `companies` lists (event summary agent v1.1.0) along with the summary and scores. Scores are not comparable with v3.0.0.

## [3.0.0] - 2024-12-03

### Changed

- Change the output format from JSON to a simple string for the event summary judger. The judger now returns a single string of overall score.

## [2.0.0] - 2024-12-01

### Changed

- Reduce the output score dimension from multiple scores to a single score for each event summary judgment. The judger now returns a single score indicating the quality of the summary.

## [1.0.0] - 2024-12-01

### Added

- Initial release of the event summary judger.
