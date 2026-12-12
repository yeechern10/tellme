# Changelog

## [1.1.0] - 2026-12-12

### Added

- Locations: the places where the event happens or that it directly affects, as ISO 3166-1 country codes and ISO 3166-2 subdivision codes (cities rolled up to their state or province).
- Companies: the companies that act in or are the subject of the event, by common canonical name, with aliases and an optional ticker.
- Input `event.current_locations` and `event.current_companies`; the output returns the complete updated lists.

### Fixed

- The output schema example is valid JSON (v1.0.0 had a trailing comma).

## [1.0.0]

### Added

- Initial release: summary, confidence score, importance score and limitations for one event.
